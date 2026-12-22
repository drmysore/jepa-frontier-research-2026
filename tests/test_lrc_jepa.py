"""Unit and integration tests for LRC-JEPA (arXiv:2609.34375)."""

from __future__ import annotations

from collections.abc import Iterator
import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lrc_jepa import (
    CrossAttentionResidualDecoder,
    LRCJEPA,
    ResidualContextExtractor,
    make_nuisance_background_obs,
    train_lrc_jepa,
)
from jepa_frontier.sigreg import effective_rank
from jepa_frontier.t2g_lrc import evaluate_world_model_lrc, fit_linear_state_probe


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on small CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


@pytest.fixture(scope="module")
def trained_lrc_jepa_bundle() -> tuple[
    MultiTimescalePointMassEnv,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    LRCJEPA,
    dict[str, list[float]],
]:
    """Train a compact LRC-JEPA model on trajectories with per-episode static background nuisance."""
    torch.manual_seed(3)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=96, horizon=8, seed=17, render=False)
    nuis = make_nuisance_background_obs(
        env,
        data["states"],
        seed=23,
        bias_scale=0.35,
        gradient_scale=0.30,
    )
    model = LRCJEPA(
        in_channels=2,
        image_size=16,
        feature_dim=12,
        latent_dim=16,
        context_dim=12,
        num_queries=4,
        context_heads=2,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.1,
        recon_weight=2.0,
        context_stability_weight=1.0,
        num_slices=48,
        rollout_horizon=3,
    )
    history = train_lrc_jepa(
        model,
        nuis["obs"],
        data["actions"],
        steps=60,
        lr=4e-3,
        batch_size=32,
        grad_clip=1.0,
        seed=19,
    )
    model.eval()
    return env, data, nuis, model, history


def test_residual_context_extractor_and_decoder_shapes() -> None:
    """ResidualContextExtractor and CrossAttentionResidualDecoder handle arbitrary leading dims."""
    extractor = ResidualContextExtractor(
        feature_dim=20,
        context_dim=16,
        num_queries=4,
        n_heads=2,
    )
    decoder = CrossAttentionResidualDecoder(
        latent_dim=12,
        context_dim=16,
        out_channels=2,
        image_size=16,
    )

    # Unbatched, batched, sequence spatial tokens, and 4D channel-first feature maps
    u_single = extractor(torch.randn(64, 20))
    assert u_single.shape == (4, 16)

    u_batch = extractor(torch.randn(5, 64, 20))
    assert u_batch.shape == (5, 4, 16)

    u_seq = extractor(torch.randn(3, 7, 64, 20))
    assert u_seq.shape == (3, 7, 4, 16)

    u_map = extractor(torch.randn(5, 20, 8, 8))
    assert u_map.shape == (5, 4, 16)

    # Decoder shapes across unbatched, batched, and sequence inputs
    rec_single = decoder(torch.randn(12), u_single)
    assert rec_single.shape == (2, 16, 16)

    rec_batch = decoder(torch.randn(5, 12), u_batch)
    assert rec_batch.shape == (5, 2, 16, 16)

    rec_seq = decoder(torch.randn(3, 7, 12), u_seq)
    assert rec_seq.shape == (3, 7, 2, 16, 16)

    # Non-default resolution and channel count
    decoder_alt = CrossAttentionResidualDecoder(
        latent_dim=10,
        context_dim=15,
        out_channels=3,
        image_size=24,
    )
    rec_alt = decoder_alt(torch.randn(4, 10), torch.randn(4, 3, 15))
    assert rec_alt.shape == (4, 3, 24, 24)

    with pytest.raises(ValueError):
        ResidualContextExtractor(feature_dim=16, context_dim=15, num_queries=4, n_heads=2)
    with pytest.raises(ValueError):
        decoder(torch.randn(5, 12), torch.randn(4, 4, 16))


def test_lrc_jepa_routed_shapes_and_loss_decomposition() -> None:
    """LRCJEPA produces expected routed tensor shapes and exact 4-term loss decomposition."""
    torch.manual_seed(0)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=12, horizon=5, seed=1, render=False)
    nuis = make_nuisance_background_obs(env, data["states"], seed=2)
    obs = nuis["obs"]
    actions = data["actions"]

    model = LRCJEPA(
        in_channels=2,
        image_size=16,
        feature_dim=12,
        latent_dim=16,
        context_dim=12,
        num_queries=4,
        context_heads=2,
        action_dim=2,
        sigreg_weight=0.1,
        recon_weight=3.0,
        context_stability_weight=2.0,
        num_slices=32,
        rollout_horizon=2,
    )

    tokens = model.extract_tokens(obs)
    assert tokens.shape == (12, 6, 64, 12)

    z_enc = model.encode(obs)
    u_enc = model.encode_context(obs)
    z_routed, u_routed = model.encode_routed(obs)
    assert z_enc.shape == (12, 6, 16)
    assert u_enc.shape == (12, 6, 4, 12)
    assert torch.allclose(z_enc, z_routed, atol=1e-6)
    assert torch.allclose(u_enc, u_routed, atol=1e-6)

    rec = model.reconstruct(z_routed, u_routed)
    assert rec.shape == obs.shape

    out = model.compute_loss(obs, actions, generator=torch.Generator().manual_seed(42))
    assert set(out.keys()) == {
        "loss",
        "pred_loss",
        "sigreg_loss",
        "recon_loss",
        "context_stability_loss",
        "z",
        "u",
    }
    assert out["z"].shape == (12, 6, 16)
    assert out["u"].shape == (12, 6, 4, 12)

    expected_stability = (out["u"] - out["u"].mean(dim=1, keepdim=True)).pow(2).mean()
    assert torch.allclose(out["context_stability_loss"], expected_stability, atol=1e-6)

    expected_total = (
        out["pred_loss"]
        + model.sigreg_weight * out["sigreg_loss"]
        + model.recon_weight * out["recon_loss"]
        + model.context_stability_weight * out["context_stability_loss"]
    )
    assert torch.allclose(out["loss"], expected_total, atol=1e-6)


def test_theorem2_non_detached_z_gradients_and_routing_isolation() -> None:
    """Confirm finite gradients across all routed paths, non-detached z in recon (Theorem 2),
    and strict isolation of u from the dynamics predictor.
    """
    torch.manual_seed(13)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=8, horizon=4, seed=5, render=False)
    nuis = make_nuisance_background_obs(env, data["states"], seed=6)
    obs = nuis["obs"]
    actions = data["actions"]

    model = LRCJEPA(
        feature_dim=12,
        latent_dim=16,
        context_dim=12,
        num_queries=4,
        context_heads=2,
        num_slices=32,
        rollout_horizon=2,
    )

    # 1. Theorem 2: reconstruction loss ALONE must backprop non-zero finite gradients into BOTH z and u
    model.zero_grad(set_to_none=True)
    z, u = model.encode_routed(obs)
    z.retain_grad()
    u.retain_grad()
    recon_loss = F.mse_loss(model.reconstruct(z, u), obs)
    recon_loss.backward()

    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0.0
    assert u.grad is not None and torch.isfinite(u.grad).all() and u.grad.abs().sum() > 0.0
    for submodule in (model.stem, model.z_conv, model.z_head, model.context_extractor, model.decoder):
        grads = [p.grad for p in submodule.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum().item()) for g in grads if g is not None) > 0.0

    # 2. Dynamics prediction loss ALONE must NEVER touch context_extractor or decoder
    model.zero_grad(set_to_none=True)
    out = model.compute_loss(obs, actions, generator=torch.Generator().manual_seed(9))
    out["pred_loss"].backward()

    for p in model.predictor.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert sum(float(p.grad.abs().sum().item()) for p in model.predictor.parameters() if p.grad is not None) > 0.0
    for p in model.context_extractor.parameters():
        assert p.grad is None
    for p in model.decoder.parameters():
        assert p.grad is None

    # 3. Full joint loss sends finite, non-zero gradients to every parameter in LRCJEPA
    model.zero_grad(set_to_none=True)
    out = model.compute_loss(obs, actions, generator=torch.Generator().manual_seed(10))
    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0.0, f"Zero gradient for {name}"


def test_make_nuisance_background_obs_properties() -> None:
    """make_nuisance_background_obs adds episode-constant, cross-episode-varying static backgrounds."""
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=16, horizon=6, seed=3, render=False)
    res1 = make_nuisance_background_obs(env, data["states"], seed=77)
    res2 = make_nuisance_background_obs(env, data["states"], seed=77)

    assert res1["obs"].shape == (16, 7, 2, 16, 16)
    assert res1["clean_obs"].shape == (16, 7, 2, 16, 16)
    assert res1["background"].shape == (16, 2, 16, 16)
    assert res1["nuisance"].shape == (16, 4)
    assert res1["nuisance_seq"].shape == (16, 7, 4)
    assert torch.allclose(res1["obs"], res2["obs"])

    # Residual (obs - clean_obs) is strictly constant across timesteps within each episode
    diff = res1["obs"] - res1["clean_obs"]
    assert float(diff.std(dim=1).max().item()) < 1e-6
    # And varies substantially across episodes
    assert float(diff[:, 0].std(dim=0).mean().item()) > 0.15

    # Single-step 2D states (E, 6) are also supported
    single = make_nuisance_background_obs(env, data["states"][:, 0], seed=77)
    assert single["obs"].shape == (16, 2, 16, 16)
    assert single["nuisance_seq"].shape == (16, 4)


def test_disentanglement_non_collapse_and_linear_probes(
    trained_lrc_jepa_bundle: tuple[
        MultiTimescalePointMassEnv,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        LRCJEPA,
        dict[str, list[float]],
    ],
) -> None:
    """Trained LRC-JEPA keeps z high-rank, decodes dynamic (x, y) from z, and encodes static nuisance in u."""
    _, data, nuis, model, history = trained_lrc_jepa_bundle
    obs = nuis["obs"]
    actions = data["actions"]
    states = data["states"]

    # Optimization converges cleanly across joint loss and reconstruction
    assert history["loss"][-1] < 0.25 * history["loss"][0]
    assert history["recon_loss"][-1] < 0.5 * history["recon_loss"][0]

    with torch.no_grad():
        z, u = model.encode_routed(obs)

    # 1. Dynamic latent z remains non-collapsed (high Shannon effective rank)
    rank_z = effective_rank(z.reshape(-1, model.latent_dim))
    assert rank_z > 6.5, f"Expected non-collapsed z (rank > 6.5), got {rank_z:.2f}"

    # 2. z accurately decodes dynamic agent position (x, y) while rejecting static background nuisance
    probe_z_pos = fit_linear_state_probe(
        z,
        states[..., :2],
        feature_names=("x", "y"),
        seed=0,
    )
    probe_z_nuis = fit_linear_state_probe(
        z,
        nuis["nuisance_seq"],
        feature_names=("lighting_ch0", "lighting_ch1", "grad_x", "grad_y"),
        seed=0,
    )
    assert probe_z_pos["mean_r2"] > 0.75, (
        f"Expected high z -> (x, y) R^2 > 0.75, got {probe_z_pos['r2_by_name']}"
    )
    assert probe_z_nuis["mean_r2"] < 0.15, (
        f"Expected z to reject static background nuisance (R^2 < 0.15), got {probe_z_nuis['r2_by_name']}"
    )

    # 3. Residual context u accurately encodes the episode's static visual background nuisance
    u_flat = u.reshape(u.shape[0], u.shape[1], -1)
    probe_u_nuis = fit_linear_state_probe(
        u_flat,
        nuis["nuisance_seq"],
        feature_names=("lighting_ch0", "lighting_ch1", "grad_x", "grad_y"),
        seed=0,
    )
    assert probe_u_nuis["mean_r2"] > 0.90, (
        f"Expected high u -> nuisance R^2 > 0.90, got {probe_u_nuis['r2_by_name']}"
    )

    # 4. u is temporally stable within each episode relative to cross-episode variation
    intra_var = (u - u.mean(dim=1, keepdim=True)).pow(2).mean().item()
    inter_var = (u.mean(dim=1) - u.mean(dim=(0, 1))).pow(2).mean().item()
    assert intra_var < 0.05 * inter_var, (
        f"Expected u intra-episode var ({intra_var:.5f}) << inter-episode var ({inter_var:.5f})"
    )

    # 5. Faithful multi-step rollout consistency in z-only dynamics space
    lrc = evaluate_world_model_lrc(model, obs[:24], actions[:24], horizon=5)
    assert lrc["mean_lrc"] < 0.20, f"Expected low LRC < 0.20, got {lrc['mean_lrc']:.4f}"


def test_plan_cem_z_only_isolation_and_navigation(
    trained_lrc_jepa_bundle: tuple[
        MultiTimescalePointMassEnv,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        LRCJEPA,
        dict[str, list[float]],
    ],
) -> None:
    """plan_cem_z_only never calls context_extractor/decoder and navigates cleanly across backgrounds."""
    env, _, _, model, _ = trained_lrc_jepa_bundle

    # Construct 12 held-out reachable planning tasks (horizon=6) with DIFFERENT static backgrounds
    # between start and goal frames to test true cross-background z-only planning!
    horizon = 6
    eval_gen = torch.Generator().manual_seed(999)
    s0 = env.reset_states(12, generator=eval_gen)
    target_actions = torch.clamp(
        torch.randn((12, 2), generator=eval_gen) * 0.9,
        -env.cfg.max_action,
        env.cfg.max_action,
    )
    sg = s0.clone()
    for _ in range(horizon):
        sg = env.step(sg, target_actions, generator=eval_gen)

    eval_nuis_start = make_nuisance_background_obs(env, s0, seed=101)
    eval_nuis_goal = make_nuisance_background_obs(env, sg, seed=202)

    # Hook context_extractor and decoder to guarantee z-only encode/planning never invokes them
    calls = {"context": 0, "decoder": 0}
    h_ctx = model.context_extractor.register_forward_hook(
        lambda *_: calls.__setitem__("context", calls["context"] + 1)
    )
    h_dec = model.decoder.register_forward_hook(
        lambda *_: calls.__setitem__("decoder", calls["decoder"] + 1)
    )
    try:
        with torch.no_grad():
            z0 = model.encode(eval_nuis_start["obs"])
            zg = model.encode(eval_nuis_goal["obs"])

        plan = model.plan_cem_z_only(
            z0,
            zg,
            horizon=horizon,
            num_samples=64,
            num_iters=6,
            num_elites=12,
            action_bound=1.0,
            generator=torch.Generator().manual_seed(55),
        )
        # Also verify unbatched call with custom cost_fn
        plan_single = model.plan_cem_z_only(
            z0[0],
            zg[0],
            horizon=4,
            num_samples=32,
            num_iters=4,
            num_elites=8,
            action_bound=0.5,
            cost_fn=lambda zp, zt: (zp - zt).pow(2).sum(dim=-1, keepdim=True),
            generator=torch.Generator().manual_seed(88),
        )
    finally:
        h_ctx.remove()
        h_dec.remove()

    assert calls["context"] == 0, "z-only encode/planning must never invoke ResidualContextExtractor"
    assert calls["decoder"] == 0, "z-only encode/planning must never invoke CrossAttentionResidualDecoder"

    assert plan["actions"].shape == (12, horizon, 2)
    assert plan["predicted_latents"].shape == (12, horizon, model.latent_dim)
    assert plan["cost"].shape == (12,)
    assert plan["mean_actions"].shape == (12, horizon, 2)
    assert plan["actions"].abs().max() <= 1.0 + 1e-6

    assert plan_single["actions"].shape == (4, 2)
    assert plan_single["predicted_latents"].shape == (4, model.latent_dim)
    assert plan_single["cost"].ndim == 0
    assert plan_single["actions"].abs().max() <= 0.5 + 1e-6

    # Planned actions strictly reduce latent terminal distance compared to random actions
    rand_gen = torch.Generator().manual_seed(77)
    rand_actions = torch.rand((12, horizon, 2), generator=rand_gen) * 2.0 - 1.0
    with torch.no_grad():
        z_rand_final = model.rollout(z0, rand_actions)[:, -1, :]
        rand_latent_cost = torch.norm(z_rand_final - zg, dim=-1)
    assert float(plan["cost"].mean().item()) < 0.8 * float(rand_latent_cost.mean().item())

    # Execute planned vs random actions in the true physical environment
    def _rollout_env(start_states: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        s = start_states.clone()
        gen = torch.Generator().manual_seed(321)
        for t in range(acts.shape[1]):
            s = env.step(s, acts[:, t], generator=gen)
        return s

    init_pos_dist = float(torch.norm(s0[:, :2] - sg[:, :2], dim=-1).mean().item())
    final_plan = _rollout_env(s0, plan["actions"])
    final_rand = _rollout_env(s0, rand_actions)
    cem_pos_dist = float(torch.norm(final_plan[:, :2] - sg[:, :2], dim=-1).mean().item())
    rand_pos_dist = float(torch.norm(final_rand[:, :2] - sg[:, :2], dim=-1).mean().item())

    assert cem_pos_dist < init_pos_dist, (
        f"Expected z-only CEM to reduce goal distance: cem={cem_pos_dist:.4f} vs init={init_pos_dist:.4f}"
    )
    assert cem_pos_dist < rand_pos_dist, (
        f"Expected z-only CEM to beat random actions: cem={cem_pos_dist:.4f} vs rand={rand_pos_dist:.4f}"
    )
