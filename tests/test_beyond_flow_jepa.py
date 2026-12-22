"""Unit and numerical ablation tests for Flow-JEPA (arXiv:2608.29029)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.beyond_jepa.flow_jepa import (
    FlowJEPAConfig,
    FlowJEPAWorldModel,
    SinusoidalTimeEmbedding,
    TrajectoryVelocityField,
    add_ood_visual_distractors,
    benchmark_flow_jepa_vs_lewm,
    train_flow_jepa,
)
from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.sigreg import effective_rank
from jepa_frontier.t2g_lrc import POINT_MASS_STATE_NAMES, fit_linear_state_probe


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
def trained_flow_bundle() -> tuple[
    MultiTimescalePointMassEnv,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    FlowJEPAWorldModel,
    dict[str, list[float]],
]:
    """Train a compact FlowJEPAWorldModel on clean MultiTimescalePointMassEnv trajectories."""
    torch.manual_seed(7)
    env = MultiTimescalePointMassEnv()
    train_data = env.collect_trajectories(num_episodes=96, horizon=8, seed=11, render=True)
    eval_data = env.collect_trajectories(num_episodes=32, horizon=8, seed=101, render=True)
    cfg = FlowJEPAConfig(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        horizon=6,
        hidden_dim=64,
        time_embed_dim=48,
        num_blocks=2,
        sigreg_weight=0.25,
        num_slices=48,
        ode_steps=4,
        target_grad_scale=0.85,
        denoised_weight=0.75,
        consistency_weight=0.50,
    )
    model = FlowJEPAWorldModel(cfg)
    history = train_flow_jepa(
        model,
        train_data["obs"],
        train_data["actions"],
        steps=55,
        lr=3.5e-3,
        batch_size=32,
        seed=13,
    )
    model.eval()
    return env, train_data, eval_data, model, history


@pytest.fixture(scope="module")
def benchmark_results() -> dict[str, Any]:
    """Run matched-budget Flow-JEPA vs LeWM benchmark once for ablation assertions."""
    return benchmark_flow_jepa_vs_lewm(
        seed=42,
        train_episodes=96,
        eval_episodes=32,
        episode_horizon=8,
        plan_horizon=6,
        latent_dim=16,
        train_steps=56,
        batch_size=24,
        lr=3.5e-3,
        ood_severity=0.75,
        num_plan_tasks=10,
    )


def test_flow_jepa_shapes_and_sampling_modes() -> None:
    """Velocity field and ODE sampler preserve batched/unbatched, multi-sample, and variable horizons."""
    torch.manual_seed(0)
    time_emb = SinusoidalTimeEmbedding(embed_dim=32, out_dim=48)
    assert time_emb(torch.linspace(0.0, 1.0, 5)).shape == (5, 48)
    assert time_emb(torch.linspace(0.0, 1.0, 5).unsqueeze(-1)).shape == (5, 48)

    vf = TrajectoryVelocityField(
        latent_dim=16, action_dim=2, horizon=5, hidden_dim=48, time_embed_dim=32, num_blocks=2
    )
    x_tau = torch.randn(4, 5, 16)
    z0 = torch.randn(4, 16)
    actions = torch.randn(4, 5, 2)
    assert vf(x_tau, torch.tensor(0.5), z0, actions).shape == (4, 5, 16)
    assert vf(x_tau, torch.rand(4), z0, actions).shape == (4, 5, 16)
    assert vf(x_tau, torch.rand(4, 1), z0, actions).shape == (4, 5, 16)

    cfg = FlowJEPAConfig(latent_dim=16, action_dim=2, horizon=5, hidden_dim=48, num_slices=32)
    model = FlowJEPAWorldModel(cfg)

    # Single and multi-sample batched rollouts
    gen = torch.Generator().manual_seed(42)
    traj_1 = model.sample_trajectory(z0, actions, num_steps=4, num_samples=1, generator=gen)
    assert traj_1.shape == (4, 5, 16)

    traj_k = model.sample_trajectory(z0, actions, num_steps=4, num_samples=5, generator=gen)
    assert traj_k.shape == (4, 5, 5, 16)
    # Stochastic Gaussian prior produces genuine sample diversity
    assert traj_k.std(dim=1).mean().item() > 1e-3

    # Deterministic zero prior ('mean' mode) yields identical trajectories across samples
    traj_mean = model.sample_trajectory(
        z0, actions, num_steps=4, num_samples=3, prior_mode="mean"
    )
    assert traj_mean.shape == (4, 3, 5, 16)
    assert torch.allclose(traj_mean[:, 0], traj_mean[:, 1], atol=1e-6)

    # Unbatched, shorter, longer (chunked), and zero-horizon rollouts
    assert model.sample_trajectory(z0[0], actions[0], num_steps=2, num_samples=1).shape == (5, 16)
    assert model.sample_trajectory(z0[0], actions[0], num_steps=2, num_samples=3).shape == (3, 5, 16)
    assert model.sample_trajectory(z0, actions[:, :3], num_steps=2).shape == (4, 3, 16)
    assert model.sample_trajectory(z0, torch.randn(4, 9, 2), num_steps=2).shape == (4, 9, 16)
    assert model.sample_trajectory(z0, torch.randn(4, 0, 2), num_steps=2).shape == (4, 0, 16)
    assert model.rollout(z0, actions).shape == (4, 5, 16)


def test_velocity_field_and_world_model_gradients() -> None:
    """compute_loss combines flow, denoised, SIGReg, and consistency terms with finite non-zero grads."""
    torch.manual_seed(1)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=12, horizon=6, seed=2, render=True)

    cfg = FlowJEPAConfig(
        latent_dim=16,
        action_dim=2,
        horizon=4,
        hidden_dim=48,
        time_embed_dim=32,
        num_blocks=2,
        sigreg_weight=0.2,
        num_slices=32,
        denoised_weight=0.5,
        consistency_weight=0.3,
    )
    model = FlowJEPAWorldModel(cfg)
    out = model.compute_loss(
        data["obs"],
        data["actions"],
        generator=torch.Generator().manual_seed(99),
    )

    assert set(out.keys()) == {
        "loss",
        "flow_loss",
        "denoised_loss",
        "sigreg_loss",
        "consistency_loss",
        "embeddings",
    }
    assert out["embeddings"].shape == (12, 7, 16)
    expected_total = (
        out["flow_loss"]
        + cfg.denoised_weight * out["denoised_loss"]
        + cfg.sigreg_weight * out["sigreg_loss"]
        + cfg.consistency_weight * out["consistency_loss"]
    )
    assert torch.allclose(out["loss"], expected_total, atol=1e-6)

    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_flow_jepa_training_and_sigreg_rank_preservation(
    trained_flow_bundle: tuple[
        MultiTimescalePointMassEnv,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        FlowJEPAWorldModel,
        dict[str, list[float]],
    ],
) -> None:
    """Flow-JEPA training lowers rectified-flow and SIGReg losses while preserving full-rank structure."""
    _, train_data, eval_data, model, history = trained_flow_bundle

    assert len(history["loss"]) == 55
    for key in ("loss", "flow_loss", "denoised_loss", "sigreg_loss", "consistency_loss"):
        assert all(torch.isfinite(torch.tensor(v)) for v in history[key])

    early_flow = sum(history["flow_loss"][:3]) / 3.0
    late_flow = sum(history["flow_loss"][-5:]) / 5.0
    assert late_flow < 0.75 * early_flow, (
        f"Expected flow_loss to decrease substantially: early={early_flow:.4f}, late={late_flow:.4f}"
    )

    early_sigreg = sum(history["sigreg_loss"][:3]) / 3.0
    late_sigreg = sum(history["sigreg_loss"][-5:]) / 5.0
    assert late_sigreg < 0.35 * early_sigreg, (
        f"Expected sigreg_loss to drop sharply: early={early_sigreg:.2f}, late={late_sigreg:.2f}"
    )

    with torch.no_grad():
        z_train = model.encode(train_data["obs"])
        z_eval = model.encode(eval_data["obs"])
        rank = effective_rank(z_eval.reshape(-1, model.latent_dim))
        std = z_eval.reshape(-1, model.latent_dim).std(dim=0).mean().item()

    assert rank > 5.0, f"Expected non-collapsed effective rank > 5.0, got {rank:.2f}"
    assert std > 0.55, f"Expected near-unit latent std > 0.55, got {std:.3f}"

    probe = fit_linear_state_probe(
        z_train,
        train_data["states"],
        eval_latents=z_eval,
        eval_states=eval_data["states"],
        feature_names=POINT_MASS_STATE_NAMES,
    )
    r2_pos = 0.5 * (probe["r2_by_name"]["x"] + probe["r2_by_name"]["y"])
    assert r2_pos > 0.90, f"Expected high linear position probe R^2 > 0.90, got {r2_pos:.3f}"


def test_ode_integration_step_convergence(
    trained_flow_bundle: tuple[
        MultiTimescalePointMassEnv,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        FlowJEPAWorldModel,
        dict[str, list[float]],
    ],
) -> None:
    """Increasing ODE steps N=1 -> 4 -> 8 improves trajectory fidelity and converges to fine ODE solution."""
    _, _, eval_data, model, _ = trained_flow_bundle
    h = model.horizon
    obs_clean = eval_data["obs"][:, : h + 1]
    actions = eval_data["actions"][:, :h]
    obs_ood = add_ood_visual_distractors(obs_clean, severity=0.65, seed=202)

    with torch.no_grad():
        z_clean = model.encode(obs_clean)
        z_ood = model.encode(obs_ood)
        z_target = z_clean[:, 1 : h + 1]

        # Fine-grained ODE reference (N=32) from identical Gaussian initial noise
        z_ref_32 = model.sample_trajectory(
            z_clean[:, 0],
            actions,
            num_steps=32,
            num_samples=4,
            prior_mode="gaussian",
            generator=torch.Generator().manual_seed(777),
        )

        ref_errs: dict[int, float] = {}
        clean_mses: dict[int, float] = {}
        ood_mses: dict[int, float] = {}
        for n_steps in (1, 4, 8):
            pred_c = model.sample_trajectory(
                z_clean[:, 0],
                actions,
                num_steps=n_steps,
                num_samples=4,
                prior_mode="gaussian",
                generator=torch.Generator().manual_seed(777),
            )
            pred_o = model.sample_trajectory(
                z_ood[:, 0],
                actions,
                num_steps=n_steps,
                num_samples=4,
                prior_mode="gaussian",
                generator=torch.Generator().manual_seed(778),
            )
            ref_errs[n_steps] = F.mse_loss(pred_c, z_ref_32).item()
            clean_mses[n_steps] = F.mse_loss(pred_c.mean(dim=1), z_target).item()
            ood_mses[n_steps] = F.mse_loss(pred_o.mean(dim=1), z_target).item()

    # Strict ODE discretization convergence: err(8) < err(4) < err(1)
    assert ref_errs[8] < ref_errs[4] < ref_errs[1], f"Expected strict ODE convergence, got {ref_errs}"
    assert ref_errs[8] < 0.05 * ref_errs[1], f"Expected sharp ODE convergence, got {ref_errs}"

    # Ground-truth rollout fidelity improves clearly from N=1 to N=4 and N=8
    assert clean_mses[4] < 0.65 * clean_mses[1], f"Expected N=4 << N=1 clean MSE, got {clean_mses}"
    assert clean_mses[8] <= clean_mses[4] + 1e-2, f"Expected N=8 to maintain/improve clean MSE, got {clean_mses}"
    assert ood_mses[4] < 0.70 * ood_mses[1], f"Expected N=4 << N=1 OOD MSE, got {ood_mses}"
    assert ood_mses[8] <= ood_mses[4] + 1e-2, f"Expected N=8 to maintain/improve OOD MSE, got {ood_mses}"


def test_deterministic_seed_reproducibility() -> None:
    """Fixed seeds produce bit-for-bit reproducible loss, sampling, planning, distractors, and training."""
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=12, horizon=6, seed=5, render=True)

    # 1. OOD distractors determinism
    ood_a = add_ood_visual_distractors(data["obs"], severity=0.6, seed=123)
    ood_b = add_ood_visual_distractors(data["obs"], severity=0.6, seed=123)
    assert torch.equal(ood_a, ood_b)

    # 2. Training determinism
    cfg = FlowJEPAConfig(latent_dim=12, action_dim=2, horizon=4, hidden_dim=32, num_slices=16)
    torch.manual_seed(33)
    m1 = FlowJEPAWorldModel(cfg)
    h1 = train_flow_jepa(m1, data["obs"], data["actions"], steps=5, batch_size=8, seed=77)

    torch.manual_seed(33)
    m2 = FlowJEPAWorldModel(cfg)
    h2 = train_flow_jepa(m2, data["obs"], data["actions"], steps=5, batch_size=8, seed=77)

    assert h1["loss"] == pytest.approx(h2["loss"], abs=1e-6)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)

    # 3. Loss, ODE trajectory sampling, and CEM planning determinism
    m1.eval()
    loss_a = m1.compute_loss(data["obs"], data["actions"], generator=torch.Generator().manual_seed(9))
    loss_b = m1.compute_loss(data["obs"], data["actions"], generator=torch.Generator().manual_seed(9))
    assert torch.equal(loss_a["loss"], loss_b["loss"])

    z0 = m1.encode(data["obs"][:4, 0])
    act = data["actions"][:4, :4]
    s_a = m1.sample_trajectory(z0, act, num_steps=4, num_samples=3, generator=torch.Generator().manual_seed(11))
    s_b = m1.sample_trajectory(z0, act, num_steps=4, num_samples=3, generator=torch.Generator().manual_seed(11))
    assert torch.equal(s_a, s_b)

    plan_a = m1.plan_flow_cem(
        data["obs"][:2, 0],
        data["obs"][:2, 4],
        horizon=4,
        num_candidates=16,
        num_elites=4,
        num_iters=3,
        ode_steps=2,
        num_samples=2,
        generator=torch.Generator().manual_seed(21),
    )
    plan_b = m1.plan_flow_cem(
        data["obs"][:2, 0],
        data["obs"][:2, 4],
        horizon=4,
        num_candidates=16,
        num_elites=4,
        num_iters=3,
        ode_steps=2,
        num_samples=2,
        generator=torch.Generator().manual_seed(21),
    )
    assert torch.equal(plan_a["actions"], plan_b["actions"])
    assert torch.equal(plan_a["cost"], plan_b["cost"])


def test_add_ood_visual_distractors_preserves_agent_blob() -> None:
    """OOD visual distractors scale monotonically with severity without moving the agent blob."""
    env = MultiTimescalePointMassEnv()
    states = env.reset_states(32, generator=torch.Generator().manual_seed(42))
    obs = env.render_pixels(states)  # (32, 2, 16, 16)

    # Zero severity is exact identity
    assert torch.equal(add_ood_visual_distractors(obs, severity=0.0, seed=0), obs)

    # Works on 3D single frame, 4D batch, and 5D sequence
    assert add_ood_visual_distractors(obs[0], severity=0.5, seed=1).shape == (2, 16, 16)
    assert add_ood_visual_distractors(obs.unsqueeze(1), severity=0.5, seed=1).shape == (32, 1, 2, 16, 16)

    # Perturbation norm increases monotonically with severity
    d_low = (add_ood_visual_distractors(obs, severity=0.2, seed=7) - obs).pow(2).mean().item()
    d_mid = (add_ood_visual_distractors(obs, severity=0.6, seed=7) - obs).pow(2).mean().item()
    d_hi = (add_ood_visual_distractors(obs, severity=1.0, seed=7) - obs).pow(2).mean().item()
    assert 0.0 < d_low < d_mid < d_hi

    # Peak pixel of channel 0 (agent blob center) stays intact under moderate OOD shift
    ood = add_ood_visual_distractors(obs, severity=0.5, seed=9)
    clean_flat = obs[:, 0].reshape(32, -1)
    ood_flat = ood[:, 0].reshape(32, -1)
    clean_idx = clean_flat.argmax(dim=-1)
    ood_idx = ood_flat.argmax(dim=-1)
    clean_y, clean_x = clean_idx // 16, clean_idx % 16
    ood_y, ood_x = ood_idx // 16, ood_idx % 16
    pixel_shift = torch.maximum((clean_y - ood_y).abs(), (clean_x - ood_x).abs())
    assert (pixel_shift <= 1).float().mean().item() >= 0.90


def test_flow_cem_planning_beats_random_and_supports_stochastic_uncertainty(
    trained_flow_bundle: tuple[
        MultiTimescalePointMassEnv,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        FlowJEPAWorldModel,
        dict[str, list[float]],
    ],
) -> None:
    """Flow-CEM reduces physical goal distance vs random policy and supports unbatched/stochastic modes."""
    env, _, _, model, _ = trained_flow_bundle
    horizon = model.horizon

    gen = torch.Generator().manual_seed(555)
    start_states = env.reset_states(12, generator=gen)
    target_actions = torch.clamp(
        torch.randn((12, 2), generator=gen) * 0.9, -env.cfg.max_action, env.cfg.max_action
    )
    goal_states = start_states.clone()
    for _ in range(horizon):
        goal_states = env.step(goal_states, target_actions, generator=gen)

    obs_start = env.render_pixels(start_states)
    obs_goal = env.render_pixels(goal_states)

    plan = model.plan_flow_cem(
        obs_start,
        obs_goal,
        horizon=horizon,
        num_candidates=48,
        num_elites=10,
        num_iters=5,
        ode_steps=4,
        num_samples=2,
        action_bound=1.0,
        prior_mode="gaussian",
        prior_std=0.35,
        risk_aversion=0.1,
        generator=torch.Generator().manual_seed(666),
    )

    assert plan["actions"].shape == (12, horizon, 2)
    assert plan["predicted_latents"].shape == (12, horizon, model.latent_dim)
    assert plan["trajectory_samples"].shape == (12, 2, horizon, model.latent_dim)
    assert plan["trajectory_std"].shape == (12, horizon, model.latent_dim)
    assert plan["cost"].shape == (12,)
    assert plan["mean_actions"].shape == (12, horizon, 2)
    assert torch.all(plan["actions"].abs() <= 1.0 + 1e-6)
    assert plan["trajectory_std"].mean().item() > 0.0

    # Execute planned vs random actions in true physics environment
    rand_actions = (
        torch.rand((12, horizon, 2), generator=torch.Generator().manual_seed(777)) * 2.0 - 1.0
    )
    cem_states = start_states.clone()
    rand_states = start_states.clone()
    g1 = torch.Generator().manual_seed(888)
    g2 = torch.Generator().manual_seed(888)
    for t in range(horizon):
        cem_states = env.step(cem_states, plan["actions"][:, t], generator=g1)
        rand_states = env.step(rand_states, rand_actions[:, t], generator=g2)

    init_dist = torch.norm(start_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()
    cem_dist = torch.norm(cem_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()
    rand_dist = torch.norm(rand_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()

    assert cem_dist < init_dist, f"CEM ({cem_dist:.3f}) should reduce initial distance ({init_dist:.3f})"
    assert cem_dist < rand_dist, f"CEM ({cem_dist:.3f}) should beat random policy ({rand_dist:.3f})"

    # Unbatched call
    single_plan = model.plan_flow_cem(
        obs_start[0],
        obs_goal[0],
        horizon=4,
        num_candidates=24,
        num_elites=6,
        num_iters=3,
        ode_steps=2,
        num_samples=1,
        action_bound=0.75,
        prior_mode="mean",
        generator=torch.Generator().manual_seed(999),
    )
    assert single_plan["actions"].shape == (4, 2)
    assert single_plan["predicted_latents"].shape == (4, model.latent_dim)
    assert single_plan["cost"].ndim == 0
    assert torch.all(single_plan["actions"].abs() <= 0.75 + 1e-6)


def test_ood_robustness_advantage_flow_jepa_vs_lewm(
    benchmark_results: dict[str, Any],
) -> None:
    """Flow-JEPA demonstrates clear OOD rollout & representation robustness over deterministic LeWM."""
    flow = benchmark_results["flow_jepa"]
    lewm = benchmark_results["lewm"]
    ode = benchmark_results["ode_scaling"]
    rand = benchmark_results["random_baseline"]

    # Clean representation quality and anti-collapse rank for both models
    assert flow["clean_probe_r2_pos"] > 0.92
    assert lewm["clean_probe_r2_pos"] > 0.92
    assert flow["effective_rank"] > 5.0
    assert lewm["effective_rank"] > 5.0

    # OOD robustness advantages of Flow-JEPA over deterministic 1-step LeWM
    assert flow["ood_rollout_mse"] < lewm["ood_rollout_mse"], (
        f"Expected Flow-JEPA OOD rollout MSE ({flow['ood_rollout_mse']:.4f}) "
        f"< LeWM ({lewm['ood_rollout_mse']:.4f})"
    )
    assert flow["ood_rollout_norm_mse"] < lewm["ood_rollout_norm_mse"], (
        f"Expected Flow-JEPA normalized OOD rollout MSE ({flow['ood_rollout_norm_mse']:.4f}) "
        f"< LeWM ({lewm['ood_rollout_norm_mse']:.4f})"
    )
    assert flow["ood_encoder_drift"] < lewm["ood_encoder_drift"], (
        f"Expected Flow-JEPA OOD encoder drift ({flow['ood_encoder_drift']:.4f}) "
        f"< LeWM ({lewm['ood_encoder_drift']:.4f})"
    )
    assert flow["ood_probe_r2_pos"] > lewm["ood_probe_r2_pos"], (
        f"Expected Flow-JEPA OOD position R^2 ({flow['ood_probe_r2_pos']:.4f}) "
        f"> LeWM ({lewm['ood_probe_r2_pos']:.4f})"
    )

    # OOD CEM planning beats random baseline
    assert flow["ood_plan_final_dist"] < rand["rand_final_dist"]
    assert flow["clean_plan_final_dist"] < rand["rand_final_dist"]

    # Test-time compute scaling across ODE steps N = 1 -> 4 -> 8
    assert ode["clean_mse"][4] < ode["clean_mse"][1]
    assert ode["ood_mse"][4] < ode["ood_mse"][1]
    assert ode["ref_32_mse"][8] < ode["ref_32_mse"][4] < ode["ref_32_mse"][1]


def test_flow_jepa_error_handling() -> None:
    """Invalid configs, tensor shapes, and hyperparameters raise informative ValueErrors."""
    # Config validation
    with pytest.raises(ValueError):
        FlowJEPAConfig(latent_dim=0)
    with pytest.raises(ValueError):
        FlowJEPAConfig(horizon=0)
    with pytest.raises(ValueError):
        FlowJEPAConfig(ode_steps=0)
    with pytest.raises(ValueError):
        FlowJEPAConfig(sigreg_weight=-0.1)
    with pytest.raises(ValueError):
        FlowJEPAConfig(target_grad_scale=1.5)
    with pytest.raises(ValueError):
        FlowJEPAConfig(time_sampling="cosine")

    # Velocity field validation
    vf = TrajectoryVelocityField(latent_dim=8, action_dim=2, horizon=4, hidden_dim=32)
    with pytest.raises(ValueError):
        vf(torch.randn(2, 5, 8), torch.rand(2), torch.randn(2, 8), torch.randn(2, 4, 2))
    with pytest.raises(ValueError):
        vf(torch.randn(2, 4, 8), torch.rand(3), torch.randn(2, 8), torch.randn(2, 4, 2))
    with pytest.raises(ValueError):
        vf(torch.randn(2, 4, 8), torch.rand(2), torch.randn(2, 8), torch.randn(2, 4, 3))

    # World model validation
    model = FlowJEPAWorldModel(FlowJEPAConfig(latent_dim=8, action_dim=2, horizon=4, num_slices=16))
    with pytest.raises(ValueError):
        model.compute_loss(torch.randn(4, 5, 2, 16, 16), torch.randn(4, 5, 2))
    with pytest.raises(ValueError):
        # T=3 < horizon=4
        model.compute_loss(torch.randn(4, 4, 2, 16, 16), torch.randn(4, 3, 2))
    with pytest.raises(ValueError):
        model.sample_trajectory(torch.randn(2, 8), torch.randn(2, 4, 2), num_steps=0)
    with pytest.raises(ValueError):
        model.sample_trajectory(torch.randn(2, 8), torch.randn(2, 4, 2), num_samples=0)
    with pytest.raises(ValueError):
        model.sample_trajectory(torch.randn(2, 8), torch.randn(2, 4, 2), prior_mode="uniform")
    with pytest.raises(ValueError):
        model.plan_flow_cem(torch.randn(2, 2, 16, 16), torch.randn(2, 2, 16, 16), horizon=0)
    with pytest.raises(ValueError):
        model.plan_flow_cem(torch.randn(2, 2, 16, 16), torch.randn(3, 2, 16, 16), horizon=4)

    # Distractor and training loop validation
    with pytest.raises(ValueError):
        add_ood_visual_distractors(torch.randn(16, 16), severity=0.5)
    with pytest.raises(ValueError):
        add_ood_visual_distractors(torch.randn(2, 16, 16), severity=-0.1)
    with pytest.raises(ValueError):
        train_flow_jepa(model, torch.randn(4, 5, 2, 16, 16), torch.randn(4, 4, 2), steps=0)
    with pytest.raises(ValueError):
        train_flow_jepa(model, torch.randn(1, 5, 2, 16, 16), torch.randn(1, 4, 2), steps=2)
