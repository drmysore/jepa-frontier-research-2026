"""Tests for Semigroup-JEPA (SG-JEPA), Fork-JEPA, and Causal-JEPA (C-JEPA).

Covers:
1. SemigroupPredictor variable-horizon shapes, identity element, and rollouts
2. Semigroup associativity defect reduction under direct optimization
3. Fork-JEPA counterfactual action-branch contrast loss properties and gradients
4. CausalSlotEncoder Slot Attention shapes, object-level masking, and gradient flow
5. Forked distractor dataset structure and counterfactual exogenous invariance
6. SemigroupForkWorldModel end-to-end loss & gradients (PixelEncoder & CausalSlotEncoder)
7. Matched-budget benchmark: LRC@8 rollout drift reduction vs Standard 1-Step JEPA
8. Matched-budget benchmark: Semigroup associativity & direct-vs-1step consistency
9. Matched-budget benchmark: Fork-JEPA counterfactual action ranking & distractor suppression
10. Reproducibility & determinism under fixed seeds
11. Edge cases and input validation
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.beyond_jepa.semigroup_fork_jepa import (
    CausalSlotEncoder,
    SemigroupForkWorldModel,
    SemigroupPredictor,
    benchmark_semigroup_fork_vs_standard,
    collect_forked_distractor_dataset,
    fork_action_contrast_loss,
    train_semigroup_fork_model,
)
from jepa_frontier.env import MultiTimescalePointMassEnv


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> None:
    """Avoid OpenMP thread-contention overhead on small CPU tensors during tests."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


@pytest.fixture(scope="module")
def benchmark_results() -> dict:
    """Run the matched-budget benchmark once for all benchmark assertion tests."""
    return benchmark_semigroup_fork_vs_standard(seed=42)


# ---------------------------------------------------------------------------
# 1. SemigroupPredictor shapes, identity element, and rollout modes
# ---------------------------------------------------------------------------


def test_semigroup_predictor_shapes_identity_and_rollouts() -> None:
    torch.manual_seed(0)
    pred = SemigroupPredictor(latent_dim=16, action_dim=2, hidden_dim=32)
    z = torch.randn(4, 16)

    # Semigroup identity P_0(z) == z
    empty_a = torch.zeros(4, 0, 2)
    assert torch.equal(pred(z, empty_a), z)

    # Single-step 2D action convenience matches explicit delta=1 chunk
    a1 = torch.randn(4, 2)
    assert torch.allclose(pred(z, a1), pred(z, a1.unsqueeze(1)), atol=1e-6)

    # Variable horizons delta = 1, 2, 4, 8
    for delta in (1, 2, 4, 8):
        out = pred(z, torch.randn(4, delta, 2))
        assert out.shape == (4, 16)
        assert torch.isfinite(out).all()

    # Batched and unbatched rollout_1step and rollout_direct
    actions = torch.randn(4, 6, 2)
    r1 = pred.rollout_1step(z, actions)
    rd = pred.rollout_direct(z, actions)
    assert r1.shape == (4, 6, 16)
    assert rd.shape == (4, 6, 16)
    # Step 1 of direct and 1-step rollout must be identical
    assert torch.allclose(r1[:, 0], rd[:, 0], atol=1e-6)

    r1_unbatched = pred.rollout_1step(z[0], actions[0])
    rd_unbatched = pred.rollout_direct(z[0], actions[0])
    assert r1_unbatched.shape == (6, 16)
    assert rd_unbatched.shape == (6, 16)
    assert torch.allclose(r1_unbatched, r1[0], atol=1e-6)
    assert torch.allclose(rd_unbatched, rd[0], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Semigroup associativity optimization reduces ||P_{4+4} - P_4 o P_4||^2
# ---------------------------------------------------------------------------


def test_semigroup_associativity_loss_reduction() -> None:
    torch.manual_seed(7)
    pred = SemigroupPredictor(latent_dim=16, action_dim=2, hidden_dim=48)
    # Use larger initial weights so initial associativity defect is clearly non-trivial
    with torch.no_grad():
        pred.transition_mlp[-1].weight.mul_(4.0)
        pred.action_linear_skip.weight.mul_(4.0)

    z0 = torch.randn(24, 16)
    actions = torch.randn(24, 8, 2).clamp(-1.0, 1.0)

    init_defect = pred.semigroup_consistency_loss(z0, actions, split_k=4).item()
    assert init_defect > 1e-3

    opt = torch.optim.AdamW(pred.parameters(), lr=5e-3)
    for _ in range(45):
        opt.zero_grad()
        loss = (
            pred.semigroup_consistency_loss(z0, actions, split_k=4)
            + pred.semigroup_consistency_loss(z0, actions[:, :4], split_k=2)
        )
        loss.backward()
        opt.step()

    final_defect = pred.semigroup_consistency_loss(z0, actions, split_k=4).item()
    assert final_defect < 0.1 * init_defect
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pred.parameters())


# ---------------------------------------------------------------------------
# 3. Fork-JEPA counterfactual action-branch contrastive loss
# ---------------------------------------------------------------------------


def test_fork_action_contrast_loss_properties_and_gradients() -> None:
    torch.manual_seed(11)
    b, d, a_dim = 12, 16, 2
    z_t = torch.randn(b, d, requires_grad=True)
    a1 = torch.randn(b, a_dim)
    a2 = a1 + torch.tensor([1.0, -0.5])

    # Exact match with large enough action separation -> tiny/zero loss
    shift = torch.randn(b, d)
    shift = F.normalize(shift, dim=-1) * 3.0
    z_n1 = (z_t.detach() + shift).requires_grad_(True)
    z_n2 = (z_t.detach() - shift).requires_grad_(True)
    p1 = z_n1.detach().clone().requires_grad_(True)
    p2 = z_n2.detach().clone().requires_grad_(True)

    aligned_loss = fork_action_contrast_loss(z_t, a1, a2, z_n1, z_n2, p1, p2, margin_scale=0.5)
    assert aligned_loss.item() < 1e-4

    # Collapsed predictor (pred_1 == pred_2, washing out action) must incur a large penalty
    p_collapsed = z_t.detach().clone().requires_grad_(True)
    collapsed_loss = fork_action_contrast_loss(
        z_t, a1, a2, z_n1, z_n2, p_collapsed, p_collapsed, margin_scale=0.5
    )
    assert collapsed_loss.item() > aligned_loss.item() + 0.5

    # Reversed predicted displacement direction must have higher loss than aligned direction
    p1_rev = z_n2.detach().clone()
    p2_rev = z_n1.detach().clone()
    reversed_loss = fork_action_contrast_loss(
        z_t, a1, a2, z_n1, z_n2, p1_rev, p2_rev, margin_scale=0.5
    )
    assert reversed_loss.item() > aligned_loss.item() + 0.5

    # Gradient flow check (including collapsed zero-displacement point)
    collapsed_loss.backward()
    assert z_t.grad is not None and torch.isfinite(z_t.grad).all()
    assert z_n1.grad is not None and torch.isfinite(z_n1.grad).all()
    assert p_collapsed.grad is not None and torch.isfinite(p_collapsed.grad).all()

    # Identical actions a1 == a2 with matching predictions -> strictly zero loss & finite grad
    z0 = torch.randn(4, d, requires_grad=True)
    p_same = z0.clone()
    zero_loss = fork_action_contrast_loss(z0, a1[:4], a1[:4], z0, z0, p_same, p_same, margin_scale=1.0)
    assert zero_loss.item() == pytest.approx(0.0, abs=1e-7)
    zero_loss.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()


# ---------------------------------------------------------------------------
# 4. CausalSlotEncoder (C-JEPA) Slot Attention & object-level masking
# ---------------------------------------------------------------------------


def test_causal_slot_encoder_shapes_attention_and_mask_gradients() -> None:
    torch.manual_seed(19)
    enc = CausalSlotEncoder(
        in_channels=2,
        num_slots=4,
        slot_dim=16,
        iters=2,
        action_dim=2,
        latent_dim=16,
    )
    obs = torch.randn(4, 3, 2, 16, 16)
    actions = torch.randn(4, 2, 2)

    slots, attn = enc.encode_slots(obs, return_attn=True)
    assert slots.shape == (4, 3, 4, 16)
    assert attn.shape == (4, 3, 4, 4, 4)
    assert torch.isfinite(slots).all()
    assert (attn >= 0.0).all()
    # Attention weights per slot sum to 1 across spatial cells
    assert torch.allclose(attn.sum(dim=(-1, -2)), torch.ones(4, 3, 4), atol=1e-5)

    flat_z = enc(obs)
    assert flat_z.shape == (4, 3, 16)

    # Object-level causal mask loss (random mask + explicit mask)
    gen = torch.Generator().manual_seed(5)
    loss_rand = enc.object_level_mask_loss(slots[:, :-1], actions, slots[:, 1:], generator=gen)
    assert loss_rand.ndim == 0 and torch.isfinite(loss_rand) and loss_rand.item() > 0.0

    explicit_mask = torch.tensor([[True, False, True, False]] * 8).reshape(4, 2, 4)
    loss_explicit = enc.object_level_mask_loss(
        slots[:, :-1], actions, slots[:, 1:], mask=explicit_mask
    )
    assert torch.isfinite(loss_explicit) and loss_explicit.item() > 0.0

    # All-False mask edge case returns 0 cleanly without NaN
    empty_mask = torch.zeros(4, 2, 4, dtype=torch.bool)
    loss_empty = enc.object_level_mask_loss(slots[:, :-1], actions, slots[:, 1:], mask=empty_mask)
    assert loss_empty.item() == pytest.approx(0.0, abs=1e-7)

    # End-to-end gradient flow into both slot encoder & masked dynamics predictor
    enc.zero_grad()
    total = loss_rand + flat_z.pow(2).mean()
    total.backward()
    for name, param in enc.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


# ---------------------------------------------------------------------------
# 5. Forked distractor dataset structure & counterfactual exogenous invariance
# ---------------------------------------------------------------------------


def test_collect_forked_distractor_dataset_structure_and_counterfactual_invariance() -> None:
    env = MultiTimescalePointMassEnv()
    ds = collect_forked_distractor_dataset(
        env, num_episodes=10, horizon=8, distractor_strength=0.6, seed=13
    )

    assert ds["states"].shape == (10, 9, 6)
    assert ds["actions"].shape == (10, 8, 2)
    assert ds["obs"].shape == (10, 9, 2, 16, 16)
    assert ds["distractor_states"].shape == (10, 9, 4)

    n_f = ds["fork_obs_t"].shape[0]
    assert n_f == 10 * 4
    assert ds["fork_a1"].shape == (n_f, 2)
    assert ds["fork_a2"].shape == (n_f, 2)
    assert ds["fork_obs_next_1"].shape == (n_f, 2, 16, 16)
    assert ds["fork_obs_next_2"].shape == (n_f, 2, 16, 16)

    # Counterfactual branch actions must be meaningfully distinct
    act_sep = torch.linalg.norm(ds["fork_a1"] - ds["fork_a2"], dim=-1)
    assert (act_sep > 0.1).all()

    # Exogenous fast nuisance angle (cos theta, sin theta) must match identically across fork branches
    assert torch.allclose(
        ds["fork_states_next_1"][:, 4:6], ds["fork_states_next_2"][:, 4:6], atol=1e-6
    )
    # Controllable agent states must differ between counterfactual branches
    agent_diff = torch.linalg.norm(
        ds["fork_states_next_1"][:, :2] - ds["fork_states_next_2"][:, :2], dim=-1
    )
    assert agent_diff.mean().item() > 1e-3

    # Zero distractor strength reduces cleanly to env.render_pixels
    ds_clean = collect_forked_distractor_dataset(
        env, num_episodes=4, horizon=4, distractor_strength=0.0, seed=13
    )
    assert torch.allclose(ds_clean["obs"], env.render_pixels(ds_clean["states"]), atol=1e-6)


# ---------------------------------------------------------------------------
# 6. SemigroupForkWorldModel end-to-end loss & gradients (pixel and slot modes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_causal_slots", [False, True])
def test_semigroup_fork_world_model_pixel_and_slot_modes_grad_flow(use_causal_slots: bool) -> None:
    torch.manual_seed(23)
    env = MultiTimescalePointMassEnv()
    ds = collect_forked_distractor_dataset(env, num_episodes=8, horizon=8, seed=23)

    model = SemigroupForkWorldModel(
        latent_dim=16,
        use_causal_slots=use_causal_slots,
        num_slots=4,
        slot_dim=16,
        slot_iters=2,
        num_slices=32,
    )
    fork_batch = {
        "obs_t": ds["fork_obs_t"][:8],
        "a1": ds["fork_a1"][:8],
        "a2": ds["fork_a2"][:8],
        "obs_next_1": ds["fork_obs_next_1"][:8],
        "obs_next_2": ds["fork_obs_next_2"][:8],
    }

    out = model.compute_loss(ds["obs"], ds["actions"], fork_batch=fork_batch)
    for key in ("loss", "pred_loss", "sigreg_loss", "semigroup_loss", "fork_loss", "slot_mask_loss"):
        assert key in out and torch.isfinite(out[key])
    assert out["embeddings"].shape == (8, 9, 16)
    if use_causal_slots:
        assert out["slot_mask_loss"].item() > 0.0
    else:
        assert out["slot_mask_loss"].item() == 0.0

    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


# ---------------------------------------------------------------------------
# 7-9. Matched-Budget Benchmark Verification (LRC, Semigroup, Fork, C-JEPA)
# ---------------------------------------------------------------------------


def test_benchmark_lrc_rollout_drift_reduction_vs_1step_jepa(benchmark_results: dict) -> None:
    std = benchmark_results["standard_1step_jepa"]
    sgf = benchmark_results["semigroup_fork_jepa"]
    slot = benchmark_results["causal_slot_jepa"]
    cmp = benchmark_results["comparisons"]

    # Semigroup-Fork must dramatically reduce multi-step LRC rollout drift at h=8
    assert sgf["lrc_h8"] < 0.5 * std["lrc_h8"]
    assert cmp["lrc_h8_reduction_factor"] > 2.0
    assert sgf["lrc_mean"] < std["lrc_mean"]

    # Causal-Slot ablation must also outperform Standard 1-Step JEPA on LRC@8
    assert slot["lrc_h8"] < std["lrc_h8"]


def test_benchmark_semigroup_associativity_and_direct_consistency(benchmark_results: dict) -> None:
    std = benchmark_results["standard_1step_jepa"]
    sgf = benchmark_results["semigroup_fork_jepa"]
    slot = benchmark_results["causal_slot_jepa"]
    cmp = benchmark_results["comparisons"]

    # Semigroup associativity defect ||P_{4+4} - P_4 o P_4||^2 drops sharply
    assert sgf["semigroup_defect_mse"] < 0.5 * std["semigroup_defect_mse"]
    assert cmp["semigroup_defect_reduction_factor"] > 2.0
    assert slot["semigroup_defect_mse"] < std["semigroup_defect_mse"]

    # Direct multi-horizon jumps stay tightly aligned with 1-step autoregressive rollouts
    assert sgf["direct_vs_1step_mse"] < 0.25 * std["direct_vs_1step_mse"]
    assert cmp["direct_vs_1step_reduction_factor"] > 4.0


def test_benchmark_fork_action_sensitivity_and_distractor_suppression(
    benchmark_results: dict,
) -> None:
    std = benchmark_results["standard_1step_jepa"]
    sgf = benchmark_results["semigroup_fork_jepa"]
    slot = benchmark_results["causal_slot_jepa"]

    # Fork-JEPA boosts counterfactual action ranking accuracy under moving distractors
    assert sgf["counterfactual_ranking_acc"] > std["counterfactual_ranking_acc"]
    assert sgf["counterfactual_ranking_acc"] >= 0.90
    assert slot["counterfactual_ranking_acc"] >= 0.90

    # Controllable agent (x, y) linear probe R^2 rises while distractor stays suppressed
    assert sgf["agent_xy_r2"] > std["agent_xy_r2"]
    assert sgf["agent_xy_r2"] >= 0.85
    assert sgf["distractor_suppression_gap"] > std["distractor_suppression_gap"]
    assert slot["agent_xy_r2"] > std["agent_xy_r2"]


# ---------------------------------------------------------------------------
# 10. Reproducibility & Determinism
# ---------------------------------------------------------------------------


def test_reproducibility_determinism() -> None:
    env = MultiTimescalePointMassEnv()
    ds1 = collect_forked_distractor_dataset(env, num_episodes=8, horizon=6, seed=99)
    ds2 = collect_forked_distractor_dataset(env, num_episodes=8, horizon=6, seed=99)
    for key in ds1:
        assert torch.equal(ds1[key], ds2[key]), f"Dataset mismatch on key {key}"

    torch.manual_seed(99)
    m1 = SemigroupForkWorldModel(latent_dim=16, num_slices=32)
    h1 = train_semigroup_fork_model(m1, ds1, steps=5, batch_size=4, fork_batch_size=4, seed=7)

    torch.manual_seed(99)
    m2 = SemigroupForkWorldModel(latent_dim=16, num_slices=32)
    h2 = train_semigroup_fork_model(m2, ds2, steps=5, batch_size=4, fork_batch_size=4, seed=7)

    assert h1["loss"] == pytest.approx(h2["loss"], abs=1e-6)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


# ---------------------------------------------------------------------------
# 11. Edge Cases and Input Validation
# ---------------------------------------------------------------------------


def test_edge_cases_and_validation() -> None:
    pred = SemigroupPredictor(latent_dim=8, action_dim=2, hidden_dim=16)
    z = torch.randn(3, 8)

    # Empty rollout horizon == 0 returns empty trajectory tensor with right shape
    empty_act = torch.zeros(3, 0, 2)
    assert pred.rollout_1step(z, empty_act).shape == (3, 0, 8)
    assert pred.rollout_direct(z, empty_act).shape == (3, 0, 8)

    # Invalid semigroup split / short horizon
    with pytest.raises(ValueError):
        pred.semigroup_consistency_loss(z, torch.randn(3, 1, 2))
    with pytest.raises(ValueError):
        pred.semigroup_consistency_loss(z, torch.randn(3, 4, 2), split_k=4)
    with pytest.raises(ValueError):
        pred.semigroup_consistency_loss(z, torch.randn(3, 4, 2), split_k=0)

    # Invalid fork loss arguments
    with pytest.raises(ValueError):
        fork_action_contrast_loss(z, torch.randn(3, 2), torch.randn(3, 2), z, z, z, z, margin_scale=-0.1)
    with pytest.raises(ValueError):
        fork_action_contrast_loss(z, torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, 4), z, z, z)

    # Invalid CausalSlotEncoder config
    with pytest.raises(ValueError):
        CausalSlotEncoder(num_slots=1)

    # Invalid dataset params
    env = MultiTimescalePointMassEnv()
    with pytest.raises(ValueError):
        collect_forked_distractor_dataset(env, num_episodes=4, horizon=4, distractor_strength=-0.5)
    with pytest.raises(ValueError):
        collect_forked_distractor_dataset(env, num_episodes=0, horizon=4)
