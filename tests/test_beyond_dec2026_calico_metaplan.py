"""Unit and numerical benchmark tests for December 2026 Frontier World Models & TTA.

Covers:
  1. CALICO (arXiv:2612.03945) — Pairwise-Calibrated Distributional Composition
     of Heterogeneous World Models.
  2. MeTAPlan (arXiv:2612.03543) — Meta-Learned Counterfactual-Supervised
     Test-Time Adaptation for Latent World Models (AdaJEPA).
  3. Memory-Based Escape Push (arXiv:2612.08401) — Unleashing the Intuition
     Potential of Looped Reasoning Models.
"""

from __future__ import annotations

from collections.abc import Iterator
import math
import time
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.beyond_jepa.dec2026_calico_metaplan import (
    AdaJEPAWorldModel,
    CALICOCompositePlanner,
    ContactWM,
    HeterogeneousManipulationEnv,
    KinematicsWM,
    LoopedReasoningTransformer,
    MemoryBasedEscapePush,
    MetaPlanScalingNet,
    PairwiseCalibrator,
    PhysicsRegime,
    RewardSafetyWM,
    ShiftablePhysicsEnv,
    benchmark_dec2026_world_models_and_tta,
    compute_adapted_params,
    compute_token_logit_margins,
    extract_group_grad_features,
    generate_4x4_sudoku_puzzles,
)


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
def benchmark_bundle() -> tuple[dict[str, Any], float]:
    """Run the unified December 2026 benchmark once and record exact wall-clock runtime."""
    t0 = time.perf_counter()
    results = benchmark_dec2026_world_models_and_tta(seed=42)
    elapsed = time.perf_counter() - t0
    return results, elapsed


# ---------------------------------------------------------------------------
# Pillar 1: CALICO (arXiv:2612.03945) Tests
# ---------------------------------------------------------------------------


def test_pairwise_calibrator_heteroscedastic_binning_and_sampling() -> None:
    """PairwiseCalibrator captures heteroscedastic state-dependent residual covariances."""
    gen = torch.Generator().manual_seed(123)
    n, d = 600, 3
    scale_feat = torch.rand(n, generator=gen) * 2.0 + 0.2
    y_pred = torch.randn((n, d), generator=gen)
    # Heteroscedastic residuals: noise std scales linearly with scale_feat
    true_eps = torch.randn((n, d), generator=gen) * (0.05 + 0.35 * scale_feat.unsqueeze(-1))
    y_true = y_pred + true_eps

    cal = PairwiseCalibrator(num_bins=5)
    with pytest.raises(RuntimeError):
        cal.get_distribution()

    cal.fit(y_pred, y_true, scale_feature=scale_feat)
    mu_g, cov_g = cal.get_distribution()
    assert mu_g.shape == (d,)
    assert cov_g.shape == (d, d)
    # Covariance must be symmetric positive-definite
    eigvals = torch.linalg.eigvalsh(cov_g)
    assert float(eigvals.min().item()) > 0.0

    # High-level bin must have strictly larger variance than low-level bin
    _mu_low, cov_low = cal.get_distribution(scale_value=0.3)
    _mu_high, cov_high = cal.get_distribution(scale_value=2.0)
    assert float(cov_high.diag().mean().item()) > 3.0 * float(cov_low.diag().mean().item())

    # Vectorized Monte Carlo residual sampling preserves arbitrary batch shapes
    batch_pred = torch.zeros((4, 16, d))
    batch_scale = torch.linspace(0.3, 2.0, 64).reshape(4, 16)
    samples = cal.sample_residuals(batch_pred, scale_feature=batch_scale, generator=gen)
    assert samples.shape == (4, 16, d)
    assert torch.isfinite(samples).all()


def test_calico_specialist_models_and_planner_api() -> None:
    """Frozen specialist chain and CALICOCompositePlanner support batched & unbatched scoring."""
    torch.manual_seed(0)
    env = HeterogeneousManipulationEnv()
    kin_wm = KinematicsWM()
    contact_wm = ContactWM()
    reward_wm = RewardSafetyWM()

    gen = torch.Generator().manual_seed(11)
    cal_kin = PairwiseCalibrator(num_bins=3).fit(
        torch.randn((80, 3), generator=gen), torch.randn((80, 3), generator=gen)
    )
    cal_contact = PairwiseCalibrator(num_bins=3).fit(
        torch.randn((80, 2), generator=gen), torch.randn((80, 2), generator=gen)
    )

    planner = CALICOCompositePlanner(
        kinematics_wm=kin_wm,
        contact_wm=contact_wm,
        reward_safety_wm=reward_wm,
        cal_kin=cal_kin,
        cal_contact=cal_contact,
        num_mc_rollouts=32,
    )

    x_single = env.sample_contexts(1, generator=gen).squeeze(0)
    plans_single = env.sample_plans(10, generator=gen)
    n_ret, n_fail = planner.score_plans_naive(x_single, plans_single)
    c_ret, c_fail = planner.score_plans_calico(x_single, plans_single, generator=gen)
    assert n_ret.shape == (10,) and n_fail.shape == (10,)
    assert c_ret.shape == (10,) and c_fail.shape == (10,)
    assert (c_fail >= 0.0).all() and (c_fail <= 1.0).all()

    choice_cal = planner.select_plan(x_single, plans_single, mode="calico", generator=gen)
    choice_naive = planner.select_plan(x_single, plans_single, mode="naive")
    assert 0 <= choice_cal["index"] < 10
    assert 0 <= choice_naive["index"] < 10
    assert choice_cal["plan"].shape == (3,)

    with pytest.raises(ValueError):
        planner.select_plan(x_single, plans_single, mode="unknown")


def test_calico_slashes_overconfidence_across_candidate_budgets(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """CALICO dramatically slashes expected-vs-true return overconfidence as N scales (8, 32, 128)."""
    res, _ = benchmark_bundle
    by_n = res["calico"]["by_candidate_count"]
    assert set(by_n.keys()) == {8, 32, 128}

    # Naive overconfidence worsens monotonically as candidate count N grows (winner's curse!)
    assert by_n[8]["naive_overconfidence_gap"] < by_n[32]["naive_overconfidence_gap"]
    assert by_n[32]["naive_overconfidence_gap"] < by_n[128]["naive_overconfidence_gap"]

    for n in (8, 32, 128):
        m = by_n[n]
        # CALICO slashes overconfidence gap by >85% at every candidate budget
        assert m["calico_overconfidence_gap"] < 0.15 * m["naive_overconfidence_gap"]
        assert abs(m["calico_fail_overconfidence"]) < 0.05
        assert m["naive_fail_overconfidence"] > 0.25


def test_calico_slashes_failure_rate_and_regret_as_n_scales(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """CALICO sharply lowers failure rate and planning regret while boosting true return."""
    res, _ = benchmark_bundle
    by_n = res["calico"]["by_candidate_count"]

    for n in (8, 32, 128):
        m = by_n[n]
        assert m["calico_failure_rate"] < 0.20 * m["naive_failure_rate"]
        assert m["calico_regret"] < 0.20 * m["naive_regret"]
        assert m["calico_true_return"] > m["naive_true_return"] + 0.75

    # At N=128, Naive point composition degrades below N=8 while CALICO improves!
    assert by_n[128]["naive_true_return"] < by_n[8]["naive_true_return"]
    assert by_n[128]["calico_true_return"] > by_n[8]["calico_true_return"]


# ---------------------------------------------------------------------------
# Pillar 2: MeTAPlan / AdaJEPA (arXiv:2612.03543) Tests
# ---------------------------------------------------------------------------


def test_metaplan_scaling_net_and_differentiable_adaptation() -> None:
    """MetaPlanScalingNet predicts bounded per-group scales and backpropagates through TTA."""
    torch.manual_seed(5)
    model = AdaJEPAWorldModel(state_dim=4, action_dim=2, latent_dim=12, hidden_dim=48)
    snet = MetaPlanScalingNet(num_groups=len(model.GROUP_NAMES), feat_dim=4, max_scale=8.0)

    # Shape and range checks
    feats_single = torch.randn(4, 4)
    alphas_single = snet(feats_single)
    assert alphas_single.shape == (4,)
    assert (alphas_single > 0.0).all() and (alphas_single < 8.0).all()

    feats_batch = torch.randn(5, 4, 4)
    alphas_batch = snet(feats_batch)
    assert alphas_batch.shape == (5, 4)

    with pytest.raises(ValueError):
        snet(torch.randn(3, 4))

    # End-to-end differentiability of adapted weights w.r.t. MetaPlanScalingNet parameters
    z_ex = torch.randn(3, 12)
    a_ex = torch.randn(3, 2)
    zn_ex = torch.randn(3, 12)
    adapted_params, alphas = compute_adapted_params(
        model, z_ex, a_ex, zn_ex, base_lr=0.05, scaling_net=snet, num_steps=2
    )
    assert alphas.shape == (4,)
    z_cf_pred = model.predict_with_params(torch.randn(4, 12), torch.randn(4, 2), adapted_params)
    meta_loss = F.mse_loss(z_cf_pred, torch.randn(4, 12))
    meta_loss.backward()
    grad_norm = sum(
        float(p.grad.norm().item()) for p in snet.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0

    # Group gradient feature extraction returns expected shape & finite values
    gp = model.get_predictor_groups()
    dummy_grads = {k: [torch.ones_like(p) for p in v] for k, v in gp.items()}
    g_feats = extract_group_grad_features(model.GROUP_NAMES, gp, dummy_grads, torch.tensor(0.5))
    assert g_feats.shape == (4, 4)
    assert torch.isfinite(g_feats).all()


def test_shiftable_physics_env_and_counterfactual_branching() -> None:
    """ShiftablePhysicsEnv reflects (mass, friction, wind) shifts and branches dissimilar actions."""
    gen = torch.Generator().manual_seed(9)
    s0 = torch.tensor([[0.0, 0.0, 0.5, -0.5]])
    a0 = torch.tensor([[0.8, 0.4]])

    env_base = ShiftablePhysicsEnv(PhysicsRegime(mass=1.0, friction=0.1, wind_x=0.0, wind_y=0.0))
    env_heavy = ShiftablePhysicsEnv(PhysicsRegime(mass=2.0, friction=0.1, wind_x=0.0, wind_y=0.0))
    env_wind = ShiftablePhysicsEnv(PhysicsRegime(mass=1.0, friction=0.1, wind_x=0.4, wind_y=-0.3))

    s_base = env_base.step(s0, a0)
    s_heavy = env_heavy.step(s0, a0)
    s_wind = env_wind.step(s0, a0)

    # Heavier mass reduces acceleration along action direction
    assert float(s_heavy[0, 2].item()) < float(s_base[0, 2].item())
    # Positive x-wind increases x-velocity
    assert float(s_wind[0, 2].item()) > float(s_base[0, 2].item())

    # Counterfactual branching produces opposite and orthogonal actions in [-1, 1]
    a_cf = env_base.sample_counterfactual_actions(a0, num_cf=6, generator=gen)
    assert a_cf.shape == (1, 6, 2)
    assert (a_cf >= -1.0).all() and (a_cf <= 1.0).all()
    assert torch.allclose(a_cf[0, 0], -a0[0], atol=1e-5)


def test_metaplan_learns_transferable_group_scales(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """Counterfactual supervision teaches MetaPlanScalingNet to suppress local overfitting."""
    res, _ = benchmark_bundle
    mp = res["metaplan"]
    alphas = mp["learned_group_alphas"]

    # Meta-training loss decreases cleanly
    assert mp["meta_loss_final"] < mp["meta_loss_initial"]

    # Local nonlinear MLP group (which overfits a_exec) is strongly suppressed relative
    # to global transferable physical groups (action_linear, bias_drift, state_linear)
    assert alphas["local_nonlinear"] < 0.5
    assert alphas["action_linear"] > 3.0 * alphas["local_nonlinear"]
    assert alphas["bias_drift"] > 3.0 * alphas["local_nonlinear"]
    assert alphas["state_linear"] > 2.0 * alphas["local_nonlinear"]


def test_metaplan_beats_frozen_and_naive_tta_on_counterfactual_and_closed_loop(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """Under unseen shift, MeTAPlan beats Frozen JEPA & Naive TTA on CF MSE and closed-loop SR."""
    res, _ = benchmark_bundle
    mp = res["metaplan"]

    # Naive Uniform TTA reduces executed MSE but degrades dissimilar counterfactual MSE vs Frozen!
    assert mp["naive_tta_exec_mse"] < mp["frozen_exec_mse"]
    assert mp["naive_tta_counterfactual_mse"] > mp["frozen_counterfactual_mse"]

    # MeTAPlan-AdaJEPA beats BOTH Frozen JEPA and Naive Uniform TTA on counterfactual MSE
    assert mp["metaplan_counterfactual_mse"] < 0.70 * mp["frozen_counterfactual_mse"]
    assert mp["metaplan_counterfactual_mse"] < 0.60 * mp["naive_tta_counterfactual_mse"]
    assert mp["metaplan_degraded_cf_frac"] < mp["naive_tta_degraded_cf_frac"]

    # Closed-loop planning success rate on unseen shift: MeTAPlan > Naive TTA > Frozen JEPA
    assert mp["metaplan_closed_loop_success_rate"] > mp["naive_tta_closed_loop_success_rate"]
    assert mp["naive_tta_closed_loop_success_rate"] > mp["frozen_closed_loop_success_rate"]
    assert mp["metaplan_mean_goal_dist"] < mp["frozen_mean_goal_dist"]


# ---------------------------------------------------------------------------
# Pillar 3: Memory-Based Escape Push (arXiv:2612.08401) Tests
# ---------------------------------------------------------------------------


def test_sudoku_puzzle_generator_disjoint_and_valid() -> None:
    """4x4 Sudoku generator produces valid boards, exact clue counts, and disjoint train/test."""
    ds = generate_4x4_sudoku_puzzles(
        num_train_boards=30,
        num_test_boards=20,
        masks_per_train_board=2,
        masks_per_test_board=2,
        num_clues=4,
        seed=17,
    )
    tr_c, tr_y = ds["train_clues"], ds["train_targets"]
    te_c, te_y = ds["test_clues"], ds["test_targets"]
    assert tr_c.shape[1] == 16 and te_c.shape[1] == 16
    assert len(tr_c) > 0 and len(te_c) > 0

    # Zero board overlap between train and test splits
    train_board_set = {tuple(row.tolist()) for row in tr_y}
    test_board_set = {tuple(row.tolist()) for row in te_y}
    assert train_board_set.isdisjoint(test_board_set)

    # Every clue matches its target and has exact clue count == 4
    assert ((tr_c > 0).sum(dim=-1) == 4).all()
    assert ((te_c > 0).sum(dim=-1) == 4).all()
    given_mask = te_c > 0
    assert (te_c[given_mask] - 1 == te_y[given_mask]).all()

    # Check row, column, and 2x2 box constraints on sample target grids
    for grid in te_y[:10]:
        mat = grid.reshape(4, 4)
        for i in range(4):
            assert set(mat[i, :].tolist()) == {0, 1, 2, 3}
            assert set(mat[:, i].tolist()) == {0, 1, 2, 3}
        for br in (0, 2):
            for bc in (0, 2):
                assert set(mat[br : br + 2, bc : bc + 2].reshape(-1).tolist()) == {0, 1, 2, 3}


def test_looped_reasoning_transformer_shapes_and_margins() -> None:
    """LoopedReasoningTransformer maintains recurrent state shapes, bounds, and logit margins."""
    torch.manual_seed(3)
    model = LoopedReasoningTransformer(
        seq_len=16, vocab_size=5, num_classes=4, d_model=24, n_heads=2, d_ff=48
    )
    clues = torch.randint(0, 5, (6, 16))
    logits, all_logits = model(clues, num_loops=5, return_all_logits=True)
    assert logits.shape == (6, 16, 4)
    assert len(all_logits) == 5
    assert torch.allclose(logits, all_logits[-1])

    margins = compute_token_logit_margins(logits)
    assert margins.shape == (6, 16)
    assert (margins >= 0.0).all()


def test_intuition_potential_margin_separation_on_failed_attempts(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """Even on stuck/failed attempts, right-token logit margin strictly exceeds wrong-token margin."""
    res, _ = benchmark_bundle
    ep = res["escape_push"]
    assert ep["intuition_right_token_margin"] > ep["intuition_wrong_token_margin"]
    assert ep["intuition_margin_gap"] > 0.5
    assert ep["intuition_auroc"] > 0.65


def test_memory_based_escape_push_training_free_and_flips_wrong_first(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """MemoryBasedEscapePush is training-free, label-free, and flips wrong tokens first."""
    res, _ = benchmark_bundle
    ep = res["escape_push"]
    # Flips wrong tokens at far higher precision than base wrong rate and equal-norm random push
    assert ep["escape_push_wrong_flip_precision"] > ep["base_wrong_token_rate"] + 0.20
    assert ep["escape_push_wrong_flip_precision"] > ep["random_push_wrong_flip_precision"]
    assert ep["escape_push_num_flips"] > ep["random_push_num_flips"]

    # Verify training-free guarantee: model weights are bit-identical before & after inference
    torch.manual_seed(0)
    model = LoopedReasoningTransformer(d_model=24, n_heads=2, d_ff=48)
    params_before = [p.detach().clone() for p in model.parameters()]
    clues = torch.zeros((4, 16), dtype=torch.long)
    clues[:, :4] = torch.tensor([1, 2, 3, 4])
    pusher = MemoryBasedEscapePush(push_strength=0.18, warmup_loops=4, burst_loops=2, relax_loops=2)
    out = pusher.run_inference(model, clues, total_loops=14, mode="escape_push", seed=0)
    assert out["final_preds"].shape == (4, 16)
    assert out["trajectory_preds"].shape == (4, 14, 16)
    for p_before, p_after in zip(params_before, model.parameters()):
        assert torch.equal(p_before, p_after)


def test_escape_push_boosts_solve_rate_over_baseline_and_random_push(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """Memory-Based Escape Push significantly boosts solve rate vs unpushed & equal-norm random."""
    res, _ = benchmark_bundle
    ep = res["escape_push"]
    assert ep["escape_push_solve_rate"] > ep["baseline_solve_rate"] + 0.02
    assert ep["escape_push_solve_rate"] > ep["random_push_solve_rate"] + 0.02
    assert ep["escape_push_anytime_solve_rate"] > ep["baseline_anytime_solve_rate"]
    assert ep["escape_push_anytime_solve_rate"] > ep["random_push_anytime_solve_rate"]


# ---------------------------------------------------------------------------
# Unified Benchmark Suite Validation & CPU Timing Budget
# ---------------------------------------------------------------------------


def test_unified_benchmark_structure_finite_and_fast_cpu(
    benchmark_bundle: tuple[dict[str, Any], float],
) -> None:
    """Unified benchmark returns complete finite metrics and completes in <20s on CPU."""
    res, elapsed = benchmark_bundle
    assert res["seed"] == 42
    assert {"calico", "metaplan", "escape_push", "timing_sec"}.issubset(res.keys())
    assert elapsed < 20.0, f"Benchmark took {elapsed:.2f}s, exceeding 20s CPU budget"
    assert res["timing_sec"]["total"] < 20.0

    # Verify all scalar numeric metrics are finite
    def _check_finite(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _check_finite(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _check_finite(v)
        elif isinstance(obj, float):
            assert math.isfinite(obj)

    _check_finite(res)
