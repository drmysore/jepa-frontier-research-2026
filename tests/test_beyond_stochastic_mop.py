"""Thorough unit, property, and benchmark tests for S-JEPA and MoP-JEPA.

Covers:
  1. StochasticForkEnv geometry, regime invariants, and multimodal metric properties.
  2. Frozen ridge LinearStateProbe accuracy and exact tie-aware AUROC.
  3. DeterministicJEPABaseline mean-collapse confirmation ("The JEPA Paradox").
  4. StochasticJEPA (arXiv:2611.09302) posterior/prior KL, free-bits, gradients,
     sharp mode recovery, and aleatoric/epistemic variance decomposition.
  5. MixtureOfPredictorsJEPA (arXiv:2607.05238) simplex gating, Relaxed-WTA
     gradients, mode specialization, and zero dead heads.
  6. Calibrated multimodal & OOD uncertainty AUROC separation.
  7. End-to-end ``benchmark_multimodal_jepa_paradox(seed=42)`` under 20s on CPU.
"""

from __future__ import annotations

import math

import pytest
import torch

from jepa_frontier.beyond_jepa.stochastic_mop_jepa import (
    DeterministicJEPABaseline,
    ForkEnvConfig,
    MixtureOfPredictorsJEPA,
    StochasticForkEnv,
    StochasticJEPA,
    _train_model,
    benchmark_multimodal_jepa_paradox,
    compute_auroc,
    fit_linear_state_probe,
)
from jepa_frontier.sigreg import effective_rank


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> None:
    """Prevent OpenMP thread spin-wait overhead on small CPU tensors."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


@pytest.fixture(scope="module")
def trained_suite() -> dict[str, object]:
    """Train all three JEPA variants once for fast behavioral/property assertions."""
    env = StochasticForkEnv()
    seed = 7

    torch.manual_seed(seed)
    det_model = DeterministicJEPABaseline(embed_dim=16, hidden_dim=48)
    _train_model(det_model, env, num_steps=180, batch_size=96, lr=5e-3, seed=seed + 1)

    torch.manual_seed(seed + 10)
    sjepa_model = StochasticJEPA(embed_dim=16, hidden_dim=48, latent_dim=4, num_ensemble=2)
    _train_model(
        sjepa_model,
        env,
        num_steps=180,
        batch_size=96,
        lr=5e-3,
        seed=seed + 1,
        kl_warmup_steps=40,
    )

    torch.manual_seed(seed + 20)
    mop_model = MixtureOfPredictorsJEPA(embed_dim=16, hidden_dim=48, num_predictors=4)
    _train_model(mop_model, env, num_steps=180, batch_size=96, lr=5e-3, seed=seed + 1)

    gen = torch.Generator().manual_seed(seed + 999)
    probe_batch = env.sample_batch(1024, regime="mixed", generator=gen)
    fork_eval = env.sample_batch(320, regime="fork", generator=gen)
    det_eval = env.sample_batch(256, regime="deterministic", generator=gen)
    ood_eval = env.sample_batch(128, regime="ood", generator=gen)

    probe_states = torch.cat([probe_batch.s_t, probe_batch.s_next], dim=0)
    with torch.no_grad():
        det_probe = fit_linear_state_probe(det_model.encode(probe_states), probe_states)
        sjepa_probe = fit_linear_state_probe(sjepa_model.encode(probe_states), probe_states)
        mop_probe = fit_linear_state_probe(mop_model.encode(probe_states), probe_states)

    return {
        "env": env,
        "det_model": det_model,
        "sjepa_model": sjepa_model,
        "mop_model": mop_model,
        "det_probe": det_probe,
        "sjepa_probe": sjepa_probe,
        "mop_probe": mop_probe,
        "probe_batch": probe_batch,
        "fork_eval": fork_eval,
        "det_eval": det_eval,
        "ood_eval": ood_eval,
    }


# ---------------------------------------------------------------------------
# 1. Environment & Metric Invariants
# ---------------------------------------------------------------------------


def test_stochastic_fork_env_invariants() -> None:
    """StochasticForkEnv must enforce symmetric branching and forbidden-midpoint geometry."""
    env = StochasticForkEnv(ForkEnvConfig(branch_delta=1.2, forbidden_radius=0.45))
    gen = torch.Generator().manual_seed(123)

    # 5-tuple unpacking and exact shapes
    s_t, a_t, s_next, mode_id, all_valid_modes = env.sample_batch(
        512, regime="fork", generator=gen
    )
    assert s_t.shape == (512, 2)
    assert a_t.shape == (512, 2)
    assert s_next.shape == (512, 2)
    assert mode_id.shape == (512,) and mode_id.dtype == torch.long
    assert all_valid_modes.shape == (512, 2, 2)

    # Exact symmetric mode separation = 2 * branch_delta
    sep = (all_valid_modes[:, 0] - all_valid_modes[:, 1]).norm(dim=-1)
    assert torch.allclose(sep, torch.full_like(sep, 2.4), atol=1e-5)
    assert env.is_multimodal_mask(all_valid_modes).all()

    # Balanced ~50/50 mode draws and zero true transitions inside the forbidden midpoint
    upper_frac = (mode_id == 0).float().mean().item()
    assert 0.40 < upper_frac < 0.60
    assert env.in_forbidden_midpoint(s_next, all_valid_modes).float().mean().item() == 0.0

    # Deterministic corridor has identical modes
    det_batch = env.sample_batch(128, regime="deterministic", generator=gen)
    assert not env.is_multimodal_mask(det_batch.all_valid_modes).any()
    assert torch.allclose(det_batch.all_valid_modes[:, 0], det_batch.all_valid_modes[:, 1])

    # Metric sanity checks: oracle vs midpoint collapse vs single-mode collapse
    oracle_m = env.evaluate_predictions(all_valid_modes, all_valid_modes)
    assert oracle_m["min_mode_error"] == pytest.approx(0.0, abs=1e-6)
    assert oracle_m["chamfer_mode_error"] == pytest.approx(0.0, abs=1e-6)
    assert oracle_m["invalid_midpoint_rate"] == pytest.approx(0.0, abs=1e-6)
    assert oracle_m["mode_coverage"] == pytest.approx(1.0, abs=1e-6)

    midpoint = all_valid_modes.mean(dim=1, keepdim=True)
    mid_m = env.evaluate_predictions(midpoint, all_valid_modes)
    assert mid_m["invalid_midpoint_rate"] == pytest.approx(1.0, abs=1e-6)
    assert mid_m["mode_coverage"] == pytest.approx(0.0, abs=1e-6)
    assert mid_m["min_mode_error"] == pytest.approx(1.2, abs=1e-4)

    single_mode = all_valid_modes[:, :1, :]
    collapse_m = env.evaluate_predictions(single_mode, all_valid_modes)
    assert collapse_m["invalid_midpoint_rate"] == pytest.approx(0.0, abs=1e-6)
    assert collapse_m["mode_coverage"] == pytest.approx(0.5, abs=1e-6)
    assert collapse_m["chamfer_mode_error"] == pytest.approx(0.6, abs=1e-4)

    with pytest.raises(ValueError):
        StochasticForkEnv(ForkEnvConfig(branch_delta=0.5, forbidden_radius=0.6))
    with pytest.raises(ValueError):
        env.sample_batch(16, regime="unknown")


# ---------------------------------------------------------------------------
# 2. Linear State Probe & Exact AUROC
# ---------------------------------------------------------------------------


def test_linear_state_probe_and_auroc_exactness() -> None:
    """Ridge linear state probe must recover affine maps accurately and AUROC must handle ties."""
    gen = torch.Generator().manual_seed(0)
    states = torch.randn(512, 2, generator=gen)
    proj = torch.randn(2, 16, generator=gen)
    bias = torch.randn(1, 16, generator=gen)
    embeddings = states @ proj + bias

    probe = fit_linear_state_probe(embeddings, states, ridge=1e-4)
    assert probe.r2_score > 0.9999
    assert probe.mse < 1e-5
    assert not probe.weight.requires_grad
    assert not probe.bias.requires_grad

    # Works on 3D sample tensors (B, S, D) -> (B, S, 2)
    out_3d = probe(embeddings[:10].unsqueeze(1).expand(10, 4, 16))
    assert out_3d.shape == (10, 4, 2)

    # Tie-aware AUROC checks
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    assert compute_auroc(torch.tensor([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), labels) == pytest.approx(1.0)
    assert compute_auroc(torch.tensor([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), labels) == pytest.approx(0.0)
    assert compute_auroc(torch.zeros(6), labels) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. Deterministic JEPA Mean-Collapse Confirmation (The JEPA Paradox)
# ---------------------------------------------------------------------------


def test_deterministic_jepa_mean_collapse_paradox(trained_suite: dict[str, object]) -> None:
    """DeterministicJEPABaseline must preserve representations yet collapse to invalid midpoint."""
    env: StochasticForkEnv = trained_suite["env"]  # type: ignore[assignment]
    det_model: DeterministicJEPABaseline = trained_suite["det_model"]  # type: ignore[assignment]
    det_probe = trained_suite["det_probe"]
    fork_eval = trained_suite["fork_eval"]
    probe_batch = trained_suite["probe_batch"]

    # Non-collapsed representation under SIGReg + faithful physical linear probe
    with torch.no_grad():
        z_all = det_model.encode(probe_batch.s_t)
        assert effective_rank(z_all) > 2.5
        assert det_probe.r2_score > 0.98

        z_fork = det_model.encode(fork_eval.s_t)
        fut = det_model.sample_futures(z_fork, fork_eval.a_t, num_samples=8)
        pred_states = det_probe(fut["samples"])
        metrics = env.evaluate_predictions(pred_states, fork_eval.all_valid_modes)

    # Confirm the JEPA Paradox: conditional-mean collapse into forbidden midpoint zone
    assert metrics["invalid_midpoint_rate"] > 0.85
    assert metrics["mode_coverage"] < 0.05
    assert metrics["min_mode_error"] > 0.90
    assert metrics["chamfer_mode_error"] > 0.90
    assert fut["uncertainty"].abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. S-JEPA Posterior/Prior KL, Free-Bits & Gradient Flow
# ---------------------------------------------------------------------------


def test_sjepa_posterior_prior_kl_and_gradients(trained_suite: dict[str, object]) -> None:
    """S-JEPA must compute exact Gaussian KL, backprop cleanly, and avoid posterior collapse."""
    # Exact KL identity tests
    mu = torch.tensor([[1.0, -0.5, 0.2, 0.0]])
    lv = torch.tensor([[0.0, -1.0, 0.5, -0.2]])
    assert StochasticJEPA.kl_divergence(mu, lv, mu, lv).abs().max().item() < 1e-6

    mu_q = torch.tensor([[1.0, 0.0]])
    lv_q = torch.tensor([[0.0, 0.0]])
    mu_p = torch.tensor([[0.0, 0.0]])
    lv_p = torch.tensor([[0.0, 0.0]])
    # KL(N(1, 1) || N(0, 1)) = 0.5
    kl_expected = torch.tensor([[0.5, 0.0]])
    assert torch.allclose(
        StochasticJEPA.kl_divergence(mu_q, lv_q, mu_p, lv_p), kl_expected, atol=1e-6
    )

    # End-to-end gradient flow check on a fresh S-JEPA instance
    torch.manual_seed(99)
    fresh = StochasticJEPA(embed_dim=16, hidden_dim=32, latent_dim=4, num_ensemble=2)
    env = StochasticForkEnv()
    batch = env.sample_batch(64, regime="mixed", generator=torch.Generator().manual_seed(5))
    out = fresh.compute_loss(batch.s_t, batch.a_t, batch.s_next, beta=0.1)
    out["loss"].backward()
    for name, param in fresh.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    # Trained S-JEPA: no posterior collapse on stochastic fork transitions, and higher KL
    # on stochastic fork transitions than on deterministic corridor transitions
    sjepa: StochasticJEPA = trained_suite["sjepa_model"]  # type: ignore[assignment]
    fork_eval = trained_suite["fork_eval"]
    det_eval = trained_suite["det_eval"]
    with torch.no_grad():
        kl_fork = sjepa.compute_loss(fork_eval.s_t, fork_eval.a_t, fork_eval.s_next)["kl_raw"]
        kl_det = sjepa.compute_loss(det_eval.s_t, det_eval.a_t, det_eval.s_next)["kl_raw"]
    assert kl_fork.item() > 0.25, f"Posterior collapsed on fork states: kl_fork={kl_fork.item()}"
    assert kl_fork.item() > 2.0 * kl_det.item(), (
        f"Expected higher KL on fork ({kl_fork.item():.3f}) than det ({kl_det.item():.3f})"
    )


# ---------------------------------------------------------------------------
# 5. S-JEPA Multimodal Mode Recovery & Variance Decomposition
# ---------------------------------------------------------------------------


def test_sjepa_multimodal_recovery_and_variance_decomposition(
    trained_suite: dict[str, object],
) -> None:
    """S-JEPA must recover both branches cleanly and separate aleatoric vs epistemic variance."""
    env: StochasticForkEnv = trained_suite["env"]  # type: ignore[assignment]
    sjepa: StochasticJEPA = trained_suite["sjepa_model"]  # type: ignore[assignment]
    sjepa_probe = trained_suite["sjepa_probe"]
    fork_eval = trained_suite["fork_eval"]
    det_eval = trained_suite["det_eval"]
    ood_eval = trained_suite["ood_eval"]

    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        fut_fork = sjepa.sample_futures(
            sjepa.encode(fork_eval.s_t), fork_eval.a_t, num_samples=16, generator=gen
        )
        fut_det = sjepa.sample_futures(
            sjepa.encode(det_eval.s_t), det_eval.a_t, num_samples=16, generator=gen
        )
        fut_ood = sjepa.sample_futures(
            sjepa.encode(ood_eval.s_t), ood_eval.a_t, num_samples=16, generator=gen
        )

        assert fut_fork["samples"].shape == (fork_eval.s_t.shape[0], 16, sjepa.embed_dim)
        pred_states = sjepa_probe(fut_fork["samples"])
        metrics = env.evaluate_predictions(pred_states, fork_eval.all_valid_modes)

    # Solves the JEPA Paradox
    assert metrics["invalid_midpoint_rate"] < 0.15
    assert metrics["mode_coverage"] > 0.90
    assert metrics["chamfer_mode_error"] < 0.40

    # Law-of-Total-Variance calibration:
    # Aleatoric variance spikes on multimodal forks vs deterministic corridor
    assert fut_fork["aleatoric_var"].mean().item() > 5.0 * fut_det["aleatoric_var"].mean().item()
    # Epistemic variance rises on OOD states vs in-distribution deterministic states
    assert fut_ood["epistemic_var"].mean().item() > 2.0 * fut_det["epistemic_var"].mean().item()


# ---------------------------------------------------------------------------
# 6. MoP-JEPA Predict Modes, Simplex Gating & Relaxed-WTA Gradients
# ---------------------------------------------------------------------------


def test_mop_jepa_predict_modes_and_wta_gradients() -> None:
    """MoP-JEPA must expose valid simplex gating and backprop into all heads via Relaxed-WTA."""
    torch.manual_seed(17)
    mop = MixtureOfPredictorsJEPA(
        embed_dim=16, hidden_dim=32, num_predictors=4, wta_epsilon=0.05
    )
    env = StochasticForkEnv()
    batch = env.sample_batch(64, regime="mixed", generator=torch.Generator().manual_seed(11))

    z_t = mop.encode(batch.s_t)
    preds, probs = mop.predict_modes(z_t, batch.a_t)
    assert preds.shape == (64, 4, 16)
    assert probs.shape == (64, 4)
    assert (probs >= 0.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(64), atol=1e-5)

    out = mop.compute_loss(batch.s_t, batch.a_t, batch.s_next)
    assert out["winner_idx"].shape == (64,)
    assert out["head_usage"].shape == (4,)
    assert out["head_usage"].sum().item() == pytest.approx(1.0, abs=1e-5)

    out["loss"].backward()
    for name, param in mop.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    with pytest.raises(ValueError):
        MixtureOfPredictorsJEPA(num_predictors=1)
    with pytest.raises(ValueError):
        MixtureOfPredictorsJEPA(wta_epsilon=1.0)


# ---------------------------------------------------------------------------
# 7. MoP-JEPA Hard-Assignment Specialization & Zero Dead Heads
# ---------------------------------------------------------------------------


def test_mop_jepa_specialization_and_no_dead_heads(trained_suite: dict[str, object]) -> None:
    """MoP-JEPA must specialize distinct heads on upper/lower branches with zero dead heads."""
    env: StochasticForkEnv = trained_suite["env"]  # type: ignore[assignment]
    mop: MixtureOfPredictorsJEPA = trained_suite["mop_model"]  # type: ignore[assignment]
    mop_probe = trained_suite["mop_probe"]
    probe_batch = trained_suite["probe_batch"]
    fork_eval = trained_suite["fork_eval"]

    gen = torch.Generator().manual_seed(21)
    with torch.no_grad():
        # Full-dataset head utilization (no dead heads!)
        _, probs_mixed = mop.predict_modes(mop.encode(probe_batch.s_t), probe_batch.a_t)
        head_usage = probs_mixed.mean(dim=0)
        usage_entropy = -(head_usage * torch.log(head_usage.clamp_min(1e-8))).sum().item()

        assert (head_usage > 0.08).all(), f"Dead/starved head detected: {head_usage.tolist()}"
        assert usage_entropy > 0.85 * math.log(mop.num_predictors)

        # Sharp physical-space mode recovery on fork states
        z_fork = mop.encode(fork_eval.s_t)
        fut = mop.sample_futures(z_fork, fork_eval.a_t, num_samples=16, generator=gen)
        pred_states = mop_probe(fut["samples"])
        metrics = env.evaluate_predictions(pred_states, fork_eval.all_valid_modes)

        # Verify distinct heads actually specialize on +delta vs -delta branches
        all_head_states = mop_probe(fut["preds"])  # (B, M, 2)
        y_mid = fork_eval.all_valid_modes.mean(dim=1)[:, 1:2]  # (B, 1)
        rel_y = all_head_states[:, :, 1] - y_mid  # (B, M)
        mean_rel_y_per_head = rel_y.mean(dim=0)  # (M,)

    assert metrics["invalid_midpoint_rate"] < 0.05
    assert metrics["mode_coverage"] > 0.95
    assert metrics["chamfer_mode_error"] < 0.25
    assert (mean_rel_y_per_head > 0.6).any(), f"No upper-branch specialist: {mean_rel_y_per_head}"
    assert (mean_rel_y_per_head < -0.6).any(), f"No lower-branch specialist: {mean_rel_y_per_head}"


# ---------------------------------------------------------------------------
# 8. Calibrated OOD & Multimodal Uncertainty AUROC Separation
# ---------------------------------------------------------------------------


def test_ood_uncertainty_auroc_separation(trained_suite: dict[str, object]) -> None:
    """S-JEPA & MoP-JEPA must achieve >0.95 AUROC separating deterministic vs multimodal/OOD."""
    det_model: DeterministicJEPABaseline = trained_suite["det_model"]  # type: ignore[assignment]
    sjepa: StochasticJEPA = trained_suite["sjepa_model"]  # type: ignore[assignment]
    mop: MixtureOfPredictorsJEPA = trained_suite["mop_model"]  # type: ignore[assignment]
    det_eval = trained_suite["det_eval"]
    fork_eval = trained_suite["fork_eval"]
    ood_eval = trained_suite["ood_eval"]

    labels = torch.cat(
        [
            torch.zeros(det_eval.s_t.shape[0], dtype=torch.long),
            torch.ones(fork_eval.s_t.shape[0] + ood_eval.s_t.shape[0], dtype=torch.long),
        ]
    )
    gen = torch.Generator().manual_seed(77)

    with torch.no_grad():
        det_scores = torch.cat(
            [
                det_model.uncertainty(det_model.encode(det_eval.s_t), det_eval.a_t)["uncertainty"],
                det_model.uncertainty(det_model.encode(fork_eval.s_t), fork_eval.a_t)[
                    "uncertainty"
                ],
                det_model.uncertainty(det_model.encode(ood_eval.s_t), ood_eval.a_t)["uncertainty"],
            ]
        )
        sjepa_scores = torch.cat(
            [
                sjepa.uncertainty(
                    sjepa.encode(det_eval.s_t), det_eval.a_t, num_samples=16, generator=gen
                )["uncertainty"],
                sjepa.uncertainty(
                    sjepa.encode(fork_eval.s_t), fork_eval.a_t, num_samples=16, generator=gen
                )["uncertainty"],
                sjepa.uncertainty(
                    sjepa.encode(ood_eval.s_t), ood_eval.a_t, num_samples=16, generator=gen
                )["uncertainty"],
            ]
        )
        mop_scores = torch.cat(
            [
                mop.uncertainty(mop.encode(det_eval.s_t), det_eval.a_t)["uncertainty"],
                mop.uncertainty(mop.encode(fork_eval.s_t), fork_eval.a_t)["uncertainty"],
                mop.uncertainty(mop.encode(ood_eval.s_t), ood_eval.a_t)["uncertainty"],
            ]
        )

    assert compute_auroc(det_scores, labels) == pytest.approx(0.5)
    assert compute_auroc(sjepa_scores, labels) > 0.95
    assert compute_auroc(mop_scores, labels) > 0.95


# ---------------------------------------------------------------------------
# 9. End-to-End Benchmark Execution & Speed Verification (<20s CPU)
# ---------------------------------------------------------------------------


def test_benchmark_multimodal_jepa_paradox_end_to_end_and_fast() -> None:
    """benchmark_multimodal_jepa_paradox(seed=42) must solve the JEPA Paradox under 20s CPU."""
    results = benchmark_multimodal_jepa_paradox(seed=42)

    assert results["config"]["wall_time_sec"] < 20.0
    det = results["deterministic_jepa"]
    sjepa = results["stochastic_jepa"]
    mop = results["mop_jepa"]

    # Fair physical linear probe quality & SIGReg anti-collapse across all 3 models
    for name, m in [("det", det), ("sjepa", sjepa), ("mop", mop)]:
        assert m["probe_r2"] > 0.98, f"{name} linear probe R^2 too low: {m['probe_r2']}"
        assert m["effective_rank"] > 2.5, f"{name} representation collapsed: {m['effective_rank']}"

    # Deterministic JEPA collapses to invalid midpoint
    assert det["invalid_midpoint_rate"] > 0.85
    assert det["mode_coverage"] < 0.05
    assert det["ood_uncertainty_auroc"] == pytest.approx(0.5)

    # S-JEPA solves the JEPA Paradox
    assert sjepa["invalid_midpoint_rate"] < 0.10
    assert sjepa["mode_coverage"] > 0.95
    assert sjepa["chamfer_mode_error"] < 0.35
    assert sjepa["ood_uncertainty_auroc"] > 0.95

    # MoP-JEPA solves the JEPA Paradox with full head utilization
    assert mop["invalid_midpoint_rate"] < 0.05
    assert mop["mode_coverage"] > 0.95
    assert mop["chamfer_mode_error"] < 0.20
    assert mop["ood_uncertainty_auroc"] > 0.95
    assert mop["active_heads"] == 4

    # Both probabilistic methods dramatically outperform deterministic JEPA
    assert sjepa["chamfer_mode_error"] < 0.35 * det["chamfer_mode_error"]
    assert mop["chamfer_mode_error"] < 0.25 * det["chamfer_mode_error"]
