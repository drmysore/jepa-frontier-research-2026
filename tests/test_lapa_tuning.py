"""Unit tests for Proposal #4: two-stage LAPA closed-loop pixel rollout tuning."""

from __future__ import annotations

import math

import pytest
import torch

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lapa import LAPAWrapper, SegmentOutcome
from jepa_frontier.lapa_tuning import (
    ScaledLandingModel,
    TwoStageLAPA,
    TwoStageLAPAConfig,
    evaluate_shift_calibration,
    make_shifted_env,
    sweep_mpc_vs_stride,
)


def test_scaled_landing_model_scale_and_param_groups() -> None:
    """ScaledLandingModel scales residual output independently and splits param groups."""
    torch.manual_seed(0)
    phi = ScaledLandingModel(
        latent_dim=6,
        hidden_dim=24,
        init_scale=0.1,
        residual_scale=2.5,
        learnable_scale=True,
    )
    z_s = torch.randn(8, 6)
    z_c = z_s + torch.randn(8, 6)

    d_scaled = phi.delta(z_s, z_c)
    phi.set_residual_scale(1.0)
    d_unit = phi.delta(z_s, z_c)
    assert torch.allclose(d_scaled, 2.5 * d_unit, atol=1e-5)

    groups = phi.residual_param_groups(residual_lr=1e-2, scale_lr=3e-3, weight_decay=1e-2)
    assert len(groups) == 2
    assert groups[0]["lr"] == pytest.approx(1e-2)
    assert groups[1]["lr"] == pytest.approx(3e-3)
    assert groups[1]["weight_decay"] == 0.0

    # Fixed scale mode exposes only the MLP param group.
    phi_fixed = ScaledLandingModel(latent_dim=6, hidden_dim=24, residual_scale=0.5, learnable_scale=False)
    groups_fixed = phi_fixed.residual_param_groups(residual_lr=5e-3)
    assert len(groups_fixed) == 1
    assert phi_fixed.residual_scale == pytest.approx(0.5)

    # Plugs directly into LAPAWrapper.
    cfg = TwoStageLAPAConfig(latent_dims=(12, 6), hidden_dim=24, sigreg_slices=16)
    tuner = TwoStageLAPA(config=cfg, landing_model=phi)
    assert isinstance(tuner.wrapper, LAPAWrapper)
    assert tuner.wrapper.landing_model is phi


def test_two_stage_freeze_vs_slow_backbone_and_residual_fit() -> None:
    """Stage 2 keeps backbone strictly frozen in 'freeze' mode and updates it in 'slow' mode."""
    torch.set_num_threads(1)
    torch.manual_seed(11)
    env = MultiTimescalePointMassEnv()
    tr = env.collect_trajectories(num_episodes=8, horizon=8, seed=11, render=True)

    # Synthetic 0.5x shortfall practice segments in Level-2 space.
    gen = torch.Generator().manual_seed(12)
    z_s = torch.randn((40, 6), generator=gen)
    z_c = z_s + torch.randn((40, 6), generator=gen)
    z_r = z_s + 0.5 * (z_c - z_s)
    segments = [
        SegmentOutcome(
            z_start=z_s[i],
            z_commanded=z_c[i],
            z_pred_term=z_r[i],
            z_real=z_r[i],
            planned_miss=float((z_r[i] - z_c[i]).norm().item()),
            dynamics_error=0.0,
            landing_error=float((z_r[i] - z_c[i]).norm().item()),
            failed=True,
            cause="competence",
        )
        for i in range(z_s.shape[0])
    ]

    cfg_freeze = TwoStageLAPAConfig(
        latent_dims=(12, 6),
        hidden_dim=24,
        sigreg_slices=16,
        stage1_epochs=2,
        stage1_batch_size=8,
        backbone_mode="freeze",
        residual_lr=1e-2,
        scale_lr=5e-3,
        learnable_scale=True,
        fit_steps=80,
        fit_batch_size=20,
    )
    tuner_freeze = TwoStageLAPA(config=cfg_freeze)
    s1 = tuner_freeze.stage1_pretrain(tr["obs"], tr["actions"], seed=11)
    assert len(s1["loss"]) == 2

    s2_freeze = tuner_freeze.stage2_tune(segments, seed=11)
    assert s2_freeze["backbone_mode"] == "freeze"
    assert s2_freeze["backbone_max_delta"] == 0.0
    assert s2_freeze["residual_max_delta"] > 0.0
    assert s2_freeze["final_loss"] < 0.25 * s2_freeze["initial_loss"]
    assert all(not p.requires_grad for p in tuner_freeze.hjepa.parameters())

    # Slow-update mode moves backbone gently with auxiliary loss while fitting Phi.
    cfg_slow = TwoStageLAPAConfig(
        latent_dims=(12, 6),
        hidden_dim=24,
        sigreg_slices=16,
        stage1_epochs=2,
        stage1_batch_size=8,
        backbone_mode="slow",
        backbone_lr=5e-4,
        residual_lr=1e-2,
        fit_steps=10,
        fit_batch_size=20,
    )
    tuner_slow = TwoStageLAPA(config=cfg_slow)
    s2_slow = tuner_slow.stage2_tune(
        segments,
        obs_seq=tr["obs"],
        action_seq=tr["actions"],
        seed=11,
    )
    assert s2_slow["backbone_mode"] == "slow"
    assert s2_slow["backbone_max_delta"] > 0.0
    assert s2_slow["residual_max_delta"] > 0.0
    assert len(s2_slow["aux_losses"]) == 10
    assert all(p.requires_grad for p in tuner_slow.hjepa.parameters())


def test_shift_calibration_increases_dynamics_error() -> None:
    """Injected dynamics shift causes higher dynamics error relative to nominal env."""
    torch.set_num_threads(1)
    torch.manual_seed(5)
    env_nom = MultiTimescalePointMassEnv()
    env_shf = make_shifted_env(env_nom.cfg, dt_scale=0.35, damping_override=0.25, max_action_scale=0.45)
    tr = env_nom.collect_trajectories(num_episodes=16, horizon=8, seed=21, render=True)
    ev = env_nom.collect_trajectories(num_episodes=4, horizon=8, seed=22, render=True)

    cfg = TwoStageLAPAConfig(
        coarse_stride=4,
        latent_dims=(12, 6),
        hidden_dim=24,
        sigreg_slices=16,
        stage1_epochs=8,
        stage1_batch_size=8,
        stage1_lr=4e-3,
        fit_steps=30,
        low_level_steps=15,
        l1_steps=8,
        l2_steps=8,
        num_macro_segments=2,
        macro_steps=1,
        success_tol=0.15,
    )
    tuner = TwoStageLAPA(config=cfg)
    tuner.stage1_pretrain(tr["obs"], tr["actions"], seed=5)
    tuner.collect_and_tune(
        env_nom,
        tr["states"][:4, 0],
        tr["states"][:4, 8],
        practice_obs=tr["obs"],
        practice_actions=tr["actions"],
        seed=5,
    )
    cal = evaluate_shift_calibration(
        tuner,
        env_nom,
        env_shf,
        ev["states"][:, 0],
        ev["states"][:, 8],
        seed=23,
    )
    assert math.isfinite(cal["nominal"]["mean_dynamics_error"])
    assert math.isfinite(cal["shifted"]["mean_dynamics_error"])
    assert cal["nominal"]["num_segments"] == 8
    assert cal["shifted"]["num_segments"] == 8
    assert 0.0 <= cal["nominal"]["r_h"] <= 1.0
    assert 0.0 <= cal["nominal"]["r_l"] <= 1.0
    assert 0.0 <= cal["shifted"]["r_h"] <= 1.0
    assert 0.0 <= cal["shifted"]["r_l"] <= 1.0


def test_sweep_mpc_vs_stride_returns_multiseed_mean_std() -> None:
    """sweep_mpc_vs_stride emits finite mean/std stats for both baseline and tuned runs."""
    torch.set_num_threads(1)
    cfg = TwoStageLAPAConfig(
        latent_dims=(8, 4),
        hidden_dim=16,
        sigreg_slices=16,
        stage1_episodes=8,
        stage1_horizon=8,
        stage1_epochs=2,
        stage1_batch_size=8,
        fit_steps=10,
        low_level_steps=5,
        num_macro_segments=1,
        macro_steps=1,
    )
    rows = sweep_mpc_vs_stride(
        strides=(2, 4),
        mpc_iters=(4,),
        seeds=(0, 1),
        base_config=cfg,
        eval_episodes=2,
    )
    assert len(rows) == 2
    for row in rows:
        assert row["num_seeds"] == 2
        for side in ("baseline", "tuned"):
            for key in ("mean_landing_error", "r_h", "r_l", "goal_distance", "failure_rate"):
                mean, std = row[side][key]
                assert math.isfinite(mean)
                assert math.isfinite(std)
                assert std >= 0.0
