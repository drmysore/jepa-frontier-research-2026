"""Unit tests for LAPA: Plan Where You Land (arXiv:2612.04158)."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from jepa_frontier.env import MultiTimescalePointMassEnv, WorldConfig
from jepa_frontier.hjepa import HJEPA, train_hjepa
from jepa_frontier.lapa import (
    LAPAWrapper,
    LandingModel,
    SegmentOutcome,
    aggregate_segment_outcomes,
    attribute_segment_failure,
)


@pytest.fixture(scope="module")
def trained_hjepa_bundle() -> tuple[MultiTimescalePointMassEnv, HJEPA, dict[str, torch.Tensor]]:
    """Train a compact CPU-friendly 2-level H-JEPA once for the test module."""
    torch.manual_seed(5)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=24, horizon=12, seed=5, render=False)
    model = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(12, 6),
        macro_action_dims=(6,),
        hidden_dim=48,
        lambdas=(0.15, 0.15),
        sigreg_slices=32,
        max_action=1.0,
    )
    train_hjepa(
        model,
        data["states"],
        data["actions"],
        epochs=18,
        batch_size=24,
        lr=5e-3,
        seed=5,
    )
    return env, model, data


def test_landing_model_near_identity_and_shortfall_fitting() -> None:
    """LandingModel initializes near identity and learns systematic 0.5x shortfall."""
    torch.manual_seed(0)
    latent_dim = 8
    phi = LandingModel(latent_dim=latent_dim, hidden_dim=64)

    # Near-identity check for both 1D and batched inputs before practice
    z_s_1d = torch.randn(latent_dim)
    z_c_1d = torch.randn(latent_dim)
    out_1d = phi(z_s_1d, z_c_1d)
    assert out_1d.shape == (latent_dim,)
    assert torch.allclose(out_1d, z_c_1d, atol=1e-3), (
        f"Untrained LandingModel deviated from identity: max diff={(out_1d - z_c_1d).abs().max().item()}"
    )

    z_s = torch.randn(128, latent_dim)
    z_c = z_s + torch.randn(128, latent_dim)
    out_batch = phi(z_s, z_c)
    assert out_batch.shape == (128, latent_dim)
    assert torch.allclose(out_batch, z_c, atol=1e-3)

    # Synthetic systematic 0.5x shortfall practice data: z_real = z_start + 0.5 * (z_cmd - z_start)
    z_real = z_s + 0.5 * (z_c - z_s)

    # Fit through LAPAWrapper using SegmentOutcome objects
    dummy_hjepa = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(12, latent_dim),
        macro_action_dims=(6,),
        hidden_dim=32,
        sigreg_slices=16,
    )
    wrapper = LAPAWrapper(dummy_hjepa, hidden_dim=64)
    segments = [
        SegmentOutcome(
            z_start=z_s[i],
            z_commanded=z_c[i],
            z_pred_term=z_real[i],
            z_real=z_real[i],
            planned_miss=float(torch.linalg.vector_norm(z_real[i] - z_c[i]).item()),
            dynamics_error=0.0,
            landing_error=float(torch.linalg.vector_norm(z_real[i] - z_c[i]).item()),
            failed=True,
            cause="competence",
        )
        for i in range(z_s.shape[0])
    ]

    metrics = wrapper.fit_landing_model(segments, steps=150, lr=1e-2, batch_size=64, seed=0)
    assert metrics["num_segments"] == 128
    assert metrics["final_loss"] < 0.05 * metrics["initial_loss"], (
        f"LandingModel failed to substantially reduce shortfall MSE: "
        f"{metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f}"
    )

    # Held-out generalization check on unseen shortfall pairs
    z_s_test = torch.randn(64, latent_dim)
    z_c_test = z_s_test + torch.randn(64, latent_dim)
    z_real_test = z_s_test + 0.5 * (z_c_test - z_s_test)
    with torch.no_grad():
        identity_err = torch.linalg.vector_norm(z_c_test - z_real_test, dim=-1).mean().item()
        phi_pred = wrapper.landing_model(z_s_test, z_c_test)
        phi_err = torch.linalg.vector_norm(phi_pred - z_real_test, dim=-1).mean().item()
    assert phi_err < 0.2 * identity_err, (
        f"Fitted LandingModel did not generalize to held-out shortfall pairs: {phi_err:.4f} vs {identity_err:.4f}"
    )


def test_attribute_segment_failure_competence_vs_dynamics_and_gating() -> None:
    """Failure attribution cleanly separates competence vs. dynamics and enforces rho_H/rho_L."""
    tol = 0.2
    n, d = 20, 6
    z_cmd = torch.zeros(n, d)

    # 1. Pure competence failures: z_pred_term misses z_cmd (p=1.0), dynamics accurate (e=0.0)
    z_pred_comp = torch.zeros(n, d)
    z_pred_comp[:, 0] = 1.0
    z_real_comp = z_pred_comp.clone()
    res_comp = attribute_segment_failure(z_cmd, z_pred_comp, z_real_comp, success_tol=tol)
    assert math.isclose(res_comp["r_h"], 1.0, abs_tol=1e-7)
    assert math.isclose(res_comp["r_l"], 0.0, abs_tol=1e-7)
    assert all(c == "competence" for c in res_comp["causes"])
    assert res_comp["update_landing_model"] is True
    assert res_comp["update_low_level_model"] is False

    # 2. Pure dynamics failures: Level-1 thought it hit z_cmd (p=0.0), reality diverged (e=1.0)
    z_pred_dyn = z_cmd.clone()
    z_real_dyn = torch.zeros(n, d)
    z_real_dyn[:, 1] = 1.0
    res_dyn = attribute_segment_failure(z_cmd, z_pred_dyn, z_real_dyn, success_tol=tol)
    assert math.isclose(res_dyn["r_h"], 0.0, abs_tol=1e-7)
    assert math.isclose(res_dyn["r_l"], 1.0, abs_tol=1e-7)
    assert all(c == "dynamics" for c in res_dyn["causes"])
    assert res_dyn["update_landing_model"] is False
    assert res_dyn["update_low_level_model"] is True

    # 3. All successes (l <= tol): neither level triggers
    z_real_ok = torch.zeros(n, d)
    z_real_ok[:, 0] = 0.05
    res_ok = attribute_segment_failure(z_cmd, z_cmd, z_real_ok, success_tol=tol)
    assert res_ok["r_h"] == 0.0
    assert res_ok["r_l"] == 0.0
    assert all(c == "success" for c in res_ok["causes"])
    assert res_ok["update_landing_model"] is False
    assert res_ok["update_low_level_model"] is False

    # 4. Exact threshold gating: rho_H=0.05 (1/20 triggers Phi), rho_L=0.50 (9/20 does NOT trigger M)
    z_pred_mix = z_cmd.clone()
    z_real_mix = z_cmd.clone()
    # Segment 0: competence failure (p=0.8, e=0.0) -> r_H = 1/20 = 0.05
    z_pred_mix[0, 0] = 0.8
    z_real_mix[0, 0] = 0.8
    # Segments 1..9 (9 segments): dynamics failures (p=0.0, e=0.8) -> r_L = 9/20 = 0.45 < 0.50
    z_real_mix[1:10, 1] = 0.8
    res_mix1 = attribute_segment_failure(
        z_cmd, z_pred_mix, z_real_mix, success_tol=tol, rho_h=0.05, rho_l=0.50
    )
    assert math.isclose(res_mix1["r_h"], 0.05, abs_tol=1e-7)
    assert math.isclose(res_mix1["r_l"], 0.45, abs_tol=1e-7)
    assert res_mix1["update_landing_model"] is True
    assert res_mix1["update_low_level_model"] is False

    # Now make 10/20 dynamics failures and 0 competence failures -> r_L = 0.50 >= 0.50 triggers M only
    z_pred_mix2 = z_cmd.clone()
    z_real_mix2 = z_cmd.clone()
    z_real_mix2[:10, 1] = 0.8
    res_mix2 = attribute_segment_failure(
        z_cmd, z_pred_mix2, z_real_mix2, success_tol=tol, rho_h=0.05, rho_l=0.50
    )
    assert math.isclose(res_mix2["r_h"], 0.0, abs_tol=1e-7)
    assert math.isclose(res_mix2["r_l"], 0.50, abs_tol=1e-7)
    assert res_mix2["update_landing_model"] is False
    assert res_mix2["update_low_level_model"] is True

    # 5. Single 1D segment + tie-break rule (p == e -> "competence")
    zc_1d = torch.zeros(d)
    zp_1d = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    zr_1d = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # p=0.5, e=0.5, l=1.0
    res_tie = attribute_segment_failure(zc_1d, zp_1d, zr_1d, success_tol=tol)
    assert res_tie["failed"] is True
    assert res_tie["cause"] == "competence"
    assert math.isclose(res_tie["planned_miss"], 0.5, abs_tol=1e-6)
    assert math.isclose(res_tie["dynamics_error"], 0.5, abs_tol=1e-6)
    assert math.isclose(res_tie["landing_error"], 1.0, abs_tol=1e-6)

    # 6. aggregate_segment_outcomes agrees with batched attribution
    outcomes = [
        SegmentOutcome(
            z_start=z_cmd[i],
            z_commanded=z_cmd[i],
            z_pred_term=z_pred_mix[i],
            z_real=z_real_mix[i],
            planned_miss=float(res_mix1["planned_miss"][i].item()),
            dynamics_error=float(res_mix1["dynamics_error"][i].item()),
            landing_error=float(res_mix1["landing_error"][i].item()),
            failed=bool(res_mix1["failed"][i].item()),
            cause=res_mix1["causes"][i],
        )
        for i in range(n)
    ]
    summary = aggregate_segment_outcomes(outcomes, rho_h=0.05, rho_l=0.50)
    assert math.isclose(summary.r_h, 0.05, abs_tol=1e-7)
    assert math.isclose(summary.r_l, 0.45, abs_tol=1e-7)
    assert summary.update_landing_model is True
    assert summary.update_low_level_model is False


def test_plan_landing_aware_bounded_actions_and_proposition3_compensation(
    trained_hjepa_bundle: tuple[MultiTimescalePointMassEnv, HJEPA, dict[str, torch.Tensor]],
) -> None:
    """plan_landing_aware outputs bounded actions and compensates for 0.5x shortfall (Prop. 3)."""
    _, model, data = trained_hjepa_bundle
    wrapper = LAPAWrapper(model, hidden_dim=64)

    obs_start = data["states"][0, 0]
    obs_goal = data["states"][0, 8]

    # 1. Valid bounded actions (GD & CEM), train mode preserved, no grad pollution
    model.zero_grad()
    wrapper.landing_model.zero_grad()
    model.train()
    wrapper.landing_model.train()

    plan_gd = wrapper.plan_landing_aware(
        obs_start=obs_start,
        obs_goal=obs_goal,
        macro_steps=2,
        l2_steps=16,
        l1_steps=16,
        planner="gd",
    )
    assert model.training and wrapper.landing_model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in wrapper.landing_model.parameters())
    assert plan_gd["actions"].shape == (model.coarse_stride, model.action_dim)
    assert torch.isfinite(plan_gd["actions"]).all()
    assert plan_gd["actions"].abs().max().item() <= model.max_action + 1e-6

    gen = torch.Generator().manual_seed(42)
    plan_cem = wrapper.plan_landing_aware(
        obs_start=data["states"][:2, 0],
        obs_goal=data["states"][:2, 8],
        macro_steps=2,
        planner="cem",
        cem_samples=24,
        cem_elites=6,
        cem_iters=4,
        generator=gen,
    )
    assert plan_cem["actions"].shape == (2, model.coarse_stride, model.action_dim)
    assert torch.isfinite(plan_cem["actions"]).all()
    assert plan_cem["actions"].abs().max().item() <= model.max_action + 1e-6

    # 2. Proposition 3 ("Correct, do not penalise"):
    # With Phi modeling a systematic 0.5x shortfall, landing-aware planning commands
    # farther subgoals (~2x displacement) so realized landings hit the target.
    torch.manual_seed(77)
    l2_dim = 4
    prop3_hjepa = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(8, l2_dim),
        macro_action_dims=(l2_dim,),
        hidden_dim=32,
        sigreg_slices=16,
    )

    class _LinearMacroPredictor(torch.nn.Module):
        """Exact smooth Level-2 predictor f_H(z, u) = z + 1.5 * u."""

        def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            return z + 1.5 * action

    prop3_hjepa.predictors[1] = _LinearMacroPredictor()
    prop3_wrapper = LAPAWrapper(prop3_hjepa, hidden_dim=64)

    with torch.no_grad():
        z2_start = prop3_hjepa.encode_level2(obs_start)
        delta_goal = torch.tensor([0.4, -0.3, 0.25, -0.35], dtype=z2_start.dtype)
        z2_goal = z2_start + delta_goal

    # Fit LandingModel Phi on 0.5x systematic shortfall around z2_start
    n_train = 192
    z_s_train = z2_start.unsqueeze(0) + 0.5 * torch.randn(n_train, l2_dim)
    z_c_train = z_s_train + 1.5 * (2.0 * torch.rand(n_train, l2_dim) - 1.0)
    z_r_train = z_s_train + 0.5 * (z_c_train - z_s_train)
    fit_stats = prop3_wrapper.fit_landing_model(
        (z_s_train, z_c_train, z_r_train), steps=150, lr=1e-2, batch_size=64, seed=77
    )
    assert fit_stats["final_loss"] < 1e-3

    def fixed_goal_cost(z_end: torch.Tensor, _unused: torch.Tensor) -> torch.Tensor:
        return (z_end - z2_goal.unsqueeze(0)).pow(2).mean(dim=-1)

    plan_std = prop3_wrapper.plan_landing_aware(
        obs_start=obs_start,
        obs_goal=obs_goal,
        macro_steps=1,
        l2_steps=50,
        l1_steps=8,
        l2_lr=0.15,
        planner="gd",
        goal_cost_fn=fixed_goal_cost,
        use_landing_model=False,
    )
    plan_lapa = prop3_wrapper.plan_landing_aware(
        obs_start=obs_start,
        obs_goal=obs_goal,
        macro_steps=1,
        l2_steps=50,
        l1_steps=8,
        l2_lr=0.15,
        planner="gd",
        goal_cost_fn=fixed_goal_cost,
        use_landing_model=True,
    )

    c0_std = plan_std["z2_subgoal"]
    c0_lapa = plan_lapa["z2_subgoal"]

    cmd_dist_std = torch.linalg.vector_norm(c0_std - z2_start).item()
    cmd_dist_lapa = torch.linalg.vector_norm(c0_lapa - z2_start).item()

    # Under 0.5x shortfall, LAPA must command ~2x farther than standard H-JEPA
    assert cmd_dist_lapa > 1.7 * cmd_dist_std, (
        f"Expected LAPA to command farther subgoal to compensate for 0.5x shortfall: "
        f"lapa={cmd_dist_lapa:.4f} vs std={cmd_dist_std:.4f}"
    )

    # Actual realized landing under the true 0.5x shortfall environment
    actual_std = z2_start + 0.5 * (c0_std - z2_start)
    actual_lapa = z2_start + 0.5 * (c0_lapa - z2_start)
    goal_err_std = torch.linalg.vector_norm(actual_std - z2_goal).item()
    goal_err_lapa = torch.linalg.vector_norm(actual_lapa - z2_goal).item()

    assert goal_err_lapa < 0.15 * goal_err_std, (
        f"LAPA compensation did not land much closer to goal under 0.5x shortfall: "
        f"lapa_err={goal_err_lapa:.4f} vs std_err={goal_err_std:.4f}"
    )


def test_closed_loop_lapa_round_on_trained_hjepa_and_env(
    trained_hjepa_bundle: tuple[MultiTimescalePointMassEnv, HJEPA, dict[str, torch.Tensor]],
) -> None:
    """Full closed-loop LAPA adaptation round executes, attributes failures, and updates levels."""
    env, base_model, _ = trained_hjepa_bundle
    model = copy.deepcopy(base_model)
    wrapper = LAPAWrapper(model, hidden_dim=48, rho_h=0.05, rho_l=0.50, success_tol=0.1)

    gen = torch.Generator().manual_seed(123)
    start_states = env.reset_states(batch_size=4, generator=gen)
    goal_states = env.reset_states(batch_size=4, generator=gen)

    # Round 1: execute closed-loop rollout in nominal env
    metrics_r1 = wrapper.run_closed_loop_round(
        env=env,
        start_states=start_states,
        goal_states=goal_states,
        num_macro_segments=2,
        macro_steps=2,
        success_tol=0.05,
        l2_steps=12,
        l1_steps=12,
        fit_steps=60,
        low_level_steps=25,
        seed=1,
    )

    assert len(metrics_r1["segments"]) == 8  # 4 episodes x 2 macro segments
    assert len(wrapper.pooled_segments) == 8
    assert metrics_r1["final_states"].shape == (4, 6)
    assert math.isfinite(metrics_r1["mean_landing_error"])
    assert math.isfinite(metrics_r1["goal_distance"])
    assert 0.0 <= metrics_r1["r_h"] <= 1.0
    assert 0.0 <= metrics_r1["r_l"] <= 1.0
    assert metrics_r1["r_h"] + metrics_r1["r_l"] <= 1.0 + 1e-6
    assert metrics_r1["updated_landing_model"] or metrics_r1["updated_low_level_model"]

    if metrics_r1["updated_landing_model"]:
        assert "landing_model" in metrics_r1["updated_levels"]
        fit_m = metrics_r1["landing_fit_metrics"]
        assert fit_m is not None
        assert fit_m["final_loss"] < fit_m["initial_loss"]

    # Round 2: run under strong dynamics shift (heavy damping & larger dt)
    shifted_env = MultiTimescalePointMassEnv(
        WorldConfig(dt=0.30, damping=0.35, max_action=1.0)
    )
    metrics_shift = wrapper.run_closed_loop_round(
        env=shifted_env,
        start_states=start_states,
        goal_states=goal_states,
        num_macro_segments=2,
        macro_steps=2,
        success_tol=0.05,
        l2_steps=12,
        l1_steps=12,
        fit_steps=50,
        low_level_steps=25,
        seed=2,
    )
    assert len(wrapper.pooled_segments) == 16
    assert math.isfinite(metrics_shift["mean_landing_error"])
    assert math.isfinite(metrics_shift["goal_distance"])
    if metrics_shift["updated_low_level_model"]:
        assert "low_level" in metrics_shift["updated_levels"]
        low_m = metrics_shift["low_level_fit_metrics"]
        assert low_m is not None
        assert low_m["final_loss"] < low_m["initial_loss"]
