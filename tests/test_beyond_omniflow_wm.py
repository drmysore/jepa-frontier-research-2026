"""Comprehensive unit & 4-axis benchmark tests for OmniFlow-WM (Beyond-JEPA)."""

from __future__ import annotations

import pytest
import torch

from jepa_frontier.beyond_jepa.omniflow_wm import (
    DeterministicJEPA,
    OmniFlowBenchmarkEnv,
    OmniFlowConfig,
    OmniFlowVelocityNet,
    OmniFlowWM,
    RobustWorldEncoder,
    compute_auroc,
    count_parameters,
    epistemic_surprise_score,
    evaluate_multimodal_axis,
    fork_sensitivity_loss,
    plan_epistemic_mppi,
    run_omniflow_ablation_suite,
    semigroup_flow_loss,
)
from jepa_frontier.sigreg import effective_rank


@pytest.fixture(scope="module")
def suite_bundle() -> dict:
    """Run the controlled 4-axis ablation suite once for fast, reproducible verification."""
    return run_omniflow_ablation_suite(seed=42, verbose=False, return_models=True)


def test_robust_world_encoder_vector_and_pixel_modes() -> None:
    """RobustWorldEncoder handles both vector state+distractors and 2D pixel frames cleanly."""
    torch.manual_seed(0)
    env = OmniFlowBenchmarkEnv()
    ds = env.sample_dataset(num_episodes=12, horizon=4, seed=7)

    # Vector mode
    enc_vec = RobustWorldEncoder(obs_dim=env.obs_dim, latent_dim=8, hidden_dim=32)
    gates_init = enc_vec.gate_values()
    assert gates_init.shape == (env.obs_dim,)
    # Symmetric initialization: zero prior knowledge of which channels are distractors
    assert torch.allclose(gates_init, torch.full_like(gates_init, 0.25), atol=1e-5)
    assert float(enc_vec.gate_sparsity_loss().item()) == pytest.approx(0.25, abs=1e-5)

    z_vec = enc_vec(ds["obs"])
    assert z_vec.shape == (12, 5, 8)
    assert torch.isfinite(z_vec).all()
    assert effective_rank(z_vec.reshape(-1, 8)) > 1.5

    # 2D pixel frame mode
    frames = env.render_pixel_obs(ds["states"][:4, :3], ds["distractors"][:4, :3], image_size=16)
    assert frames.shape == (4, 3, 2, 16, 16)
    enc_pix = RobustWorldEncoder(obs_dim=env.obs_dim, latent_dim=8, hidden_dim=32, in_channels=2)
    z_pix = enc_pix(frames)
    assert z_pix.shape == (4, 3, 8)
    assert torch.isfinite(z_pix).all()
    assert enc_pix.gate_values() is None
    assert float(enc_pix.gate_sparsity_loss().item()) == 0.0


def test_omniflow_velocity_net_and_solvers() -> None:
    """OmniFlowVelocityNet supports Euler/Heun ODE solvers, variable horizons, and deterministic RNG."""
    torch.manual_seed(1)
    cfg = OmniFlowConfig(obs_dim=16, latent_dim=8, action_dim=2, hidden_dim=32, max_horizon=8)
    model = OmniFlowWM(cfg)
    assert isinstance(model.velocity_net, OmniFlowVelocityNet)

    z0 = torch.randn(5, 8)
    acts = torch.randn(5, 6, 2).clamp(-1.0, 1.0)

    # Direct velocity field evaluation
    x_tau = torch.randn(5, 8)
    tau = torch.full((5, 1), 0.4)
    vel = model.velocity_net(x_tau, tau, z0, acts[:, :4, :], delta=4)
    assert vel.shape == (5, 8)
    assert torch.isfinite(vel).all()

    # Euler & Heun ODE integration + reproducibility with torch.Generator
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    p_euler_1 = model.sample_flow(z0, acts[:, :4, :], delta=4, num_particles=4, ode_steps=4, solver="euler", generator=g1)
    p_euler_2 = model.sample_flow(z0, acts[:, :4, :], delta=4, num_particles=4, ode_steps=4, solver="euler", generator=g2)
    assert p_euler_1.shape == (5, 4, 8)
    assert torch.allclose(p_euler_1, p_euler_2, atol=1e-6)

    p_heun = model.sample_flow(z0, acts[:, :4, :], delta=4, num_particles=3, ode_steps=4, solver="heun", generator=torch.Generator().manual_seed(5))
    assert p_heun.shape == (5, 3, 8)
    assert torch.isfinite(p_heun).all()

    # Autoregressive and direct multi-step trajectory sampling
    traj_ar = model.sample_trajectory(z0, acts, num_particles=3, ode_steps=2, mode="autoregressive", generator=torch.Generator().manual_seed(9))
    traj_dir = model.sample_trajectory(z0, acts, num_particles=3, ode_steps=2, mode="direct", generator=torch.Generator().manual_seed(9))
    assert traj_ar.shape == (5, 3, 6, 8)
    assert traj_dir.shape == (5, 3, 6, 8)
    assert torch.isfinite(traj_ar).all() and torch.isfinite(traj_dir).all()


def test_end_to_end_gradient_flow_zero_ema() -> None:
    """Full OmniFlowWM objective backpropagates cleanly with zero EMA or target network copies."""
    torch.manual_seed(2)
    env = OmniFlowBenchmarkEnv()
    ds = env.sample_dataset(num_episodes=16, horizon=6, seed=21)
    cfg = OmniFlowConfig(obs_dim=env.obs_dim, latent_dim=8, action_dim=env.action_dim, hidden_dim=32)
    model = OmniFlowWM(cfg)

    # Verify zero EMA / momentum target encoder modules
    module_names = [name for name, _ in model.named_modules()]
    assert not any("ema" in n.lower() or "target" in n.lower() for n in module_names)

    out = model.compute_loss(ds["obs"], ds["actions"], generator=torch.Generator().manual_seed(3))
    expected_keys = {
        "loss",
        "flow_loss",
        "drift_loss",
        "radius_loss",
        "dir_flow_loss",
        "semigroup_loss",
        "fork_loss",
        "sigreg_loss",
        "gate_loss",
        "embeddings",
    }
    assert expected_keys.issubset(out.keys())
    assert torch.isfinite(out["loss"])

    out["loss"].backward()

    # Check gradients flow into encoder (including salience gates), velocity_net, and fork heads
    assert model.encoder.gate_logits.grad is not None
    assert model.encoder.gate_logits.grad.abs().sum().item() > 0.0
    for group_name, mod in [
        ("encoder", model.encoder),
        ("velocity_net", model.velocity_net),
        ("fork_inv_1", model.fork_inv_1),
        ("fork_inv_m", model.fork_inv_m),
    ]:
        grads = [p.grad for p in mod.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), f"Missing/NaN grad in {group_name}"
        assert sum(g.abs().sum().item() for g in grads) > 0.0, f"Zero grad in {group_name}"


def test_semigroup_flow_loss_reduces_associativity_defect(suite_bundle: dict) -> None:
    """semigroup_flow_loss validates inputs, decreases associativity defect, and slashes LRC drift."""
    torch.manual_seed(4)
    cfg = OmniFlowConfig(obs_dim=16, latent_dim=8, action_dim=2, hidden_dim=32)
    model = OmniFlowWM(cfg)
    z0 = torch.randn(12, 8)
    acts = torch.randn(12, 6, 2).clamp(-1.0, 1.0)

    with pytest.raises(ValueError):
        semigroup_flow_loss(model, z0, acts[:, :1, :])
    with pytest.raises(ValueError):
        semigroup_flow_loss(model, z0, acts, split_k=6)

    opt = torch.optim.Adam(model.velocity_net.parameters(), lr=8e-3)
    init_loss = float(
        semigroup_flow_loss(model, z0, acts, split_k=3, generator=torch.Generator().manual_seed(11)).item()
    )
    for step in range(15):
        opt.zero_grad()
        loss = semigroup_flow_loss(model, z0, acts, split_k=3, generator=torch.Generator().manual_seed(11 + step))
        loss.backward()
        opt.step()
    final_loss = float(
        semigroup_flow_loss(model, z0, acts, split_k=3, generator=torch.Generator().manual_seed(11)).item()
    )
    assert final_loss < init_loss * 0.65

    # In the controlled ablation suite, semigroup consistency strictly slashes 8-step LRC drift
    models = suite_bundle["models"]
    assert models["OmniFlow-WM"]["lrc_drift_h8"] < models["OmniFlow-NoSG"]["lrc_drift_h8"]
    assert models["OmniFlow-WM"]["lrc_drift_h8"] < models["DeterministicJEPA"]["lrc_drift_h8"] * 0.5


def test_fork_sensitivity_loss_causal_separation(suite_bundle: dict) -> None:
    """fork_sensitivity_loss enforces sharp counterfactual separation and suppresses distractor gates."""
    torch.manual_seed(5)
    cfg = OmniFlowConfig(obs_dim=16, latent_dim=8, action_dim=2, hidden_dim=32)
    model = OmniFlowWM(cfg)
    z0 = torch.randn(10, 8, requires_grad=True)
    z1 = torch.randn(10, 8)
    a1 = torch.ones(10, 2) * 0.8
    a2 = -a1

    # Both unsupervised (z_next_1=None) and factual-contrastive modes work & differentiate
    loss_unsup = fork_sensitivity_loss(model, z0, a1, a2, z_next_1=None, delta=1)
    loss_sup = fork_sensitivity_loss(model, z0, a1, a2, z_next_1=z1, delta=1)
    loss_multi = fork_sensitivity_loss(
        model, z0, torch.ones(10, 4, 2) * 0.7, -torch.ones(10, 4, 2) * 0.7, z_next_1=z1, delta=4
    )
    assert torch.isfinite(loss_unsup) and torch.isfinite(loss_sup) and torch.isfinite(loss_multi)
    (loss_sup + loss_multi).backward()
    assert z0.grad is not None and z0.grad.abs().sum().item() > 0.0

    # Trained OmniFlow-WM suppresses distractor gates far below physical state gates
    full_metrics = suite_bundle["models"]["OmniFlow-WM"]
    nofork_metrics = suite_bundle["models"]["OmniFlow-NoFork"]
    assert full_metrics["mean_state_gate"] > 5.0 * full_metrics["mean_distractor_gate"]
    assert full_metrics["mean_distractor_gate"] < nofork_metrics["mean_distractor_gate"] * 0.25


def test_multimodal_branching_no_midpoint_collapse(suite_bundle: dict) -> None:
    """Axis 1: OmniFlow-WM resolves bimodal hazard bifurcations without mean/midpoint collapse."""
    models = suite_bundle["models"]
    det = models["DeterministicJEPA"]
    full = models["OmniFlow-WM"]

    assert full["multimodal_min_mode_err"] < det["multimodal_min_mode_err"] * 0.35
    assert full["midpoint_collapse_rate"] < det["midpoint_collapse_rate"] * 0.65

    # Also verify Heun 2nd-order solver on trained OmniFlow-WM
    mm_heun = evaluate_multimodal_axis(
        suite_bundle["trained_models"]["OmniFlow-WM"],
        suite_bundle["eval_data"]["mm_eval"],
        num_particles=8,
        ode_steps=4,
        solver="heun",
        seed=99,
    )
    assert mm_heun["multimodal_min_mode_err"] < det["multimodal_min_mode_err"] * 0.40


def test_ood_distractor_robustness_and_probe_r2(suite_bundle: dict) -> None:
    """Axis 2: OmniFlow-WM beats DeterministicJEPA and OmniFlow-NoFork under OOD distractor bursts."""
    models = suite_bundle["models"]
    det = models["DeterministicJEPA"]
    nofork = models["OmniFlow-NoFork"]
    full = models["OmniFlow-WM"]

    assert full["ood_rollout_mse"] < det["ood_rollout_mse"] * 0.20
    assert full["ood_rollout_mse"] < nofork["ood_rollout_mse"] * 0.50
    assert full["ood_probe_r2"] > det["ood_probe_r2"] + 0.40
    assert full["ood_probe_r2"] > nofork["ood_probe_r2"] + 1.00
    assert full["ood_probe_r2"] > 0.60


def test_epistemic_surprise_ood_anomaly_auroc(suite_bundle: dict) -> None:
    """Axis 4 (AUROC): epistemic_surprise_score detects OOD physics faults with >0.95 AUROC."""
    full_model = suite_bundle["trained_models"]["OmniFlow-WM"]
    anom_eval = suite_bundle["eval_data"]["anom_eval"]

    out = epistemic_surprise_score(
        full_model,
        anom_eval["obs"],
        anom_eval["actions"],
        num_particles=8,
        ode_steps=4,
        seed=77,
    )
    bsz, t_len = anom_eval["actions"].shape[0], anom_eval["actions"].shape[1]
    assert out["surprise"].shape == (bsz,)
    assert out["voe_residual"].shape == (bsz,)
    assert out["epistemic_dispersion"].shape == (bsz,)
    assert out["per_step_surprise"].shape == (bsz, t_len)
    assert torch.isfinite(out["surprise"]).all()

    labels = anom_eval["labels"]
    normal_mean = float(out["surprise"][labels == 0].mean().item())
    anom_mean = float(out["surprise"][labels == 1].mean().item())
    assert anom_mean > normal_mean * 2.0

    auroc = compute_auroc(out["surprise"], labels)
    assert auroc >= 0.95
    assert suite_bundle["models"]["OmniFlow-WM"]["ood_anomaly_auroc"] > suite_bundle["models"]["DeterministicJEPA"]["ood_anomaly_auroc"]


def test_epistemic_mppi_beats_cem_and_random(suite_bundle: dict) -> None:
    """Axis 3: Risk-sensitive Epistemic MPPI outperforms both DeterministicJEPA CEM and random actions."""
    env: OmniFlowBenchmarkEnv = suite_bundle["env"]
    plan_tasks = suite_bundle["eval_data"]["plan_tasks"]
    full_model: OmniFlowWM = suite_bundle["trained_models"]["OmniFlow-WM"]

    # Direct API check on plan_epistemic_mppi
    z_start = full_model.encode(env.make_obs(plan_tasks["start_states"][0], plan_tasks["start_dist"][0]))
    z_goal = full_model.encode(plan_tasks["goal_obs"][0])
    plan_out = plan_epistemic_mppi(
        full_model,
        z_start,
        z_goal,
        horizon=6,
        num_candidates=24,
        num_iters=2,
        num_particles=4,
        ode_steps=2,
        risk_weight=2.0,
        seed=12,
    )
    assert plan_out["best_actions"].shape == (6, 2)
    assert plan_out["best_actions"].abs().max().item() <= 1.0 + 1e-6
    assert plan_out["particle_trajectories"].shape == (4, 6, full_model.latent_dim)
    assert plan_out["best_epistemic_std"] >= 0.0

    # Random-action baseline on identical planning tasks (12 total steps matching 3-phase MPC)
    gen = torch.Generator().manual_seed(999)
    rand_dists: list[float] = []
    rand_succs: list[float] = []
    for i in range(plan_tasks["start_states"].shape[0]):
        s_box = plan_tasks["start_states"][i].unsqueeze(0)
        d_box = plan_tasks["start_dist"][i].unsqueeze(0)
        rand_acts = (torch.rand((12, 2), generator=gen) * 2.0 - 1.0)
        for t in range(12):
            s_box, d_box = env.step(s_box, d_box, rand_acts[t : t + 1], generator=gen)
        dist = float((s_box.squeeze(0)[:2] - plan_tasks["goal_states"][i, :2]).norm().item())
        rand_dists.append(dist)
        rand_succs.append(1.0 if dist < 0.70 else 0.0)
    rand_mean_dist = sum(rand_dists) / len(rand_dists)
    rand_succ_rate = sum(rand_succs) / len(rand_succs)

    det = suite_bundle["models"]["DeterministicJEPA"]
    full = suite_bundle["models"]["OmniFlow-WM"]
    assert full["planning_goal_dist"] < det["planning_goal_dist"] * 0.60
    assert full["planning_goal_dist"] < rand_mean_dist * 0.50
    assert full["planning_success_rate"] > det["planning_success_rate"]
    assert full["planning_success_rate"] > rand_succ_rate
    assert full["hazard_avoidance_rate"] > det["hazard_avoidance_rate"]


def test_test_time_compute_scaling_curves(suite_bundle: dict) -> None:
    """Axis 4 (Scaling): Increasing ODE steps and particles strictly improves OmniFlow-WM, unlike DetJEPA."""
    det_scale = suite_bundle["models"]["DeterministicJEPA"]["test_time_scaling"]
    full_scale = suite_bundle["models"]["OmniFlow-WM"]["test_time_scaling"]

    # DeterministicJEPA cannot scale with test-time ODE steps or particles
    assert det_scale["ode_steps"][1] == pytest.approx(det_scale["ode_steps"][8])
    assert det_scale["num_particles"][1] == pytest.approx(det_scale["num_particles"][8])

    # OmniFlow-WM strictly improves with both N_ODE and K particles
    ode_errs = [full_scale["ode_steps"][n] for n in (1, 2, 4, 8)]
    part_errs = [full_scale["num_particles"][k] for k in (1, 4, 8)]
    assert ode_errs[0] > ode_errs[1] > ode_errs[2] > ode_errs[3]
    assert part_errs[0] > part_errs[1] > part_errs[2]
    assert ode_errs[-1] < ode_errs[0] * 0.50
    assert part_errs[-1] < part_errs[0] * 0.35


def test_benchmark_env_physics_and_anomalies() -> None:
    """OmniFlowBenchmarkEnv exhibits bimodal hazard branching, deterministic outer physics, and OOD faults."""
    env = OmniFlowBenchmarkEnv()

    # Inside hazard: opposite branches diverge sharply in y and vy
    s_haz = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    d0 = torch.zeros(1, env.distractor_dim)
    a0 = torch.tensor([[0.5, 0.0]])
    s_pos, _ = env.step(s_haz, d0, a0, branch_override=+1.0)
    s_neg, _ = env.step(s_haz, d0, a0, branch_override=-1.0)
    assert bool(env.in_hazard(s_haz).item())
    assert float((s_pos - s_neg).norm().item()) > 1.5

    # Outside hazard: completely deterministic regardless of branch_override
    s_safe = torch.tensor([[1.2, 1.2, 0.1, -0.1]])
    assert not bool(env.in_hazard(s_safe).item())
    s_a, _ = env.step(s_safe, d0, a0, branch_override=+1.0)
    s_b, _ = env.step(s_safe, d0, a0, branch_override=-1.0)
    assert torch.allclose(s_a, s_b)

    # Anomaly dataset balances normal and anomalous labels
    anom = env.sample_anomaly_eval(num_normal=12, num_anomalous=12, horizon=6, seed=3)
    assert int((anom["labels"] == 0).sum().item()) == 12
    assert int((anom["labels"] == 1).sum().item()) == 12


def test_full_omniflow_ablation_suite_four_axis_dominance(suite_bundle: dict) -> None:
    """OmniFlow-WM strictly beats DeterministicJEPA across ALL FOUR axes at matched parameter budgets."""
    models = suite_bundle["models"]
    assert set(models.keys()) == {
        "DeterministicJEPA",
        "OmniFlow-NoSG",
        "OmniFlow-NoFork",
        "OmniFlow-WM",
    }

    det = models["DeterministicJEPA"]
    no_sg = models["OmniFlow-NoSG"]
    no_fork = models["OmniFlow-NoFork"]
    full = models["OmniFlow-WM"]

    # Matched parameter budget (within 5%)
    param_ratio = full["num_params"] / det["num_params"]
    assert 0.95 <= param_ratio <= 1.05
    assert count_parameters(suite_bundle["trained_models"]["OmniFlow-WM"]) == full["num_params"]

    # Axis 1: Multimodal Branching
    assert full["multimodal_min_mode_err"] < det["multimodal_min_mode_err"]
    assert full["midpoint_collapse_rate"] < det["midpoint_collapse_rate"]

    # Axis 2: OOD Distractor Robustness (and Fork ablation proves causal necessity)
    assert full["ood_rollout_mse"] < det["ood_rollout_mse"]
    assert full["ood_probe_r2"] > det["ood_probe_r2"]
    assert full["ood_rollout_mse"] < no_fork["ood_rollout_mse"]
    assert full["ood_probe_r2"] > no_fork["ood_probe_r2"]

    # Axis 3: Long-Horizon Compositional Planning & Safety (and Semigroup ablation proves necessity)
    assert full["lrc_drift_h8"] < det["lrc_drift_h8"]
    assert full["lrc_drift_h8"] < no_sg["lrc_drift_h8"]
    assert full["planning_goal_dist"] < det["planning_goal_dist"]
    assert full["planning_success_rate"] > det["planning_success_rate"]
    assert full["hazard_avoidance_rate"] > det["hazard_avoidance_rate"]

    # Axis 4: Calibrated Uncertainty & Test-Time Scaling
    assert full["ood_anomaly_auroc"] > det["ood_anomaly_auroc"]
    assert full["test_time_scaling"]["ode_steps"][8] < full["test_time_scaling"]["ode_steps"][1]
    assert full["test_time_scaling"]["num_particles"][8] < full["test_time_scaling"]["num_particles"][1]
