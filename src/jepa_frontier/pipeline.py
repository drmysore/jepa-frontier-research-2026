"""End-to-end Train -> Diagnose -> Align -> Plan JEPA pipeline on CPU.

Chains together:
    1. LeWorldModel (arXiv:2603.19312) trained from raw 2-channel pixels.
    2. Representation & dynamics diagnostics: SIGReg effective rank, ridge state
       probe R^2, and Latent Rollout Consistency (LRC, arXiv:2610.37588).
    3. Time-to-Goal temporal metric (T2G-JEPA, arXiv:2611.05847) trained on
       frozen latent trajectories.
    4. Counterfactual candidate generation from ``plan_cem`` executed in the
       true environment, followed by bounded permutation-equivariant D-JEPA
       rescoring (arXiv:2609.24749).
    5. Held-out closed-loop planning comparison: initial vs. random vs. native
       LeWM CEM vs. D-JEPA rescored CEM physical distance to goal.
"""

from __future__ import annotations

from typing import Any

import torch

from jepa_frontier.d_jepa import DJEPARescorer, measure_decision_local_gap
from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import LeWorldModel, train_lewm
from jepa_frontier.sigreg import effective_rank
from jepa_frontier.t2g_lrc import (
    POINT_MASS_STATE_NAMES,
    TimeToGoalMetric,
    evaluate_world_model_lrc,
    fit_linear_state_probe,
    temporal_ranking_accuracy,
    train_t2g_metric,
)


def _execute_action_sequences(
    env: MultiTimescalePointMassEnv,
    start_states: torch.Tensor,
    action_seqs: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Execute action sequences ``(N, K, H, A)`` in ``env`` and return final states ``(N, K, 6)``."""
    num_tasks, num_cand, horizon, action_dim = action_seqs.shape
    gen = torch.Generator(device=start_states.device).manual_seed(seed)
    state = start_states.unsqueeze(1).expand(num_tasks, num_cand, start_states.shape[-1]).reshape(
        num_tasks * num_cand, start_states.shape[-1]
    ).clone()
    flat_actions = action_seqs.reshape(num_tasks * num_cand, horizon, action_dim)
    for t in range(horizon):
        state = env.step(state, flat_actions[:, t], generator=gen)
    return state.reshape(num_tasks, num_cand, -1)


def _build_counterfactual_batch(
    env: MultiTimescalePointMassEnv,
    model: LeWorldModel,
    start_states: torch.Tensor,
    goal_states: torch.Tensor,
    *,
    plan_horizon: int,
    num_candidates: int,
    num_samples: int = 48,
    num_iters: int = 4,
    num_elites: int = 8,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Generate ``plan_cem`` candidates and measure native vs. realized physical costs."""
    gen = torch.Generator(device=start_states.device).manual_seed(seed)
    action_bound = float(env.cfg.max_action)

    with torch.no_grad():
        obs_start = env.render_pixels(start_states)
        obs_goal = env.render_pixels(goal_states)
        z_start = model.encode(obs_start)  # (N, D)
        z_goal = model.encode(obs_goal)  # (N, D)

        cem_out = model.plan_cem(
            z_start=z_start,
            z_goal=z_goal,
            horizon=plan_horizon,
            num_samples=num_samples,
            num_iters=num_iters,
            num_elites=num_elites,
            action_bound=action_bound,
            generator=gen,
        )
        cem_actions = cem_out["actions"]  # (N, H, A)
        mean_actions = cem_out["mean_actions"]  # (N, H, A)

        num_tasks, _, action_dim = cem_actions.shape
        extra = num_candidates - 1
        # Mix small local perturbations and broader exploratory perturbations
        # around the CEM mean so the shortlist has genuine ranking tension.
        noise = torch.randn(
            (num_tasks, extra, plan_horizon, action_dim),
            device=start_states.device,
            dtype=start_states.dtype,
            generator=gen,
        )
        scales = torch.linspace(0.15, 0.75, extra, device=start_states.device, dtype=start_states.dtype)
        perturbed = torch.clamp(
            mean_actions.unsqueeze(1) + scales.view(1, extra, 1, 1) * noise,
            -action_bound,
            action_bound,
        )
        candidates = torch.cat([cem_actions.unsqueeze(1), perturbed], dim=1)  # (N, K, H, A)

        z0_rep = z_start.unsqueeze(1).expand(num_tasks, num_candidates, -1).reshape(
            num_tasks * num_candidates, -1
        )
        flat_cand = candidates.reshape(num_tasks * num_candidates, plan_horizon, action_dim)
        z_traj = model.rollout(z0_rep, flat_cand)
        z_pred = z_traj[:, -1, :].reshape(num_tasks, num_candidates, -1)  # (N, K, D)
        native_costs = torch.linalg.norm(z_pred - z_goal.unsqueeze(1), dim=-1)  # (N, K)

    final_states = _execute_action_sequences(env, start_states, candidates, seed=seed + 17)
    realized_costs = torch.linalg.norm(
        final_states[..., :2] - goal_states[:, None, :2], dim=-1
    )  # (N, K)

    return {
        "candidates": candidates,
        "cem_actions": cem_actions,
        "z_start": z_start,
        "z_goal": z_goal,
        "z_pred": z_pred,
        "native_costs": native_costs,
        "realized_costs": realized_costs,
    }


def run_jepa_world_model_pipeline(
    seed: int = 0,
    train_episodes: int = 64,
    eval_episodes: int = 24,
    horizon: int = 10,
    lewm_steps: int = 80,
    t2g_steps: int = 160,
    djepa_epochs: int = 45,
) -> dict[str, Any]:
    """Run the integrated Train -> Diagnose -> Align -> Plan JEPA pipeline on CPU."""
    if horizon < 2:
        raise ValueError(f"horizon must be >= 2, got {horizon}")
    if train_episodes < 4 or eval_episodes < 2:
        raise ValueError(
            f"Need train_episodes >= 4 and eval_episodes >= 2, got {train_episodes}, {eval_episodes}"
        )

    torch.manual_seed(seed)
    env = MultiTimescalePointMassEnv()

    train_data = env.collect_trajectories(
        num_episodes=train_episodes, horizon=horizon, seed=seed, render=True
    )
    eval_data = env.collect_trajectories(
        num_episodes=eval_episodes, horizon=horizon, seed=seed + 1000, render=True
    )

    # 1. Train end-to-end pixel LeWorldModel
    model = LeWorldModel(
        in_channels=2,
        latent_dim=32,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.1,
        num_slices=128,
        num_knots=17,
        t_max=3.0,
        rollout_horizon=min(3, horizon),
    )
    lewm_history = train_lewm(
        model=model,
        obs=train_data["obs"],
        actions=train_data["actions"],
        steps=lewm_steps,
        lr=3e-3,
        batch_size=min(32, train_episodes),
        weight_decay=1e-4,
        grad_clip=1.0,
        seed=seed + 11,
    )

    # 2. Diagnose representation & rollout faithfulness on held-out episodes
    model.eval()
    with torch.no_grad():
        z_train = model.encode(train_data["obs"])  # (E_tr, T+1, D)
        z_eval = model.encode(eval_data["obs"])  # (E_ev, T+1, D)

    eff_rank = float(effective_rank(z_eval.reshape(-1, model.latent_dim)))
    probe = fit_linear_state_probe(
        latents=z_train,
        true_states=train_data["states"],
        eval_latents=z_eval,
        eval_states=eval_data["states"],
        feature_names=POINT_MASS_STATE_NAMES,
        seed=seed + 23,
    )
    probe_pos_r2 = 0.5 * (probe["r2_by_name"]["x"] + probe["r2_by_name"]["y"])

    lrc_horizon = min(5, horizon)
    lrc = evaluate_world_model_lrc(
        world_model=model,
        obs_seq=eval_data["obs"],
        action_seq=eval_data["actions"],
        horizon=lrc_horizon,
    )
    lrc_h1 = float(lrc["lrc_curve"][0].item())
    lrc_h5 = float(lrc["lrc_curve"][min(4, len(lrc["lrc_curve"]) - 1)].item())

    # 3. Train T2G-JEPA temporal distance metric on frozen LeWM latents
    t2g_metric = TimeToGoalMetric(latent_dim=model.latent_dim, hidden_dim=64)
    t2g_history = train_t2g_metric(
        metric=t2g_metric,
        latents=z_train,
        steps=t2g_steps,
        batch_size=256,
        lr=3e-3,
        margin=0.2,
        eval_triples=1024,
        seed=seed + 37,
    )
    l2_temporal_acc = float(
        temporal_ranking_accuracy("l2", z_eval, num_triples=1024, seed=seed + 303)
    )
    t2g_temporal_acc = float(
        temporal_ranking_accuracy(t2g_metric, z_eval, num_triples=1024, seed=seed + 303)
    )

    # 4. Counterfactual candidate generation + D-JEPA alignment on realized physical error
    plan_horizon = min(6, horizon)
    num_candidates = 12
    cf_train = _build_counterfactual_batch(
        env=env,
        model=model,
        start_states=train_data["states"][:, 0],
        goal_states=train_data["states"][:, plan_horizon],
        plan_horizon=plan_horizon,
        num_candidates=num_candidates,
        seed=seed + 53,
    )
    cf_eval = _build_counterfactual_batch(
        env=env,
        model=model,
        start_states=eval_data["states"][:, 0],
        goal_states=eval_data["states"][:, plan_horizon],
        plan_horizon=plan_horizon,
        num_candidates=num_candidates,
        seed=seed + 1053,
    )

    # Bound D-JEPA corrections to a fraction of the native cost spread so it can
    # fix local misrankings without destabilizing clear winners (Prop. 2).
    cost_std = float(cf_train["native_costs"].std(dim=-1).median().item())
    epsilon = max(0.2, min(1.5, 0.8 * cost_std))
    rescorer = DJEPARescorer(
        latent_dim=model.latent_dim,
        hidden_dim=48,
        num_heads=4,
        num_layers=2,
        epsilon=epsilon,
        lr=3e-3,
        weight_decay=1e-4,
        temperature=0.15,
    )
    djepa_history = rescorer.fit_counterfactual(
        z_pred=cf_train["z_pred"],
        z_goal=cf_train["z_goal"],
        native_costs=cf_train["native_costs"],
        realized_costs=cf_train["realized_costs"],
        epochs=djepa_epochs,
        batch_size=min(32, train_episodes),
        top_focus=4,
        local_weight=3.0,
        listwise_weight=0.25,
        seed=seed + 71,
    )

    eval_rescored = rescorer.rescore_candidates(
        z_pred=cf_eval["z_pred"],
        z_goal=cf_eval["z_goal"],
        native_costs=cf_eval["native_costs"],
    )
    native_gap = measure_decision_local_gap(
        cf_eval["native_costs"], cf_eval["realized_costs"], top_k=4
    )
    aligned_gap = measure_decision_local_gap(
        eval_rescored.aligned_costs, cf_eval["realized_costs"], top_k=4
    )

    # 5. Held-out closed-loop planning comparison (realized physical L2 distance)
    start_ev = eval_data["states"][:, 0]
    goal_ev = eval_data["states"][:, plan_horizon]
    initial_distance = float(torch.linalg.norm(start_ev[:, :2] - goal_ev[:, :2], dim=-1).mean().item())

    rand_gen = torch.Generator().manual_seed(seed + 2026)
    rand_actions = (
        torch.rand((eval_episodes, 1, plan_horizon, 2), generator=rand_gen) * 2.0 - 1.0
    ) * env.cfg.max_action
    rand_final = _execute_action_sequences(env, start_ev, rand_actions, seed=seed + 2027).squeeze(1)
    random_action_distance = float(
        torch.linalg.norm(rand_final[:, :2] - goal_ev[:, :2], dim=-1).mean().item()
    )

    cem_final = _execute_action_sequences(
        env, start_ev, cf_eval["cem_actions"].unsqueeze(1), seed=seed + 2028
    ).squeeze(1)
    lewm_cem_distance = float(
        torch.linalg.norm(cem_final[:, :2] - goal_ev[:, :2], dim=-1).mean().item()
    )

    djepa_actions = rescorer.select_best_action(
        candidate_actions=cf_eval["candidates"],
        z_pred=cf_eval["z_pred"],
        z_goal=cf_eval["z_goal"],
        native_costs=cf_eval["native_costs"],
    )
    djepa_final = _execute_action_sequences(
        env, start_ev, djepa_actions.unsqueeze(1), seed=seed + 2028
    ).squeeze(1)
    djepa_cem_distance = float(
        torch.linalg.norm(djepa_final[:, :2] - goal_ev[:, :2], dim=-1).mean().item()
    )

    return {
        "config": {
            "seed": seed,
            "train_episodes": train_episodes,
            "eval_episodes": eval_episodes,
            "horizon": horizon,
            "lewm_steps": lewm_steps,
            "t2g_steps": t2g_steps,
            "djepa_epochs": djepa_epochs,
            "plan_horizon": plan_horizon,
            "num_candidates": num_candidates,
            "epsilon": epsilon,
        },
        "env": env,
        "model": model,
        "t2g_metric": t2g_metric,
        "rescorer": rescorer,
        "lewm_history": lewm_history,
        "t2g_history": t2g_history,
        "djepa_history": djepa_history,
        "effective_rank": eff_rank,
        "probe_pos_r2": float(probe_pos_r2),
        "probe_r2_by_name": probe["r2_by_name"],
        "lrc_h1": lrc_h1,
        "lrc_h5": lrc_h5,
        "lrc_curve": lrc["lrc_curve"].tolist(),
        "l2_temporal_acc": l2_temporal_acc,
        "t2g_temporal_acc": t2g_temporal_acc,
        "native_gap": native_gap,
        "aligned_gap": aligned_gap,
        "planning": {
            "initial_distance": initial_distance,
            "random_action_distance": random_action_distance,
            "lewm_cem_distance": lewm_cem_distance,
            "djepa_cem_distance": djepa_cem_distance,
        },
    }
