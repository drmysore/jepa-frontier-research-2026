"""Unit tests for H-JEPA: End-to-End Hierarchical JEPA World Models."""

from __future__ import annotations

import torch

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.hjepa import HJEPA, HJEPAConfig, train_hjepa
from jepa_frontier.sigreg import effective_rank


def test_hjepa_level2_gradient_flows_to_level1_encoder() -> None:
    """Gradients from Level-2 loss alone must flow end-to-end into Level-1's encoder."""
    torch.manual_seed(0)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=8, horizon=8, seed=1, render=False)

    model = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(12, 6),
        macro_action_dims=(6,),
        hidden_dim=32,
        sigreg_slices=64,
    )

    gen = torch.Generator().manual_seed(42)
    out = model.compute_loss(data["states"], data["actions"], generator=gen)

    model.zero_grad()
    out["loss_l2"].backward()

    l1_enc_grad_norm = sum(
        p.grad.detach().norm().item()
        for p in model.encoders[0].parameters()
        if p.grad is not None
    )
    l2_enc_grad_norm = sum(
        p.grad.detach().norm().item()
        for p in model.encoders[1].parameters()
        if p.grad is not None
    )
    macro_grad_norm = sum(
        p.grad.detach().norm().item()
        for p in model.macro_action_encoders[0].parameters()
        if p.grad is not None
    )
    l1_pred_grads = [p.grad for p in model.predictors[0].parameters() if p.grad is not None]

    assert l1_enc_grad_norm > 0.0, "Level-2 loss did not propagate gradients to Level-1 encoder"
    assert l2_enc_grad_norm > 0.0, "Level-2 loss did not propagate gradients to Level-2 encoder"
    assert macro_grad_norm > 0.0, "Level-2 loss did not propagate gradients to MacroActionEncoder"
    assert len(l1_pred_grads) == 0, "Level-2 loss should not touch Level-1 predictor"


def test_hjepa_state_training_non_collapse_both_levels() -> None:
    """End-to-end training reduces loss and keeps BOTH Level 1 and Level 2 non-collapsed."""
    torch.manual_seed(7)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=32, horizon=16, seed=7, render=False)

    cfg = HJEPAConfig(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(12, 6),
        macro_action_dims=(6,),
        hidden_dim=48,
        lambdas=(0.15, 0.15),
        sigreg_slices=32,
    )
    model = HJEPA.from_config(cfg)
    history = train_hjepa(
        model,
        data["states"],
        data["actions"],
        epochs=25,
        batch_size=32,
        lr=5e-3,
        seed=7,
    )

    assert history["loss"][-1] < history["loss"][0]
    assert history["pred_loss_l1"][-1] < history["pred_loss_l1"][0]

    with torch.no_grad():
        z1, z2 = model.encode_all_levels(data["states"])
        z1_flat = z1.reshape(-1, z1.shape[-1])
        z2_flat = z2.reshape(-1, z2.shape[-1])

    erank_1 = effective_rank(z1_flat)
    erank_2 = effective_rank(z2_flat)
    std_1 = z1_flat.std(dim=0).mean().item()
    std_2 = z2_flat.std(dim=0).mean().item()

    assert erank_1 > 3.5, f"Level 1 collapsed: effective_rank={erank_1:.2f}"
    assert erank_2 > 3.0, f"Level 2 collapsed: effective_rank={erank_2:.2f}"
    assert std_1 > 0.3, f"Level 1 variance collapsed: mean std={std_1:.3f}"
    assert std_2 > 0.3, f"Level 2 variance collapsed: mean std={std_2:.3f}"


def test_hjepa_pixel_observations_training_and_planning() -> None:
    """H-JEPA cleanly supports 2D pixel observations (B, T, 2, 16, 16) for training & planning."""
    torch.manual_seed(11)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=24, horizon=8, seed=11, render=True)
    obs = data["obs"]
    actions = data["actions"]
    assert obs.shape == (24, 9, 2, 16, 16)

    model = HJEPA(
        obs_mode="pixels",
        in_channels=2,
        image_size=16,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(12, 6),
        macro_action_dims=(6,),
        hidden_dim=32,
        lambdas=(0.2, 0.2),
        sigreg_slices=64,
    )

    history = train_hjepa(model, obs, actions, epochs=15, batch_size=12, lr=3e-3, seed=11)
    assert history["loss"][-1] < history["loss"][0]
    assert history["effective_ranks"][0] > 3.0
    assert history["effective_ranks"][1] > 2.0

    # Unbatched pixel planning
    plan_single = model.plan_hierarchical(
        obs_start=obs[0, 0],
        obs_goal=obs[0, -1],
        macro_steps=2,
        l2_steps=12,
        l1_steps=12,
        planner="gd",
    )
    assert plan_single["actions"].shape == (4, 2)
    assert plan_single["macro_actions"].shape == (2, 6)
    assert plan_single["z2_subgoal"].shape == (6,)
    assert torch.isfinite(plan_single["actions"]).all()
    assert plan_single["actions"].abs().max().item() <= model.max_action + 1e-6

    # Batched pixel planning
    plan_batch = model.plan_hierarchical(
        obs_start=obs[:3, 0],
        obs_goal=obs[:3, -1],
        macro_steps=2,
        l2_steps=8,
        l1_steps=8,
        planner="gd",
    )
    assert plan_batch["actions"].shape == (3, 4, 2)
    assert plan_batch["actions"].abs().max().item() <= model.max_action + 1e-6


def test_hjepa_hierarchical_planning_gd_and_cem() -> None:
    """Top-down hierarchical planning (GD & CEM) returns valid bounded actions & matches subgoal."""
    torch.manual_seed(21)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=24, horizon=12, seed=21, render=False)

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
    train_hjepa(model, data["states"], data["actions"], epochs=20, batch_size=24, lr=5e-3, seed=21)

    obs_start = data["states"][0, 0]
    obs_goal = data["states"][0, 8]

    model.zero_grad()
    model.train()
    plan_gd = model.plan_hierarchical(
        obs_start=obs_start,
        obs_goal=obs_goal,
        macro_steps=2,
        l2_steps=25,
        l1_steps=25,
        l2_lr=0.1,
        l1_lr=0.1,
        planner="gd",
    )
    assert model.training, "plan_hierarchical should restore model train/eval state"
    assert all(p.grad is None for p in model.parameters()), "Planning polluted model grads"
    assert plan_gd["actions"].shape == (4, 2)
    assert plan_gd["actions"].abs().max().item() <= 1.0 + 1e-6
    assert torch.allclose(plan_gd["z2_subgoal"], plan_gd["z2_plan"][1])

    # Level-1 optimized actions should beat zero actions at matching z2_subgoal in Level-2 space
    with torch.no_grad():
        z1_start = model.encode_level1(obs_start)
        zero_actions = torch.zeros_like(plan_gd["actions"])
        z2_zero_end = model.encode_level2_from_z1(model.rollout_level1(z1_start, zero_actions)[-1])
        z2_plan_end = model.encode_level2_from_z1(
            model.rollout_level1(z1_start, plan_gd["actions"])[-1]
        )
        zero_err = (z2_zero_end - plan_gd["z2_subgoal"]).pow(2).mean().item()
        plan_err = (z2_plan_end - plan_gd["z2_subgoal"]).pow(2).mean().item()
    assert plan_err < zero_err, f"GD Level-1 planner did not improve subgoal match ({plan_err} vs {zero_err})"

    # CEM planner also returns valid bounded primitive actions
    gen = torch.Generator().manual_seed(99)
    plan_cem = model.plan_hierarchical(
        obs_start=data["states"][:2, 0],
        obs_goal=data["states"][:2, 8],
        macro_steps=2,
        planner="cem",
        cem_samples=32,
        cem_elites=8,
        cem_iters=5,
        generator=gen,
    )
    assert plan_cem["actions"].shape == (2, 4, 2)
    assert torch.isfinite(plan_cem["actions"]).all()
    assert plan_cem["actions"].abs().max().item() <= 1.0 + 1e-6


def test_hjepa_extensible_three_levels() -> None:
    """H-JEPA generalizes cleanly to N=3 levels with end-to-end gradients & top-down planning."""
    torch.manual_seed(33)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=12, horizon=16, seed=33, render=False)

    model = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 2, 8),
        latent_dims=(12, 8, 4),
        macro_action_dims=(6, 4),
        hidden_dim=32,
        lambdas=(0.05, 0.05, 0.05),
        level_weights=(1.0, 1.0, 1.0),
        sigreg_slices=64,
    )
    out = model.compute_loss(data["states"], data["actions"])
    assert len(out["level_losses"]) == 3
    assert [z.shape[-1] for z in out["latents"]] == [12, 8, 4]

    model.zero_grad()
    out["level_losses"][2].backward()
    l1_grad = sum(
        p.grad.detach().norm().item()
        for p in model.encoders[0].parameters()
        if p.grad is not None
    )
    assert l1_grad > 0.0, "Level-3 loss must flow gradients back to Level-1 encoder"

    plan = model.plan_hierarchical(
        obs_start=data["states"][0, 0],
        obs_goal=data["states"][0, 16],
        macro_steps=2,
        l2_steps=10,
        l1_steps=10,
        planner="gd",
    )
    assert plan["actions"].shape == (2, 2)
    assert plan["actions"].abs().max().item() <= 1.0 + 1e-6
