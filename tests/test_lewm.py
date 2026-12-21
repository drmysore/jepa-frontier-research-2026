"""Unit tests for LeWorldModel (LeWM, arXiv:2603.19312)."""

from __future__ import annotations

from collections.abc import Iterator
import pytest
import torch

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import (
    LatentPredictor,
    LeWorldModel,
    PixelEncoder,
    train_lewm,
)
from jepa_frontier.sigreg import effective_rank


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on tiny CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


@pytest.fixture(scope="module")
def trained_lewm_bundle() -> tuple[MultiTimescalePointMassEnv, dict[str, torch.Tensor], LeWorldModel, dict[str, list[float]]]:
    """Train a compact LeWorldModel end-to-end on MultiTimescalePointMassEnv pixel trajectories."""
    torch.manual_seed(3)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=96, horizon=8, seed=17, render=True)
    model = LeWorldModel(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.1,
        num_slices=48,
        rollout_horizon=3,
    )
    history = train_lewm(
        model,
        data["obs"],
        data["actions"],
        steps=60,
        lr=4e-3,
        batch_size=32,
        seed=19,
    )
    model.eval()
    return env, data, model, history


def test_pixel_encoder_and_latent_predictor_shapes() -> None:
    """PixelEncoder and LatentPredictor preserve batch/time dims and roll out accurately."""
    encoder = PixelEncoder(in_channels=2, latent_dim=24)
    predictor = LatentPredictor(latent_dim=24, action_dim=2, hidden_dim=48)

    # Single frame, batched frames, and sequence frames
    z_single = encoder(torch.randn(2, 16, 16))
    assert z_single.shape == (24,)

    z_batch = encoder(torch.randn(5, 2, 16, 16))
    assert z_batch.shape == (5, 24)

    z_seq = encoder(torch.randn(4, 7, 2, 16, 16))
    assert z_seq.shape == (4, 7, 24)

    # Single-step prediction and multi-step rollout
    z_next = predictor(z_batch, torch.randn(5, 2))
    assert z_next.shape == (5, 24)

    actions_batched = torch.randn(5, 6, 2)
    traj_batched = predictor.rollout(z_batch, actions_batched)
    assert traj_batched.shape == (5, 6, 24)
    assert torch.allclose(traj_batched[:, 0], predictor(z_batch, actions_batched[:, 0]))

    # Unbatched rollout
    traj_unbatched = predictor.rollout(z_single, torch.randn(6, 2))
    assert traj_unbatched.shape == (6, 24)

    # Zero-horizon rollout
    traj_empty = predictor.rollout(z_batch, torch.randn(5, 0, 2))
    assert traj_empty.shape == (5, 0, 24)


def test_lewm_loss_terms_and_end_to_end_gradients() -> None:
    """compute_loss uses strictly pred_loss + sigreg_weight * sigreg_loss with finite grads."""
    torch.manual_seed(0)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=16, horizon=5, seed=0, render=True)

    model = LeWorldModel(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        predictor_hidden_dim=48,
        sigreg_weight=0.1,
        num_slices=64,
        rollout_horizon=2,
    )

    out = model.compute_loss(
        data["obs"],
        data["actions"],
        generator=torch.Generator().manual_seed(123),
    )
    assert set(out.keys()) == {"loss", "pred_loss", "sigreg_loss", "embeddings"}
    assert out["embeddings"].shape == (16, 6, 16)
    assert torch.allclose(
        out["loss"],
        out["pred_loss"] + model.sigreg_weight * out["sigreg_loss"],
        atol=1e-6,
    )

    out["loss"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_lewm_training_decreases_pred_loss_without_collapse(
    trained_lewm_bundle: tuple[MultiTimescalePointMassEnv, dict[str, torch.Tensor], LeWorldModel, dict[str, list[float]]],
) -> None:
    """End-to-end training on MultiTimescalePointMassEnv lowers pred_loss and prevents collapse."""
    _, data, model, history = trained_lewm_bundle

    assert len(history["loss"]) == 60
    assert all(torch.isfinite(torch.tensor(v)) for v in history["loss"])
    assert all(torch.isfinite(torch.tensor(v)) for v in history["pred_loss"])
    assert all(torch.isfinite(torch.tensor(v)) for v in history["sigreg_loss"])

    early_pred = sum(history["pred_loss"][:3]) / 3.0
    late_pred = sum(history["pred_loss"][-5:]) / 5.0
    assert late_pred < 0.35 * early_pred, (
        f"Expected pred_loss to drop sharply: early={early_pred:.4f}, late={late_pred:.4f}"
    )

    early_sigreg = sum(history["sigreg_loss"][:3]) / 3.0
    late_sigreg = sum(history["sigreg_loss"][-5:]) / 5.0
    assert late_sigreg < 0.25 * early_sigreg, (
        f"Expected sigreg_loss to drop sharply: early={early_sigreg:.2f}, late={late_sigreg:.2f}"
    )

    # Verify non-collapsed latent representation (high effective rank & unit-scale std)
    with torch.no_grad():
        z_eval = model.encode(data["obs"][:, 0])  # (128, 16)
        rank = effective_rank(z_eval)
        std = z_eval.std(dim=0).mean().item()

    assert rank > 8.0, f"Expected high effective rank (no collapse), got {rank:.2f}"
    assert std > 0.65, f"Expected near-unit latent std, got {std:.3f}"


def test_lewm_plan_cem_reduces_goal_distance_and_supports_custom_cost(
    trained_lewm_bundle: tuple[MultiTimescalePointMassEnv, dict[str, torch.Tensor], LeWorldModel, dict[str, list[float]]],
) -> None:
    """CEM planning reduces true physical goal distance and supports custom cost_fn (e.g. T2G)."""
    env, _, model, _ = trained_lewm_bundle

    # Construct 12 held-out reachable planning tasks (horizon=6)
    horizon = 6
    eval_gen = torch.Generator().manual_seed(999)
    start_states = env.reset_states(12, generator=eval_gen)
    target_actions = torch.clamp(
        torch.randn((12, 2), generator=eval_gen) * 0.9,
        -env.cfg.max_action,
        env.cfg.max_action,
    )
    goal_states = start_states.clone()
    for _ in range(horizon):
        goal_states = env.step(goal_states, target_actions, generator=eval_gen)

    obs_start = env.render_pixels(start_states)
    obs_goal = env.render_pixels(goal_states)

    with torch.no_grad():
        z_start = model.encode(obs_start)
        z_goal = model.encode(obs_goal)

    plan = model.plan_cem(
        z_start,
        z_goal,
        horizon=horizon,
        num_samples=64,
        num_iters=6,
        num_elites=12,
        action_bound=1.0,
        generator=torch.Generator().manual_seed(55),
    )

    assert plan["actions"].shape == (12, horizon, 2)
    assert plan["predicted_latents"].shape == (12, horizon, 16)
    assert plan["cost"].shape == (12,)
    assert plan["mean_actions"].shape == (12, horizon, 2)
    assert torch.all(plan["actions"].abs() <= 1.0 + 1e-6)

    # Compare predicted latent cost against random action sequences
    rand_gen = torch.Generator().manual_seed(77)
    rand_actions = torch.rand((12, horizon, 2), generator=rand_gen) * 2.0 - 1.0
    with torch.no_grad():
        rand_z_final = model.predictor.rollout(z_start, rand_actions)[:, -1, :]
        rand_pred_cost = torch.norm(rand_z_final - z_goal, p=2, dim=-1)

    assert plan["cost"].mean().item() < 0.8 * rand_pred_cost.mean().item(), (
        f"CEM predicted cost ({plan['cost'].mean():.3f}) should beat random ({rand_pred_cost.mean():.3f})"
    )

    # Execute planned actions vs random actions in the true physics environment
    cem_states = start_states.clone()
    rand_states = start_states.clone()
    roll_gen_1 = torch.Generator().manual_seed(321)
    roll_gen_2 = torch.Generator().manual_seed(321)
    for t in range(horizon):
        cem_states = env.step(cem_states, plan["actions"][:, t], generator=roll_gen_1)
        rand_states = env.step(rand_states, rand_actions[:, t], generator=roll_gen_2)

    init_pos_dist = torch.norm(start_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()
    cem_pos_dist = torch.norm(cem_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()
    rand_pos_dist = torch.norm(rand_states[:, :2] - goal_states[:, :2], dim=-1).mean().item()

    assert cem_pos_dist < init_pos_dist, (
        f"CEM actions should move closer to goal: cem={cem_pos_dist:.3f}, init={init_pos_dist:.3f}"
    )
    assert cem_pos_dist < rand_pos_dist, (
        f"CEM actions should outperform random in true env: cem={cem_pos_dist:.3f}, rand={rand_pos_dist:.3f}"
    )

    # Verify unbatched call + custom cost_fn returning (N, 1) (matching e.g. T2G MLP head)
    weights = torch.linspace(0.5, 2.0, 16)
    called_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def custom_t2g_like_cost(z_pred_final: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        called_shapes.append((tuple(z_pred_final.shape), tuple(z_tgt.shape)))
        return ((z_pred_final - z_tgt).pow(2) * weights).sum(dim=-1, keepdim=True)

    single_plan = model.plan_cem(
        z_start[0],
        z_goal[0],
        horizon=4,
        num_samples=32,
        num_iters=4,
        num_elites=8,
        action_bound=0.5,
        cost_fn=custom_t2g_like_cost,
        generator=torch.Generator().manual_seed(88),
    )
    assert single_plan["actions"].shape == (4, 2)
    assert single_plan["predicted_latents"].shape == (4, 16)
    assert single_plan["cost"].ndim == 0
    assert torch.all(single_plan["actions"].abs() <= 0.5 + 1e-6)
    assert len(called_shapes) == 5  # 4 CEM iters + 1 final mean evaluation
    assert called_shapes[0] == ((32, 16), (32, 16))

    # Verify custom cost beats zero-action baseline under that exact custom cost
    with torch.no_grad():
        zero_z_final = model.predictor.rollout(z_start[0], torch.zeros(4, 2))[-1:]
        zero_custom_cost = custom_t2g_like_cost(zero_z_final, z_goal[0:1]).item()
    assert single_plan["cost"].item() <= zero_custom_cost + 1e-5


def test_lewm_input_validation() -> None:
    """Invalid shapes and hyperparameters raise informative ValueErrors."""
    model = LeWorldModel(in_channels=2, latent_dim=8, action_dim=2, num_slices=16)

    with pytest.raises(ValueError):
        model.compute_loss(torch.randn(4, 5, 2, 16, 16), torch.randn(4, 5, 2))

    with pytest.raises(ValueError):
        model.plan_cem(torch.randn(8), torch.randn(8), horizon=0)

    with pytest.raises(ValueError):
        model.plan_cem(torch.randn(2, 8), torch.randn(3, 8), horizon=3)
