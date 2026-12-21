"""Unit tests for T2G-JEPA temporal distance metric, LRC equivariance diagnostic, and state probes."""

from __future__ import annotations

import math

import torch

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.hjepa import HJEPA, train_hjepa
from jepa_frontier.t2g_lrc import (
    POINT_MASS_STATE_NAMES,
    TimeToGoalMetric,
    evaluate_world_model_lrc,
    fit_linear_state_probe,
    latent_rollout_consistency,
    temporal_ranking_accuracy,
    train_t2g_metric,
)


def _make_curved_loop_trajectories(
    num_episodes: int,
    seq_len: int = 24,
    seed: int = 0,
) -> torch.Tensor:
    """Create curved looping trajectories in R^4 where Euclidean L2 fails temporal ordering.

    Each trajectory traces ~1.65*pi radians along a smooth directed circular arc with
    varying radii and centers so far-future states curve back near the starting point.
    """
    gen = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, seq_len).unsqueeze(0)  # (1, T)
    phi0 = torch.rand((num_episodes, 1), generator=gen) * 2.0 * math.pi
    radius = 0.7 + 0.6 * torch.rand((num_episodes, 1), generator=gen)
    cx = (torch.rand((num_episodes, 1), generator=gen) - 0.5) * 0.4
    cy = (torch.rand((num_episodes, 1), generator=gen) - 0.5) * 0.4

    # Total angular sweep ~ 1.65 * pi (curves strongly back toward start)
    phi = phi0 + 1.65 * math.pi * t
    x = cx + radius * torch.cos(phi)
    y = cy + radius * torch.sin(phi)
    # Include instantaneous tangent direction (velocity cue, as in latent dynamics)
    vx = -radius * torch.sin(phi)
    vy = radius * torch.cos(phi)
    return torch.stack([x, y, vx, vy], dim=-1)


def test_t2g_metric_non_negative_and_asymmetric() -> None:
    """TimeToGoalMetric must be non-negative, shape-preserving, and asymmetric."""
    torch.manual_seed(0)
    metric = TimeToGoalMetric(latent_dim=8, hidden_dim=32)
    za = torch.randn(5, 4, 8)
    zb = torch.randn(5, 4, 8)

    d_ab = metric(za, zb)
    d_ba = metric(zb, za)

    assert d_ab.shape == (5, 4)
    assert (d_ab >= 0.0).all()
    assert (d_ba >= 0.0).all()
    assert not torch.allclose(d_ab, d_ba, atol=1e-4), "T2G metric should be asymmetric"


def test_t2g_improves_temporal_ordering_on_curved_trajectories() -> None:
    """Margin-ranking T2G training improves ordering over untrained & Euclidean L2 on curved paths."""
    torch.manual_seed(42)
    train_latents = _make_curved_loop_trajectories(num_episodes=64, seq_len=24, seed=1)
    test_latents = _make_curved_loop_trajectories(num_episodes=32, seq_len=24, seed=2)

    metric = TimeToGoalMetric(latent_dim=4, hidden_dim=64)
    untrained_test_acc = temporal_ranking_accuracy(metric, test_latents, num_triples=2048, seed=10)
    l2_test_acc = temporal_ranking_accuracy("l2", test_latents, num_triples=2048, seed=10)

    history = train_t2g_metric(
        metric,
        train_latents,
        steps=160,
        batch_size=256,
        lr=4e-3,
        margin=0.2,
        seed=42,
    )
    trained_test_acc = temporal_ranking_accuracy(metric, test_latents, num_triples=2048, seed=10)

    assert history["losses"][-1] < history["losses"][0]
    assert history["final_accuracy"] > history["initial_accuracy"] + 0.25
    assert trained_test_acc > untrained_test_acc + 0.25, (
        f"T2G failed to beat untrained baseline: {trained_test_acc:.3f} vs {untrained_test_acc:.3f}"
    )
    assert trained_test_acc > l2_test_acc + 0.15, (
        f"T2G failed to outperform L2 on curved trajectories: {trained_test_acc:.3f} vs {l2_test_acc:.3f}"
    )
    assert trained_test_acc > 0.85, f"Expected high held-out T2G accuracy, got {trained_test_acc:.3f}"


def test_lrc_exact_equivariance_drift_and_invariance() -> None:
    """LRC is 0 for exact equivariance, >0 and growing under drift, and scale/shift invariant."""
    torch.manual_seed(5)
    z_true = torch.randn(16, 9, 10)  # B=16, H+1=9 -> H=8 horizons

    # 1. Exact equivariance
    res_exact = latent_rollout_consistency(z_true, z_true.clone())
    assert res_exact["lrc_curve"].shape == (8,)
    assert res_exact["horizons"] == list(range(1, 9))
    assert torch.allclose(res_exact["lrc_curve"], torch.zeros(8), atol=1e-7)
    assert res_exact["mean_lrc"] == 0.0
    assert res_exact["final_lrc"] == 0.0

    # 2. Growing rollout drift across horizon h = 1..8
    noise = torch.randn_like(z_true)
    scales = torch.arange(9, dtype=z_true.dtype).view(1, 9, 1) * 0.12
    z_drifted = z_true + scales * noise
    res_drift = latent_rollout_consistency(z_true, z_drifted)
    curve = res_drift["lrc_curve"]
    assert (curve > 0.0).all()
    assert res_drift["final_lrc"] > float(curve[0].item()) * 5.0

    # 3. Scale and translation invariance
    res_scaled = latent_rollout_consistency(7.5 * z_true + 3.0, 7.5 * z_drifted + 3.0)
    assert torch.allclose(res_drift["lrc_curve"], res_scaled["lrc_curve"], atol=1e-5, rtol=1e-5)


def test_linear_state_probe_exact_selective_and_noise() -> None:
    """Closed-form ridge probe recovers linear states (R^2 ~ 1) and scores low on random noise."""
    torch.manual_seed(13)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=30, horizon=12, seed=13, render=False)
    states = data["states"]  # (30, 13, 6)

    # Linearly encoded latents (full-rank 6 -> 16 + bias)
    proj = torch.randn(6, 16)
    bias = torch.randn(16)
    linear_latents = states @ proj + bias

    probe_lin = fit_linear_state_probe(
        linear_latents,
        states,
        ridge=1e-5,
        train_frac=0.8,
        feature_names=POINT_MASS_STATE_NAMES,
        seed=0,
    )
    assert probe_lin["r2_per_dim"].shape == (6,)
    assert (probe_lin["r2_per_dim"] > 0.999).all(), f"Expected R^2 ~ 1, got {probe_lin['r2_by_name']}"
    assert set(probe_lin["r2_by_name"].keys()) == set(POINT_MASS_STATE_NAMES)

    # Selective latents: encode slow (x, y, vx, vy) cleanly, omit fast (cos_theta, sin_theta)
    slow_proj = torch.randn(4, 10)
    selective_latents = states[..., :4] @ slow_proj + 0.01 * torch.randn(30, 13, 10)
    probe_sel = fit_linear_state_probe(
        selective_latents,
        states,
        ridge=1e-3,
        train_frac=0.8,
        feature_names=POINT_MASS_STATE_NAMES,
        seed=0,
    )
    assert (probe_sel["r2_per_dim"][:4] > 0.99).all()
    assert (probe_sel["r2_per_dim"][4:] < 0.1).all()

    # Pure random noise latents
    noise_latents = torch.randn(30, 13, 16)
    probe_noise = fit_linear_state_probe(noise_latents, states, ridge=1e-2, train_frac=0.8, seed=0)
    assert probe_noise["mean_r2"] < 0.05, f"Expected near-zero R^2 on noise, got {probe_noise['mean_r2']}"


def test_lrc_probe_and_t2g_integration_with_hjepa() -> None:
    """LRC, state probes, and T2G integrate cleanly with H-JEPA's duck-typed encode/rollout API."""
    torch.manual_seed(17)
    env = MultiTimescalePointMassEnv()
    data = env.collect_trajectories(num_episodes=32, horizon=12, seed=17, render=False)
    states = data["states"]
    actions = data["actions"]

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
    )
    train_hjepa(model, states, actions, epochs=25, batch_size=32, lr=5e-3, seed=17)

    lrc_out = evaluate_world_model_lrc(model, states, actions, horizon=8)
    assert lrc_out["lrc_curve"].shape == (8,)
    assert torch.isfinite(lrc_out["lrc_curve"]).all()
    assert lrc_out["mean_lrc"] >= 0.0

    with torch.no_grad():
        z1, z2 = model.encode_all_levels(states)

    probe_l1 = fit_linear_state_probe(z1, states, feature_names=POINT_MASS_STATE_NAMES)
    probe_l2 = fit_linear_state_probe(z2, states, feature_names=POINT_MASS_STATE_NAMES)
    assert probe_l1["r2_by_name"]["x"] > 0.7
    assert probe_l1["r2_by_name"]["y"] > 0.7
    assert probe_l2["r2_by_name"]["x"] > 0.5
    assert probe_l2["r2_by_name"]["y"] > 0.5

    t2g = TimeToGoalMetric(latent_dim=6, hidden_dim=32)
    t2g_hist = train_t2g_metric(t2g, z2, steps=80, batch_size=128, lr=3e-3, seed=17)
    assert t2g_hist["final_accuracy"] > t2g_hist["initial_accuracy"]
