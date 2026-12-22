"""Tests for D-JEPA: A Decision-Aligned Latent World Model (arXiv:2609.24749)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch

from jepa_frontier.d_jepa import (
    DJEPARescorer,
    DecisionAlignmentOperator,
    DecisionAlignmentOutput,
    compute_decision_alignment_loss,
    measure_decision_local_gap,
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


def _make_contact_drift_benchmark(
    num_starts: int,
    *,
    num_candidates: int = 16,
    latent_dim: int = 8,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Build a synthetic counterfactual dataset exhibiting the decision-local gap.

    Native costs correlate strongly across all K candidates (> 0.90 global
    Spearman) because far candidates are well separated from the goal. However,
    within the top-4 competing candidates, a contact/drift residual driven by
    ``z_pred - z_goal`` systematically misorders candidates while remaining
    within ``[-0.18, +0.18]`` (inside default ``epsilon = 0.2``).
    """
    gen = torch.Generator().manual_seed(seed)

    # Fixed orthonormal contact-sensitive drift directions shared across starts.
    w_raw = torch.randn((latent_dim, 2), generator=torch.Generator().manual_seed(2026))
    basis, _ = torch.linalg.qr(w_raw)
    u_drift = basis[:, 0]
    u_lat = basis[:, 1]

    z_goal = 0.5 * torch.randn((num_starts, latent_dim), generator=gen)
    z_pred = torch.empty((num_starts, num_candidates, latent_dim))
    native_costs = torch.empty((num_starts, num_candidates))
    realized_costs = torch.empty((num_starts, num_candidates))
    actions = torch.randn((num_starts, num_candidates, 2), generator=gen)

    # Far candidates are cleanly separated beyond the Proposition 2 margin (0.40).
    far_grid = torch.linspace(0.75, 2.25, num_candidates - 4)

    for b in range(num_starts):
        # Four tightly competing shortlist candidates.
        close_base = torch.tensor([0.20, 0.24, 0.28, 0.32]) + 0.01 * (
            torch.rand(4, generator=gen) - 0.5
        )
        # Optimistic contact bias: native winner often sits near a high-slip boundary,
        # while the safer candidate appears slightly farther in native distance.
        risk_levels = torch.tensor([0.95, 0.35, -0.35, -0.95])
        # Mildly randomize pairs so the model must read z_pred - z_goal, not rank alone.
        if torch.rand(1, generator=gen).item() < 0.25:
            swap = torch.randperm(4, generator=gen)
            risk_levels = risk_levels[swap]

        # Random residual directions orthogonal to contact subspace for far spread.
        raw_dir = torch.randn((num_candidates, latent_dim), generator=gen)
        raw_dir = raw_dir - (raw_dir @ u_drift).unsqueeze(-1) * u_drift
        raw_dir = raw_dir - (raw_dir @ u_lat).unsqueeze(-1) * u_lat
        raw_dir = raw_dir / raw_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        nat = torch.cat([close_base, far_grid + 0.05 * torch.randn(num_candidates - 4, generator=gen)])
        far_risk = 0.4 * torch.randn(num_candidates - 4, generator=gen)
        s = torch.cat([risk_levels, far_risk])
        lat_feat = 0.25 * torch.randn(num_candidates, generator=gen)

        # Goal-relative latent vector carries both geometric spread and contact cue.
        diff = (
            (0.4 * nat).unsqueeze(-1) * raw_dir
            + (0.55 * s).unsqueeze(-1) * u_drift
            + (0.25 * lat_feat).unsqueeze(-1) * u_lat
        )

        # Nonlinear contact/drift residual dependent purely on z_pred - z_goal.
        proj_drift = diff @ u_drift
        proj_lat = diff @ u_lat
        residual = 0.175 * torch.tanh(4.5 * proj_drift) + 0.02 * (proj_lat**2).clamp_max(1.0)
        # Keep far candidates genuinely worse than the shortlist.
        real = nat + residual + 0.004 * torch.randn(num_candidates, generator=gen)

        # Shuffle candidate order per start so slot position carries zero information.
        perm = torch.randperm(num_candidates, generator=gen)
        z_pred[b] = z_goal[b].unsqueeze(0) + diff[perm]
        native_costs[b] = nat[perm]
        realized_costs[b] = real[perm]
        actions[b] = actions[b, perm]

    return {
        "z_pred": z_pred,
        "z_goal": z_goal,
        "native_costs": native_costs,
        "realized_costs": realized_costs,
        "actions": actions,
    }


def test_permutation_equivariance_strict() -> None:
    """Shuffling candidate order must permute delta and aligned_costs identically."""
    torch.manual_seed(7)
    batch_size, num_candidates, latent_dim = 4, 12, 8
    op = DecisionAlignmentOperator(
        latent_dim=latent_dim,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        epsilon=0.2,
    )
    op.eval()

    z_pred = torch.randn(batch_size, num_candidates, latent_dim)
    z_goal = torch.randn(batch_size, latent_dim)
    native_costs = torch.rand(batch_size, num_candidates) * 2.0
    # Include exact ties to verify tie-safe mid-rank ordinal encoding.
    native_costs[:, 2] = native_costs[:, 0]
    native_costs[:, 7] = native_costs[:, 4]

    with torch.no_grad():
        base_out = op(z_pred, z_goal, native_costs)

    assert isinstance(base_out, DecisionAlignmentOutput)
    assert base_out.aligned_costs.shape == (batch_size, num_candidates)
    assert base_out.delta.shape == (batch_size, num_candidates)

    for seed in (1, 2, 3):
        perm = torch.randperm(num_candidates, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            perm_out = op(z_pred[:, perm, :], z_goal, native_costs[:, perm])

        torch.testing.assert_close(
            perm_out.delta,
            base_out.delta[:, perm],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            perm_out.aligned_costs,
            base_out.aligned_costs[:, perm],
            atol=1e-5,
            rtol=1e-5,
        )


def test_proposition_2_boundedness_and_winner_preservation() -> None:
    """|delta| <= epsilon strictly and gaps > 2 * epsilon can never be overturned."""
    epsilon = 0.2
    latent_dim = 6
    op = DecisionAlignmentOperator(
        latent_dim=latent_dim,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        epsilon=epsilon,
    )
    op.eval()
    assert op.margin_guarantee == pytest.approx(2.0 * epsilon)

    # Confident native winner at index 3, every alternative separated by > 2 * epsilon.
    batch_size, num_candidates = 8, 10
    winner_idx = 3
    native_costs = torch.full((batch_size, num_candidates), 0.10 + 2.0 * epsilon + 0.01)
    native_costs += torch.linspace(0.0, 0.5, num_candidates).unsqueeze(0)
    native_costs[:, winner_idx] = 0.10

    z_pred = torch.randn(batch_size, num_candidates, latent_dim) * 10.0
    z_goal = torch.randn(batch_size, latent_dim) * 10.0

    # Test with extreme adversarial weights designed to saturate tanh toward +/-1.
    for trial in range(15):
        gen = torch.Generator().manual_seed(100 + trial)
        with torch.no_grad():
            for param in op.parameters():
                if param.ndim >= 2:
                    param.copy_(torch.randn(param.shape, generator=gen) * 50.0)
                else:
                    param.copy_(torch.randn(param.shape, generator=gen) * 20.0)

            out = op(z_pred, z_goal, native_costs)

        assert torch.all(out.delta.abs() <= epsilon), (
            f"Correction violated bound: max |delta| = {out.delta.abs().max().item()}"
        )
        torch.testing.assert_close(
            out.aligned_costs,
            native_costs + out.delta,
            atol=1e-6,
            rtol=1e-6,
        )
        chosen = out.aligned_costs.argmin(dim=-1)
        assert torch.all(chosen == winner_idx), (
            f"Confident native winner overturned on trial {trial}: {chosen.tolist()}"
        )

    # Edge case: verify epsilon=0 yields exact identity.
    op_zero = DecisionAlignmentOperator(latent_dim=latent_dim, hidden_dim=16, num_heads=2, epsilon=0.0)
    out_zero = op_zero(z_pred, z_goal, native_costs)
    assert torch.all(out_zero.delta == 0.0)
    torch.testing.assert_close(out_zero.aligned_costs, native_costs)


def test_measure_decision_local_gap_and_loss_properties() -> None:
    """Verify gap diagnostic exposes shortlist inversions and loss prioritizes top-k."""
    # Global order is mostly monotonic (high global Spearman), while top-4 is inverted.
    realized = torch.tensor([[0.40, 0.30, 0.20, 0.10, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]])
    native = torch.tensor([[0.10, 0.20, 0.30, 0.40, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]])
    success = (realized <= 0.20).float()

    metrics = measure_decision_local_gap(native, realized, top_k=4, success_labels=success)
    assert metrics["global_spearman"] > 0.85
    assert metrics["top_k_spearman"] == pytest.approx(-1.0, abs=1e-6)
    assert metrics["gap"] > 1.8
    assert metrics["top_1_regret"] == pytest.approx(0.30, abs=1e-6)
    assert metrics["optimal_rate"] == pytest.approx(0.0)
    assert metrics["success_rate"] == pytest.approx(0.0)
    assert metrics["top_k_inversion_rate"] == pytest.approx(1.0)

    # Tie-aware Spearman check using numpy inputs.
    tied_metrics = measure_decision_local_gap(
        np.array([1.0, 1.0, 2.0, 3.0]),
        np.array([1.0, 1.0, 2.0, 3.0]),
        top_k=4,
    )
    assert tied_metrics["global_spearman"] == pytest.approx(1.0, abs=1e-6)
    assert tied_metrics["top_1_regret"] == pytest.approx(0.0)
    assert tied_metrics["optimal_rate"] == pytest.approx(1.0)

    # Ranking loss must prefer aligned order over inverted order and focus gradients locally.
    good_loss = compute_decision_alignment_loss(realized, realized, temperature=0.5)
    bad_loss = compute_decision_alignment_loss(native, realized, temperature=0.5)
    assert bad_loss.item() > good_loss.item()

    scores = torch.tensor(
        [[0.25, 0.26, 0.27, 0.28, 2.0, 2.5, 3.0, 3.5]],
        requires_grad=True,
    )
    targets = torch.tensor([[0.28, 0.27, 0.26, 0.25, 2.0, 2.5, 3.0, 3.5]])
    loss = compute_decision_alignment_loss(scores, targets, temperature=0.3, top_focus=4, local_weight=4.0)
    loss.backward()
    assert scores.grad is not None
    top_grad = scores.grad[0, :4].abs().mean().item()
    far_grad = scores.grad[0, 4:].abs().mean().item()
    assert top_grad > far_grad * 5.0

    # Input validation checks.
    with pytest.raises(ValueError):
        compute_decision_alignment_loss(native, realized, temperature=0.0)
    with pytest.raises(ValueError):
        compute_decision_alignment_loss(native[:, :3], realized, temperature=0.5)
    with pytest.raises(ValueError):
        DecisionAlignmentOperator(latent_dim=8, hidden_dim=30, num_heads=4)


def test_closes_decision_local_prediction_gap_on_held_out_starts() -> None:
    """Training on counterfactual pairs must close the top-4 gap on unseen starts."""
    torch.manual_seed(42)
    train_data = _make_contact_drift_benchmark(num_starts=180, num_candidates=16, latent_dim=8, seed=11)
    test_data = _make_contact_drift_benchmark(num_starts=80, num_candidates=16, latent_dim=8, seed=99)

    native_metrics = measure_decision_local_gap(
        test_data["native_costs"],
        test_data["realized_costs"],
        top_k=4,
    )
    # Confirm benchmark exhibits a severe decision-local prediction gap.
    assert native_metrics["global_spearman"] > 0.85, f"Expected >0.85, got {native_metrics}"
    assert native_metrics["top_k_spearman"] < 0.0, f"Expected <0.0, got {native_metrics}"

    rescorer = DJEPARescorer(
        latent_dim=8,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        epsilon=0.2,
        lr=3e-3,
        weight_decay=1e-4,
        temperature=0.15,
    )
    history = rescorer.fit_counterfactual(
        train_data["z_pred"],
        train_data["z_goal"],
        train_data["native_costs"],
        train_data["realized_costs"],
        epochs=60,
        batch_size=32,
        top_focus=4,
        local_weight=4.0,
        listwise_weight=0.5,
        seed=42,
    )
    assert history["loss"][-1] < history["loss"][0]

    rescored = rescorer.rescore_candidates(
        test_data["z_pred"],
        test_data["z_goal"],
        test_data["native_costs"],
    )
    assert torch.all(rescored.delta.abs() <= 0.2)

    aligned_metrics = measure_decision_local_gap(
        rescored.aligned_costs,
        test_data["realized_costs"],
        top_k=4,
    )
    print(
        "\n[D-JEPA Held-Out Benchmark] "
        f"Native: global_r={native_metrics['global_spearman']:.3f}, "
        f"top4_r={native_metrics['top_k_spearman']:.3f}, "
        f"regret={native_metrics['top_1_regret']:.4f}, "
        f"opt={native_metrics['optimal_rate']:.3f} | "
        f"Aligned: global_r={aligned_metrics['global_spearman']:.3f}, "
        f"top4_r={aligned_metrics['top_k_spearman']:.3f}, "
        f"regret={aligned_metrics['top_1_regret']:.4f}, "
        f"opt={aligned_metrics['optimal_rate']:.3f}"
    )

    assert aligned_metrics["global_spearman"] > 0.90
    assert aligned_metrics["top_k_spearman"] > 0.70, f"Low top-4 Spearman: {aligned_metrics}"
    assert aligned_metrics["top_k_spearman"] - native_metrics["top_k_spearman"] > 1.0
    assert aligned_metrics["top_1_regret"] < 0.25 * native_metrics["top_1_regret"]
    assert aligned_metrics["optimal_rate"] > 0.80
    assert aligned_metrics["optimal_rate"] > native_metrics["optimal_rate"] + 0.50

    # Verify select_best_action for batched tensor, unbatched tensor, numpy, and list.
    sel_batch, idx_batch, _, _ = rescorer.select_best_action(
        test_data["actions"],
        test_data["z_pred"],
        test_data["z_goal"],
        test_data["native_costs"],
        return_scores=True,
    )
    expected_idx = rescored.aligned_costs.argmin(dim=-1)
    assert torch.equal(idx_batch, expected_idx)
    assert sel_batch.shape == (80, 2)

    single_action = rescorer.select_best_action(
        test_data["actions"][0],
        test_data["z_pred"][0],
        test_data["z_goal"][0],
        test_data["native_costs"][0],
    )
    torch.testing.assert_close(single_action, sel_batch[0])

    np_action = rescorer.select_best_action(
        test_data["actions"][0].numpy(),
        test_data["z_pred"][0],
        test_data["z_goal"][0],
        test_data["native_costs"][0],
    )
    np.testing.assert_allclose(np_action, sel_batch[0].numpy(), atol=1e-6)

    labels = [f"a{i}" for i in range(16)]
    picked_label = rescorer.select_best_action(
        labels,
        test_data["z_pred"][0],
        test_data["z_goal"][0],
        test_data["native_costs"][0],
    )
    assert picked_label == labels[int(expected_idx[0].item())]
