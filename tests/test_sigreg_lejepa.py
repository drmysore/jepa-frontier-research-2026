"""Unit tests for SIGReg and LeJEPA (arXiv:2511.08544)."""

from __future__ import annotations

from collections.abc import Iterator
import math
import pytest
import torch

from jepa_frontier.sigreg import LeJEPA, SIGReg, effective_rank, epps_pulley_1d


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on tiny CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _make_ep_quadrature(num_knots: int = 17, t_max: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    t_grid = torch.linspace(0.0, t_max, num_knots)
    dt = t_max / (num_knots - 1)
    weights = torch.full((num_knots,), dt)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return t_grid, weights


def test_epps_pulley_1d_gaussian_vs_non_gaussian() -> None:
    """Epps-Pulley statistic should be near 0 for N(0, 1) and large for departures."""
    gen = torch.Generator().manual_seed(42)
    n, m = 2048, 32
    t_grid, weights = _make_ep_quadrature()

    # Standard Gaussian N(0, 1)
    gaussian = torch.randn((n, m), generator=gen)
    stat_gauss = epps_pulley_1d(gaussian, t_grid, weights, scale_by_n=False)
    assert stat_gauss.shape == (m,)
    assert torch.all(stat_gauss >= 0.0)
    assert stat_gauss.mean().item() < 5e-3

    # Collapsed (constant) distribution
    collapsed = torch.zeros((n, m))
    stat_collapsed = epps_pulley_1d(collapsed, t_grid, weights, scale_by_n=False)
    assert stat_collapsed.mean().item() > 50.0 * stat_gauss.mean().item()
    assert stat_collapsed.mean().item() > 0.2

    # Shifted-mean Gaussian N(1.5, 1)
    shifted = gaussian + 1.5
    stat_shifted = epps_pulley_1d(shifted, t_grid, weights, scale_by_n=False)
    assert stat_shifted.mean().item() > 50.0 * stat_gauss.mean().item()

    # Scaled-variance Gaussian N(0, 0.25^2) and N(0, 3.0^2)
    narrow = gaussian * 0.25
    wide = gaussian * 3.0
    stat_narrow = epps_pulley_1d(narrow, t_grid, weights, scale_by_n=False)
    stat_wide = epps_pulley_1d(wide, t_grid, weights, scale_by_n=False)
    assert stat_narrow.mean().item() > 30.0 * stat_gauss.mean().item()
    assert stat_wide.mean().item() > 30.0 * stat_gauss.mean().item()

    # Uniform distribution with matched zero mean and unit variance: U[-sqrt(3), sqrt(3)]
    # Still distinguishable from N(0, 1) via higher-order moments in characteristic function
    uniform = (torch.rand((n, m), generator=gen) * 2.0 - 1.0) * math.sqrt(3.0)
    stat_uniform = epps_pulley_1d(uniform, t_grid, weights, scale_by_n=False)
    assert stat_uniform.mean().item() > 3.0 * stat_gauss.mean().item()

    # Unmatched Uniform [0, 1] is far from N(0, 1)
    uniform_unit = torch.rand((n, m), generator=gen)
    stat_uniform_unit = epps_pulley_1d(uniform_unit, t_grid, weights, scale_by_n=False)
    assert stat_uniform_unit.mean().item() > 50.0 * stat_gauss.mean().item()

    # Verify scale_by_n multiplies exactly by N
    stat_scaled = epps_pulley_1d(gaussian, t_grid, weights, scale_by_n=True)
    assert torch.allclose(stat_scaled, stat_gauss * n, rtol=1e-5, atol=1e-6)


def test_sigreg_gradients_and_determinism() -> None:
    """SIGReg produces finite non-trivial gradients and supports deterministic generators."""
    sigreg = SIGReg(num_slices=128, num_knots=17, t_max=3.0, scale_by_n=True)

    gen = torch.Generator().manual_seed(7)
    # Non-Gaussian collapsed-ish embeddings (shifted and shrunk)
    z = (0.2 * torch.randn((64, 16), generator=gen) + 1.0).requires_grad_(True)
    loss = sigreg(z, generator=torch.Generator().manual_seed(123))

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum().item() > 1e-3

    # Determinism with identical generator seed
    z_det = z.detach()
    l1 = sigreg(z_det, generator=torch.Generator().manual_seed(99))
    l2 = sigreg(z_det, generator=torch.Generator().manual_seed(99))
    assert torch.allclose(l1, l2)

    # Higher-dimensional batch flattening (..., D) works cleanly
    z_3d = torch.randn((4, 16, 16), generator=gen)
    l3d = sigreg(z_3d, generator=torch.Generator().manual_seed(99))
    assert l3d.ndim == 0 and torch.isfinite(l3d)


def _make_multiview_clusters(
    num_samples: int = 256,
    num_views: int = 3,
    input_dim: int = 24,
    num_clusters: int = 12,
    seed: int = 0,
) -> torch.Tensor:
    """Generate synthetic multi-view data (V, N, D) from correlated latent clusters."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.randn((num_clusters, input_dim), generator=gen) * 1.5
    labels = torch.randint(0, num_clusters, (num_samples,), generator=gen)
    base = centers[labels] + 0.35 * torch.randn((num_samples, input_dim), generator=gen)
    views = [
        base + 0.25 * torch.randn((num_samples, input_dim), generator=gen)
        for _ in range(num_views)
    ]
    return torch.stack(views, dim=0)  # (V, N, D)


def test_lejepa_prevents_collapse_vs_unregularized() -> None:
    """LeJEPA with SIGReg maintains high effective rank while lambd=0 collapses."""
    views = _make_multiview_clusters(
        num_samples=128, num_views=2, input_dim=24, num_clusters=16, seed=11
    )

    def _train(lambd: float) -> tuple[LeJEPA, dict[str, float]]:
        torch.manual_seed(0)
        model = LeJEPA(input_dim=24, hidden_dim=64, embed_dim=16, lambd=lambd, num_slices=48)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.0)
        gen = torch.Generator().manual_seed(101)
        last_out: dict[str, torch.Tensor] = {}
        for _ in range(55):
            opt.zero_grad(set_to_none=True)
            out = model.compute_loss(views, generator=gen)
            out["loss"].backward()
            for p in model.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
            opt.step()
            last_out = out

        with torch.no_grad():
            z = model.encode(views[0])
            rank = effective_rank(z)
            std = z.std(dim=0).mean().item()
            norm = z.norm(dim=-1).mean().item()
        return model, {
            "rank": rank,
            "std": std,
            "norm": norm,
            "pred_loss": float(last_out["pred_loss"].item()),
        }

    _, stats_reg = _train(lambd=0.1)
    _, stats_noreg = _train(lambd=0.0)

    # Regularized LeJEPA preserves nearly full effective rank (close to embed_dim=16) and unit-scale variance
    assert stats_reg["rank"] > 10.0, f"Expected high effective rank with SIGReg, got {stats_reg}"
    assert stats_reg["std"] > 0.5, f"Expected non-collapsed std with SIGReg, got {stats_reg}"
    assert stats_reg["norm"] > 2.0, f"Expected non-collapsed norm with SIGReg, got {stats_reg}"

    # Unregularized lambd=0.0 collapses dramatically in embedding variance / norm
    assert stats_noreg["std"] < 0.2 * stats_reg["std"], (
        f"Expected unregularized std collapse: noreg={stats_noreg}, reg={stats_reg}"
    )
    assert stats_noreg["norm"] < 0.25 * stats_reg["norm"], (
        f"Expected unregularized norm collapse: noreg={stats_noreg}, reg={stats_reg}"
    )


def test_sigreg_and_lejepa_input_validation() -> None:
    """Invalid input dimensions and hyperparameters raise clear ValueErrors."""
    with pytest.raises(ValueError):
        SIGReg(num_slices=0)
    with pytest.raises(ValueError):
        SIGReg(num_knots=1)
    with pytest.raises(ValueError):
        LeJEPA(input_dim=8, lambd=1.5)

    t_grid, weights = _make_ep_quadrature()
    with pytest.raises(ValueError):
        epps_pulley_1d(torch.randn(10), t_grid, weights)

    sigreg = SIGReg(num_slices=16)
    with pytest.raises(ValueError):
        sigreg(torch.randn(16))

    model = LeJEPA(input_dim=8, embed_dim=4, num_slices=16)
    with pytest.raises(ValueError):
        model.compute_loss(torch.randn(1, 10, 8))
