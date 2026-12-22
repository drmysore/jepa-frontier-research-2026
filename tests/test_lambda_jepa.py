"""Tests for λ-JEPA and SACReg (arXiv:2609.35288)."""

from __future__ import annotations

import math

import pytest
import torch

from jepa_frontier.lambda_jepa import (
    LambdaJEPA,
    SACReg,
    compare_backbone_collapse,
)
from jepa_frontier.sigreg import effective_rank as sigreg_effective_rank


def _make_exact_isotropic_batch(
    batch_size: int, dim: int, variance: float, seed: int = 0
) -> torch.Tensor:
    """Create a (batch_size, dim) tensor with mean=0 and covariance=variance*I_dim."""
    assert batch_size >= dim
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((batch_size, dim), dtype=torch.float64, generator=gen)
    mat = mat - mat.mean(dim=0, keepdim=True)
    # Orthonormalize columns so (1/B) Q^T Q = I_dim (while keeping mean=0).
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q * math.sqrt(batch_size * variance)


class TestSACReg:
    def test_compute_terms_keys_and_formula_consistency(self) -> None:
        torch.manual_seed(7)
        reg = SACReg(lambda_mean=1.2, lambda_cov=0.5, gamma=1.0, eps=1e-4)
        r = torch.randn(64, 12)
        terms = reg.compute_terms(r)

        expected_keys = {
            "loss",
            "mean_penalty",
            "trace_penalty",
            "logdet_penalty",
            "min_eig",
            "max_eig",
            "effective_rank",
        }
        assert expected_keys.issubset(terms.keys())

        scalar = reg(r)
        assert scalar.ndim == 0
        assert torch.allclose(scalar, terms["loss"])
        assert torch.allclose(
            terms["loss"],
            terms["mean_penalty"] + terms["trace_penalty"] + terms["logdet_penalty"],
            atol=1e-5,
        )

        # Cross-check against explicit float64 formula and sigreg.effective_rank.
        r64 = r.double()
        mu = r64.mean(dim=0)
        rc = r64 - mu
        cov = (rc.T @ rc) / r64.shape[0]
        expected_mean = 1.2 * mu.pow(2).sum()
        expected_trace = 0.5 * torch.trace(cov)
        _, expected_logdet = torch.linalg.slogdet(
            cov + 1e-4 * torch.eye(12, dtype=torch.float64)
        )
        expected_loss = expected_mean + expected_trace - 1.0 * expected_logdet

        assert math.isclose(terms["mean_penalty"].item(), expected_mean.item(), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(terms["trace_penalty"].item(), expected_trace.item(), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(terms["logdet_penalty"].item(), -expected_logdet.item(), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(terms["loss"].item(), expected_loss.item(), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(terms["effective_rank"].item(), sigreg_effective_rank(r), rel_tol=1e-4)
        assert terms["min_eig"].item() >= 0.0
        assert terms["max_eig"].item() >= terms["min_eig"].item()

    def test_barrier_properties_collapse_explosion_and_drift(self) -> None:
        dim = 8
        reg = SACReg(lambda_mean=1.0, lambda_cov=0.5, gamma=1.0, eps=1e-4)
        opt_var = reg.optimal_eigenvalue()
        base = _make_exact_isotropic_batch(64, dim, variance=opt_var, seed=1)
        opt_loss = reg(base).item()

        # Collapse: scale -> 0 spikes -gamma * logdet(C + eps I).
        collapsed_losses = [reg(base * s).item() for s in (1e-1, 1e-2, 1e-4)]
        assert opt_loss < collapsed_losses[0] < collapsed_losses[1] < collapsed_losses[2]
        # Near zero covariance, logdet penalty approaches -gamma * D * log(eps).
        expected_collapse_barrier = -reg.gamma * dim * math.log(reg.eps)
        assert collapsed_losses[-1] > 0.99 * expected_collapse_barrier

        # Explosion: scale -> inf spikes lambda_cov * Tr(C).
        exploded_losses = [reg(base * s).item() for s in (1e1, 1e2, 1e3)]
        assert opt_loss < exploded_losses[0] < exploded_losses[1] < exploded_losses[2]
        assert exploded_losses[-1] > 1e5

        # Mean drift: ||mu|| -> inf spikes lambda_mean * ||mu||_2^2.
        unit_shift = torch.ones(1, dim, dtype=base.dtype) / math.sqrt(dim)
        drift_losses = [reg(base + m * unit_shift).item() for m in (1.0, 10.0, 100.0)]
        assert opt_loss < drift_losses[0] < drift_losses[1] < drift_losses[2]
        assert math.isclose(drift_losses[-1] - opt_loss, 1e4, rel_tol=1e-4)

    def test_finite_gradients_on_rank_deficient_inputs(self) -> None:
        reg = SACReg(lambda_mean=1.0, lambda_cov=0.5, gamma=1.0, eps=1e-4)

        # Case 1: completely collapsed (constant) batch.
        r_const = torch.ones(32, 16, requires_grad=True)
        loss_const = reg(r_const)
        loss_const.backward()
        assert torch.isfinite(loss_const)
        assert r_const.grad is not None and torch.isfinite(r_const.grad).all()

        # Case 2: rank-1 batch.
        gen = torch.Generator().manual_seed(42)
        u = torch.randn(32, 1, generator=gen)
        v = torch.randn(1, 16, generator=gen)
        r_rank1 = (u @ v).detach().requires_grad_(True)
        terms = reg.compute_terms(r_rank1)
        terms["loss"].backward()
        assert torch.isfinite(terms["loss"])
        assert r_rank1.grad is not None and torch.isfinite(r_rank1.grad).all()
        assert terms["min_eig"].item() < 1e-6
        assert math.isclose(terms["effective_rank"].item(), 1.0, rel_tol=1e-3, abs_tol=1e-2)

        # Case 3: underdetermined batch (B < D).
        r_small = torch.randn(6, 20, generator=gen).requires_grad_(True)
        terms_small = reg.compute_terms(r_small)
        terms_small["loss"].backward()
        assert torch.isfinite(terms_small["loss"])
        assert r_small.grad is not None and torch.isfinite(r_small.grad).all()
        assert terms_small["min_eig"].item() < 1e-6

    def test_minimum_attained_at_isotropic_target_covariance_and_zero_mean(self) -> None:
        lambda_mean, lambda_cov, gamma, eps = 1.0, 0.5, 1.0, 1e-4
        dim = 8
        reg = SACReg(
            lambda_mean=lambda_mean,
            lambda_cov=lambda_cov,
            gamma=gamma,
            eps=eps,
        )
        target_var = (gamma / lambda_cov) - eps
        assert math.isclose(reg.optimal_eigenvalue(), target_var, rel_tol=1e-12)

        # Analytical theoretical minimum value.
        theoretical_min = dim * (
            lambda_cov * target_var - gamma * math.log(gamma / lambda_cov)
        )
        r_opt = _make_exact_isotropic_batch(64, dim, variance=target_var, seed=3)
        loss_opt = reg(r_opt).item()
        assert math.isclose(loss_opt, theoretical_min, rel_tol=1e-10, abs_tol=1e-10)

        # Strictly lower than perturbed isotropic scales.
        for mult in (0.2, 0.5, 0.9, 1.1, 2.0, 5.0):
            r_pert = _make_exact_isotropic_batch(64, dim, variance=mult * target_var, seed=3)
            assert reg(r_pert).item() > loss_opt + 1e-3

        # Strictly lower than anisotropic covariance with the exact same trace.
        eigs_aniso = torch.linspace(0.5, 1.5, dim, dtype=torch.float64)
        eigs_aniso = eigs_aniso * (target_var / eigs_aniso.mean())
        r_aniso = _make_exact_isotropic_batch(64, dim, variance=1.0, seed=3) * torch.sqrt(eigs_aniso)
        assert reg(r_aniso).item() > loss_opt + 1e-2

        # Direct optimization of R converges to mu=0 and C = target_var * I_D.
        torch.manual_seed(11)
        r = (0.3 * torch.randn(64, dim) + 1.5).detach().requires_grad_(True)
        opt = torch.optim.Adam([r], lr=0.1)
        for _ in range(300):
            opt.zero_grad()
            reg(r).backward()
            opt.step()

        with torch.no_grad():
            mu = r.mean(dim=0)
            rc = r - mu
            cov = (rc.T @ rc) / r.shape[0]
            eigs = torch.linalg.eigvalsh(cov)
            terms = reg.compute_terms(r)

        assert mu.norm().item() < 1e-2
        assert torch.allclose(
            eigs, torch.full_like(eigs, target_var), atol=5e-2
        )
        assert math.isclose(terms["effective_rank"].item(), float(dim), abs_tol=0.05)


class TestLambdaJEPA:
    def test_view_centered_loss_decomposition_and_validation(self) -> None:
        torch.manual_seed(0)
        model = LambdaJEPA(
            input_dim=24,
            hidden_dim=64,
            backbone_dim=32,
            proj_dim=16,
            lambda_mean=1.0,
            lambda_cov=0.5,
            gamma=1.0,
            eps=1e-4,
            backbone_weight=0.7,
            proj_weight=1.3,
        )
        views = torch.randn(3, 32, 24)
        out = model(views)

        assert out["backbone_repr"].shape == (3, 32, 32)
        assert out["proj_repr"].shape == (3, 32, 16)
        assert out["backbone_centers"].shape == (32, 32)
        assert out["proj_centers"].shape == (32, 16)

        # Verify SACReg is evaluated on view centers r_h and r_z.
        r_h = out["backbone_repr"].mean(dim=0)
        r_z = out["proj_repr"].mean(dim=0)
        assert torch.allclose(out["backbone_centers"], r_h)
        assert torch.allclose(out["proj_centers"], r_z)
        assert torch.allclose(out["backbone_sac_loss"], model.sac_reg(r_h), atol=1e-5)
        assert torch.allclose(out["proj_sac_loss"], model.sac_reg(r_z), atol=1e-5)

        expected_total = (
            out["inv_loss"]
            + 0.7 * out["backbone_sac_loss"]
            + 1.3 * out["proj_sac_loss"]
        )
        assert torch.allclose(out["loss"], expected_total, atol=1e-5)

        # Validation errors.
        with pytest.raises(ValueError):
            model(torch.randn(32, 24))
        with pytest.raises(ValueError):
            model(torch.randn(1, 32, 24))
        with pytest.raises(ValueError):
            model(torch.randn(2, 32, 12))

    def test_backbone_weight_zero_omits_backbone_reg_from_loss(self) -> None:
        torch.manual_seed(5)
        model = LambdaJEPA(
            input_dim=16,
            hidden_dim=32,
            backbone_dim=16,
            proj_dim=8,
            backbone_weight=0.0,
            proj_weight=1.0,
        )
        views = torch.randn(2, 24, 16)
        out = model.compute_loss(views)
        assert torch.allclose(
            out["loss"], out["inv_loss"] + out["proj_sac_loss"], atol=1e-5
        )
        # Diagnostics are still reported for the backbone.
        assert out["backbone_effective_rank"].item() >= 1.0
        assert out["backbone_min_eig"].item() >= 0.0

    def test_lambda_jepa_prevents_backbone_collapse_vs_baselines(self) -> None:
        results = compare_backbone_collapse(
            input_dim=32,
            hidden_dim=64,
            backbone_dim=32,
            proj_dim=16,
            num_views=2,
            num_samples=256,
            batch_size=64,
            steps=120,
            lr=3e-3,
            weight_decay=1e-4,
            noise_std=0.2,
            seed=0,
        )
        unreg = results["unregularized"]
        proj_only = results["projector_only"]
        full = results["lambda_jepa"]

        # Full λ-JEPA keeps near-full effective rank and healthy min_eig in the backbone.
        assert full["backbone_effective_rank"] > 26.0
        assert full["backbone_min_eig"] > 0.3
        assert full["backbone_view_effective_rank"] > 26.0
        assert full["backbone_view_min_eig"] > 0.3

        # Strongly outperforms both unregularized and projector-only on backbone spectrum.
        assert full["backbone_effective_rank"] > proj_only["backbone_effective_rank"] + 5.0
        assert full["backbone_effective_rank"] > unreg["backbone_effective_rank"] + 10.0
        assert full["backbone_min_eig"] > proj_only["backbone_min_eig"] * 5.0
        assert full["backbone_min_eig"] > unreg["backbone_min_eig"] * 10.0

        # Unregularized baseline collapses in projector variance.
        assert unreg["proj_max_eig"] < 1e-2
        assert unreg["proj_min_eig"] < 1e-3

        # Projector also remains full-rank and invariant across views.
        assert full["proj_effective_rank"] > 14.0
        assert full["proj_min_eig"] > 0.3
        assert full["view_cosine_sim"] > 0.90
        assert full["backbone_cosine_sim"] > 0.85

        # Projector-only retains projector rank while collapsing in the backbone.
        assert proj_only["proj_effective_rank"] > 14.0
        assert proj_only["backbone_effective_rank"] < full["backbone_effective_rank"] - 5.0
