"""SIGReg and LeJEPA: Provable Collapse-Free Self-Supervised Learning.

Reference:
    Randall Balestriero & Yann LeCun (Nov 2025).
    "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics."
    arXiv:2511.08544.

SIGReg (Sketched Isotropic Gaussian Regularization) enforces an isotropic
standard Gaussian embedding distribution N(0, I_D) without stop-gradient, EMA
target networks, or quadratic MMD/covariance matrices:
  1. Project batch embeddings Z in R^{N x D} onto M random unit directions A in R^{D x M}.
  2. Apply the 1D Epps-Pulley characteristic-function test against N(0, 1)
     along every slice in O(N * M * K) time.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def epps_pulley_1d(
    x: torch.Tensor,
    t_grid: torch.Tensor,
    quad_weights: torch.Tensor,
    scale_by_n: bool = True,
) -> torch.Tensor:
    """Compute the 1D Epps-Pulley normality test statistic along dim=0.

    Tests whether each column of ``x`` (shape ``[N, M]``) follows ``N(0, 1)``
    using the weighted L2 distance between the empirical characteristic function
    ``phi_hat(t) = mean(exp(i * t * x))`` and ``phi_0(t) = exp(-t^2 / 2)``
    with Gaussian integration weight ``w(t) = exp(-t^2 / 2)``.

    Args:
        x: Projected samples of shape ``(N, M)``.
        t_grid: Quadrature nodes on ``[0, t_max]`` of shape ``(K,)``.
        quad_weights: Composite trapezoidal weights on ``[0, t_max]`` of shape ``(K,)``.
        scale_by_n: Whether to multiply by sample count ``N`` as in the classic EP statistic.

    Returns:
        Tensor of shape ``(M,)`` with per-slice Epps-Pulley statistics (>= 0).
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor (N, M), got shape {tuple(x.shape)}")
    n = x.shape[0]
    # phases: (N, M, K)
    phases = x.unsqueeze(-1) * t_grid.view(1, 1, -1)
    ecf_real = torch.cos(phases).mean(dim=0)  # (M, K)
    ecf_imag = torch.sin(phases).mean(dim=0)  # (M, K)

    phi_target = torch.exp(-0.5 * t_grid.pow(2))  # (K,)
    weight = phi_target  # Gaussian weight w(t) = exp(-t^2 / 2)

    # Symmetry on [-t_max, t_max] doubles the integral on [0, t_max]
    # (note: trapezoidal weight at t=0 should only be counted once, so we integrate
    # symmetrically by scaling interior/right weights by 2 and keeping t=0 at 1,
    # or equivalently multiplying the [0, t_max] trapezoid integral by 2 since
    # quad_weights already halves endpoints).
    diff_sq = (ecf_real - phi_target.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
    integral = 2.0 * torch.sum(diff_sq * (weight * quad_weights).unsqueeze(0), dim=-1)
    return integral * n if scale_by_n else integral


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (Balestriero & LeCun, 2025).

    Args:
        num_slices: Number of random 1D unit projections ``M`` per forward pass.
        num_knots: Number of quadrature nodes ``K`` on ``[0, t_max]``.
        t_max: Upper integration bound for the Epps-Pulley characteristic function integral.
        scale_by_n: Multiply the integral by batch size ``N`` (default ``True``).
    """

    def __init__(
        self,
        num_slices: int = 256,
        num_knots: int = 17,
        t_max: float = 3.0,
        scale_by_n: bool = True,
    ) -> None:
        super().__init__()
        if num_slices < 1:
            raise ValueError("num_slices must be >= 1")
        if num_knots < 2:
            raise ValueError("num_knots must be >= 2")
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = float(t_max)
        self.scale_by_n = scale_by_n

        t_grid = torch.linspace(0.0, self.t_max, num_knots)
        dt = self.t_max / (num_knots - 1)
        quad_weights = torch.full((num_knots,), dt)
        quad_weights[0] *= 0.5
        quad_weights[-1] *= 0.5

        self.register_buffer("t_grid", t_grid)
        self.register_buffer("quad_weights", quad_weights)

    def forward(
        self,
        embeddings: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute mean SIGReg penalty across random 1D unit projections.

        Args:
            embeddings: Tensor of shape ``(..., D)`` where leading dims are flattened to ``N``.
            generator: Optional PRNG generator for deterministic slice sampling.

        Returns:
            Scalar non-negative regularization loss.
        """
        if embeddings.ndim < 2:
            raise ValueError(
                f"Expected embeddings with at least 2 dims (..., D), got {tuple(embeddings.shape)}"
            )
        z = embeddings.reshape(-1, embeddings.shape[-1])
        dim = z.shape[-1]
        dirs = torch.randn(
            (dim, self.num_slices),
            device=z.device,
            dtype=z.dtype,
            generator=generator,
        )
        dirs = F.normalize(dirs, p=2, dim=0)
        projected = z @ dirs  # (N, M)
        stats = epps_pulley_1d(
            projected,
            self.t_grid.to(device=z.device, dtype=z.dtype),
            self.quad_weights.to(device=z.device, dtype=z.dtype),
            scale_by_n=self.scale_by_n,
        )
        return stats.mean()


class LeJEPA(nn.Module):
    """Minimal multi-view LeJEPA model combining predictive invariance + SIGReg.

    Trains a single shared encoder end-to-end without EMA target networks,
    stop-gradient tricks, or separate asymmetric predictors:
        L = (1 - lambd) * L_inv + lambd * mean_v SIGReg(Z_v)

    where ``L_inv`` pulls each view's embedding toward the mean embedding across views.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden MLP dimension.
        embed_dim: Output embedding dimension.
        lambd: Balance weight between prediction loss and SIGReg in ``[0, 1]``.
        num_slices: Number of random slices for SIGReg.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        embed_dim: int = 32,
        lambd: float = 0.05,
        num_slices: int = 256,
    ) -> None:
        super().__init__()
        if not 0.0 <= lambd <= 1.0:
            raise ValueError(f"lambd must be in [0, 1], got {lambd}")
        self.lambd = lambd
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.sigreg = SIGReg(num_slices=num_slices)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def compute_loss(
        self,
        views: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute LeJEPA multi-view predictive + SIGReg loss.

        Args:
            views: Tensor of shape ``(V, N, input_dim)`` containing ``V >= 2`` views
                of ``N`` samples.
            generator: Optional PRNG generator for SIGReg projections.

        Returns:
            Dictionary with ``loss``, ``pred_loss``, ``sigreg_loss``, and ``embeddings``.
        """
        if views.ndim != 3 or views.shape[0] < 2:
            raise ValueError(
                f"Expected views of shape (V>=2, N, D), got {tuple(views.shape)}"
            )
        num_views, batch_size, _ = views.shape
        flat_z = self.encoder(views.reshape(num_views * batch_size, -1))
        z = flat_z.reshape(num_views, batch_size, -1)  # (V, N, E)

        # Invariance / multi-view prediction loss toward per-sample centroid
        centroid = z.mean(dim=0, keepdim=True)
        pred_loss = (z - centroid).pow(2).mean()

        # Average SIGReg across views
        sigreg_terms = [self.sigreg(z[v], generator=generator) for v in range(num_views)]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        total_loss = (1.0 - self.lambd) * pred_loss + self.lambd * sigreg_loss
        return {
            "loss": total_loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "embeddings": z,
        }


def effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Shannon effective rank of the centered embedding covariance."""
    z = embeddings.detach().float()
    z = z - z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(z, full_matrices=False)
    eigs = s.pow(2)
    probs = eigs / (eigs.sum() + eps)
    entropy = -(probs * torch.log(probs + eps)).sum().item()
    return float(math.exp(entropy))
