"""λ-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning.

Reference:
    "λ-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning."
    arXiv:2609.35288 (Sep 2026).

Key ideas implemented here:
  1. ``SACReg`` (Spectral Anti-Collapse Regularizer):
     For a batch of representations ``R in R^{B x D}`` with empirical mean
     ``mu = mean(R, dim=0)`` and centered covariance
     ``C = (1 / B) * (R - mu)^T (R - mu)``:

         R_SAC(mu, C) = lambda_mean * ||mu||_2^2
                      + lambda_cov * Tr(C)
                      - gamma * logdet(C + eps * I_D)

     This strictly convex objective in ``(mu, C)`` acts as a smooth barrier
     against three failure modes simultaneously:
       - dimensional / complete collapse (``-gamma * logdet`` diverges as any
         eigenvalue approaches 0),
       - covariance explosion (``lambda_cov * Tr(C)`` grows linearly with
         eigenvalues), and
       - mean drift (``lambda_mean * ||mu||_2^2`` anchors representations at 0).

     Its unique global minimum is attained at ``mu* = 0`` and isotropic
     covariance ``C* = (gamma / lambda_cov - eps) * I_D`` (when
     ``gamma / lambda_cov > eps``).

  2. ``LambdaJEPA``:
     Two-stage encoder ``backbone f_theta(v) -> h`` and nonlinear projector
     ``p_phi(h) -> z`` trained on multi-view batches ``(V, B, input_dim)``.
     Per Section 3.3 of arXiv:2609.35288, ``SACReg`` is applied across
     **view-centered representations** ``r_h = mean_v(h_v)`` and
     ``r_z = mean_v(z_v)`` so anti-collapse pushes apart *samples* rather than
     augmentations:

         L = L_inv(z) + backbone_weight * SACReg(r_h) + proj_weight * SACReg(r_z)

     Setting ``backbone_weight=0.0`` recovers the projector-only ablation that
     exhibits backbone dimensional collapse (Figure 1 of arXiv:2609.35288).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _effective_rank_from_eigs(eigs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Shannon effective rank (RankMe) from non-negative eigenvalues."""
    eigs_pos = torch.clamp(eigs, min=0.0)
    total = eigs_pos.sum()
    if total.item() <= 0.0:
        return torch.tensor(1.0, device=eigs.device, dtype=eigs.dtype)
    probs = eigs_pos / (total + eps)
    log_probs = torch.where(
        probs > 0.0,
        torch.log(torch.clamp(probs, min=1e-30)),
        torch.zeros_like(probs),
    )
    entropy = -(probs * log_probs).sum()
    return torch.exp(entropy)


def _compute_cov_metrics(
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute empirical mean, symmetrized centered covariance, and work tensor in float64."""
    if r.ndim < 2:
        raise ValueError(
            f"Expected representations with at least 2 dims (..., D), got shape {tuple(r.shape)}"
        )
    r_2d = r.reshape(-1, r.shape[-1])
    if r_2d.shape[0] < 1 or r_2d.shape[1] < 1:
        raise ValueError(
            f"Expected non-empty batch and feature dims, got shape {tuple(r_2d.shape)}"
        )
    r_work = r_2d.to(dtype=torch.float64)
    batch_size = r_work.shape[0]
    mu = r_work.mean(dim=0)
    r_centered = r_work - mu.unsqueeze(0)
    cov = (r_centered.T @ r_centered) / float(batch_size)
    cov = 0.5 * (cov + cov.T)
    return mu, cov, r_work


def _safe_spd_logdet(cov: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute numerically stable ``logdet(cov + eps * I_D)`` in float64.

    Uses Cholesky factorization when SPD (exact analytic gradient for symmetric
    positive-definite matrices) and falls back to ``torch.linalg.slogdet`` if
    extreme conditioning causes Cholesky to report a non-zero info flag.
    """
    dim = cov.shape[0]
    eye = torch.eye(dim, device=cov.device, dtype=cov.dtype)
    cov_reg = cov + eps * eye

    chol, info = torch.linalg.cholesky_ex(cov_reg)
    if int(info.item()) == 0:
        return 2.0 * torch.log(torch.diagonal(chol)).sum()

    _, logabsdet = torch.linalg.slogdet(cov_reg)
    return logabsdet


class SACReg(nn.Module):
    """Spectral Anti-Collapse Regularizer (arXiv:2609.35288).

    Computes:
        ``R_SAC(mu, C) = lambda_mean * ||mu||_2^2 + lambda_cov * Tr(C)
        - gamma * logdet(C + eps * I_D)``

    where ``mu`` is the empirical batch mean and ``C = (1/B) R_c^T R_c`` is the
    empirical centered covariance. All spectral operations run in ``float64``
    for numerical stability on rank-deficient or ill-conditioned batches.

    Args:
        lambda_mean: Weight on mean drift penalty ``||mu||_2^2``.
        lambda_cov: Weight on covariance trace penalty ``Tr(C)``.
        gamma: Weight on log-determinant anti-collapse barrier ``-logdet(C + eps * I)``.
        eps: Positive diagonal jitter added before ``logdet``.
    """

    def __init__(
        self,
        lambda_mean: float = 1.0,
        lambda_cov: float = 0.5,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        if lambda_mean < 0.0:
            raise ValueError(f"lambda_mean must be >= 0, got {lambda_mean}")
        if lambda_cov < 0.0:
            raise ValueError(f"lambda_cov must be >= 0, got {lambda_cov}")
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self.lambda_mean = float(lambda_mean)
        self.lambda_cov = float(lambda_cov)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def optimal_eigenvalue(self) -> float:
        """Return the theoretical optimal covariance eigenvalue ``max(0, gamma/lambda_cov - eps)``."""
        if self.lambda_cov == 0.0:
            return math.inf
        return max(0.0, (self.gamma / self.lambda_cov) - self.eps)

    def compute_terms(self, r: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute SACReg loss along with individual terms and spectral diagnostics.

        Args:
            r: Representation batch of shape ``(B, D)`` (or ``(..., D)``).

        Returns:
            Dictionary containing:
              - ``loss``: scalar regularized loss tensor (differentiable, input dtype)
              - ``mean_penalty``: ``lambda_mean * ||mu||_2^2``
              - ``trace_penalty``: ``lambda_cov * Tr(C)``
              - ``logdet_penalty``: ``-gamma * logdet(C + eps * I_D)``
              - ``logdet``: ``logdet(C + eps * I_D)``
              - ``min_eig``: minimum empirical eigenvalue of ``C`` (detached)
              - ``max_eig``: maximum empirical eigenvalue of ``C`` (detached)
              - ``effective_rank``: Shannon effective rank (RankMe) of ``C`` (detached)
        """
        out_dtype = r.dtype if r.is_floating_point() else torch.float32
        mu, cov, _ = _compute_cov_metrics(r)

        mean_sq = mu.pow(2).sum()
        trace = torch.diagonal(cov).sum()
        logdet = _safe_spd_logdet(cov, self.eps)

        mean_penalty = self.lambda_mean * mean_sq
        trace_penalty = self.lambda_cov * trace
        logdet_penalty = -self.gamma * logdet
        loss = mean_penalty + trace_penalty + logdet_penalty

        with torch.no_grad():
            eigs = torch.linalg.eigvalsh(cov.detach())
            eigs = torch.clamp(eigs, min=0.0)
            min_eig = eigs[0]
            max_eig = eigs[-1]
            eff_rank = _effective_rank_from_eigs(eigs)

        return {
            "loss": loss.to(dtype=out_dtype),
            "mean_penalty": mean_penalty.to(dtype=out_dtype),
            "trace_penalty": trace_penalty.to(dtype=out_dtype),
            "logdet_penalty": logdet_penalty.to(dtype=out_dtype),
            "logdet": logdet.to(dtype=out_dtype),
            "min_eig": min_eig.to(dtype=out_dtype),
            "max_eig": max_eig.to(dtype=out_dtype),
            "effective_rank": eff_rank.to(dtype=out_dtype),
        }

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """Return the scalar SACReg loss for representation batch ``r``."""
        return self.compute_terms(r)["loss"]


def _mean_center_cosine_similarity(x: torch.Tensor) -> torch.Tensor:
    """Mean cosine similarity of each view ``x[v]`` against its view center ``mean_v(x)``."""
    center = x.mean(dim=0, keepdim=True)
    x_norm = F.normalize(x, p=2, dim=-1, eps=1e-8)
    c_norm = F.normalize(center, p=2, dim=-1, eps=1e-8)
    return (x_norm * c_norm).sum(dim=-1).mean()


class LambdaJEPA(nn.Module):
    """Two-stage multi-view λ-JEPA model with view-centered SACReg.

    Architecture:
      - Backbone ``f_theta``: 3-layer MLP ``input_dim -> hidden_dim -> hidden_dim -> backbone_dim``
      - Projector ``p_phi``: 2-layer MLP ``backbone_dim -> hidden_dim -> proj_dim``

    Objective on multi-view input ``views`` of shape ``(V, B, input_dim)``:
      - ``h = f_theta(views)`` in ``R^{V x B x backbone_dim}``
      - ``z = p_phi(h)`` in ``R^{V x B x proj_dim}``
      - View centers: ``r_h = mean_v(h_v)``, ``r_z = mean_v(z_v)``
      - ``L_inv = mean_{v, b} ||z_{v,b} - r_{z,b}||_2^2``
      - ``L = L_inv + backbone_weight * SACReg(r_h) + proj_weight * SACReg(r_z)``

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden width for backbone and projector MLPs.
        backbone_dim: Output dimension of the backbone encoder ``f_theta``.
        proj_dim: Output dimension of the nonlinear projector ``p_phi``.
        lambda_mean: Mean penalty coefficient for ``SACReg``.
        lambda_cov: Covariance trace coefficient for ``SACReg``.
        gamma: Log-determinant barrier coefficient for ``SACReg``.
        eps: Diagonal jitter for ``SACReg``.
        backbone_weight: Weight on ``SACReg(r_h)`` (set to ``0.0`` for projector-only ablation).
        proj_weight: Weight on ``SACReg(r_z)`` (set to ``0.0`` with ``backbone_weight=0.0`` for unregularized).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        backbone_dim: int = 32,
        proj_dim: int = 16,
        lambda_mean: float = 1.0,
        lambda_cov: float = 0.5,
        gamma: float = 1.0,
        eps: float = 1e-4,
        backbone_weight: float = 1.0,
        proj_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if backbone_weight < 0.0:
            raise ValueError(f"backbone_weight must be >= 0, got {backbone_weight}")
        if proj_weight < 0.0:
            raise ValueError(f"proj_weight must be >= 0, got {proj_weight}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.backbone_dim = backbone_dim
        self.proj_dim = proj_dim
        self.backbone_weight = float(backbone_weight)
        self.proj_weight = float(proj_weight)

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, backbone_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.sac_reg = SACReg(
            lambda_mean=lambda_mean,
            lambda_cov=lambda_cov,
            gamma=gamma,
            eps=eps,
        )

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Compute backbone representation ``h = f_theta(x)``."""
        return self.backbone(x)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Compute projected representation ``z = p_phi(h)``."""
        return self.projector(h)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(h, z)`` for input ``x``."""
        h = self.encode_backbone(x)
        z = self.project(h)
        return h, z

    def compute_loss(self, views: torch.Tensor) -> dict[str, Any]:
        """Compute multi-view invariance loss and view-centered SACReg terms.

        Args:
            views: Tensor of shape ``(V, B, input_dim)`` with ``V >= 2``.

        Returns:
            Dictionary with total ``loss``, invariance and SACReg components,
            backbone/projector representations, view centers, spectral metrics,
            and view cosine similarities.
        """
        if views.ndim != 3 or views.shape[0] < 2:
            raise ValueError(
                f"Expected views of shape (V>=2, B, input_dim), got {tuple(views.shape)}"
            )
        num_views, batch_size, feat_dim = views.shape
        if feat_dim != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, got {feat_dim}"
            )

        flat_views = views.reshape(num_views * batch_size, feat_dim)
        flat_h = self.backbone(flat_views)
        flat_z = self.projector(flat_h)

        h = flat_h.reshape(num_views, batch_size, self.backbone_dim)
        z = flat_z.reshape(num_views, batch_size, self.proj_dim)

        # View-centered representations (Section 3.3, arXiv:2609.35288):
        # regularizing view centers encourages variation across samples
        # rather than across augmentations of the same sample.
        r_h = h.mean(dim=0)  # (B, backbone_dim)
        r_z = z.mean(dim=0)  # (B, proj_dim)

        # Multi-view invariance loss pulling each view projection toward its center.
        inv_loss = (z - r_z.unsqueeze(0)).pow(2).sum(dim=-1).mean()

        backbone_terms = self.sac_reg.compute_terms(r_h)
        proj_terms = self.sac_reg.compute_terms(r_z)

        backbone_sac_loss = backbone_terms["loss"]
        proj_sac_loss = proj_terms["loss"]

        total_loss = (
            inv_loss
            + self.backbone_weight * backbone_sac_loss
            + self.proj_weight * proj_sac_loss
        )

        with torch.no_grad():
            view_cos_z = _mean_center_cosine_similarity(z.detach())
            view_cos_h = _mean_center_cosine_similarity(h.detach())

        return {
            "loss": total_loss,
            "inv_loss": inv_loss,
            "backbone_sac_loss": backbone_sac_loss,
            "proj_sac_loss": proj_sac_loss,
            "backbone_terms": backbone_terms,
            "proj_terms": proj_terms,
            "backbone_repr": h,
            "proj_repr": z,
            "backbone_centers": r_h,
            "proj_centers": r_z,
            "backbone_effective_rank": backbone_terms["effective_rank"],
            "proj_effective_rank": proj_terms["effective_rank"],
            "backbone_min_eig": backbone_terms["min_eig"],
            "proj_min_eig": proj_terms["min_eig"],
            "view_cosine_sim": view_cos_z,
            "backbone_cosine_sim": view_cos_h,
        }

    def forward(self, views: torch.Tensor) -> dict[str, Any]:
        """Forward pass delegating to :meth:`compute_loss`."""
        return self.compute_loss(views)


def _generate_multiview_batch(
    num_samples: int,
    num_views: int,
    input_dim: int,
    noise_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Generate isotropic Gaussian samples with additive Gaussian view augmentations."""
    base = torch.randn((num_samples, input_dim), generator=generator)
    noise = noise_std * torch.randn(
        (num_views, num_samples, input_dim), generator=generator
    )
    return base.unsqueeze(0) + noise


@torch.no_grad()
def _measure_representation_spectrum(
    model: LambdaJEPA,
    views: torch.Tensor,
) -> dict[str, float]:
    """Evaluate backbone and projector spectral metrics and invariance on ``views``."""
    out = model.compute_loss(views)
    h0_terms = model.sac_reg.compute_terms(out["backbone_repr"][0])
    z0_terms = model.sac_reg.compute_terms(out["proj_repr"][0])
    return {
        "inv_loss": float(out["inv_loss"].item()),
        "view_cosine_sim": float(out["view_cosine_sim"].item()),
        "backbone_cosine_sim": float(out["backbone_cosine_sim"].item()),
        "backbone_effective_rank": float(out["backbone_terms"]["effective_rank"].item()),
        "backbone_min_eig": float(out["backbone_terms"]["min_eig"].item()),
        "backbone_max_eig": float(out["backbone_terms"]["max_eig"].item()),
        "proj_effective_rank": float(out["proj_terms"]["effective_rank"].item()),
        "proj_min_eig": float(out["proj_terms"]["min_eig"].item()),
        "proj_max_eig": float(out["proj_terms"]["max_eig"].item()),
        "backbone_view_effective_rank": float(h0_terms["effective_rank"].item()),
        "backbone_view_min_eig": float(h0_terms["min_eig"].item()),
        "proj_view_effective_rank": float(z0_terms["effective_rank"].item()),
        "proj_view_min_eig": float(z0_terms["min_eig"].item()),
        "loss": float(out["loss"].item()),
    }


def compare_backbone_collapse(
    input_dim: int = 32,
    hidden_dim: int = 64,
    backbone_dim: int = 32,
    proj_dim: int = 16,
    num_views: int = 2,
    num_samples: int = 256,
    batch_size: int = 64,
    steps: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    noise_std: float = 0.2,
    lambda_mean: float = 1.0,
    lambda_cov: float = 0.5,
    gamma: float = 1.0,
    eps: float = 1e-4,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compare unregularized, projector-only, and full λ-JEPA on backbone collapse.

    All three variants start from identical network weights and train on the
    exact same sequence of synthetic multi-view mini-batches so differences in
    effective rank and minimum eigenvalue reflect only the choice of
    regularization weights ``(backbone_weight, proj_weight)``.

    Returns:
        Mapping with keys ``"unregularized"``, ``"projector_only"``, and
        ``"lambda_jepa"``, each holding held-out spectral and invariance metrics
        for both backbone ``h`` and projector ``z``.
    """
    torch.manual_seed(seed)
    base_model = LambdaJEPA(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        backbone_dim=backbone_dim,
        proj_dim=proj_dim,
        lambda_mean=lambda_mean,
        lambda_cov=lambda_cov,
        gamma=gamma,
        eps=eps,
        backbone_weight=1.0,
        proj_weight=1.0,
    )
    init_state = copy.deepcopy(base_model.state_dict())

    data_gen = torch.Generator().manual_seed(seed + 100)
    train_views = _generate_multiview_batch(
        num_samples=num_samples,
        num_views=num_views,
        input_dim=input_dim,
        noise_std=noise_std,
        generator=data_gen,
    )
    eval_views = _generate_multiview_batch(
        num_samples=num_samples,
        num_views=num_views,
        input_dim=input_dim,
        noise_std=noise_std,
        generator=data_gen,
    )

    configs = {
        "unregularized": (0.0, 0.0),
        "projector_only": (0.0, 1.0),
        "lambda_jepa": (1.0, 1.0),
    }

    results: dict[str, dict[str, float]] = {}
    for name, (bw, pw) in configs.items():
        model = LambdaJEPA(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            backbone_dim=backbone_dim,
            proj_dim=proj_dim,
            lambda_mean=lambda_mean,
            lambda_cov=lambda_cov,
            gamma=gamma,
            eps=eps,
            backbone_weight=bw,
            proj_weight=pw,
        )
        model.load_state_dict(copy.deepcopy(init_state))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        batch_gen = torch.Generator().manual_seed(seed + 200)

        model.train()
        for _ in range(steps):
            idx = torch.randint(
                0, num_samples, (batch_size,), generator=batch_gen
            )
            batch = train_views[:, idx, :]
            optimizer.zero_grad()
            loss = model.compute_loss(batch)["loss"]
            loss.backward()
            optimizer.step()

        model.eval()
        results[name] = _measure_representation_spectrum(model, eval_views)

    return results
