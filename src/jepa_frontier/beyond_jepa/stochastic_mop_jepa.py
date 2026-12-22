"""Stochastic JEPA (S-JEPA) & Mixture-of-Predictors JEPA (MoP-JEPA).

Directly addresses "The JEPA Paradox" (arXiv:2607.23531, Jul 2026): under
multimodal or stochastic transitions, a standard deterministic L2-loss JEPA
predictor is Bayes-optimal at the conditional expectation E[z_{t+1} | z_t, a_t],
which collapses onto an invalid midpoint between valid branches and offers zero
calibrated uncertainty.

Implements two complementary probabilistic JEPA solutions sharing SIGReg
anti-collapse (arXiv:2511.08544):
  1. ``StochasticJEPA`` (S-JEPA, arXiv:2611.09302, Nov 2026):
     Amortized variational posterior q_phi(u | z_t, a_t, z_{t+1}), conditional
     prior p_psi(u | z_t, a_t), reparameterized stochastic latent u in R^{d_u},
     KL-balanced free-bits regularization, and ensemble-backed stochastic
     predictor P_theta(z_t, a_t, u) yielding sharp multi-sample futures with
     calibrated aleatoric and epistemic variance decomposition.
  2. ``MixtureOfPredictorsJEPA`` (MoP-JEPA, arXiv:2607.05238, Jul 2026):
     M specialized predictor heads {P_1, ..., P_M} trained via Relaxed
     Winner-Take-All (WTA) hard assignment with EMA usage-balanced anti-starvation,
     a learned gating network g(z_t, a_t) -> pi in Delta^{M-1} trained with
     cross-entropy + marginal load-balancing regularization, and calibrated
     uncertainty from mixture dispersion, gating entropy, and head disagreement.

Benchmark environment:
  ``StochasticForkEnv`` — continuous 2D environment combining a deterministic
  approach corridor with a symmetric stochastic bifurcation gate (+delta / -delta)
  separated by a forbidden central obstacle zone around the conditional midpoint.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg, effective_rank


# ---------------------------------------------------------------------------
# 1. Stochastic Fork Environment & Evaluation Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForkEnvConfig:
    """Configuration for ``StochasticForkEnv``.

    Attributes:
        branch_delta: Symmetric vertical offset ``+/- delta`` of valid branches
            at the bifurcation gate.
        forbidden_radius: Radius around the conditional midpoint between valid
            branches defining the invalid obstacle/void zone. Must be strictly
            less than ``branch_delta``.
        process_noise: Isotropic Gaussian transition noise standard deviation.
        fork_prob: Fraction of multimodal fork transitions in ``"mixed"`` mode.
        state_dim: Physical state dimensionality (2D: ``(x, y)``).
        action_dim: Continuous action dimensionality (2D: ``(ax, ay)``).
        num_modes: Number of symmetric branches ``K`` (default 2: upper/lower).
    """

    branch_delta: float = 1.2
    forbidden_radius: float = 0.45
    process_noise: float = 0.04
    fork_prob: float = 0.6
    state_dim: int = 2
    action_dim: int = 2
    num_modes: int = 2


class ForkBatch(NamedTuple):
    """Paired transition batch from ``StochasticForkEnv``.

    Supports both attribute access (``batch.s_t``) and 5-tuple unpacking
    ``(s_t, a_t, s_next, mode_id, all_valid_modes)``.
    """

    s_t: torch.Tensor  # (B, state_dim)
    a_t: torch.Tensor  # (B, action_dim)
    s_next: torch.Tensor  # (B, state_dim)
    mode_id: torch.Tensor  # (B,) long in {0, ..., K-1}
    all_valid_modes: torch.Tensor  # (B, K, state_dim)


class StochasticForkEnv:
    """Continuous 2D stochastic branching environment exhibiting the JEPA Paradox.

    Two in-distribution regimes:
      - **Deterministic corridor** (``x_t in [-2.5, -0.5]``): smooth unimodal
        dynamics where ``all_valid_modes[:, 0] == all_valid_modes[:, 1]``.
      - **Stochastic bifurcation gate** (``x_t in [0.5, 2.5]``): symmetric
        branching to upper mode ``y_mid + delta`` or lower mode ``y_mid - delta``
        with equal probability 0.5, while the conditional mean ``(x_next, y_mid)``
        lies inside the invalid central obstacle disk of radius ``forbidden_radius``.

    Also provides an ``"ood"`` regime outside the training domain for evaluating
    calibrated OOD uncertainty detection.
    """

    def __init__(self, cfg: ForkEnvConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else ForkEnvConfig()
        if self.cfg.forbidden_radius >= self.cfg.branch_delta:
            raise ValueError(
                f"forbidden_radius ({self.cfg.forbidden_radius}) must be < "
                f"branch_delta ({self.cfg.branch_delta})"
            )
        if self.cfg.num_modes != 2:
            raise ValueError(f"StochasticForkEnv supports num_modes=2, got {self.cfg.num_modes}")

    def sample_batch(
        self,
        batch_size: int,
        regime: str = "mixed",
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> ForkBatch:
        """Sample a paired batch ``(s_t, a_t, s_{t+1}, mode_id, all_valid_modes)``.

        Args:
            batch_size: Number of transitions ``B``.
            regime: One of ``"mixed"``, ``"fork"`` (alias ``"multimodal"``),
                ``"deterministic"``, or ``"ood"``.
            generator: Optional PRNG generator for reproducibility.
            device: Target tensor device.

        Returns:
            ``ForkBatch`` with ``all_valid_modes`` of shape ``(B, K, state_dim)``.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        valid_regimes = {"mixed", "fork", "multimodal", "deterministic", "ood"}
        if regime not in valid_regimes:
            raise ValueError(f"Unknown regime {regime!r}; expected one of {sorted(valid_regimes)}")

        dev = torch.device(device)
        cfg = self.cfg

        if regime == "mixed":
            is_fork = torch.rand((batch_size,), generator=generator, device=dev) < cfg.fork_prob
        elif regime in {"fork", "multimodal"}:
            is_fork = torch.ones((batch_size,), dtype=torch.bool, device=dev)
        elif regime == "deterministic":
            is_fork = torch.zeros((batch_size,), dtype=torch.bool, device=dev)
        else:  # "ood"
            x_t = 4.5 + 2.0 * torch.rand((batch_size,), generator=generator, device=dev)
            y_t = -3.5 + 7.0 * torch.rand((batch_size,), generator=generator, device=dev)
            s_t = torch.stack([x_t, y_t], dim=-1)
            a_t = -2.0 + 4.0 * torch.rand((batch_size, 2), generator=generator, device=dev)
            x_next = x_t + 0.6 + 0.3 * a_t[:, 0]
            y_mid = 0.25 * y_t + 0.2 * a_t[:, 1]
            mode_upper = torch.stack([x_next, y_mid + cfg.branch_delta], dim=-1)
            mode_lower = torch.stack([x_next, y_mid - cfg.branch_delta], dim=-1)
            all_valid_modes = torch.stack([mode_upper, mode_lower], dim=1)
            mode_id = (torch.rand((batch_size,), generator=generator, device=dev) < 0.5).long()
            chosen = all_valid_modes[torch.arange(batch_size, device=dev), mode_id]
            noise = cfg.process_noise * torch.randn(chosen.shape, generator=generator, device=dev)
            return ForkBatch(
                s_t=s_t,
                a_t=a_t,
                s_next=chosen + noise,
                mode_id=mode_id,
                all_valid_modes=all_valid_modes,
            )

        # Sample continuous actions in [-1, 1]^2
        a_t = -1.0 + 2.0 * torch.rand((batch_size, 2), generator=generator, device=dev)

        # Deterministic corridor coordinates vs fork coordinates
        x_det = -2.5 + 2.0 * torch.rand((batch_size,), generator=generator, device=dev)
        y_det = -1.2 + 2.4 * torch.rand((batch_size,), generator=generator, device=dev)

        x_fork = 0.5 + 2.0 * torch.rand((batch_size,), generator=generator, device=dev)
        y_fork = -0.4 + 0.8 * torch.rand((batch_size,), generator=generator, device=dev)

        x_t = torch.where(is_fork, x_fork, x_det)
        y_t = torch.where(is_fork, y_fork, y_det)
        s_t = torch.stack([x_t, y_t], dim=-1)

        # Deterministic next state
        x_next = x_t + 0.6 + 0.3 * a_t[:, 0]
        y_next_det = y_t + 0.35 * a_t[:, 1]

        # Fork next modes (+delta and -delta around y_mid)
        y_mid_fork = 0.25 * y_t + 0.2 * a_t[:, 1]
        y_upper = torch.where(is_fork, y_mid_fork + cfg.branch_delta, y_next_det)
        y_lower = torch.where(is_fork, y_mid_fork - cfg.branch_delta, y_next_det)

        mode_upper = torch.stack([x_next, y_upper], dim=-1)
        mode_lower = torch.stack([x_next, y_lower], dim=-1)
        all_valid_modes = torch.stack([mode_upper, mode_lower], dim=1)  # (B, 2, 2)

        # Symmetric 50/50 branch draw on fork states; 0 on deterministic states
        raw_mode = (torch.rand((batch_size,), generator=generator, device=dev) < 0.5).long()
        mode_id = torch.where(is_fork, raw_mode, torch.zeros_like(raw_mode))

        chosen = all_valid_modes[torch.arange(batch_size, device=dev), mode_id]
        noise = cfg.process_noise * torch.randn(chosen.shape, generator=generator, device=dev)
        s_next = chosen + noise

        return ForkBatch(
            s_t=s_t,
            a_t=a_t,
            s_next=s_next,
            mode_id=mode_id,
            all_valid_modes=all_valid_modes,
        )

    @staticmethod
    def is_multimodal_mask(all_valid_modes: torch.Tensor) -> torch.Tensor:
        """Return boolean mask ``(B,)`` indicating transitions with distinct modes."""
        mode_sep = (all_valid_modes[:, 0] - all_valid_modes[:, 1]).norm(dim=-1)
        return mode_sep > 1e-4

    def in_forbidden_midpoint(
        self,
        pred_states: torch.Tensor,
        all_valid_modes: torch.Tensor,
    ) -> torch.Tensor:
        """Check whether predicted states fall inside the invalid midpoint zone.

        Args:
            pred_states: Predicted physical states of shape ``(B, S, D)`` or ``(B, D)``.
            all_valid_modes: Valid future modes of shape ``(B, K, D)``.

        Returns:
            Boolean tensor of shape ``(B, S)`` (or ``(B,)`` if 2D input) where
            ``True`` marks a prediction inside the forbidden midpoint disk on a
            multimodal state.
        """
        squeeze = pred_states.ndim == 2
        preds = pred_states.unsqueeze(1) if squeeze else pred_states
        midpoint = all_valid_modes.mean(dim=1, keepdim=True)  # (B, 1, D)
        dist_to_mid = (preds - midpoint).norm(dim=-1)  # (B, S)
        multimodal = self.is_multimodal_mask(all_valid_modes).unsqueeze(1)
        in_forbidden = multimodal & (dist_to_mid < self.cfg.forbidden_radius)
        return in_forbidden.squeeze(1) if squeeze else in_forbidden

    def evaluate_predictions(
        self,
        pred_states: torch.Tensor,
        all_valid_modes: torch.Tensor,
        coverage_threshold: float | None = None,
    ) -> dict[str, float]:
        """Compute exact multimodal prediction quality metrics in physical space.

        Args:
            pred_states: Predicted hypotheses of shape ``(B, S, D)`` or ``(B, D)``.
            all_valid_modes: Ground-truth valid modes of shape ``(B, K, D)``.
            coverage_threshold: Distance threshold below which a ground-truth mode
                counts as covered (defaults to ``cfg.forbidden_radius``).

        Returns:
            Dictionary containing:
              - ``min_mode_error``: Mean distance from each predicted sample to
                its nearest valid future mode (precision / Min-of-K error).
              - ``mode_recall_error``: Mean distance from each valid future mode
                to its nearest predicted sample (recall error).
              - ``chamfer_mode_error``: Bidirectional Chamfer distance
                ``0.5 * (min_mode_error + mode_recall_error)``.
              - ``invalid_midpoint_rate``: Fraction of predictions landing inside
                the forbidden midpoint zone on multimodal states.
              - ``mode_coverage``: Fraction of valid modes covered within
                ``coverage_threshold``.
        """
        preds = pred_states.unsqueeze(1) if pred_states.ndim == 2 else pred_states
        thresh = self.cfg.forbidden_radius if coverage_threshold is None else coverage_threshold

        # Pairwise Euclidean distances: (B, S, K)
        dists = torch.cdist(preds.float(), all_valid_modes.float(), p=2.0)

        # Precision: each predicted sample -> closest valid mode
        pred_to_mode = dists.min(dim=-1).values  # (B, S)
        min_mode_error = float(pred_to_mode.mean().item())

        # Recall: each valid mode -> closest predicted sample
        mode_to_pred = dists.min(dim=-2).values  # (B, K)
        mode_recall_error = float(mode_to_pred.mean().item())

        chamfer_mode_error = 0.5 * (min_mode_error + mode_recall_error)
        mode_coverage = float((mode_to_pred < thresh).float().mean().item())

        multimodal = self.is_multimodal_mask(all_valid_modes)
        if multimodal.any():
            in_mid = self.in_forbidden_midpoint(preds[multimodal], all_valid_modes[multimodal])
            invalid_midpoint_rate = float(in_mid.float().mean().item())
        else:
            invalid_midpoint_rate = 0.0

        return {
            "min_mode_error": min_mode_error,
            "mode_recall_error": mode_recall_error,
            "chamfer_mode_error": chamfer_mode_error,
            "invalid_midpoint_rate": invalid_midpoint_rate,
            "mode_coverage": mode_coverage,
        }


# ---------------------------------------------------------------------------
# 2. Shared Encoder, Frozen Linear State Probe & Exact AUROC
# ---------------------------------------------------------------------------


class SharedStateEncoder(nn.Module):
    """Shared MLP state encoder with linear residual skip for SIGReg JEPAs.

    Maps physical state ``s in R^{state_dim}`` to latent ``z in R^{embed_dim}``
    while keeping physical coordinates well-conditioned for linear probing.
    """

    def __init__(
        self,
        state_dim: int = 2,
        hidden_dim: int = 64,
        embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.skip = nn.Linear(state_dim, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Mild residual scaling so the skip preserves linear geometry cleanly early on
        nn.init.normal_(self.net[-1].weight, std=0.1)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.skip(s) + self.net(s)


class LinearStateProbe(nn.Module):
    """Frozen ridge-regression linear probe mapping latent embeddings -> physical states."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        r2_score: float,
        mse: float,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())  # (state_dim, embed_dim)
        self.register_buffer("bias", bias.detach().clone())  # (state_dim,)
        self.r2_score = float(r2_score)
        self.mse = float(mse)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.weight, self.bias)


def fit_linear_state_probe(
    embeddings: torch.Tensor,
    states: torch.Tensor,
    ridge: float = 1e-3,
) -> LinearStateProbe:
    """Fit a closed-form ridge linear probe ``z -> s`` and freeze it.

    Args:
        embeddings: Latent embeddings of shape ``(N, embed_dim)``.
        states: Ground-truth physical states of shape ``(N, state_dim)``.
        ridge: L2 regularization penalty on probe weights (bias unpenalized).

    Returns:
        Frozen ``LinearStateProbe`` with recorded training ``r2_score`` and ``mse``.
    """
    z = embeddings.detach().float()
    s = states.detach().float()
    z_mean = z.mean(dim=0, keepdim=True)
    s_mean = s.mean(dim=0, keepdim=True)
    zc = z - z_mean
    sc = s - s_mean

    dim = zc.shape[-1]
    gram = zc.T @ zc + ridge * torch.eye(dim, device=z.device, dtype=z.dtype)
    rhs = zc.T @ sc
    w_t = torch.linalg.solve(gram, rhs)  # (embed_dim, state_dim)
    weight = w_t.T  # (state_dim, embed_dim)
    bias = (s_mean - z_mean @ w_t).squeeze(0)  # (state_dim,)

    pred = F.linear(z, weight, bias)
    mse = float(F.mse_loss(pred, s).item())
    ss_res = (s - pred).pow(2).sum().item()
    ss_tot = (s - s_mean).pow(2).sum().item() + 1e-12
    r2 = float(1.0 - ss_res / ss_tot)
    return LinearStateProbe(weight=weight, bias=bias, r2_score=r2, mse=mse)


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact tie-aware AUROC via Mann-Whitney U pairwise concordance.

    Constant scores yield exactly ``0.5``.
    """
    s = scores.detach().float().reshape(-1)
    y = labels.detach().long().reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        raise ValueError("compute_auroc requires at least one positive and one negative sample")
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # (N_pos, N_neg)
    concordance = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float(concordance.mean().item())


# ---------------------------------------------------------------------------
# 3. Deterministic JEPA Baseline (Demonstrates the JEPA Paradox)
# ---------------------------------------------------------------------------


class DeterministicJEPABaseline(nn.Module):
    """Standard deterministic JEPA (shared encoder + L2 predictor + SIGReg).

    Under multimodal branching, L2 latent prediction collapses onto the
    conditional mean E[z_{t+1} | z_t, a_t], mapping directly into the forbidden
    midpoint zone in physical coordinates (The JEPA Paradox, arXiv:2607.23531).
    """

    def __init__(
        self,
        state_dim: int = 2,
        action_dim: int = 2,
        embed_dim: int = 16,
        hidden_dim: int = 48,
        sigreg_weight: float = 0.15,
        num_slices: int = 32,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.sigreg_weight = float(sigreg_weight)

        self.encoder = SharedStateEncoder(state_dim, hidden_dim, embed_dim)
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.sigreg = SIGReg(num_slices=num_slices, scale_by_n=False)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def predict(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return self.predictor(torch.cat([z_t, a_t], dim=-1))

    def compute_loss(
        self,
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        s_next: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        z_t = self.encode(s_t)
        z_next = self.encode(s_next)
        z_pred = self.predict(z_t, a_t)

        pred_loss = F.mse_loss(z_pred, z_next.detach())
        sigreg_loss = self.sigreg(torch.cat([z_t, z_next], dim=0), generator=generator)
        loss = pred_loss + self.sigreg_weight * sigreg_loss
        return {
            "loss": loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "z_t": z_t,
            "z_next": z_next,
            "z_pred": z_pred,
        }

    def sample_futures(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        num_samples: int = 8,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return deterministic point prediction repeated across ``num_samples``."""
        del generator
        z_pred = self.predict(z_t, a_t)
        samples = z_pred.unsqueeze(1).expand(-1, num_samples, -1).clone()
        zeros = torch.zeros(z_t.shape[0], device=z_t.device, dtype=z_t.dtype)
        return {
            "samples": samples,
            "mean": z_pred,
            "aleatoric_var": zeros,
            "epistemic_var": zeros.clone(),
            "uncertainty": zeros.clone(),
        }

    def uncertainty(self, z_t: torch.Tensor, a_t: torch.Tensor) -> dict[str, torch.Tensor]:
        zeros = torch.zeros(z_t.shape[0], device=z_t.device, dtype=z_t.dtype)
        return {
            "aleatoric_var": zeros,
            "epistemic_var": zeros.clone(),
            "uncertainty": zeros.clone(),
        }


# ---------------------------------------------------------------------------
# 4. Stochastic JEPA (S-JEPA, arXiv:2611.09302)
# ---------------------------------------------------------------------------


class StochasticJEPA(nn.Module):
    """Stochastic Joint-Embedding Predictive Architecture (S-JEPA, arXiv:2611.09302).

    Resolves the JEPA Paradox via a conditional latent variable ``u in R^{d_u}``:
      - Shared encoder ``E(x)`` with ``SIGReg`` anti-collapse.
      - Amortized posterior ``q_phi(u | z_t, a_t, z_{t+1})``.
      - Conditional prior ``p_psi(u | z_t, a_t)``.
      - KL-balanced beta-KL divergence with per-dimension free-bits to avoid
        posterior collapse while filling the prior support cleanly.
      - Stochastic predictor ``P_theta(z_t, a_t, u)`` implemented with a
        lightweight ``num_ensemble`` head ensemble so ``sample_futures`` yields
        both sharp multimodal samples and Law-of-Total-Variance aleatoric /
        epistemic uncertainty decomposition.
    """

    def __init__(
        self,
        state_dim: int = 2,
        action_dim: int = 2,
        embed_dim: int = 16,
        hidden_dim: int = 48,
        latent_dim: int = 4,
        num_ensemble: int = 2,
        sigreg_weight: float = 0.15,
        kl_weight: float = 0.08,
        free_bits: float = 0.02,
        kl_balance: float = 0.8,
        num_slices: int = 32,
        logvar_min: float = -4.0,
        logvar_max: float = 1.5,
    ) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if num_ensemble < 1:
            raise ValueError(f"num_ensemble must be >= 1, got {num_ensemble}")
        if not 0.0 <= kl_balance <= 1.0:
            raise ValueError(f"kl_balance must be in [0, 1], got {kl_balance}")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.num_ensemble = num_ensemble
        self.sigreg_weight = float(sigreg_weight)
        self.kl_weight = float(kl_weight)
        self.free_bits = float(free_bits)
        self.kl_balance = float(kl_balance)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)

        self.encoder = SharedStateEncoder(state_dim, hidden_dim, embed_dim)
        self.sigreg = SIGReg(num_slices=num_slices, scale_by_n=False)

        # Amortized posterior q_phi(u | z_t, a_t, z_{t+1})
        self.posterior_net = nn.Sequential(
            nn.Linear(2 * embed_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )

        # Conditional prior p_psi(u | z_t, a_t)
        self.prior_net = nn.Sequential(
            nn.Linear(embed_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )

        # Stochastic predictor ensemble {P_theta^{(e)}(z_t, a_t, u)}
        self.predictors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim + action_dim + latent_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for _ in range(num_ensemble)
            ]
        )

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def _split_gaussian(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = raw.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, min=self.logvar_min, max=self.logvar_max)
        return mu, logvar

    def posterior_params(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_next: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(mu_q, logvar_q)`` of ``q_phi(u | z_t, a_t, z_{t+1})``."""
        raw = self.posterior_net(torch.cat([z_t, a_t, z_next], dim=-1))
        return self._split_gaussian(raw)

    def prior_params(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(mu_p, logvar_p)`` of ``p_psi(u | z_t, a_t)``."""
        raw = self.prior_net(torch.cat([z_t, a_t], dim=-1))
        return self._split_gaussian(raw)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
        return mu + std * eps

    @staticmethod
    def kl_divergence(
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
    ) -> torch.Tensor:
        """Exact per-element Gaussian KL(q || p) of shape ``(B, latent_dim)``."""
        var_q = torch.exp(logvar_q)
        var_p = torch.exp(logvar_p)
        return 0.5 * (
            (logvar_p - logvar_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0
        )

    def predict(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        u: torch.Tensor,
        head_idx: int | None = None,
    ) -> torch.Tensor:
        """Predict next latent embedding ``z_hat_{t+1}`` given ``(z_t, a_t, u)``."""
        inp = torch.cat([z_t, a_t, u], dim=-1)
        if head_idx is not None:
            return self.predictors[head_idx](inp)
        preds = torch.stack([head(inp) for head in self.predictors], dim=0)  # (E, ..., D)
        return preds.mean(dim=0)

    def compute_loss(
        self,
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        s_next: torch.Tensor,
        beta: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute S-JEPA ELBO + SIGReg loss with KL balancing and free-bits.

        Args:
            s_t: Current physical states ``(B, state_dim)``.
            a_t: Actions ``(B, action_dim)``.
            s_next: Next physical states ``(B, state_dim)``.
            beta: Optional override for KL weight (supports KL annealing schedules).
            generator: Optional PRNG generator.

        Returns:
            Dictionary with ``loss``, ``pred_loss``, ``kl_loss``, ``kl_raw``,
            ``sigreg_loss``, ``z_t``, ``z_next``, ``z_pred``, and distribution params.
        """
        z_t = self.encode(s_t)
        z_next = self.encode(s_next)
        z_next_target = z_next.detach()

        mu_q, logvar_q = self.posterior_params(z_t, a_t, z_next_target)
        mu_p, logvar_p = self.prior_params(z_t, a_t)

        # Draw per-ensemble posterior samples so heads preserve epistemic diversity
        pred_losses = []
        head_preds = []
        for head in self.predictors:
            u_e = self.reparameterize(mu_q, logvar_q, generator=generator)
            z_hat_e = head(torch.cat([z_t, a_t, u_e], dim=-1))
            pred_losses.append(F.mse_loss(z_hat_e, z_next_target))
            head_preds.append(z_hat_e)
        pred_loss = torch.stack(pred_losses).mean()
        z_pred = torch.stack(head_preds, dim=0).mean(dim=0)

        # KL-balanced divergence with per-dim free-bits (prevents posterior collapse
        # while pulling q to cover the support of p so prior samples stay sharp)
        kl_prior_side = self.kl_divergence(mu_q.detach(), logvar_q.detach(), mu_p, logvar_p)
        kl_post_side = self.kl_divergence(mu_q, logvar_q, mu_p.detach(), logvar_p.detach())

        kl_prior_fb = torch.clamp(kl_prior_side, min=self.free_bits).sum(dim=-1).mean()
        kl_post_fb = torch.clamp(kl_post_side, min=self.free_bits).sum(dim=-1).mean()
        kl_loss = self.kl_balance * kl_prior_fb + (1.0 - self.kl_balance) * kl_post_fb

        kl_raw = self.kl_divergence(mu_q, logvar_q, mu_p, logvar_p).sum(dim=-1).mean()

        sigreg_loss = self.sigreg(torch.cat([z_t, z_next], dim=0), generator=generator)
        kl_coeff = self.kl_weight if beta is None else float(beta)
        loss = pred_loss + kl_coeff * kl_loss + self.sigreg_weight * sigreg_loss

        return {
            "loss": loss,
            "pred_loss": pred_loss,
            "kl_loss": kl_loss,
            "kl_raw": kl_raw,
            "sigreg_loss": sigreg_loss,
            "z_t": z_t,
            "z_next": z_next,
            "z_pred": z_pred,
            "mu_q": mu_q,
            "logvar_q": logvar_q,
            "mu_p": mu_p,
            "logvar_p": logvar_p,
        }

    def sample_futures(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        num_samples: int = 8,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample diverse future latents from the conditional prior ``p_psi(u | z_t, a_t)``.

        Returns:
            Dictionary containing:
              - ``samples``: ``(B, num_samples, embed_dim)`` predicted futures.
              - ``mean``: ``(B, embed_dim)`` sample mean.
              - ``aleatoric_var``: ``(B,)`` variance across stochastic draws ``u``.
              - ``epistemic_var``: ``(B,)`` ensemble disagreement across predictor heads.
              - ``uncertainty``: ``(B,)`` total predictive variance
                (``aleatoric_var + epistemic_var``).
        """
        batch_size = z_t.shape[0]
        mu_p, logvar_p = self.prior_params(z_t, a_t)  # (B, d_u)

        mu_exp = mu_p.unsqueeze(1).expand(batch_size, num_samples, self.latent_dim)
        logvar_exp = logvar_p.unsqueeze(1).expand(batch_size, num_samples, self.latent_dim)
        u = self.reparameterize(mu_exp, logvar_exp, generator=generator)  # (B, S, d_u)

        z_exp = z_t.unsqueeze(1).expand(batch_size, num_samples, self.embed_dim)
        a_exp = a_t.unsqueeze(1).expand(batch_size, num_samples, self.action_dim)
        inp = torch.cat([z_exp, a_exp, u], dim=-1)  # (B, S, D+A+d_u)

        # (E, B, S, D)
        all_heads = torch.stack([head(inp) for head in self.predictors], dim=0)
        # Ensemble-averaged samples per stochastic draw u_s: (B, S, D)
        samples = all_heads.mean(dim=0)

        # Law of Total Variance decomposition:
        # Aleatoric = Var_s(E_e[z_{e,s}]), Epistemic = E_s[Var_e(z_{e,s})]
        aleatoric_var = samples.var(dim=1, unbiased=False).sum(dim=-1)  # (B,)
        if self.num_ensemble > 1:
            epistemic_var = all_heads.var(dim=0, unbiased=False).sum(dim=-1).mean(dim=1)  # (B,)
        else:
            epistemic_var = torch.zeros_like(aleatoric_var)

        uncertainty = aleatoric_var + epistemic_var
        return {
            "samples": samples,
            "mean": samples.mean(dim=1),
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "uncertainty": uncertainty,
        }

    def uncertainty(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        num_samples: int = 16,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.sample_futures(z_t, a_t, num_samples=num_samples, generator=generator)
        return {
            "aleatoric_var": out["aleatoric_var"],
            "epistemic_var": out["epistemic_var"],
            "uncertainty": out["uncertainty"],
        }


# ---------------------------------------------------------------------------
# 5. Mixture-of-Predictors JEPA (MoP-JEPA, arXiv:2607.05238)
# ---------------------------------------------------------------------------


class MixtureOfPredictorsJEPA(nn.Module):
    """Mixture-of-Predictors JEPA (MoP-JEPA, arXiv:2607.05238).

    Maintains ``M`` specialized predictor heads ``{P_1, ..., P_M}`` plus a learned
    gating network ``g(z_t, a_t) -> pi in Delta^{M-1}``:
      - **Relaxed Winner-Take-All (WTA)** hard assignment routes each transition
        primarily to its best-matching head ``m* = argmin_m ||P_m(z_t, a_t) - z_{t+1}||^2``
        (weight ``1 - wta_epsilon``) with small ``wta_epsilon`` soft weight across
        non-winning heads + EMA usage-balanced anti-starvation bias to guarantee
        zero dead heads.
      - Gating network trained with cross-entropy against ``m*`` plus marginal
        load-balancing regularization ``KL(mean_b pi_b || Uniform(M))``.
      - Exposes ``predict_modes(z_t, a_t) -> (preds (B, M, D), probs (B, M))``
        and calibrated uncertainty via mixture dispersion, gating entropy, and
        head disagreement.
    """

    def __init__(
        self,
        state_dim: int = 2,
        action_dim: int = 2,
        embed_dim: int = 16,
        hidden_dim: int = 48,
        num_predictors: int = 4,
        sigreg_weight: float = 0.15,
        wta_epsilon: float = 0.02,
        gate_weight: float = 0.15,
        balance_weight: float = 0.12,
        usage_balance_coeff: float = 0.07,
        usage_ema_decay: float = 0.9,
        num_slices: int = 32,
    ) -> None:
        super().__init__()
        if num_predictors < 2:
            raise ValueError(f"num_predictors must be >= 2, got {num_predictors}")
        if not 0.0 <= wta_epsilon < 1.0:
            raise ValueError(f"wta_epsilon must be in [0, 1), got {wta_epsilon}")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.num_predictors = num_predictors
        self.sigreg_weight = float(sigreg_weight)
        self.wta_epsilon = float(wta_epsilon)
        self.gate_weight = float(gate_weight)
        self.balance_weight = float(balance_weight)
        self.usage_balance_coeff = float(usage_balance_coeff)
        self.usage_ema_decay = float(usage_ema_decay)

        self.encoder = SharedStateEncoder(state_dim, hidden_dim, embed_dim)
        self.sigreg = SIGReg(num_slices=num_slices, scale_by_n=False)

        self.predictors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim + action_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for _ in range(num_predictors)
            ]
        )

        self.gate = nn.Sequential(
            nn.Linear(embed_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_predictors),
        )

        # Running EMA of head win frequencies for dead-head-free WTA routing
        self.register_buffer(
            "ema_usage",
            torch.full((num_predictors,), 1.0 / num_predictors),
        )

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def _predict_with_logits(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([z_t, a_t], dim=-1)
        preds = torch.stack([head(inp) for head in self.predictors], dim=1)  # (B, M, D)
        gate_logits = self.gate(inp)  # (B, M)
        probs = F.softmax(gate_logits, dim=-1)  # (B, M)
        return preds, probs, gate_logits

    def predict_modes(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict all ``M`` latent hypotheses and their gating probabilities.

        Returns:
            Tuple ``(preds, probs)`` where ``preds`` has shape ``(B, M, D)``
            and ``probs`` lies on the simplex ``Delta^{M-1}`` with shape ``(B, M)``.
        """
        preds, probs, _ = self._predict_with_logits(z_t, a_t)
        return preds, probs

    def compute_loss(
        self,
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        s_next: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Relaxed-WTA + gating CE + load-balancing + SIGReg loss."""
        z_t = self.encode(s_t)
        z_next = self.encode(s_next)
        z_next_target = z_next.detach()

        preds, probs, gate_logits = self._predict_with_logits(z_t, a_t)  # (B, M, D), (B, M)
        per_head_mse = (preds - z_next_target.unsqueeze(1)).pow(2).mean(dim=-1)  # (B, M)

        # Hard-assigned winner m* with gentle EMA usage-balancing penalty to prevent
        # initialization winner-take-all starvation (vanishes as usage approaches 1/M)
        with torch.no_grad():
            target_usage = 1.0 / self.num_predictors
            usage_bias = self.usage_balance_coeff * (self.ema_usage - target_usage)
            routing_cost = per_head_mse + usage_bias.unsqueeze(0)
            winner_idx = routing_cost.argmin(dim=-1)  # (B,)

            batch_usage = (
                F.one_hot(winner_idx, num_classes=self.num_predictors).float().mean(dim=0)
            )
            if self.training:
                self.ema_usage.mul_(self.usage_ema_decay).add_(
                    batch_usage, alpha=1.0 - self.usage_ema_decay
                )

            # Relaxed-WTA weights: (1 - eps) on winner, eps / (M - 1) on non-winners
            non_winner_w = self.wta_epsilon / (self.num_predictors - 1)
            wta_weights = torch.full_like(per_head_mse, non_winner_w)
            wta_weights.scatter_(1, winner_idx.unsqueeze(1), 1.0 - self.wta_epsilon)

        pred_loss = (wta_weights * per_head_mse).sum(dim=-1).mean()
        gate_loss = F.cross_entropy(gate_logits, winner_idx)

        # Marginal load-balancing regularization: KL(mean_b pi_b || Uniform(M))
        mean_probs = probs.mean(dim=0).clamp_min(1e-8)
        balance_loss = (
            mean_probs * (torch.log(mean_probs) + math.log(self.num_predictors))
        ).sum()

        sigreg_loss = self.sigreg(torch.cat([z_t, z_next], dim=0), generator=generator)

        loss = (
            pred_loss
            + self.gate_weight * gate_loss
            + self.balance_weight * balance_loss
            + self.sigreg_weight * sigreg_loss
        )

        return {
            "loss": loss,
            "pred_loss": pred_loss,
            "gate_loss": gate_loss,
            "balance_loss": balance_loss,
            "sigreg_loss": sigreg_loss,
            "winner_idx": winner_idx,
            "head_usage": batch_usage,
            "preds": preds,
            "probs": probs,
            "z_t": z_t,
            "z_next": z_next,
        }

    def uncertainty(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute calibrated multimodal & OOD uncertainty from mixture statistics.

        Returns:
            Dictionary with:
              - ``mixture_dispersion``: ``sum_m pi_m ||P_m - mu_mix||^2`` (aleatoric
                multimodality — near 0 on deterministic states, high at forks).
              - ``gating_entropy``: ``H(pi)`` in nats.
              - ``head_disagreement``: unweighted variance across all ``M`` heads
                (epistemic disagreement — spikes on OOD states).
              - ``uncertainty``: combined calibrated score.
        """
        preds, probs = self.predict_modes(z_t, a_t)  # (B, M, D), (B, M)
        mix_mean = (probs.unsqueeze(-1) * preds).sum(dim=1)  # (B, D)
        sq_dev = (preds - mix_mean.unsqueeze(1)).pow(2).sum(dim=-1)  # (B, M)
        mixture_dispersion = (probs * sq_dev).sum(dim=-1)  # (B,)

        gating_entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)  # (B,)

        unweighted_mean = preds.mean(dim=1, keepdim=True)  # (B, 1, D)
        head_disagreement = (preds - unweighted_mean).pow(2).sum(dim=-1).mean(dim=-1)  # (B,)

        uncertainty = mixture_dispersion + 0.25 * gating_entropy + 0.15 * head_disagreement
        return {
            "mixture_dispersion": mixture_dispersion,
            "gating_entropy": gating_entropy,
            "head_disagreement": head_disagreement,
            "uncertainty": uncertainty,
        }

    def sample_futures(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        num_samples: int = 8,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``num_samples`` future hypotheses from the categorical mixture ``pi``."""
        preds, probs = self.predict_modes(z_t, a_t)  # (B, M, D), (B, M)
        idx = torch.multinomial(
            probs.clamp_min(1e-8),
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )  # (B, S)
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        samples = torch.gather(preds, dim=1, index=gather_idx)  # (B, S, D)
        unc = self.uncertainty(z_t, a_t)
        return {
            "samples": samples,
            "mean": (probs.unsqueeze(-1) * preds).sum(dim=1),
            "preds": preds,
            "probs": probs,
            **unc,
        }


# ---------------------------------------------------------------------------
# 6. End-to-End JEPA Paradox Benchmark (Physical State Coordinates)
# ---------------------------------------------------------------------------


def _train_model(
    model: nn.Module,
    env: StochasticForkEnv,
    *,
    num_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    kl_warmup_steps: int = 50,
) -> float:
    """Train a JEPA model on ``StochasticForkEnv`` and return final total loss."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps, eta_min=lr * 0.1
    )
    gen = torch.Generator().manual_seed(seed)
    final_loss = 0.0

    for step in range(num_steps):
        batch = env.sample_batch(batch_size, regime="mixed", generator=gen)
        optimizer.zero_grad(set_to_none=True)

        if isinstance(model, StochasticJEPA):
            ramp = min(1.0, (step + 1) / max(1, kl_warmup_steps))
            beta = model.kl_weight * ramp
            out = model.compute_loss(
                batch.s_t, batch.a_t, batch.s_next, beta=beta, generator=gen
            )
        else:
            out = model.compute_loss(
                batch.s_t, batch.a_t, batch.s_next, generator=gen
            )

        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(out["loss"].item())

    model.eval()
    return final_loss


@torch.no_grad()
def _evaluate_model_physical(
    model: nn.Module,
    env: StochasticForkEnv,
    probe_batch: ForkBatch,
    fork_eval: ForkBatch,
    det_eval: ForkBatch,
    ood_eval: ForkBatch,
    *,
    num_samples: int,
    eval_seed: int,
) -> dict[str, Any]:
    """Fit a frozen linear state probe and evaluate physical-space metrics."""
    model.eval()
    gen = torch.Generator().manual_seed(eval_seed)

    # Fit frozen linear probe on both current and next states across regimes
    probe_states = torch.cat([probe_batch.s_t, probe_batch.s_next], dim=0)
    probe_z = model.encode(probe_states)
    probe = fit_linear_state_probe(probe_z, probe_states, ridge=1e-3)
    eff_rank = effective_rank(probe_z)

    # Multimodal fork predictions mapped back to physical 2D state space
    z_fork = model.encode(fork_eval.s_t)
    fut_fork = model.sample_futures(
        z_fork, fork_eval.a_t, num_samples=num_samples, generator=gen
    )
    pred_states_fork = probe(fut_fork["samples"])  # (B, S, 2)
    fork_metrics = env.evaluate_predictions(pred_states_fork, fork_eval.all_valid_modes)

    # Uncertainty / OOD separation: deterministic single-mode (0) vs multimodal + OOD (1)
    z_det = model.encode(det_eval.s_t)
    z_ood = model.encode(ood_eval.s_t)

    if isinstance(model, StochasticJEPA):
        u_det = model.uncertainty(z_det, det_eval.a_t, num_samples=num_samples, generator=gen)[
            "uncertainty"
        ]
        u_fork = fut_fork["uncertainty"]
        u_ood = model.uncertainty(z_ood, ood_eval.a_t, num_samples=num_samples, generator=gen)[
            "uncertainty"
        ]
    else:
        u_det = model.uncertainty(z_det, det_eval.a_t)["uncertainty"]
        u_fork = model.uncertainty(z_fork, fork_eval.a_t)["uncertainty"]
        u_ood = model.uncertainty(z_ood, ood_eval.a_t)["uncertainty"]

    pos_scores = torch.cat([u_fork, u_ood], dim=0)
    all_scores = torch.cat([u_det, pos_scores], dim=0)
    all_labels = torch.cat(
        [
            torch.zeros(u_det.shape[0], dtype=torch.long),
            torch.ones(pos_scores.shape[0], dtype=torch.long),
        ],
        dim=0,
    )
    ood_uncertainty_auroc = compute_auroc(all_scores, all_labels)
    multimodal_auroc = compute_auroc(
        torch.cat([u_det, u_fork], dim=0),
        torch.cat(
            [
                torch.zeros(u_det.shape[0], dtype=torch.long),
                torch.ones(u_fork.shape[0], dtype=torch.long),
            ]
        ),
    )
    pure_ood_auroc = compute_auroc(
        torch.cat([u_det, u_ood], dim=0),
        torch.cat(
            [
                torch.zeros(u_det.shape[0], dtype=torch.long),
                torch.ones(u_ood.shape[0], dtype=torch.long),
            ]
        ),
    )

    result: dict[str, Any] = {
        **fork_metrics,
        "ood_uncertainty_auroc": ood_uncertainty_auroc,
        "multimodal_auroc": multimodal_auroc,
        "pure_ood_auroc": pure_ood_auroc,
        "probe_r2": probe.r2_score,
        "probe_mse": probe.mse,
        "effective_rank": eff_rank,
        "mean_det_uncertainty": float(u_det.mean().item()),
        "mean_fork_uncertainty": float(u_fork.mean().item()),
        "mean_ood_uncertainty": float(u_ood.mean().item()),
    }

    if isinstance(model, MixtureOfPredictorsJEPA):
        _, probs_mixed = model.predict_modes(
            model.encode(probe_batch.s_t), probe_batch.a_t
        )
        head_usage = probs_mixed.mean(dim=0)
        usage_entropy = float(
            -(head_usage * torch.log(head_usage.clamp_min(1e-8))).sum().item()
        )
        result["head_usage"] = [round(float(x), 4) for x in head_usage.tolist()]
        result["active_heads"] = int((head_usage > 0.05).sum().item())
        result["head_usage_entropy"] = usage_entropy

    return result


def benchmark_multimodal_jepa_paradox(
    seed: int = 42,
    num_steps: int = 220,
    batch_size: int = 96,
    num_samples: int = 16,
) -> dict[str, Any]:
    """Train & compare Deterministic JEPA, S-JEPA, and MoP-JEPA on ``StochasticForkEnv``.

    All three models are trained on identical data distributions and evaluated in
    physical 2D state coordinates via a frozen ridge-regression ``LinearStateProbe``.

    Args:
        seed: Master random seed for deterministic reproduction.
        num_steps: Training optimization steps per model.
        batch_size: Minibatch size.
        num_samples: Number of sampled future hypotheses at evaluation time.

    Returns:
        Dictionary keyed by ``"deterministic_jepa"``, ``"stochastic_jepa"``,
        ``"mop_jepa"``, and ``"config"`` containing exact physical-coordinate
        metrics and wall-clock runtime.
    """
    t0 = time.perf_counter()
    env = StochasticForkEnv()

    # Construct all models with deterministic weight initialization
    torch.manual_seed(seed)
    det_model = DeterministicJEPABaseline(
        state_dim=2, action_dim=2, embed_dim=16, hidden_dim=48, sigreg_weight=0.15
    )

    torch.manual_seed(seed + 100)
    sjepa_model = StochasticJEPA(
        state_dim=2,
        action_dim=2,
        embed_dim=16,
        hidden_dim=48,
        latent_dim=4,
        num_ensemble=2,
        sigreg_weight=0.15,
        kl_weight=0.08,
        free_bits=0.02,
        kl_balance=0.8,
    )

    torch.manual_seed(seed + 200)
    mop_model = MixtureOfPredictorsJEPA(
        state_dim=2,
        action_dim=2,
        embed_dim=16,
        hidden_dim=48,
        num_predictors=4,
        sigreg_weight=0.15,
        wta_epsilon=0.02,
        gate_weight=0.15,
        balance_weight=0.12,
        usage_balance_coeff=0.07,
    )

    # Train all three models on the exact same transition sequence
    det_loss = _train_model(
        det_model, env, num_steps=num_steps, batch_size=batch_size, lr=5e-3, seed=seed + 1
    )
    sjepa_loss = _train_model(
        sjepa_model,
        env,
        num_steps=num_steps,
        batch_size=batch_size,
        lr=5e-3,
        seed=seed + 1,
        kl_warmup_steps=45,
    )
    mop_loss = _train_model(
        mop_model, env, num_steps=num_steps, batch_size=batch_size, lr=5e-3, seed=seed + 1
    )

    # Shared held-out evaluation sets
    eval_gen = torch.Generator().manual_seed(seed + 999)
    probe_batch = env.sample_batch(1024, regime="mixed", generator=eval_gen)
    fork_eval = env.sample_batch(384, regime="fork", generator=eval_gen)
    det_eval = env.sample_batch(256, regime="deterministic", generator=eval_gen)
    ood_eval = env.sample_batch(128, regime="ood", generator=eval_gen)

    det_metrics = _evaluate_model_physical(
        det_model,
        env,
        probe_batch,
        fork_eval,
        det_eval,
        ood_eval,
        num_samples=num_samples,
        eval_seed=seed + 1001,
    )
    det_metrics["final_loss"] = det_loss

    sjepa_metrics = _evaluate_model_physical(
        sjepa_model,
        env,
        probe_batch,
        fork_eval,
        det_eval,
        ood_eval,
        num_samples=num_samples,
        eval_seed=seed + 1002,
    )
    sjepa_metrics["final_loss"] = sjepa_loss

    mop_metrics = _evaluate_model_physical(
        mop_model,
        env,
        probe_batch,
        fork_eval,
        det_eval,
        ood_eval,
        num_samples=num_samples,
        eval_seed=seed + 1003,
    )
    mop_metrics["final_loss"] = mop_loss

    wall_time = time.perf_counter() - t0
    return {
        "deterministic_jepa": det_metrics,
        "stochastic_jepa": sjepa_metrics,
        "mop_jepa": mop_metrics,
        "config": {
            "seed": seed,
            "num_steps": num_steps,
            "batch_size": batch_size,
            "num_samples": num_samples,
            "branch_delta": env.cfg.branch_delta,
            "forbidden_radius": env.cfg.forbidden_radius,
            "wall_time_sec": round(wall_time, 3),
        },
    }


__all__ = [
    "ForkEnvConfig",
    "ForkBatch",
    "StochasticForkEnv",
    "SharedStateEncoder",
    "LinearStateProbe",
    "fit_linear_state_probe",
    "compute_auroc",
    "DeterministicJEPABaseline",
    "StochasticJEPA",
    "MixtureOfPredictorsJEPA",
    "benchmark_multimodal_jepa_paradox",
]

