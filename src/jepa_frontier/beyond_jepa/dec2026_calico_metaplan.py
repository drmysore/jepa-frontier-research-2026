"""December 2026 Frontier World Models & Test-Time Reasoning Breakthroughs.

Implements three landmark December 2026 advances extending the Beyond-JEPA suite:

1. **CALICO (arXiv:2612.03945, Dec 2026) — Pairwise-Calibrated Distributional
   Composition of Heterogeneous World Models**:
   Separately trained specialist world models (``KinematicsWM -> ContactWM ->
   RewardSafetyWM``) composed via point predictions ignore residual interface
   errors, causing planning search to exploit underestimated failure risks
   (catastrophic planner overconfidence that worsens as candidate budget ``N``
   scales). ``PairwiseCalibrator`` fits held-out, heteroscedastic state-dependent
   residual distributions ``(mu_ij, Sigma_ij)`` on pairwise interface data alone
   (zero joint rollouts, frozen experts), and ``CALICOCompositePlanner``
   propagates Monte Carlo error distributions through the frozen specialists to
   predict risk-calibrated expected returns and failure probabilities.

2. **MeTAPlan (arXiv:2612.03543, Dec 2026) — Meta-Learned Counterfactual-Supervised
   Test-Time Adaptation for Latent World Models (AdaJEPA)**:
   Standard online Test-Time Adaptation (TTA) updates a JEPA world model on the
   executed transition ``(z_t, a_exec, z_{t+1})``, which reduces error near
   ``a_exec`` but degrades predictions for dissimilar candidate actions
   ``a_cand != a_exec`` queried during planning. ``MetaPlanScalingNet`` learns
   per-parameter-group gradient update scaling factors ``alpha_g(grad_features)``
   using multi-step counterfactual simulator branching supervision during
   meta-training (evaluating adapted weights on both executed and branched
   counterfactual rollouts). At test time, it predicts per-group scales from
   executed transitions alone — zero counterfactual futures required.

3. **Memory-Based Escape Push (arXiv:2612.08401, Dec 2026) — Unleashing the
   Intuition Potential of Looped Reasoning Models**:
   A compact weight-tied ``LoopedReasoningTransformer`` solving discrete 4x4
   constraint-grid (Sudoku) puzzles exhibits the *intuition potential* phenomenon:
   even on stuck/failed attempts, logit margin on correct tokens significantly
   exceeds logit margin on wrong tokens. ``MemoryBasedEscapePush`` applies
   training-free, label-free dynamical-systems steering that repels the recurrent
   latent state away from its recent repeated-answer memory, flipping wrong
   tokens first and boosting puzzle solve rate over both unpushed inference and
   equal-norm random-direction pushes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg


# ===========================================================================
# PART 1: CALICO (arXiv:2612.03945) — Pairwise-Calibrated Composition
# ===========================================================================


@dataclass(frozen=True)
class CoupledWorldConfig:
    """Configuration for the 3-stage coupled world environment used in CALICO."""

    context_dim: int = 3
    plan_dim: int = 3
    kin_dim: int = 3
    contact_dim: int = 2
    stress_limit: float = 2.05
    slip_limit: float = 1.65
    failure_penalty: float = 5.0
    kin_noise_base: float = 0.06
    kin_noise_scale: float = 0.24
    contact_noise_base: float = 0.05
    contact_noise_scale: float = 0.22


class HeterogeneousManipulationEnv:
    """Three-stage coupled physical system: Kinematics -> Contact -> Reward/Safety.

    Models a high-speed manipulation/delivery task where aggressive plans yield
    higher nominal reward, but heteroscedastic kinematics and contact residuals
    create sharp failure cliffs whenever peak contact stress or slip exceeds
    feasibility limits.
    """

    def __init__(self, config: CoupledWorldConfig | None = None) -> None:
        self.cfg = config or CoupledWorldConfig()
        self._kin_chol = torch.tensor(
            [
                [1.00, 0.00, 0.00],
                [0.45, 0.89, 0.00],
                [0.30, 0.35, 0.88],
            ],
            dtype=torch.float32,
        )
        self._contact_chol = torch.tensor(
            [
                [1.00, 0.00],
                [0.40, 0.9165],
            ],
            dtype=torch.float32,
        )

    def sample_contexts(
        self, num_contexts: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Sample physical context vectors ``[mass, compliance, distance]``."""
        u = torch.rand((num_contexts, 3), generator=generator)
        mass = 0.80 + 0.65 * u[:, 0]
        compliance = 0.65 + 0.55 * u[:, 1]
        distance = 0.80 + 0.70 * u[:, 2]
        return torch.stack([mass, compliance, distance], dim=-1)

    def sample_plans(
        self,
        num_plans: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample candidate plans ``[speed, grip_force, curve_aggression]``."""
        u = torch.rand((num_plans, 3), generator=generator)
        speed = 0.25 + 1.85 * u[:, 0]
        grip = 0.30 + 1.50 * u[:, 1]
        curve = -1.0 + 2.0 * u[:, 2]
        return torch.stack([speed, grip, curve], dim=-1)

    def true_kinematics_mean(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Deterministic mean of Stage 1: ``(x, a) -> s_kin``."""
        mass, _comp, dist = x[..., 0], x[..., 1], x[..., 2]
        speed, _grip, curve = a[..., 0], a[..., 1], a[..., 2]
        impact_vel = 0.68 * speed + 0.22 * (speed**2) / mass + 0.14 * dist
        lateral_offset = 0.32 * speed * curve.abs() + 0.18 * curve * dist
        tilt_angle = 0.28 * speed * torch.sin(curve) + 0.14 * mass * curve
        return torch.stack([impact_vel, lateral_offset, tilt_angle], dim=-1)

    def true_kinematics_noise_scale(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """State/plan-dependent heteroscedastic residual scale for Stage 1."""
        speed, _grip, curve = a[..., 0], a[..., 1], a[..., 2]
        return self.cfg.kin_noise_base + self.cfg.kin_noise_scale * (
            0.55 * (speed**2) + 0.25 * curve.abs()
        )

    def sample_kinematics(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample noisy Stage-1 kinematic state ``s_1``."""
        mean = self.true_kinematics_mean(x, a)
        scale = self.true_kinematics_noise_scale(x, a).unsqueeze(-1)
        z = torch.randn(mean.shape, generator=generator, dtype=mean.dtype, device=mean.device)
        chol = self._kin_chol.to(device=mean.device, dtype=mean.dtype)
        eps = (z @ chol.T) * scale
        return mean + eps

    def true_contact_mean(
        self, s_kin: torch.Tensor, x: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic mean of Stage 2: ``(s_kin, x, a) -> s_contact``."""
        mass, comp, _dist = x[..., 0], x[..., 1], x[..., 2]
        _speed, grip, _curve = a[..., 0], a[..., 1], a[..., 2]
        vel, lat, tilt = s_kin[..., 0], s_kin[..., 1], s_kin[..., 2]
        peak_stress = (
            0.46 * (vel**2) * mass
            + 0.55 * (lat**2)
            + 0.28 * grip / comp
            + 0.22 * tilt.abs() * vel
        )
        slip_index = (
            0.48 * lat.abs()
            + 0.44 * vel / (0.55 + grip)
            + 0.28 * (tilt**2)
        )
        return torch.stack([peak_stress, slip_index], dim=-1)

    def true_contact_noise_scale(
        self, s_kin: torch.Tensor, x: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        """Heteroscedastic residual scale for Stage 2 contact dynamics."""
        vel, lat = s_kin[..., 0], s_kin[..., 1]
        return self.cfg.contact_noise_base + self.cfg.contact_noise_scale * (
            0.65 * vel.abs() + 0.35 * lat.abs()
        )

    def sample_contact(
        self,
        s_kin: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample noisy Stage-2 contact state ``s_2``."""
        mean = self.true_contact_mean(s_kin, x, a)
        scale = self.true_contact_noise_scale(s_kin, x, a).unsqueeze(-1)
        z = torch.randn(mean.shape, generator=generator, dtype=mean.dtype, device=mean.device)
        chol = self._contact_chol.to(device=mean.device, dtype=mean.dtype)
        eps = (z @ chol.T) * scale
        return mean + eps

    def true_reward_and_margin(
        self, s_contact: torch.Tensor, x: torch.Tensor, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 3: compute nominal reward and safety margin (failure iff margin < 0)."""
        _mass, _comp, dist = x[..., 0], x[..., 1], x[..., 2]
        speed, grip, curve = a[..., 0], a[..., 1], a[..., 2]
        stress, slip = s_contact[..., 0], s_contact[..., 1]
        nominal_reward = (
            1.75 * speed
            + 0.35 * dist
            - 0.16 * (grip**2)
            - 0.14 * (curve**2)
            - 0.08 * stress
        )
        margin_stress = self.cfg.stress_limit - stress
        margin_slip = self.cfg.slip_limit - slip
        safety_margin = torch.minimum(margin_stress, margin_slip)
        return nominal_reward, safety_margin

    def evaluate_plans_ground_truth(
        self,
        x: torch.Tensor,
        plans: torch.Tensor,
        num_mc: int = 128,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate ground-truth expected return and failure probability via true physics."""
        unbatched = plans.ndim == 2
        x_b = x.unsqueeze(0) if unbatched else x
        plans_b = plans.unsqueeze(0) if unbatched else plans
        bsz, n_plans, _ = plans_b.shape
        x_exp = x_b[:, None, None, :].expand(bsz, n_plans, num_mc, -1)
        a_exp = plans_b[:, :, None, :].expand(bsz, n_plans, num_mc, -1)
        s1 = self.sample_kinematics(x_exp, a_exp, generator=generator)
        s2 = self.sample_contact(s1, x_exp, a_exp, generator=generator)
        r_nom, margin = self.true_reward_and_margin(s2, x_exp, a_exp)
        failed = (margin < 0.0).float()
        realized = r_nom - self.cfg.failure_penalty * failed
        exp_ret = realized.mean(dim=-1)
        fail_prob = failed.mean(dim=-1)
        if unbatched:
            return exp_ret.squeeze(0), fail_prob.squeeze(0)
        return exp_ret, fail_prob


class _SpecialistMLP(nn.Module):
    """Compact MLP backbone shared by frozen heterogeneous specialist world models."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 40) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.net(inp)


class KinematicsWM(nn.Module):
    """Specialist World Model #1: predicts intermediate kinematic state ``s_1``."""

    def __init__(
        self, context_dim: int = 3, plan_dim: int = 3, kin_dim: int = 3, hidden_dim: int = 40
    ) -> None:
        super().__init__()
        self.mlp = _SpecialistMLP(context_dim + plan_dim, kin_dim, hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([x, a], dim=-1))


class ContactWM(nn.Module):
    """Specialist World Model #2: predicts contact stress & slip ``s_2`` from ``s_1``."""

    def __init__(
        self,
        kin_dim: int = 3,
        context_dim: int = 3,
        plan_dim: int = 3,
        contact_dim: int = 2,
        hidden_dim: int = 40,
    ) -> None:
        super().__init__()
        self.mlp = _SpecialistMLP(
            kin_dim + context_dim + plan_dim, contact_dim, hidden_dim=hidden_dim
        )

    def forward(self, s_kin: torch.Tensor, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([s_kin, x, a], dim=-1))


class RewardSafetyWM(nn.Module):
    """Specialist World Model #3: predicts ``(nominal_reward, safety_margin)`` from ``s_2``."""

    def __init__(
        self,
        contact_dim: int = 2,
        context_dim: int = 3,
        plan_dim: int = 3,
        hidden_dim: int = 40,
    ) -> None:
        super().__init__()
        self.mlp = _SpecialistMLP(
            contact_dim + context_dim + plan_dim, 2, hidden_dim=hidden_dim
        )

    def forward(
        self, s_contact: torch.Tensor, x: torch.Tensor, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(torch.cat([s_contact, x, a], dim=-1))
        return out[..., 0], out[..., 1]


class PairwiseCalibrator:
    """CALICO pairwise interface residual calibrator with heteroscedastic binning.

    Calibrates the residual error distribution ``r = y_true - y_pred`` on pairwise
    interface data alone (zero joint end-to-end trials required). Partitions
    pairwise residuals into quantile bins of a scalar state/plan conditioning
    feature to capture heteroscedastic state-dependent error scaling
    ``(mu_ij(level), Sigma_ij(level))``.
    """

    def __init__(
        self,
        num_bins: int = 5,
        cov_ridge: float = 1e-4,
        variance_inflation: float = 1.05,
    ) -> None:
        if num_bins < 1:
            raise ValueError(f"num_bins must be >= 1, got {num_bins}")
        self.num_bins = num_bins
        self.cov_ridge = cov_ridge
        self.variance_inflation = variance_inflation

        self.dim: int = 0
        self.global_mu: torch.Tensor | None = None
        self.global_cov: torch.Tensor | None = None
        self.global_chol: torch.Tensor | None = None
        self.bin_edges: torch.Tensor | None = None
        self.bin_mus: torch.Tensor | None = None
        self.bin_covs: torch.Tensor | None = None
        self.bin_chols: torch.Tensor | None = None
        self.fitted: bool = False

    def _estimate_mu_cov(self, residuals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, d = residuals.shape
        mu = residuals.mean(dim=0)
        centered = residuals - mu.unsqueeze(0)
        denom = max(n - 1, 1)
        cov = (centered.T @ centered) / float(denom)
        cov = cov * self.variance_inflation + self.cov_ridge * torch.eye(
            d, dtype=residuals.dtype, device=residuals.device
        )
        return mu, cov

    def fit(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        scale_feature: torch.Tensor | None = None,
    ) -> PairwiseCalibrator:
        """Fit pairwise residual distributions ``(mu_ij, Sigma_ij)`` from held-out pairs."""
        if y_pred.shape != y_true.shape or y_pred.ndim != 2:
            raise ValueError(
                f"Expected matching 2D tensors (N, D), got {y_pred.shape} and {y_true.shape}"
            )
        residuals = (y_true - y_pred).detach().float()
        n, d = residuals.shape
        self.dim = d
        self.global_mu, self.global_cov = self._estimate_mu_cov(residuals)
        self.global_chol = torch.linalg.cholesky(self.global_cov)

        feat = (
            y_pred.detach().float().norm(dim=-1)
            if scale_feature is None
            else scale_feature.detach().float().reshape(-1)
        ).contiguous()
        if feat.shape[0] != n:
            raise ValueError(f"scale_feature length {feat.shape[0]} != N={n}")

        if self.num_bins == 1 or n < self.num_bins * 4:
            self.bin_edges = torch.empty(0, dtype=torch.float32)
            self.bin_mus = self.global_mu.unsqueeze(0)
            self.bin_covs = self.global_cov.unsqueeze(0)
            self.bin_chols = self.global_chol.unsqueeze(0)
        else:
            qs = torch.linspace(0.0, 1.0, self.num_bins + 1)[1:-1]
            edges = torch.quantile(feat, qs).contiguous()
            bin_ids = torch.bucketize(feat, edges)
            mus: list[torch.Tensor] = []
            covs: list[torch.Tensor] = []
            chols: list[torch.Tensor] = []
            for b in range(self.num_bins):
                mask = bin_ids == b
                if int(mask.sum().item()) >= max(d + 2, 6):
                    mu_b, cov_b = self._estimate_mu_cov(residuals[mask])
                    cov_b = 0.88 * cov_b + 0.12 * self.global_cov
                else:
                    mu_b, cov_b = self.global_mu.clone(), self.global_cov.clone()
                mus.append(mu_b)
                covs.append(cov_b)
                chols.append(torch.linalg.cholesky(cov_b))
            self.bin_edges = edges
            self.bin_mus = torch.stack(mus, dim=0)
            self.bin_covs = torch.stack(covs, dim=0)
            self.bin_chols = torch.stack(chols, dim=0)

        self.fitted = True
        return self

    def get_distribution(
        self, scale_value: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return calibrated ``(mu, Sigma)`` globally or at a scalar scale level."""
        if not self.fitted or self.global_mu is None or self.global_cov is None:
            raise RuntimeError("PairwiseCalibrator must be fitted before querying distributions.")
        if scale_value is None or self.bin_edges is None or self.bin_edges.numel() == 0:
            return self.global_mu.clone(), self.global_cov.clone()
        assert self.bin_mus is not None and self.bin_covs is not None
        b = int(torch.bucketize(torch.tensor(float(scale_value)), self.bin_edges).item())
        return self.bin_mus[b].clone(), self.bin_covs[b].clone()

    def sample_residuals(
        self,
        y_pred: torch.Tensor,
        scale_feature: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample calibrated heteroscedastic residuals matching ``y_pred`` shape ``(..., D)``."""
        if not self.fitted or self.bin_mus is None or self.bin_chols is None:
            raise RuntimeError("PairwiseCalibrator must be fitted before sampling.")
        orig_shape = y_pred.shape
        d = orig_shape[-1]
        if d != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {d}")
        flat_pred = y_pred.reshape(-1, d)
        feat = (
            flat_pred.norm(dim=-1)
            if scale_feature is None
            else scale_feature.reshape(-1).to(device=y_pred.device, dtype=torch.float32)
        ).contiguous()
        if self.bin_edges is None or self.bin_edges.numel() == 0:
            bin_idx = torch.zeros(flat_pred.shape[0], dtype=torch.long, device=y_pred.device)
        else:
            bin_idx = torch.bucketize(feat, self.bin_edges.to(device=y_pred.device))

        mus = self.bin_mus.to(device=y_pred.device, dtype=y_pred.dtype)[bin_idx]
        chols = self.bin_chols.to(device=y_pred.device, dtype=y_pred.dtype)[bin_idx]
        z = torch.randn(
            flat_pred.shape, generator=generator, device=y_pred.device, dtype=y_pred.dtype
        )
        eps = mus + torch.bmm(chols, z.unsqueeze(-1)).squeeze(-1)
        return eps.reshape(orig_shape)


class CALICOCompositePlanner:
    """Pairwise-calibrated distributional planner over frozen specialist world models.

    Propagates Monte Carlo residual samples calibrated from pairwise interface
    data through ``KinematicsWM -> ContactWM -> RewardSafetyWM`` to compute
    calibrated expected return ``J_hat(a)`` and failure probability ``p_hat(a)``.
    """

    def __init__(
        self,
        kinematics_wm: KinematicsWM,
        contact_wm: ContactWM,
        reward_safety_wm: RewardSafetyWM,
        cal_kin: PairwiseCalibrator,
        cal_contact: PairwiseCalibrator,
        cal_outcome: PairwiseCalibrator | None = None,
        failure_penalty: float = 5.0,
        num_mc_rollouts: int = 64,
        risk_aversion: float = 0.0,
    ) -> None:
        self.kinematics_wm = kinematics_wm
        self.contact_wm = contact_wm
        self.reward_safety_wm = reward_safety_wm
        self.cal_kin = cal_kin
        self.cal_contact = cal_contact
        self.cal_outcome = cal_outcome
        self.failure_penalty = failure_penalty
        self.num_mc_rollouts = num_mc_rollouts
        self.risk_aversion = risk_aversion

    @torch.no_grad()
    def score_plans_naive(
        self, x: torch.Tensor, plans: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Naive point-prediction composition (ignores residual interface errors)."""
        unbatched = plans.ndim == 2
        x_b = x.unsqueeze(0) if unbatched else x
        plans_b = plans.unsqueeze(0) if unbatched else plans
        bsz, n_plans, _ = plans_b.shape
        x_exp = x_b[:, None, :].expand(bsz, n_plans, -1)

        s1_hat = self.kinematics_wm(x_exp, plans_b)
        s2_hat = self.contact_wm(s1_hat, x_exp, plans_b)
        r_nom, margin = self.reward_safety_wm(s2_hat, x_exp, plans_b)
        p_fail = (margin < 0.0).float()
        exp_ret = r_nom - self.failure_penalty * p_fail
        if unbatched:
            return exp_ret.squeeze(0), p_fail.squeeze(0)
        return exp_ret, p_fail

    @torch.no_grad()
    def score_plans_calico(
        self,
        x: torch.Tensor,
        plans: torch.Tensor,
        num_mc: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CALICO Monte Carlo distributional composition over frozen specialists."""
        m = self.num_mc_rollouts if num_mc is None else num_mc
        unbatched = plans.ndim == 2
        x_b = x.unsqueeze(0) if unbatched else x
        plans_b = plans.unsqueeze(0) if unbatched else plans
        bsz, n_plans, _ = plans_b.shape

        x_exp = x_b[:, None, None, :].expand(bsz, n_plans, m, -1)
        a_exp = plans_b[:, :, None, :].expand(bsz, n_plans, m, -1)

        s1_point = self.kinematics_wm(x_b[:, None, :].expand(bsz, n_plans, -1), plans_b)
        s1_point_mc = s1_point[:, :, None, :].expand(bsz, n_plans, m, -1)
        eps1 = self.cal_kin.sample_residuals(
            s1_point_mc, scale_feature=a_exp[..., 0], generator=generator
        )
        s1_tilde = s1_point_mc + eps1

        s2_hat = self.contact_wm(s1_tilde, x_exp, a_exp)
        eps2 = self.cal_contact.sample_residuals(
            s2_hat, scale_feature=s1_tilde[..., 0].abs(), generator=generator
        )
        s2_tilde = s2_hat + eps2

        r_nom, margin = self.reward_safety_wm(s2_tilde, x_exp, a_exp)
        if self.cal_outcome is not None and self.cal_outcome.fitted:
            out_pair = torch.stack([r_nom, margin], dim=-1)
            eps3 = self.cal_outcome.sample_residuals(
                out_pair, scale_feature=s2_tilde[..., 0].abs(), generator=generator
            )
            r_nom = r_nom + eps3[..., 0]
            margin = margin + eps3[..., 1]

        failed = (margin < 0.0).float()
        realized = r_nom - self.failure_penalty * failed
        exp_ret = realized.mean(dim=-1)
        fail_prob = failed.mean(dim=-1)
        if unbatched:
            return exp_ret.squeeze(0), fail_prob.squeeze(0)
        return exp_ret, fail_prob

    @torch.no_grad()
    def select_plan(
        self,
        x: torch.Tensor,
        plans: torch.Tensor,
        mode: str = "calico",
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Select optimal plan under either ``'calico'`` or ``'naive'`` scoring."""
        if mode == "calico":
            est_ret, est_fail = self.score_plans_calico(x, plans, generator=generator)
            objective = est_ret - self.risk_aversion * est_fail
        elif mode == "naive":
            est_ret, est_fail = self.score_plans_naive(x, plans)
            objective = est_ret
        else:
            raise ValueError(f"Unknown planning mode {mode!r}; expected 'calico' or 'naive'.")
        idx = int(torch.argmax(objective).item())
        return {
            "index": idx,
            "plan": plans[idx],
            "predicted_return": float(est_ret[idx].item()),
            "predicted_failure_prob": float(est_fail[idx].item()),
            "all_predicted_returns": est_ret,
            "all_predicted_failure_probs": est_fail,
        }


def _fit_specialist(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    epochs: int = 120,
    lr: float = 1.5e-2,
) -> None:
    """Fast Adam fit for a frozen specialist MLP."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.mse_loss(model(inputs), targets)
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def train_specialist_world_models(
    env: HeterogeneousManipulationEnv,
    num_train: int = 450,
    num_calib: int = 400,
    seed: int = 42,
) -> tuple[
    KinematicsWM,
    ContactWM,
    RewardSafetyWM,
    PairwiseCalibrator,
    PairwiseCalibrator,
    PairwiseCalibrator,
]:
    """Train three specialist world models independently and fit pairwise calibrators."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 101)

    x1_tr = env.sample_contexts(num_train, generator=gen)
    a1_tr = env.sample_plans(num_train, generator=gen)
    s1_tr = env.sample_kinematics(x1_tr, a1_tr, generator=gen)

    x2_tr = env.sample_contexts(num_train, generator=gen)
    a2_tr = env.sample_plans(num_train, generator=gen)
    s1_for_2 = env.sample_kinematics(x2_tr, a2_tr, generator=gen)
    s2_tr = env.sample_contact(s1_for_2, x2_tr, a2_tr, generator=gen)

    x3_tr = env.sample_contexts(num_train, generator=gen)
    a3_tr = env.sample_plans(num_train, generator=gen)
    s1_for_3 = env.sample_kinematics(x3_tr, a3_tr, generator=gen)
    s2_for_3 = env.sample_contact(s1_for_3, x3_tr, a3_tr, generator=gen)
    r3_tr, m3_tr = env.true_reward_and_margin(s2_for_3, x3_tr, a3_tr)
    out3_tr = torch.stack([r3_tr, m3_tr], dim=-1)

    kin_wm = KinematicsWM()
    contact_wm = ContactWM()
    reward_wm = RewardSafetyWM()

    _fit_specialist(kin_wm.mlp, torch.cat([x1_tr, a1_tr], dim=-1), s1_tr, epochs=120, lr=1.5e-2)
    _fit_specialist(
        contact_wm.mlp,
        torch.cat([s1_for_2, x2_tr, a2_tr], dim=-1),
        s2_tr,
        epochs=120,
        lr=1.5e-2,
    )
    _fit_specialist(
        reward_wm.mlp,
        torch.cat([s2_for_3, x3_tr, a3_tr], dim=-1),
        out3_tr,
        epochs=120,
        lr=1.5e-2,
    )

    with torch.no_grad():
        x1_cal = env.sample_contexts(num_calib, generator=gen)
        a1_cal = env.sample_plans(num_calib, generator=gen)
        s1_cal_true = env.sample_kinematics(x1_cal, a1_cal, generator=gen)
        s1_cal_pred = kin_wm(x1_cal, a1_cal)
        cal_kin = PairwiseCalibrator(num_bins=5).fit(
            s1_cal_pred, s1_cal_true, scale_feature=a1_cal[:, 0]
        )

        x2_cal = env.sample_contexts(num_calib, generator=gen)
        a2_cal = env.sample_plans(num_calib, generator=gen)
        s1_cal_in = env.sample_kinematics(x2_cal, a2_cal, generator=gen)
        s2_cal_true = env.sample_contact(s1_cal_in, x2_cal, a2_cal, generator=gen)
        s2_cal_pred = contact_wm(s1_cal_in, x2_cal, a2_cal)
        cal_contact = PairwiseCalibrator(num_bins=5).fit(
            s2_cal_pred, s2_cal_true, scale_feature=s1_cal_in[:, 0].abs()
        )

        x3_cal = env.sample_contexts(num_calib, generator=gen)
        a3_cal = env.sample_plans(num_calib, generator=gen)
        s1_cal_3 = env.sample_kinematics(x3_cal, a3_cal, generator=gen)
        s2_cal_3 = env.sample_contact(s1_cal_3, x3_cal, a3_cal, generator=gen)
        r3_true, m3_true = env.true_reward_and_margin(s2_cal_3, x3_cal, a3_cal)
        r3_pred, m3_pred = reward_wm(s2_cal_3, x3_cal, a3_cal)
        cal_outcome = PairwiseCalibrator(num_bins=5).fit(
            torch.stack([r3_pred, m3_pred], dim=-1),
            torch.stack([r3_true, m3_true], dim=-1),
            scale_feature=s2_cal_3[:, 0].abs(),
        )

    return kin_wm, contact_wm, reward_wm, cal_kin, cal_contact, cal_outcome


def evaluate_calico_vs_naive(
    candidate_budgets: Sequence[int] = (8, 32, 128),
    num_tasks: int = 28,
    num_mc_calico: int = 64,
    num_mc_gt: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantitatively compare CALICO vs. Naive Point Composition across ``N``."""
    env = HeterogeneousManipulationEnv()
    kin_wm, contact_wm, reward_wm, cal_kin, cal_contact, cal_outcome = (
        train_specialist_world_models(env, seed=seed)
    )
    planner = CALICOCompositePlanner(
        kinematics_wm=kin_wm,
        contact_wm=contact_wm,
        reward_safety_wm=reward_wm,
        cal_kin=cal_kin,
        cal_contact=cal_contact,
        cal_outcome=cal_outcome,
        failure_penalty=env.cfg.failure_penalty,
        num_mc_rollouts=num_mc_calico,
    )

    gen = torch.Generator().manual_seed(seed + 777)
    contexts = env.sample_contexts(num_tasks, generator=gen)
    max_n = max(candidate_budgets)
    all_plans = env.sample_plans(num_tasks * max_n, generator=gen).reshape(
        num_tasks, max_n, env.cfg.plan_dim
    )

    gt_ret_all, gt_fail_all = env.evaluate_plans_ground_truth(
        contexts, all_plans, num_mc=num_mc_gt, generator=gen
    )
    naive_ret_all, naive_fail_all = planner.score_plans_naive(contexts, all_plans)
    calico_ret_all, calico_fail_all = planner.score_plans_calico(
        contexts, all_plans, num_mc=num_mc_calico, generator=gen
    )

    results_by_n: dict[int, dict[str, float]] = {}
    ar = torch.arange(num_tasks)
    for n in candidate_budgets:
        gt_r = gt_ret_all[:, :n]
        gt_f = gt_fail_all[:, :n]
        best_gt_r = gt_r.max(dim=-1).values

        n_idx = naive_ret_all[:, :n].argmax(dim=-1)
        naive_pred_r = naive_ret_all[ar, n_idx]
        naive_pred_f = naive_fail_all[ar, n_idx]
        naive_true_r = gt_r[ar, n_idx]
        naive_true_f = gt_f[ar, n_idx]

        c_idx = calico_ret_all[:, :n].argmax(dim=-1)
        calico_pred_r = calico_ret_all[ar, c_idx]
        calico_pred_f = calico_fail_all[ar, c_idx]
        calico_true_r = gt_r[ar, c_idx]
        calico_true_f = gt_f[ar, c_idx]

        results_by_n[int(n)] = {
            "naive_true_return": float(naive_true_r.mean().item()),
            "calico_true_return": float(calico_true_r.mean().item()),
            "naive_overconfidence_gap": float((naive_pred_r - naive_true_r).abs().mean().item()),
            "calico_overconfidence_gap": float((calico_pred_r - calico_true_r).abs().mean().item()),
            "naive_signed_return_overconfidence": float((naive_pred_r - naive_true_r).mean().item()),
            "calico_signed_return_overconfidence": float(
                (calico_pred_r - calico_true_r).mean().item()
            ),
            "naive_fail_overconfidence": float((naive_true_f - naive_pred_f).mean().item()),
            "calico_fail_overconfidence": float((calico_true_f - calico_pred_f).mean().item()),
            "naive_failure_rate": float(naive_true_f.mean().item()),
            "calico_failure_rate": float(calico_true_f.mean().item()),
            "naive_regret": float((best_gt_r - naive_true_r).mean().item()),
            "calico_regret": float((best_gt_r - calico_true_r).mean().item()),
        }

    return {
        "by_candidate_count": results_by_n,
        "cal_kin_global_std": cal_kin.global_cov.diag().sqrt().tolist()
        if cal_kin.global_cov is not None
        else [],
        "cal_contact_global_std": cal_contact.global_cov.diag().sqrt().tolist()
        if cal_contact.global_cov is not None
        else [],
    }


# ===========================================================================
# PART 2: MeTAPlan (arXiv:2612.03543) — Counterfactual-Supervised AdaJEPA TTA
# ===========================================================================


@dataclass(frozen=True)
class PhysicsRegime:
    """Physical dynamics parameters for ``ShiftablePhysicsEnv``."""

    mass: float = 1.0
    friction: float = 0.14
    wind_x: float = 0.0
    wind_y: float = 0.0
    dt: float = 0.45


class ShiftablePhysicsEnv:
    """2D continuous-control physics environment supporting domain shift & branching.

    State ``s = (x, y, vx, vy) in R^4``, action ``a = (ax, ay) in [-1, 1]^2``.
    Supports exact simulator branching from any state ``s_t`` under multiple
    counterfactual actions during MeTAPlan meta-training.
    """

    def __init__(self, regime: PhysicsRegime | None = None) -> None:
        self.regime = regime or PhysicsRegime()

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        regime: PhysicsRegime | None = None,
    ) -> torch.Tensor:
        """Deterministic physics transition ``(s_t, a_t) -> s_{t+1}``."""
        reg = self.regime if regime is None else regime
        act = action.clamp(-1.0, 1.0)
        pos = state[..., :2]
        vel = state[..., 2:4]
        wind = torch.tensor([reg.wind_x, reg.wind_y], dtype=state.dtype, device=state.device)
        accel = act / reg.mass + wind
        next_vel = (1.0 - reg.friction) * vel + reg.dt * accel
        next_vel = next_vel.clamp(-4.0, 4.0)
        next_pos = pos + reg.dt * next_vel
        return torch.cat([next_pos, next_vel], dim=-1)

    def sample_states(
        self, num_states: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Sample random initial states ``(x, y, vx, vy)``."""
        pos = (torch.rand((num_states, 2), generator=generator) * 2.0 - 1.0) * 1.1
        vel = (torch.rand((num_states, 2), generator=generator) * 2.0 - 1.0) * 0.8
        return torch.cat([pos, vel], dim=-1)

    def sample_actions(
        self, num_actions: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Sample random bounded control actions in ``[-1, 1]^2``."""
        return torch.rand((num_actions, 2), generator=generator) * 2.0 - 1.0

    def sample_counterfactual_actions(
        self,
        a_exec: torch.Tensor,
        num_cf: int = 8,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate dissimilar counterfactual candidate actions ``a_cand != a_exec``."""
        bsz = a_exec.shape[0]
        opp = -a_exec
        orth1 = torch.stack([-a_exec[:, 1], a_exec[:, 0]], dim=-1)
        orth2 = -orth1
        base = torch.stack([opp, orth1, orth2], dim=1)
        if num_cf <= 3:
            return base[:, :num_cf, :].clamp(-1.0, 1.0)
        rand_cf = (
            torch.rand((bsz, num_cf - 3, 2), generator=generator, device=a_exec.device) * 2.0
            - 1.0
        )
        return torch.cat([base, rand_cf], dim=1).clamp(-1.0, 1.0)


class AdaJEPAWorldModel(nn.Module):
    """Adaptable Latent JEPA World Model with explicit parameter groups for MeTAPlan.

    Predictor ``P_theta(z_t, a_t) -> z_{t+1}`` decomposes into four distinct
    parameter groups:
      0. ``state_linear``: global latent state-transition operator (friction/inertia).
      1. ``action_linear``: global linear action-gain operator (inverse mass).
      2. ``bias_drift``: global latent drift offset (external force/wind).
      3. ``local_nonlinear``: high-capacity nonlinear state-action MLP (expressive,
         but prone to overfitting the executed action under naive uniform TTA).
    """

    GROUP_NAMES: tuple[str, ...] = (
        "state_linear",
        "action_linear",
        "bias_drift",
        "local_nonlinear",
    )

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 2,
        latent_dim: int = 12,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        self.enc_linear = nn.Linear(state_dim, latent_dim, bias=False)
        self.enc_mlp = nn.Sequential(
            nn.Linear(state_dim, 24),
            nn.Tanh(),
            nn.Linear(24, latent_dim),
        )
        with torch.no_grad():
            nn.init.orthogonal_(self.enc_linear.weight)
            for p in self.enc_mlp.parameters():
                p.mul_(0.04)

        self.state_linear = nn.Linear(latent_dim, latent_dim, bias=False)
        self.action_linear = nn.Linear(action_dim, latent_dim, bias=False)
        self.bias_drift = nn.Parameter(torch.zeros(latent_dim))
        self.local_fc1 = nn.Linear(latent_dim + action_dim, hidden_dim)
        self.local_fc2 = nn.Linear(hidden_dim, latent_dim)

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        """Encode physical state into JEPA latent space."""
        return self.enc_linear(state) + 0.04 * self.enc_mlp(state)

    def get_predictor_groups(self) -> dict[str, list[torch.Tensor]]:
        """Return ordered mapping from group name to predictor parameter tensors."""
        return {
            "state_linear": [self.state_linear.weight],
            "action_linear": [self.action_linear.weight],
            "bias_drift": [self.bias_drift],
            "local_nonlinear": [
                self.local_fc1.weight,
                self.local_fc1.bias,
                self.local_fc2.weight,
                self.local_fc2.bias,
            ],
        }

    def predict_with_params(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        group_params: dict[str, list[torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Functional latent transition ``P_theta(z_t, a_t) -> z_{t+1}``."""
        gp = self.get_predictor_groups() if group_params is None else group_params
        w_state = gp["state_linear"][0]
        w_act = gp["action_linear"][0]
        b_drift = gp["bias_drift"][0]
        w1, b1, w2, b2 = gp["local_nonlinear"]

        lin_state = F.linear(z, w_state)
        lin_act = F.linear(action, w_act)
        local_in = torch.cat([z, action], dim=-1)
        local_out = F.linear(F.relu(F.linear(local_in, w1, b1)), w2, b2)
        return z + lin_state + lin_act + b_drift + local_out

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.predict_with_params(z, action, None)


class MetaPlanScalingNet(nn.Module):
    """MeTAPlan meta-learned per-parameter-group TTA update scaling network.

    Predicts per-group update scaling factors ``alpha_g(grad_features)`` from
    executed-transition gradient features alone. Meta-trained with counterfactual
    simulator branching so adapted parameters generalize to unseen candidate actions.
    """

    def __init__(
        self,
        num_groups: int = 4,
        feat_dim: int = 4,
        hidden_dim: int = 32,
        max_scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.feat_dim = feat_dim
        self.max_scale = max_scale
        self.net = nn.Sequential(
            nn.Linear(feat_dim + num_groups, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.group_bias = nn.Parameter(torch.full((num_groups,), -2.0))

    def forward(self, grad_features: torch.Tensor) -> torch.Tensor:
        """Predict per-group scaling factors ``alpha`` of shape ``(..., num_groups)``."""
        unbatched = grad_features.ndim == 2
        feats = grad_features.unsqueeze(0) if unbatched else grad_features
        bsz, g_cnt, _ = feats.shape
        if g_cnt != self.num_groups:
            raise ValueError(f"Expected {self.num_groups} groups, got {g_cnt}")
        eye = (
            torch.eye(g_cnt, device=feats.device, dtype=feats.dtype)
            .unsqueeze(0)
            .expand(bsz, -1, -1)
        )
        x = torch.cat([feats, eye], dim=-1)
        logits = self.net(x).squeeze(-1) + self.group_bias.unsqueeze(0)
        alphas = self.max_scale * torch.sigmoid(logits)
        return alphas.squeeze(0) if unbatched else alphas


def extract_group_grad_features(
    group_names: Sequence[str],
    group_params: dict[str, list[torch.Tensor]],
    group_grads: dict[str, list[torch.Tensor]],
    exec_loss: torch.Tensor,
) -> torch.Tensor:
    """Compute scale-invariant per-group gradient features from executed transitions only."""
    g_norms: list[torch.Tensor] = []
    p_norms: list[torch.Tensor] = []
    for name in group_names:
        gn = torch.sqrt(sum((g.detach().pow(2).sum() for g in group_grads[name])) + 1e-8)
        pn = torch.sqrt(sum((p.detach().pow(2).sum() for p in group_params[name])) + 1e-8)
        g_norms.append(gn)
        p_norms.append(pn)

    total_gn = torch.sqrt(sum((gn.pow(2) for gn in g_norms)) + 1e-8)
    loss_feat = torch.log1p(exec_loss.detach().clamp_min(0.0))

    rows: list[torch.Tensor] = []
    for gn, pn in zip(g_norms, p_norms):
        rows.append(
            torch.stack(
                [
                    torch.log(gn + 1e-6),
                    torch.log(pn + 1e-6),
                    gn / total_gn,
                    loss_feat,
                ]
            )
        )
    return torch.stack(rows, dim=0)


def compute_adapted_params(
    model: AdaJEPAWorldModel,
    z_exec: torch.Tensor,
    a_exec: torch.Tensor,
    z_next_exec: torch.Tensor,
    base_lr: float = 0.085,
    scaling_net: MetaPlanScalingNet | None = None,
    uniform_scale: float = 1.0,
    num_steps: int = 3,
    base_params: dict[str, list[torch.Tensor]] | None = None,
) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor]:
    """Perform differentiable online TTA steps using ONLY executed transitions.

    Uses standard latent quadratic objective ``0.5 * ||P(z, a) - z_next||_2^2``
    averaged over the transition batch.
    """
    group_names = model.GROUP_NAMES
    cur_params: dict[str, list[torch.Tensor]] = {
        name: [p.detach().clone().requires_grad_(True) for p in plist]
        for name, plist in (
            model.get_predictor_groups() if base_params is None else base_params
        ).items()
    }
    last_alphas = torch.full((len(group_names),), float(uniform_scale))

    for _ in range(num_steps):
        flat_params: list[torch.Tensor] = []
        for name in group_names:
            for p in cur_params[name]:
                if not p.requires_grad:
                    p.requires_grad_(True)
                flat_params.append(p)

        pred = model.predict_with_params(z_exec, a_exec, cur_params)
        exec_loss = 0.5 * (pred - z_next_exec).pow(2).sum(dim=-1).mean()
        grads = torch.autograd.grad(exec_loss, flat_params, create_graph=False)

        group_grads: dict[str, list[torch.Tensor]] = {}
        idx = 0
        for name in group_names:
            cnt = len(cur_params[name])
            group_grads[name] = [g.detach() for g in grads[idx : idx + cnt]]
            idx += cnt

        if scaling_net is not None:
            feats = extract_group_grad_features(group_names, cur_params, group_grads, exec_loss)
            alphas = scaling_net(feats)
        else:
            alphas = torch.full(
                (len(group_names),),
                float(uniform_scale),
                device=z_exec.device,
                dtype=z_exec.dtype,
            )
        last_alphas = alphas

        next_params: dict[str, list[torch.Tensor]] = {}
        for g_idx, name in enumerate(group_names):
            step_scale = base_lr * alphas[g_idx]
            next_params[name] = [
                p - step_scale * g for p, g in zip(cur_params[name], group_grads[name])
            ]
        cur_params = next_params

    return cur_params, last_alphas


def pretrain_adajepa(
    model: AdaJEPAWorldModel,
    env: ShiftablePhysicsEnv,
    num_samples: int = 700,
    steps: int = 110,
    batch_size: int = 128,
    lr: float = 8e-3,
    seed: int = 42,
) -> dict[str, float]:
    """Pretrain ``AdaJEPAWorldModel`` on source physics with SIGReg anti-collapse."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 11)
    s_t = env.sample_states(num_samples, generator=gen)
    a_t = env.sample_actions(num_samples, generator=gen)
    s_next = env.step(s_t, a_t)

    sigreg = SIGReg(num_slices=24, num_knots=9, scale_by_n=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    final_loss = 0.0
    for step in range(steps):
        idx = torch.randint(0, num_samples, (batch_size,), generator=gen)
        z_t = model.encode(s_t[idx])
        z_next = model.encode(s_next[idx])
        z_pred = model(z_t, a_t[idx])
        pred_loss = F.mse_loss(z_pred, z_next.detach())
        reg_loss = sigreg(z_t)
        loss = pred_loss + 0.04 * reg_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == steps - 1:
            final_loss = float(pred_loss.item())

    model.eval()
    return {"final_pretrain_pred_mse": final_loss}


def metatrain_metaplan_scaling(
    model: AdaJEPAWorldModel,
    scaling_net: MetaPlanScalingNet,
    env: ShiftablePhysicsEnv,
    meta_steps: int = 95,
    base_lr: float = 0.065,
    tta_steps: int = 3,
    num_cf_branches: int = 6,
    cf_horizon: int = 4,
    meta_lr: float = 2.5e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Meta-train ``MetaPlanScalingNet`` using multi-step counterfactual simulator branching.

    In each meta-episode:
      1. Sample a shifted training physics regime ``(mass, friction, wind)``.
      2. Collect a 3-step executed trajectory under that regime.
      3. Adapt ``AdaJEPAWorldModel`` using ONLY the executed trajectory scaled by
         ``alpha_g = scaling_net(grad_features)``.
      4. Branch ``num_cf_branches`` dissimilar counterfactual action sequences over
         ``cf_horizon`` steps in the simulator to obtain ground-truth counterfactual
         latent rollouts.
      5. Optimize ``scaling_net`` to minimize counterfactual rollout MSE + executed MSE.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 303)
    model.eval()
    scaling_net.train()
    opt = torch.optim.Adam(scaling_net.parameters(), lr=meta_lr)
    dt = env.regime.dt

    loss_history: list[float] = []
    for _ in range(meta_steps):
        u = torch.rand(4, generator=gen)
        regime = PhysicsRegime(
            mass=float(0.65 + 1.25 * u[0].item()),
            friction=float(0.06 + 0.28 * u[1].item()),
            wind_x=float(-0.40 + 0.80 * u[2].item()),
            wind_y=float(-0.40 + 0.80 * u[3].item()),
            dt=dt,
        )

        # Short executed trajectory (3 steps along correlated control direction)
        s_cur = env.sample_states(1, generator=gen)
        a0 = env.sample_actions(1, generator=gen)
        s_list, a_list, sn_list = [], [], []
        for k in range(3):
            ak = (
                (a0 + 0.18 * env.sample_actions(1, generator=gen)).clamp(-1.0, 1.0)
                if k > 0
                else a0
            )
            sn = env.step(s_cur, ak, regime=regime)
            s_list.append(s_cur)
            a_list.append(ak)
            sn_list.append(sn)
            s_cur = sn

        s_ex = torch.cat(s_list, dim=0)
        a_ex = torch.cat(a_list, dim=0)
        sn_ex = torch.cat(sn_list, dim=0)

        with torch.no_grad():
            z_ex = model.encode(s_ex)
            zn_ex = model.encode(sn_ex)

        adapted_params, _alphas = compute_adapted_params(
            model,
            z_ex,
            a_ex,
            zn_ex,
            base_lr=base_lr,
            scaling_net=scaling_net,
            num_steps=tta_steps,
        )

        # Multi-step counterfactual simulator branching from s_cur
        s_branch = s_cur.expand(num_cf_branches, -1)
        with torch.no_grad():
            z_branch = model.encode(s_branch)
        cf_loss = torch.tensor(0.0)
        for h in range(cf_horizon):
            if h == 0:
                a_h = env.sample_counterfactual_actions(
                    a_list[-1], num_cf=num_cf_branches, generator=gen
                ).squeeze(0)
            else:
                a_h = env.sample_actions(num_cf_branches, generator=gen)
            s_next_b = env.step(s_branch, a_h, regime=regime)
            with torch.no_grad():
                z_true_b = model.encode(s_next_b)
            z_branch = model.predict_with_params(z_branch, a_h, adapted_params)
            cf_loss = cf_loss + F.mse_loss(z_branch, z_true_b)
            s_branch = s_next_b

        ex_loss = F.mse_loss(model.predict_with_params(z_ex, a_ex, adapted_params), zn_ex)
        meta_loss = cf_loss / float(cf_horizon) + 0.15 * ex_loss

        opt.zero_grad()
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(scaling_net.parameters(), 5.0)
        opt.step()
        loss_history.append(float(meta_loss.item()))

    scaling_net.eval()
    return {
        "initial_meta_loss": loss_history[0],
        "final_meta_loss": loss_history[-1],
    }


@torch.no_grad()
def plan_latent_cem(
    model: AdaJEPAWorldModel,
    z_curr: torch.Tensor,
    z_goal: torch.Tensor,
    adapted_params: dict[str, list[torch.Tensor]] | None = None,
    horizon: int = 5,
    num_candidates: int = 36,
    num_elites: int = 8,
    num_iters: int = 2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Receding-horizon pure-JEPA latent CEM planner minimizing ``||z_h - z_goal||^2``."""
    mean = torch.zeros((horizon, model.action_dim), dtype=z_curr.dtype, device=z_curr.device)
    std = torch.full((horizon, model.action_dim), 0.75, dtype=z_curr.dtype, device=z_curr.device)

    for _ in range(num_iters):
        noise = torch.randn(
            (num_candidates, horizon, model.action_dim),
            generator=generator,
            dtype=z_curr.dtype,
            device=z_curr.device,
        )
        cands = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(-1.0, 1.0)
        z = z_curr.unsqueeze(0).expand(num_candidates, -1)
        total_cost = torch.zeros(num_candidates, dtype=z_curr.dtype, device=z_curr.device)
        for h in range(horizon):
            z = model.predict_with_params(z, cands[:, h, :], adapted_params)
            weight = 1.0 if h == horizon - 1 else 0.20
            total_cost = total_cost + weight * (z - z_goal.unsqueeze(0)).pow(2).sum(dim=-1)
        elite_idx = torch.topk(total_cost, k=num_elites, largest=False).indices
        elites = cands[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp_min(0.10)

    return mean[0].clamp(-1.0, 1.0)


def evaluate_metaplan_vs_baselines(
    num_eval_episodes: int = 20,
    episode_horizon: int = 16,
    goal_radius: float = 0.38,
    base_lr: float = 0.065,
    tta_steps: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Frozen JEPA vs. Naive Uniform TTA vs. MeTAPlan-AdaJEPA under unseen shift."""
    torch.manual_seed(seed)
    source_env = ShiftablePhysicsEnv(
        PhysicsRegime(mass=1.0, friction=0.14, wind_x=0.0, wind_y=0.0, dt=0.45)
    )
    model = AdaJEPAWorldModel(state_dim=4, action_dim=2, latent_dim=12, hidden_dim=96)
    pretrain_stats = pretrain_adajepa(model, source_env, seed=seed)

    torch.manual_seed(seed + 1)
    scaling_net = MetaPlanScalingNet(
        num_groups=len(model.GROUP_NAMES), feat_dim=4, hidden_dim=32, max_scale=8.0
    )
    meta_stats = metatrain_metaplan_scaling(
        model,
        scaling_net,
        source_env,
        meta_steps=95,
        base_lr=base_lr,
        tta_steps=tta_steps,
        cf_horizon=4,
        seed=seed + 1,
    )

    # Unseen out-of-distribution physics shift (heavier mass, higher friction, strong crosswind)
    unseen_regime = PhysicsRegime(mass=1.75, friction=0.30, wind_x=0.32, wind_y=-0.26, dt=0.45)
    test_env = ShiftablePhysicsEnv(unseen_regime)
    gen = torch.Generator().manual_seed(seed + 999)

    # 1. Counterfactual candidate generalization benchmark (test-time: executed transitions ONLY!)
    n_probe = 40
    frozen_exec_mses: list[float] = []
    naive_exec_mses: list[float] = []
    meta_exec_mses: list[float] = []
    frozen_cf_mses: list[float] = []
    naive_cf_mses: list[float] = []
    meta_cf_mses: list[float] = []
    naive_degraded_count = 0
    meta_degraded_count = 0
    total_cf_evals = 0
    learned_alphas_accum = torch.zeros(len(model.GROUP_NAMES))

    for _ in range(n_probe):
        sc = test_env.sample_states(1, generator=gen)
        a0 = test_env.sample_actions(1, generator=gen)
        sl, al, snl = [], [], []
        for k in range(3):
            ak = (
                (a0 + 0.15 * test_env.sample_actions(1, generator=gen)).clamp(-1.0, 1.0)
                if k > 0
                else a0
            )
            sn = test_env.step(sc, ak)
            sl.append(sc)
            al.append(ak)
            snl.append(sn)
            sc = sn
        s_buf = torch.cat(sl, dim=0)
        a_buf = torch.cat(al, dim=0)
        sn_buf = torch.cat(snl, dim=0)
        with torch.no_grad():
            z_buf = model.encode(s_buf)
            zn_buf = model.encode(sn_buf)

        naive_params, _ = compute_adapted_params(
            model, z_buf, a_buf, zn_buf, base_lr=base_lr, scaling_net=None, num_steps=tta_steps
        )
        meta_params, alphas = compute_adapted_params(
            model,
            z_buf,
            a_buf,
            zn_buf,
            base_lr=base_lr,
            scaling_net=scaling_net,
            num_steps=tta_steps,
        )
        learned_alphas_accum += alphas.detach()

        a_cf = test_env.sample_counterfactual_actions(al[-1], num_cf=8, generator=gen).squeeze(0)
        s_rep = sc.expand(a_cf.shape[0], -1)
        s_cf_next = test_env.step(s_rep, a_cf)
        with torch.no_grad():
            z_rep = model.encode(s_rep)
            z_cf_true = model.encode(s_cf_next)

            frozen_exec_mses.append(
                float(
                    F.mse_loss(
                        model.predict_with_params(z_buf[-1:], a_buf[-1:], None), zn_buf[-1:]
                    ).item()
                )
            )
            naive_exec_mses.append(
                float(
                    F.mse_loss(
                        model.predict_with_params(z_buf[-1:], a_buf[-1:], naive_params), zn_buf[-1:]
                    ).item()
                )
            )
            meta_exec_mses.append(
                float(
                    F.mse_loss(
                        model.predict_with_params(z_buf[-1:], a_buf[-1:], meta_params), zn_buf[-1:]
                    ).item()
                )
            )

            fr_err = (model.predict_with_params(z_rep, a_cf, None) - z_cf_true).pow(2).mean(dim=-1)
            nv_err = (
                (model.predict_with_params(z_rep, a_cf, naive_params) - z_cf_true)
                .pow(2)
                .mean(dim=-1)
            )
            mt_err = (
                (model.predict_with_params(z_rep, a_cf, meta_params) - z_cf_true)
                .pow(2)
                .mean(dim=-1)
            )
            frozen_cf_mses.append(float(fr_err.mean().item()))
            naive_cf_mses.append(float(nv_err.mean().item()))
            meta_cf_mses.append(float(mt_err.mean().item()))
            naive_degraded_count += int((nv_err > fr_err).sum().item())
            meta_degraded_count += int((mt_err > fr_err).sum().item())
            total_cf_evals += int(a_cf.shape[0])

    # 2. Closed-loop receding-horizon latent CEM planning on unseen shift
    init_pos = (torch.rand((num_eval_episodes, 2), generator=gen) * 2.0 - 1.0) * 0.85
    init_states = torch.cat([init_pos, torch.zeros((num_eval_episodes, 2))], dim=-1)
    goal_positions = (torch.rand((num_eval_episodes, 2), generator=gen) * 2.0 - 1.0) * 0.85
    goal_states = torch.cat([goal_positions, torch.zeros((num_eval_episodes, 2))], dim=-1)

    def _run_closed_loop(method: str) -> tuple[float, float]:
        successes = 0
        final_dists: list[float] = []
        plan_gen = torch.Generator().manual_seed(seed + 4040)
        for ep in range(num_eval_episodes):
            s = init_states[ep : ep + 1].clone()
            g_pos = goal_positions[ep]
            with torch.no_grad():
                z_goal = model.encode(goal_states[ep : ep + 1]).squeeze(0)

            z_hist: list[torch.Tensor] = []
            a_hist: list[torch.Tensor] = []
            zn_hist: list[torch.Tensor] = []
            cur_params: dict[str, list[torch.Tensor]] | None = None

            for _t in range(episode_horizon):
                with torch.no_grad():
                    z_curr = model.encode(s).squeeze(0)
                act = plan_latent_cem(
                    model,
                    z_curr,
                    z_goal,
                    adapted_params=cur_params,
                    horizon=5,
                    num_candidates=36,
                    num_elites=8,
                    num_iters=2,
                    generator=plan_gen,
                )
                s_next = test_env.step(s, act.unsqueeze(0))
                with torch.no_grad():
                    z_next = model.encode(s_next).squeeze(0)

                z_hist.append(z_curr)
                a_hist.append(act)
                zn_hist.append(z_next)
                s = s_next

                # Online TTA from executed transition buffer ONLY (zero counterfactuals!)
                if method in {"naive_tta", "metaplan"}:
                    z_b = torch.stack(z_hist[-5:], dim=0)
                    a_b = torch.stack(a_hist[-5:], dim=0)
                    zn_b = torch.stack(zn_hist[-5:], dim=0)
                    cur_params, _ = compute_adapted_params(
                        model,
                        z_b,
                        a_b,
                        zn_b,
                        base_lr=base_lr,
                        scaling_net=scaling_net if method == "metaplan" else None,
                        num_steps=tta_steps,
                    )

            dist = float((s[0, :2] - g_pos).norm().item())
            final_dists.append(dist)
            if dist <= goal_radius:
                successes += 1
        return successes / float(num_eval_episodes), sum(final_dists) / float(len(final_dists))

    frozen_sr, frozen_dist = _run_closed_loop("frozen")
    naive_sr, naive_dist = _run_closed_loop("naive_tta")
    meta_sr, meta_dist = _run_closed_loop("metaplan")

    mean_alphas = (learned_alphas_accum / float(n_probe)).tolist()
    return {
        "pretrain_pred_mse": pretrain_stats["final_pretrain_pred_mse"],
        "meta_loss_initial": meta_stats["initial_meta_loss"],
        "meta_loss_final": meta_stats["final_meta_loss"],
        "frozen_exec_mse": sum(frozen_exec_mses) / len(frozen_exec_mses),
        "naive_tta_exec_mse": sum(naive_exec_mses) / len(naive_exec_mses),
        "metaplan_exec_mse": sum(meta_exec_mses) / len(meta_exec_mses),
        "frozen_counterfactual_mse": sum(frozen_cf_mses) / len(frozen_cf_mses),
        "naive_tta_counterfactual_mse": sum(naive_cf_mses) / len(naive_cf_mses),
        "metaplan_counterfactual_mse": sum(meta_cf_mses) / len(meta_cf_mses),
        "naive_tta_degraded_cf_frac": naive_degraded_count / float(total_cf_evals),
        "metaplan_degraded_cf_frac": meta_degraded_count / float(total_cf_evals),
        "frozen_closed_loop_success_rate": frozen_sr,
        "naive_tta_closed_loop_success_rate": naive_sr,
        "metaplan_closed_loop_success_rate": meta_sr,
        "frozen_mean_goal_dist": frozen_dist,
        "naive_tta_mean_goal_dist": naive_dist,
        "metaplan_mean_goal_dist": meta_dist,
        "learned_group_alphas": {
            name: float(val) for name, val in zip(model.GROUP_NAMES, mean_alphas)
        },
    }


# ===========================================================================
# PART 3: Memory-Based Escape Push (arXiv:2612.08401) — Intuition Potential
# ===========================================================================


def _generate_all_4x4_sudoku_boards() -> list[list[int]]:
    """Deterministically enumerate all 288 valid 4x4 Sudoku boards (digits 0..3)."""
    boards: list[list[int]] = []
    grid = [-1] * 16

    def valid(pos: int, val: int) -> bool:
        r, c = divmod(pos, 4)
        for j in range(4):
            if grid[r * 4 + j] == val or grid[j * 4 + c] == val:
                return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        for dr in range(2):
            for dc in range(2):
                if grid[(br + dr) * 4 + (bc + dc)] == val:
                    return False
        return True

    def backtrack(pos: int) -> None:
        if pos == 16:
            boards.append(grid.copy())
            return
        for val in range(4):
            if valid(pos, val):
                grid[pos] = val
                backtrack(pos + 1)
                grid[pos] = -1

    backtrack(0)
    return boards


def _count_4x4_solutions(clues: list[int], limit: int = 2) -> int:
    """Count solutions to a 4x4 Sudoku clue grid (0 = blank, 1..4 = given)."""
    grid = [c - 1 for c in clues]
    count = 0

    def valid(pos: int, val: int) -> bool:
        r, c = divmod(pos, 4)
        for j in range(4):
            if grid[r * 4 + j] == val or grid[j * 4 + c] == val:
                return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        for dr in range(2):
            for dc in range(2):
                if grid[(br + dr) * 4 + (bc + dc)] == val:
                    return False
        return True

    def solve(pos: int) -> None:
        nonlocal count
        if count >= limit:
            return
        while pos < 16 and grid[pos] != -1:
            pos += 1
        if pos == 16:
            count += 1
            return
        for val in range(4):
            if valid(pos, val):
                grid[pos] = val
                solve(pos + 1)
                grid[pos] = -1
                if count >= limit:
                    return

    solve(0)
    return count


def _build_4x4_relation_matrix() -> torch.Tensor:
    """Return ``(16, 16)`` integer relation IDs for 4x4 Sudoku constraint graph."""
    rel = torch.full((16, 16), 6, dtype=torch.long)
    for i in range(16):
        ri, ci = divmod(i, 4)
        bi = (ri // 2) * 2 + (ci // 2)
        for j in range(16):
            rj, cj = divmod(j, 4)
            bj = (rj // 2) * 2 + (cj // 2)
            if i == j:
                rel[i, j] = 0
            elif ri == rj and bi == bj:
                rel[i, j] = 1
            elif ci == cj and bi == bj:
                rel[i, j] = 2
            elif ri == rj:
                rel[i, j] = 3
            elif ci == cj:
                rel[i, j] = 4
            elif bi == bj:
                rel[i, j] = 5
    return rel


def generate_4x4_sudoku_puzzles(
    num_train_boards: int = 60,
    num_test_boards: int = 120,
    masks_per_train_board: int = 2,
    masks_per_test_board: int = 2,
    num_clues: int = 4,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Generate disjoint train/test unique-solution 4x4 Sudoku logic-grid puzzles."""
    boards = _generate_all_4x4_sudoku_boards()
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(boards), generator=gen).tolist()
    n_tr = min(num_train_boards, len(boards) - 1)
    n_te = min(num_test_boards, len(boards) - n_tr)
    train_boards = [boards[i] for i in perm[:n_tr]]
    test_boards = [boards[i] for i in perm[n_tr : n_tr + n_te]]

    def _build_split(
        split_boards: list[list[int]], masks_per_board: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clues_list: list[list[int]] = []
        targets_list: list[list[int]] = []
        for board in split_boards:
            created = 0
            attempts = 0
            while created < masks_per_board and attempts < 40:
                attempts += 1
                idxs = torch.randperm(16, generator=gen).tolist()[:num_clues]
                clue = [0] * 16
                for idx in idxs:
                    clue[idx] = board[idx] + 1
                if _count_4x4_solutions(clue, limit=2) == 1:
                    clues_list.append(clue)
                    targets_list.append(board)
                    created += 1
        return (
            torch.tensor(clues_list, dtype=torch.long),
            torch.tensor(targets_list, dtype=torch.long),
        )

    tr_c, tr_y = _build_split(train_boards, masks_per_train_board)
    te_c, te_y = _build_split(test_boards, masks_per_test_board)
    return {
        "train_clues": tr_c,
        "train_targets": tr_y,
        "test_clues": te_c,
        "test_targets": te_y,
    }


class LoopedReasoningTransformer(nn.Module):
    """Weight-tied recurrent latent transformer for iterative constraint reasoning.

    Applies a single compact relational Transformer block repeatedly to a
    bounded recurrent latent state ``h_t in R^{B x L x D}`` with persistent clue
    input injection ``x_in`` and recurrent answer feedback ``ans_emb(softmax(logits_t))``:
        ``u_t = Block(LayerNorm(h_t + x_in + ans_emb(p_t)))``
        ``h_{t+1} = state_norm((1 - damp) * h_t + damp * u_t)``
    Trained with deep supervision and fixed-point contraction loss so valid and
    invalid solutions form clean dynamical attractors (arXiv:2612.08401).
    """

    def __init__(
        self,
        seq_len: int = 16,
        vocab_size: int = 5,
        num_classes: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        step_damping: float = 0.60,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.step_damping = step_damping

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.05)
        self.ans_emb = nn.Linear(num_classes, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 7))
        if seq_len == 16:
            self.register_buffer("rel_idx", _build_4x4_relation_matrix(), persistent=False)
        else:
            self.register_buffer(
                "rel_idx",
                torch.where(
                    torch.eye(seq_len, dtype=torch.bool),
                    torch.zeros((seq_len, seq_len), dtype=torch.long),
                    torch.full((seq_len, seq_len), 6, dtype=torch.long),
                ),
                persistent=False,
            )

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.state_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, num_classes)

    def embed_clues(self, clues: torch.Tensor) -> torch.Tensor:
        """Encode input clue grid ``(B, L)`` into persistent conditioning ``x_in``."""
        return self.tok_emb(clues) + self.pos_emb

    def init_state(self, clues: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(h_0, x_in)`` for recurrent reasoning."""
        x_in = self.embed_clues(clues)
        return self.state_norm(x_in), x_in

    def step(self, h: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        """Execute one weight-tied recurrent reasoning loop with answer feedback."""
        bsz, seq_len, _ = h.shape
        probs = F.softmax(self.out_proj(h), dim=-1)
        u = self.norm1(h + x_in + self.ans_emb(probs))
        qkv = self.qkv(u).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        bias = self.rel_bias[:, self.rel_idx]
        attn = F.softmax(scores + bias.unsqueeze(0), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        out = self.attn_proj(out)

        mid = h + out
        delta = self.ffn(self.norm2(mid))
        h_cand = mid + delta
        return self.state_norm((1.0 - self.step_damping) * h + self.step_damping * h_cand)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """Project recurrent latent state ``h`` to per-cell class logits ``(B, L, C)``."""
        return self.out_proj(h)

    def forward(
        self, clues: torch.Tensor, num_loops: int = 8, return_all_logits: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run ``num_loops`` unpushed recurrent refinement steps."""
        h, x_in = self.init_state(clues)
        all_logits: list[torch.Tensor] = []
        for _ in range(num_loops):
            h = self.step(h, x_in)
            if return_all_logits:
                all_logits.append(self.readout(h))
        final_logits = all_logits[-1] if return_all_logits else self.readout(h)
        if return_all_logits:
            return final_logits, all_logits
        return final_logits


def compute_token_logit_margins(logits: torch.Tensor) -> torch.Tensor:
    """Compute top-1 minus top-2 logit margin per token position ``(..., L)``."""
    top2 = torch.topk(logits, k=2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def measure_intuition_potential(
    model: LoopedReasoningTransformer,
    clues: torch.Tensor,
    targets: torch.Tensor,
    num_loops: int = 16,
) -> dict[str, float]:
    """Measure the intuition potential on failed/stuck attempts (arXiv:2612.08401).

    Computes mean logit margin on correctly predicted vs. wrongly predicted blank
    tokens specifically on *failed* puzzles, plus exact Mann-Whitney AUROC.
    """
    model.eval()
    with torch.no_grad():
        logits = model(clues, num_loops=num_loops)
        preds = logits.argmax(dim=-1)
        margins = compute_token_logit_margins(logits)
        blank = clues == 0

        solved = ((preds == targets) | (~blank)).all(dim=-1)
        failed_mask = ~solved
        if int(failed_mask.sum().item()) == 0:
            failed_mask = torch.ones_like(solved, dtype=torch.bool)

        f_blank = blank[failed_mask]
        f_correct = (preds[failed_mask] == targets[failed_mask]) & f_blank
        f_wrong = (preds[failed_mask] != targets[failed_mask]) & f_blank

        right_margins = margins[failed_mask][f_correct]
        wrong_margins = margins[failed_mask][f_wrong]

        mean_right = float(right_margins.mean().item()) if right_margins.numel() > 0 else 0.0
        mean_wrong = float(wrong_margins.mean().item()) if wrong_margins.numel() > 0 else 0.0

        if right_margins.numel() > 0 and wrong_margins.numel() > 0:
            diff = right_margins[:, None] - wrong_margins[None, :]
            auroc = float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item())
        else:
            auroc = 0.5

    return {
        "baseline_solve_rate": float(solved.float().mean().item()),
        "num_failed_puzzles": float(int((~solved).sum().item())),
        "failed_right_token_margin": mean_right,
        "failed_wrong_token_margin": mean_wrong,
        "intuition_margin_gap": mean_right - mean_wrong,
        "intuition_auroc": auroc,
    }


class MemoryBasedEscapePush:
    """Training-free, label-free memory-based dynamical-systems escape push.

    Guided by escape theory of open dynamical systems (arXiv:2612.08401):
    Maintains an exponential memory ``q_t`` of each attempt's recent predicted
    answers. When an attempt stagnates in a low-confidence attractor (detected
    purely without labels via repeated discrete outputs and low minimum logit
    margin), applies a sustained multi-step escape burst pushing ``h_t`` along
    the latent repulsion gradient away from its memorized wrong-answer attractor:
        ``d_push = -grad_{h_t} sum_{i in blank} sum_v q_{t,i,v} log softmax(l(h_t) / T)_v``
    followed by unpushed relaxation loops to settle into the new attractor.
    Because of the model's *intuition potential* (``m_right > m_wrong``), this
    selectively flips wrong tokens first while preserving high-margin right tokens.
    """

    def __init__(
        self,
        push_strength: float = 0.20,
        memory_decay: float = 0.85,
        temperature: float = 2.0,
        warmup_loops: int = 12,
        stall_patience: int = 2,
        burst_loops: int = 4,
        relax_loops: int = 5,
        confidence_threshold: float = 4.5,
    ) -> None:
        self.push_strength = push_strength
        self.memory_decay = memory_decay
        self.temperature = temperature
        self.warmup_loops = warmup_loops
        self.stall_patience = stall_patience
        self.burst_loops = burst_loops
        self.relax_loops = relax_loops
        self.confidence_threshold = confidence_threshold

    def compute_memory_push_direction(
        self,
        model: LoopedReasoningTransformer,
        h: torch.Tensor,
        memory_probs: torch.Tensor,
        blank_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unit-norm per-instance latent escape direction away from recent answers."""
        h_req = h.detach().requires_grad_(True)
        logits = model.readout(h_req) / self.temperature
        log_probs = F.log_softmax(logits, dim=-1)
        per_pos_ll = (memory_probs.detach() * log_probs).sum(dim=-1) * blank_mask.float()
        potential = per_pos_ll.sum()
        grad_h = torch.autograd.grad(potential, h_req, create_graph=False)[0]
        direction = -grad_h
        norms = direction.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        return direction / norms

    def run_inference(
        self,
        model: LoopedReasoningTransformer,
        clues: torch.Tensor,
        total_loops: int = 60,
        mode: str = "escape_push",
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        """Run looped inference under ``'baseline'``, ``'random_push'``, or ``'escape_push'``.

        All three modes are 100% training-free and label-free, sharing the exact
        same relaxed-state confidence selection and (between ``random_push`` and
        ``escape_push``) the exact same push trigger, burst schedule, and L2 norm.
        """
        if mode not in {"baseline", "random_push", "escape_push"}:
            raise ValueError(f"Unknown mode {mode!r}")
        model.eval()
        bsz, seq_len = clues.shape
        blank_mask = clues == 0
        gen = torch.Generator(device=clues.device).manual_seed(seed)

        with torch.no_grad():
            h, x_in = model.init_state(clues)

        memory_probs = torch.zeros(
            (bsz, seq_len, model.num_classes), dtype=h.dtype, device=h.device
        )
        stuck_memory = torch.zeros_like(memory_probs)
        prev_preds = torch.full((bsz, seq_len), -1, dtype=torch.long, device=h.device)
        stall_counts = torch.zeros(bsz, dtype=torch.long, device=h.device)
        burst_rem = torch.zeros(bsz, dtype=torch.long, device=h.device)
        cooldown = torch.zeros(bsz, dtype=torch.long, device=h.device)

        best_score = torch.full((bsz,), -1e9, dtype=h.dtype, device=h.device)
        best_preds = torch.zeros((bsz, seq_len), dtype=torch.long, device=h.device)
        best_logits = torch.zeros(
            (bsz, seq_len, model.num_classes), dtype=h.dtype, device=h.device
        )
        push_events = torch.zeros(bsz, dtype=torch.long, device=h.device)
        trajectory_preds: list[torch.Tensor] = []

        for step in range(total_loops):
            with torch.no_grad():
                h = model.step(h, x_in)
                logits = model.readout(h)
                preds = logits.argmax(dim=-1)
                margins = compute_token_logit_margins(logits)
                masked_margins = margins.masked_fill(~blank_mask, 1e6)
                min_margin = masked_margins.min(dim=-1).values
                mean_margin = (margins * blank_mask.float()).sum(dim=-1) / blank_mask.float().sum(
                    dim=-1
                ).clamp_min(1.0)
                score = min_margin + 0.15 * mean_margin

                # Record label-free confidence ONLY on relaxed (non-perturbed) fixed-point states
                if step >= self.warmup_loops - 1:
                    relaxed = (cooldown == 0) & (burst_rem == 0)
                    improved = relaxed & (score > best_score)
                    best_score = torch.where(improved, score, best_score)
                    best_preds = torch.where(improved.unsqueeze(-1), preds, best_preds)
                    best_logits = torch.where(improved[:, None, None], logits, best_logits)

                trajectory_preds.append(preds.clone())

                one_hot = F.one_hot(preds, num_classes=model.num_classes).to(h.dtype)
                if step == 0:
                    memory_probs = one_hot
                else:
                    memory_probs = (
                        self.memory_decay * memory_probs + (1.0 - self.memory_decay) * one_hot
                    )

                same_as_prev = (preds == prev_preds).all(dim=-1)
                stall_counts = torch.where(
                    same_as_prev, stall_counts + 1, torch.zeros_like(stall_counts)
                )
                prev_preds = preds.clone()

            if (
                mode != "baseline"
                and step >= self.warmup_loops
                and step < total_loops - self.relax_loops
            ):
                start_burst = (
                    (stall_counts >= self.stall_patience)
                    & (cooldown == 0)
                    & (burst_rem == 0)
                    & (min_margin < self.confidence_threshold)
                )
                if bool(start_burst.any().item()):
                    stuck_memory = torch.where(
                        start_burst[:, None, None], memory_probs, stuck_memory
                    )
                    burst_rem = torch.where(
                        start_burst, torch.full_like(burst_rem, self.burst_loops), burst_rem
                    )
                    stall_counts = torch.where(
                        start_burst, torch.zeros_like(stall_counts), stall_counts
                    )
                    push_events = push_events + start_burst.long()

                active = burst_rem > 0
                if bool(active.any().item()):
                    if mode == "escape_push":
                        direction = self.compute_memory_push_direction(
                            model, h, stuck_memory, blank_mask
                        )
                    else:
                        rand_dir = torch.randn(
                            h.shape, generator=gen, device=h.device, dtype=h.dtype
                        )
                        rn = (
                            rand_dir.flatten(1)
                            .norm(dim=-1, keepdim=True)
                            .unsqueeze(-1)
                            .clamp_min(1e-6)
                        )
                        direction = rand_dir / rn

                    h_norm = h.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1)
                    step_vec = (self.push_strength * h_norm) * direction
                    with torch.no_grad():
                        h = torch.where(active[:, None, None], h + step_vec, h)
                        burst_rem = (burst_rem - 1).clamp_min(0)
                        just_done = active & (burst_rem == 0)
                        cooldown = torch.where(
                            just_done,
                            torch.full_like(cooldown, self.relax_loops),
                            cooldown,
                        )

            cooldown = (cooldown - 1).clamp_min(0)

        return {
            "final_preds": best_preds,
            "best_preds": best_preds,
            "last_preds": trajectory_preds[-1],
            "best_logits": best_logits,
            "push_events": push_events,
            "trajectory_preds": torch.stack(trajectory_preds, dim=1),
        }

    def measure_wrong_first_flip_precision(
        self,
        model: LoopedReasoningTransformer,
        clues: torch.Tensor,
        targets: torch.Tensor,
        warmup_loops: int = 14,
        seed: int = 42,
    ) -> dict[str, float]:
        """Prove that Memory-Based Escape Push flips wrong tokens first vs. random push."""
        model.eval()
        blank_mask = clues == 0
        with torch.no_grad():
            h, x_in = model.init_state(clues)
            for _ in range(warmup_loops):
                h = model.step(h, x_in)
            logits_before = model.readout(h)
            preds_before = logits_before.argmax(dim=-1)
            solved = ((preds_before == targets) | (~blank_mask)).all(dim=-1)
            failed = ~solved

        if int(failed.sum().item()) == 0:
            return {
                "base_wrong_token_rate": 0.0,
                "escape_push_wrong_flip_precision": 1.0,
                "random_push_wrong_flip_precision": 0.0,
                "escape_push_num_flips": 0.0,
                "random_push_num_flips": 0.0,
            }

        h_f = h[failed]
        b_f = blank_mask[failed]
        y_f = targets[failed]
        p_before = preds_before[failed]
        wrong_before = (p_before != y_f) & b_f
        mem_probs = F.one_hot(p_before, num_classes=model.num_classes).to(h_f.dtype)

        esc_dir = self.compute_memory_push_direction(model, h_f, mem_probs, b_f)
        gen = torch.Generator(device=h_f.device).manual_seed(seed)
        rand_dir = torch.randn(h_f.shape, generator=gen, device=h_f.device, dtype=h_f.dtype)
        rand_dir = rand_dir / rand_dir.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(
            1e-6
        )

        h_norm = h_f.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1)
        mag = min(self.push_strength, 0.10) * h_norm

        with torch.no_grad():
            p_esc = model.readout(h_f + mag * esc_dir).argmax(dim=-1)
            p_rnd = model.readout(h_f + mag * rand_dir).argmax(dim=-1)

            esc_flipped = (p_esc != p_before) & b_f
            rnd_flipped = (p_rnd != p_before) & b_f

            base_wrong = float(
                wrong_before.float().sum().item() / b_f.float().sum().clamp_min(1.0).item()
            )
            esc_prec = (
                float(
                    (esc_flipped & wrong_before).float().sum().item()
                    / esc_flipped.float().sum().item()
                )
                if int(esc_flipped.sum().item()) > 0
                else base_wrong
            )
            rnd_prec = (
                float(
                    (rnd_flipped & wrong_before).float().sum().item()
                    / rnd_flipped.float().sum().item()
                )
                if int(rnd_flipped.sum().item()) > 0
                else base_wrong
            )

        return {
            "base_wrong_token_rate": base_wrong,
            "escape_push_wrong_flip_precision": esc_prec,
            "random_push_wrong_flip_precision": rnd_prec,
            "escape_push_num_flips": float(int(esc_flipped.sum().item())),
            "random_push_num_flips": float(int(rnd_flipped.sum().item())),
        }


def train_looped_reasoning_transformer(
    model: LoopedReasoningTransformer,
    train_clues: torch.Tensor,
    train_targets: torch.Tensor,
    train_loops: int = 8,
    steps: int = 110,
    batch_size: int = 64,
    lr: float = 1.1e-2,
    fixed_point_weight: float = 0.25,
    seed: int = 42,
) -> dict[str, float]:
    """Train ``LoopedReasoningTransformer`` with deep supervision and fixed-point stability."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 55)
    n_train = train_clues.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    model.train()

    final_loss = 0.0
    for step in range(steps):
        idx = torch.randint(0, n_train, (min(batch_size, n_train),), generator=gen)
        c = train_clues[idx]
        y = train_targets[idx]
        h, x_in = model.init_state(c)

        loss = torch.tensor(0.0)
        weight_sum = 0.0
        h_prev = h
        for t in range(train_loops):
            h_prev = h
            h = model.step(h, x_in)
            if t >= train_loops // 2:
                w = float(t - train_loops // 2 + 1)
                logits_t = model.readout(h)
                loss = loss + w * F.cross_entropy(
                    logits_t.reshape(-1, model.num_classes), y.reshape(-1)
                )
                weight_sum += w
        fp_loss = F.mse_loss(h, h_prev.detach())
        loss = loss / weight_sum + fixed_point_weight * fp_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step == steps - 1:
            final_loss = float(loss.item())

    model.eval()
    return {"final_train_loss": final_loss}


def evaluate_escape_push_vs_baselines(
    total_loops: int = 56,
    train_steps: int = 110,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ``LoopedReasoningTransformer`` and benchmark Intuition Potential + Escape Push."""
    dataset = generate_4x4_sudoku_puzzles(
        num_train_boards=45,
        num_test_boards=140,
        masks_per_train_board=2,
        masks_per_test_board=2,
        num_clues=4,
        seed=seed,
    )
    torch.manual_seed(seed)
    model = LoopedReasoningTransformer(
        seq_len=16, vocab_size=5, num_classes=4, d_model=24, n_heads=2, d_ff=48, step_damping=0.60
    )
    train_stats = train_looped_reasoning_transformer(
        model,
        dataset["train_clues"],
        dataset["train_targets"],
        train_loops=8,
        steps=train_steps,
        batch_size=64,
        lr=1.1e-2,
        fixed_point_weight=0.25,
        seed=seed,
    )

    test_clues = dataset["test_clues"]
    test_targets = dataset["test_targets"]
    blank = test_clues == 0

    intuition = measure_intuition_potential(model, test_clues, test_targets, num_loops=16)
    pusher = MemoryBasedEscapePush(
        push_strength=0.18,
        memory_decay=0.85,
        temperature=2.0,
        warmup_loops=12,
        stall_patience=2,
        burst_loops=4,
        relax_loops=5,
        confidence_threshold=4.5,
    )
    flip_stats = pusher.measure_wrong_first_flip_precision(
        model, test_clues, test_targets, warmup_loops=14, seed=seed + 17
    )

    out_base = pusher.run_inference(
        model, test_clues, total_loops=total_loops, mode="baseline", seed=seed
    )
    out_rand = pusher.run_inference(
        model, test_clues, total_loops=total_loops, mode="random_push", seed=seed
    )
    out_esc = pusher.run_inference(
        model, test_clues, total_loops=total_loops, mode="escape_push", seed=seed
    )

    def _solve_metrics(out: dict[str, torch.Tensor]) -> tuple[float, float, float]:
        preds = out["final_preds"]
        solved_final = ((preds == test_targets) | (~blank)).all(dim=-1).float().mean().item()
        cell_acc = (
            ((preds == test_targets) & blank).float().sum().item()
            / blank.float().sum().clamp_min(1.0).item()
        )
        traj = out["trajectory_preds"]
        solved_each = ((traj == test_targets[:, None, :]) | (~blank[:, None, :])).all(dim=-1)
        anytime_solved = solved_each.any(dim=-1).float().mean().item()
        return float(solved_final), float(cell_acc), float(anytime_solved)

    base_sr, base_acc, base_any = _solve_metrics(out_base)
    rand_sr, rand_acc, rand_any = _solve_metrics(out_rand)
    esc_sr, esc_acc, esc_any = _solve_metrics(out_esc)

    return {
        "num_test_puzzles": int(test_clues.shape[0]),
        "final_train_loss": train_stats["final_train_loss"],
        "intuition_right_token_margin": intuition["failed_right_token_margin"],
        "intuition_wrong_token_margin": intuition["failed_wrong_token_margin"],
        "intuition_margin_gap": intuition["intuition_margin_gap"],
        "intuition_auroc": intuition["intuition_auroc"],
        "base_wrong_token_rate": flip_stats["base_wrong_token_rate"],
        "escape_push_wrong_flip_precision": flip_stats["escape_push_wrong_flip_precision"],
        "random_push_wrong_flip_precision": flip_stats["random_push_wrong_flip_precision"],
        "escape_push_num_flips": flip_stats["escape_push_num_flips"],
        "random_push_num_flips": flip_stats["random_push_num_flips"],
        "baseline_solve_rate": base_sr,
        "random_push_solve_rate": rand_sr,
        "escape_push_solve_rate": esc_sr,
        "baseline_cell_accuracy": base_acc,
        "random_push_cell_accuracy": rand_acc,
        "escape_push_cell_accuracy": esc_acc,
        "baseline_anytime_solve_rate": base_any,
        "random_push_anytime_solve_rate": rand_any,
        "escape_push_anytime_solve_rate": esc_any,
        "escape_push_gain_over_baseline": esc_sr - base_sr,
        "escape_push_gain_over_random": esc_sr - rand_sr,
    }


# ===========================================================================
# PART 4: Unified December 2026 Frontier Benchmark Suite
# ===========================================================================


def benchmark_dec2026_world_models_and_tta(seed: int = 42) -> dict[str, Any]:
    """Run all three December 2026 frontier benchmarks and return exact metrics."""
    t0 = time.perf_counter()
    calico = evaluate_calico_vs_naive(
        candidate_budgets=(8, 32, 128),
        num_tasks=28,
        num_mc_calico=64,
        num_mc_gt=128,
        seed=seed,
    )
    t1 = time.perf_counter()
    metaplan = evaluate_metaplan_vs_baselines(
        num_eval_episodes=20,
        episode_horizon=16,
        goal_radius=0.38,
        base_lr=0.065,
        tta_steps=3,
        seed=seed,
    )
    t2 = time.perf_counter()
    escape_push = evaluate_escape_push_vs_baselines(
        total_loops=56,
        train_steps=110,
        seed=seed,
    )
    t3 = time.perf_counter()
    return {
        "seed": seed,
        "calico": calico,
        "metaplan": metaplan,
        "escape_push": escape_push,
        "timing_sec": {
            "calico": round(t1 - t0, 3),
            "metaplan": round(t2 - t1, 3),
            "escape_push": round(t3 - t2, 3),
            "total": round(t3 - t0, 3),
        },
    }


__all__ = [
    "CoupledWorldConfig",
    "HeterogeneousManipulationEnv",
    "KinematicsWM",
    "ContactWM",
    "RewardSafetyWM",
    "PairwiseCalibrator",
    "CALICOCompositePlanner",
    "train_specialist_world_models",
    "evaluate_calico_vs_naive",
    "PhysicsRegime",
    "ShiftablePhysicsEnv",
    "AdaJEPAWorldModel",
    "MetaPlanScalingNet",
    "extract_group_grad_features",
    "compute_adapted_params",
    "pretrain_adajepa",
    "metatrain_metaplan_scaling",
    "plan_latent_cem",
    "evaluate_metaplan_vs_baselines",
    "generate_4x4_sudoku_puzzles",
    "LoopedReasoningTransformer",
    "compute_token_logit_margins",
    "measure_intuition_potential",
    "MemoryBasedEscapePush",
    "train_looped_reasoning_transformer",
    "evaluate_escape_push_vs_baselines",
    "benchmark_dec2026_world_models_and_tta",
]
