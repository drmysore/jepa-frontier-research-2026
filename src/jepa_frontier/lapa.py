"""LAPA: Plan Where You Land — Closed-Loop Adaptation for Hierarchical World Models.

Reference:
    "LAPA: Plan Where You Land — Closed-Loop Adaptation for Hierarchical World Models."
    arXiv:2612.04158 (Dec 2, 2026).

Implements closed-loop hierarchical adaptation on top of ``HJEPA``:
  1. ``LandingModel``: Residual MLP ``Phi(z_start, z_commanded) = z_commanded + delta(z_start, z_commanded)``
     predicting where the agent's own low-level MPC *actually lands* in Level-2
     latent space. Initialized near identity so untrained behavior matches standard
     H-JEPA before practice.
  2. Failure attribution (Section 4): For each executed macro-segment with commanded
     subgoal ``z_commanded``, Level-1 model predicted terminal latent ``z_pred_term``,
     and actually realized Level-2 latent ``z_real``:
       - Planned miss (competence gap): ``p = ||z_pred_term - z_commanded||_2``
       - Dynamics model error:          ``e = ||z_real - z_pred_term||_2``
       - Landing error:                 ``l = ||z_real - z_commanded||_2``
     Failed segments (``l > success_tol``) are attributed to ``"competence"`` if
     ``p >= e`` else ``"dynamics"``. Round-level failure shares ``(r_H, r_L)`` gate
     updates with thresholds ``rho_H = 0.05`` (refit ``Phi``) and ``rho_L = 0.50``
     (adapt low-level dynamics model ``M``).
  3. ``LAPAWrapper``: Decouples commanding from predicting during high-level planning
     (Proposition 3 — *Correct, do not penalise*): Level 2 commands
     ``c_k = f_H(z_k, u_k)`` while rolling forward through
     ``z_{k+1} = Phi(z_k, c_k)``, then passes the first commanded subgoal ``c_0``
     to Level-1 MPC to optimize primitive actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.hjepa import HJEPA


class LandingModel(nn.Module):
    """Residual MLP predicting actual Level-2 landing from ``(z_start, z_commanded)``.

    Computes:
        ``Phi(z_start, z_commanded) = z_commanded + delta(z_start, z_commanded)``

    The output layer of ``delta`` is initialized with near-zero weights and zero
    bias so ``Phi`` starts near the identity map ``Phi(z_s, c) ≈ c``, matching
    standard H-JEPA prior to closed-loop practice while preserving smooth gradients
    for both landing-aware planning and online fitting.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 64,
        init_scale: float = 1e-5,
    ) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.init_scale = float(init_scale)

        # Feed (z_start, z_commanded - z_start) without LayerNorm plus a near-zero
        # linear skip so affine shortfalls generalize & extrapolate sample-efficiently
        # while the MLP branch captures state-dependent nonlinear residuals.
        self.linear_skip = nn.Linear(2 * latent_dim, latent_dim, bias=False)
        self.fc1 = nn.Linear(2 * latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)
        self.act = nn.SiLU()

        self.reset_near_identity()

    def reset_near_identity(self) -> None:
        """Reset output projections near zero so ``Phi(z_start, c) ≈ c``."""
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.0)
        nn.init.zeros_(self.fc2.bias)
        if self.init_scale == 0.0:
            nn.init.zeros_(self.linear_skip.weight)
            nn.init.zeros_(self.fc_out.weight)
        else:
            nn.init.normal_(self.linear_skip.weight, mean=0.0, std=self.init_scale)
            nn.init.normal_(self.fc_out.weight, mean=0.0, std=self.init_scale)
        nn.init.zeros_(self.fc_out.bias)

    def delta(self, z_start: torch.Tensor, z_commanded: torch.Tensor) -> torch.Tensor:
        """Predict residual landing offset ``z_real - z_commanded``."""
        if z_start.shape != z_commanded.shape:
            raise ValueError(
                f"z_start and z_commanded must have identical shapes, "
                f"got {tuple(z_start.shape)} vs {tuple(z_commanded.shape)}"
            )
        if z_start.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent_dim {self.latent_dim}, got {z_start.shape[-1]}"
            )
        x = torch.cat([z_start, z_commanded - z_start], dim=-1)
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        return self.linear_skip(x) + self.fc_out(h)

    def forward(self, z_start: torch.Tensor, z_commanded: torch.Tensor) -> torch.Tensor:
        """Predict actual Level-2 landing ``Phi(z_start, z_commanded)``."""
        return z_commanded + self.delta(z_start, z_commanded)


@dataclass
class SegmentOutcome:
    """Recorded outcome and failure attribution of a single executed macro-segment."""

    z_start: torch.Tensor
    z_commanded: torch.Tensor
    z_pred_term: torch.Tensor
    z_real: torch.Tensor
    planned_miss: float
    dynamics_error: float
    landing_error: float
    failed: bool
    cause: Literal["success", "competence", "dynamics"]
    obs_seq: torch.Tensor | None = None
    actions: torch.Tensor | None = None


@dataclass(frozen=True)
class AttributionSummary:
    """Round-level failure attribution statistics and adaptation gating decisions."""

    num_segments: int
    num_failures: int
    num_competence_failures: int
    num_dynamics_failures: int
    failure_rate: float
    r_h: float
    r_l: float
    rho_h: float
    rho_l: float
    update_landing_model: bool
    update_low_level_model: bool
    mean_planned_miss: float
    mean_dynamics_error: float
    mean_landing_error: float


def attribute_segment_failure(
    z_commanded: torch.Tensor,
    z_pred_term: torch.Tensor,
    z_real: torch.Tensor,
    success_tol: float,
    rho_h: float = 0.05,
    rho_l: float = 0.50,
) -> dict[str, Any]:
    """Attribute segment landing failures to competence gap vs. low-level dynamics error.

    Implements Section 4 of LAPA (arXiv:2612.04158):
      - Planned miss (competence gap): ``p = ||z_pred_term - z_commanded||_2``
      - Dynamics model error:          ``e = ||z_real - z_pred_term||_2``
      - Landing error:                 ``l = ||z_real - z_commanded||_2``
      - Failed iff ``l > success_tol``; attributed to ``"competence"`` if ``p >= e``
        else ``"dynamics"``.
      - Aggregates round-level shares ``(r_H, r_L)`` over all segments and gates
        updates via ``r_H >= rho_H`` (refit ``Phi``) and ``r_L >= rho_L`` (adapt ``M``).

    Supports both single-segment 1D tensors ``(D,)`` and batched 2D tensors ``(N, D)``.
    """
    if not (z_commanded.shape == z_pred_term.shape == z_real.shape):
        raise ValueError(
            "z_commanded, z_pred_term, and z_real must have identical shapes, got "
            f"{tuple(z_commanded.shape)}, {tuple(z_pred_term.shape)}, {tuple(z_real.shape)}"
        )
    if z_commanded.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D (D,) or 2D (N, D) tensors, got shape {tuple(z_commanded.shape)}"
        )
    if success_tol < 0.0:
        raise ValueError(f"success_tol must be >= 0, got {success_tol}")

    single = z_commanded.ndim == 1
    zc = z_commanded.unsqueeze(0) if single else z_commanded
    zp = z_pred_term.unsqueeze(0) if single else z_pred_term
    zr = z_real.unsqueeze(0) if single else z_real

    n = zc.shape[0]
    with torch.no_grad():
        p = torch.linalg.vector_norm(zp - zc, ord=2, dim=-1)
        e = torch.linalg.vector_norm(zr - zp, ord=2, dim=-1)
        l = torch.linalg.vector_norm(zr - zc, ord=2, dim=-1)

        failed = l > success_tol
        is_competence = failed & (p >= e)
        is_dynamics = failed & (p < e)

    causes: list[Literal["success", "competence", "dynamics"]] = []
    for i in range(n):
        if not bool(failed[i].item()):
            causes.append("success")
        elif bool(is_competence[i].item()):
            causes.append("competence")
        else:
            causes.append("dynamics")

    num_comp = int(is_competence.sum().item())
    num_dyn = int(is_dynamics.sum().item())
    num_fail = int(failed.sum().item())

    if n == 0:
        r_h = 0.0
        r_l = 0.0
        failure_rate = 0.0
        mean_p = 0.0
        mean_e = 0.0
        mean_l = 0.0
    else:
        r_h = num_comp / float(n)
        r_l = num_dyn / float(n)
        failure_rate = num_fail / float(n)
        mean_p = float(p.mean().item())
        mean_e = float(e.mean().item())
        mean_l = float(l.mean().item())

    update_h = r_h >= rho_h and r_h > 0.0
    update_l = r_l >= rho_l and r_l > 0.0

    if single:
        return {
            "planned_miss": float(p[0].item()),
            "dynamics_error": float(e[0].item()),
            "landing_error": float(l[0].item()),
            "failed": bool(failed[0].item()),
            "cause": causes[0],
            "r_h": r_h,
            "r_l": r_l,
            "failure_rate": failure_rate,
            "update_landing_model": update_h,
            "update_low_level_model": update_l,
        }

    return {
        "planned_miss": p,
        "dynamics_error": e,
        "landing_error": l,
        "failed": failed,
        "causes": causes,
        "r_h": r_h,
        "r_l": r_l,
        "failure_rate": failure_rate,
        "num_segments": n,
        "num_failures": num_fail,
        "num_competence_failures": num_comp,
        "num_dynamics_failures": num_dyn,
        "mean_planned_miss": mean_p,
        "mean_dynamics_error": mean_e,
        "mean_landing_error": mean_l,
        "update_landing_model": update_h,
        "update_low_level_model": update_l,
    }


def aggregate_segment_outcomes(
    outcomes: Sequence[SegmentOutcome],
    rho_h: float = 0.05,
    rho_l: float = 0.50,
) -> AttributionSummary:
    """Aggregate round-level failure shares ``(r_H, r_L)`` and gating decisions from outcomes."""
    n = len(outcomes)
    if n == 0:
        return AttributionSummary(
            num_segments=0,
            num_failures=0,
            num_competence_failures=0,
            num_dynamics_failures=0,
            failure_rate=0.0,
            r_h=0.0,
            r_l=0.0,
            rho_h=rho_h,
            rho_l=rho_l,
            update_landing_model=False,
            update_low_level_model=False,
            mean_planned_miss=0.0,
            mean_dynamics_error=0.0,
            mean_landing_error=0.0,
        )

    num_comp = sum(1 for o in outcomes if o.failed and o.cause == "competence")
    num_dyn = sum(1 for o in outcomes if o.failed and o.cause == "dynamics")
    num_fail = sum(1 for o in outcomes if o.failed)
    r_h = num_comp / float(n)
    r_l = num_dyn / float(n)

    return AttributionSummary(
        num_segments=n,
        num_failures=num_fail,
        num_competence_failures=num_comp,
        num_dynamics_failures=num_dyn,
        failure_rate=num_fail / float(n),
        r_h=r_h,
        r_l=r_l,
        rho_h=rho_h,
        rho_l=rho_l,
        update_landing_model=r_h >= rho_h and r_h > 0.0,
        update_low_level_model=r_l >= rho_l and r_l > 0.0,
        mean_planned_miss=sum(o.planned_miss for o in outcomes) / float(n),
        mean_dynamics_error=sum(o.dynamics_error for o in outcomes) / float(n),
        mean_landing_error=sum(o.landing_error for o in outcomes) / float(n),
    )


def _unpack_landing_dataset(
    segments: Sequence[SegmentOutcome]
    | Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize segment containers into batched ``(z_start, z_commanded, z_real)`` tensors."""
    if (
        isinstance(segments, tuple)
        and len(segments) == 3
        and all(isinstance(x, torch.Tensor) for x in segments)
    ):
        zs, zc, zr = segments
        if zs.ndim == 1:
            zs, zc, zr = zs.unsqueeze(0), zc.unsqueeze(0), zr.unsqueeze(0)
        return zs.detach(), zc.detach(), zr.detach()

    seg_list = list(segments)
    if len(seg_list) == 0:
        raise ValueError("Cannot fit LandingModel on an empty segment list.")

    first = seg_list[0]
    if isinstance(first, SegmentOutcome):
        zs = torch.stack([s.z_start.detach() for s in seg_list], dim=0)  # type: ignore[union-attr]
        zc = torch.stack([s.z_commanded.detach() for s in seg_list], dim=0)  # type: ignore[union-attr]
        zr = torch.stack([s.z_real.detach() for s in seg_list], dim=0)  # type: ignore[union-attr]
        return zs, zc, zr

    zs = torch.stack([s[0].detach() for s in seg_list], dim=0)  # type: ignore[index]
    zc = torch.stack([s[1].detach() for s in seg_list], dim=0)  # type: ignore[index]
    zr = torch.stack([s[2].detach() for s in seg_list], dim=0)  # type: ignore[index]
    return zs, zc, zr


class LAPAWrapper(nn.Module):
    """Closed-loop LAPA adaptation wrapper around a 2-level (or multi-level) ``HJEPA``.

    Decouples commanding from predicting in Level-2 planning using ``LandingModel``
    ``Phi`` and performs attribution-gated online adaptation of ``Phi`` and the
    Level-1 dynamics predictor ``M`` across closed-loop environment rounds.
    """

    def __init__(
        self,
        hjepa: HJEPA,
        hidden_dim: int = 64,
        rho_h: float = 0.05,
        rho_l: float = 0.50,
        success_tol: float = 0.15,
        landing_model: LandingModel | None = None,
    ) -> None:
        super().__init__()
        if hjepa.num_levels < 2:
            raise ValueError("LAPAWrapper requires an HJEPA with at least 2 levels.")
        self.hjepa = hjepa
        self.rho_h = float(rho_h)
        self.rho_l = float(rho_l)
        self.success_tol = float(success_tol)

        l2_dim = hjepa.latent_dims[1]
        self.landing_model = (
            landing_model
            if landing_model is not None
            else LandingModel(latent_dim=l2_dim, hidden_dim=hidden_dim)
        )
        if self.landing_model.latent_dim != l2_dim:
            raise ValueError(
                f"landing_model.latent_dim ({self.landing_model.latent_dim}) must match "
                f"hjepa Level-2 latent dim ({l2_dim})"
            )

        # Match device & dtype of wrapped HJEPA parameters
        try:
            ref_param = next(hjepa.parameters())
            self.landing_model.to(device=ref_param.device, dtype=ref_param.dtype)
        except StopIteration:
            pass

        self.pooled_segments: list[SegmentOutcome] = []

    def rollout_landing_aware(
        self,
        z2_start: torch.Tensor,
        macro_actions: torch.Tensor,
        include_start: bool = True,
        use_landing_model: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out Level-2 dynamics decoupling commanded subgoals from predicted landings.

        At each macro step ``k``:
          - Command: ``c_k = f_H(z_k, u_k)``
          - Predict: ``z_{k+1} = Phi(z_k, c_k)`` (if ``use_landing_model`` else ``c_k``)

        Returns:
            ``(z_landed, z_commanded)`` where ``z_landed`` has shape ``(..., H+1, D2)``
            (or ``(..., H, D2)`` when ``include_start=False``) and ``z_commanded`` has
            shape ``(..., H, D2)``.
        """
        horizon = macro_actions.shape[-2]
        predictor = self.hjepa.predictors[1]
        curr = z2_start
        landed: list[torch.Tensor] = [curr] if include_start else []
        commanded: list[torch.Tensor] = []

        for k in range(horizon):
            c_k = predictor(curr, macro_actions[..., k, :])
            commanded.append(c_k)
            curr = self.landing_model(curr, c_k) if use_landing_model else c_k
            landed.append(curr)

        return torch.stack(landed, dim=-2), torch.stack(commanded, dim=-2)

    def _optimize_high_level_landing_aware(
        self,
        z2_start: torch.Tensor,
        z2_goal: torch.Tensor,
        macro_steps: int,
        bound: float,
        cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
        planner: Literal["gd", "cem"],
        num_steps: int,
        lr: float,
        cem_samples: int,
        cem_elites: int,
        cem_iters: int,
        use_landing_model: bool,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Optimize Level-2 macro-actions so predicted landed state ``z_H`` hits ``z2_goal``."""
        batch_size = z2_start.shape[0]
        action_dim = self.hjepa.level_action_dims[1]
        device = z2_start.device
        dtype = z2_start.dtype

        def eval_cost(z_end: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
            if cost_fn is not None:
                return cost_fn(z_end, z_target)
            return (z_end - z_target).pow(2).mean(dim=-1)

        if planner == "gd":
            raw_actions = torch.zeros(
                (batch_size, macro_steps, action_dim),
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            optimizer = torch.optim.Adam([raw_actions], lr=lr)
            for _ in range(num_steps):
                optimizer.zero_grad()
                u = bound * torch.tanh(raw_actions)
                z_landed, _ = self.rollout_landing_aware(
                    z2_start,
                    u,
                    include_start=True,
                    use_landing_model=use_landing_model,
                )
                loss = eval_cost(z_landed[:, -1, :], z2_goal).mean()
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                best_u = bound * torch.tanh(raw_actions.detach())
                best_landed, best_cmd = self.rollout_landing_aware(
                    z2_start,
                    best_u,
                    include_start=True,
                    use_landing_model=use_landing_model,
                )
                final_cost = float(eval_cost(best_landed[:, -1, :], z2_goal).mean().item())
            return best_u, best_landed, best_cmd, final_cost

        if planner == "cem":
            elites_k = max(1, min(cem_elites, cem_samples))
            mean = torch.zeros((batch_size, macro_steps, action_dim), device=device, dtype=dtype)
            std = torch.full(
                (batch_size, macro_steps, action_dim),
                0.5 * bound,
                device=device,
                dtype=dtype,
            )
            with torch.no_grad():
                z_start_exp = z2_start.unsqueeze(1).expand(batch_size, cem_samples, -1)
                z_goal_exp = z2_goal.unsqueeze(1).expand(batch_size, cem_samples, -1)
                for _ in range(cem_iters):
                    eps = torch.randn(
                        (batch_size, cem_samples, macro_steps, action_dim),
                        device=device,
                        dtype=dtype,
                        generator=generator,
                    )
                    cand = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps, -bound, bound)
                    z_landed, _ = self.rollout_landing_aware(
                        z_start_exp,
                        cand,
                        include_start=True,
                        use_landing_model=use_landing_model,
                    )
                    costs = eval_cost(z_landed[:, :, -1, :], z_goal_exp)
                    elite_idx = torch.topk(costs, k=elites_k, dim=1, largest=False).indices
                    idx_exp = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(
                        batch_size, elites_k, macro_steps, action_dim
                    )
                    elites = torch.gather(cand, dim=1, index=idx_exp)
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, unbiased=False).clamp(min=0.05 * bound)

                best_u = torch.clamp(mean, -bound, bound)
                best_landed, best_cmd = self.rollout_landing_aware(
                    z2_start,
                    best_u,
                    include_start=True,
                    use_landing_model=use_landing_model,
                )
                final_cost = float(eval_cost(best_landed[:, -1, :], z2_goal).mean().item())
            return best_u, best_landed, best_cmd, final_cost

        raise ValueError(f"Unsupported planner: {planner!r}. Expected 'gd' or 'cem'.")

    def plan_landing_aware(
        self,
        obs_start: torch.Tensor,
        obs_goal: torch.Tensor,
        macro_steps: int = 2,
        l2_steps: int = 40,
        l1_steps: int = 40,
        l2_lr: float = 0.1,
        l1_lr: float = 0.1,
        planner: Literal["gd", "cem"] = "gd",
        cem_samples: int = 64,
        cem_elites: int = 12,
        cem_iters: int = 6,
        macro_action_bound: float = 1.0,
        goal_cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        use_landing_model: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Plan hierarchically by decoupling commanded subgoals from predicted landings.

        Implements Proposition 3 (*Correct, do not penalise*):
          1. Level 2 optimizes macro-actions ``u_{0:H-1}`` where each step commands
             ``c_k = f_H(z_k, u_k)`` and advances via ``z_{k+1} = Phi(z_k, c_k)``
             so that ``z_H`` reaches ``z2_goal``.
          2. Level 1 optimizes ``K`` primitive actions ``a_{0:K-1}`` in
             ``[-max_action, max_action]`` toward the **first commanded subgoal**
             ``c_0`` (not ``Phi(z_0, c_0)``), compensating for systematic shortfall.

        Supports both unbatched single observations and batched ``(B, ...)`` inputs.
        """
        if macro_steps < 1:
            raise ValueError(f"macro_steps must be >= 1, got {macro_steps}")

        unbatched = self.hjepa._is_unbatched_obs(obs_start)
        obs_s = obs_start.unsqueeze(0) if unbatched else obs_start
        obs_g = obs_goal.unsqueeze(0) if unbatched else obs_goal

        hjepa_was_training = self.hjepa.training
        phi_was_training = self.landing_model.training
        hjepa_req_grad = [p.requires_grad for p in self.hjepa.parameters()]
        phi_req_grad = [p.requires_grad for p in self.landing_model.parameters()]

        try:
            self.hjepa.eval()
            self.landing_model.eval()
            for p in self.hjepa.parameters():
                p.requires_grad_(False)
            for p in self.landing_model.parameters():
                p.requires_grad_(False)

            with torch.no_grad():
                z_starts = self.hjepa.encode_all_levels(obs_s)
                z_goals = self.hjepa.encode_all_levels(obs_g)

            z1_start, z2_start = z_starts[0], z_starts[1]
            z2_goal = z_goals[1]

            macro_actions, z2_landed, z2_commanded, l2_cost = (
                self._optimize_high_level_landing_aware(
                    z2_start=z2_start,
                    z2_goal=z2_goal,
                    macro_steps=macro_steps,
                    bound=macro_action_bound,
                    cost_fn=goal_cost_fn,
                    planner=planner,
                    num_steps=l2_steps,
                    lr=l2_lr,
                    cem_samples=cem_samples,
                    cem_elites=cem_elites,
                    cem_iters=cem_iters,
                    use_landing_model=use_landing_model,
                    generator=generator,
                )
            )

            # First commanded subgoal c_0 is sent to Level-1 MPC
            c_0 = z2_commanded[:, 0, :].detach()
            z2_pred_landing_0 = z2_landed[:, 1, :].detach()

            prim_actions, z1_plan, l1_cost = self.hjepa._optimize_level_actions(
                z_start=z1_start,
                z_target=c_0,
                horizon=self.hjepa.coarse_stride,
                action_dim=self.hjepa.action_dim,
                level=0,
                bound=self.hjepa.max_action,
                target_map=self.hjepa.encoders[1],
                cost_fn=None,
                planner=planner,
                num_steps=l1_steps,
                lr=l1_lr,
                cem_samples=cem_samples,
                cem_elites=cem_elites,
                cem_iters=cem_iters,
                generator=generator,
            )

            with torch.no_grad():
                z2_pred_term = self.hjepa.encode_level2_from_z1(z1_plan[:, -1, :]).detach()

        finally:
            for p, req in zip(self.hjepa.parameters(), hjepa_req_grad):
                p.requires_grad_(req)
            for p, req in zip(self.landing_model.parameters(), phi_req_grad):
                p.requires_grad_(req)
            if hjepa_was_training:
                self.hjepa.train()
            if phi_was_training:
                self.landing_model.train()

        if unbatched:
            return {
                "actions": prim_actions.squeeze(0),
                "macro_actions": macro_actions.squeeze(0),
                "z2_subgoal": c_0.squeeze(0),
                "z2_commanded": z2_commanded.squeeze(0),
                "z2_landed_plan": z2_landed.squeeze(0),
                "z2_predicted_landing": z2_pred_landing_0.squeeze(0),
                "z2_pred_term": z2_pred_term.squeeze(0),
                "z1_plan": z1_plan.squeeze(0),
                "level2_loss": l2_cost,
                "level1_loss": l1_cost,
            }

        return {
            "actions": prim_actions,
            "macro_actions": macro_actions,
            "z2_subgoal": c_0,
            "z2_commanded": z2_commanded,
            "z2_landed_plan": z2_landed,
            "z2_predicted_landing": z2_pred_landing_0,
            "z2_pred_term": z2_pred_term,
            "z1_plan": z1_plan,
            "level2_loss": l2_cost,
            "level1_loss": l1_cost,
        }

    def fit_landing_model(
        self,
        segments: Sequence[SegmentOutcome]
        | Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        steps: int = 200,
        lr: float = 1e-2,
        batch_size: int = 64,
        weight_decay: float = 1e-2,
        grad_clip: float = 1.0,
        seed: int = 0,
        reset_model: bool = False,
    ) -> dict[str, Any]:
        """Train ``Phi`` on pooled agent practice segments ``(z_start, z_commanded, z_real)``."""
        z_start, z_commanded, z_real = _unpack_landing_dataset(segments)

        ref_param = next(self.landing_model.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        z_start = z_start.to(device=device, dtype=dtype)
        z_commanded = z_commanded.to(device=device, dtype=dtype)
        z_real = z_real.to(device=device, dtype=dtype)

        if reset_model:
            self.landing_model.reset_near_identity()

        num_samples = z_start.shape[0]
        eff_batch = min(batch_size, num_samples)
        gen = torch.Generator(device=device).manual_seed(seed)

        was_training = self.landing_model.training
        self.landing_model.eval()
        with torch.no_grad():
            initial_loss = float(
                F.mse_loss(self.landing_model(z_start, z_commanded), z_real).item()
            )

        self.landing_model.train()
        optimizer = torch.optim.AdamW(
            self.landing_model.parameters(), lr=lr, weight_decay=weight_decay
        )
        losses: list[float] = []

        for _ in range(steps):
            if eff_batch < num_samples:
                idx = torch.randint(0, num_samples, (eff_batch,), generator=gen, device=device)
                zs_b, zc_b, zr_b = z_start[idx], z_commanded[idx], z_real[idx]
            else:
                zs_b, zc_b, zr_b = z_start, z_commanded, z_real

            optimizer.zero_grad()
            pred = self.landing_model(zs_b, zc_b)
            loss = F.mse_loss(pred, zr_b)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(self.landing_model.parameters(), grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().item()))

        self.landing_model.eval()
        with torch.no_grad():
            final_loss = float(
                F.mse_loss(self.landing_model(z_start, z_commanded), z_real).item()
            )
        if was_training:
            self.landing_model.train()

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "losses": losses,
            "num_segments": num_samples,
        }

    def adapt_low_level_model(
        self,
        segments: Sequence[SegmentOutcome],
        steps: int = 50,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Adapt Level-1 dynamics predictor ``M`` on real segment trajectories with encoders frozen."""
        valid = [s for s in segments if s.obs_seq is not None and s.actions is not None]
        if not valid:
            raise ValueError(
                "No segments with recorded (obs_seq, actions) available for low-level adaptation."
            )

        obs_seq = torch.stack([s.obs_seq.detach() for s in valid], dim=0)  # type: ignore[union-attr]
        actions = torch.stack([s.actions.detach() for s in valid], dim=0)  # type: ignore[union-attr]

        predictor = self.hjepa.predictors[0]
        ref_param = next(predictor.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        obs_seq = obs_seq.to(device=device, dtype=dtype)
        actions = actions.to(device=device, dtype=dtype)

        was_training = self.hjepa.training
        self.hjepa.eval()
        with torch.no_grad():
            z1_seq = self.hjepa.encode_level1(obs_seq)  # (N, K+1, D1)
            z1_pred_init = self.hjepa.rollout_level1(z1_seq[:, 0, :], actions, include_start=False)
            initial_loss = float(F.mse_loss(z1_pred_init, z1_seq[:, 1:, :]).item())

        predictor.train()
        optimizer = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=weight_decay)
        losses: list[float] = []
        _ = seed  # deterministic full-batch optimization over collected round segments

        for _ in range(steps):
            optimizer.zero_grad()
            # Teacher-forced 1-step prediction + multi-step rollout consistency
            z1_one_step = predictor(z1_seq[:, :-1, :], actions)
            z1_rollout = self.hjepa.rollout_level1(z1_seq[:, 0, :], actions, include_start=False)
            loss = 0.5 * F.mse_loss(z1_one_step, z1_seq[:, 1:, :]) + 0.5 * F.mse_loss(
                z1_rollout, z1_seq[:, 1:, :]
            )
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().item()))

        self.hjepa.eval()
        with torch.no_grad():
            z1_pred_final = self.hjepa.rollout_level1(z1_seq[:, 0, :], actions, include_start=False)
            final_loss = float(F.mse_loss(z1_pred_final, z1_seq[:, 1:, :]).item())
        if was_training:
            self.hjepa.train()

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "losses": losses,
            "num_segments": len(valid),
        }

    def _states_to_obs(self, env: MultiTimescalePointMassEnv, states: torch.Tensor) -> torch.Tensor:
        if self.hjepa.obs_mode == "state":
            return states
        return env.render_pixels(states)

    def run_closed_loop_round(
        self,
        env: MultiTimescalePointMassEnv,
        start_states: torch.Tensor,
        goal_states: torch.Tensor,
        num_macro_segments: int = 2,
        macro_steps: int = 2,
        success_tol: float | None = None,
        l2_steps: int = 25,
        l1_steps: int = 25,
        l2_lr: float = 0.1,
        l1_lr: float = 0.1,
        planner: Literal["gd", "cem"] = "gd",
        cem_samples: int = 32,
        cem_elites: int = 8,
        cem_iters: int = 5,
        macro_action_bound: float = 1.0,
        use_landing_model: bool = True,
        adapt: bool = True,
        pool_segments: bool = True,
        fit_steps: int = 150,
        fit_lr: float = 1e-2,
        low_level_steps: int = 40,
        low_level_lr: float = 3e-3,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Execute one closed-loop LAPA round: rollout, attribute failures, and route updates.

        Args:
            env: Environment instance (``MultiTimescalePointMassEnv``).
            start_states: Starting physical states of shape ``(B, 6)`` or ``(6,)``.
            goal_states: Goal physical states of shape ``(B, 6)`` or ``(6,)``.
            num_macro_segments: Number of closed-loop macro-replanning segments per episode.
            macro_steps: High-level planning horizon at each replanning step.
            success_tol: Landing error tolerance ``tau`` (defaults to ``self.success_tol``).
            adapt: If ``True``, apply attribution-gated updates to ``Phi`` and/or ``M``.
            pool_segments: If ``True``, append round segments to ``self.pooled_segments``
                and refit ``Phi`` on the pooled buffer.

        Returns:
            Dictionary with round metrics including ``mean_landing_error``,
            ``goal_distance``, ``r_h``, ``r_l``, ``updated_landing_model``,
            ``updated_low_level_model``, ``updated_levels``, ``segments``, and
            fit diagnostics.
        """
        if num_macro_segments < 1:
            raise ValueError(f"num_macro_segments must be >= 1, got {num_macro_segments}")

        tol = self.success_tol if success_tol is None else float(success_tol)
        curr_states = start_states.unsqueeze(0) if start_states.ndim == 1 else start_states.clone()
        goals = goal_states.unsqueeze(0) if goal_states.ndim == 1 else goal_states.clone()
        batch_size = curr_states.shape[0]
        k_stride = self.hjepa.coarse_stride

        gen = torch.Generator(device=curr_states.device).manual_seed(seed)
        initial_pos_dist = float(
            torch.linalg.vector_norm(curr_states[:, :2] - goals[:, :2], ord=2, dim=-1).mean().item()
        )
        goal_obs = self._states_to_obs(env, goals)

        round_segments: list[SegmentOutcome] = []

        for _ in range(num_macro_segments):
            curr_obs = self._states_to_obs(env, curr_states)
            with torch.no_grad():
                was_training = self.hjepa.training
                self.hjepa.eval()
                z2_start = self.hjepa.encode_level2(curr_obs).detach()
                if was_training:
                    self.hjepa.train()

            plan = self.plan_landing_aware(
                obs_start=curr_obs,
                obs_goal=goal_obs,
                macro_steps=macro_steps,
                l2_steps=l2_steps,
                l1_steps=l1_steps,
                l2_lr=l2_lr,
                l1_lr=l1_lr,
                planner=planner,
                cem_samples=cem_samples,
                cem_elites=cem_elites,
                cem_iters=cem_iters,
                macro_action_bound=macro_action_bound,
                use_landing_model=use_landing_model,
                generator=gen,
            )

            actions = plan["actions"]  # (B, K, A)
            z2_commanded = plan["z2_subgoal"]  # (B, D2)
            z2_pred_term = plan["z2_pred_term"]  # (B, D2)

            seg_obs_list = [curr_obs]
            for step_idx in range(k_stride):
                curr_states = env.step(curr_states, actions[:, step_idx, :], generator=gen)
                seg_obs_list.append(self._states_to_obs(env, curr_states))
            seg_obs_tensor = torch.stack(seg_obs_list, dim=1)  # (B, K+1, ...)

            with torch.no_grad():
                was_training = self.hjepa.training
                self.hjepa.eval()
                z2_real = self.hjepa.encode_level2(seg_obs_list[-1]).detach()
                if was_training:
                    self.hjepa.train()

            attr = attribute_segment_failure(
                z_commanded=z2_commanded,
                z_pred_term=z2_pred_term,
                z_real=z2_real,
                success_tol=tol,
                rho_h=self.rho_h,
                rho_l=self.rho_l,
            )

            for b in range(batch_size):
                round_segments.append(
                    SegmentOutcome(
                        z_start=z2_start[b].detach(),
                        z_commanded=z2_commanded[b].detach(),
                        z_pred_term=z2_pred_term[b].detach(),
                        z_real=z2_real[b].detach(),
                        planned_miss=float(attr["planned_miss"][b].item()),
                        dynamics_error=float(attr["dynamics_error"][b].item()),
                        landing_error=float(attr["landing_error"][b].item()),
                        failed=bool(attr["failed"][b].item()),
                        cause=attr["causes"][b],
                        obs_seq=seg_obs_tensor[b].detach(),
                        actions=actions[b].detach(),
                    )
                )

        if pool_segments:
            self.pooled_segments.extend(round_segments)

        summary = aggregate_segment_outcomes(round_segments, rho_h=self.rho_h, rho_l=self.rho_l)

        with torch.no_grad():
            was_training = self.hjepa.training
            self.hjepa.eval()
            final_obs = self._states_to_obs(env, curr_states)
            z2_final = self.hjepa.encode_level2(final_obs)
            z2_goal = self.hjepa.encode_level2(goal_obs)
            latent_goal_dist = float(
                torch.linalg.vector_norm(z2_final - z2_goal, ord=2, dim=-1).mean().item()
            )
            if was_training:
                self.hjepa.train()

        final_pos_dist = float(
            torch.linalg.vector_norm(curr_states[:, :2] - goals[:, :2], ord=2, dim=-1).mean().item()
        )

        updated_levels: list[str] = []
        updated_phi = False
        updated_m = False
        landing_fit_metrics: dict[str, Any] | None = None
        low_level_fit_metrics: dict[str, Any] | None = None

        if adapt:
            if summary.update_low_level_model:
                low_level_fit_metrics = self.adapt_low_level_model(
                    round_segments,
                    steps=low_level_steps,
                    lr=low_level_lr,
                    seed=seed,
                )
                updated_m = True
                updated_levels.append("low_level")

            if summary.update_landing_model:
                fit_data = self.pooled_segments if pool_segments else round_segments
                landing_fit_metrics = self.fit_landing_model(
                    fit_data,
                    steps=fit_steps,
                    lr=fit_lr,
                    seed=seed,
                )
                updated_phi = True
                updated_levels.append("landing_model")

        return {
            "mean_landing_error": summary.mean_landing_error,
            "mean_planned_miss": summary.mean_planned_miss,
            "mean_dynamics_error": summary.mean_dynamics_error,
            "goal_distance": final_pos_dist,
            "initial_goal_distance": initial_pos_dist,
            "latent_goal_distance": latent_goal_dist,
            "failure_rate": summary.failure_rate,
            "r_h": summary.r_h,
            "r_l": summary.r_l,
            "updated_landing_model": updated_phi,
            "updated_low_level_model": updated_m,
            "updated_levels": updated_levels,
            "segments": round_segments,
            "attribution": summary,
            "landing_fit_metrics": landing_fit_metrics,
            "low_level_fit_metrics": low_level_fit_metrics,
            "final_states": curr_states,
        }
