"""Two-stage LAPA closed-loop pixel rollout tuning and sweeps (Proposal #4).

Builds on ``HJEPA`` and ``LAPAWrapper`` (without modifying them) to add:
  1. ``ScaledLandingModel``: residual landing predictor
     ``Phi(z_start, z_commanded) = z_commanded + s * delta(z_start, z_commanded)``
     exposing residual output scale ``s`` and LR independently of the backbone.
  2. ``TwoStageLAPA``:
     - Stage 1: pretrain the pixel ``HJEPA`` backbone end-to-end.
     - Stage 2: freeze (or slow-update) the backbone while fitting ``Phi`` with
       separate residual/scale learning rates, optionally adapting the Level-1
       predictor ``M`` with multi-step rollout consistency when attribution
       flags low-level dynamics error (``r_L >= rho_L``).
  3. Multi-seed sweep over MPC iterations vs. macro-stride on pixel rollouts,
     reporting ``mean ± std`` for landing error, ``r_H``, ``r_L``, goal distance,
     and failure rate against an un-tuned matched baseline (and noting the
     single-seed Wave 2 ``RESULTS.md`` reference ``0.862`` / ``r_H=0.17`` /
     ``r_L=0.83``).
  4. Injected dynamics-shift calibration helper verifying that ``r_L`` and
     ``mean_dynamics_error`` react sharply when true environment dynamics shift.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv, WorldConfig
from jepa_frontier.hjepa import HJEPA, train_hjepa
from jepa_frontier.lapa import (
    LAPAWrapper,
    LandingModel,
    SegmentOutcome,
    _unpack_landing_dataset,
    aggregate_segment_outcomes,
)

BackboneMode = Literal["freeze", "slow"]

# Single-seed Wave 2 baseline recorded in RESULTS.md Section 5.
WAVE2_BASELINE_REF: dict[str, float] = {
    "mean_landing_error": 0.862,
    "r_h": 0.17,
    "r_l": 0.83,
}


class ScaledLandingModel(LandingModel):
    """``LandingModel`` with an explicit residual output scale decoupled from backbone LR.

    Computes:
        ``Phi(z_start, z_commanded) = z_commanded + s * delta(z_start, z_commanded)``
    where ``s`` can be fixed or learned with its own optimizer parameter group.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 64,
        init_scale: float = 1e-5,
        residual_scale: float = 1.0,
        learnable_scale: bool = False,
    ) -> None:
        self.learnable_scale = bool(learnable_scale)
        self._init_residual_scale = float(residual_scale)
        super().__init__(latent_dim=latent_dim, hidden_dim=hidden_dim, init_scale=init_scale)
        if self.learnable_scale:
            self.residual_scale_param: nn.Parameter | None = nn.Parameter(
                torch.tensor(self._init_residual_scale, dtype=torch.float32)
            )
            self.register_buffer("_residual_scale_buf", None)
        else:
            self.residual_scale_param = None
            self.register_buffer(
                "_residual_scale_buf",
                torch.tensor(self._init_residual_scale, dtype=torch.float32),
            )

    @property
    def residual_scale(self) -> float:
        """Current scalar residual multiplier ``s``."""
        if self.residual_scale_param is not None:
            return float(self.residual_scale_param.detach().item())
        assert self._residual_scale_buf is not None
        return float(self._residual_scale_buf.item())

    def set_residual_scale(self, value: float) -> None:
        """Update the residual multiplier ``s`` in-place."""
        v = float(value)
        with torch.no_grad():
            if self.residual_scale_param is not None:
                self.residual_scale_param.fill_(v)
            else:
                assert self._residual_scale_buf is not None
                self._residual_scale_buf.fill_(v)

    def _scale_tensor(self, like: torch.Tensor) -> torch.Tensor:
        if self.residual_scale_param is not None:
            return self.residual_scale_param.to(device=like.device, dtype=like.dtype)
        assert self._residual_scale_buf is not None
        return self._residual_scale_buf.to(device=like.device, dtype=like.dtype)

    def delta(self, z_start: torch.Tensor, z_commanded: torch.Tensor) -> torch.Tensor:
        """Predict scaled residual landing offset ``s * (z_real - z_commanded)``."""
        raw_delta = super().delta(z_start, z_commanded)
        return self._scale_tensor(raw_delta) * raw_delta

    def residual_param_groups(
        self,
        residual_lr: float,
        scale_lr: float | None = None,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Build separate AdamW param groups for residual MLP weights and ``residual_scale``."""
        mlp_params: list[nn.Parameter] = []
        scale_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name == "residual_scale_param":
                scale_params.append(param)
            else:
                mlp_params.append(param)
        groups: list[dict[str, Any]] = []
        if mlp_params:
            groups.append({"params": mlp_params, "lr": float(residual_lr), "weight_decay": float(weight_decay)})
        if scale_params:
            eff_scale_lr = float(residual_lr if scale_lr is None else scale_lr)
            groups.append({"params": scale_params, "lr": eff_scale_lr, "weight_decay": 0.0})
        return groups


@dataclass(frozen=True)
class TwoStageLAPAConfig:
    """Configuration for two-stage pixel LAPA training, tuning, and evaluation."""

    image_size: int = 16
    in_channels: int = 2
    action_dim: int = 2
    coarse_stride: int = 4
    latent_dims: tuple[int, int] = (16, 8)
    macro_action_dim: int = 6
    hidden_dim: int = 32
    lambdas: tuple[float, float] = (0.15, 0.15)
    sigreg_slices: int = 32

    # Stage 1: end-to-end HJEPA pixel pretraining
    stage1_episodes: int = 24
    stage1_horizon: int = 12
    stage1_epochs: int = 12
    stage1_batch_size: int = 12
    stage1_lr: float = 4e-3

    # Stage 2: freeze or slow-update backbone while fitting scaled residual Phi
    backbone_mode: BackboneMode = "freeze"
    backbone_lr: float = 1e-4
    residual_lr: float = 1e-2
    residual_scale: float = 1.0
    scale_lr: float = 5e-3
    learnable_scale: bool = True
    fit_steps: int = 80
    fit_batch_size: int = 32
    weight_decay: float = 1e-2
    grad_clip: float = 1.0

    # Closed-loop MPC / attribution settings
    num_macro_segments: int = 2
    macro_steps: int = 2
    planner: Literal["gd", "cem"] = "gd"
    l1_steps: int = 20
    l2_steps: int = 20
    l1_lr: float = 0.15
    l2_lr: float = 0.15
    cem_samples: int = 32
    cem_elites: int = 8
    cem_iters: int = 5
    success_tol: float = 0.25
    rho_h: float = 0.05
    rho_l: float = 0.50

    # Optional low-level predictor adaptation during Stage 2 closed-loop practice
    adapt_low_level_in_stage2: bool = True
    low_level_steps: int = 25
    low_level_lr: float = 4e-3


def _snapshot_params(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _max_param_delta(module: nn.Module, snapshot: dict[str, torch.Tensor]) -> float:
    max_diff = 0.0
    for name, p in module.named_parameters():
        diff = float((p.detach() - snapshot[name]).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def make_shifted_env(
    base_config: WorldConfig | None = None,
    *,
    dt_scale: float = 0.55,
    damping_override: float = 0.40,
    max_action_scale: float = 0.60,
    fast_noise_scale: float = 1.8,
) -> MultiTimescalePointMassEnv:
    """Create a dynamics-shifted environment for testing ``r_H`` / ``r_L`` calibration."""
    cfg = base_config or WorldConfig()
    shifted = replace(
        cfg,
        dt=cfg.dt * float(dt_scale),
        damping=float(damping_override),
        max_action=cfg.max_action * float(max_action_scale),
        fast_noise_std=cfg.fast_noise_std * float(fast_noise_scale),
    )
    return MultiTimescalePointMassEnv(shifted)


class TwoStageLAPA:
    """Two-stage pixel LAPA wrapper managing Stage-1 pretraining and Stage-2 tuning."""

    def __init__(
        self,
        config: TwoStageLAPAConfig | None = None,
        hjepa: HJEPA | None = None,
        landing_model: ScaledLandingModel | None = None,
    ) -> None:
        self.cfg = config or TwoStageLAPAConfig()
        if hjepa is None:
            self.hjepa = HJEPA(
                obs_mode="pixels",
                in_channels=self.cfg.in_channels,
                image_size=self.cfg.image_size,
                action_dim=self.cfg.action_dim,
                strides=(1, self.cfg.coarse_stride),
                latent_dims=self.cfg.latent_dims,
                macro_action_dims=(self.cfg.macro_action_dim,),
                hidden_dim=self.cfg.hidden_dim,
                lambdas=self.cfg.lambdas,
                sigreg_slices=self.cfg.sigreg_slices,
            )
        else:
            if hjepa.num_levels < 2:
                raise ValueError("TwoStageLAPA requires an HJEPA with at least 2 levels.")
            self.hjepa = hjepa

        l2_dim = self.hjepa.latent_dims[1]
        if landing_model is None:
            self.landing_model = ScaledLandingModel(
                latent_dim=l2_dim,
                hidden_dim=self.cfg.hidden_dim,
                residual_scale=self.cfg.residual_scale,
                learnable_scale=self.cfg.learnable_scale,
            )
        else:
            self.landing_model = landing_model

        self.wrapper = LAPAWrapper(
            self.hjepa,
            hidden_dim=self.cfg.hidden_dim,
            rho_h=self.cfg.rho_h,
            rho_l=self.cfg.rho_l,
            success_tol=self.cfg.success_tol,
            landing_model=self.landing_model,
        )
        self.backbone_mode: BackboneMode = self.cfg.backbone_mode
        self.stage_history: dict[str, Any] = {}

    def stage1_pretrain(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        *,
        epochs: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Stage 1: pretrain the ``HJEPA`` pixel backbone end-to-end."""
        for p in self.hjepa.parameters():
            p.requires_grad_(True)
        hist = train_hjepa(
            self.hjepa,
            obs_seq,
            action_seq,
            epochs=self.cfg.stage1_epochs if epochs is None else int(epochs),
            batch_size=self.cfg.stage1_batch_size if batch_size is None else int(batch_size),
            lr=self.cfg.stage1_lr if lr is None else float(lr),
            seed=seed,
        )
        self.stage_history["stage1"] = hist
        return hist

    def stage2_tune(
        self,
        segments: Sequence[SegmentOutcome]
        | Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        obs_seq: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,
        backbone_mode: BackboneMode | None = None,
        backbone_lr: float | None = None,
        residual_lr: float | None = None,
        scale_lr: float | None = None,
        steps: int | None = None,
        batch_size: int | None = None,
        weight_decay: float | None = None,
        grad_clip: float | None = None,
        backbone_loss_weight: float = 0.25,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Stage 2: freeze or slow-update ``HJEPA`` while fitting scaled residual ``Phi``.

        When ``backbone_mode='freeze'``, all ``HJEPA`` parameters have
        ``requires_grad_(False)`` and remain bit-for-bit unchanged.
        When ``backbone_mode='slow'``, ``HJEPA`` parameters receive their own
        ``backbone_lr`` group (typically much smaller than ``residual_lr``).
        """
        mode = self.cfg.backbone_mode if backbone_mode is None else backbone_mode
        if mode not in ("freeze", "slow"):
            raise ValueError(f"Unsupported backbone_mode {mode!r}. Expected 'freeze' or 'slow'.")
        self.backbone_mode = mode

        eff_backbone_lr = self.cfg.backbone_lr if backbone_lr is None else float(backbone_lr)
        eff_res_lr = self.cfg.residual_lr if residual_lr is None else float(residual_lr)
        eff_scale_lr = self.cfg.scale_lr if scale_lr is None else float(scale_lr)
        eff_steps = self.cfg.fit_steps if steps is None else int(steps)
        eff_batch = self.cfg.fit_batch_size if batch_size is None else int(batch_size)
        eff_wd = self.cfg.weight_decay if weight_decay is None else float(weight_decay)
        eff_clip = self.cfg.grad_clip if grad_clip is None else float(grad_clip)

        z_start, z_commanded, z_real = _unpack_landing_dataset(segments)
        ref_param = next(self.landing_model.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        z_start = z_start.to(device=device, dtype=dtype)
        z_commanded = z_commanded.to(device=device, dtype=dtype)
        z_real = z_real.to(device=device, dtype=dtype)

        backbone_snap = _snapshot_params(self.hjepa)
        residual_snap = _snapshot_params(self.landing_model)

        if mode == "freeze":
            for p in self.hjepa.parameters():
                p.requires_grad_(False)
            self.hjepa.eval()
        else:
            for p in self.hjepa.parameters():
                p.requires_grad_(True)
            self.hjepa.train()

        param_groups = self.landing_model.residual_param_groups(
            residual_lr=eff_res_lr,
            scale_lr=eff_scale_lr,
            weight_decay=eff_wd,
        )
        if mode == "slow":
            param_groups.append(
                {
                    "params": list(self.hjepa.parameters()),
                    "lr": eff_backbone_lr,
                    "weight_decay": 1e-4,
                }
            )

        optimizer = torch.optim.AdamW(param_groups)
        num_samples = z_start.shape[0]
        eff_b = min(eff_batch, num_samples)
        gen = torch.Generator(device=device).manual_seed(seed)

        self.landing_model.eval()
        with torch.no_grad():
            initial_loss = float(F.mse_loss(self.landing_model(z_start, z_commanded), z_real).item())

        self.landing_model.train()
        losses: list[float] = []
        aux_losses: list[float] = []
        use_aux = mode == "slow" and obs_seq is not None and action_seq is not None

        for _ in range(eff_steps):
            if eff_b < num_samples:
                idx = torch.randint(0, num_samples, (eff_b,), generator=gen, device=device)
                zs_b, zc_b, zr_b = z_start[idx], z_commanded[idx], z_real[idx]
            else:
                zs_b, zc_b, zr_b = z_start, z_commanded, z_real

            optimizer.zero_grad()
            pred = self.landing_model(zs_b, zc_b)
            res_loss = F.mse_loss(pred, zr_b)
            total_loss = res_loss

            if use_aux:
                assert obs_seq is not None and action_seq is not None
                aux_out = self.hjepa.compute_loss(
                    obs_seq.to(device=device, dtype=dtype),
                    action_seq.to(device=device, dtype=dtype),
                    generator=gen,
                )
                aux_l = aux_out["loss"]
                total_loss = total_loss + float(backbone_loss_weight) * aux_l
                aux_losses.append(float(aux_l.detach().item()))

            total_loss.backward()
            if eff_clip > 0:
                params_to_clip = list(self.landing_model.parameters())
                if mode == "slow":
                    params_to_clip.extend(self.hjepa.parameters())
                nn.utils.clip_grad_norm_(params_to_clip, eff_clip)
            optimizer.step()
            losses.append(float(res_loss.detach().item()))

        self.landing_model.eval()
        self.hjepa.eval()
        with torch.no_grad():
            final_loss = float(F.mse_loss(self.landing_model(z_start, z_commanded), z_real).item())

        metrics = {
            "backbone_mode": mode,
            "backbone_lr": 0.0 if mode == "freeze" else eff_backbone_lr,
            "residual_lr": eff_res_lr,
            "scale_lr": eff_scale_lr,
            "residual_scale": self.landing_model.residual_scale,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "losses": losses,
            "aux_losses": aux_losses,
            "num_segments": num_samples,
            "backbone_max_delta": _max_param_delta(self.hjepa, backbone_snap),
            "residual_max_delta": _max_param_delta(self.landing_model, residual_snap),
        }
        self.stage_history["stage2"] = metrics
        return metrics

    def _adapt_level1_multistep(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        *,
        horizon: int,
        steps: int,
        lr: float,
    ) -> dict[str, float]:
        """Adapt only ``hjepa.predictors[0]`` for multi-step latent rollout consistency."""
        predictor = self.hjepa.predictors[0]
        prev_req = [p.requires_grad for p in predictor.parameters()]
        for p in predictor.parameters():
            p.requires_grad_(True)

        self.hjepa.eval()
        with torch.no_grad():
            z1_all = self.hjepa.encode_level1(obs_seq)  # (E, T+1, D1)
            k = min(horizon, action_seq.shape[1])
            z1_init = z1_all[:, 0, :]
            pred_init = self.hjepa.rollout_level1(z1_init, action_seq[:, :k, :], include_start=False)
            initial_loss = float(F.mse_loss(pred_init, z1_all[:, 1 : k + 1, :]).item())

        predictor.train()
        opt = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            z1_one = predictor(z1_all[:, :-1, :], action_seq)
            pred_roll = self.hjepa.rollout_level1(z1_all[:, 0, :], action_seq[:, :k, :], include_start=False)
            loss = 0.5 * F.mse_loss(z1_one, z1_all[:, 1:, :]) + 0.5 * F.mse_loss(
                pred_roll, z1_all[:, 1 : k + 1, :]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            opt.step()

        self.hjepa.eval()
        with torch.no_grad():
            pred_final = self.hjepa.rollout_level1(z1_all[:, 0, :], action_seq[:, :k, :], include_start=False)
            final_loss = float(F.mse_loss(pred_final, z1_all[:, 1 : k + 1, :]).item())

        for p, req in zip(predictor.parameters(), prev_req):
            p.requires_grad_(req)
        return {"initial_loss": initial_loss, "final_loss": final_loss}

    def collect_and_tune(
        self,
        env: MultiTimescalePointMassEnv,
        start_states: torch.Tensor,
        goal_states: torch.Tensor,
        *,
        practice_obs: torch.Tensor | None = None,
        practice_actions: torch.Tensor | None = None,
        adapt_low_level: bool | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Collect closed-loop pixel segments, optionally adapt ``M``, and fit ``Phi``."""
        pre_round = self.wrapper.run_closed_loop_round(
            env,
            start_states,
            goal_states,
            num_macro_segments=self.cfg.num_macro_segments,
            macro_steps=self.cfg.macro_steps,
            success_tol=self.cfg.success_tol,
            l2_steps=self.cfg.l2_steps,
            l1_steps=self.cfg.l1_steps,
            l2_lr=self.cfg.l2_lr,
            l1_lr=self.cfg.l1_lr,
            planner=self.cfg.planner,
            cem_samples=self.cfg.cem_samples,
            cem_elites=self.cfg.cem_elites,
            cem_iters=self.cfg.cem_iters,
            use_landing_model=False,
            adapt=False,
            pool_segments=True,
            seed=seed,
        )

        do_low_level = self.cfg.adapt_low_level_in_stage2 if adapt_low_level is None else bool(adapt_low_level)
        low_level_metrics: dict[str, float] | None = None
        if do_low_level:
            if practice_obs is not None and practice_actions is not None:
                low_level_metrics = self._adapt_level1_multistep(
                    practice_obs,
                    practice_actions,
                    horizon=self.hjepa.coarse_stride,
                    steps=self.cfg.low_level_steps,
                    lr=self.cfg.low_level_lr,
                )
            elif pre_round["r_l"] >= self.cfg.rho_l:
                ll_res = self.wrapper.adapt_low_level_model(
                    pre_round["segments"],
                    steps=self.cfg.low_level_steps,
                    lr=self.cfg.low_level_lr,
                    seed=seed,
                )
                low_level_metrics = {
                    "initial_loss": float(ll_res["initial_loss"]),
                    "final_loss": float(ll_res["final_loss"]),
                }

        # Re-encode pooled segments with current encoder/backbone only when low-level changed.
        stage2_metrics = self.stage2_tune(
            self.wrapper.pooled_segments,
            obs_seq=practice_obs,
            action_seq=practice_actions,
            seed=seed,
        )
        return {
            "pre_round": pre_round,
            "low_level_metrics": low_level_metrics,
            "stage2_metrics": stage2_metrics,
        }

    def evaluate_closed_loop(
        self,
        env: MultiTimescalePointMassEnv,
        start_states: torch.Tensor,
        goal_states: torch.Tensor,
        *,
        use_landing_model: bool = True,
        l1_steps: int | None = None,
        l2_steps: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate closed-loop pixel rollouts without mutating model weights."""
        res = self.wrapper.run_closed_loop_round(
            env,
            start_states,
            goal_states,
            num_macro_segments=self.cfg.num_macro_segments,
            macro_steps=self.cfg.macro_steps,
            success_tol=self.cfg.success_tol,
            l2_steps=self.cfg.l2_steps if l2_steps is None else int(l2_steps),
            l1_steps=self.cfg.l1_steps if l1_steps is None else int(l1_steps),
            l2_lr=self.cfg.l2_lr,
            l1_lr=self.cfg.l1_lr,
            planner=self.cfg.planner,
            cem_samples=self.cfg.cem_samples,
            cem_elites=self.cfg.cem_elites,
            cem_iters=self.cfg.cem_iters,
            use_landing_model=use_landing_model,
            adapt=False,
            pool_segments=False,
            seed=seed,
        )
        return {
            "mean_landing_error": float(res["mean_landing_error"]),
            "mean_planned_miss": float(res["mean_planned_miss"]),
            "mean_dynamics_error": float(res["mean_dynamics_error"]),
            "goal_distance": float(res["goal_distance"]),
            "latent_goal_distance": float(res["latent_goal_distance"]),
            "failure_rate": float(res["failure_rate"]),
            "r_h": float(res["r_h"]),
            "r_l": float(res["r_l"]),
            "num_segments": len(res["segments"]),
        }


def evaluate_shift_calibration(
    tuner: TwoStageLAPA,
    env_nominal: MultiTimescalePointMassEnv,
    env_shifted: MultiTimescalePointMassEnv,
    start_states: torch.Tensor,
    goal_states: torch.Tensor,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare attribution metrics between nominal and dynamics-shifted environments."""
    nom = tuner.evaluate_closed_loop(env_nominal, start_states, goal_states, use_landing_model=True, seed=seed)
    shf = tuner.evaluate_closed_loop(env_shifted, start_states, goal_states, use_landing_model=True, seed=seed)
    return {
        "nominal": nom,
        "shifted": shf,
        "delta_dynamics_error": shf["mean_dynamics_error"] - nom["mean_dynamics_error"],
        "delta_landing_error": shf["mean_landing_error"] - nom["mean_landing_error"],
        "delta_r_l": shf["r_l"] - nom["r_l"],
        "delta_r_h": shf["r_h"] - nom["r_h"],
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def sweep_mpc_vs_stride(
    strides: Sequence[int] = (2, 4),
    mpc_iters: Sequence[int] = (10, 25),
    seeds: Sequence[int] = (0, 1, 2),
    *,
    base_config: TwoStageLAPAConfig | None = None,
    env_config: WorldConfig | None = None,
    eval_episodes: int = 4,
) -> list[dict[str, Any]]:
    """Multi-seed pixel rollout sweep over macro-stride vs. MPC iterations.

    For each ``(coarse_stride, mpc_iter)`` cell, compares an un-tuned baseline
    (Stage-1 pixel H-JEPA, ``use_landing_model=False``) against two-stage LAPA
    tuning (frozen backbone + fitted ``ScaledLandingModel`` + multi-step Level-1
    predictor consistency adaptation when enabled) on identical held-out pairs.
    """
    cfg_base = base_config or TwoStageLAPAConfig()
    env = MultiTimescalePointMassEnv(env_config)
    results: list[dict[str, Any]] = []

    for stride in strides:
        horizon_eval = max(cfg_base.num_macro_segments * stride, cfg_base.stage1_horizon)
        for iters in mpc_iters:
            per_seed_base: list[dict[str, Any]] = []
            per_seed_tuned: list[dict[str, Any]] = []

            for seed in seeds:
                torch.manual_seed(seed)
                cfg = replace(
                    cfg_base,
                    coarse_stride=int(stride),
                    l1_steps=int(iters),
                    l2_steps=int(iters),
                    stage1_horizon=max(cfg_base.stage1_horizon, stride * 2),
                )
                tr_data = env.collect_trajectories(
                    num_episodes=cfg.stage1_episodes,
                    horizon=cfg.stage1_horizon,
                    seed=1000 + seed * 17 + stride,
                    render=True,
                )
                ev_data = env.collect_trajectories(
                    num_episodes=eval_episodes,
                    horizon=horizon_eval,
                    seed=2000 + seed * 17 + stride,
                    render=True,
                )
                goal_idx = min(cfg.num_macro_segments * stride, ev_data["states"].shape[1] - 1)
                start_s = ev_data["states"][:, 0]
                goal_s = ev_data["states"][:, goal_idx]

                tuner = TwoStageLAPA(config=cfg)
                tuner.stage1_pretrain(tr_data["obs"], tr_data["actions"], seed=seed)

                # Un-tuned baseline on identical Stage-1 backbone and eval pairs.
                base_ev = tuner.evaluate_closed_loop(
                    env,
                    start_s,
                    goal_s,
                    use_landing_model=False,
                    l1_steps=iters,
                    l2_steps=iters,
                    seed=3000 + seed,
                )
                per_seed_base.append(base_ev)

                # Stage 2: practice rollout + multi-step Level-1 adaptation + residual Phi fit.
                tuner.collect_and_tune(
                    env,
                    tr_data["states"][:eval_episodes, 0],
                    tr_data["states"][:eval_episodes, min(goal_idx, tr_data["states"].shape[1] - 1)],
                    practice_obs=tr_data["obs"],
                    practice_actions=tr_data["actions"],
                    seed=4000 + seed,
                )
                tuned_ev = tuner.evaluate_closed_loop(
                    env,
                    start_s,
                    goal_s,
                    use_landing_model=True,
                    l1_steps=iters,
                    l2_steps=iters,
                    seed=3000 + seed,
                )
                per_seed_tuned.append(tuned_ev)

            metrics_keys = ("mean_landing_error", "r_h", "r_l", "goal_distance", "failure_rate", "mean_dynamics_error")
            base_agg: dict[str, tuple[float, float]] = {
                k: _mean_std([r[k] for r in per_seed_base]) for k in metrics_keys
            }
            tuned_agg: dict[str, tuple[float, float]] = {
                k: _mean_std([r[k] for r in per_seed_tuned]) for k in metrics_keys
            }
            results.append(
                {
                    "coarse_stride": int(stride),
                    "mpc_iters": int(iters),
                    "num_seeds": len(seeds),
                    "baseline": base_agg,
                    "tuned": tuned_agg,
                    "delta_landing_error": tuned_agg["mean_landing_error"][0] - base_agg["mean_landing_error"][0],
                    "delta_r_l": tuned_agg["r_l"][0] - base_agg["r_l"][0],
                }
            )

    return results


def _fmt_pm(pair: tuple[float, float], digits: int = 3) -> str:
    mean, std = pair
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def run_benchmark() -> str:
    """Run a CPU-only multi-seed synthetic LAPA pixel tuning & shift-calibration benchmark."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    cfg = TwoStageLAPAConfig(
        image_size=16,
        latent_dims=(16, 8),
        hidden_dim=32,
        sigreg_slices=32,
        stage1_episodes=20,
        stage1_horizon=12,
        stage1_epochs=10,
        stage1_batch_size=10,
        stage1_lr=4e-3,
        backbone_mode="freeze",
        residual_lr=1e-2,
        residual_scale=1.0,
        scale_lr=5e-3,
        learnable_scale=True,
        fit_steps=60,
        adapt_low_level_in_stage2=True,
        low_level_steps=20,
        num_macro_segments=2,
        macro_steps=2,
        success_tol=0.25,
    )
    sweep = sweep_mpc_vs_stride(
        strides=(2, 4),
        mpc_iters=(8, 24),
        seeds=(0, 1, 2),
        base_config=cfg,
        eval_episodes=4,
    )

    # Dynamics-shift calibration check (single deterministic seed, CPU synthetic).
    torch.manual_seed(7)
    env_nom = MultiTimescalePointMassEnv()
    env_shf = make_shifted_env(env_nom.cfg, dt_scale=0.50, damping_override=0.35, max_action_scale=0.55)
    tr_nom = env_nom.collect_trajectories(num_episodes=20, horizon=12, seed=501, render=True)
    ev_nom = env_nom.collect_trajectories(num_episodes=6, horizon=8, seed=502, render=True)
    cal_tuner = TwoStageLAPA(config=replace(cfg, coarse_stride=4, l1_steps=20, l2_steps=20))
    cal_tuner.stage1_pretrain(tr_nom["obs"], tr_nom["actions"], seed=7)
    cal_tuner.collect_and_tune(
        env_nom,
        tr_nom["states"][:4, 0],
        tr_nom["states"][:4, 8],
        practice_obs=tr_nom["obs"],
        practice_actions=tr_nom["actions"],
        seed=7,
    )
    shift_res = evaluate_shift_calibration(
        cal_tuner,
        env_nom,
        env_shf,
        ev_nom["states"][:, 0],
        ev_nom["states"][:, 8],
        seed=503,
    )
    elapsed = time.perf_counter() - t0

    lines: list[str] = [
        "### Proposal #4: Two-Stage LAPA Closed-Loop Pixel Rollout Tuning (CPU Synthetic Run)",
        "",
        "Environment: CPU-only, 1 thread (`torch.set_num_threads(1)`), synthetic `MultiTimescalePointMassEnv` `16x16` 2-channel pixels.",
        f"Reference single-seed Wave 2 `RESULTS.md` baseline (state-mode): landing err `{WAVE2_BASELINE_REF['mean_landing_error']:.3f}`, `r_H={WAVE2_BASELINE_REF['r_h']:.2f}`, `r_L={WAVE2_BASELINE_REF['r_l']:.2f}`.",
        "Below reports matched multi-seed (`n=3`) **pixel-mode** un-tuned baseline vs. two-stage tuned (`freeze` backbone + `ScaledLandingModel` + multi-step Level-1 consistency):",
        "",
        "| Stride K | MPC Iters | Baseline Err | Tuned Err | Baseline `r_H` | Tuned `r_H` | Baseline `r_L` | Tuned `r_L` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in sweep:
        b = row["baseline"]
        t = row["tuned"]
        lines.append(
            f"| {row['coarse_stride']} | {row['mpc_iters']} | "
            f"{_fmt_pm(b['mean_landing_error'])} | {_fmt_pm(t['mean_landing_error'])} | "
            f"{_fmt_pm(b['r_h'])} | {_fmt_pm(t['r_h'])} | "
            f"{_fmt_pm(b['r_l'])} | {_fmt_pm(t['r_l'])} |"
        )

    nom = shift_res["nominal"]
    shf = shift_res["shifted"]
    lines.extend(
        [
            "",
            "### Injected Dynamics-Shift Calibration (CPU Synthetic Run)",
            "",
            "| Regime | Landing Err | Dynamics Err | Planned Miss | `r_H` | `r_L` |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Nominal | {nom['mean_landing_error']:.3f} | {nom['mean_dynamics_error']:.3f} | {nom['mean_planned_miss']:.3f} | {nom['r_h']:.2f} | {nom['r_l']:.2f} |",
            f"| Shifted (`dt*0.5`, `damping=0.35`) | {shf['mean_landing_error']:.3f} | {shf['mean_dynamics_error']:.3f} | {shf['mean_planned_miss']:.3f} | {shf['r_h']:.2f} | {shf['r_l']:.2f} |",
            "",
            f"Runtime: {elapsed:.2f}s (synthetic CPU-only, 1 thread).",
        ]
    )
    return "\n".join(lines)
