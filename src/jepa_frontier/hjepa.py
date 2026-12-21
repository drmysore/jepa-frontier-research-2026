"""H-JEPA: End-to-End Hierarchical Joint-Embedding Predictive Architecture World Models.

Reference:
    Zhang, Terver, Rabbat, LeCun & Balestriero (Oct/Nov 2026).
    "H-JEPA: End-to-End Hierarchical JEPA World Models."
    arXiv:2610.06805.

Implements an N-level (default 2-level) hierarchical JEPA world model trained
end-to-end with SIGReg anti-collapse regularization at every hierarchy level:
  - Level 1 (fine stride = 1): encodes raw observations (state vectors or 2D
    pixel frames) into ``z1`` (dim ``D1``), predicts ``z1_{t+1}`` from
    ``(z1_t, a_t)`` under ``L1 = pred_loss_1 + lambda1 * SIGReg(z1)``.
  - Level l >= 2 (coarse stride S_l, e.g. K=4): encodes Level-(l-1) latents into
    a distinct, more abstract latent space ``z_l = E_l(z_{l-1})`` (dim ``D_l``),
    encodes macro-actions ``u_k = MacroActionEncoder(u^{(l-1)}_{kK:(k+1)K})``,
    and predicts ``z_{l, (k+1)K}`` from ``(z_{l, kK}, u_k)`` under
    ``L_l = pred_loss_l + lambda_l * SIGReg(z_l)``.
  - Crucially, gradients from higher levels flow end-to-end through lower-level
    encoders without stop-gradients or EMA target networks.
  - Top-down hierarchical planning (``plan_hierarchical``): plans macro-actions
    in the abstract Level-2 space toward ``z2_goal`` to select an abstract
    subgoal ``z2_subgoal``, then optimizes primitive actions ``a_{0:K-1}`` in
    Level 1 so ``E2(rollout_1(z1_start, a)[-1])`` matches ``z2_subgoal``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg, effective_rank


@dataclass(frozen=True)
class HJEPAConfig:
    """Configuration for an N-level H-JEPA world model."""

    obs_mode: Literal["state", "pixels"] = "state"
    obs_dim: int = 6
    in_channels: int = 2
    image_size: int = 16
    action_dim: int = 2
    strides: tuple[int, ...] = (1, 4)
    latent_dims: tuple[int, ...] = (16, 8)
    macro_action_dims: tuple[int, ...] = (8,)
    hidden_dim: int = 64
    lambdas: tuple[float, ...] = (0.1, 0.1)
    level_weights: tuple[float, ...] = (1.0, 1.0)
    sigreg_slices: int = 128
    sigreg_knots: int = 17
    sigreg_scale_by_n: bool = True
    max_action: float = 1.0
    macro_action_mode: Literal["mlp", "mean"] = "mlp"


class StateEncoder(nn.Module):
    """MLP encoder mapping state-vector observations ``(..., obs_dim)`` to ``(..., latent_dim)``."""

    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected state obs with last dim {self.obs_dim}, got shape {tuple(obs.shape)}"
            )
        orig_shape = obs.shape[:-1]
        z = self.net(obs.reshape(-1, self.obs_dim))
        return z.reshape(*orig_shape, self.latent_dim)


class PixelEncoder(nn.Module):
    """Lightweight CPU-friendly CNN encoder mapping ``(..., C, H, W)`` frames to ``(..., latent_dim)``."""

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        hidden_dim: int = 64,
        image_size: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim < 3 or obs.shape[-3] != self.in_channels:
            raise ValueError(
                f"Expected pixel obs of shape (..., {self.in_channels}, H, W), got {tuple(obs.shape)}"
            )
        orig_shape = obs.shape[:-3]
        c, h, w = obs.shape[-3:]
        flat = obs.reshape(-1, c, h, w)
        z = self.head(self.conv(flat))
        return z.reshape(*orig_shape, self.latent_dim)


class AbstractEncoder(nn.Module):
    """Higher-level encoder ``E_l`` mapping lower-level latents ``z_{l-1}`` to ``z_l``."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z_prev: torch.Tensor) -> torch.Tensor:
        if z_prev.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected input latent dim {self.in_dim}, got shape {tuple(z_prev.shape)}"
            )
        orig_shape = z_prev.shape[:-1]
        z = self.net(z_prev.reshape(-1, self.in_dim))
        return z.reshape(*orig_shape, self.out_dim)


class MacroActionEncoder(nn.Module):
    """Encodes a window of ``K`` lower-level actions into a bounded macro-action vector ``u_k``.

    Supports either:
      - ``mode="mlp"``: concatenates the ``K`` actions and maps via an MLP + ``tanh``
        into ``[-1, 1]^macro_action_dim``.
      - ``mode="mean"``: aggregates the ``K`` actions by averaging (requires
        ``macro_action_dim == action_dim``).
    """

    def __init__(
        self,
        action_dim: int,
        stride_ratio: int,
        macro_action_dim: int,
        hidden_dim: int = 64,
        mode: Literal["mlp", "mean"] = "mlp",
    ) -> None:
        super().__init__()
        if stride_ratio < 1:
            raise ValueError(f"stride_ratio must be >= 1, got {stride_ratio}")
        if mode not in ("mlp", "mean"):
            raise ValueError(f"Unsupported macro_action mode: {mode}")
        if mode == "mean" and macro_action_dim != action_dim:
            raise ValueError(
                f"mode='mean' requires macro_action_dim ({macro_action_dim}) == action_dim ({action_dim})"
            )
        self.action_dim = action_dim
        self.stride_ratio = stride_ratio
        self.macro_action_dim = macro_action_dim
        self.mode = mode

        if mode == "mlp":
            self.net: nn.Module | None = nn.Sequential(
                nn.Linear(action_dim * stride_ratio, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, macro_action_dim),
                nn.Tanh(),
            )
        else:
            self.net = None

    def forward(self, action_chunks: torch.Tensor) -> torch.Tensor:
        """Encode action chunks of shape ``(..., K, action_dim)`` to ``(..., macro_action_dim)``."""
        if action_chunks.ndim < 2 or action_chunks.shape[-2:] != (
            self.stride_ratio,
            self.action_dim,
        ):
            raise ValueError(
                f"Expected action_chunks of shape (..., {self.stride_ratio}, {self.action_dim}), "
                f"got {tuple(action_chunks.shape)}"
            )
        if self.mode == "mean":
            return action_chunks.mean(dim=-2)
        orig_shape = action_chunks.shape[:-2]
        flat = action_chunks.reshape(-1, self.stride_ratio * self.action_dim)
        assert self.net is not None
        out = self.net(flat)
        return out.reshape(*orig_shape, self.macro_action_dim)


class LatentPredictor(nn.Module):
    """Action-conditioned residual latent dynamics predictor ``z_{t+S} = z_t + f(z_t, u_t)``."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, action], dim=-1)
        return z + self.net(x)


class HJEPA(nn.Module):
    """End-to-End N-Level Hierarchical JEPA World Model (Zhang et al., 2026).

    Level indices are 0-based internally (``0`` = Level 1 fine stride 1,
    ``1`` = Level 2 coarse stride ``K``, ..., ``L-1`` = Level L).
    Convenience wrappers (``encode_level1``, ``encode_level2``, ``rollout_level1``,
    ``rollout_level2``) are provided for the canonical 2-level hierarchy.
    """

    def __init__(
        self,
        obs_mode: Literal["state", "pixels"] = "state",
        obs_dim: int = 6,
        in_channels: int = 2,
        image_size: int = 16,
        action_dim: int = 2,
        strides: tuple[int, ...] = (1, 4),
        latent_dims: tuple[int, ...] = (16, 8),
        macro_action_dims: tuple[int, ...] | int | None = None,
        hidden_dim: int = 64,
        lambdas: tuple[float, ...] | float = (0.1, 0.1),
        level_weights: tuple[float, ...] | float = (1.0, 1.0),
        sigreg_slices: int = 128,
        sigreg_knots: int = 17,
        sigreg_scale_by_n: bool = True,
        max_action: float = 1.0,
        macro_action_mode: Literal["mlp", "mean"] = "mlp",
        obs_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if len(strides) < 2:
            raise ValueError(f"H-JEPA requires at least 2 hierarchy levels, got strides={strides}")
        if len(latent_dims) != len(strides):
            raise ValueError(
                f"latent_dims length ({len(latent_dims)}) must match strides length ({len(strides)})"
            )
        if strides[0] != 1:
            raise ValueError(f"Level 1 stride must be 1, got strides[0]={strides[0]}")

        relative_strides: list[int] = [1]
        for i in range(1, len(strides)):
            if strides[i] <= strides[i - 1] or strides[i] % strides[i - 1] != 0:
                raise ValueError(
                    f"Each stride must be a strictly larger integer multiple of the previous stride; "
                    f"got strides={strides}"
                )
            relative_strides.append(strides[i] // strides[i - 1])

        num_levels = len(strides)
        self.num_levels = num_levels
        self.obs_mode = obs_mode
        self.obs_dim = obs_dim
        self.in_channels = in_channels
        self.image_size = image_size
        self.action_dim = action_dim
        self.strides = tuple(int(s) for s in strides)
        self.relative_strides = tuple(relative_strides)
        self.latent_dims = tuple(int(d) for d in latent_dims)
        self.max_action = float(max_action)

        if macro_action_dims is None:
            if macro_action_mode == "mean":
                resolved_macro_dims = tuple(action_dim for _ in range(num_levels - 1))
            else:
                resolved_macro_dims = tuple(8 for _ in range(num_levels - 1))
        elif isinstance(macro_action_dims, int):
            resolved_macro_dims = tuple(macro_action_dims for _ in range(num_levels - 1))
        else:
            resolved_macro_dims = tuple(int(m) for m in macro_action_dims)
        if len(resolved_macro_dims) != num_levels - 1:
            raise ValueError(
                f"macro_action_dims length ({len(resolved_macro_dims)}) must be num_levels - 1 ({num_levels - 1})"
            )
        self.macro_action_dims = resolved_macro_dims
        self.level_action_dims = (action_dim, *resolved_macro_dims)

        if isinstance(lambdas, (int, float)):
            self.lambdas = tuple(float(lambdas) for _ in range(num_levels))
        else:
            if len(lambdas) != num_levels:
                raise ValueError(
                    f"lambdas length ({len(lambdas)}) must match num_levels ({num_levels})"
                )
            self.lambdas = tuple(float(lam) for lam in lambdas)

        if isinstance(level_weights, (int, float)):
            self.level_weights = tuple(float(level_weights) for _ in range(num_levels))
        else:
            if len(level_weights) != num_levels:
                raise ValueError(
                    f"level_weights length ({len(level_weights)}) must match num_levels ({num_levels})"
                )
            self.level_weights = tuple(float(w) for w in level_weights)

        # Level-1 observation encoder (configurable for state vectors or 2D pixel frames)
        if obs_encoder is not None:
            level1_encoder = obs_encoder
        elif obs_mode == "state":
            level1_encoder = StateEncoder(obs_dim, self.latent_dims[0], hidden_dim=hidden_dim)
        elif obs_mode == "pixels":
            level1_encoder = PixelEncoder(
                in_channels, self.latent_dims[0], hidden_dim=hidden_dim, image_size=image_size
            )
        else:
            raise ValueError(f"Unsupported obs_mode: {obs_mode!r}. Expected 'state' or 'pixels'.")

        encoders: list[nn.Module] = [level1_encoder]
        for lvl in range(1, num_levels):
            encoders.append(
                AbstractEncoder(
                    self.latent_dims[lvl - 1],
                    self.latent_dims[lvl],
                    hidden_dim=hidden_dim,
                )
            )
        self.encoders = nn.ModuleList(encoders)

        macro_encoders: list[nn.Module] = []
        for lvl in range(1, num_levels):
            macro_encoders.append(
                MacroActionEncoder(
                    action_dim=self.level_action_dims[lvl - 1],
                    stride_ratio=self.relative_strides[lvl],
                    macro_action_dim=self.level_action_dims[lvl],
                    hidden_dim=hidden_dim,
                    mode=macro_action_mode,
                )
            )
        self.macro_action_encoders = nn.ModuleList(macro_encoders)

        self.predictors = nn.ModuleList(
            [
                LatentPredictor(
                    latent_dim=self.latent_dims[lvl],
                    action_dim=self.level_action_dims[lvl],
                    hidden_dim=hidden_dim,
                )
                for lvl in range(num_levels)
            ]
        )

        self.sigregs = nn.ModuleList(
            [
                SIGReg(
                    num_slices=sigreg_slices,
                    num_knots=sigreg_knots,
                    scale_by_n=sigreg_scale_by_n,
                )
                for _ in range(num_levels)
            ]
        )

    @classmethod
    def from_config(cls, config: HJEPAConfig) -> HJEPA:
        """Instantiate an ``HJEPA`` model from an ``HJEPAConfig`` dataclass."""
        return cls(
            obs_mode=config.obs_mode,
            obs_dim=config.obs_dim,
            in_channels=config.in_channels,
            image_size=config.image_size,
            action_dim=config.action_dim,
            strides=config.strides,
            latent_dims=config.latent_dims,
            macro_action_dims=config.macro_action_dims,
            hidden_dim=config.hidden_dim,
            lambdas=config.lambdas,
            level_weights=config.level_weights,
            sigreg_slices=config.sigreg_slices,
            sigreg_knots=config.sigreg_knots,
            sigreg_scale_by_n=config.sigreg_scale_by_n,
            max_action=config.max_action,
            macro_action_mode=config.macro_action_mode,
        )

    @property
    def coarse_stride(self) -> int:
        """Stride ``K`` of Level 2 relative to Level 1."""
        return self.relative_strides[1]

    def encode_all_levels(self, obs: torch.Tensor) -> list[torch.Tensor]:
        """Encode observations through all hierarchy levels end-to-end.

        Returns ``[z_1, z_2, ..., z_L]`` with gradients flowing through every encoder.
        """
        latents: list[torch.Tensor] = []
        h = self.encoders[0](obs)
        latents.append(h)
        for lvl in range(1, self.num_levels):
            h = self.encoders[lvl](h)
            latents.append(h)
        return latents

    def encode_level(self, obs: torch.Tensor, level: int = 0) -> torch.Tensor:
        """Encode observations directly to 0-indexed hierarchy ``level``."""
        if not 0 <= level < self.num_levels:
            raise ValueError(f"level must be in [0, {self.num_levels - 1}], got {level}")
        h = self.encoders[0](obs)
        for lvl in range(1, level + 1):
            h = self.encoders[lvl](h)
        return h

    def encode_level1(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode raw observations into Level-1 fine latents ``z1``."""
        return self.encoders[0](obs)

    def encode_level2_from_z1(self, z1: torch.Tensor) -> torch.Tensor:
        """Map Level-1 latents ``z1`` into Level-2 abstract latents ``z2 = E2(z1)``."""
        return self.encoders[1](z1)

    def encode_level2(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode raw observations into Level-2 abstract latents ``z2 = E2(E1(obs))``."""
        return self.encoders[1](self.encoders[0](obs))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Duck-typed world-model encoder returning Level-1 latents ``z1``."""
        return self.encode_level1(obs)

    def encode_action_hierarchy(self, actions: torch.Tensor) -> list[torch.Tensor]:
        """Build action sequences for every level from primitive actions ``(B, T, A)``.

        Level 0 keeps the primitive actions ``(B, T, A)``. Each higher level ``l``
        groups consecutive windows of length ``relative_strides[l]`` from level ``l-1``
        and passes them through ``macro_action_encoders[l - 1]``.
        """
        if actions.ndim != 3:
            raise ValueError(f"Expected actions of shape (B, T, A), got {tuple(actions.shape)}")
        level_actions: list[torch.Tensor] = [actions]
        curr = actions
        for lvl in range(1, self.num_levels):
            k = self.relative_strides[lvl]
            b, t_curr, a_dim = curr.shape
            n_macro = t_curr // k
            if n_macro < 1:
                raise ValueError(
                    f"Action sequence length {actions.shape[1]} is too short for level {lvl + 1} "
                    f"(cumulative stride {self.strides[lvl]})"
                )
            chunks = curr[:, : n_macro * k, :].reshape(b, n_macro, k, a_dim)
            curr = self.macro_action_encoders[lvl - 1](chunks)
            level_actions.append(curr)
        return level_actions

    def predict_step(self, z: torch.Tensor, action: torch.Tensor, level: int = 0) -> torch.Tensor:
        """Predict next latent at 0-indexed ``level``."""
        return self.predictors[level](z, action)

    def rollout_level(
        self,
        z_start: torch.Tensor,
        actions: torch.Tensor,
        level: int = 0,
        include_start: bool = True,
    ) -> torch.Tensor:
        """Autoregressively roll out latent dynamics at 0-indexed ``level``.

        Args:
            z_start: Starting latent of shape ``(..., D_l)``.
            actions: Action (or macro-action) sequence of shape ``(..., H, A_l)``.
            level: 0-indexed hierarchy level.
            include_start: If ``True``, returns ``(..., H+1, D_l)`` with ``z_start`` at index 0;
                otherwise returns ``(..., H, D_l)`` for predicted horizons ``1..H``.
        """
        if not 0 <= level < self.num_levels:
            raise ValueError(f"level must be in [0, {self.num_levels - 1}], got {level}")
        horizon = actions.shape[-2]
        predictor = self.predictors[level]
        curr = z_start
        traj = [curr] if include_start else []
        for t in range(horizon):
            curr = predictor(curr, actions[..., t, :])
            traj.append(curr)
        return torch.stack(traj, dim=-2)

    def rollout_level1(
        self,
        z1_start: torch.Tensor,
        actions: torch.Tensor,
        include_start: bool = True,
    ) -> torch.Tensor:
        """Autoregressively roll out Level-1 fine dynamics."""
        return self.rollout_level(z1_start, actions, level=0, include_start=include_start)

    def rollout_level2(
        self,
        z2_start: torch.Tensor,
        macro_actions: torch.Tensor,
        include_start: bool = True,
    ) -> torch.Tensor:
        """Autoregressively roll out Level-2 coarse dynamics."""
        return self.rollout_level(z2_start, macro_actions, level=1, include_start=include_start)

    def rollout(
        self,
        z_start: torch.Tensor,
        actions: torch.Tensor,
        include_start: bool = True,
    ) -> torch.Tensor:
        """Duck-typed world-model rollout using Level-1 fine dynamics."""
        return self.rollout_level1(z_start, actions, include_start=include_start)

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Compute end-to-end hierarchical predictive + SIGReg loss across all levels.

        Args:
            obs_seq: Observation sequence of shape ``(B, T+1, obs_dim)`` for state mode
                or ``(B, T+1, C, H, W)`` for pixel mode.
            action_seq: Primitive action sequence of shape ``(B, T, action_dim)``.
            generator: Optional PRNG generator for deterministic SIGReg slice sampling.

        Returns:
            Dictionary containing total ``loss``, per-level ``level_losses``,
            ``pred_losses``, ``sigreg_losses``, ``latents``, and Level-1/Level-2
            convenience scalar keys (``loss_l1``, ``loss_l2``, etc.).
        """
        if obs_seq.shape[0] != action_seq.shape[0]:
            raise ValueError(
                f"Batch size mismatch: obs_seq {obs_seq.shape[0]} vs action_seq {action_seq.shape[0]}"
            )
        t_steps = action_seq.shape[1]
        if obs_seq.shape[1] != t_steps + 1:
            raise ValueError(
                f"Expected obs_seq time dim {t_steps + 1} (T+1), got {obs_seq.shape[1]}"
            )

        latents = self.encode_all_levels(obs_seq)
        level_actions = self.encode_action_hierarchy(action_seq)

        level_losses: list[torch.Tensor] = []
        pred_losses: list[torch.Tensor] = []
        sigreg_losses: list[torch.Tensor] = []

        total_loss = torch.zeros((), device=action_seq.device, dtype=action_seq.dtype)

        for lvl in range(self.num_levels):
            stride = self.strides[lvl]
            z_all = latents[lvl]  # (B, T+1, D_l)
            u_seq = level_actions[lvl]  # (B, N_l, A_l)
            n_steps = u_seq.shape[1]

            # Strided grid z_{k*S} -> z_{(k+1)*S} for k = 0 .. n_steps - 1
            z_grid = z_all[:, : n_steps * stride + 1 : stride, :]  # (B, n_steps + 1, D_l)
            z_src = z_grid[:, :-1, :]
            z_tgt = z_grid[:, 1:, :]
            z_pred = self.predictors[lvl](z_src, u_seq)

            pred_loss = F.mse_loss(z_pred, z_tgt)
            sigreg_loss = self.sigregs[lvl](z_all, generator=generator)
            if self.sigregs[lvl].scale_by_n:
                sigreg_loss = sigreg_loss / float(z_all.shape[1])
            lvl_loss = pred_loss + self.lambdas[lvl] * sigreg_loss

            pred_losses.append(pred_loss)
            sigreg_losses.append(sigreg_loss)
            level_losses.append(lvl_loss)
            total_loss = total_loss + self.level_weights[lvl] * lvl_loss

        return {
            "loss": total_loss,
            "level_losses": level_losses,
            "pred_losses": pred_losses,
            "sigreg_losses": sigreg_losses,
            "latents": latents,
            "loss_l1": level_losses[0],
            "loss_l2": level_losses[1],
            "pred_loss_l1": pred_losses[0],
            "pred_loss_l2": pred_losses[1],
            "sigreg_loss_l1": sigreg_losses[0],
            "sigreg_loss_l2": sigreg_losses[1],
        }

    def _is_unbatched_obs(self, obs: torch.Tensor) -> bool:
        if self.obs_mode == "state":
            return obs.ndim == 1
        return obs.ndim == 3

    def _optimize_level_actions(
        self,
        z_start: torch.Tensor,
        z_target: torch.Tensor,
        horizon: int,
        action_dim: int,
        level: int,
        bound: float,
        target_map: Callable[[torch.Tensor], torch.Tensor] | None,
        cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
        planner: Literal["gd", "cem"],
        num_steps: int,
        lr: float,
        cem_samples: int,
        cem_elites: int,
        cem_iters: int,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Optimize an action sequence at ``level`` so the terminal (optionally mapped) state hits ``z_target``."""
        batch_size = z_start.shape[0]
        device = z_start.device
        dtype = z_start.dtype

        def eval_cost(z_end: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
            mapped = target_map(z_end) if target_map is not None else z_end
            if cost_fn is not None:
                return cost_fn(mapped, z_goal)
            return (mapped - z_goal).pow(2).mean(dim=-1)

        if planner == "gd":
            raw_actions = torch.zeros(
                (batch_size, horizon, action_dim),
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
            optimizer = torch.optim.Adam([raw_actions], lr=lr)
            final_cost = 0.0
            for _ in range(num_steps):
                optimizer.zero_grad()
                actions = bound * torch.tanh(raw_actions)
                traj = self.rollout_level(z_start, actions, level=level, include_start=True)
                costs = eval_cost(traj[:, -1, :], z_target)
                loss = costs.mean()
                loss.backward()
                optimizer.step()
                final_cost = float(loss.detach().item())

            with torch.no_grad():
                best_actions = bound * torch.tanh(raw_actions.detach())
                best_traj = self.rollout_level(
                    z_start, best_actions, level=level, include_start=True
                )
                final_cost = float(eval_cost(best_traj[:, -1, :], z_target).mean().item())
            return best_actions, best_traj, final_cost

        if planner == "cem":
            elites_k = max(1, min(cem_elites, cem_samples))
            mean = torch.zeros((batch_size, horizon, action_dim), device=device, dtype=dtype)
            std = torch.full((batch_size, horizon, action_dim), 0.5 * bound, device=device, dtype=dtype)
            with torch.no_grad():
                z_start_exp = z_start.unsqueeze(1).expand(batch_size, cem_samples, -1)
                z_target_exp = z_target.unsqueeze(1).expand(batch_size, cem_samples, -1)
                for _ in range(cem_iters):
                    eps = torch.randn(
                        (batch_size, cem_samples, horizon, action_dim),
                        device=device,
                        dtype=dtype,
                        generator=generator,
                    )
                    cand = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * eps, -bound, bound)
                    traj = self.rollout_level(z_start_exp, cand, level=level, include_start=True)
                    costs = eval_cost(traj[:, :, -1, :], z_target_exp)  # (B, S)
                    elite_idx = torch.topk(costs, k=elites_k, dim=1, largest=False).indices
                    idx_exp = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(
                        batch_size, elites_k, horizon, action_dim
                    )
                    elites = torch.gather(cand, dim=1, index=idx_exp)
                    mean = elites.mean(dim=1)
                    std = elites.std(dim=1, unbiased=False).clamp(min=0.05 * bound)

                best_actions = torch.clamp(mean, -bound, bound)
                best_traj = self.rollout_level(
                    z_start, best_actions, level=level, include_start=True
                )
                final_cost = float(eval_cost(best_traj[:, -1, :], z_target).mean().item())
            return best_actions, best_traj, final_cost

        raise ValueError(f"Unsupported planner: {planner!r}. Expected 'gd' or 'cem'.")

    def plan_hierarchical(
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
        goal_cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Top-down hierarchical planning from ``obs_start`` toward ``obs_goal``.

        For a 2-level hierarchy:
          1. Level 2 plans ``macro_steps`` abstract macro-actions toward ``z2_goal``
             (via gradient descent or CEM) and extracts the first abstract subgoal
             ``z2_subgoal = z2_plan[:, 1]``.
          2. Level 1 optimizes ``K`` primitive actions ``a_{0:K-1}`` bounded in
             ``[-max_action, max_action]`` so that
             ``E2(rollout_1(z1_start, a)[-1])`` matches ``z2_subgoal`` in Level-2's
             abstract space.

        For ``num_levels > 2``, planning cascades top-down from the coarsest level
        down to Level 1, producing one subgoal per level.

        Supports both unbatched single observations and batched ``(B, ...)`` inputs.
        """
        if macro_steps < 1:
            raise ValueError(f"macro_steps must be >= 1, got {macro_steps}")

        unbatched = self._is_unbatched_obs(obs_start)
        obs_s = obs_start.unsqueeze(0) if unbatched else obs_start
        obs_g = obs_goal.unsqueeze(0) if unbatched else obs_goal

        was_training = self.training
        prev_req_grad = [p.requires_grad for p in self.parameters()]
        try:
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

            with torch.no_grad():
                z_starts = self.encode_all_levels(obs_s)
                z_goals = self.encode_all_levels(obs_g)

            # Top level plans toward goal in coarsest abstract space
            top_lvl = self.num_levels - 1
            top_actions, top_traj, top_cost = self._optimize_level_actions(
                z_start=z_starts[top_lvl],
                z_target=z_goals[top_lvl],
                horizon=macro_steps,
                action_dim=self.level_action_dims[top_lvl],
                level=top_lvl,
                bound=1.0,
                target_map=None,
                cost_fn=goal_cost_fn,
                planner=planner,
                num_steps=l2_steps,
                lr=l2_lr,
                cem_samples=cem_samples,
                cem_elites=cem_elites,
                cem_iters=cem_iters,
                generator=generator,
            )

            level_plans: dict[int, torch.Tensor] = {top_lvl: top_traj}
            level_actions: dict[int, torch.Tensor] = {top_lvl: top_actions}
            level_costs: dict[int, float] = {top_lvl: top_cost}
            subgoals: dict[int, torch.Tensor] = {top_lvl: top_traj[:, 1, :].detach()}

            # Cascade top-down to Level 1 (index 0)
            for lvl in range(top_lvl - 1, -1, -1):
                subgoal_upper = subgoals[lvl + 1]
                horizon_lvl = self.relative_strides[lvl + 1]
                bound_lvl = self.max_action if lvl == 0 else 1.0
                act_lvl, traj_lvl, cost_lvl = self._optimize_level_actions(
                    z_start=z_starts[lvl],
                    z_target=subgoal_upper,
                    horizon=horizon_lvl,
                    action_dim=self.level_action_dims[lvl],
                    level=lvl,
                    bound=bound_lvl,
                    target_map=self.encoders[lvl + 1],
                    cost_fn=None,
                    planner=planner,
                    num_steps=l1_steps if lvl == 0 else l2_steps,
                    lr=l1_lr if lvl == 0 else l2_lr,
                    cem_samples=cem_samples,
                    cem_elites=cem_elites,
                    cem_iters=cem_iters,
                    generator=generator,
                )
                level_plans[lvl] = traj_lvl
                level_actions[lvl] = act_lvl
                level_costs[lvl] = cost_lvl
                if lvl > 0:
                    subgoals[lvl] = traj_lvl[:, 1, :].detach()

        finally:
            for p, req in zip(self.parameters(), prev_req_grad):
                p.requires_grad_(req)
            if was_training:
                self.train()

        actions_out = level_actions[0].squeeze(0) if unbatched else level_actions[0]
        macro_out = level_actions[1].squeeze(0) if unbatched else level_actions[1]
        z2_subgoal_out = subgoals[1].squeeze(0) if unbatched else subgoals[1]
        z2_plan_out = level_plans[1].squeeze(0) if unbatched else level_plans[1]
        z1_plan_out = level_plans[0].squeeze(0) if unbatched else level_plans[0]

        return {
            "actions": actions_out,
            "macro_actions": macro_out,
            "z2_subgoal": z2_subgoal_out,
            "z2_plan": z2_plan_out,
            "z1_plan": z1_plan_out,
            "level2_loss": level_costs[1],
            "level1_loss": level_costs[0],
            "level_costs": level_costs,
        }


def train_hjepa(
    model: HJEPA,
    obs_seq: torch.Tensor,
    action_seq: torch.Tensor,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Train an ``HJEPA`` model end-to-end on offline trajectory data.

    Args:
        model: ``HJEPA`` instance to train in-place.
        obs_seq: Observations of shape ``(E, T+1, ...)``.
        action_seq: Primitive actions of shape ``(E, T, action_dim)``.
        epochs: Number of passes over episodes.
        batch_size: Mini-batch size (clamped to ``E``).
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Maximum gradient norm (set ``<= 0`` to disable).
        seed: PRNG seed for mini-batch shuffling and SIGReg slice projections.

    Returns:
        Training history dictionary with per-epoch loss curves and final
        effective ranks for each hierarchy level.
    """
    num_episodes = obs_seq.shape[0]
    eff_batch = min(batch_size, num_episodes)
    gen = torch.Generator(device=obs_seq.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, Any] = {
        "loss": [],
        "loss_l1": [],
        "loss_l2": [],
        "pred_loss_l1": [],
        "pred_loss_l2": [],
        "sigreg_loss_l1": [],
        "sigreg_loss_l2": [],
    }

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(num_episodes, generator=gen, device=obs_seq.device)
        epoch_sums = {k: 0.0 for k in history}
        num_batches = 0

        for start in range(0, num_episodes, eff_batch):
            idx = perm[start : start + eff_batch]
            obs_b = obs_seq[idx]
            act_b = action_seq[idx]

            optimizer.zero_grad()
            out = model.compute_loss(obs_b, act_b, generator=gen)
            out["loss"].backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            for k in epoch_sums:
                epoch_sums[k] += float(out[k].detach().item())
            num_batches += 1

        for k in history:
            history[k].append(epoch_sums[k] / max(1, num_batches))

    with torch.no_grad():
        was_training = model.training
        model.eval()
        all_latents = model.encode_all_levels(obs_seq)
        history["effective_ranks"] = [
            effective_rank(z.reshape(-1, z.shape[-1])) for z in all_latents
        ]
        if was_training:
            model.train()

    return history
