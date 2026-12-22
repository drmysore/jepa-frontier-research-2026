"""Flow-JEPA: Conditional Rectified-Flow Matching over Multi-Step Latent Trajectories.

Reference:
    Flow-JEPA (Aug-Sep 2026), arXiv:2608.29029.
    Replaces deterministic 1-step MSE latent prediction in LeWorldModel
    (arXiv:2603.19312) with conditional rectified-flow transport over joint
    multi-step latent trajectories ``z_{1:H}`` conditioned on ``(z_0, a_{0:H-1})``:

        x_tau = (1 - tau) * x_0 + tau * z_{1:H},    x_0 ~ N(0, I),  tau in [0, 1]
        L_flow = E[ || v_theta(x_tau, tau | z_0, a_{0:H-1}) - (z_{1:H} - x_0) ||^2 ]

    Combined with SIGReg anti-collapse regularization (arXiv:2511.08544) and
    generic self-supervised denoising encoder consistency, Flow-JEPA:
      1. Preserves isotropic full-rank latent representations without EMA or decoders.
      2. Models multi-step trajectory distributions directly without autoregressive
         error compounding and enables test-time compute scaling via ODE step count N.
      3. Generalizes robustly under out-of-distribution (OOD) visual distractors
         during both open-loop latent rollout and CEM planning.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import LeWorldModel, PixelEncoder, train_lewm
from jepa_frontier.sigreg import SIGReg, effective_rank
from jepa_frontier.t2g_lrc import POINT_MASS_STATE_NAMES, fit_linear_state_probe


@dataclass
class FlowJEPAConfig:
    """Configuration for :class:`FlowJEPAWorldModel` and :class:`TrajectoryVelocityField`."""

    in_channels: int = 2
    latent_dim: int = 32
    action_dim: int = 2
    horizon: int = 6
    hidden_dim: int = 64
    time_embed_dim: int = 48
    num_blocks: int = 2
    sigreg_weight: float = 0.2
    num_slices: int = 128
    num_knots: int = 17
    t_max: float = 3.0
    scale_by_n: bool = True
    ode_steps: int = 4
    target_grad_scale: float = 0.85
    denoised_weight: float = 0.75
    consistency_weight: float = 0.50
    cond_noise_std: float = 0.08
    input_noise_std: float = 0.20
    sparse_clutter_prob: float = 0.18
    time_sampling: str = "logit_normal"

    def __post_init__(self) -> None:
        if self.in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {self.in_channels}")
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {self.latent_dim}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.time_embed_dim < 2:
            raise ValueError(f"time_embed_dim must be >= 2, got {self.time_embed_dim}")
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.sigreg_weight < 0.0:
            raise ValueError(f"sigreg_weight must be >= 0, got {self.sigreg_weight}")
        if self.ode_steps < 1:
            raise ValueError(f"ode_steps must be >= 1, got {self.ode_steps}")
        if not 0.0 <= self.target_grad_scale <= 1.0:
            raise ValueError(
                f"target_grad_scale must be in [0, 1], got {self.target_grad_scale}"
            )
        if self.denoised_weight < 0.0:
            raise ValueError(
                f"denoised_weight must be >= 0, got {self.denoised_weight}"
            )
        if self.consistency_weight < 0.0:
            raise ValueError(
                f"consistency_weight must be >= 0, got {self.consistency_weight}"
            )
        if self.cond_noise_std < 0.0:
            raise ValueError(
                f"cond_noise_std must be >= 0, got {self.cond_noise_std}"
            )
        if self.input_noise_std < 0.0:
            raise ValueError(
                f"input_noise_std must be >= 0, got {self.input_noise_std}"
            )
        if not 0.0 <= self.sparse_clutter_prob <= 1.0:
            raise ValueError(
                f"sparse_clutter_prob must be in [0, 1], got {self.sparse_clutter_prob}"
            )
        if self.time_sampling not in {"logit_normal", "uniform"}:
            raise ValueError(
                f"time_sampling must be 'logit_normal' or 'uniform', got {self.time_sampling!r}"
            )


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous sinusoidal time embedding for flow time ``tau in [0, 1]``."""

    def __init__(self, embed_dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        if embed_dim < 2:
            raise ValueError(f"embed_dim must be >= 2, got {embed_dim}")
        self.embed_dim = embed_dim
        self.out_dim = embed_dim if out_dim is None else out_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """Map ``tau`` of shape ``(B,)`` or ``(B, 1)`` to ``(B, out_dim)``."""
        if tau.ndim == 2 and tau.shape[-1] == 1:
            t = tau.squeeze(-1)
        elif tau.ndim == 1:
            t = tau
        else:
            raise ValueError(
                f"Expected tau of shape (B,) or (B, 1), got {tuple(tau.shape)}"
            )

        half = self.embed_dim // 2
        denom = max(half - 1, 1)
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / denom
        )
        angles = t.unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.embed_dim:
            emb = F.pad(emb, (0, self.embed_dim - emb.shape[-1]))
        return self.mlp(emb)


class _TemporalFiLMBlock(nn.Module):
    """Weight-shared per-step FiLM residual block with cross-step temporal mixing."""

    def __init__(self, hidden_dim: int, horizon: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.time_mix = nn.Linear(horizon, horizon)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)
        # Initialize temporal mixer near identity so per-step dynamics stay sharp early
        nn.init.eye_(self.time_mix.weight)
        nn.init.zeros_(self.time_mix.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Transform trajectory hidden states ``(B, H, C)`` conditioned on ``cond (B, C)``."""
        shift, scale = self.film(F.silu(cond)).chunk(2, dim=-1)
        h_mod = self.norm1(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        # Cross-step mixing across the H horizon tokens
        h_mixed = self.time_mix(h_mod.transpose(1, 2)).transpose(1, 2)
        h = h + 0.5 * h_mixed
        h = h + self.ffn(self.norm2(h))
        return h


class TrajectoryVelocityField(nn.Module):
    """Conditional rectified-flow velocity field ``v_theta(x_tau, tau | z_0, a_{0:H-1})``.

    Predicts the instantaneous velocity over an ``H``-step latent trajectory chunk
    ``x_tau (B, H, D)`` at flow time ``tau in [0, 1]``, conditioned on initial
    latent ``z_0 (B, D)`` and flattened action chunk ``a (B, H, A)``. Uses
    weight-shared per-step trajectory blocks with cross-step temporal mixing and
    a smooth ``(1 - tau) * (z_0 - x_tau)`` anchor skip so rectified-flow training
    converges cleanly and rapidly on CPU.

    Args:
        latent_dim: Latent embedding dimension ``D``.
        action_dim: Action dimension ``A``.
        horizon: Trajectory chunk horizon ``H``.
        hidden_dim: Hidden width of the temporal FiLM backbone.
        time_embed_dim: Sinusoidal frequency embedding dimension.
        num_blocks: Number of temporal FiLM residual blocks.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 6,
        hidden_dim: int = 96,
        time_embed_dim: int = 48,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or action_dim < 1 or horizon < 1 or hidden_dim < 1:
            raise ValueError(
                "latent_dim, action_dim, horizon, and hidden_dim must be >= 1"
            )
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.action_chunk_dim = horizon * action_dim

        # Global conditioning: tau + z_0 + flattened action chunk a_{0:H-1}
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim, out_dim=hidden_dim)
        self.z0_proj = nn.Linear(latent_dim, hidden_dim)
        self.action_chunk_proj = nn.Linear(self.action_chunk_dim, hidden_dim)
        self.cond_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Separate latent and action step projections so 2D actions are not drowned out
        self.x_step_proj = nn.Linear(3 * latent_dim, hidden_dim)
        self.a_step_proj = nn.Linear(2 * action_dim, hidden_dim)
        self.step_pos_emb = nn.Parameter(torch.randn(1, horizon, hidden_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [_TemporalFiLMBlock(hidden_dim, horizon) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_0: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity ``v_theta(x_tau, tau | z_0, a_{0:H-1})`` of shape ``(B, H, D)``."""
        if x_tau.ndim != 3:
            raise ValueError(
                f"Expected x_tau of shape (B, H, D), got {tuple(x_tau.shape)}"
            )
        if z_0.ndim != 2:
            raise ValueError(f"Expected z_0 of shape (B, D), got {tuple(z_0.shape)}")
        if actions.ndim != 3:
            raise ValueError(
                f"Expected actions of shape (B, H, A), got {tuple(actions.shape)}"
            )

        batch_size, horizon, latent_dim = x_tau.shape
        if horizon != self.horizon or latent_dim != self.latent_dim:
            raise ValueError(
                f"Expected x_tau trailing shape ({self.horizon}, {self.latent_dim}), "
                f"got ({horizon}, {latent_dim})"
            )
        if z_0.shape != (batch_size, self.latent_dim):
            raise ValueError(
                f"Expected z_0 shape ({batch_size}, {self.latent_dim}), "
                f"got {tuple(z_0.shape)}"
            )
        if actions.shape != (batch_size, self.horizon, self.action_dim):
            raise ValueError(
                f"Expected actions shape ({batch_size}, {self.horizon}, {self.action_dim}), "
                f"got {tuple(actions.shape)}"
            )

        if tau.ndim == 0:
            tau_vec = tau.expand(batch_size).to(device=x_tau.device, dtype=x_tau.dtype)
        elif tau.ndim == 2 and tau.shape == (batch_size, 1):
            tau_vec = tau.squeeze(-1).to(device=x_tau.device, dtype=x_tau.dtype)
        elif tau.ndim == 1 and tau.shape[0] == batch_size:
            tau_vec = tau.to(device=x_tau.device, dtype=x_tau.dtype)
        else:
            raise ValueError(
                f"Expected tau scalar, ({batch_size},), or ({batch_size}, 1), got {tuple(tau.shape)}"
            )

        t_emb = self.time_embed(tau_vec)
        z0_emb = self.z0_proj(z_0)
        a_flat = actions.reshape(batch_size, self.action_chunk_dim)
        a_emb = self.action_chunk_proj(a_flat)
        cond = self.cond_mlp(t_emb + z0_emb + a_emb)

        z0_rep = z_0.unsqueeze(1).expand(batch_size, self.horizon, self.latent_dim)
        cum_actions = torch.cumsum(actions, dim=1) / math.sqrt(float(self.horizon))
        x_feats = torch.cat([x_tau, z0_rep, x_tau - z0_rep], dim=-1)
        a_feats = torch.cat([actions, cum_actions], dim=-1)
        h = (
            self.x_step_proj(x_feats)
            + self.a_step_proj(a_feats)
            + self.step_pos_emb
            + cond.unsqueeze(1)
        )
        for block in self.blocks:
            h = block(h, cond)
        delta_v = self.out_proj(self.out_norm(h))

        # Smooth anchor skip: cancels -x_0 at tau=0 while vanishing cleanly at tau=1
        tau_view = tau_vec.view(batch_size, 1, 1)
        anchor = (1.0 - tau_view) * (z0_rep - x_tau)
        return anchor + delta_v


class FlowJEPAWorldModel(nn.Module):
    """Flow-JEPA world model wrapping ``PixelEncoder``, ``TrajectoryVelocityField``, and ``SIGReg``."""

    def __init__(
        self,
        config: FlowJEPAConfig | None = None,
        encoder: nn.Module | None = None,
        velocity_field: TrajectoryVelocityField | None = None,
    ) -> None:
        super().__init__()
        self.config = config or FlowJEPAConfig()
        cfg = self.config

        self.encoder = (
            encoder
            if encoder is not None
            else PixelEncoder(in_channels=cfg.in_channels, latent_dim=cfg.latent_dim)
        )
        self.velocity_field = (
            velocity_field
            if velocity_field is not None
            else TrajectoryVelocityField(
                latent_dim=cfg.latent_dim,
                action_dim=cfg.action_dim,
                horizon=cfg.horizon,
                hidden_dim=cfg.hidden_dim,
                time_embed_dim=cfg.time_embed_dim,
                num_blocks=cfg.num_blocks,
            )
        )
        self.sigreg = SIGReg(
            num_slices=cfg.num_slices,
            num_knots=cfg.num_knots,
            t_max=cfg.t_max,
            scale_by_n=cfg.scale_by_n,
        )

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    @property
    def action_dim(self) -> int:
        return self.config.action_dim

    @property
    def horizon(self) -> int:
        return self.config.horizon

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode visual observations ``(..., C, H, W)`` into latent vectors ``(..., D)``."""
        return self.encoder(obs)

    def _sample_flow_time(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if self.config.time_sampling == "logit_normal":
            u = torch.randn((batch_size,), device=device, dtype=dtype, generator=generator)
            return torch.sigmoid(u)
        return torch.rand((batch_size,), device=device, dtype=dtype, generator=generator)

    def _apply_generic_ssl_corruption(
        self,
        frames: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply domain-general SSL denoising perturbations (gain jitter + Gaussian + sparse noise).

        Uses strictly domain-general augmentations (no access to OOD test distractors)
        so the encoder learns noise- and contrast-invariant representations without
        erasing the physical object blob.
        """
        cfg = self.config
        lead_shape = frames.shape[:-3]
        device, dtype = frames.device, frames.dtype

        # 1. Per-frame random contrast/gain & small brightness jitter
        gain = 1.0 + 0.30 * (
            torch.rand((*lead_shape, 1, 1, 1), device=device, dtype=dtype, generator=generator)
            * 2.0
            - 1.0
        )
        bias = 0.08 * (
            torch.rand((*lead_shape, 1, 1, 1), device=device, dtype=dtype, generator=generator)
            * 2.0
            - 1.0
        )
        out = frames * gain + bias

        # 2. Additive Gaussian sensor noise
        if cfg.input_noise_std > 0.0:
            noise = torch.randn(frames.shape, device=device, dtype=dtype, generator=generator)
            out = out + cfg.input_noise_std * noise

        # 3. Sparse random additive clutter pixels (preserves underlying spatial blob)
        if cfg.sparse_clutter_prob > 0.0:
            drop_mask = (
                torch.rand(frames.shape, device=device, dtype=dtype, generator=generator)
                < cfg.sparse_clutter_prob
            ).to(dtype)
            clutter_val = (
                torch.rand(frames.shape, device=device, dtype=dtype, generator=generator)
                * 0.65
            )
            out = out + drop_mask * clutter_val

        return torch.clamp(out, 0.0, 1.5)

    def compute_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Conditional Rectified-Flow Matching + SIGReg + denoising consistency loss.

        Args:
            obs: Observation sequence tensor of shape ``(B, T+1, C, H_img, W_img)``.
            actions: Action sequence tensor of shape ``(B, T, A)`` with ``T >= config.horizon``.
            generator: Optional PRNG generator for deterministic flow/noise/SIGReg sampling.

        Returns:
            Dictionary with keys ``loss``, ``flow_loss``, ``denoised_loss``,
            ``sigreg_loss``, ``consistency_loss``, and ``embeddings``.
        """
        if obs.ndim < 4 or actions.ndim != 3:
            raise ValueError(
                f"Expected obs (B, T+1, C, H, W) and actions (B, T, A), "
                f"got {tuple(obs.shape)} and {tuple(actions.shape)}"
            )
        batch_size, num_frames = obs.shape[0], obs.shape[1]
        num_steps = actions.shape[1]
        if actions.shape[0] != batch_size or num_frames != num_steps + 1:
            raise ValueError(
                f"Shape mismatch: obs has (B={batch_size}, T+1={num_frames}) "
                f"while actions has (B={actions.shape[0]}, T={num_steps})"
            )
        if actions.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got {actions.shape[2]}"
            )
        if num_steps < self.horizon:
            raise ValueError(
                f"Trajectory length T={num_steps} must be >= config.horizon={self.horizon}"
            )

        cfg = self.config
        z = self.encode(obs)  # (B, T+1, D)

        # Build sliding H-step trajectory windows (cap to 2 well-spaced windows for CPU speed)
        num_windows = num_steps - self.horizon + 1
        if num_windows <= 2:
            window_starts = list(range(num_windows))
        else:
            window_starts = [0, num_windows - 1]
        z0_list: list[torch.Tensor] = []
        ztgt_list: list[torch.Tensor] = []
        act_list: list[torch.Tensor] = []
        for start in window_starts:
            z0_list.append(z[:, start])
            ztgt_list.append(z[:, start + 1 : start + 1 + self.horizon])
            act_list.append(actions[:, start : start + self.horizon])

        z_0 = torch.cat(z0_list, dim=0)  # (N, D)
        z_target_raw = torch.cat(ztgt_list, dim=0)  # (N, H, D)
        a_chunk = torch.cat(act_list, dim=0)  # (N, H, A)
        n_chunks = z_0.shape[0]

        # Mild detached anchor / gradient scaling on target trajectory
        alpha = cfg.target_grad_scale
        if alpha == 0.0:
            z_target = z_target_raw.detach()
        elif alpha == 1.0:
            z_target = z_target_raw
        else:
            z_target = alpha * z_target_raw + (1.0 - alpha) * z_target_raw.detach()

        # Rectified flow interpolation: x_tau = (1 - tau) * x_0 + tau * z_target
        x_0 = torch.randn(
            z_target.shape,
            device=z_target.device,
            dtype=z_target.dtype,
            generator=generator,
        )
        tau = self._sample_flow_time(
            n_chunks, device=z_target.device, dtype=z_target.dtype, generator=generator
        )
        tau_view = tau.view(n_chunks, 1, 1)
        x_tau = (1.0 - tau_view) * x_0 + tau_view * z_target
        v_target = z_target - x_0

        # Noise-augmented conditioning latent for off-manifold flow transport robustness
        if cfg.cond_noise_std > 0.0:
            cond_noise = torch.randn(
                z_0.shape, device=z_0.device, dtype=z_0.dtype, generator=generator
            )
            z_0_cond = z_0 + cfg.cond_noise_std * cond_noise
        else:
            z_0_cond = z_0

        v_pred = self.velocity_field(x_tau, tau, z_0_cond, a_chunk)
        flow_loss = F.mse_loss(v_pred, v_target)

        # Denoised endpoint consistency: x_tau + (1 - tau) * v_pred == z_target
        if cfg.denoised_weight > 0.0:
            z_hat_1 = x_tau + (1.0 - tau_view) * v_pred
            denoised_loss = F.mse_loss(z_hat_1, z_target)
        else:
            denoised_loss = z.new_zeros(())

        # SIGReg anti-collapse regularization across every encoded timestep
        sigreg_terms = [
            self.sigreg(z[:, t], generator=generator) for t in range(num_frames)
        ]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        # Lightweight generic SSL denoising consistency on subsampled frames (fast on CPU)
        if cfg.consistency_weight > 0.0 and (
            cfg.input_noise_std > 0.0 or cfg.sparse_clutter_prob > 0.0
        ):
            sub_k = min(2, num_frames)
            t_idx = torch.randperm(
                num_frames, device=obs.device, generator=generator
            )[:sub_k]
            obs_sub = obs[:, t_idx]  # (B, sub_k, C, H, W)
            z_sub_clean = z[:, t_idx].detach()
            obs_corrupt = self._apply_generic_ssl_corruption(obs_sub, generator=generator)
            z_corrupt = self.encode(obs_corrupt)
            consistency_loss = F.mse_loss(z_corrupt, z_sub_clean)
        else:
            consistency_loss = z.new_zeros(())

        total_loss = (
            flow_loss
            + cfg.denoised_weight * denoised_loss
            + cfg.sigreg_weight * sigreg_loss
            + cfg.consistency_weight * consistency_loss
        )
        return {
            "loss": total_loss,
            "flow_loss": flow_loss,
            "denoised_loss": denoised_loss,
            "sigreg_loss": sigreg_loss,
            "consistency_loss": consistency_loss,
            "embeddings": z,
        }

    def _integrate_chunk_ode(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        num_steps: int,
        prior_mode: str,
        prior_std: float,
        generator: torch.Generator | None,
        x_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate rectified-flow ODE over one exact ``self.horizon`` chunk."""
        n_eff = z0.shape[0]
        device, dtype = z0.device, z0.dtype
        if x_init is not None:
            x = x_init.to(device=device, dtype=dtype)
        elif prior_mode == "gaussian":
            x = (
                torch.randn(
                    (n_eff, self.horizon, self.latent_dim),
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                * float(prior_std)
            )
        elif prior_mode == "mean":
            x = torch.zeros(
                (n_eff, self.horizon, self.latent_dim), device=device, dtype=dtype
            )
        else:
            raise ValueError(
                f"prior_mode must be 'gaussian' or 'mean', got {prior_mode!r}"
            )

        dt = 1.0 / float(num_steps)
        for k in range(num_steps):
            tau_k = torch.full((n_eff,), k * dt, device=device, dtype=dtype)
            v_k = self.velocity_field(x, tau_k, z0, actions)
            x = x + dt * v_k
        return x

    def sample_trajectory(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        num_steps: int | None = None,
        num_samples: int = 1,
        prior_mode: str = "gaussian",
        prior_std: float = 1.0,
        generator: torch.Generator | None = None,
        x_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample future latent trajectories by integrating the learned rectified-flow ODE.

        Integrates ``x_{k+1} = x_k + (1/N) * v_theta(x_k, tau_k | z_0, a)`` for
        ``k = 0, ..., N-1`` starting from ``x_0 ~ N(0, prior_std^2 I)`` (when
        ``prior_mode='gaussian'``) or ``x_0 = 0`` (when ``prior_mode='mean'``).

        Args:
            z0: Initial latent state of shape ``(B, D)`` or unbatched ``(D,)``.
            actions: Action sequence of shape ``(B, H_req, A)`` or unbatched ``(H_req, A)``.
            num_steps: Number of ODE steps ``N`` (defaults to ``config.ode_steps``).
            num_samples: Number of independent trajectory draws per batch element.
            prior_mode: ``'gaussian'`` (stochastic prior) or ``'mean'`` (zero prior).
            prior_std: Std scale for ``'gaussian'`` prior.
            generator: Optional PRNG generator for reproducible sampling.
            x_init: Optional pre-sampled initial noise of shape ``(B * num_samples, H, D)``
                for variance-reduced Common Random Numbers when ``H_req <= config.horizon``.

        Returns:
            Tensor of shape ``(B, H_req, D)`` when ``num_samples == 1`` or
            ``(B, num_samples, H_req, D)`` when ``num_samples > 1`` (with the batch
            dimension squeezed if unbatched inputs were supplied).
        """
        n_ode = self.config.ode_steps if num_steps is None else int(num_steps)
        if n_ode < 1:
            raise ValueError(f"num_steps must be >= 1, got {n_ode}")
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if prior_std < 0.0:
            raise ValueError(f"prior_std must be >= 0, got {prior_std}")

        unbatched = z0.ndim == 1 and actions.ndim == 2
        if unbatched:
            z_b = z0.unsqueeze(0)
            act_b = actions.unsqueeze(0)
        elif z0.ndim == 2 and actions.ndim == 3:
            z_b = z0
            act_b = actions
        else:
            raise ValueError(
                f"Expected z0 (B, D) and actions (B, H, A), "
                f"got {tuple(z0.shape)} and {tuple(actions.shape)}"
            )

        batch_size, req_horizon, act_dim = act_b.shape
        if z_b.shape != (batch_size, self.latent_dim):
            raise ValueError(
                f"Expected z0 shape ({batch_size}, {self.latent_dim}), got {tuple(z_b.shape)}"
            )
        if act_dim != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got {act_dim}"
            )

        if req_horizon == 0:
            if num_samples == 1:
                empty = z_b.new_empty((batch_size, 0, self.latent_dim))
            else:
                empty = z_b.new_empty((batch_size, num_samples, 0, self.latent_dim))
            return empty.squeeze(0) if unbatched else empty

        z_curr = (
            z_b.unsqueeze(1)
            .expand(batch_size, num_samples, self.latent_dim)
            .reshape(batch_size * num_samples, self.latent_dim)
        )
        act_rep = (
            act_b.unsqueeze(1)
            .expand(batch_size, num_samples, req_horizon, self.action_dim)
            .reshape(batch_size * num_samples, req_horizon, self.action_dim)
        )

        chunks: list[torch.Tensor] = []
        offset = 0
        while offset < req_horizon:
            end = min(offset + self.horizon, req_horizon)
            act_slice = act_rep[:, offset:end, :]
            valid_len = end - offset
            if valid_len < self.horizon:
                pad_len = self.horizon - valid_len
                pad = act_slice.new_zeros((act_slice.shape[0], pad_len, self.action_dim))
                act_chunk = torch.cat([act_slice, pad], dim=1)
            else:
                act_chunk = act_slice

            chunk_x_init = x_init if (offset == 0 and x_init is not None) else None
            traj_chunk = self._integrate_chunk_ode(
                z_curr,
                act_chunk,
                num_steps=n_ode,
                prior_mode=prior_mode,
                prior_std=prior_std,
                generator=generator,
                x_init=chunk_x_init,
            )
            traj_valid = traj_chunk[:, :valid_len, :]
            chunks.append(traj_valid)
            z_curr = traj_valid[:, -1, :]
            offset = end

        traj_all = torch.cat(chunks, dim=1)
        if num_samples == 1:
            out = traj_all.reshape(batch_size, req_horizon, self.latent_dim)
        else:
            out = traj_all.reshape(batch_size, num_samples, req_horizon, self.latent_dim)
        return out.squeeze(0) if unbatched else out

    def rollout(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        num_steps: int | None = None,
        prior_mode: str = "mean",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Convenience single-trajectory rollout API compatible with ``LeWorldModel.rollout``."""
        return self.sample_trajectory(
            z0,
            actions,
            num_steps=num_steps,
            num_samples=1,
            prior_mode=prior_mode,
            generator=generator,
        )

    @torch.no_grad()
    def plan_flow_cem(
        self,
        obs_start: torch.Tensor,
        obs_goal: torch.Tensor,
        horizon: int | None = None,
        num_candidates: int = 64,
        num_elites: int = 12,
        num_iters: int = 5,
        ode_steps: int | None = None,
        num_samples: int = 4,
        action_bound: float = 1.0,
        prior_mode: str = "gaussian",
        prior_std: float = 0.5,
        risk_aversion: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Plan action sequences in latent space using Cross-Entropy Method over Flow ODE transport.

        Uses Common Random Numbers (CRN) across candidates within each CEM iteration so
        stochastic flow trajectory ranking has minimal Monte Carlo variance.

        Args:
            obs_start: Start observation frame(s) of shape ``(C, H, W)`` or ``(B, C, H, W)``.
            obs_goal: Goal observation frame(s) of shape ``(C, H, W)`` or ``(B, C, H, W)``.
            horizon: Planning horizon ``H >= 1`` (defaults to ``config.horizon``).
            num_candidates: Number of candidate action sequences per CEM iteration.
            num_elites: Number of elite candidates used to refit the Gaussian action distribution.
            num_iters: Number of CEM refinement iterations.
            ode_steps: Number of ODE steps per flow rollout (defaults to ``config.ode_steps``).
            num_samples: Number of stochastic flow samples averaged per candidate action sequence.
            action_bound: Symmetric action box bound ``[-action_bound, action_bound]``.
            prior_mode: Flow prior mode (``'gaussian'`` or ``'mean'``).
            prior_std: Prior noise scale for ``'gaussian'`` flow sampling during planning.
            risk_aversion: Optional penalty weight on predictive trajectory uncertainty (std).
            generator: Optional PRNG generator for reproducible planning.

        Returns:
            Dictionary containing ``actions``, ``predicted_latents``, ``trajectory_samples``,
            ``trajectory_std``, ``cost``, and ``mean_actions``.
        """
        plan_h = self.horizon if horizon is None else int(horizon)
        n_ode = self.config.ode_steps if ode_steps is None else int(ode_steps)
        if plan_h < 1:
            raise ValueError(f"horizon must be >= 1, got {plan_h}")
        if num_candidates < 1 or num_elites < 1 or num_iters < 1:
            raise ValueError(
                "num_candidates, num_elites, and num_iters must be >= 1"
            )
        if n_ode < 1 or num_samples < 1:
            raise ValueError("ode_steps and num_samples must be >= 1")
        if obs_start.shape != obs_goal.shape:
            raise ValueError(
                f"obs_start shape {tuple(obs_start.shape)} must match obs_goal shape {tuple(obs_goal.shape)}"
            )
        if obs_start.ndim not in (3, 4):
            raise ValueError(
                f"Expected obs_start of shape (C, H, W) or (B, C, H, W), got {tuple(obs_start.shape)}"
            )

        unbatched = obs_start.ndim == 3
        start_b = obs_start.unsqueeze(0) if unbatched else obs_start
        goal_b = obs_goal.unsqueeze(0) if unbatched else obs_goal

        z_start = self.encode(start_b)  # (B, D)
        z_goal = self.encode(goal_b)  # (B, D)
        batch_size, dim = z_start.shape
        device, dtype = z_start.device, z_start.dtype
        k_elites = min(num_elites, num_candidates)

        mean = torch.zeros((batch_size, plan_h, self.action_dim), device=device, dtype=dtype)
        std = torch.full(
            (batch_size, plan_h, self.action_dim),
            float(action_bound),
            device=device,
            dtype=dtype,
        )
        min_std = 0.05 * float(action_bound)

        z0_rep = (
            z_start.unsqueeze(1)
            .expand(batch_size, num_candidates, dim)
            .reshape(batch_size * num_candidates, dim)
        )
        zg_rep = (
            z_goal.unsqueeze(1)
            .expand(batch_size, num_candidates, dim)
            .reshape(batch_size * num_candidates, dim)
        )

        best_cost = torch.full((batch_size,), float("inf"), device=device, dtype=dtype)
        best_actions = mean.clone()

        def _make_shared_prior(num_cand: int) -> torch.Tensor | None:
            if plan_h > self.horizon:
                return None
            if prior_mode == "mean":
                return torch.zeros(
                    (batch_size * num_cand * num_samples, self.horizon, dim),
                    device=device,
                    dtype=dtype,
                )
            # Common Random Numbers: sample (B, 1, S, H, D) and broadcast across candidates
            base = (
                torch.randn(
                    (batch_size, 1, num_samples, self.horizon, dim),
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                * float(prior_std)
            )
            return base.expand(batch_size, num_cand, num_samples, self.horizon, dim).reshape(
                batch_size * num_cand * num_samples, self.horizon, dim
            )

        def _score_actions(
            z0_in: torch.Tensor,
            zg_in: torch.Tensor,
            act_in: torch.Tensor,
            x_init_shared: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            traj = self.sample_trajectory(
                z0_in,
                act_in,
                num_steps=n_ode,
                num_samples=num_samples,
                prior_mode=prior_mode,
                prior_std=prior_std,
                generator=generator,
                x_init=x_init_shared,
            )
            if num_samples == 1:
                traj_s = traj.unsqueeze(1)  # (N, 1, H, D)
            else:
                traj_s = traj  # (N, S, H, D)
            z_final_s = traj_s[:, :, -1, :]  # (N, S, D)
            z_final_mean = z_final_s.mean(dim=1)  # (N, D)
            cost = torch.norm(z_final_mean - zg_in, p=2, dim=-1)
            if risk_aversion > 0.0 and num_samples > 1:
                dists = torch.norm(z_final_s - zg_in.unsqueeze(1), p=2, dim=-1)
                cost = cost + float(risk_aversion) * dists.std(dim=1, unbiased=False)
            return cost, traj_s

        for _ in range(num_iters):
            noise = torch.randn(
                (batch_size, num_candidates, plan_h, self.action_dim),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            candidates = torch.clamp(
                mean.unsqueeze(1) + std.unsqueeze(1) * noise,
                -action_bound,
                action_bound,
            )
            act_flat = candidates.reshape(
                batch_size * num_candidates, plan_h, self.action_dim
            )
            x_shared = _make_shared_prior(num_candidates)
            costs_flat, _ = _score_actions(z0_rep, zg_rep, act_flat, x_init_shared=x_shared)
            costs = costs_flat.reshape(batch_size, num_candidates)

            iter_min_cost, iter_min_idx = costs.min(dim=1)
            improved = iter_min_cost < best_cost
            if improved.any():
                idx_gather = iter_min_idx.view(batch_size, 1, 1, 1).expand(
                    batch_size, 1, plan_h, self.action_dim
                )
                iter_best_act = torch.gather(candidates, dim=1, index=idx_gather).squeeze(1)
                best_actions = torch.where(
                    improved.view(batch_size, 1, 1), iter_best_act, best_actions
                )
                best_cost = torch.where(improved, iter_min_cost, best_cost)

            _, elite_idx = torch.topk(costs, k=k_elites, dim=1, largest=False)
            elite_gather = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(
                batch_size, k_elites, plan_h, self.action_dim
            )
            elites = torch.gather(candidates, dim=1, index=elite_gather)
            new_mean = elites.mean(dim=1)
            new_std = elites.std(dim=1, unbiased=False).clamp(min=min_std)
            mean = 0.15 * mean + 0.85 * new_mean
            std = new_std

        mean_clamped = torch.clamp(mean, -action_bound, action_bound)
        x_eval = _make_shared_prior(1)
        mean_cost, _ = _score_actions(z_start, z_goal, mean_clamped, x_init_shared=x_eval)
        best_eval_cost, _ = _score_actions(z_start, z_goal, best_actions, x_init_shared=x_eval)
        use_mean = mean_cost < best_eval_cost
        if use_mean.any():
            best_actions = torch.where(
                use_mean.view(batch_size, 1, 1), mean_clamped, best_actions
            )

        final_cost, final_traj_s = _score_actions(
            z_start, z_goal, best_actions, x_init_shared=x_eval
        )
        final_mean_traj = final_traj_s.mean(dim=1)
        final_std_traj = (
            final_traj_s.std(dim=1, unbiased=False)
            if num_samples > 1
            else torch.zeros_like(final_mean_traj)
        )

        if unbatched:
            return {
                "actions": best_actions.squeeze(0),
                "predicted_latents": final_mean_traj.squeeze(0),
                "trajectory_samples": final_traj_s.squeeze(0),
                "trajectory_std": final_std_traj.squeeze(0),
                "cost": final_cost.squeeze(0),
                "mean_actions": mean_clamped.squeeze(0),
            }
        return {
            "actions": best_actions,
            "predicted_latents": final_mean_traj,
            "trajectory_samples": final_traj_s,
            "trajectory_std": final_std_traj,
            "cost": final_cost,
            "mean_actions": mean_clamped,
        }


def add_ood_visual_distractors(
    obs: torch.Tensor,
    severity: float = 0.5,
    seed: int = 0,
) -> torch.Tensor:
    """Add realistic OOD visual perturbations without moving the agent blob.

    Applies three realistic visual domain shifts to ``MultiTimescalePointMassEnv`` frames:
      1. Random per-frame contrast & brightness shift.
      2. High-frequency textured background clutter patches masked away from the agent blob
         peak in Channel 0 so the agent's physical position remains unchanged.
      3. Additive Gaussian sensor noise.

    Args:
        obs: Visual frame tensor of shape ``(..., C, H, W)``.
        severity: Non-negative perturbation intensity (``0.0`` returns an exact clone;
            ``0.5`` is moderate OOD shift; ``1.0`` is heavy OOD clutter).
        seed: PRNG seed for deterministic perturbations.

    Returns:
        Perturbed observation tensor with the same shape and dtype as ``obs``.
    """
    if obs.ndim < 3:
        raise ValueError(
            f"Expected obs tensor with shape (..., C, H, W), got {tuple(obs.shape)}"
        )
    if severity < 0.0:
        raise ValueError(f"severity must be >= 0, got {severity}")
    if severity == 0.0:
        return obs.clone()

    orig_shape = obs.shape
    c, h_img, w_img = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    flat = obs.reshape(-1, c, h_img, w_img)
    num_frames = flat.shape[0]
    device, dtype = flat.device, flat.dtype

    gen = torch.Generator(device=device).manual_seed(seed)
    sev = float(severity)

    # 1. Per-frame random contrast & subtle brightness shift
    contrast = torch.clamp(
        1.0
        + 0.35 * sev * (torch.rand((num_frames, 1, 1, 1), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0),
        min=0.5,
        max=1.6,
    )
    brightness = (
        0.08
        * sev
        * (torch.rand((num_frames, 1, 1, 1), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0)
    )
    perturbed = flat * contrast + brightness

    # 2. High-frequency background clutter patches (checkerboard / striped texture)
    yy = torch.arange(h_img, device=device, dtype=dtype).view(1, 1, h_img, 1)
    xx = torch.arange(w_img, device=device, dtype=dtype).view(1, 1, 1, w_img)
    checker = ((yy + xx) % 2.0) * 2.0 - 1.0
    stripes = torch.sin(math.pi * 0.75 * xx + math.pi * 0.5 * yy)
    hf_texture = 0.5 * (0.5 * (checker + 1.0) + 0.5 * (stripes + 1.0))

    clutter = torch.zeros_like(flat)
    num_patches = max(2, min(5, int(round(2 + 2 * sev))))
    patch_h = max(2, min(4, h_img // 4))
    patch_w = max(2, min(4, w_img // 4))
    max_y = max(1, h_img - patch_h + 1)
    max_x = max(1, w_img - patch_w + 1)

    y_grid = torch.arange(h_img, device=device).view(1, h_img)
    x_grid = torch.arange(w_img, device=device).view(1, w_img)
    for _ in range(num_patches):
        ys = torch.randint(0, max_y, (num_frames,), device=device, generator=gen)
        xs = torch.randint(0, max_x, (num_frames,), device=device, generator=gen)
        amp = (
            0.55
            * sev
            * (0.5 + 0.5 * torch.rand((num_frames, c), device=device, dtype=dtype, generator=gen))
        )
        y_mask = (y_grid >= ys.unsqueeze(1)) & (y_grid < (ys + patch_h).unsqueeze(1))
        x_mask = (x_grid >= xs.unsqueeze(1)) & (x_grid < (xs + patch_w).unsqueeze(1))
        patch_mask = (y_mask.unsqueeze(2) & x_mask.unsqueeze(1)).to(dtype).unsqueeze(1)
        clutter = clutter + patch_mask * amp.view(num_frames, c, 1, 1) * hf_texture

    # Protect the agent blob peak in channel 0 so clutter sits on background without moving the agent
    agent_protection = (1.0 - flat[:, 0:1, :, :].clamp(0.0, 1.0)).pow(2)
    perturbed = perturbed + clutter * agent_protection

    # 3. Additive Gaussian sensor noise (attenuated at agent peak to preserve peak location)
    sensor_noise = torch.randn(flat.shape, device=device, dtype=dtype, generator=gen)
    perturbed = perturbed + (0.22 * sev) * sensor_noise * (0.25 + 0.75 * agent_protection)

    perturbed = torch.clamp(perturbed, 0.0, 1.5)
    return perturbed.reshape(orig_shape)


def train_flow_jepa(
    model: FlowJEPAWorldModel,
    obs: torch.Tensor,
    actions: torch.Tensor,
    steps: int = 120,
    lr: float = 3e-3,
    batch_size: int = 32,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train a :class:`FlowJEPAWorldModel` on offline pixel trajectories.

    Args:
        model: ``FlowJEPAWorldModel`` instance to optimize in-place.
        obs: Offline observation trajectories of shape ``(E, T+1, C, H, W)``.
        actions: Offline action trajectories of shape ``(E, T, A)``.
        steps: Number of gradient updates.
        lr: AdamW learning rate.
        batch_size: Minibatch episode count per step (capped at ``E``).
        weight_decay: AdamW weight decay.
        grad_clip: Maximum gradient L2 norm (disabled if ``<= 0``).
        seed: PRNG seed for deterministic minibatch and flow sampling.

    Returns:
        Dictionary of per-step scalar histories: ``loss``, ``flow_loss``,
        ``denoised_loss``, ``sigreg_loss``, and ``consistency_loss``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    num_episodes = obs.shape[0]
    eff_batch = min(batch_size, num_episodes)
    if eff_batch < 2:
        raise ValueError(
            f"Need at least 2 episodes for SIGReg batch statistics, got {eff_batch}"
        )

    gen = torch.Generator(device=obs.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "loss": [],
        "flow_loss": [],
        "denoised_loss": [],
        "sigreg_loss": [],
        "consistency_loss": [],
    }

    model.train()
    for _ in range(steps):
        idx = torch.randperm(num_episodes, generator=gen, device=obs.device)[:eff_batch]
        obs_batch = obs[idx]
        act_batch = actions[idx]

        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(obs_batch, act_batch, generator=gen)
        loss = out["loss"]
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        history["loss"].append(float(loss.item()))
        history["flow_loss"].append(float(out["flow_loss"].item()))
        history["denoised_loss"].append(float(out["denoised_loss"].item()))
        history["sigreg_loss"].append(float(out["sigreg_loss"].item()))
        history["consistency_loss"].append(float(out["consistency_loss"].item()))

    return history


def _execute_plan_in_env(
    env: MultiTimescalePointMassEnv,
    start_states: torch.Tensor,
    actions: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Execute batched action sequences ``(N, H, A)`` in ``env`` and return final states."""
    gen = torch.Generator(device=start_states.device).manual_seed(seed)
    state = start_states.clone()
    for t in range(actions.shape[1]):
        state = env.step(state, actions[:, t], generator=gen)
    return state


def benchmark_flow_jepa_vs_lewm(
    seed: int = 42,
    train_episodes: int = 128,
    eval_episodes: int = 48,
    episode_horizon: int = 8,
    plan_horizon: int = 6,
    latent_dim: int = 16,
    train_steps: int = 80,
    batch_size: int = 32,
    lr: float = 3.5e-3,
    ood_severity: float = 0.75,
    num_plan_tasks: int = 16,
    success_threshold: float = 0.35,
) -> dict[str, Any]:
    """Matched-budget benchmark comparing ``FlowJEPAWorldModel`` vs ``LeWorldModel``.

    Both models are trained strictly on the SAME clean ``MultiTimescalePointMassEnv``
    trajectories with identical training steps, batch size, learning rate, and
    latent dimension. Evaluates both on:
      1. Clean trajectories: rollout latent MSE, normalized rollout error, linear state
         probe R^2, and SIGReg effective rank.
      2. OOD noisy/distractor observations: OOD rollout MSE against clean target latents,
         encoder OOD drift, and OOD CEM physical planning distance & success rate.
      3. Flow-JEPA test-time compute scaling across ODE steps ``N in {1, 4, 8}``.

    Returns:
        Structured dictionary with ``config``, ``flow_jepa``, ``lewm``, ``ode_scaling``,
        and ``random_baseline`` metrics.
    """
    env = MultiTimescalePointMassEnv()
    train_data = env.collect_trajectories(
        num_episodes=train_episodes, horizon=episode_horizon, seed=seed, render=True
    )
    eval_data = env.collect_trajectories(
        num_episodes=eval_episodes, horizon=episode_horizon, seed=seed + 1000, render=True
    )

    # 1. Train Flow-JEPA on clean trajectories
    torch.manual_seed(seed)
    flow_cfg = FlowJEPAConfig(
        in_channels=2,
        latent_dim=latent_dim,
        action_dim=2,
        horizon=plan_horizon,
        hidden_dim=64,
        time_embed_dim=48,
        num_blocks=2,
        sigreg_weight=0.20,
        num_slices=64,
        ode_steps=4,
        target_grad_scale=0.85,
        denoised_weight=0.75,
        consistency_weight=0.50,
        cond_noise_std=0.08,
        input_noise_std=0.20,
        sparse_clutter_prob=0.18,
    )
    flow_model = FlowJEPAWorldModel(flow_cfg)
    flow_history = train_flow_jepa(
        flow_model,
        train_data["obs"],
        train_data["actions"],
        steps=train_steps,
        lr=lr,
        batch_size=batch_size,
        seed=seed + 1,
    )
    flow_model.eval()

    # 2. Train matched-budget LeWorldModel on the exact same clean trajectories
    torch.manual_seed(seed)
    lewm_model = LeWorldModel(
        in_channels=2,
        latent_dim=latent_dim,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.1,
        num_slices=64,
        rollout_horizon=3,
    )
    lewm_history = train_lewm(
        lewm_model,
        train_data["obs"],
        train_data["actions"],
        steps=train_steps,
        lr=lr,
        batch_size=batch_size,
        seed=seed + 1,
    )
    lewm_model.eval()

    # Held-out clean and OOD observation sequences
    eval_obs_clean = eval_data["obs"][:, : plan_horizon + 1]
    eval_act = eval_data["actions"][:, :plan_horizon]
    eval_states = eval_data["states"][:, : plan_horizon + 1]
    eval_obs_ood = add_ood_visual_distractors(
        eval_obs_clean, severity=ood_severity, seed=seed + 2000
    )

    def _eval_representation_and_rollouts(
        model: FlowJEPAWorldModel | LeWorldModel,
        is_flow: bool,
    ) -> dict[str, Any]:
        with torch.no_grad():
            z_train = model.encode(train_data["obs"])
            z_eval_clean = model.encode(eval_obs_clean)
            z_eval_ood = model.encode(eval_obs_ood)

            z_var = (
                (z_eval_clean[:, 1:] - z_eval_clean[:, 1:].mean(dim=(0, 1), keepdim=True))
                .pow(2)
                .mean()
                .item()
            )
            eff_rank = effective_rank(z_eval_clean.reshape(-1, latent_dim))

            probe_clean = fit_linear_state_probe(
                z_train,
                train_data["states"],
                eval_latents=z_eval_clean,
                eval_states=eval_states,
                feature_names=POINT_MASS_STATE_NAMES,
            )
            probe_ood = fit_linear_state_probe(
                z_train,
                train_data["states"],
                eval_latents=z_eval_ood,
                eval_states=eval_states,
                feature_names=POINT_MASS_STATE_NAMES,
            )
            r2_pos_clean = 0.5 * (
                probe_clean["r2_by_name"]["x"] + probe_clean["r2_by_name"]["y"]
            )
            r2_pos_ood = 0.5 * (
                probe_ood["r2_by_name"]["x"] + probe_ood["r2_by_name"]["y"]
            )

            z_target = z_eval_clean[:, 1 : plan_horizon + 1]
            if is_flow:
                assert isinstance(model, FlowJEPAWorldModel)
                gen_clean = torch.Generator().manual_seed(seed + 3000)
                z_pred_clean = model.sample_trajectory(
                    z_eval_clean[:, 0],
                    eval_act,
                    num_steps=8,
                    num_samples=4,
                    prior_mode="gaussian",
                    generator=gen_clean,
                ).mean(dim=1)
                gen_ood = torch.Generator().manual_seed(seed + 3001)
                z_pred_ood = model.sample_trajectory(
                    z_eval_ood[:, 0],
                    eval_act,
                    num_steps=8,
                    num_samples=4,
                    prior_mode="gaussian",
                    generator=gen_ood,
                ).mean(dim=1)
            else:
                assert isinstance(model, LeWorldModel)
                z_pred_clean = model.rollout(z_eval_clean[:, 0], eval_act)
                z_pred_ood = model.rollout(z_eval_ood[:, 0], eval_act)

            clean_mse = F.mse_loss(z_pred_clean, z_target).item()
            ood_mse = F.mse_loss(z_pred_ood, z_target).item()
            ood_drift = F.mse_loss(z_eval_ood, z_eval_clean).item()

        return {
            "clean_rollout_mse": float(clean_mse),
            "clean_rollout_norm_mse": float(clean_mse / (z_var + 1e-8)),
            "ood_rollout_mse": float(ood_mse),
            "ood_rollout_norm_mse": float(ood_mse / (z_var + 1e-8)),
            "ood_encoder_drift": float(ood_drift),
            "ood_encoder_norm_drift": float(ood_drift / (z_var + 1e-8)),
            "clean_probe_r2_pos": float(r2_pos_clean),
            "clean_probe_r2_mean": float(probe_clean["mean_r2"]),
            "ood_probe_r2_pos": float(r2_pos_ood),
            "effective_rank": float(eff_rank),
        }

    flow_metrics = _eval_representation_and_rollouts(flow_model, is_flow=True)
    lewm_metrics = _eval_representation_and_rollouts(lewm_model, is_flow=False)

    # 3. Test-time compute scaling for Flow-JEPA: ODE steps N = 1 vs 4 vs 8
    ode_steps_list = (1, 4, 8)
    ode_clean_mse: dict[int, float] = {}
    ode_ood_mse: dict[int, float] = {}
    ode_ref_error: dict[int, float] = {}
    with torch.no_grad():
        z_eval_clean = flow_model.encode(eval_obs_clean)
        z_eval_ood = flow_model.encode(eval_obs_ood)
        z_target = z_eval_clean[:, 1 : plan_horizon + 1]
        z_ref_32 = flow_model.sample_trajectory(
            z_eval_clean[:, 0],
            eval_act,
            num_steps=32,
            num_samples=4,
            prior_mode="gaussian",
            generator=torch.Generator().manual_seed(seed + 4000),
        )
        for n_steps in ode_steps_list:
            pred_c_samples = flow_model.sample_trajectory(
                z_eval_clean[:, 0],
                eval_act,
                num_steps=n_steps,
                num_samples=4,
                prior_mode="gaussian",
                generator=torch.Generator().manual_seed(seed + 4000),
            )
            pred_o_samples = flow_model.sample_trajectory(
                z_eval_ood[:, 0],
                eval_act,
                num_steps=n_steps,
                num_samples=4,
                prior_mode="gaussian",
                generator=torch.Generator().manual_seed(seed + 4001),
            )
            ode_clean_mse[n_steps] = float(
                F.mse_loss(pred_c_samples.mean(dim=1), z_target).item()
            )
            ode_ood_mse[n_steps] = float(
                F.mse_loss(pred_o_samples.mean(dim=1), z_target).item()
            )
            ode_ref_error[n_steps] = float(
                F.mse_loss(pred_c_samples, z_ref_32).item()
            )

    # 4. Held-out reachable CEM planning benchmark (Clean & OOD observations)
    plan_gen = torch.Generator().manual_seed(seed + 5000)
    start_states = env.reset_states(num_plan_tasks, generator=plan_gen)
    target_act = torch.clamp(
        torch.randn((num_plan_tasks, 2), generator=plan_gen) * 0.9,
        -env.cfg.max_action,
        env.cfg.max_action,
    )
    goal_states = start_states.clone()
    for _ in range(plan_horizon):
        goal_states = env.step(goal_states, target_act, generator=plan_gen)

    obs_start_clean = env.render_pixels(start_states)
    obs_goal_clean = env.render_pixels(goal_states)
    obs_start_ood = add_ood_visual_distractors(
        obs_start_clean, severity=ood_severity, seed=seed + 5100
    )
    obs_goal_ood = add_ood_visual_distractors(
        obs_goal_clean, severity=ood_severity, seed=seed + 5200
    )

    init_dist = torch.norm(start_states[:, :2] - goal_states[:, :2], dim=-1)
    rand_actions = (
        torch.rand(
            (num_plan_tasks, plan_horizon, 2),
            generator=torch.Generator().manual_seed(seed + 5300),
        )
        * 2.0
        - 1.0
    )
    rand_final = _execute_plan_in_env(env, start_states, rand_actions, seed=seed + 5400)
    rand_dist = torch.norm(rand_final[:, :2] - goal_states[:, :2], dim=-1)

    with torch.no_grad():
        flow_plan_clean = flow_model.plan_flow_cem(
            obs_start_clean,
            obs_goal_clean,
            horizon=plan_horizon,
            num_candidates=48,
            num_elites=10,
            num_iters=5,
            ode_steps=4,
            num_samples=1,
            prior_mode="mean",
            generator=torch.Generator().manual_seed(seed + 5500),
        )
        lewm_plan_clean = lewm_model.plan_cem(
            lewm_model.encode(obs_start_clean),
            lewm_model.encode(obs_goal_clean),
            horizon=plan_horizon,
            num_samples=48,
            num_iters=5,
            num_elites=10,
            generator=torch.Generator().manual_seed(seed + 5500),
        )

        flow_plan_ood = flow_model.plan_flow_cem(
            obs_start_ood,
            obs_goal_ood,
            horizon=plan_horizon,
            num_candidates=48,
            num_elites=10,
            num_iters=5,
            ode_steps=4,
            num_samples=1,
            prior_mode="mean",
            generator=torch.Generator().manual_seed(seed + 5600),
        )
        lewm_plan_ood = lewm_model.plan_cem(
            lewm_model.encode(obs_start_ood),
            lewm_model.encode(obs_goal_ood),
            horizon=plan_horizon,
            num_samples=48,
            num_iters=5,
            num_elites=10,
            generator=torch.Generator().manual_seed(seed + 5600),
        )

    flow_clean_final = _execute_plan_in_env(
        env, start_states, flow_plan_clean["actions"], seed=seed + 5400
    )
    lewm_clean_final = _execute_plan_in_env(
        env, start_states, lewm_plan_clean["actions"], seed=seed + 5400
    )
    flow_ood_final = _execute_plan_in_env(
        env, start_states, flow_plan_ood["actions"], seed=seed + 5400
    )
    lewm_ood_final = _execute_plan_in_env(
        env, start_states, lewm_plan_ood["actions"], seed=seed + 5400
    )

    flow_clean_dist = torch.norm(flow_clean_final[:, :2] - goal_states[:, :2], dim=-1)
    lewm_clean_dist = torch.norm(lewm_clean_final[:, :2] - goal_states[:, :2], dim=-1)
    flow_ood_dist = torch.norm(flow_ood_final[:, :2] - goal_states[:, :2], dim=-1)
    lewm_ood_dist = torch.norm(lewm_ood_final[:, :2] - goal_states[:, :2], dim=-1)

    flow_metrics.update(
        {
            "clean_plan_final_dist": float(flow_clean_dist.mean().item()),
            "clean_plan_success_rate": float(
                (flow_clean_dist < success_threshold).float().mean().item()
            ),
            "ood_plan_final_dist": float(flow_ood_dist.mean().item()),
            "ood_plan_success_rate": float(
                (flow_ood_dist < success_threshold).float().mean().item()
            ),
            "final_train_loss": float(flow_history["loss"][-1]),
        }
    )
    lewm_metrics.update(
        {
            "clean_plan_final_dist": float(lewm_clean_dist.mean().item()),
            "clean_plan_success_rate": float(
                (lewm_clean_dist < success_threshold).float().mean().item()
            ),
            "ood_plan_final_dist": float(lewm_ood_dist.mean().item()),
            "ood_plan_success_rate": float(
                (lewm_ood_dist < success_threshold).float().mean().item()
            ),
            "final_train_loss": float(lewm_history["loss"][-1]),
        }
    )

    return {
        "config": {
            "seed": seed,
            "train_episodes": train_episodes,
            "eval_episodes": eval_episodes,
            "plan_horizon": plan_horizon,
            "latent_dim": latent_dim,
            "train_steps": train_steps,
            "ood_severity": ood_severity,
            "success_threshold": success_threshold,
        },
        "flow_jepa": flow_metrics,
        "lewm": lewm_metrics,
        "ode_scaling": {
            "clean_mse": ode_clean_mse,
            "ood_mse": ode_ood_mse,
            "ref_32_mse": ode_ref_error,
        },
        "random_baseline": {
            "init_dist": float(init_dist.mean().item()),
            "rand_final_dist": float(rand_dist.mean().item()),
            "rand_success_rate": float(
                (rand_dist < success_threshold).float().mean().item()
            ),
        },
    }
