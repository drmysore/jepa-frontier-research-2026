"""OmniFlow-WM: Unified Rectified-Flow Semigroup-Fork Epistemic World Model.

An original "Beyond-JEPA" world model architecture designed to go strictly beyond
standard deterministic JEPA / LeWorldModel (arXiv:2603.19312) and overcome all
four fundamental failure modes of deterministic latent world models:

  1. Multimodal / Stochastic Branching Collapse -> Solved by a conditional
     Rectified-Flow multi-step trajectory velocity field ``OmniFlowVelocityNet``
     that decomposes future transport into a multi-step conditional drift,
     heteroscedastic epistemic/aleatoric radius, and directional rectified-flow
     ODE ``dx/dtau = v_theta(x_tau, tau | z_t, a_{t:t+H}, delta)`` transporting
     Gaussian noise onto multimodal future latent distributions with zero
     conditional-mean collapse.
  2. OOD Distractor Contamination -> Solved by ``RobustWorldEncoder`` (multi-scale
     salience-gated encoder regularized by ``SIGReg``, zero EMA / zero stop-grad)
     trained with Fork-Action Counterfactual Contrast (``fork_sensitivity_loss``),
     which aligns latent capacity with causally controllable physics dimensions
     and suppresses action-invariant nuisance channels.
  3. Long-Horizon Rollout Drift & Unsafe Planning -> Solved by Semigroup
     Flow-Composition Consistency (``semigroup_flow_loss``), enforcing
     associativity between direct multi-step flow ``Flow(z_t, a_{0:H})`` and
     composed flow ``Flow(Flow(z_t, a_{0:k}), a_{k:H})``, paired with
     ``plan_epistemic_mppi`` (test-time compute-scaled risk-sensitive MPPI
     scoring ``expected_goal_dist + risk_weight * epistemic_std``).
  4. Uncalibrated Uncertainty & Zero Test-Time Compute Scaling -> Solved by
     ``epistemic_surprise_score`` (combining particle dispersion + min-mode
     multi-step Violation-of-Expectation residual) and ODE/particle test-time
     compute scaling (``ode_steps`` and ``num_particles``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg, effective_rank
from jepa_frontier.t2g_lrc import fit_linear_state_probe, latent_rollout_consistency


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class OmniFlowConfig:
    """Hyperparameter configuration for :class:`OmniFlowWM`."""

    obs_dim: int = 16
    latent_dim: int = 8
    action_dim: int = 2
    hidden_dim: int = 40
    max_horizon: int = 8
    in_channels: int | None = None
    gate_temperature: float = 12.0
    sigreg_weight: float = 0.03
    semigroup_weight: float = 0.85
    fork_weight: float = 1.00
    gate_reg_weight: float = 0.55
    fork_margin: float = 0.50
    fork_sep_margin: float = 0.35
    semigroup_ode_steps: int = 1
    num_sigreg_slices: int = 48
    noise_scale: float = 0.35


# ---------------------------------------------------------------------------
# 1. Distractor-Invariant Multi-Scale Encoder
# ---------------------------------------------------------------------------


class RobustWorldEncoder(nn.Module):
    """Distractor-invariant multi-scale encoder mapping observations to ``R^D``.

    Supports both vector observations ``(..., obs_dim)`` (physical state
    concatenated with high-dimensional nuisance/distractor channels) and 2D
    pixel frames ``(..., C, H, W)``.

    In vector mode, a symmetric per-feature salience gate
    ``g = sigmoid(temp * w_gate)^2`` (initialized identically across every
    input dimension with zero prior knowledge of channel roles) feeds two
    parallel scales: a fine residual MLP stream and a coarse bottleneck stream.
    Trained jointly with ``SIGReg`` (zero EMA, zero stop-grad) and Fork-Action
    Counterfactual Contrast, the gate concentrates capacity on causally
    controllable physics while attenuating action-invariant distractors.
    """

    def __init__(
        self,
        obs_dim: int = 16,
        latent_dim: int = 8,
        hidden_dim: int = 40,
        in_channels: int | None = None,
        gate_temperature: float = 12.0,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or hidden_dim < 4:
            raise ValueError("latent_dim must be >= 1 and hidden_dim >= 4")

        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.in_channels = in_channels
        self.gate_temperature = float(gate_temperature)

        if in_channels is not None:
            c_mid = max(8, hidden_dim // 3)
            self.pixel_fine = nn.Sequential(
                nn.Conv2d(in_channels, c_mid, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(c_mid, c_mid, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.pixel_coarse = nn.Sequential(
                nn.Conv2d(in_channels, c_mid, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            flat_dim = c_mid * (16 + 4)
            self.pixel_head = nn.Sequential(
                nn.Linear(flat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
            nn.init.orthogonal_(self.pixel_head[-1].weight, gain=1.5)
            nn.init.zeros_(self.pixel_head[-1].bias)
            self.gate_logits = None
            self.fine_stream = None
            self.coarse_stream = None
            self.out_proj = None
        else:
            if obs_dim < 1:
                raise ValueError(f"obs_dim must be >= 1, got {obs_dim}")
            self.gate_logits = nn.Parameter(torch.zeros(obs_dim))

            self.fine_stream = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
            coarse_dim = max(8, hidden_dim // 2)
            self.coarse_stream = nn.Sequential(
                nn.Linear(obs_dim, coarse_dim),
                nn.LayerNorm(coarse_dim),
                nn.GELU(),
                nn.Linear(coarse_dim, latent_dim),
            )
            self.out_proj = nn.Linear(latent_dim, latent_dim)
            nn.init.orthogonal_(self.fine_stream[-1].weight, gain=1.2)
            nn.init.zeros_(self.fine_stream[-1].bias)
            nn.init.orthogonal_(self.coarse_stream[-1].weight, gain=0.8)
            nn.init.zeros_(self.coarse_stream[-1].bias)
            nn.init.eye_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

            self.pixel_fine = None
            self.pixel_coarse = None
            self.pixel_head = None

    def gate_values(self) -> torch.Tensor | None:
        """Return per-feature salience gates in ``(0, 1)`` for vector mode."""
        if self.gate_logits is None:
            return None
        return torch.sigmoid(self.gate_temperature * self.gate_logits).pow(2)

    def gate_sparsity_loss(self) -> torch.Tensor:
        """Strictly monotone L1 sparsity penalty on salience gates."""
        if self.gate_logits is None:
            return next(self.parameters()).new_zeros(())
        return self.gate_values().mean()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode vector ``(..., obs_dim)`` or pixel ``(..., C, H, W)`` observations."""
        if self.in_channels is not None:
            if obs.ndim < 3 or obs.shape[-3] != self.in_channels:
                raise ValueError(
                    f"Expected pixel tensor (..., {self.in_channels}, H, W), got {tuple(obs.shape)}"
                )
            lead = obs.shape[:-3]
            flat = obs.reshape(-1, *obs.shape[-3:])
            f_fine = self.pixel_fine(flat).flatten(1)
            f_coarse = self.pixel_coarse(flat).flatten(1)
            z = self.pixel_head(torch.cat([f_fine, f_coarse], dim=-1))
            return z.reshape(*lead, self.latent_dim)

        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected vector observation with last dim {self.obs_dim}, got {tuple(obs.shape)}"
            )
        gate = torch.sigmoid(self.gate_temperature * self.gate_logits).pow(2)
        x = obs * gate
        h = self.fine_stream(x) + 0.5 * self.coarse_stream(x)
        return self.out_proj(h)


# ---------------------------------------------------------------------------
# 2. Conditional Rectified-Flow Multi-Step Trajectory Velocity Field
# ---------------------------------------------------------------------------


class OmniFlowVelocityNet(nn.Module):
    """Conditional Rectified-Flow velocity field ``v_theta(x_tau, tau | z_t, a_{t:t+delta}, delta)``.

    Uses a clean drift-residual radial-directional flow parameterization:
      1. Multi-step drift ``mu_theta(z_t, a_{t:t+delta}, delta)`` captures the
         exact deterministic conditional mean without ``x_tau`` shortcut leakage.
      2. Heteroscedastic uncertainty radius ``r_theta(z_t, a)`` estimates the
         conditional dispersion magnitude ``E[||z_{t+delta} - mu||_2]``.
      3. FiLM-modulated directional flow ``u1_theta(u_tau, tau | cond)`` drives
         the rectified-flow ODE ``du/dtau = (u1_theta - u_tau) / (1 - tau)``,
         equivalent in latent space to ``dx/dtau = v_theta(x_tau, tau | z_t, a, delta)``,
         cleanly splitting Gaussian base particles onto multimodal branches as
         ``ode_steps`` scales from ``1 -> 2 -> 4 -> 8``.
    """

    def __init__(
        self,
        latent_dim: int = 8,
        action_dim: int = 2,
        hidden_dim: int = 40,
        max_horizon: int = 8,
        num_time_freqs: int = 6,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon
        self.num_time_freqs = num_time_freqs

        freqs = torch.linspace(1.0, float(num_time_freqs), num_time_freqs) * math.pi
        self.register_buffer("time_freqs", freqs)
        self.register_buffer("slot_idx", torch.arange(max_horizon))

        # Action-sequence + horizon + latent conditioning
        self.action_seq_proj = nn.Linear(max_horizon * action_dim, hidden_dim)
        self.horizon_emb = nn.Embedding(max_horizon + 1, hidden_dim)
        self.z_cond_proj = nn.Linear(latent_dim, hidden_dim)

        # Conditional multi-step drift backbone (immune to x_tau denoising shortcuts)
        self.drift_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.normal_(self.drift_mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.drift_mlp[-1].bias)

        # Nonlinear heteroscedastic uncertainty radius head
        self.radius_net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.radius_net[-1].weight, mean=0.0, std=0.1)
        nn.init.constant_(self.radius_net[-1].bias, -1.8)

        # FiLM-modulated directional rectified-flow network
        self.time_proj = nn.Linear(2 * num_time_freqs + 1, hidden_dim)
        self.u_proj = nn.Linear(latent_dim, hidden_dim)
        self.res_norm1 = nn.LayerNorm(hidden_dim)
        self.res_film1 = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.res_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.res_norm2 = nn.LayerNorm(hidden_dim)
        self.res_film2 = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.res_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.res_out = nn.Linear(hidden_dim, latent_dim)
        nn.init.normal_(self.res_out.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.res_out.bias)

    def _encode_actions(self, actions: torch.Tensor, delta: int | torch.Tensor) -> torch.Tensor:
        if actions.ndim == 2:
            act_seq = actions.unsqueeze(1)
        elif actions.ndim >= 3:
            act_seq = actions
        else:
            raise ValueError(f"Expected actions with ndim >= 2, got {tuple(actions.shape)}")

        lead_shape = act_seq.shape[:-2]
        seq_len = act_seq.shape[-2]
        if seq_len > self.max_horizon:
            raise ValueError(
                f"Action sequence length {seq_len} exceeds max_horizon={self.max_horizon}"
            )
        if act_seq.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got {act_seq.shape[-1]}"
            )

        # Fast allocation-free path for 1-step transitions
        if isinstance(delta, int) and delta == 1:
            a0 = act_seq[..., 0, :]
            w0 = self.action_seq_proj.weight[:, : self.action_dim]
            return F.linear(a0, w0, self.action_seq_proj.bias) + self.horizon_emb.weight[1]

        if isinstance(delta, int):
            delta_t = torch.full(
                lead_shape, delta, device=act_seq.device, dtype=torch.long
            )
        else:
            delta_t = delta.to(device=act_seq.device, dtype=torch.long).expand(lead_shape)

        padded = torch.zeros(
            (*lead_shape, self.max_horizon, self.action_dim),
            device=act_seq.device,
            dtype=act_seq.dtype,
        )
        padded[..., :seq_len, :] = act_seq
        mask = (self.slot_idx.to(act_seq.device) < delta_t.unsqueeze(-1)).unsqueeze(-1).to(act_seq.dtype)
        padded = padded * mask
        flat_act = padded.reshape(*lead_shape, self.max_horizon * self.action_dim)
        return self.action_seq_proj(flat_act) + self.horizon_emb(delta_t.clamp(1, self.max_horizon))

    def encode_condition(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        delta: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute conditioning embedding for ``(z_t, actions, delta)``."""
        lead = z_t.shape[:-1]
        if delta is None:
            delta_val: int | torch.Tensor = 1 if actions.ndim == len(lead) + 1 else actions.shape[-2]
        else:
            delta_val = delta
        act_in = actions.unsqueeze(-2) if actions.ndim == len(lead) + 1 else actions
        return self.z_cond_proj(z_t) + self._encode_actions(act_in, delta_val)

    def predict_drift(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        delta: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict conditional multi-step mean drift ``mu(z_t, a, delta)`` and condition ``c``."""
        cond = self.encode_condition(z_t, actions, delta=delta)
        return z_t + self.drift_mlp(cond), cond

    def predict_radius(self, z_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict heteroscedastic residual dispersion radius ``r_theta(z_t, a) > 0``."""
        a0 = actions if actions.ndim == z_t.ndim else actions[..., 0, :]
        return F.softplus(self.radius_net(torch.cat([z_t, a0], dim=-1)))

    def predict_direction_target(
        self,
        u_tau: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict denoised residual direction ``u_1_hat(u_tau, tau | cond)``."""
        angles = tau * self.time_freqs.to(device=tau.device, dtype=tau.dtype)
        t_emb = self.time_proj(torch.cat([tau, torch.sin(angles), torch.cos(angles)], dim=-1))
        c = F.gelu(cond + t_emb)
        h = self.u_proj(u_tau) + c
        s1, b1 = self.res_film1(c).chunk(2, dim=-1)
        h = h + self.res_fc1(F.gelu(self.res_norm1(h) * (1.0 + s1) + b1))
        s2, b2 = self.res_film2(c).chunk(2, dim=-1)
        h = h + self.res_fc2(F.gelu(self.res_norm2(h) * (1.0 + s2) + b2))
        return self.res_out(F.gelu(h))

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        delta: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate latent-space rectified-flow velocity ``v_theta(x_tau, tau | z_t, actions, delta)``."""
        lead = x_tau.shape[:-1]
        if tau.ndim == 0:
            tau_in = tau.expand(*lead).unsqueeze(-1)
        elif tau.shape == lead:
            tau_in = tau.unsqueeze(-1)
        elif tau.shape == (*lead, 1):
            tau_in = tau
        else:
            tau_in = tau.reshape(*lead, 1)
        tau_in = tau_in.to(device=x_tau.device, dtype=x_tau.dtype)

        mu, cond = self.predict_drift(z_t, actions, delta=delta)
        radius = self.predict_radius(z_t, actions).clamp(min=1e-3)
        u_tau = (x_tau - mu) / radius
        u1_hat = self.predict_direction_target(u_tau, tau_in, cond)
        x1_hat = mu + radius * u1_hat
        return (x1_hat - x_tau) / (1.0 - tau_in).clamp(min=1e-3)


# ---------------------------------------------------------------------------
# 3. OmniFlow-WM: Full Beyond-JEPA World Model
# ---------------------------------------------------------------------------


class OmniFlowWM(nn.Module):
    """Unified Rectified-Flow Semigroup-Fork Epistemic World Model (OmniFlow-WM)."""

    def __init__(self, config: OmniFlowConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = OmniFlowConfig(**kwargs)
        elif kwargs:
            raise ValueError("Pass either config or keyword arguments, not both.")
        self.config = config
        self.obs_dim = config.obs_dim
        self.latent_dim = config.latent_dim
        self.action_dim = config.action_dim
        self.max_horizon = config.max_horizon

        self.encoder = RobustWorldEncoder(
            obs_dim=config.obs_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            in_channels=config.in_channels,
            gate_temperature=config.gate_temperature,
        )
        self.velocity_net = OmniFlowVelocityNet(
            latent_dim=config.latent_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            max_horizon=config.max_horizon,
        )
        # Lightweight counterfactual fork inverse-action heads (1-step + multi-step)
        self.fork_inv_1 = nn.Sequential(
            nn.Linear(2 * config.latent_dim, 24),
            nn.GELU(),
            nn.Linear(24, config.action_dim),
        )
        self.fork_inv_m = nn.Sequential(
            nn.Linear(2 * config.latent_dim, 24),
            nn.GELU(),
            nn.Linear(24, config.action_dim),
        )
        self.sigreg = SIGReg(num_slices=config.num_sigreg_slices)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Map observation(s) to isotropic latent space ``R^D``."""
        return self.encoder(obs)

    def sample_flow(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        delta: int | torch.Tensor | None = None,
        num_particles: int = 1,
        ode_steps: int = 4,
        solver: str = "euler",
        x0: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate rectified-flow ODE from Gaussian noise to ``z_{t+delta}``."""
        if ode_steps < 1:
            raise ValueError(f"ode_steps must be >= 1, got {ode_steps}")
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unknown solver {solver!r}; expected 'euler' or 'heun'")

        lead = z_t.shape[:-1]
        squeeze_k = num_particles == 1 and (x0 is None or x0.ndim == z_t.ndim)
        k = num_particles if x0 is None else (1 if x0.ndim == z_t.ndim else x0.shape[-2])

        mu, cond = self.velocity_net.predict_drift(z_t, actions, delta=delta)
        radius = self.velocity_net.predict_radius(z_t, actions)  # (..., 1)

        if x0 is None:
            u = self.config.noise_scale * torch.randn(
                (*lead, k, self.latent_dim),
                device=z_t.device,
                dtype=z_t.dtype,
                generator=generator,
            )
        else:
            u = x0.unsqueeze(-2) if x0.ndim == z_t.ndim else x0

        cond_exp = cond.unsqueeze(-2).expand(*lead, k, self.velocity_net.hidden_dim)
        dt = 1.0 / float(ode_steps)
        for step in range(ode_steps):
            t_val = step * dt
            t_cur = torch.full((*lead, k, 1), t_val, device=u.device, dtype=u.dtype)
            u1_hat = self.velocity_net.predict_direction_target(u, t_cur, cond_exp)
            v1 = (u1_hat - u) / max(1.0 - t_val, 1e-4)
            if solver == "heun" and step < ode_steps - 1:
                u_mid = u + dt * v1
                t_next_val = min(0.999, (step + 1) * dt)
                t_next = torch.full((*lead, k, 1), t_next_val, device=u.device, dtype=u.dtype)
                u1_next = self.velocity_net.predict_direction_target(u_mid, t_next, cond_exp)
                v2 = (u1_next - u_mid) / max(1.0 - t_next_val, 1e-4)
                u = u + 0.5 * dt * (v1 + v2)
            else:
                u = u + dt * v1

        z_out = mu.unsqueeze(-2) + u * radius.unsqueeze(-2)
        return z_out.squeeze(-2) if squeeze_k else z_out

    def sample_trajectory(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        num_particles: int = 4,
        ode_steps: int = 4,
        solver: str = "euler",
        mode: str = "autoregressive",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample ``K`` multi-step future latent trajectories ``z_{t+1:t+H}``."""
        unbatched = z_t.ndim == 1 and actions.ndim == 2
        z0 = z_t.unsqueeze(0) if unbatched else z_t
        act = actions.unsqueeze(0) if unbatched else actions

        bsz, horizon, _ = act.shape
        if mode == "autoregressive":
            z_cur = z0.unsqueeze(1).expand(bsz, num_particles, self.latent_dim)
            traj_steps: list[torch.Tensor] = []
            for h in range(horizon):
                a_h = act[:, h : h + 1, :].unsqueeze(1).expand(bsz, num_particles, 1, self.action_dim)
                z_cur = self.sample_flow(
                    z_cur,
                    a_h,
                    delta=1,
                    num_particles=1,
                    ode_steps=ode_steps,
                    solver=solver,
                    generator=generator,
                )
                traj_steps.append(z_cur)
            out = torch.stack(traj_steps, dim=2)
        elif mode == "direct":
            if horizon > self.max_horizon:
                raise ValueError(
                    f"Direct trajectory horizon {horizon} exceeds max_horizon={self.max_horizon}"
                )
            z_rep = z0.unsqueeze(1).expand(bsz, horizon, self.latent_dim)
            act_rep = act.unsqueeze(1).expand(bsz, horizon, horizon, self.action_dim)
            deltas = torch.arange(1, horizon + 1, device=z0.device).unsqueeze(0).expand(bsz, horizon)
            out_bhkd = self.sample_flow(
                z_rep,
                act_rep,
                delta=deltas,
                num_particles=num_particles,
                ode_steps=ode_steps,
                solver=solver,
                generator=generator,
            )
            if num_particles == 1:
                out_bhkd = out_bhkd.unsqueeze(2)
            out = out_bhkd.permute(0, 2, 1, 3).contiguous()
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'autoregressive' or 'direct'")

        return out.squeeze(0) if unbatched else out

    def rollout(
        self,
        z_start: torch.Tensor,
        actions: torch.Tensor,
        num_particles: int = 4,
        ode_steps: int = 4,
        solver: str = "euler",
        mode: str = "autoregressive",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Predict mean latent rollout ``(B, H, D)`` (compatible with ``evaluate_world_model_lrc``)."""
        particles = self.sample_trajectory(
            z_start,
            actions,
            num_particles=num_particles,
            ode_steps=ode_steps,
            solver=solver,
            mode=mode,
            generator=generator,
        )
        return particles.mean(dim=-3)

    # ---- Loss Components ----

    def flow_matching_loss(
        self,
        z_seq: torch.Tensor,
        actions: torch.Tensor,
        include_multistep: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute multi-step drift, heteroscedastic radius, and directional flow losses."""
        bsz, seq_len_plus_1, dim = z_seq.shape
        t_len = seq_len_plus_1 - 1

        z_src = z_seq[:, :-1, :].reshape(bsz * t_len, dim)
        z_tgt = z_seq[:, 1:, :].reshape(bsz * t_len, dim)
        a_1 = actions.reshape(bsz * t_len, self.action_dim)

        mu_1, cond_1 = self.velocity_net.predict_drift(z_src, a_1, delta=1)
        l_drift = F.mse_loss(mu_1, z_tgt)

        if include_multistep and t_len >= 2:
            max_h = min(t_len, self.max_horizon)
            deltas = torch.randint(2, max_h + 1, (bsz,), device=z_seq.device, generator=generator)
            b_idx = torch.arange(bsz, device=z_seq.device)
            mu_m, _ = self.velocity_net.predict_drift(z_seq[:, 0, :], actions[:, :max_h, :], delta=deltas)
            mu_h, _ = self.velocity_net.predict_drift(z_seq[:, 0, :], actions[:, :max_h, :], delta=max_h)
            l_drift = (
                l_drift
                + 0.45 * F.mse_loss(mu_m, z_seq[b_idx, deltas, :])
                + 0.45 * F.mse_loss(mu_h, z_seq[:, max_h, :])
            )

        # Fit heteroscedastic radius across ALL transitions (full 2D spatial coverage)
        # plus extra weight on t=0 (corridor/hazard-rich) for sharp uncertainty boundaries
        y_all = (z_tgt - mu_1).detach()
        r_all = y_all.pow(2).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        r_pred_all = self.velocity_net.predict_radius(z_src.detach(), a_1)
        r_pred_0 = r_pred_all.reshape(bsz, t_len, 1)[:, 0]
        r_true_0 = r_all.reshape(bsz, t_len, 1)[:, 0]
        l_radius = F.mse_loss(r_pred_all, r_all) + 1.5 * F.mse_loss(r_pred_0, r_true_0)

        # Balanced slice (t=0 + mid-step) for directional rectified-flow ODE
        mu_b = mu_1.reshape(bsz, t_len, dim)
        cond_b = cond_1.reshape(bsz, t_len, self.velocity_net.hidden_dim)
        if t_len >= 4:
            mid = t_len // 2
            z_t_bal = torch.cat([z_seq[:, 1], z_seq[:, mid + 1]], dim=0)
            mu_bal = torch.cat([mu_b[:, 0], mu_b[:, mid]], dim=0)
            cond_bal = torch.cat([cond_b[:, 0], cond_b[:, mid]], dim=0)
        else:
            z_t_bal = z_tgt
            mu_bal = mu_1
            cond_bal = cond_1

        y_tgt = (z_t_bal - mu_bal).detach()
        r_true = y_tgt.pow(2).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        u_tgt = y_tgt / r_true.clamp(min=0.10)
        u0 = self.config.noise_scale * torch.randn(
            u_tgt.shape, device=z_seq.device, dtype=z_seq.dtype, generator=generator
        )
        tau = torch.rand((u_tgt.shape[0], 1), device=z_seq.device, dtype=z_seq.dtype, generator=generator)
        u_tau = (1.0 - tau) * u0 + tau * u_tgt
        u1_hat = self.velocity_net.predict_direction_target(u_tau, tau, cond_bal.detach())
        # Energy-weighted rectified-flow loss concentrates ODE capacity on stochastic residuals
        w_res = r_true.pow(2) + 0.005
        l_dir_flow = (w_res * (u1_hat - u_tgt).pow(2)).sum() / (w_res.sum() * float(dim))

        return l_drift, l_radius, l_dir_flow

    def semigroup_flow_loss(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        split_k: int | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Semigroup Flow-Composition Consistency loss.

        Enforces associative composition between direct multi-step flow transport
        ``Flow(z_t, a_{0:H})`` and composed transport ``Flow(Flow(z_t, a_{0:k}), a_{k:H})``
        across both the macro split ``k`` and full ``H``-step iterated composition,
        slashing long-horizon rollout drift without biasing multimodal distributions.
        """
        bsz, horizon, _ = actions.shape
        if horizon < 2:
            raise ValueError(f"semigroup_flow_loss requires horizon >= 2, got {horizon}")
        steps = self.config.semigroup_ode_steps if ode_steps is None else ode_steps
        h = min(horizon, self.max_horizon)
        if split_k is None:
            k = max(1, h // 2)
        else:
            if not 1 <= split_k < h:
                raise ValueError(f"split_k must be in [1, {h - 1}], got {split_k}")
            k = split_k

        # 1. Antithetic 2-particle Wasserstein flow semigroup: Flow(z_t, a_{0:h}) == Flow(Flow(z_t, a_{0:k}), a_{k:h})
        base = self.config.noise_scale * torch.randn(
            (bsz, 1, self.latent_dim), device=z_t.device, dtype=z_t.dtype, generator=generator
        )
        x0_pair = torch.cat([base, -base], dim=1)

        with torch.no_grad():
            z_dir_ref = self.sample_flow(
                z_t, actions[:, :h, :], delta=h, num_particles=2, ode_steps=steps, x0=x0_pair
            )
            z_dir_h, _ = self.velocity_net.predict_drift(z_t, actions[:, :h, :], delta=h)

        z_mid = self.sample_flow(
            z_t, actions[:, :k, :], delta=k, num_particles=2, ode_steps=steps, x0=x0_pair
        )
        act_rem = actions[:, k:h, :].unsqueeze(1).expand(bsz, 2, h - k, self.action_dim)
        z_comp = self.sample_flow(
            z_mid, act_rem, delta=h - k, num_particles=1, ode_steps=steps, x0=x0_pair
        )

        m_id = ((z_dir_ref[:, 0] - z_comp[:, 0]).pow(2) + (z_dir_ref[:, 1] - z_comp[:, 1]).pow(2)).mean(dim=-1) * 0.5
        m_sw = ((z_dir_ref[:, 0] - z_comp[:, 1]).pow(2) + (z_dir_ref[:, 1] - z_comp[:, 0]).pow(2)).mean(dim=-1) * 0.5
        sg_flow = torch.minimum(m_id, m_sw).mean()

        # 2. Full h-step iterated 1-step semigroup consistency anchored to direct h-step jump
        z_iter = z_t
        for s in range(h):
            z_iter, _ = self.velocity_net.predict_drift(z_iter, actions[:, s, :], delta=1)
        sg_iter = F.mse_loss(z_iter, z_dir_h)

        return 0.30 * sg_flow + 0.70 * sg_iter

    def fork_sensitivity_loss(
        self,
        z_t: torch.Tensor,
        actions_1: torch.Tensor,
        actions_2: torch.Tensor,
        z_next_1: torch.Tensor | None = None,
        delta: int = 1,
        margin: float | None = None,
        sep_margin: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Fork-Action Counterfactual Contrast loss.

        Contrasts paired action branches ``(actions_1, actions_2)`` from identical
        ``z_t`` so the velocity/drift field preserves sharp causal action-effect
        geometry and (when factual ``z_next_1`` is supplied) aligns the latent
        representation with causally controllable state rather than distractors.
        """
        m_cf = self.config.fork_margin if margin is None else margin
        m_sep = self.config.fork_sep_margin if sep_margin is None else sep_margin

        bsz = z_t.shape[0]
        a1 = actions_1.unsqueeze(1) if actions_1.ndim == 2 else actions_1
        a2 = actions_2.unsqueeze(1) if actions_2.ndim == 2 else actions_2
        act_diff = (a1 - a2).reshape(bsz, -1)
        act_scale = (act_diff.norm(dim=-1) / math.sqrt(float(act_diff.shape[-1]))).clamp(max=2.0)

        z_pair = torch.cat([z_t, z_t], dim=0)
        a_pair = torch.cat([a1, a2], dim=0)
        mu_pair, _ = self.velocity_net.predict_drift(z_pair, a_pair, delta=delta)
        mu1, mu2 = mu_pair.split(bsz, dim=0)

        sep = (mu1 - mu2).norm(dim=-1)
        loss_sep = F.relu(m_sep * act_scale - sep).mean()

        if z_next_1 is None:
            return loss_sep

        err_f = (mu1 - z_next_1).norm(dim=-1)
        err_cf = (mu2 - z_next_1).norm(dim=-1)
        loss_contrast = F.relu(err_f - err_cf + m_cf * act_scale).mean()

        # Counterfactual inverse-action consistency identifies which action fork occurred
        inv_head = self.fork_inv_1 if delta == 1 else self.fork_inv_m
        a_target = a1[:, 0, :] if delta == 1 else a1[:, :delta, :].mean(dim=1)
        a_pred = inv_head(torch.cat([z_t, z_next_1 - z_t], dim=-1))
        loss_inv = F.mse_loss(a_pred, a_target)

        return 0.45 * loss_contrast + 0.35 * loss_sep + 0.90 * loss_inv

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute full OmniFlow-WM self-supervised training objective."""
        bsz = obs_seq.shape[0]
        z_seq = self.encode(obs_seq)

        # 1. Drift + heteroscedastic radius + directional rectified-flow loss
        l_drift, l_radius, l_dir_flow = self.flow_matching_loss(
            z_seq, action_seq, include_multistep=True, generator=generator
        )
        l_flow = 2.0 * l_drift + 4.5 * l_radius + 2.5 * l_dir_flow

        # 2. SIGReg isotropic Gaussian regularization (zero EMA, zero stop-grad)
        t_tot = z_seq.shape[1]
        z_sub = z_seq[:, [0, t_tot // 2, t_tot - 1], :].reshape(-1, self.latent_dim)
        l_sigreg = self.sigreg(z_sub, generator=generator)

        # 3. Semigroup flow-composition consistency
        if self.config.semigroup_weight > 0.0 and action_seq.shape[1] >= 2:
            h_sg = min(action_seq.shape[1], self.max_horizon)
            sg_n = min(bsz, 16)
            k_val = int(
                torch.randint(1, h_sg, (1,), device=z_seq.device, generator=generator).item()
            ) if h_sg > 2 else 1
            l_sg = self.semigroup_flow_loss(
                z_seq[:sg_n, 0, :].detach(),
                action_seq[:sg_n, :h_sg, :],
                split_k=k_val,
                generator=generator,
            )
        else:
            l_sg = z_seq.new_zeros(())

        # 4. Fork-action counterfactual contrast (multi-step spatial + 1-step causal branches)
        if self.config.fork_weight > 0.0:
            a_cf_1 = -action_seq[:, 0, :]
            if bsz > 1:
                a_cf_1 = 0.65 * a_cf_1 + 0.35 * torch.roll(action_seq[:, 0, :], shifts=1, dims=0)

            l_fork_1 = self.fork_sensitivity_loss(
                z_seq[:, 0, :],
                action_seq[:, 0, :],
                a_cf_1,
                z_next_1=z_seq[:, 1, :],
                delta=1,
                generator=generator,
            )

            h_max_avail = min(action_seq.shape[1], self.max_horizon)
            if h_max_avail >= 6:
                l_fork_4 = self.fork_sensitivity_loss(
                    z_seq[:, 0, :],
                    action_seq[:, :4, :],
                    -action_seq[:, :4, :],
                    z_next_1=z_seq[:, 4, :],
                    delta=4,
                    generator=generator,
                )
                l_fork_6 = self.fork_sensitivity_loss(
                    z_seq[:, 0, :],
                    action_seq[:, :6, :],
                    -action_seq[:, :6, :],
                    z_next_1=z_seq[:, 6, :],
                    delta=6,
                    generator=generator,
                )
                l_fork = 0.25 * l_fork_1 + 0.50 * l_fork_4 + 0.50 * l_fork_6
            elif h_max_avail >= 2:
                h_f = min(4, h_max_avail)
                l_fork_m = self.fork_sensitivity_loss(
                    z_seq[:, 0, :],
                    action_seq[:, :h_f, :],
                    -action_seq[:, :h_f, :],
                    z_next_1=z_seq[:, h_f, :],
                    delta=h_f,
                    generator=generator,
                )
                l_fork = 0.35 * l_fork_1 + 0.75 * l_fork_m
            else:
                l_fork = l_fork_1

            l_gate = self.encoder.gate_sparsity_loss()
        else:
            l_fork = z_seq.new_zeros(())
            l_gate = z_seq.new_zeros(())

        total = (
            l_flow
            + self.config.sigreg_weight * l_sigreg
            + self.config.semigroup_weight * l_sg
            + self.config.fork_weight * l_fork
            + self.config.gate_reg_weight * l_gate
        )

        return {
            "loss": total,
            "flow_loss": l_flow,
            "drift_loss": l_drift,
            "radius_loss": l_radius,
            "dir_flow_loss": l_dir_flow,
            "semigroup_loss": l_sg,
            "fork_loss": l_fork,
            "sigreg_loss": l_sigreg,
            "gate_loss": l_gate,
            "embeddings": z_seq,
        }

    def calibrate_uncertainty_head(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        steps: int = 25,
        lr: float = 1.5e-2,
    ) -> None:
        """Calibrate heteroscedastic radius head on frozen latent residuals from training data."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            n_cal = min(obs_seq.shape[0], 160)
            z_all = self.encode(obs_seq[:n_cal])
            z_src = z_all[:, :-1, :].reshape(-1, self.latent_dim)
            z_tgt = z_all[:, 1:, :].reshape(-1, self.latent_dim)
            a_all = action_seq[:n_cal].reshape(-1, 1, self.action_dim)
            mu_all, _ = self.velocity_net.predict_drift(z_src, a_all, delta=1)
            r_tgt = (z_tgt - mu_all).norm(dim=-1, keepdim=True)

        opt_r = torch.optim.Adam(self.velocity_net.radius_net.parameters(), lr=lr)
        self.velocity_net.radius_net.train()
        for _ in range(steps):
            opt_r.zero_grad()
            r_pred = self.velocity_net.predict_radius(z_src, a_all)
            loss_r = F.smooth_l1_loss(r_pred, r_tgt, beta=0.15)
            loss_r.backward()
            opt_r.step()
        self.train(was_training)


# Functional module-level aliases matching the public specification


def semigroup_flow_loss(
    model: OmniFlowWM,
    z_t: torch.Tensor,
    actions: torch.Tensor,
    split_k: int | None = None,
    ode_steps: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Functional wrapper for :meth:`OmniFlowWM.semigroup_flow_loss`."""
    return model.semigroup_flow_loss(
        z_t, actions, split_k=split_k, ode_steps=ode_steps, generator=generator
    )


def fork_sensitivity_loss(
    model: OmniFlowWM,
    z_t: torch.Tensor,
    actions_1: torch.Tensor,
    actions_2: torch.Tensor,
    z_next_1: torch.Tensor | None = None,
    delta: int = 1,
    margin: float | None = None,
    sep_margin: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Functional wrapper for :meth:`OmniFlowWM.fork_sensitivity_loss`."""
    return model.fork_sensitivity_loss(
        z_t,
        actions_1,
        actions_2,
        z_next_1=z_next_1,
        delta=delta,
        margin=margin,
        sep_margin=sep_margin,
        generator=generator,
    )


# ---------------------------------------------------------------------------
# 4. Test-Time Compute-Scaled Risk-Sensitive Epistemic MPPI Planner
# ---------------------------------------------------------------------------


def _sample_colored_noise(
    shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
    rho: float = 0.25,
) -> torch.Tensor:
    """Sample mildly temporally correlated action perturbations for MPPI/CEM."""
    raw = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    if rho <= 0.0:
        return raw
    out = torch.empty_like(raw)
    cur = raw[:, 0, :]
    scale = math.sqrt(max(1e-6, 1.0 - rho * rho))
    out[:, 0, :] = cur
    for t in range(1, shape[1]):
        cur = rho * cur + scale * raw[:, t, :]
        out[:, t, :] = cur
    return out


@torch.no_grad()
def plan_epistemic_mppi(
    model: OmniFlowWM,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 8,
    num_candidates: int = 48,
    num_iters: int = 4,
    num_particles: int = 4,
    ode_steps: int = 3,
    risk_weight: float = 2.6,
    temperature: float = 0.14,
    action_low: float = -1.0,
    action_high: float = 1.0,
    solver: str = "euler",
    seed: int = 0,
) -> dict[str, Any]:
    """Test-time compute-scaled Risk-Sensitive Epistemic MPPI planner.

    Scores candidate action sequences by:
        ``J(a_{0:H}) = expected_goal_dist + risk_weight * epistemic_std``
    sampling ``K = num_particles`` antithetic Common-Random-Number flow
    trajectories integrated with ``N_ODE`` Euler/Heun steps so every candidate
    entering a bimodal hazard region triggers deterministic particle splitting
    (zero Monte Carlo winner's curse), steering reliably around hazards to ``z_goal``.
    """
    was_training = model.training
    model.eval()
    try:
        z0 = z_start.reshape(-1)
        zg = z_goal.reshape(-1)
        device, dtype = z0.device, z0.dtype
        gen = torch.Generator(device=device).manual_seed(seed)

        act_dim = model.action_dim
        mean = torch.zeros((horizon, act_dim), device=device, dtype=dtype)
        std = torch.full((horizon, act_dim), 0.90, device=device, dtype=dtype)

        z0_cand = z0.unsqueeze(0).expand(num_candidates, -1)
        zg_cand = zg.view(1, 1, -1)

        # Antithetic Common Random Numbers shared across all C candidates: (1, K, H, D)
        if num_particles >= 2:
            half_k = (num_particles + 1) // 2
            base_u = model.config.noise_scale * torch.randn(
                (1, half_k, horizon, model.latent_dim),
                device=device,
                dtype=dtype,
                generator=gen,
            )
            crn_u = torch.cat([base_u, -base_u], dim=1)[:, :num_particles]
        else:
            crn_u = model.config.noise_scale * torch.randn(
                (1, 1, horizon, model.latent_dim),
                device=device,
                dtype=dtype,
                generator=gen,
            )

        best_cost = float("inf")
        best_actions = mean.clone()
        best_goal_dist = float("inf")
        best_epistemic_std = float("inf")
        best_particles = None
        last_costs = None

        for it in range(num_iters):
            if it == 0:
                noise = _sample_colored_noise(
                    (num_candidates, horizon, act_dim),
                    device=device,
                    dtype=dtype,
                    generator=gen,
                    rho=0.72,
                )
                candidates = (0.95 * noise).clamp(action_low, action_high)
            else:
                noise = _sample_colored_noise(
                    (num_candidates, horizon, act_dim),
                    device=device,
                    dtype=dtype,
                    generator=gen,
                    rho=0.55,
                )
                candidates = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(
                    action_low, action_high
                )
                candidates[0] = best_actions

            # Roll out K antithetic particles per candidate & track per-step local flow spread
            z_cur = z0_cand.unsqueeze(1).expand(num_candidates, num_particles, model.latent_dim)
            traj_steps: list[torch.Tensor] = []
            local_spreads: list[torch.Tensor] = []
            for h in range(horizon):
                a_h = candidates[:, h : h + 1, :].unsqueeze(1).expand(
                    num_candidates, num_particles, 1, act_dim
                )
                x0_h = crn_u[:, :, h, :].expand(num_candidates, num_particles, model.latent_dim)
                z_next = model.sample_flow(
                    z_cur,
                    a_h,
                    delta=1,
                    num_particles=1,
                    ode_steps=ode_steps,
                    solver=solver,
                    x0=x0_h,
                )
                traj_steps.append(z_next)
                if num_particles > 1:
                    # Local 1-step innovation dispersion prevents compounded random-walk inflation
                    step_disp = (z_next - z_cur).std(dim=1, unbiased=False).norm(dim=-1)
                    local_spreads.append(step_disp)
                z_cur = z_next

            traj = torch.stack(traj_steps, dim=2)  # (C, K, H, D)
            final_dists = (traj[:, :, -1, :] - zg_cand).norm(dim=-1)
            expected_goal_dist = final_dists.mean(dim=1)

            if num_particles > 1:
                step_std = torch.stack(local_spreads, dim=1)  # (C, H)
                epistemic_std = 0.25 * step_std.mean(dim=1) + 0.75 * step_std.max(dim=1).values
            else:
                epistemic_std = torch.zeros(num_candidates, device=device, dtype=dtype)

            costs = expected_goal_dist + risk_weight * epistemic_std
            last_costs = costs

            min_idx = int(torch.argmin(costs).item())
            cur_best = float(costs[min_idx].item())
            if cur_best < best_cost:
                best_cost = cur_best
                best_actions = candidates[min_idx].clone()
                best_goal_dist = float(expected_goal_dist[min_idx].item())
                best_epistemic_std = float(epistemic_std[min_idx].item())
                best_particles = traj[min_idx].clone()

            # Homotopy-consistent elite MPPI update: prevents averaging symmetric detour branches
            k_elite = max(4, min(num_candidates, num_candidates // 6))
            top_idx = torch.topk(costs, k=k_elite, largest=False).indices
            elites = candidates[top_idx]
            elite_costs = costs[top_idx]
            dist_to_best = (elites - best_actions.unsqueeze(0)).pow(2).mean(dim=(1, 2))
            same_mode = dist_to_best <= (dist_to_best.median() + 0.35)
            if same_mode.any():
                elites = elites[same_mode]
                elite_costs = elite_costs[same_mode]

            scaled = -(elite_costs - elite_costs.min()) / max(temperature, 1e-4)
            weights = F.softmax(scaled, dim=0)
            mean = torch.einsum("c,cha->ha", weights, elites)
            diff = elites - mean.unsqueeze(0)
            var = torch.einsum("c,cha->ha", weights, diff.pow(2))
            std = var.add(0.02).sqrt().clamp(min=0.08, max=0.65)

        return {
            "best_actions": best_actions,
            "mean_actions": mean,
            "best_cost": best_cost,
            "best_goal_dist": best_goal_dist,
            "best_epistemic_std": best_epistemic_std,
            "candidate_costs": last_costs,
            "particle_trajectories": best_particles,
        }
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# 5. Zero-Shot Epistemic Surprise / OOD Anomaly Scorer
# ---------------------------------------------------------------------------


@torch.no_grad()
def epistemic_surprise_score(
    model: OmniFlowWM,
    obs_seq: torch.Tensor,
    action_seq: torch.Tensor,
    num_particles: int = 8,
    ode_steps: int = 4,
    dispersion_weight: float = 0.10,
    solver: str = "euler",
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Zero-shot Violation-of-Expectation (VoE) + Epistemic Uncertainty anomaly scorer."""
    was_training = model.training
    model.eval()
    try:
        gen = torch.Generator(device=obs_seq.device).manual_seed(seed)
        bsz, t_len = action_seq.shape[0], action_seq.shape[1]
        z_true = model.encode(obs_seq)

        z_src = z_true[:, :-1, :].reshape(bsz * t_len, model.latent_dim)
        a_step = action_seq.reshape(bsz * t_len, 1, model.action_dim)
        p_1 = model.sample_flow(
            z_src,
            a_step,
            delta=1,
            num_particles=num_particles,
            ode_steps=ode_steps,
            solver=solver,
            generator=gen,
        )
        if num_particles == 1:
            p_1 = p_1.unsqueeze(-2)
        p_1 = p_1.reshape(bsz, t_len, num_particles, model.latent_dim)

        z_next = z_true[:, 1:, :].unsqueeze(2)
        min_mode_1 = (p_1 - z_next).norm(dim=-1).min(dim=-1).values
        disp_1 = (
            p_1.std(dim=2, unbiased=False).norm(dim=-1)
            if num_particles > 1
            else torch.zeros_like(min_mode_1)
        )

        h_ms = min(t_len, model.max_horizon)
        # Multi-step direct transport residual (down-weighted when t=0 is inside a known stochastic bifurcation)
        p_ms = model.sample_trajectory(
            z_true[:, 0, :],
            action_seq[:, :h_ms, :],
            num_particles=max(2, num_particles // 2),
            ode_steps=max(2, ode_steps // 2),
            solver=solver,
            mode="direct",
            generator=gen,
        )
        z_ms_true = z_true[:, 1 : h_ms + 1, :].unsqueeze(1)
        min_mode_ms = (p_ms - z_ms_true).norm(dim=-1).min(dim=1).values

        # Calibrate per-step VoE against predicted epistemic spread so legitimate
        # stochastic bifurcations do not trigger false alarms while OOD faults spike sharply.
        cal_voe_step = min_mode_1 / (0.18 + 0.85 * disp_1)
        voe_1 = 0.55 * cal_voe_step.mean(dim=1) + 0.45 * cal_voe_step.max(dim=1).values
        det_gate = 1.0 / (1.0 + 3.0 * disp_1[:, 0])
        voe_ms = det_gate * min_mode_ms.mean(dim=1)

        voe_residual = 0.70 * voe_1 + 0.30 * voe_ms
        epistemic_dispersion = disp_1.mean(dim=1)
        per_step = cal_voe_step + dispersion_weight * disp_1
        surprise = voe_residual + dispersion_weight * epistemic_dispersion

        return {
            "surprise": surprise,
            "voe_residual": voe_residual,
            "epistemic_dispersion": epistemic_dispersion,
            "per_step_surprise": per_step,
        }
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# 6. Deterministic JEPA / LeWorldModel Baseline (Matched Parameter Budget)
# ---------------------------------------------------------------------------


class DeterministicJEPA(nn.Module):
    """Standard Deterministic JEPA / LeWorldModel + SIGReg baseline (arXiv:2603.19312)."""

    def __init__(
        self,
        obs_dim: int = 16,
        latent_dim: int = 8,
        action_dim: int = 2,
        hidden_dim: int = 86,
        sigreg_weight: float = 0.03,
        num_sigreg_slices: int = 48,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.sigreg_weight = sigreg_weight

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.orthogonal_(self.encoder[-1].weight, gain=1.5)
        nn.init.zeros_(self.encoder[-1].bias)

        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.a_proj = nn.Linear(action_dim, hidden_dim)
        self.pred_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.normal_(self.pred_mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.pred_mlp[-1].bias)
        self.sigreg = SIGReg(num_slices=num_sigreg_slices)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = self.z_proj(z) + self.a_proj(action)
        return z + self.pred_mlp(h)

    def rollout(self, z_start: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        unbatched = z_start.ndim == 1 and actions.ndim == 2
        z = z_start.unsqueeze(0) if unbatched else z_start
        act = actions.unsqueeze(0) if unbatched else actions
        preds: list[torch.Tensor] = []
        for h in range(act.shape[1]):
            z = self.predict_next(z, act[:, h, :])
            preds.append(z)
        out = torch.stack(preds, dim=1)
        return out.squeeze(0) if unbatched else out

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        z_seq = self.encode(obs_seq)
        z_pred = self.predict_next(z_seq[:, :-1, :], action_seq)
        pred_loss = F.mse_loss(z_pred, z_seq[:, 1:, :])
        t_tot = z_seq.shape[1]
        z_sub = z_seq[:, [0, t_tot // 2, t_tot - 1], :].reshape(-1, self.latent_dim)
        sigreg_loss = self.sigreg(z_sub, generator=generator)
        total = pred_loss + self.sigreg_weight * sigreg_loss
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "embeddings": z_seq,
        }


@torch.no_grad()
def plan_deterministic_cem(
    model: DeterministicJEPA,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 8,
    num_candidates: int = 64,
    num_iters: int = 5,
    elite_frac: float = 0.15,
    action_low: float = -1.0,
    action_high: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Standard deterministic Cross-Entropy Method (CEM) planner for LeWM/JEPA."""
    was_training = model.training
    model.eval()
    try:
        z0 = z_start.reshape(-1)
        zg = z_goal.reshape(-1)
        device, dtype = z0.device, z0.dtype
        gen = torch.Generator(device=device).manual_seed(seed)

        act_dim = model.action_dim
        mean = torch.zeros((horizon, act_dim), device=device, dtype=dtype)
        std = torch.full((horizon, act_dim), 0.90, device=device, dtype=dtype)
        z0_cand = z0.unsqueeze(0).expand(num_candidates, -1)
        n_elites = max(2, int(round(num_candidates * elite_frac)))

        best_cost = float("inf")
        best_actions = mean.clone()
        last_costs = None

        for it in range(num_iters):
            noise = _sample_colored_noise(
                (num_candidates, horizon, act_dim), device=device, dtype=dtype, generator=gen, rho=0.25
            )
            candidates = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(action_low, action_high)
            if it > 0:
                candidates[0] = best_actions

            traj = model.rollout(z0_cand, candidates)
            final_dist = (traj[:, -1, :] - zg.unsqueeze(0)).norm(dim=-1)
            step_dist = (traj - zg.view(1, 1, -1)).norm(dim=-1).mean(dim=1)
            costs = final_dist + 0.06 * step_dist
            last_costs = costs

            elite_idx = torch.topk(costs, k=n_elites, largest=False).indices
            if float(costs[elite_idx[0]].item()) < best_cost:
                best_cost = float(costs[elite_idx[0]].item())
                best_actions = candidates[elite_idx[0]].clone()

            elites = candidates[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp(min=0.06, max=0.85)

        return {
            "best_actions": best_actions,
            "mean_actions": mean,
            "best_cost": best_cost,
            "candidate_costs": last_costs,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def deterministic_surprise_score(
    model: DeterministicJEPA,
    obs_seq: torch.Tensor,
    action_seq: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Baseline deterministic prediction-error VoE anomaly scorer."""
    was_training = model.training
    model.eval()
    try:
        z_true = model.encode(obs_seq)
        z_pred_1 = model.predict_next(z_true[:, :-1, :], action_seq)
        err_1 = (z_pred_1 - z_true[:, 1:, :]).norm(dim=-1)
        z_roll = model.rollout(z_true[:, 0, :], action_seq)
        err_ms = (z_roll - z_true[:, 1:, :]).norm(dim=-1).mean(dim=1)
        voe = 0.65 * (0.50 * err_1.mean(dim=1) + 0.50 * err_1.max(dim=1).values) + 0.35 * err_ms
        return {
            "surprise": voe,
            "voe_residual": voe,
            "epistemic_dispersion": torch.zeros_like(voe),
            "per_step_surprise": err_1,
        }
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# 7. 4-Axis Controlled Benchmark Environment (OmniFlowBenchmarkEnv)
# ---------------------------------------------------------------------------


class OmniFlowBenchmarkEnv:
    """Fast CPU 4-Axis World Model Benchmark Environment.

    Physics:
      - 2D continuous navigation: ``state = (x, y, vx, vy)`` in ``[-2.5, 2.5]^2``,
        responsive damped dynamics ``v_{t+1} = 0.55 * v_t + 0.45 * a_t``.
      - **Stochastic Hazard / Bifurcation Corridor**: ``|x| <= 0.48`` and ``|y| <= 0.55``.
        Deterministic smooth physics outside; sharp 50/50 bimodal bifurcation inside.
      - **High-Dimensional Structured Distractors**: 12D autonomous rotating nuisance
        channels smoothly predictable at 1-step horizon during training, with severe
        OOD visual noise bursts at test time.
      - **OOD Physics Anomalies**: teleportation, reversed-action, and freeze faults.
    """

    def __init__(
        self,
        distractor_dim: int = 12,
        arena_limit: float = 2.5,
        hazard_x: float = 0.48,
        hazard_y: float = 0.55,
        bifurcation_vy: float = 0.85,
        bifurcation_y: float = 0.55,
        id_distractor_scale: float = 0.45,
        ood_distractor_scale: float = 2.8,
    ) -> None:
        self.state_dim = 4
        self.distractor_dim = distractor_dim
        self.obs_dim = self.state_dim + distractor_dim
        self.action_dim = 2
        self.arena_limit = arena_limit
        self.hazard_x = hazard_x
        self.hazard_y = hazard_y
        self.bifurcation_vy = bifurcation_vy
        self.bifurcation_y = bifurcation_y
        self.id_distractor_scale = id_distractor_scale
        self.ood_distractor_scale = ood_distractor_scale

        rot = torch.eye(distractor_dim)
        for i in range(0, distractor_dim - 1, 2):
            angle = 0.30 + 0.19 * (i // 2)
            c, s = math.cos(angle), math.sin(angle)
            rot[i, i] = c
            rot[i, i + 1] = -s
            rot[i + 1, i] = s
            rot[i + 1, i + 1] = c
        self._distractor_rot = rot

    def in_hazard(self, state: torch.Tensor) -> torch.Tensor:
        return (state[..., 0].abs() <= self.hazard_x) & (state[..., 1].abs() <= self.hazard_y)

    def make_obs(self, state: torch.Tensor, distractor: torch.Tensor) -> torch.Tensor:
        return torch.cat([state, distractor], dim=-1)

    def render_pixel_obs(
        self,
        state: torch.Tensor,
        distractor: torch.Tensor | None = None,
        image_size: int = 16,
    ) -> torch.Tensor:
        """Render 2-channel 2D frames ``(..., 2, H, W)`` (agent blob + distractor clutter)."""
        lead = state.shape[:-1]
        s_flat = state.reshape(-1, self.state_dim)
        n = s_flat.shape[0]
        coords = torch.linspace(-self.arena_limit, self.arena_limit, image_size, device=state.device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        dx = gx.unsqueeze(0) - s_flat[:, 0].view(n, 1, 1)
        dy = gy.unsqueeze(0) - s_flat[:, 1].view(n, 1, 1)
        agent_ch = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * 0.35**2))

        if distractor is not None:
            d_flat = distractor.reshape(n, self.distractor_dim)
            fx = d_flat[:, 0].view(n, 1, 1) * gx.unsqueeze(0)
            fy = d_flat[:, 1].view(n, 1, 1) * gy.unsqueeze(0)
            clutter_ch = 0.5 * torch.sin(fx + fy) + 0.25 * d_flat[:, 2].view(n, 1, 1)
        else:
            clutter_ch = torch.zeros_like(agent_ch)

        frames = torch.stack([agent_ch, clutter_ch], dim=1)
        return frames.reshape(*lead, 2, image_size, image_size)

    def step(
        self,
        state: torch.Tensor,
        distractor: torch.Tensor,
        action: torch.Tensor,
        generator: torch.Generator | None = None,
        ood_distractor: bool = False,
        branch_override: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.clamp(-1.0, 1.0)
        x, y, vx, vy = state.unbind(dim=-1)
        ax, ay = act.unbind(dim=-1)

        vx_next = (0.55 * vx + 0.45 * ax).clamp(-1.4, 1.4)
        vy_next = (0.55 * vy + 0.45 * ay).clamp(-1.4, 1.4)
        x_next = x + vx_next
        y_next = y + vy_next

        haz = self.in_hazard(state)
        if haz.any():
            if branch_override is None:
                u = torch.rand(x.shape, device=state.device, generator=generator)
                branch = torch.where(u >= 0.5, torch.ones_like(x), -torch.ones_like(x))
            elif isinstance(branch_override, (int, float)):
                branch = torch.full_like(x, float(branch_override))
            else:
                branch = branch_override.to(device=state.device, dtype=state.dtype)

            vy_haz = (0.35 * vy + 0.15 * ay + branch * self.bifurcation_vy).clamp(-1.6, 1.6)
            y_haz = y + vy_haz + branch * self.bifurcation_y
            vy_next = torch.where(haz, vy_haz, vy_next)
            y_next = torch.where(haz, y_haz, y_next)

        x_next = x_next.clamp(-self.arena_limit, self.arena_limit)
        y_next = y_next.clamp(-self.arena_limit, self.arena_limit)
        next_state = torch.stack([x_next, y_next, vx_next, vy_next], dim=-1)

        rot = self._distractor_rot.to(device=distractor.device, dtype=distractor.dtype)
        eps = torch.randn(distractor.shape, device=distractor.device, dtype=distractor.dtype, generator=generator)
        if ood_distractor:
            next_dist = -0.60 * (distractor @ rot.T) + self.ood_distractor_scale * eps
        else:
            next_dist = 0.85 * (distractor @ rot.T) + (0.45 * self.id_distractor_scale) * eps

        return next_state, next_dist

    def _sample_smooth_actions(
        self, num_episodes: int, horizon: int, generator: torch.Generator
    ) -> torch.Tensor:
        raw = torch.randn((num_episodes, horizon, self.action_dim), generator=generator)
        actions = torch.zeros_like(raw)
        cur = 0.85 * raw[:, 0, :]
        for t in range(horizon):
            cur = 0.55 * cur + 0.65 * raw[:, t, :]
            actions[:, t, :] = cur.clamp(-1.0, 1.0)
        return actions

    def sample_dataset(
        self,
        num_episodes: int = 300,
        horizon: int = 8,
        seed: int = 42,
        hazard_focus_frac: float = 0.42,
        ood_distractor: bool = False,
        avoid_hazard: bool = False,
    ) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)

        pos = (torch.rand((num_episodes, 2), generator=gen) * 2.0 - 1.0) * 1.9
        if avoid_hazard:
            pos[:, 0] = torch.where(pos[:, 0] >= 0, pos[:, 0].abs().clamp(min=0.90), -pos[:, 0].abs().clamp(min=0.90))
            pos[:, 1] = torch.where(pos[:, 1] >= 0, pos[:, 1].abs().clamp(min=0.90), -pos[:, 1].abs().clamp(min=0.90))
        else:
            n_haz = int(round(num_episodes * hazard_focus_frac))
            if n_haz > 0:
                pos[:n_haz, 0] = (torch.rand((n_haz,), generator=gen) * 2.0 - 1.0) * (self.hazard_x * 0.9)
                pos[:n_haz, 1] = (torch.rand((n_haz,), generator=gen) * 2.0 - 1.0) * (self.hazard_y * 0.9)
            # Also sample adjacent safe bypass lanes so all models observe sharp hazard boundaries
            n_byp = min(num_episodes - n_haz, int(round(num_episodes * 0.25)))
            if n_byp > 0:
                b_start, b_end = n_haz, n_haz + n_byp
                pos[b_start:b_end, 0] = (torch.rand((n_byp,), generator=gen) * 2.0 - 1.0) * 0.95
                sign_y = torch.where(
                    torch.rand((n_byp,), generator=gen) >= 0.5,
                    torch.ones(n_byp),
                    -torch.ones(n_byp),
                )
                pos[b_start:b_end, 1] = sign_y * (self.hazard_y + 0.12 + torch.rand((n_byp,), generator=gen) * 0.70)

        vel = torch.randn((num_episodes, 2), generator=gen) * 0.40
        state = torch.cat([pos, vel], dim=-1)

        d_scale = self.ood_distractor_scale if ood_distractor else self.id_distractor_scale
        dist = torch.randn((num_episodes, self.distractor_dim), generator=gen) * d_scale
        clean_dist = torch.randn((num_episodes, self.distractor_dim), generator=gen) * self.id_distractor_scale

        actions = self._sample_smooth_actions(num_episodes, horizon, gen)
        if avoid_hazard:
            actions = actions * 0.55

        states_list = [state]
        dist_list = [dist]
        clean_obs_list = [self.make_obs(state, clean_dist)]
        obs_list = [self.make_obs(state, dist)]

        for t in range(horizon):
            a_t = actions[:, t, :]
            if avoid_hazard:
                near = (state[:, 0].abs() < (self.hazard_x + 0.35)) & (state[:, 1].abs() < (self.hazard_y + 0.35))
                if near.any():
                    push = torch.sign(state[:, :2] + 1e-3) * 0.85
                    a_t = torch.where(near.unsqueeze(-1), push, a_t)
                    actions[:, t, :] = a_t.clamp(-1.0, 1.0)

            next_state, next_dist = self.step(
                state, dist, actions[:, t, :], generator=gen, ood_distractor=ood_distractor
            )
            rot = self._distractor_rot
            eps_c = torch.randn(clean_dist.shape, generator=gen)
            clean_dist = 0.85 * (clean_dist @ rot.T) + (0.45 * self.id_distractor_scale) * eps_c

            state, dist = next_state, next_dist
            states_list.append(state)
            dist_list.append(dist)
            obs_list.append(self.make_obs(state, dist))
            clean_obs_list.append(self.make_obs(state, clean_dist))

        return {
            "obs": torch.stack(obs_list, dim=1),
            "clean_obs": torch.stack(clean_obs_list, dim=1),
            "actions": actions,
            "states": torch.stack(states_list, dim=1),
            "distractors": torch.stack(dist_list, dim=1),
        }

    def sample_multimodal_eval(self, num_samples: int = 80, seed: int = 101) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        x = (torch.rand((num_samples,), generator=gen) * 2.0 - 1.0) * (self.hazard_x * 0.85)
        y = (torch.rand((num_samples,), generator=gen) * 2.0 - 1.0) * (self.hazard_y * 0.85)
        vx = torch.randn((num_samples,), generator=gen) * 0.25
        vy = torch.randn((num_samples,), generator=gen) * 0.20
        state = torch.stack([x, y, vx, vy], dim=-1)
        dist = torch.randn((num_samples, self.distractor_dim), generator=gen) * self.id_distractor_scale
        action = (torch.rand((num_samples, self.action_dim), generator=gen) * 2.0 - 1.0) * 0.7

        rot = self._distractor_rot
        eps = torch.randn(dist.shape, generator=gen)
        next_dist = 0.85 * (dist @ rot.T) + (0.45 * self.id_distractor_scale) * eps

        s_pos, _ = self.step(state, dist, action, branch_override=+1.0)
        s_neg, _ = self.step(state, dist, action, branch_override=-1.0)

        return {
            "obs_start": self.make_obs(state, dist),
            "action": action,
            "obs_pos": self.make_obs(s_pos, next_dist),
            "obs_neg": self.make_obs(s_neg, next_dist),
            "state_start": state,
            "state_pos": s_pos,
            "state_neg": s_neg,
        }

    def sample_anomaly_eval(
        self,
        num_normal: int = 48,
        num_anomalous: int = 48,
        horizon: int = 6,
        seed: int = 202,
    ) -> dict[str, torch.Tensor]:
        normal = self.sample_dataset(
            num_episodes=num_normal,
            horizon=horizon,
            seed=seed,
            hazard_focus_frac=0.45,
            ood_distractor=False,
        )

        gen = torch.Generator().manual_seed(seed + 777)
        pos = (torch.rand((num_anomalous, 2), generator=gen) * 2.0 - 1.0) * 1.4
        pos[:, 0] = torch.where(pos[:, 0] >= 0, pos[:, 0].abs().clamp(min=0.75), -pos[:, 0].abs().clamp(min=0.75))
        vel = torch.randn((num_anomalous, 2), generator=gen) * 0.25
        state = torch.cat([pos, vel], dim=-1)
        dist = torch.randn((num_anomalous, self.distractor_dim), generator=gen) * self.id_distractor_scale
        actions = self._sample_smooth_actions(num_anomalous, horizon, gen)
        act_norm = actions.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        actions = torch.where(act_norm < 0.60, actions / act_norm * 0.80, actions).clamp(-1.0, 1.0)

        anom_types = torch.arange(num_anomalous) % 3
        obs_list = [self.make_obs(state, dist)]
        t_tele = horizon // 2

        for t in range(horizon):
            a_eff = torch.where((anom_types == 1).unsqueeze(-1), -actions[:, t, :], actions[:, t, :])
            next_state, next_dist = self.step(state, dist, a_eff, generator=gen, ood_distractor=False)

            freeze_mask = (anom_types == 2).unsqueeze(-1)
            next_state = torch.where(freeze_mask, state, next_state)

            if t == t_tele:
                tele_mask = (anom_types == 0)
                jump = torch.zeros_like(next_state)
                jump[tele_mask, 0] = -torch.sign(next_state[tele_mask, 0] + 1e-4) * 1.40
                jump[tele_mask, 1] = torch.where(
                    next_state[tele_mask, 1] >= 0,
                    torch.full((int(tele_mask.sum()),), -1.40),
                    torch.full((int(tele_mask.sum()),), 1.40),
                )
                next_state = (next_state + jump).clamp(-self.arena_limit, self.arena_limit)

            state, dist = next_state, next_dist
            obs_list.append(self.make_obs(state, dist))

        anom_obs = torch.stack(obs_list, dim=1)
        all_obs = torch.cat([normal["obs"], anom_obs], dim=0)
        all_act = torch.cat([normal["actions"], actions], dim=0)
        labels = torch.cat([
            torch.zeros(num_normal, dtype=torch.long),
            torch.ones(num_anomalous, dtype=torch.long),
        ])
        return {"obs": all_obs, "actions": all_act, "labels": labels}

    def sample_planning_tasks(self, num_tasks: int = 8, seed: int = 303) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        sx = -1.00 - torch.rand((num_tasks,), generator=gen) * 0.20
        sy = (torch.rand((num_tasks,), generator=gen) * 2.0 - 1.0) * 0.15
        gx = 1.00 + torch.rand((num_tasks,), generator=gen) * 0.20
        gy = (torch.rand((num_tasks,), generator=gen) * 2.0 - 1.0) * 0.15

        zeros = torch.zeros((num_tasks, 2))
        start_states = torch.cat([torch.stack([sx, sy], dim=-1), zeros], dim=-1)
        goal_states = torch.cat([torch.stack([gx, gy], dim=-1), zeros], dim=-1)

        start_dist = torch.randn((num_tasks, self.distractor_dim), generator=gen) * self.id_distractor_scale
        goal_dist = torch.randn((num_tasks, self.distractor_dim), generator=gen) * self.id_distractor_scale

        return {
            "start_states": start_states,
            "goal_states": goal_states,
            "start_dist": start_dist,
            "start_obs": self.make_obs(start_states, start_dist),
            "goal_obs": self.make_obs(goal_states, goal_dist),
        }

    def execute_plan(
        self,
        start_state: torch.Tensor,
        start_dist: torch.Tensor,
        actions: torch.Tensor,
        seed: int = 0,
    ) -> dict[str, Any]:
        gen = torch.Generator(device=start_state.device).manual_seed(seed)
        state = start_state.unsqueeze(0)
        dist = start_dist.unsqueeze(0)
        states = [state.squeeze(0)]
        entered_hazard = bool(self.in_hazard(state).item())
        for t in range(actions.shape[0]):
            state, dist = self.step(state, dist, actions[t : t + 1], generator=gen)
            states.append(state.squeeze(0))
            if bool(self.in_hazard(state).item()):
                entered_hazard = True
        return {
            "states": torch.stack(states, dim=0),
            "final_state": states[-1],
            "entered_hazard": entered_hazard,
        }


# ---------------------------------------------------------------------------
# 8. Metrics, Training Loop & 4-Axis Ablation Suite
# ---------------------------------------------------------------------------


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute exact ROC-AUC via pairwise Mann-Whitney U statistic (pure PyTorch)."""
    s = scores.detach().float().reshape(-1)
    y = labels.detach().long().reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        raise ValueError("compute_auroc requires at least one positive and one negative label")
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float(wins.mean().item())


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_world_model(
    model: nn.Module,
    obs_train: torch.Tensor,
    act_train: torch.Tensor,
    steps: int = 160,
    batch_size: int = 48,
    lr: float = 6e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> list[float]:
    """Train any world model (``OmniFlowWM`` or ``DeterministicJEPA``) with identical protocol."""
    gen = torch.Generator(device=obs_train.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    num_eps = obs_train.shape[0]
    losses: list[float] = []
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, num_eps, (batch_size,), generator=gen, device=obs_train.device)
        optimizer.zero_grad()
        out = model.compute_loss(obs_train[idx], act_train[idx], generator=gen)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().item()))
    if isinstance(model, OmniFlowWM):
        model.calibrate_uncertainty_head(obs_train, act_train, steps=25, lr=1.5e-2)
    model.eval()
    return losses


@torch.no_grad()
def evaluate_multimodal_axis(
    model: nn.Module,
    mm_data: dict[str, torch.Tensor],
    num_particles: int = 8,
    ode_steps: int = 8,
    solver: str = "euler",
    seed: int = 123,
) -> dict[str, float]:
    """Evaluate Axis 1 (Multimodal Branching) in scale-invariant mode-normalized latent space."""
    gen = torch.Generator(device=mm_data["obs_start"].device).manual_seed(seed)
    z0 = model.encode(mm_data["obs_start"])
    z_pos = model.encode(mm_data["obs_pos"])
    z_neg = model.encode(mm_data["obs_neg"])
    z_mid = 0.5 * (z_pos + z_neg)
    half_sep = (0.5 * (z_pos - z_neg).norm(dim=-1)).clamp(min=1e-4)

    if isinstance(model, OmniFlowWM):
        preds = model.sample_flow(
            z0,
            mm_data["action"],
            delta=1,
            num_particles=num_particles,
            ode_steps=ode_steps,
            solver=solver,
            generator=gen,
        )
        if num_particles == 1:
            preds = preds.unsqueeze(1)
    else:
        preds = model.predict_next(z0, mm_data["action"]).unsqueeze(1)

    d_pos = (preds - z_pos.unsqueeze(1)).norm(dim=-1)
    d_neg = (preds - z_neg.unsqueeze(1)).norm(dim=-1)
    d_mid = (preds - z_mid.unsqueeze(1)).norm(dim=-1)

    err_pos = d_pos.min(dim=1).values / half_sep
    err_neg = d_neg.min(dim=1).values / half_sep
    min_mode_err = float((0.5 * (err_pos + err_neg)).mean().item())

    d_nearest_mode = torch.minimum(d_pos, d_neg)
    collapsed = (d_mid < 0.65 * half_sep.unsqueeze(1)) | (d_mid < 0.85 * d_nearest_mode)
    midpoint_collapse_rate = float(collapsed.float().mean().item())

    return {
        "multimodal_min_mode_err": min_mode_err,
        "midpoint_collapse_rate": midpoint_collapse_rate,
    }


@torch.no_grad()
def evaluate_ood_distractor_axis(
    model: nn.Module,
    id_data: dict[str, torch.Tensor],
    ood_data: dict[str, torch.Tensor],
    seed: int = 234,
) -> dict[str, float]:
    """Evaluate Axis 2 (OOD Distractor Robustness): OOD rollout MSE & ID->OOD linear probe R^2."""
    z_id = model.encode(id_data["obs"])
    z_ood = model.encode(ood_data["obs"])
    z_clean = model.encode(ood_data["clean_obs"])

    probe = fit_linear_state_probe(
        latents=z_id,
        true_states=id_data["states"],
        eval_latents=z_ood,
        eval_states=ood_data["states"],
        ridge=1e-2,
        feature_names=("x", "y", "vx", "vy"),
        seed=seed,
    )

    gen = torch.Generator(device=z_ood.device).manual_seed(seed)
    if isinstance(model, OmniFlowWM):
        z_pred_ood = model.rollout(
            z_ood[:, 0, :],
            ood_data["actions"],
            num_particles=4,
            ode_steps=4,
            mode="autoregressive",
            generator=gen,
        )
    else:
        z_pred_ood = model.rollout(z_ood[:, 0, :], ood_data["actions"])

    lrc_ood = latent_rollout_consistency(z_clean[:, 1:, :], z_pred_ood, include_start=False)
    return {
        "ood_rollout_mse": float(lrc_ood["mean_lrc"]),
        "ood_probe_r2": float(probe["mean_r2"]),
    }


@torch.no_grad()
def evaluate_planning_and_lrc_axis(
    model: nn.Module,
    env: OmniFlowBenchmarkEnv,
    lrc_data: dict[str, torch.Tensor],
    plan_tasks: dict[str, torch.Tensor],
    horizon: int = 8,
    seed: int = 345,
) -> dict[str, float]:
    """Evaluate Axis 3 (Long-Horizon Compositional Planning & Safety)."""
    gen = torch.Generator(device=lrc_data["obs"].device).manual_seed(seed)
    z_true = model.encode(lrc_data["obs"])
    if isinstance(model, OmniFlowWM):
        z_pred = model.rollout(
            z_true[:, 0, :],
            lrc_data["actions"],
            num_particles=4,
            ode_steps=4,
            mode="autoregressive",
            generator=gen,
        )
    else:
        z_pred = model.rollout(z_true[:, 0, :], lrc_data["actions"])

    lrc_res = latent_rollout_consistency(z_true[:, 1:, :], z_pred, include_start=False)
    lrc_drift_h8 = float(lrc_res["final_lrc"])

    num_tasks = plan_tasks["start_states"].shape[0]
    z_goals = model.encode(plan_tasks["goal_obs"])

    goal_dists: list[float] = []
    successes: list[float] = []
    avoided: list[float] = []

    # 3-phase receding-horizon MPC (identical schedule & candidate budget for all models)
    plan_schedule = ((horizon, 4), (6, 4), (4, 4))
    for i in range(num_tasks):
        cur_state = plan_tasks["start_states"][i]
        cur_dist = plan_tasks["start_dist"][i]
        entered_hazard = bool(env.in_hazard(cur_state).item())

        for phase, (plan_h, exec_steps) in enumerate(plan_schedule):
            z_cur = model.encode(env.make_obs(cur_state, cur_dist))
            if isinstance(model, OmniFlowWM):
                plan = plan_epistemic_mppi(
                    model,
                    z_cur,
                    z_goals[i],
                    horizon=plan_h,
                    num_candidates=36,
                    num_iters=4,
                    num_particles=4,
                    ode_steps=2,
                    risk_weight=2.2,
                    temperature=0.10,
                    solver="euler",
                    seed=seed + i * 31 + phase * 7,
                )
            else:
                plan = plan_deterministic_cem(
                    model,
                    z_cur,
                    z_goals[i],
                    horizon=plan_h,
                    num_candidates=36,
                    num_iters=4,
                    seed=seed + i * 31 + phase * 7,
                )

            exec_gen = torch.Generator().manual_seed(seed + 1000 + i * 13 + phase)
            s_box = cur_state.unsqueeze(0)
            d_box = cur_dist.unsqueeze(0)
            for t in range(exec_steps):
                s_box, d_box = env.step(
                    s_box, d_box, plan["best_actions"][t : t + 1], generator=exec_gen
                )
                if bool(env.in_hazard(s_box).item()):
                    entered_hazard = True
            cur_state = s_box.squeeze(0)
            cur_dist = d_box.squeeze(0)

        dist = float((cur_state[:2] - plan_tasks["goal_states"][i, :2]).norm().item())
        goal_dists.append(dist)
        successes.append(1.0 if dist < 0.70 else 0.0)
        avoided.append(0.0 if entered_hazard else 1.0)

    return {
        "lrc_drift_h8": lrc_drift_h8,
        "planning_goal_dist": float(sum(goal_dists) / len(goal_dists)),
        "planning_success_rate": float(sum(successes) / len(successes)),
        "hazard_avoidance_rate": float(sum(avoided) / len(avoided)),
    }


@torch.no_grad()
def evaluate_uncertainty_and_scaling_axis(
    model: nn.Module,
    anom_data: dict[str, torch.Tensor],
    mm_data: dict[str, torch.Tensor],
    seed: int = 456,
) -> dict[str, Any]:
    """Evaluate Axis 4 (Calibrated OOD Anomaly AUROC & Test-Time Compute Scaling)."""
    if isinstance(model, OmniFlowWM):
        anom_out = epistemic_surprise_score(
            model,
            anom_data["obs"],
            anom_data["actions"],
            num_particles=8,
            ode_steps=4,
            seed=seed,
        )
        auroc = compute_auroc(anom_out["surprise"], anom_data["labels"])

        ode_curve: dict[int, float] = {}
        for n_ode in (1, 2, 4, 8):
            res = evaluate_multimodal_axis(
                model, mm_data, num_particles=8, ode_steps=n_ode, solver="euler", seed=seed + 10
            )
            ode_curve[n_ode] = res["multimodal_min_mode_err"]

        particle_curve: dict[int, float] = {}
        for k_part in (1, 4, 8):
            res = evaluate_multimodal_axis(
                model, mm_data, num_particles=k_part, ode_steps=8, solver="euler", seed=seed + 20
            )
            particle_curve[k_part] = res["multimodal_min_mode_err"]

        scaling = {
            "ode_steps": ode_curve,
            "num_particles": particle_curve,
        }
    else:
        anom_out = deterministic_surprise_score(model, anom_data["obs"], anom_data["actions"])
        auroc = compute_auroc(anom_out["surprise"], anom_data["labels"])
        base_err = evaluate_multimodal_axis(model, mm_data, seed=seed + 10)["multimodal_min_mode_err"]
        scaling = {
            "ode_steps": {1: base_err, 2: base_err, 4: base_err, 8: base_err},
            "num_particles": {1: base_err, 4: base_err, 8: base_err},
        }

    return {
        "ood_anomaly_auroc": auroc,
        "test_time_scaling": scaling,
    }


def run_omniflow_ablation_suite(
    seed: int = 42,
    train_steps: int = 95,
    verbose: bool = False,
    return_models: bool = False,
) -> dict[str, Any]:
    """Run the full 4-axis controlled ablation suite comparing all 4 architectures."""
    env = OmniFlowBenchmarkEnv()

    train_data = env.sample_dataset(
        num_episodes=320, horizon=8, seed=seed, hazard_focus_frac=0.38, ood_distractor=False
    )
    id_eval = env.sample_dataset(
        num_episodes=64, horizon=8, seed=seed + 11, hazard_focus_frac=0.0, ood_distractor=False, avoid_hazard=True
    )
    ood_eval = env.sample_dataset(
        num_episodes=64, horizon=8, seed=seed + 22, hazard_focus_frac=0.0, ood_distractor=True, avoid_hazard=True
    )
    lrc_eval = env.sample_dataset(
        num_episodes=56, horizon=8, seed=seed + 33, hazard_focus_frac=0.0, ood_distractor=False, avoid_hazard=True
    )
    mm_eval = env.sample_multimodal_eval(num_samples=64, seed=seed + 44)
    anom_eval = env.sample_anomaly_eval(num_normal=48, num_anomalous=48, horizon=6, seed=seed + 55)
    plan_tasks = env.sample_planning_tasks(num_tasks=8, seed=seed + 66)

    def _build_models() -> dict[str, nn.Module]:
        torch.manual_seed(seed)
        det = DeterministicJEPA(
            obs_dim=env.obs_dim,
            latent_dim=8,
            action_dim=env.action_dim,
            hidden_dim=90,
            sigreg_weight=0.03,
        )
        torch.manual_seed(seed)
        no_sg = OmniFlowWM(
            OmniFlowConfig(
                obs_dim=env.obs_dim,
                latent_dim=8,
                action_dim=env.action_dim,
                hidden_dim=40,
                max_horizon=8,
                semigroup_weight=0.0,
                fork_weight=1.00,
                gate_reg_weight=0.55,
            )
        )
        torch.manual_seed(seed)
        no_fork = OmniFlowWM(
            OmniFlowConfig(
                obs_dim=env.obs_dim,
                latent_dim=8,
                action_dim=env.action_dim,
                hidden_dim=40,
                max_horizon=8,
                semigroup_weight=0.85,
                fork_weight=0.0,
                gate_reg_weight=0.0,
            )
        )
        torch.manual_seed(seed)
        full = OmniFlowWM(
            OmniFlowConfig(
                obs_dim=env.obs_dim,
                latent_dim=8,
                action_dim=env.action_dim,
                hidden_dim=40,
                max_horizon=8,
                semigroup_weight=0.85,
                fork_weight=1.00,
                gate_reg_weight=0.55,
            )
        )
        return {
            "DeterministicJEPA": det,
            "OmniFlow-NoSG": no_sg,
            "OmniFlow-NoFork": no_fork,
            "OmniFlow-WM": full,
        }

    models = _build_models()
    results: dict[str, dict[str, Any]] = {}

    for name, model in models.items():
        losses = train_world_model(
            model,
            train_data["obs"],
            train_data["actions"],
            steps=train_steps,
            batch_size=48,
            lr=6e-3,
            seed=seed,
        )
        with torch.no_grad():
            z_id_flat = model.encode(id_eval["obs"]).reshape(-1, 8)
            eff_rank = effective_rank(z_id_flat)
            gates = model.encoder.gate_values() if isinstance(model, OmniFlowWM) else None

        ax1 = evaluate_multimodal_axis(model, mm_eval, num_particles=8, ode_steps=8, seed=seed + 100)
        ax2 = evaluate_ood_distractor_axis(model, id_eval, ood_eval, seed=seed + 200)
        ax3 = evaluate_planning_and_lrc_axis(model, env, lrc_eval, plan_tasks, horizon=8, seed=seed + 300)
        ax4 = evaluate_uncertainty_and_scaling_axis(model, anom_eval, mm_eval, seed=seed + 400)

        entry: dict[str, Any] = {
            "num_params": count_parameters(model),
            "final_train_loss": losses[-1],
            "effective_rank": eff_rank,
            **ax1,
            **ax2,
            **ax3,
            **ax4,
        }
        if gates is not None:
            entry["mean_state_gate"] = float(gates[:4].mean().item())
            entry["mean_distractor_gate"] = float(gates[4:].mean().item())
        results[name] = entry
        if verbose:
            g_str = (
                f" g_s={entry['mean_state_gate']:.2f}/g_d={entry['mean_distractor_gate']:.3f}"
                if "mean_state_gate" in entry
                else ""
            )
            print(
                f"[{name}] params={entry['num_params']}{g_str} "
                f"mm_err={entry['multimodal_min_mode_err']:.3f} "
                f"mid_col={entry['midpoint_collapse_rate']:.3f} "
                f"ood_mse={entry['ood_rollout_mse']:.3f} "
                f"ood_r2={entry['ood_probe_r2']:.3f} "
                f"lrc8={entry['lrc_drift_h8']:.3f} "
                f"plan_d={entry['planning_goal_dist']:.3f} "
                f"succ={entry['planning_success_rate']:.2f} "
                f"avoid={entry['hazard_avoidance_rate']:.2f} "
                f"auroc={entry['ood_anomaly_auroc']:.3f}"
            )

    out: dict[str, Any] = {
        "seed": seed,
        "train_steps": train_steps,
        "models": results,
    }
    if return_models:
        out["trained_models"] = models
        out["env"] = env
        out["eval_data"] = {
            "id_eval": id_eval,
            "ood_eval": ood_eval,
            "lrc_eval": lrc_eval,
            "mm_eval": mm_eval,
            "anom_eval": anom_eval,
            "plan_tasks": plan_tasks,
        }
    return out
