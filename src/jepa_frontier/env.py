"""Deterministic 2D Multi-Timescale Physics & Visual World Environment.

Provides a fast, zero-dependency, CPU-friendly continuous environment with:
  - Slow navigational state: agent position (x, y) in [-1, 1]^2 + velocity (vx, vy)
  - Fast nuisance/oscillator state: high-frequency phase angle theta (tests H-JEPA's
    ability to discard fast unpredictable detail at coarse timescales, arXiv:2610.06805)
  - Optional smooth 2D rendered 16x16 grayscale/2-channel observation frames so pixel-based
    world models (LeWM, arXiv:2603.19312) and faithful LRC diagnostics (arXiv:2610.37588)
    can train and evaluate directly on CPU in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class WorldConfig:
    dt: float = 0.15
    damping: float = 0.85
    max_action: float = 1.0
    arena_bound: float = 1.0
    fast_freq: float = 1.7
    fast_noise_std: float = 0.35
    image_size: int = 16


class MultiTimescalePointMassEnv:
    """Continuous 2D damped point-mass world with an independent fast nuisance oscillator.

    True physical state vector has 6 dimensions:
        [x, y, vx, vy, cos(theta), sin(theta)]
    where (x, y, vx, vy) evolve smoothly under 2D acceleration actions a in [-1, 1]^2
    and theta evolves rapidly with stochastic phase jitter.
    """

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.cfg = config or WorldConfig()
        coords = torch.linspace(-1.0, 1.0, self.cfg.image_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self._xx = xx  # (H, W)
        self._yy = yy  # (H, W)

    def reset_states(self, batch_size: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample random initial states of shape (B, 6)."""
        pos = (torch.rand((batch_size, 2), generator=generator) * 1.6) - 0.8
        vel = (torch.rand((batch_size, 2), generator=generator) * 0.4) - 0.2
        theta = torch.rand((batch_size, 1), generator=generator) * (2.0 * math.pi)
        return torch.cat([pos, vel, torch.cos(theta), torch.sin(theta)], dim=-1)

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Advance state (B, 6) by one step under action (B, 2)."""
        cfg = self.cfg
        a = torch.clamp(action, -cfg.max_action, cfg.max_action)
        pos = state[:, 0:2]
        vel = state[:, 2:4]
        cos_t = state[:, 4:5]
        sin_t = state[:, 5:6]

        new_vel = cfg.damping * vel + cfg.dt * a
        new_pos = pos + cfg.dt * new_vel

        # Soft bounce at arena walls
        hit_hi = new_pos > cfg.arena_bound
        hit_lo = new_pos < -cfg.arena_bound
        new_pos = torch.clamp(new_pos, -cfg.arena_bound, cfg.arena_bound)
        new_vel = torch.where(hit_hi | hit_lo, -0.5 * new_vel, new_vel)

        # Fast-timescale nuisance angle (unpredictable over coarse strides)
        theta = torch.atan2(sin_t, cos_t)
        noise = torch.randn(theta.shape, generator=generator, device=state.device, dtype=state.dtype)
        new_theta = theta + cfg.fast_freq + cfg.fast_noise_std * noise

        return torch.cat([new_pos, new_vel, torch.cos(new_theta), torch.sin(new_theta)], dim=-1)

    def render_pixels(self, state: torch.Tensor) -> torch.Tensor:
        """Render state (..., 6) to 2-channel visual frames (..., 2, H, W).

        Channel 0: Gaussian blob at agent position (x, y) (slow dynamics).
        Channel 1: Orbiting satellite indicator driven by fast nuisance angle theta.
        """
        orig_shape = state.shape[:-1]
        flat = state.reshape(-1, 6)
        xx = self._xx.to(device=state.device, dtype=state.dtype).unsqueeze(0)
        yy = self._yy.to(device=state.device, dtype=state.dtype).unsqueeze(0)

        x = flat[:, 0:1].unsqueeze(-1)
        y = flat[:, 1:2].unsqueeze(-1)
        ch0 = torch.exp(-((xx - x).pow(2) + (yy - y).pow(2)) / (2.0 * 0.18**2))

        sx = 0.6 * flat[:, 4:5].unsqueeze(-1)
        sy = 0.6 * flat[:, 5:6].unsqueeze(-1)
        ch1 = torch.exp(-((xx - sx).pow(2) + (yy - sy).pow(2)) / (2.0 * 0.14**2))

        img = torch.stack([ch0, ch1], dim=1)
        return img.reshape(*orig_shape, 2, self.cfg.image_size, self.cfg.image_size)

    def collect_trajectories(
        self,
        num_episodes: int,
        horizon: int,
        seed: int = 0,
        render: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Roll out smooth random action trajectories for offline world-model training.

        Returns:
            Dict containing ``states`` (E, T+1, 6), ``actions`` (E, T, 2),
            and optionally ``obs`` (E, T+1, 2, H, W).
        """
        gen = torch.Generator().manual_seed(seed)
        states = [self.reset_states(num_episodes, generator=gen)]
        actions = []
        # Smooth correlated exploration actions so trajectories traverse the arena
        a = (torch.rand((num_episodes, 2), generator=gen) * 2.0) - 1.0
        for _ in range(horizon):
            a = torch.clamp(
                0.7 * a + 0.5 * torch.randn((num_episodes, 2), generator=gen),
                -self.cfg.max_action,
                self.cfg.max_action,
            )
            actions.append(a)
            states.append(self.step(states[-1], a, generator=gen))

        states_t = torch.stack(states, dim=1)  # (E, T+1, 6)
        actions_t = torch.stack(actions, dim=1)  # (E, T, 2)
        out: dict[str, torch.Tensor] = {"states": states_t, "actions": actions_t}
        if render:
            out["obs"] = self.render_pixels(states_t)
        return out
