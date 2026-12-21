"""LeWorldModel (LeWM): End-to-End Pixel Joint-Embedding Predictive World Model.

Reference:
    Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun & Randall Balestriero (Mar 2026).
    "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels."
    arXiv:2603.19312.

LeWM trains a pixel encoder and an action-conditioned latent dynamics predictor
jointly end-to-end without EMA target encoders, stop-gradient heuristics, or
pixel reconstruction decoders, using strictly two loss terms:
    L = L_pred(z_hat, z) + sigreg_weight * mean_t SIGReg(z_t)
"""

from __future__ import annotations

from collections.abc import Callable
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg


class PixelEncoder(nn.Module):
    """Compact CNN mapping visual frames ``(..., C, H, W)`` to latent vectors ``(..., D)``.

    Preserves spatial coordinate structure via a 4x4 spatial feature map before
    linear projection so continuous object positions remain faithfully encoded
    without collapsing spatial layout.

    Args:
        in_channels: Number of input image channels (default ``2`` for 2-channel frames).
        latent_dim: Output latent embedding dimension ``D`` (default ``32``).
        base_channels: Channel width for the first convolutional stage.
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 32,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")

        self.in_channels = in_channels
        self.latent_dim = latent_dim
        mid_channels = base_channels + base_channels // 2  # 24 when base_channels=16

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, mid_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        flat_dim = mid_channels * 4 * 4
        hidden_fc = max(64, latent_dim * 2)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flat_dim, hidden_fc),
            nn.LayerNorm(hidden_fc),
            nn.GELU(),
            nn.Linear(hidden_fc, latent_dim),
        )
        # Initialize projection near unit variance so SIGReg and pred_loss align from step 0
        nn.init.orthogonal_(self.head[-1].weight, gain=2.0)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode ``(..., C, H, W)`` visual frames into ``(..., D)`` embeddings."""
        if obs.ndim < 3:
            raise ValueError(
                f"Expected frame tensor with shape (..., C, H, W), got {tuple(obs.shape)}"
            )
        if obs.shape[-3] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, got {obs.shape[-3]}"
            )
        leading_shape = obs.shape[:-3]
        flat_obs = obs.reshape(-1, *obs.shape[-3:])
        z = self.head(self.conv(flat_obs))
        return z.reshape(*leading_shape, self.latent_dim)


class LatentPredictor(nn.Module):
    """Action-conditioned residual MLP predicting next latent state ``z_{t+1}``.

    Computes ``z_{t+1} = z_t + f_theta(z_t, a_t)`` with separate latent and action
    input projections so low-dimensional continuous actions are not drowned out by
    high-dimensional latent vectors, and supports open-loop multi-step rollout.

    Args:
        latent_dim: Latent state dimension ``D``.
        action_dim: Action dimension ``A``.
        hidden_dim: Hidden layer width of the residual MLP.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or action_dim < 1 or hidden_dim < 1:
            raise ValueError("latent_dim, action_dim, and hidden_dim must be >= 1")
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.a_proj = nn.Linear(action_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Small residual delta init so early gradients focus directly on true transitions
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next latent ``z_{t+1}`` from ``z`` ``(..., D)`` and ``action`` ``(..., A)``."""
        if z.shape[:-1] != action.shape[:-1]:
            raise ValueError(
                f"Leading shapes of z {tuple(z.shape)} and action {tuple(action.shape)} must match"
            )
        h = self.z_proj(z) + self.a_proj(action)
        delta = self.mlp(h)
        return z + delta

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Run open-loop multi-step prediction starting from ``z0``.

        Args:
            z0: Initial latent state of shape ``(B, D)`` (or unbatched ``(D,)``).
            actions: Action sequence of shape ``(B, H, A)`` (or unbatched ``(H, A)``).

        Returns:
            Predicted future latents ``[z_hat_1, ..., z_hat_H]`` of shape ``(B, H, D)``
            (or ``(H, D)`` if unbatched inputs were supplied).
        """
        unbatched = z0.ndim == 1 and actions.ndim == 2
        if unbatched:
            z = z0.unsqueeze(0)
            act = actions.unsqueeze(0)
        elif z0.ndim == 2 and actions.ndim == 3:
            z = z0
            act = actions
        else:
            raise ValueError(
                f"Expected z0 (B, D) and actions (B, H, A), got {tuple(z0.shape)} and {tuple(actions.shape)}"
            )

        batch_size, horizon, _ = act.shape
        if z.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: z0 has {z.shape[0]}, actions has {batch_size}"
            )
        if horizon == 0:
            empty = z.new_empty((batch_size, 0, self.latent_dim))
            return empty.squeeze(0) if unbatched else empty

        preds: list[torch.Tensor] = []
        z_curr = z
        for t in range(horizon):
            z_curr = self.forward(z_curr, act[:, t])
            preds.append(z_curr)
        traj = torch.stack(preds, dim=1)  # (B, H, D)
        return traj.squeeze(0) if unbatched else traj


class LeWorldModel(nn.Module):
    """LeWorldModel combining ``PixelEncoder``, ``LatentPredictor``, and ``SIGReg``.

    Trained purely end-to-end with two loss terms:
        1. Latent prediction MSE ``pred_loss`` (no EMA, no stop-gradient, no pixel decoder).
        2. Per-timestep ``SIGReg`` anti-collapse regularization ``sigreg_loss``.

    Args:
        in_channels: Input image channels for default ``PixelEncoder``.
        latent_dim: Latent embedding dimension ``D``.
        action_dim: Continuous action dimension ``A``.
        predictor_hidden_dim: Hidden width for default ``LatentPredictor``.
        sigreg_weight: Weight on ``sigreg_loss`` in the total objective.
        num_slices: Number of random 1D projections for ``SIGReg``.
        num_knots: Quadrature knots for ``SIGReg`` Epps-Pulley test.
        t_max: Upper integration limit for ``SIGReg``.
        scale_by_n: Whether ``SIGReg`` scales the Epps-Pulley statistic by batch size ``N``.
        rollout_horizon: Number of open-loop prediction steps included in ``pred_loss`` (>= 1).
        encoder: Optional custom encoder module overriding ``PixelEncoder``.
        predictor: Optional custom predictor module overriding ``LatentPredictor``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 32,
        action_dim: int = 2,
        predictor_hidden_dim: int = 64,
        sigreg_weight: float = 0.1,
        num_slices: int = 256,
        num_knots: int = 17,
        t_max: float = 3.0,
        scale_by_n: bool = True,
        rollout_horizon: int = 3,
        encoder: nn.Module | None = None,
        predictor: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if sigreg_weight < 0.0:
            raise ValueError(f"sigreg_weight must be >= 0, got {sigreg_weight}")
        if rollout_horizon < 1:
            raise ValueError(f"rollout_horizon must be >= 1, got {rollout_horizon}")

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.sigreg_weight = float(sigreg_weight)
        self.rollout_horizon = int(rollout_horizon)

        self.encoder = (
            encoder
            if encoder is not None
            else PixelEncoder(in_channels=in_channels, latent_dim=latent_dim)
        )
        self.predictor = (
            predictor
            if predictor is not None
            else LatentPredictor(
                latent_dim=latent_dim,
                action_dim=action_dim,
                hidden_dim=predictor_hidden_dim,
            )
        )
        self.sigreg = SIGReg(
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
            scale_by_n=scale_by_n,
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into latent space."""
        return self.encoder(obs)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out predicted latent states from initial latent ``z0`` under ``actions``."""
        return self.predictor.rollout(z0, actions)

    def compute_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rollout_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the two-term LeWM loss end-to-end without EMA or pixel decoding.

        Args:
            obs: Observation sequence tensor of shape ``(B, T+1, C, H, W)``.
            actions: Action sequence tensor of shape ``(B, T, A)``.
            rollout_steps: Optional override for multi-step open-loop prediction horizon
                (defaults to ``self.rollout_horizon``).
            generator: Optional PRNG generator for deterministic ``SIGReg`` slices.

        Returns:
            Dictionary with keys ``loss``, ``pred_loss``, ``sigreg_loss``, and ``embeddings``.
        """
        if obs.ndim < 3 or actions.ndim != 3:
            raise ValueError(
                f"Expected obs (B, T+1, ...) and actions (B, T, A), "
                f"got {tuple(obs.shape)} and {tuple(actions.shape)}"
            )
        batch_size, num_frames = obs.shape[0], obs.shape[1]
        num_steps = actions.shape[1]
        if actions.shape[0] != batch_size or num_frames != num_steps + 1:
            raise ValueError(
                f"Shape mismatch: obs has (B={batch_size}, T+1={num_frames}) "
                f"while actions has (B={actions.shape[0]}, T={num_steps})"
            )

        # End-to-end latent embeddings for all timesteps (no stop-grad / no EMA)
        z = self.encode(obs)  # (B, T+1, D)

        # 1. Next-embedding / multi-step open-loop MSE prediction loss in latent space
        k_steps = self.rollout_horizon if rollout_steps is None else int(rollout_steps)
        if k_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {k_steps}")
        k_max = min(k_steps, num_steps)

        pred_losses: list[torch.Tensor] = []
        z_curr = z[:, :num_steps]  # (B, T, D)
        for k in range(k_max):
            a_k = actions[:, k:]  # (B, T-k, A)
            z_curr = self.predictor(z_curr[:, : num_steps - k], a_k)  # (B, T-k, D)
            target = z[:, k + 1 :]  # (B, T-k, D)
            pred_losses.append(F.mse_loss(z_curr, target))
        pred_loss = torch.stack(pred_losses).mean()

        # 2. SIGReg averaged across every timestep's batch embeddings
        sigreg_terms = [
            self.sigreg(z[:, t], generator=generator) for t in range(num_frames)
        ]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        total_loss = pred_loss + self.sigreg_weight * sigreg_loss
        return {
            "loss": total_loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "embeddings": z,
        }

    @torch.no_grad()
    def plan_cem(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        horizon: int,
        num_samples: int = 64,
        num_iters: int = 6,
        num_elites: int = 12,
        action_bound: float = 1.0,
        cost_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Plan an action sequence in latent space using the Cross-Entropy Method (CEM).

        Args:
            z_start: Start latent state of shape ``(D,)`` or ``(B, D)``.
            z_goal: Goal latent state of shape ``(D,)`` or ``(B, D)``.
            horizon: Planning horizon ``H >= 1``.
            num_samples: Number of candidate action sequences sampled per CEM iteration.
            num_iters: Number of CEM refinement iterations.
            num_elites: Number of lowest-cost elite trajectories used to refit the Gaussian.
            action_bound: Symmetric box constraint ``[-action_bound, action_bound]``.
            cost_fn: Optional custom terminal cost function ``cost_fn(z_pred_final, z_goal)``
                taking two ``(N, D)`` tensors and returning per-sample costs ``(N,)`` or ``(N, 1)``.
                Defaults to Euclidean L2 distance ``||z_pred_final - z_goal||_2``.
            generator: Optional PRNG generator for reproducible sampling.

        Returns:
            Dictionary with:
                - ``actions``: Best planned action sequence, shape ``(H, A)`` or ``(B, H, A)``.
                - ``predicted_latents``: Open-loop latent rollout for ``actions``,
                  shape ``(H, D)`` or ``(B, H, D)``.
                - ``cost``: Best achieved terminal cost, scalar or shape ``(B,)``.
                - ``mean_actions``: Final CEM distribution mean, shape ``(H, A)`` or ``(B, H, A)``.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if num_samples < 1 or num_iters < 1 or num_elites < 1:
            raise ValueError("num_samples, num_iters, and num_elites must be >= 1")
        if z_start.shape != z_goal.shape:
            raise ValueError(
                f"z_start shape {tuple(z_start.shape)} and z_goal shape {tuple(z_goal.shape)} must match"
            )

        unbatched = z_start.ndim == 1
        if unbatched:
            z0_b = z_start.unsqueeze(0)
            zg_b = z_goal.unsqueeze(0)
        elif z_start.ndim == 2:
            z0_b = z_start
            zg_b = z_goal
        else:
            raise ValueError(
                f"Expected z_start of shape (D,) or (B, D), got {tuple(z_start.shape)}"
            )

        batch_size, dim = z0_b.shape
        device, dtype = z0_b.device, z0_b.dtype
        k_elites = min(num_elites, num_samples)

        eval_cost = (
            cost_fn
            if cost_fn is not None
            else (lambda z_pred, z_tgt: torch.norm(z_pred - z_tgt, p=2, dim=-1))
        )

        mean = torch.zeros((batch_size, horizon, self.action_dim), device=device, dtype=dtype)
        std = torch.full(
            (batch_size, horizon, self.action_dim),
            float(action_bound),
            device=device,
            dtype=dtype,
        )
        min_std = 0.05 * float(action_bound)

        z0_rep = z0_b.unsqueeze(1).expand(batch_size, num_samples, dim).reshape(
            batch_size * num_samples, dim
        )
        zg_rep = zg_b.unsqueeze(1).expand(batch_size, num_samples, dim).reshape(
            batch_size * num_samples, dim
        )

        best_cost = torch.full((batch_size,), float("inf"), device=device, dtype=dtype)
        best_actions = mean.clone()

        for _ in range(num_iters):
            noise = torch.randn(
                (batch_size, num_samples, horizon, self.action_dim),
                device=device,
                dtype=dtype,
                generator=generator,
            )
            candidates = torch.clamp(
                mean.unsqueeze(1) + std.unsqueeze(1) * noise,
                -action_bound,
                action_bound,
            )  # (B, K, H, A)

            act_flat = candidates.reshape(batch_size * num_samples, horizon, self.action_dim)
            z_traj = self.predictor.rollout(z0_rep, act_flat)  # (B*K, H, D)
            z_final = z_traj[:, -1, :]  # (B*K, D)

            costs = eval_cost(z_final, zg_rep).reshape(batch_size, num_samples)  # (B, K)

            iter_min_cost, iter_min_idx = costs.min(dim=1)  # (B,)
            improved = iter_min_cost < best_cost
            if improved.any():
                idx_gather = iter_min_idx.view(batch_size, 1, 1, 1).expand(
                    batch_size, 1, horizon, self.action_dim
                )
                iter_best_act = torch.gather(candidates, dim=1, index=idx_gather).squeeze(1)
                best_actions = torch.where(
                    improved.view(batch_size, 1, 1), iter_best_act, best_actions
                )
                best_cost = torch.where(improved, iter_min_cost, best_cost)

            _, elite_idx = torch.topk(costs, k=k_elites, dim=1, largest=False)  # (B, E)
            elite_gather = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(
                batch_size, k_elites, horizon, self.action_dim
            )
            elites = torch.gather(candidates, dim=1, index=elite_gather)  # (B, E, H, A)

            new_mean = elites.mean(dim=1)
            new_std = elites.std(dim=1, unbiased=False).clamp(min=min_std)
            mean = 0.15 * mean + 0.85 * new_mean
            std = new_std

        # Also evaluate the final refined mean action sequence
        mean_clamped = torch.clamp(mean, -action_bound, action_bound)
        mean_traj = self.predictor.rollout(z0_b, mean_clamped)
        mean_cost = eval_cost(mean_traj[:, -1, :], zg_b).reshape(batch_size)
        use_mean = mean_cost < best_cost
        if use_mean.any():
            best_actions = torch.where(
                use_mean.view(batch_size, 1, 1), mean_clamped, best_actions
            )
            best_cost = torch.where(use_mean, mean_cost, best_cost)

        best_traj = self.predictor.rollout(z0_b, best_actions)

        if unbatched:
            return {
                "actions": best_actions.squeeze(0),
                "predicted_latents": best_traj.squeeze(0),
                "cost": best_cost.squeeze(0),
                "mean_actions": mean_clamped.squeeze(0),
            }
        return {
            "actions": best_actions,
            "predicted_latents": best_traj,
            "cost": best_cost,
            "mean_actions": mean_clamped,
        }


def train_lewm(
    model: LeWorldModel,
    obs: torch.Tensor,
    actions: torch.Tensor,
    steps: int = 120,
    lr: float = 3e-3,
    batch_size: int = 32,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train a ``LeWorldModel`` on offline pixel trajectories.

    Args:
        model: ``LeWorldModel`` instance to optimize in-place.
        obs: Offline observation trajectories of shape ``(E, T+1, C, H, W)``.
        actions: Offline action trajectories of shape ``(E, T, A)``.
        steps: Number of gradient updates.
        lr: AdamW learning rate.
        batch_size: Number of unique episodes sampled per update (capped at ``E``).
        weight_decay: AdamW weight decay.
        grad_clip: Max gradient L2 norm (disabled if ``<= 0``).
        seed: PRNG seed for deterministic minibatch and SIGReg slice sampling.

    Returns:
        Dictionary of per-step scalar histories: ``loss``, ``pred_loss``, and ``sigreg_loss``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    num_episodes = obs.shape[0]
    eff_batch = min(batch_size, num_episodes)
    if eff_batch < 2:
        raise ValueError(f"Need at least 2 episodes for SIGReg batch statistics, got {eff_batch}")

    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "loss": [],
        "pred_loss": [],
        "sigreg_loss": [],
    }

    model.train()
    for _ in range(steps):
        idx = torch.randperm(num_episodes, generator=gen)[:eff_batch]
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
        history["pred_loss"].append(float(out["pred_loss"].item()))
        history["sigreg_loss"].append(float(out["sigreg_loss"].item()))

    return history
