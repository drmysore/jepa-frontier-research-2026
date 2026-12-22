"""LRC-JEPA: Disentangling Dynamics and Residual Context for Efficient World Models.

Reference:
    Luzhe Huang (Sep 28, 2026).
    "LRC-JEPA: Disentangling Dynamics and Residual Context for Efficient World Models."
    arXiv:2609.34375.

LRC-JEPA separates world-model representations from a shared visual stem into two
routed latent pathways:
  1. Dynamic predictive latent ``z_t`` (shape ``(..., latent_dim)``):
     Regularized with SIGReg, rolled forward by an action-conditioned residual
     ``LatentPredictor``, and used ALONE for fast CEM planning (``plan_cem_z_only``).
  2. Temporally persistent residual context ``u_t`` (shape ``(..., num_queries, context_dim)``):
     Extracted via a learned-query cross-attention bottleneck
     (``ResidualContextExtractor``), regularized for intra-trajectory stability
     (``context_stability_loss = mean_t ||u_t - mean_t(u)||^2``), and NEVER passed
     to the dynamics predictor or planner.

A differentiable ``CrossAttentionResidualDecoder`` ``D_psi(z_t, u_t)`` attends to
``u_t`` for persistent static/background appearance while adding a non-detached
residual connection from ``z_t``. Per Theorem 2, residual-connected reconstruction
rewards complementary dynamic content in ``z_t`` while ``u_t`` absorbs persistent
background nuisance.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import LatentPredictor
from jepa_frontier.sigreg import SIGReg


def _linear_pad2d(x: torch.Tensor) -> torch.Tensor:
    """Pad a 2D feature map ``(..., H, W)`` by 1 pixel on each side via linear extrapolation.

    Unlike zero or replicate padding, linear border extrapolation introduces zero
    artificial boundary edges on constant illumination offsets and linear spatial
    illumination gradients.
    """
    if x.shape[-1] < 2 or x.shape[-2] < 2:
        return F.pad(x, (1, 1, 1, 1), mode="replicate")
    left = 2.0 * x[..., :, :1] - x[..., :, 1:2]
    right = 2.0 * x[..., :, -1:] - x[..., :, -2:-1]
    x = torch.cat([left, x, right], dim=-1)
    top = 2.0 * x[..., :1, :] - x[..., 1:2, :]
    bottom = 2.0 * x[..., -1:, :] - x[..., -2:-1, :]
    return torch.cat([top, x, bottom], dim=-2)


def _token_coords_2d(num_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build normalized 2D coordinates ``(num_tokens, 2)`` for square or 1D token grids."""
    side = int(math.isqrt(num_tokens))
    if side * side == num_tokens and side >= 2:
        grid = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    if num_tokens == 1:
        return torch.zeros((1, 2), device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, num_tokens, device=device, dtype=dtype)
    ys = torch.zeros_like(xs)
    return torch.stack([xs, ys], dim=-1)


class VisualStem(nn.Module):
    """Lightweight shared visual stem mapping frames ``(..., C, H, W)`` to spatial tokens ``(..., HW, feature_dim)``.

    Args:
        in_channels: Number of input image channels (default ``2``).
        feature_dim: Output spatial token channel dimension ``C`` (default ``16``).
        grid_size: Output spatial token grid resolution ``G`` producing ``HW = G * G`` tokens (default ``8``).
    """

    def __init__(
        self,
        in_channels: int = 2,
        feature_dim: int = 16,
        grid_size: int = 8,
    ) -> None:
        super().__init__()
        if in_channels < 1 or feature_dim < 1 or grid_size < 1:
            raise ValueError("in_channels, feature_dim, and grid_size must be >= 1")
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size

        self.conv = nn.Conv2d(in_channels, feature_dim, kernel_size=3, stride=2, padding=0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract spatial tokens ``(..., HW, feature_dim)`` from frames ``(..., C, H, W)``."""
        if obs.ndim < 3:
            raise ValueError(
                f"Expected frame tensor with shape (..., C, H, W), got {tuple(obs.shape)}"
            )
        if obs.shape[-3] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {obs.shape[-3]}")
        leading_shape = obs.shape[:-3]
        flat_obs = obs.reshape(-1, *obs.shape[-3:])
        feat_map = self.conv(_linear_pad2d(flat_obs))
        if feat_map.shape[-2] != self.grid_size or feat_map.shape[-1] != self.grid_size:
            feat_map = F.adaptive_avg_pool2d(feat_map, (self.grid_size, self.grid_size))
        tokens = feat_map.flatten(2).transpose(1, 2)  # (N, G*G, C)
        return tokens.reshape(*leading_shape, self.num_tokens, self.feature_dim)


class ResidualContextExtractor(nn.Module):
    """Learned-query cross-attention bottleneck for temporally persistent residual context ``u_t``.

    Attends from ``num_queries`` learned query vectors to spatial feature tokens
    ``(..., HW, feature_dim)`` (or channel-first feature maps ``(..., feature_dim, H, W)``)
    to extract compact context embeddings ``u_t`` of shape ``(..., num_queries, context_dim)``.

    Args:
        feature_dim: Channel dimension ``C`` of input spatial feature tokens.
        context_dim: Output dimension of each residual-context query token.
        num_queries: Number of learned bottleneck queries ``Q`` (default ``4``).
        n_heads: Number of cross-attention heads (default ``2``; must divide ``context_dim``).
    """

    def __init__(
        self,
        feature_dim: int,
        context_dim: int,
        num_queries: int = 4,
        n_heads: int = 2,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or context_dim < 1 or num_queries < 1 or n_heads < 1:
            raise ValueError("feature_dim, context_dim, num_queries, and n_heads must be >= 1")
        if context_dim % n_heads != 0:
            raise ValueError(
                f"context_dim ({context_dim}) must be divisible by n_heads ({n_heads})"
            )

        self.feature_dim = feature_dim
        self.context_dim = context_dim
        self.num_queries = num_queries
        self.n_heads = n_heads
        self.head_dim = context_dim // n_heads

        # Well-separated initial queries + spatial key coordinates enable fast spatial specialization
        self.queries = nn.Parameter(torch.randn(1, num_queries, context_dim) * 0.5)
        self.pos_k = nn.Linear(2, context_dim)
        self.q_proj = nn.Linear(context_dim, context_dim)
        self.k_proj = nn.Linear(feature_dim, context_dim)
        self.v_proj = nn.Linear(feature_dim, context_dim)
        self.out_proj = nn.Linear(context_dim, context_dim)

    def forward(self, spatial_features: torch.Tensor) -> torch.Tensor:
        """Extract residual context ``(..., num_queries, context_dim)`` from spatial features.

        Supports either spatial token sequences ``(..., HW, feature_dim)`` or
        channel-first spatial maps ``(..., feature_dim, H, W)``.
        """
        if spatial_features.ndim < 2:
            raise ValueError(
                f"Expected spatial features with >= 2 dims, got {tuple(spatial_features.shape)}"
            )

        if spatial_features.shape[-1] == self.feature_dim:
            leading_shape = spatial_features.shape[:-2]
            num_tokens = spatial_features.shape[-2]
            x_flat = spatial_features.reshape(-1, num_tokens, self.feature_dim)
        elif spatial_features.ndim >= 3 and spatial_features.shape[-3] == self.feature_dim:
            leading_shape = spatial_features.shape[:-3]
            h_dim, w_dim = spatial_features.shape[-2], spatial_features.shape[-1]
            num_tokens = h_dim * w_dim
            x_flat = (
                spatial_features.reshape(-1, self.feature_dim, num_tokens)
                .transpose(1, 2)
                .contiguous()
            )
        else:
            raise ValueError(
                f"Expected last dim {self.feature_dim} (tokens) or channel dim -3 == {self.feature_dim} "
                f"(feature map), got shape {tuple(spatial_features.shape)}"
            )

        batch_flat = x_flat.shape[0]
        coords = _token_coords_2d(num_tokens, device=x_flat.device, dtype=x_flat.dtype)
        pos_bias = self.pos_k(coords).unsqueeze(0)  # (1, HW, D_u)

        q_base = self.queries.expand(batch_flat, -1, -1)  # (N, Q, D_u)
        q = (
            self.q_proj(q_base)
            .reshape(batch_flat, self.num_queries, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            (self.k_proj(x_flat) + pos_bias)
            .reshape(batch_flat, num_tokens, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x_flat)
            .reshape(batch_flat, num_tokens, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(
            batch_flat, self.num_queries, self.context_dim
        )
        u = q_base + self.out_proj(attn_out)
        return u.reshape(*leading_shape, self.num_queries, self.context_dim)


class CrossAttentionResidualDecoder(nn.Module):
    """Differentiable reconstruction decoder ``D_psi(z_t, u_t)`` with residual dynamic path.

    Learned spatial background queries cross-attend to residual context ``u_t`` to
    synthesize persistent static/background appearance, while a differentiable
    (non-detached) residual branch from dynamic latent ``z_t`` predicts complementary
    localized dynamic structure (Theorem 2 of LRC-JEPA):
        ``D_psi(z_t, u_t) = D_ctx(u_t) + D_dyn(z_t)``.

    Args:
        latent_dim: Dynamic latent dimension ``D_z``.
        context_dim: Residual context token dimension ``D_u``.
        out_channels: Reconstructed image channels (default ``2``).
        image_size: Output spatial height and width (default ``16``).
        n_heads: Cross-attention heads (defaults to ``2`` if it divides ``context_dim``, else ``1``).
    """

    def __init__(
        self,
        latent_dim: int,
        context_dim: int,
        out_channels: int = 2,
        image_size: int = 16,
        n_heads: int | None = None,
    ) -> None:
        super().__init__()
        if latent_dim < 1 or context_dim < 1 or out_channels < 1 or image_size < 1:
            raise ValueError("latent_dim, context_dim, out_channels, and image_size must be >= 1")
        if n_heads is None:
            n_heads = 2 if context_dim % 2 == 0 else 1
        if n_heads < 1 or context_dim % n_heads != 0:
            raise ValueError(
                f"context_dim ({context_dim}) must be divisible by n_heads ({n_heads})"
            )

        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.out_channels = out_channels
        self.image_size = image_size
        self.n_heads = n_heads
        self.head_dim = context_dim // n_heads

        # Context cross-attention branch: 2x2 spatial anchor queries -> smooth ambient background
        self.bg_grid_size = 2
        self.num_bg_queries = self.bg_grid_size * self.bg_grid_size
        self.bg_queries = nn.Parameter(
            torch.randn(1, self.num_bg_queries, context_dim) * 0.5
        )
        self.q_proj = nn.Linear(context_dim, context_dim)
        self.k_proj = nn.Linear(context_dim, context_dim)
        self.v_proj = nn.Linear(context_dim, context_dim)
        self.out_proj = nn.Linear(context_dim, context_dim)
        self.bg_head = nn.Linear(context_dim, out_channels)

        # Differentiable residual dynamic branch from z_t (NEVER detached, Theorem 2)
        dyn_hidden = max(48, latent_dim * 3)
        self.dyn_channels = 12
        self.z_residual = nn.Sequential(
            nn.Linear(latent_dim, dyn_hidden),
            nn.GELU(),
            nn.Linear(dyn_hidden, self.dyn_channels * 4 * 4),
        )
        self.z_upsample = nn.Sequential(
            nn.ConvTranspose2d(self.dyn_channels, self.dyn_channels, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(self.dyn_channels, out_channels, kernel_size=4, stride=2, padding=1),
        )

    def decode_components(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(context_background, dynamic_residual)`` tensors before residual addition."""
        if z.ndim < 1 or u.ndim < 2:
            raise ValueError(
                f"Expected z (..., D_z) and u (..., Q, D_u), got {tuple(z.shape)} and {tuple(u.shape)}"
            )
        if z.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected z last dim {self.latent_dim}, got {z.shape[-1]}")
        if u.shape[-1] != self.context_dim:
            raise ValueError(f"Expected u last dim {self.context_dim}, got {u.shape[-1]}")
        if z.shape[:-1] != u.shape[:-2]:
            raise ValueError(
                f"Leading shapes of z {tuple(z.shape[:-1])} and u {tuple(u.shape[:-2])} must match"
            )

        leading_shape = z.shape[:-1]
        num_queries = u.shape[-2]
        z_flat = z.reshape(-1, self.latent_dim)
        u_flat = u.reshape(-1, num_queries, self.context_dim)
        batch_flat = z_flat.shape[0]

        # 1. Cross-attention to u_t for static/background appearance
        q_base = self.bg_queries.expand(batch_flat, -1, -1)
        q = (
            self.q_proj(q_base)
            .reshape(batch_flat, self.num_bg_queries, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(u_flat)
            .reshape(batch_flat, num_queries, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(u_flat)
            .reshape(batch_flat, num_queries, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(
            batch_flat, self.num_bg_queries, self.context_dim
        )
        h_ctx = q_base + self.out_proj(attn_out)
        bg_low = (
            self.bg_head(h_ctx)
            .transpose(1, 2)
            .reshape(batch_flat, self.out_channels, self.bg_grid_size, self.bg_grid_size)
        )
        bg_img = F.interpolate(
            bg_low,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=True,
        )

        # 2. Differentiable residual dynamic reconstruction from z_t
        dyn_grid = self.z_residual(z_flat).reshape(batch_flat, self.dyn_channels, 4, 4)
        dyn_img = self.z_upsample(dyn_grid)
        if dyn_img.shape[-2] != self.image_size or dyn_img.shape[-1] != self.image_size:
            dyn_img = F.interpolate(
                dyn_img,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )

        out_shape = (*leading_shape, self.out_channels, self.image_size, self.image_size)
        return bg_img.reshape(out_shape), dyn_img.reshape(out_shape)

    def forward(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Reconstruct frames ``(..., out_channels, image_size, image_size)`` from ``(z, u)``."""
        bg_img, dyn_img = self.decode_components(z, u)
        return bg_img + dyn_img


class LRCJEPA(nn.Module):
    """LRC-JEPA World Model disentangling dynamic latents ``z_t`` and residual context ``u_t``.

    Architecture:
      - Shared lightweight ``VisualStem`` producing spatial tokens ``(..., HW, feature_dim)``.
      - Dynamic branch ``z_t``: local spatial-contrast routing from shared tokens into
        ``(..., latent_dim)``, regularized by ``SIGReg``, predicted forward by action-conditioned
        residual ``LatentPredictor``, and used ALONE for fast latent CEM planning
        (``plan_cem_z_only``).
      - Residual context branch ``u_t``: extracted by ``ResidualContextExtractor`` from the
        shared spatial tokens into ``(..., num_queries, context_dim)``, regularized for
        intra-trajectory temporal stability (``context_stability_loss``), and strictly isolated
        from dynamics prediction and planning.
      - Differentiable ``CrossAttentionResidualDecoder`` ``D_psi(z_t, u_t)`` with a
        non-detached residual connection from ``z_t`` (Theorem 2).

    Args:
        in_channels: Input image channels (default ``2``).
        image_size: Spatial image resolution ``H = W`` (default ``16``).
        feature_dim: Channel dimension ``C`` of shared stem spatial tokens (default ``16``).
        latent_dim: Dynamic predictive latent dimension ``D_z`` (default ``16``).
        context_dim: Residual context token dimension ``D_u`` (default ``16``).
        num_queries: Learned residual-context bottleneck queries ``Q`` (default ``4``).
        context_heads: Cross-attention heads in ``ResidualContextExtractor`` (default ``2``).
        action_dim: Continuous action dimension ``A`` (default ``2``).
        predictor_hidden_dim: Hidden width of ``LatentPredictor`` (default ``64``).
        grid_size: Spatial token grid resolution ``G`` (default ``8`` -> 64 tokens).
        sigreg_weight: Weight on ``SIGReg`` anti-collapse regularization for ``z_t``.
        recon_weight: Weight on residual-connected pixel reconstruction MSE ``recon_loss``.
        context_stability_weight: Weight on intra-trajectory stability loss for ``u_t``.
        num_slices: Number of random 1D projections for ``SIGReg``.
        num_knots: Quadrature knots for ``SIGReg``.
        t_max: Upper integration limit for ``SIGReg``.
        scale_by_n: Whether ``SIGReg`` scales the Epps-Pulley statistic by sample count.
        rollout_horizon: Multi-step open-loop prediction horizon ``K >= 1`` in ``pred_loss``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        image_size: int = 16,
        feature_dim: int = 12,
        latent_dim: int = 16,
        context_dim: int = 12,
        num_queries: int = 4,
        context_heads: int = 2,
        action_dim: int = 2,
        predictor_hidden_dim: int = 64,
        grid_size: int = 8,
        sigreg_weight: float = 0.1,
        recon_weight: float = 2.0,
        context_stability_weight: float = 1.0,
        num_slices: int = 48,
        num_knots: int = 17,
        t_max: float = 3.0,
        scale_by_n: bool = True,
        rollout_horizon: int = 3,
    ) -> None:
        super().__init__()
        if sigreg_weight < 0.0 or recon_weight < 0.0 or context_stability_weight < 0.0:
            raise ValueError("Loss weights must be >= 0")
        if rollout_horizon < 1:
            raise ValueError(f"rollout_horizon must be >= 1, got {rollout_horizon}")

        self.in_channels = in_channels
        self.image_size = image_size
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.num_queries = num_queries
        self.action_dim = action_dim
        self.grid_size = grid_size
        self.sigreg_weight = float(sigreg_weight)
        self.recon_weight = float(recon_weight)
        self.context_stability_weight = float(context_stability_weight)
        self.rollout_horizon = int(rollout_horizon)

        # Shared lightweight visual stem producing spatial tokens (..., HW, feature_dim)
        self.stem = VisualStem(
            in_channels=in_channels,
            feature_dim=feature_dim,
            grid_size=grid_size,
        )

        # Routed Branch 1: Dynamic predictive latent z_t
        # Opponent-channel rectified (CReLU) center-surround contrast suppresses smooth
        # static lighting/gradients while preserving both positive and negative peak channels.
        mid_channels = max(24, feature_dim * 2)
        self.z_conv = nn.Sequential(
            nn.Conv2d(2 * feature_dim, mid_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        z_hidden = max(64, latent_dim * 2)
        self.z_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(mid_channels * 4 * 4, z_hidden),
            nn.LayerNorm(z_hidden),
            nn.GELU(),
            nn.Linear(z_hidden, latent_dim),
        )
        nn.init.orthogonal_(self.z_head[-1].weight, gain=2.0)
        nn.init.zeros_(self.z_head[-1].bias)

        self.predictor = LatentPredictor(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=predictor_hidden_dim,
        )
        self.sigreg = SIGReg(
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
            scale_by_n=scale_by_n,
        )

        # Routed Branch 2: Temporally persistent residual context u_t
        self.context_extractor = ResidualContextExtractor(
            feature_dim=feature_dim,
            context_dim=context_dim,
            num_queries=num_queries,
            n_heads=context_heads,
        )

        # Differentiable reconstruction decoder D_psi(z_t, u_t)
        self.decoder = CrossAttentionResidualDecoder(
            latent_dim=latent_dim,
            context_dim=context_dim,
            out_channels=in_channels,
            image_size=image_size,
            n_heads=context_heads,
        )

    def _tokens_to_z(self, tokens: torch.Tensor) -> torch.Tensor:
        """Route shared spatial tokens ``(..., HW, C)`` into dynamic latent ``(..., D_z)``."""
        leading_shape = tokens.shape[:-2]
        batch_flat = tokens.reshape(-1, tokens.shape[-2], self.feature_dim).shape[0]
        feat_map = (
            tokens.reshape(batch_flat, self.grid_size, self.grid_size, self.feature_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        # Local center-surround spatial contrast suppresses smooth static lighting/gradients
        # while preserving localized moving object structure at full spatial resolution.
        if self.grid_size >= 5:
            pad_map = _linear_pad2d(_linear_pad2d(feat_map))
            local_contrast = feat_map - F.avg_pool2d(pad_map, kernel_size=5, stride=1)
        else:
            pad_map = _linear_pad2d(feat_map)
            local_contrast = feat_map - F.avg_pool2d(pad_map, kernel_size=3, stride=1)
        opponent_features = torch.cat(
            [F.relu(local_contrast), F.relu(-local_contrast)], dim=1
        )
        z = self.z_head(self.z_conv(opponent_features))
        return z.reshape(*leading_shape, self.latent_dim)

    def extract_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """Run shared visual stem to obtain spatial tokens ``(..., HW, feature_dim)``."""
        return self.stem(obs)

    def encode_routed(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observations once through the shared stem into routed ``(z, u)``."""
        tokens = self.stem(obs)
        z = self._tokens_to_z(tokens)
        u = self.context_extractor(tokens)
        return z, u

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into dynamic predictive latent ``z`` only (never computes ``u``)."""
        tokens = self.stem(obs)
        return self._tokens_to_z(tokens)

    def encode_context(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into residual context ``u`` of shape ``(..., Q, context_dim)``."""
        tokens = self.stem(obs)
        return self.context_extractor(tokens)

    def reconstruct(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Decode observations via ``D_psi(z, u)`` without detaching ``z``."""
        return self.decoder(z, u)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Open-loop latent dynamics rollout strictly on ``z`` (never uses ``u``)."""
        return self.predictor.rollout(z0, actions)

    def compute_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rollout_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint LRC-JEPA objective on pixel trajectories.

        Args:
            obs: Observation trajectories of shape ``(B, T+1, C, H, W)``.
            actions: Action trajectories of shape ``(B, T, A)``.
            rollout_steps: Optional override for multi-step open-loop prediction steps.
            generator: Optional PRNG generator for deterministic ``SIGReg`` slices.

        Returns:
            Dictionary with keys ``loss``, ``pred_loss``, ``sigreg_loss``,
            ``recon_loss``, ``context_stability_loss``, ``z``, and ``u``.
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

        # Shared visual stem -> routed dynamic latent z and residual context u
        z, u = self.encode_routed(obs)  # z: (B, T+1, D_z), u: (B, T+1, Q, D_u)

        # 1. Action-conditioned dynamics prediction loss strictly in z space (NEVER uses u)
        k_steps = self.rollout_horizon if rollout_steps is None else int(rollout_steps)
        if k_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {k_steps}")
        k_max = min(k_steps, num_steps)

        pred_losses: list[torch.Tensor] = []
        z_curr = z[:, :num_steps]
        for k in range(k_max):
            a_k = actions[:, k:]
            z_curr = self.predictor(z_curr[:, : num_steps - k], a_k)
            target = z[:, k + 1 :]
            pred_losses.append(F.mse_loss(z_curr, target))
        pred_loss = torch.stack(pred_losses).mean()

        # 2. SIGReg anti-collapse regularization on dynamic latent z
        sigreg_terms = [
            self.sigreg(z[:, t], generator=generator) for t in range(num_frames)
        ]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        # 3. Differentiable residual-connected reconstruction D_psi(z_t, u_t) (z NOT detached!)
        recon = self.reconstruct(z, u)
        recon_loss = F.mse_loss(recon, obs)

        # 4. Intra-trajectory temporal stability on residual context u_t: mean_t ||u_t - mean_t(u)||^2
        u_mean = u.mean(dim=1, keepdim=True)
        context_stability_loss = (u - u_mean).pow(2).mean()

        total_loss = (
            pred_loss
            + self.sigreg_weight * sigreg_loss
            + self.recon_weight * recon_loss
            + self.context_stability_weight * context_stability_loss
        )
        return {
            "loss": total_loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "recon_loss": recon_loss,
            "context_stability_loss": context_stability_loss,
            "z": z,
            "u": u,
        }

    @torch.no_grad()
    def plan_cem_z_only(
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
        """Fast CEM planning strictly in dynamic latent space ``z`` (never uses ``u``).

        Args:
            z_start: Start dynamic latent of shape ``(D_z,)`` or ``(B, D_z)``.
            z_goal: Goal dynamic latent of shape ``(D_z,)`` or ``(B, D_z)``.
            horizon: Planning horizon ``H >= 1``.
            num_samples: Candidate action sequences sampled per CEM iteration.
            num_iters: Number of CEM refinement iterations.
            num_elites: Elite trajectories retained to update the sampling distribution.
            action_bound: Symmetric box bound ``[-action_bound, action_bound]``.
            cost_fn: Optional terminal cost ``cost_fn(z_pred_final, z_goal)``.
                Defaults to Euclidean L2 distance ``||z_pred_final - z_goal||_2``.
            generator: Optional PRNG generator for reproducible sampling.

        Returns:
            Dictionary with ``actions``, ``predicted_latents``, ``cost``, and ``mean_actions``.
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
        if dim != self.latent_dim:
            raise ValueError(f"Expected latent_dim {self.latent_dim}, got {dim}")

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

        z0_rep = (
            z0_b.unsqueeze(1)
            .expand(batch_size, num_samples, dim)
            .reshape(batch_size * num_samples, dim)
        )
        zg_rep = (
            zg_b.unsqueeze(1)
            .expand(batch_size, num_samples, dim)
            .reshape(batch_size * num_samples, dim)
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
            )

            act_flat = candidates.reshape(batch_size * num_samples, horizon, self.action_dim)
            z_traj = self.predictor.rollout(z0_rep, act_flat)
            z_final = z_traj[:, -1, :]

            costs = eval_cost(z_final, zg_rep).reshape(batch_size, num_samples)

            iter_min_cost, iter_min_idx = costs.min(dim=1)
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

            _, elite_idx = torch.topk(costs, k=k_elites, dim=1, largest=False)
            elite_gather = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(
                batch_size, k_elites, horizon, self.action_dim
            )
            elites = torch.gather(candidates, dim=1, index=elite_gather)

            new_mean = elites.mean(dim=1)
            new_std = elites.std(dim=1, unbiased=False).clamp(min=min_std)
            mean = 0.15 * mean + 0.85 * new_mean
            std = new_std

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


def make_nuisance_background_obs(
    env: MultiTimescalePointMassEnv,
    states: torch.Tensor,
    seed: int = 0,
    bias_scale: float = 0.35,
    gradient_scale: float = 0.30,
) -> dict[str, torch.Tensor]:
    """Render ``MultiTimescalePointMassEnv`` frames with per-episode static background nuisance.

    Adds an episode-constant visual background combining per-channel lighting shifts
    and orthogonal spatial illumination gradients so dynamic state ``(x, y)`` and
    temporally persistent visual nuisance can be rigorously probed for disentanglement.

    Args:
        env: ``MultiTimescalePointMassEnv`` instance.
        states: Trajectory state tensor of shape ``(E, T, 6)`` (or ``(E, 6)``).
        seed: PRNG seed for sampling per-episode static nuisance parameters.
        bias_scale: Amplitude of per-channel uniform lighting offset.
        gradient_scale: Amplitude of per-episode 2D spatial lighting gradient.

    Returns:
        Dictionary containing:
          - ``obs``: Background-perturbed frames matching ``env.render_pixels(states)``.
          - ``clean_obs``: Unperturbed frames from ``env.render_pixels(states)``.
          - ``background``: Per-episode static background maps of shape ``(E, 2, H, W)``.
          - ``nuisance``: Per-episode ground-truth static nuisance vector ``(E, 4)``
            with components ``[lighting_ch0, lighting_ch1, grad_x, grad_y]`` in ``[-1, 1]``.
          - ``nuisance_seq``: Nuisance broadcast along time ``(E, T, 4)`` (or ``(E, 4)``
            if ``states`` was 2D), ready for frame-level ``fit_linear_state_probe``.
    """
    if states.ndim not in (2, 3) or states.shape[-1] != 6:
        raise ValueError(
            f"Expected states of shape (E, T, 6) or (E, 6), got {tuple(states.shape)}"
        )

    clean_obs = env.render_pixels(states)
    num_episodes = states.shape[0]
    device, dtype = states.device, states.dtype

    gen = torch.Generator(device=device).manual_seed(seed)
    nuisance = (torch.rand((num_episodes, 4), generator=gen, device=device, dtype=dtype) * 2.0) - 1.0

    xx = env._xx.to(device=device, dtype=dtype).unsqueeze(0)  # (1, H, W)
    yy = env._yy.to(device=device, dtype=dtype).unsqueeze(0)  # (1, H, W)

    b0 = nuisance[:, 0].view(num_episodes, 1, 1)
    b1 = nuisance[:, 1].view(num_episodes, 1, 1)
    gx = nuisance[:, 2].view(num_episodes, 1, 1)
    gy = nuisance[:, 3].view(num_episodes, 1, 1)

    bg_ch0 = bias_scale * b0 + gradient_scale * (gx * xx + gy * yy)
    bg_ch1 = bias_scale * b1 + gradient_scale * (-gy * xx + gx * yy)
    background = torch.stack([bg_ch0, bg_ch1], dim=1)  # (E, 2, H, W)

    if states.ndim == 3:
        seq_len = states.shape[1]
        obs = clean_obs + background.unsqueeze(1)
        nuisance_seq = nuisance.unsqueeze(1).expand(num_episodes, seq_len, 4).clone()
    else:
        obs = clean_obs + background
        nuisance_seq = nuisance

    return {
        "obs": obs,
        "clean_obs": clean_obs,
        "background": background,
        "nuisance": nuisance,
        "nuisance_seq": nuisance_seq,
    }


def train_lrc_jepa(
    model: LRCJEPA,
    obs: torch.Tensor,
    actions: torch.Tensor,
    steps: int = 80,
    lr: float = 4e-3,
    batch_size: int = 32,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train an ``LRCJEPA`` model end-to-end on offline pixel trajectories.

    Args:
        model: ``LRCJEPA`` instance to optimize in-place.
        obs: Offline observation trajectories of shape ``(E, T+1, C, H, W)``.
        actions: Offline action trajectories of shape ``(E, T, A)``.
        steps: Number of optimizer steps.
        lr: AdamW learning rate.
        batch_size: Episodes sampled per minibatch (capped at ``E``).
        weight_decay: AdamW weight decay.
        grad_clip: Max gradient L2 norm (disabled if ``<= 0``).
        seed: PRNG seed for deterministic minibatch and SIGReg slice sampling.

    Returns:
        Dictionary of per-step scalar histories: ``loss``, ``pred_loss``,
        ``sigreg_loss``, ``recon_loss``, and ``context_stability_loss``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    num_episodes = obs.shape[0]
    eff_batch = min(batch_size, num_episodes)
    if eff_batch < 2:
        raise ValueError(f"Need at least 2 episodes for SIGReg batch statistics, got {eff_batch}")

    gen = torch.Generator(device=obs.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "loss": [],
        "pred_loss": [],
        "sigreg_loss": [],
        "recon_loss": [],
        "context_stability_loss": [],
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
        history["pred_loss"].append(float(out["pred_loss"].item()))
        history["sigreg_loss"].append(float(out["sigreg_loss"].item()))
        history["recon_loss"].append(float(out["recon_loss"].item()))
        history["context_stability_loss"].append(float(out["context_stability_loss"].item()))

    return history
