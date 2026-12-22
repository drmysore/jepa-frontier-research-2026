"""Semigroup-JEPA, Fork-JEPA, and Causal-JEPA (Late-2026 Structural World Model Breakthroughs).

Implements three complementary structural fixes for JEPA world models' core failure modes
(multi-step rollout drift, weak action attribution, and visual distractor sensitivity):

1. **Semigroup-JEPA (SG-JEPA, arXiv:2609.10464, Sep 2026)**:
   Variable-horizon transition operator ``P(z_t, a_{t:t+delta})`` enforcing
   Chapman-Kolmogorov / semigroup associativity ``P_{k+m} == P_m o P_k`` so
   multi-step latent rollouts compose cleanly without exponential drift.

2. **Fork-JEPA (Meta AI, Nov 2026)**:
   Paired counterfactual action-branch contrastive loss from the *same* state ``z_t``
   under distinct actions ``(a_1, a_2)`` so the encoder and predictor cannot wash out
   control actions when strong moving visual distractors are present.

3. **Causal-JEPA (C-JEPA, arXiv:2602.11389, Feb-May 2026)**:
   Lightweight CPU-fast iterative Slot Attention encoder mapping pixel feature maps to
   object-centric slot latents, trained with object-level causal masking to predict
   masked slot dynamics from unmasked context slots and control actions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import PixelEncoder
from jepa_frontier.sigreg import SIGReg, effective_rank
from jepa_frontier.t2g_lrc import fit_linear_state_probe, latent_rollout_consistency


# ---------------------------------------------------------------------------
# 1. Semigroup-JEPA: Variable-Horizon Associative Transition Operator
# ---------------------------------------------------------------------------


class SemigroupPredictor(nn.Module):
    """Variable-horizon latent transition operator ``P(z_t, action_chunk)`` (SG-JEPA).

    Supports any horizon ``delta >= 1`` (and identity ``delta == 0``) via a vectorized
    gated recurrent exponential-decay action-chunk aggregator, horizon-conditioned FiLM
    modulation of the current latent state, and a residual transition MLP.

    Because the action-chunk aggregator computes the gated linear recurrence
    ``u_t = decay * u_{t-1} + phi(a_t)`` in closed form over any horizon ``delta``,
    it is both CPU-fast and naturally supports Chapman-Kolmogorov semigroup associativity:
        ``P(z_0, a_{0:k+m}) == P(P(z_0, a_{0:k}), a_{k:k+m})``

    Args:
        latent_dim: Latent state dimensionality ``D``.
        action_dim: Continuous action dimensionality ``A``.
        hidden_dim: Hidden width for the recurrent aggregator and transition MLP.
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

        # Vectorized gated recurrent action-chunk aggregator:
        # u_t = decay * u_{t-1} + (W_val a_t) * sigmoid(W_gate a_t)
        self.action_val = nn.Linear(action_dim, hidden_dim)
        self.action_gate = nn.Linear(action_dim, hidden_dim)
        # Initialize per-channel decay rates across [0.5, 0.95] to capture multi-timescale inertia
        init_decays = torch.linspace(0.5, 0.95, hidden_dim)
        init_logits = torch.log(init_decays / (1.0 - init_decays))
        self.decay_logits = nn.Parameter(init_logits)

        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.a_proj = nn.Linear(hidden_dim, hidden_dim)

        # Smooth horizon features [delta/8, log(1+delta)/2.2, 1/(1+delta)] -> FiLM (gamma, beta)
        self.horizon_film = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        nn.init.zeros_(self.horizon_film[-1].weight)
        nn.init.zeros_(self.horizon_film[-1].bias)

        self.transition_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Small residual initialization so early training stays near identity
        nn.init.normal_(self.transition_mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.transition_mlp[-1].bias)
        # Direct linear skip from recurrent action summary preserves exact additive scaling across horizons
        self.action_linear_skip = nn.Linear(hidden_dim, latent_dim, bias=False)
        nn.init.normal_(self.action_linear_skip.weight, mean=0.0, std=0.02)

    def _horizon_features(self, delta: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        d_f = float(delta)
        feats = torch.tensor(
            [d_f / 8.0, float(torch.log1p(torch.tensor(d_f)).item()) / 2.2, 1.0 / (1.0 + d_f)],
            device=device,
            dtype=dtype,
        )
        return feats.unsqueeze(0)  # (1, 3)

    def _aggregate_action_chunk(self, a_flat: torch.Tensor) -> torch.Tensor:
        """Vectorized gated recurrent aggregation over ``(N, delta, A)`` -> ``(N, hidden_dim)``."""
        delta = a_flat.shape[1]
        gated = self.action_val(a_flat) * torch.sigmoid(self.action_gate(a_flat))  # (N, delta, H)
        if delta == 1:
            return gated.squeeze(1)
        decay = torch.sigmoid(self.decay_logits).to(device=a_flat.device, dtype=a_flat.dtype)  # (H,)
        exponents = torch.arange(delta - 1, -1, -1, device=a_flat.device, dtype=a_flat.dtype)
        # weights[d, h] = decay[h] ** (delta - 1 - d)
        weights = decay.unsqueeze(0).pow(exponents.unsqueeze(1))  # (delta, H)
        return (gated * weights.unsqueeze(0)).sum(dim=1)  # (N, H)

    def forward(self, z: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Predict latent state ``z_{t+delta}`` from ``z`` and ``action_chunk``.

        Args:
            z: Current latent state of shape ``(..., D)``.
            action_chunk: Action sequence of shape ``(..., delta, A)`` or single-step
                action of shape ``(..., A)`` (treated as ``delta = 1``).

        Returns:
            Predicted latent state of shape ``(..., D)``.
        """
        if z.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected z last dim {self.latent_dim}, got {z.shape[-1]}")
        if action_chunk.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_chunk last dim {self.action_dim}, got {action_chunk.shape[-1]}"
            )

        if action_chunk.ndim == z.ndim:
            chunk = action_chunk.unsqueeze(-2)
        elif action_chunk.ndim == z.ndim + 1:
            chunk = action_chunk
        else:
            raise ValueError(
                f"Incompatible shapes for z {tuple(z.shape)} and action_chunk {tuple(action_chunk.shape)}"
            )

        if z.shape[:-1] != chunk.shape[:-2]:
            raise ValueError(
                f"Leading shapes must match: z {tuple(z.shape[:-1])} vs action_chunk {tuple(chunk.shape[:-2])}"
            )

        delta = chunk.shape[-2]
        if delta == 0:
            # Semigroup identity element: P_0(z) = z
            return z

        leading_shape = z.shape[:-1]
        z_flat = z.reshape(-1, self.latent_dim)
        a_flat = chunk.reshape(-1, delta, self.action_dim)

        a_summary = self._aggregate_action_chunk(a_flat)  # (N, hidden_dim)
        h_feats = self._horizon_features(delta, device=z.device, dtype=z.dtype)
        gamma, beta = self.horizon_film(h_feats).chunk(2, dim=-1)  # each (1, hidden_dim)

        h = self.z_proj(z_flat) * (1.0 + gamma) + self.a_proj(a_summary) + beta
        delta_z = self.transition_mlp(h) + self.action_linear_skip(a_summary)
        z_next = z_flat + delta_z
        return z_next.reshape(*leading_shape, self.latent_dim)

    def semigroup_consistency_loss(
        self,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        split_k: int | None = None,
    ) -> torch.Tensor:
        """Compute semigroup associativity loss ``||P(z_0, a_{0:H}) - P(P(z_0, a_{0:k}), a_{k:H})||^2``.

        Args:
            z_0: Initial latent states of shape ``(B, D)`` (or ``(..., D)``).
            actions: Action sequences of shape ``(B, H, A)`` (or ``(..., H, A)``) with ``H >= 2``.
            split_k: Split index ``1 <= k < H``. Defaults to ``H // 2``.

        Returns:
            Scalar MSE semigroup consistency loss.
        """
        if actions.ndim != z_0.ndim + 1:
            raise ValueError(
                f"Expected actions with ndim={z_0.ndim + 1} (..., H, A), got {tuple(actions.shape)}"
            )
        horizon = actions.shape[-2]
        if horizon < 2:
            raise ValueError(f"Horizon H must be >= 2 for semigroup split, got {horizon}")

        k = horizon // 2 if split_k is None else int(split_k)
        if not (1 <= k < horizon):
            raise ValueError(f"split_k must satisfy 1 <= split_k < H ({horizon}), got {k}")

        z_direct = self.forward(z_0, actions)
        z_mid = self.forward(z_0, actions[..., :k, :])
        z_composed = self.forward(z_mid, actions[..., k:, :])
        return F.mse_loss(z_direct, z_composed)

    def rollout_1step(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive 1-step rollout ``z_{t+1} = P(z_t, a_{t:t+1})`` over ``h = 1..H``."""
        unbatched = z0.ndim == 1 and actions.ndim == 2
        if unbatched:
            z_curr = z0.unsqueeze(0)
            act = actions.unsqueeze(0)
        elif z0.ndim == 2 and actions.ndim == 3:
            z_curr = z0
            act = actions
        else:
            raise ValueError(
                f"Expected z0 (B, D) and actions (B, H, A), got {tuple(z0.shape)} and {tuple(actions.shape)}"
            )

        batch_size, horizon, _ = act.shape
        if z_curr.shape[0] != batch_size:
            raise ValueError(f"Batch mismatch: z0={z_curr.shape[0]} vs actions={batch_size}")
        if horizon == 0:
            empty = z_curr.new_empty((batch_size, 0, self.latent_dim))
            return empty.squeeze(0) if unbatched else empty

        preds: list[torch.Tensor] = []
        for t in range(horizon):
            z_curr = self.forward(z_curr, act[:, t : t + 1, :])
            preds.append(z_curr)
        traj = torch.stack(preds, dim=1)
        return traj.squeeze(0) if unbatched else traj

    def rollout_direct(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Direct multi-horizon jumps ``z_hat_h = P(z0, a_{0:h})`` for ``h = 1..H``."""
        unbatched = z0.ndim == 1 and actions.ndim == 2
        if unbatched:
            z_start = z0.unsqueeze(0)
            act = actions.unsqueeze(0)
        elif z0.ndim == 2 and actions.ndim == 3:
            z_start = z0
            act = actions
        else:
            raise ValueError(
                f"Expected z0 (B, D) and actions (B, H, A), got {tuple(z0.shape)} and {tuple(actions.shape)}"
            )

        batch_size, horizon, _ = act.shape
        if z_start.shape[0] != batch_size:
            raise ValueError(f"Batch mismatch: z0={z_start.shape[0]} vs actions={batch_size}")
        if horizon == 0:
            empty = z_start.new_empty((batch_size, 0, self.latent_dim))
            return empty.squeeze(0) if unbatched else empty

        preds = [self.forward(z_start, act[:, :h, :]) for h in range(1, horizon + 1)]
        traj = torch.stack(preds, dim=1)
        return traj.squeeze(0) if unbatched else traj

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Alias for :meth:`rollout_1step` for compatibility with LRC evaluators."""
        return self.rollout_1step(z0, actions)


# ---------------------------------------------------------------------------
# 2. Fork-JEPA: Paired Counterfactual Action-Branch Contrastive Loss
# ---------------------------------------------------------------------------


def fork_action_contrast_loss(
    z_t: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    z_next_1: torch.Tensor,
    z_next_2: torch.Tensor,
    pred_1: torch.Tensor,
    pred_2: torch.Tensor,
    margin_scale: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fork-JEPA counterfactual action-branch contrastive loss (Meta AI, Nov 2026).

    Given paired counterfactual transitions from the *same* latent state ``z_t`` under
    distinct actions ``a1 != a2`` (with shared exogenous background dynamics):
      1. Enforces vector & magnitude alignment between predicted displacement
         ``(pred_1 - pred_2)`` and true encoded displacement ``(z_next_1 - z_next_2)``,
         as well as per-branch deltas from ``z_t``.
      2. Enforces directional (cosine) alignment of ``(pred_1 - pred_2)`` with
         ``(z_next_1 - z_next_2)`` so action direction cannot be flipped or orthogonalized.
      3. Enforces a lower-bound action-sensitivity margin proportional to ``||a1 - a2||_2``
         on both true and predicted branch separations so distractors cannot wash out control.

    Args:
        z_t: Shared anchor latent state of shape ``(..., D)``.
        a1: First branch action of shape ``(..., A)``.
        a2: Second counterfactual branch action of shape ``(..., A)``.
        z_next_1: Encoded next latent under ``a1``, shape ``(..., D)``.
        z_next_2: Encoded next latent under ``a2``, shape ``(..., D)``.
        pred_1: Predicted next latent under ``a1``, shape ``(..., D)``.
        pred_2: Predicted next latent under ``a2``, shape ``(..., D)``.
        margin_scale: Proportionality constant for lower-bound sensitivity margin.
        eps: Numerical stability epsilon.

    Returns:
        Scalar non-negative Fork-JEPA contrastive loss.
    """
    if margin_scale < 0.0:
        raise ValueError(f"margin_scale must be >= 0, got {margin_scale}")

    ref_shape = z_t.shape
    for name, tensor in (
        ("z_next_1", z_next_1),
        ("z_next_2", z_next_2),
        ("pred_1", pred_1),
        ("pred_2", pred_2),
    ):
        if tensor.shape != ref_shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must match z_t {tuple(ref_shape)}")
    if a1.shape != a2.shape or a1.shape[:-1] != ref_shape[:-1]:
        raise ValueError(
            f"Action shapes a1={tuple(a1.shape)}, a2={tuple(a2.shape)} incompatible with z_t={tuple(ref_shape)}"
        )

    dim = ref_shape[-1]
    act_dim = a1.shape[-1]

    zt = z_t.reshape(-1, dim)
    zn1 = z_next_1.reshape(-1, dim)
    zn2 = z_next_2.reshape(-1, dim)
    p1 = pred_1.reshape(-1, dim)
    p2 = pred_2.reshape(-1, dim)
    act1 = a1.reshape(-1, act_dim)
    act2 = a2.reshape(-1, act_dim)

    delta_true = zn1 - zn2
    delta_pred = p1 - p2

    # 1. Displacement magnitude & vector alignment + per-branch transition delta alignment
    diff_mse = F.mse_loss(delta_pred, delta_true)
    branch_mse = 0.5 * (F.mse_loss(p1 - zt, zn1 - zt) + F.mse_loss(p2 - zt, zn2 - zt))

    # Action separation magnitude ||a1 - a2||_2
    action_dist = torch.sqrt((act1 - act2).pow(2).sum(dim=-1) + eps) - (eps**0.5)
    action_dist = action_dist.clamp(min=0.0)
    active = (action_dist > 1e-5).to(dtype=zt.dtype)
    denom = active.sum().clamp(min=1.0)

    # 2. Directional alignment between predicted and true counterfactual displacements
    true_norm = torch.sqrt(delta_true.pow(2).sum(dim=-1) + eps)
    pred_norm = torch.sqrt(delta_pred.pow(2).sum(dim=-1) + eps)
    cos_sim = (delta_true * delta_pred).sum(dim=-1) / (true_norm * pred_norm)
    cos_loss = ((1.0 - cos_sim) * active).sum() / denom

    # 3. Lower-bound action-sensitivity margin proportional to ||a1 - a2||_2
    target_margin = margin_scale * action_dist
    margin_true = F.relu(target_margin - true_norm).pow(2)
    margin_pred = F.relu(target_margin - pred_norm).pow(2)
    margin_loss = 0.5 * ((margin_true + margin_pred) * active).sum() / denom

    return diff_mse + 0.5 * branch_mse + 0.25 * cos_loss + margin_loss


# ---------------------------------------------------------------------------
# 3. Causal-JEPA (C-JEPA): Object-Centric Slot Attention & Object Masking
# ---------------------------------------------------------------------------


class CausalSlotEncoder(nn.Module):
    """Lightweight CPU-fast Slot Attention encoder with object-level causal masking (C-JEPA).

    Maps visual frames ``(..., C, H, W)`` to ``num_slots`` object-centric slot latents
    ``(..., num_slots, slot_dim)`` via spatial CNN feature extraction + 2D coordinate
    embeddings + iterative competitive Slot Attention, and optionally projects concatenated
    slots to a flat ``latent_dim`` vector for seamless integration with ``SemigroupPredictor``.

    Includes :meth:`object_level_mask_loss` to mask a subset of object slots at step ``t``
    and predict their next-step slot representations from unmasked context slots + actions.

    Args:
        in_channels: Number of input image channels (default ``2``).
        num_slots: Number of object-centric slots ``K`` (default ``4``).
        slot_dim: Per-slot latent dimensionality ``S`` (default ``16``).
        iters: Number of Slot Attention competition iterations (default ``2``).
        action_dim: Action dimension for object-level masked dynamics prediction.
        latent_dim: Optional flat output dimension for :meth:`forward` (defaults to
            ``num_slots * slot_dim`` when ``None``).
        base_channels: Channel width of the first conv stage.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_slots: int = 4,
        slot_dim: int = 16,
        iters: int = 2,
        action_dim: int = 2,
        latent_dim: int | None = None,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for object-level masking, got {num_slots}")
        if slot_dim < 2:
            raise ValueError(f"slot_dim must be >= 2, got {slot_dim}")
        if iters < 1:
            raise ValueError(f"iters must be >= 1, got {iters}")

        self.in_channels = in_channels
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.iters = iters
        self.action_dim = action_dim
        self.feat_dim = base_channels + base_channels // 2  # 24 when base_channels=16
        self.latent_dim = num_slots * slot_dim if latent_dim is None else int(latent_dim)

        # Compact spatial backbone preserving a 4x4 grid of 16 spatial tokens
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, self.feat_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Explicit 2D coordinate grid concatenated to spatial features (preserving foreground sparsity)
        coords = torch.linspace(-1.0, 1.0, 4)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack([xx, yy], dim=-1).reshape(1, 16, 2)  # (1, 16, 2)
        self.register_buffer("spatial_coords", grid)
        self.token_in_dim = self.feat_dim + 2

        # Permutation-consistent learned slot prototypes (enables temporal slot alignment)
        init_slots = torch.empty(1, num_slots, slot_dim)
        nn.init.orthogonal_(init_slots.view(num_slots, slot_dim), gain=2.0)
        self.slot_init = nn.Parameter(init_slots)

        # Iterative Slot Attention projections
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_k = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(self.token_in_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(self.token_in_dim, slot_dim)
        self.slot_gate = nn.Linear(slot_dim * 2, slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        self.slot_mlp = nn.Sequential(
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Linear(slot_dim * 2, slot_dim),
        )
        # Per-slot LayerNorm prevents scale collapse under object_level_mask_loss
        self.slot_out_norm = nn.LayerNorm(slot_dim)

        # Flat latent readout projection (so CausalSlotEncoder plugs directly into world models)
        flat_slot_dim = num_slots * slot_dim
        self.out_head = nn.Sequential(
            nn.Linear(flat_slot_dim, max(64, self.latent_dim * 2)),
            nn.LayerNorm(max(64, self.latent_dim * 2)),
            nn.GELU(),
            nn.Linear(max(64, self.latent_dim * 2), self.latent_dim),
        )
        nn.init.orthogonal_(self.out_head[-1].weight, gain=2.0)
        nn.init.zeros_(self.out_head[-1].bias)

        # Object-level causal masked dynamics predictor (C-JEPA)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.1)
        self.slot_id_emb = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.1)
        self.mask_action_proj = nn.Linear(action_dim, slot_dim)

        num_heads = 2 if slot_dim % 2 == 0 else 1
        self.slot_interact_norm = nn.LayerNorm(slot_dim)
        self.slot_interact_attn = nn.MultiheadAttention(
            embed_dim=slot_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.slot_pred_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Linear(slot_dim * 2, slot_dim),
        )

    def encode_slots(
        self,
        obs: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Extract object-centric slot latents ``(..., num_slots, slot_dim)`` from frames.

        Args:
            obs: Visual frames of shape ``(..., C, H, W)``.
            return_attn: If ``True``, also returns final spatial attention maps of shape
                ``(..., num_slots, 4, 4)``.

        Returns:
            ``slots`` tensor of shape ``(..., num_slots, slot_dim)``, or tuple
            ``(slots, attn_maps)`` when ``return_attn=True``.
        """
        if obs.ndim < 3:
            raise ValueError(f"Expected frame tensor (..., C, H, W), got {tuple(obs.shape)}")
        if obs.shape[-3] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {obs.shape[-3]}")

        leading_shape = obs.shape[:-3]
        flat_obs = obs.reshape(-1, *obs.shape[-3:])
        n_items = flat_obs.shape[0]

        feat_map = self.conv(flat_obs)  # (N, feat_dim, 4, 4)
        tokens_raw = feat_map.flatten(2).transpose(1, 2)  # (N, 16, feat_dim)
        coords = self.spatial_coords.to(device=obs.device, dtype=obs.dtype).expand(n_items, -1, -1)
        tokens = torch.cat([tokens_raw, coords], dim=-1)  # (N, 16, feat_dim + 2)

        k = self.norm_k(self.to_k(tokens))  # (N, 16, slot_dim)
        v = self.to_v(tokens)  # (N, 16, slot_dim)
        scale = 2.5 * (self.slot_dim**-0.5)

        slots = self.slot_init.expand(n_items, -1, -1).to(dtype=obs.dtype)
        attn_weights = None
        eps = 1e-8

        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))  # (N, K, slot_dim)
            logits = torch.einsum("nkd,nmd->nkm", q, k) * scale  # (N, K, 16)
            # Slot competition: softmax across the K slots for each spatial token
            attn = F.softmax(logits, dim=1)
            attn_weights = (attn + eps) / (attn.sum(dim=-1, keepdim=True) + eps * tokens.shape[1])
            updates = torch.einsum("nkm,nmd->nkd", attn_weights, v)  # (N, K, slot_dim)

            gate = torch.sigmoid(self.slot_gate(torch.cat([slots_prev, updates], dim=-1)))
            slots = slots_prev + gate * (updates - slots_prev)
            slots = slots + self.slot_mlp(self.norm_mlp(slots))

        slots = self.slot_out_norm(slots)
        slots_out = slots.reshape(*leading_shape, self.num_slots, self.slot_dim)
        if return_attn:
            assert attn_weights is not None
            attn_out = attn_weights.reshape(*leading_shape, self.num_slots, 4, 4)
            return slots_out, attn_out
        return slots_out

    def project_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """Project structured slots ``(..., K, S)`` to flat latent vectors ``(..., latent_dim)``."""
        leading_shape = slots.shape[:-2]
        flat = slots.reshape(*leading_shape, self.num_slots * self.slot_dim)
        return self.out_head(flat)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode frames ``(..., C, H, W)`` into flat slot-derived latents ``(..., latent_dim)``."""
        slots = self.encode_slots(obs)
        assert isinstance(slots, torch.Tensor)
        return self.project_slots(slots)

    def object_level_mask_loss(
        self,
        slots_t: torch.Tensor,
        actions: torch.Tensor,
        slots_next: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_ratio: float = 0.5,
        generator: torch.Generator | None = None,
        detach_target: bool = True,
    ) -> torch.Tensor:
        """C-JEPA object-level causal masking dynamics loss.

        Masks a subset of object slots at step ``t`` and predicts their step ``t+1``
        slot embeddings conditioned on unmasked context slots and control actions.

        Args:
            slots_t: Current slots of shape ``(..., K, S)``.
            actions: Control actions of shape ``(..., A)`` matching leading dims of ``slots_t``.
            slots_next: Next-step slots of shape ``(..., K, S)``.
            mask: Optional boolean mask of shape ``(..., K)`` where ``True`` indicates
                a masked target slot. When ``None``, samples ``round(K * mask_ratio)``
                masked slots per item (clamped to ``[1, K-1]``).
            mask_ratio: Fraction of slots to mask when ``mask`` is ``None``.
            generator: Optional PRNG generator for deterministic slot masking.
            detach_target: Whether to stop gradients through ``slots_next`` (default ``True``).

        Returns:
            Scalar MSE prediction loss evaluated on the masked slots.
        """
        if slots_t.shape != slots_next.shape:
            raise ValueError(
                f"slots_t {tuple(slots_t.shape)} and slots_next {tuple(slots_next.shape)} must match"
            )
        if slots_t.shape[-2:] != (self.num_slots, self.slot_dim):
            raise ValueError(
                f"Expected slot dims ({self.num_slots}, {self.slot_dim}), got {tuple(slots_t.shape[-2:])}"
            )
        if actions.shape[:-1] != slots_t.shape[:-2] or actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Action shape {tuple(actions.shape)} incompatible with slots {tuple(slots_t.shape)}"
            )

        s_t = slots_t.reshape(-1, self.num_slots, self.slot_dim)
        s_next = slots_next.reshape(-1, self.num_slots, self.slot_dim)
        act = actions.reshape(-1, self.action_dim)
        n_items = s_t.shape[0]

        if mask is None:
            num_masked = max(1, min(self.num_slots - 1, int(round(self.num_slots * mask_ratio))))
            rand_keys = torch.rand(
                (n_items, self.num_slots),
                generator=generator,
                device=s_t.device,
            )
            masked_idx = torch.topk(rand_keys, k=num_masked, dim=-1).indices
            mask_bool = torch.zeros((n_items, self.num_slots), dtype=torch.bool, device=s_t.device)
            mask_bool.scatter_(1, masked_idx, True)
        else:
            if mask.shape != slots_t.shape[:-1]:
                raise ValueError(
                    f"Expected mask shape {tuple(slots_t.shape[:-1])}, got {tuple(mask.shape)}"
                )
            mask_bool = mask.reshape(n_items, self.num_slots).bool()

        # Replace masked slots with learned [MASK] token while keeping unmasked context intact
        mask_tok = self.mask_token.expand(n_items, self.num_slots, self.slot_dim).to(dtype=s_t.dtype)
        masked_input = torch.where(mask_bool.unsqueeze(-1), mask_tok, s_t)
        act_emb = self.mask_action_proj(act).unsqueeze(1)  # (N, 1, S)
        tokens = masked_input + self.slot_id_emb.to(dtype=s_t.dtype) + act_emb

        normed = self.slot_interact_norm(tokens)
        attn_out, _ = self.slot_interact_attn(normed, normed, normed, need_weights=False)
        h = tokens + attn_out
        pred_next = h + self.slot_pred_mlp(h)

        target = s_next.detach() if detach_target else s_next
        per_slot_mse = (pred_next - target).pow(2).mean(dim=-1)  # (N, K)
        mask_f = mask_bool.to(dtype=per_slot_mse.dtype)
        return (per_slot_mse * mask_f).sum() / mask_f.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# 4. SemigroupForkWorldModel: Unified SG-JEPA + Fork-JEPA + C-JEPA + SIGReg
# ---------------------------------------------------------------------------


class SemigroupForkWorldModel(nn.Module):
    """Unified late-2026 JEPA world model combining SG-JEPA, Fork-JEPA, C-JEPA, and SIGReg.

    Combines:
      - ``PixelEncoder`` (or optional ``CausalSlotEncoder`` when ``use_causal_slots=True``)
      - ``SemigroupPredictor`` for variable-horizon direct and composed latent transitions
      - ``SIGReg`` anti-collapse isotropic Gaussian regularization
      - Semigroup associativity consistency loss ``||P_{k+m} - P_m o P_k||^2``
      - Fork-JEPA paired counterfactual action-branch contrastive loss

    Exposes :meth:`rollout_1step` and :meth:`rollout_direct` to directly compare
    multi-step autoregressive rollouts against direct horizon jumps.
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 16,
        action_dim: int = 2,
        predictor_hidden_dim: int = 64,
        sigreg_weight: float = 0.08,
        semigroup_weight: float = 2.0,
        fork_weight: float = 0.8,
        fork_margin_scale: float = 0.25,
        slot_mask_weight: float = 0.2,
        use_causal_slots: bool = False,
        num_slots: int = 4,
        slot_dim: int = 16,
        slot_iters: int = 2,
        num_slices: int = 64,
        encoder: nn.Module | None = None,
        predictor: SemigroupPredictor | None = None,
    ) -> None:
        super().__init__()
        if sigreg_weight < 0.0 or semigroup_weight < 0.0 or fork_weight < 0.0 or slot_mask_weight < 0.0:
            raise ValueError("Loss weights must be >= 0")

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.sigreg_weight = float(sigreg_weight)
        self.semigroup_weight = float(semigroup_weight)
        self.fork_weight = float(fork_weight)
        self.fork_margin_scale = float(fork_margin_scale)
        self.slot_mask_weight = float(slot_mask_weight)

        if encoder is not None:
            self.encoder = encoder
        elif use_causal_slots:
            self.encoder = CausalSlotEncoder(
                in_channels=in_channels,
                num_slots=num_slots,
                slot_dim=slot_dim,
                iters=slot_iters,
                action_dim=action_dim,
                latent_dim=latent_dim,
            )
        else:
            self.encoder = PixelEncoder(in_channels=in_channels, latent_dim=latent_dim)

        self.predictor = (
            predictor
            if predictor is not None
            else SemigroupPredictor(
                latent_dim=latent_dim,
                action_dim=action_dim,
                hidden_dim=predictor_hidden_dim,
            )
        )
        self.sigreg = SIGReg(num_slices=num_slices)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode visual observations ``(..., C, H, W)`` into latent states ``(..., D)``."""
        return self.encoder(obs)

    def predict(self, z: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Predict latent state after applying ``action_chunk`` from ``z``."""
        return self.predictor(z, action_chunk)

    def rollout_1step(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive 1-step rollout ``[P_1(z0), P_1^2(z0), ..., P_1^H(z0)]``."""
        return self.predictor.rollout_1step(z0, actions)

    def rollout_direct(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Direct multi-horizon jumps ``[P(z0, a_{0:1}), ..., P(z0, a_{0:H})]``."""
        return self.predictor.rollout_direct(z0, actions)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Default rollout (1-step autoregressive) compatible with LRC evaluation."""
        return self.rollout_1step(z0, actions)

    def compute_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        fork_batch: dict[str, torch.Tensor] | None = None,
        horizons: Sequence[int] = (1, 2, 4, 8),
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint multi-horizon prediction + SIGReg + Semigroup + Fork + C-JEPA loss.

        Args:
            obs: Observation trajectories of shape ``(B, T+1, C, H, W)``.
            actions: Action trajectories of shape ``(B, T, A)``.
            fork_batch: Optional dict containing counterfactual fork tensors
                ``obs_t``, ``a1``, ``a2``, ``obs_next_1``, ``obs_next_2``.
            horizons: Variable prediction horizons ``h`` supervised directly by
                ``SemigroupPredictor`` (filtered to ``1 <= h <= T``).
            generator: Optional PRNG generator for deterministic SIGReg slices & slot masks.

        Returns:
            Dictionary containing ``loss``, ``pred_loss``, ``sigreg_loss``,
            ``semigroup_loss``, ``fork_loss``, ``slot_mask_loss``, and ``embeddings``.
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
                f"Shape mismatch: obs (B={batch_size}, T+1={num_frames}) vs actions (B={actions.shape[0]}, T={num_steps})"
            )

        # Single encoder pass (preserving slots when using CausalSlotEncoder)
        slots: torch.Tensor | None = None
        if isinstance(self.encoder, CausalSlotEncoder):
            enc_slots = self.encoder.encode_slots(obs)
            assert isinstance(enc_slots, torch.Tensor)
            slots = enc_slots
            z = self.encoder.project_slots(slots)  # (B, T+1, D)
        else:
            z = self.encode(obs)  # (B, T+1, D)

        # 1. Variable-horizon latent prediction MSE
        valid_horizons = sorted({int(h) for h in horizons if 1 <= int(h) <= num_steps})
        if not valid_horizons:
            valid_horizons = [1]

        pred_terms: list[torch.Tensor] = []
        for h in valid_horizons:
            if h == 1:
                z_hat = self.predictor(z[:, :-1], actions.unsqueeze(2))  # (B, T, D)
                pred_terms.append(F.mse_loss(z_hat, z[:, 1:]))
            else:
                stride = max(2, h // 2)
                starts = list(range(0, num_steps - h + 1, stride))
                if (num_steps - h) not in starts:
                    starts.append(num_steps - h)
                z_starts = torch.stack([z[:, s] for s in starts], dim=1)  # (B, W, D)
                a_chunks = torch.stack([actions[:, s : s + h] for s in starts], dim=1)  # (B, W, h, A)
                z_targets = torch.stack([z[:, s + h] for s in starts], dim=1)  # (B, W, D)
                z_hat = self.predictor(z_starts, a_chunks)
                pred_terms.append(F.mse_loss(z_hat, z_targets))

        # When multi-horizon supervision is active, also anchor full autoregressive rollout
        z_roll_1: torch.Tensor | None = None
        if len(valid_horizons) > 1 or self.semigroup_weight > 0.0:
            z_roll_1 = self.rollout_1step(z[:, 0], actions)  # (B, T, D)
            pred_terms.append(F.mse_loss(z_roll_1, z[:, 1:]))

        pred_loss = torch.stack(pred_terms).mean()

        # 2. SIGReg isotropic Gaussian anti-collapse penalty (strided timesteps for speed)
        t_step = 2 if num_frames > 5 else 1
        sigreg_terms = [self.sigreg(z[:, t], generator=generator) for t in range(0, num_frames, t_step)]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        # 3. Semigroup associativity loss across dyadic splits (1+1=2, 2+2=4, 4+4=8)
        zero = z.new_zeros(())
        if self.semigroup_weight > 0.0 and num_steps >= 2:
            sg_terms: list[torch.Tensor] = []
            for h_sg in (2, 4, 8):
                if h_sg <= num_steps:
                    sg_terms.append(
                        self.predictor.semigroup_consistency_loss(
                            z[:, 0], actions[:, :h_sg], split_k=h_sg // 2
                        )
                    )
            if z_roll_1 is None:
                z_roll_1 = self.rollout_1step(z[:, 0], actions)
            z_direct_end = self.predictor(z[:, 0], actions)
            sg_terms.append(F.mse_loss(z_roll_1[:, -1], z_direct_end))
            semigroup_loss = torch.stack(sg_terms).mean()
        else:
            semigroup_loss = zero

        # 4. Fork-JEPA paired counterfactual action-branch contrastive loss
        if self.fork_weight > 0.0 and fork_batch is not None:
            obs_ft = fork_batch["obs_t"]
            obs_fn1 = fork_batch["obs_next_1"]
            obs_fn2 = fork_batch["obs_next_2"]
            n_f = obs_ft.shape[0]
            z_f_all = self.encode(torch.cat([obs_ft, obs_fn1, obs_fn2], dim=0))
            z_ft, z_fn1, z_fn2 = z_f_all[:n_f], z_f_all[n_f : 2 * n_f], z_f_all[2 * n_f :]
            a1 = fork_batch["a1"]
            a2 = fork_batch["a2"]
            p1 = self.predictor(z_ft, a1.unsqueeze(-2))
            p2 = self.predictor(z_ft, a2.unsqueeze(-2))
            fork_loss = fork_action_contrast_loss(
                z_ft,
                a1,
                a2,
                z_fn1,
                z_fn2,
                p1,
                p2,
                margin_scale=self.fork_margin_scale,
            )
        else:
            fork_loss = zero

        # 5. Causal-JEPA object-level masked slot dynamics loss (when CausalSlotEncoder is active)
        if slots is not None and self.slot_mask_weight > 0.0:
            slot_mask_loss = self.encoder.object_level_mask_loss(
                slots[:, :-1],
                actions,
                slots[:, 1:],
                generator=generator,
            )
        else:
            slot_mask_loss = zero

        total_loss = (
            pred_loss
            + self.sigreg_weight * sigreg_loss
            + self.semigroup_weight * semigroup_loss
            + self.fork_weight * fork_loss
            + self.slot_mask_weight * slot_mask_loss
        )
        return {
            "loss": total_loss,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "semigroup_loss": semigroup_loss,
            "fork_loss": fork_loss,
            "slot_mask_loss": slot_mask_loss,
            "embeddings": z,
        }


# ---------------------------------------------------------------------------
# 5. Forked Distractor Dataset Generator
# ---------------------------------------------------------------------------


def _render_with_distractor(
    env: MultiTimescalePointMassEnv,
    states: torch.Tensor,
    distractor_pos: torch.Tensor,
    distractor_strength: float,
) -> torch.Tensor:
    """Render agent + satellite frames overlaid with a strong structured moving visual distractor.

    The distractor renders a high-energy moving ring/wave artifact in channel 0 and a bright
    moving distractor blob in channel 1, creating strong exogenous visual variance that traps
    naive 1-step JEPA models while remaining visually separable from the circular agent blob
    under counterfactual Fork-JEPA, multi-horizon Semigroup-JEPA, and Causal Slot Attention.
    """
    base_img = env.render_pixels(states)  # (..., 2, H, W)
    if distractor_strength <= 0.0:
        return base_img

    orig_shape = distractor_pos.shape[:-1]
    flat_d = distractor_pos.reshape(-1, 2)
    xx = env._xx.to(device=states.device, dtype=states.dtype).unsqueeze(0)
    yy = env._yy.to(device=states.device, dtype=states.dtype).unsqueeze(0)

    dx = flat_d[:, 0:1].unsqueeze(-1)
    dy = flat_d[:, 1:2].unsqueeze(-1)
    dist_r = torch.sqrt((xx - dx).pow(2) + (yy - dy).pow(2) + 1e-6)
    # Channel 0: wide moving halo/ring + drifting background wave (distinct shape from agent dot)
    d_ring_0 = 0.55 * torch.exp(-((dist_r - 0.34).pow(2)) / (2.0 * 0.10**2))
    d_wave_0 = 0.25 * (0.5 + 0.5 * torch.sin(3.5 * (xx - dx) + 2.5 * (yy - dy)))
    # Channel 1: large bright moving distractor blob
    d_blob_1 = 1.2 * torch.exp(-((xx - dx).pow(2) + (yy - dy).pow(2)) / (2.0 * 0.26**2))
    distractor_img = torch.stack([d_ring_0 + d_wave_0, d_blob_1], dim=1).reshape(
        *orig_shape, 2, env.cfg.image_size, env.cfg.image_size
    )
    return base_img + float(distractor_strength) * distractor_img


def _step_distractor(
    d_state: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Advance exogenous moving visual distractor state [dx, dy, dvx, dvy] by one step."""
    pos = d_state[:, 0:2]
    vel = d_state[:, 2:4]
    kick = torch.randn(vel.shape, generator=generator, device=d_state.device, dtype=d_state.dtype)
    new_vel = torch.clamp(0.75 * vel + 0.45 * kick, -1.5, 1.5)
    new_pos = pos + 0.25 * new_vel
    hit = (new_pos > 0.95) | (new_pos < -0.95)
    new_pos = torch.clamp(new_pos, -0.95, 0.95)
    new_vel = torch.where(hit, -0.7 * new_vel, new_vel)
    return torch.cat([new_pos, new_vel], dim=-1)


def collect_forked_distractor_dataset(
    env: MultiTimescalePointMassEnv,
    num_episodes: int,
    horizon: int,
    distractor_strength: float = 0.6,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Generate trajectories with strong moving visual distractors + paired counterfactual action forks.

    For each trajectory step, an independent exogenous visual distractor wanders across
    the arena with amplitude ``distractor_strength``. In addition, paired counterfactual
    forks ``(s_t, a_1 -> s'_{t+1}, a_2 -> s''_{t+1})`` are generated from identical
    states and identical exogenous distractor transitions so the sole difference between
    the two next-step observations is the causal effect of ``a_1`` vs ``a_2``.

    Args:
        env: ``MultiTimescalePointMassEnv`` instance.
        num_episodes: Number of rollout episodes ``E``.
        horizon: Number of action steps ``T`` per episode.
        distractor_strength: Visual intensity of the moving exogenous distractor (>= 0).
        seed: PRNG seed for deterministic data generation.

    Returns:
        Dictionary containing:
          - ``states``: ``(E, T+1, 6)`` agent & fast-angle states
          - ``actions``: ``(E, T, 2)`` control actions
          - ``obs``: ``(E, T+1, 2, H, W)`` rendered frames with moving distractors
          - ``distractor_states``: ``(E, T+1, 4)`` exogenous distractor ``[dx, dy, dvx, dvy]``
          - ``fork_states_t``: ``(N_f, 6)`` fork anchor states
          - ``fork_obs_t``: ``(N_f, 2, H, W)`` fork anchor frames
          - ``fork_a1``: ``(N_f, 2)`` branch-1 actions
          - ``fork_a2``: ``(N_f, 2)`` branch-2 counterfactual actions (distinct from ``a1``)
          - ``fork_states_next_1`` / ``fork_states_next_2``: ``(N_f, 6)`` next states
          - ``fork_obs_next_1`` / ``fork_obs_next_2``: ``(N_f, 2, H, W)`` next frames
    """
    if num_episodes < 1 or horizon < 1:
        raise ValueError(f"num_episodes and horizon must be >= 1, got {num_episodes}, {horizon}")
    if distractor_strength < 0.0:
        raise ValueError(f"distractor_strength must be >= 0, got {distractor_strength}")

    gen = torch.Generator().manual_seed(seed)

    # 1. Roll out main trajectories with smooth actions and moving visual distractors
    states = [env.reset_states(num_episodes, generator=gen)]
    d_pos0 = (torch.rand((num_episodes, 2), generator=gen) * 1.8) - 0.9
    d_vel0 = (torch.rand((num_episodes, 2), generator=gen) * 0.8) - 0.4
    d_states = [torch.cat([d_pos0, d_vel0], dim=-1)]

    actions: list[torch.Tensor] = []
    a = (torch.rand((num_episodes, 2), generator=gen) * 2.0) - 1.0
    for _ in range(horizon):
        a = torch.clamp(
            0.7 * a + 0.5 * torch.randn((num_episodes, 2), generator=gen),
            -env.cfg.max_action,
            env.cfg.max_action,
        )
        actions.append(a)
        states.append(env.step(states[-1], a, generator=gen))
        d_states.append(_step_distractor(d_states[-1], generator=gen))

    states_t = torch.stack(states, dim=1)  # (E, T+1, 6)
    actions_t = torch.stack(actions, dim=1)  # (E, T, 2)
    d_states_t = torch.stack(d_states, dim=1)  # (E, T+1, 4)
    obs_t = _render_with_distractor(env, states_t, d_states_t[..., :2], distractor_strength)

    # 2. Generate paired counterfactual action forks (s_t, a_1 -> s'_{t+1}, a_2 -> s''_{t+1})
    num_fork_steps = min(horizon, 4)
    step_indices = torch.linspace(0, horizon - 1, steps=num_fork_steps).long()
    anchor_states = states_t[:, step_indices].reshape(-1, 6)  # (N_f, 6)
    anchor_d = d_states_t[:, step_indices].reshape(-1, 4)  # (N_f, 4)
    n_forks = anchor_states.shape[0]

    # Sample distinct counterfactual action pairs (a1, a2) with clear separation
    a1 = (torch.rand((n_forks, 2), generator=gen) * 2.0 - 1.0) * env.cfg.max_action
    rand_dir = F.normalize(torch.randn((n_forks, 2), generator=gen), dim=-1, eps=1e-6)
    step_mag = 0.8 + 1.0 * torch.rand((n_forks, 1), generator=gen)
    a2_cand = torch.clamp(a1 + step_mag * rand_dir, -env.cfg.max_action, env.cfg.max_action)
    too_close = torch.linalg.norm(a2_cand - a1, dim=-1, keepdim=True) < 0.5
    a2 = torch.where(too_close, torch.clamp(-a1, -env.cfg.max_action, env.cfg.max_action), a2_cand)

    # Advance both branches with IDENTICAL exogenous noise (theta jitter + distractor step)
    fork_seed = int(torch.randint(0, 2**30, (1,), generator=gen).item())
    gen_b1 = torch.Generator().manual_seed(fork_seed)
    gen_b2 = torch.Generator().manual_seed(fork_seed)
    next_states_1 = env.step(anchor_states, a1, generator=gen_b1)
    next_states_2 = env.step(anchor_states, a2, generator=gen_b2)
    next_d = _step_distractor(anchor_d, generator=gen)

    fork_obs_t = _render_with_distractor(env, anchor_states, anchor_d[:, :2], distractor_strength)
    fork_obs_next_1 = _render_with_distractor(env, next_states_1, next_d[:, :2], distractor_strength)
    fork_obs_next_2 = _render_with_distractor(env, next_states_2, next_d[:, :2], distractor_strength)

    return {
        "states": states_t,
        "actions": actions_t,
        "obs": obs_t,
        "distractor_states": d_states_t,
        "fork_states_t": anchor_states,
        "fork_obs_t": fork_obs_t,
        "fork_a1": a1,
        "fork_a2": a2,
        "fork_states_next_1": next_states_1,
        "fork_states_next_2": next_states_2,
        "fork_obs_next_1": fork_obs_next_1,
        "fork_obs_next_2": fork_obs_next_2,
    }


# ---------------------------------------------------------------------------
# 6. Training & Matched-Budget Benchmark
# ---------------------------------------------------------------------------


def train_semigroup_fork_model(
    model: SemigroupForkWorldModel,
    dataset: dict[str, torch.Tensor],
    steps: int = 80,
    batch_size: int = 24,
    fork_batch_size: int = 24,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    horizons: Sequence[int] = (1, 2, 4, 8),
    use_forks: bool = True,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train a :class:`SemigroupForkWorldModel` on a forked distractor dataset."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    obs = dataset["obs"]
    actions = dataset["actions"]
    num_episodes = obs.shape[0]
    eff_batch = min(batch_size, num_episodes)
    n_forks = dataset["fork_obs_t"].shape[0] if use_forks and "fork_obs_t" in dataset else 0
    eff_fork_batch = min(fork_batch_size, n_forks) if n_forks > 0 else 0

    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "loss": [],
        "pred_loss": [],
        "sigreg_loss": [],
        "semigroup_loss": [],
        "fork_loss": [],
        "slot_mask_loss": [],
    }

    model.train()
    for _ in range(steps):
        idx = torch.randperm(num_episodes, generator=gen)[:eff_batch]
        fork_batch: dict[str, torch.Tensor] | None = None
        if use_forks and eff_fork_batch > 0 and model.fork_weight > 0.0:
            f_idx = torch.randperm(n_forks, generator=gen)[:eff_fork_batch]
            fork_batch = {
                "obs_t": dataset["fork_obs_t"][f_idx],
                "a1": dataset["fork_a1"][f_idx],
                "a2": dataset["fork_a2"][f_idx],
                "obs_next_1": dataset["fork_obs_next_1"][f_idx],
                "obs_next_2": dataset["fork_obs_next_2"][f_idx],
            }

        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(
            obs[idx],
            actions[idx],
            fork_batch=fork_batch,
            horizons=horizons,
            generator=gen,
        )
        out["loss"].backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        for key in history:
            history[key].append(float(out[key].item()))

    return history


@torch.no_grad()
def evaluate_counterfactual_action_ranking(
    model: SemigroupForkWorldModel,
    env: MultiTimescalePointMassEnv,
    eval_data: dict[str, torch.Tensor],
    distractor_strength: float = 0.6,
    num_trials: int = 256,
    action_horizon: int = 4,
    seed: int = 123,
) -> float:
    """Measure counterfactual action ranking accuracy under visual distractors.

    From each evaluation state ``s_t`` (rendered with a moving visual distractor),
    samples a goal state ``s_goal`` (rendered with an independent distractor) and two
    distinct action sequences ``(A_1, A_2)``. Evaluates whether the world model's
    predicted latents correctly rank which action moves the agent closer to ``s_goal``.

    Returns:
        Accuracy in ``[0.0, 1.0]``.
    """
    was_training = model.training
    model.eval()
    try:
        gen = torch.Generator().manual_seed(seed)
        states_flat = eval_data["states"][:, 0]  # (E, 6)
        d_flat = eval_data["distractor_states"][:, 0, :2]  # (E, 2)
        n_avail = states_flat.shape[0]
        idx_start = torch.randint(0, n_avail, (num_trials,), generator=gen)
        idx_goal = torch.randint(0, n_avail, (num_trials,), generator=gen)

        s0 = states_flat[idx_start]
        d0 = d_flat[idx_start]
        goal_pos = (torch.rand((num_trials, 2), generator=gen) * 1.6) - 0.8
        s_goal = states_flat[idx_goal].clone()
        s_goal[:, 0:2] = goal_pos
        d_goal = (torch.rand((num_trials, 2), generator=gen) * 1.8) - 0.9

        to_goal = goal_pos - s0[:, 0:2]
        dir_goal = F.normalize(to_goal, dim=-1, eps=1e-6)
        noise_1 = 0.25 * torch.randn((num_trials, 2), generator=gen)
        base_a1 = torch.clamp(0.85 * dir_goal + noise_1, -env.cfg.max_action, env.cfg.max_action)

        rand_dir = F.normalize(torch.randn((num_trials, 2), generator=gen), dim=-1, eps=1e-6)
        base_a2 = torch.clamp(-0.6 * dir_goal + 0.6 * rand_dir, -env.cfg.max_action, env.cfg.max_action)

        swap = torch.rand((num_trials, 1), generator=gen) > 0.5
        a1_step = torch.where(swap, base_a2, base_a1)
        a2_step = torch.where(swap, base_a1, base_a2)

        a1_seq = a1_step.unsqueeze(1).expand(num_trials, action_horizon, 2)
        a2_seq = a2_step.unsqueeze(1).expand(num_trials, action_horizon, 2)

        s_cur_1, s_cur_2 = s0.clone(), s0.clone()
        for t in range(action_horizon):
            s_cur_1 = env.step(s_cur_1, a1_seq[:, t], generator=gen)
            s_cur_2 = env.step(s_cur_2, a2_seq[:, t], generator=gen)

        true_d1 = torch.linalg.norm(s_cur_1[:, 0:2] - s_goal[:, 0:2], dim=-1)
        true_d2 = torch.linalg.norm(s_cur_2[:, 0:2] - s_goal[:, 0:2], dim=-1)
        true_prefer_1 = true_d1 < true_d2

        obs_start = _render_with_distractor(env, s0, d0, distractor_strength)
        obs_goal = _render_with_distractor(env, s_goal, d_goal, distractor_strength)
        z0 = model.encode(obs_start)
        zg = model.encode(obs_goal)

        pred_1 = model.rollout_1step(z0, a1_seq)[:, -1]
        pred_2 = model.rollout_1step(z0, a2_seq)[:, -1]
        pred_d1 = torch.linalg.norm(pred_1 - zg, dim=-1)
        pred_d2 = torch.linalg.norm(pred_2 - zg, dim=-1)
        pred_prefer_1 = pred_d1 < pred_d2

        return float((pred_prefer_1 == true_prefer_1).float().mean().item())
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_world_model_suite(
    model: SemigroupForkWorldModel,
    env: MultiTimescalePointMassEnv,
    train_data: dict[str, torch.Tensor],
    eval_data: dict[str, torch.Tensor],
    distractor_strength: float = 0.6,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate LRC@8, semigroup associativity defect, counterfactual ranking, probes, and rank."""
    was_training = model.training
    model.eval()
    try:
        z_train = model.encode(train_data["obs"])  # (E_tr, T+1, D)
        z_eval = model.encode(eval_data["obs"])  # (E_ev, T+1, D)
        actions_eval = eval_data["actions"]  # (E_ev, T, A)
        horizon = actions_eval.shape[1]

        # 1. Multi-step LRC rollout error at h=1..H (1-step autoregressive AND direct jump)
        z_pred_1step = model.rollout_1step(z_eval[:, 0], actions_eval)
        z_pred_direct = model.rollout_direct(z_eval[:, 0], actions_eval)
        lrc_1step = latent_rollout_consistency(z_eval[:, 1:], z_pred_1step, include_start=False)
        lrc_direct = latent_rollout_consistency(z_eval[:, 1:], z_pred_direct, include_start=False)

        # 2. Semigroup associativity defect ||P_{4+4} - P_4 o P_4|| and ||P_8 - P_1^8||
        split_k = horizon // 2
        z_direct_H = model.predict(z_eval[:, 0], actions_eval)
        z_mid = model.predict(z_eval[:, 0], actions_eval[:, :split_k])
        z_comp_H = model.predict(z_mid, actions_eval[:, split_k:])
        sg_defect_mse = float(F.mse_loss(z_direct_H, z_comp_H).item())
        sg_defect_l2 = float(torch.linalg.norm(z_direct_H - z_comp_H, dim=-1).mean().item())
        # Scale-normalized semigroup defect relative to latent energy (mirrors LRC)
        z_var = float((z_eval[:, 1:] - z_eval[:, 1:].mean(dim=(0, 1), keepdim=True)).pow(2).sum(dim=-1).mean().item())
        sg_defect_norm = float(
            (z_direct_H - z_comp_H).pow(2).sum(dim=-1).mean().item() / (z_var + 1e-8)
        )
        direct_vs_1step_mse = float(F.mse_loss(z_pred_direct, z_pred_1step).item())

        # 3. Counterfactual action-sensitivity ranking accuracy under visual distractors
        cf_acc = evaluate_counterfactual_action_ranking(
            model,
            env,
            eval_data,
            distractor_strength=distractor_strength,
            num_trials=256,
            action_horizon=min(4, horizon),
            seed=seed + 77,
        )

        # 4. Linear state probes: controllable agent (x, y) vs exogenous distractor (dx, dy)
        agent_probe = fit_linear_state_probe(
            z_train,
            train_data["states"][..., :2],
            eval_latents=z_eval,
            eval_states=eval_data["states"][..., :2],
            feature_names=("x", "y"),
        )
        distractor_probe = fit_linear_state_probe(
            z_train,
            train_data["distractor_states"][..., :2],
            eval_latents=z_eval,
            eval_states=eval_data["distractor_states"][..., :2],
            feature_names=("dx", "dy"),
        )

        # 5. Representation health (effective rank)
        eff_rank = effective_rank(z_eval.reshape(-1, z_eval.shape[-1]))

        return {
            "lrc_h8": float(lrc_1step["final_lrc"]),
            "lrc_mean": float(lrc_1step["mean_lrc"]),
            "lrc_direct_h8": float(lrc_direct["final_lrc"]),
            "semigroup_defect_mse": sg_defect_mse,
            "semigroup_defect_l2": sg_defect_l2,
            "semigroup_defect_norm": sg_defect_norm,
            "direct_vs_1step_mse": direct_vs_1step_mse,
            "counterfactual_ranking_acc": cf_acc,
            "agent_xy_r2": float(agent_probe["mean_r2"]),
            "distractor_xy_r2": float(distractor_probe["mean_r2"]),
            "distractor_suppression_gap": float(agent_probe["mean_r2"] - distractor_probe["mean_r2"]),
            "effective_rank": eff_rank,
        }
    finally:
        if was_training:
            model.train()


def benchmark_semigroup_fork_vs_standard(
    seed: int = 42,
    num_train_episodes: int = 48,
    num_eval_episodes: int = 24,
    horizon: int = 8,
    steps: int = 55,
    distractor_strength: float = 0.6,
) -> dict[str, Any]:
    """Matched-budget benchmark: Standard 1-Step JEPA vs Semigroup-Fork JEPA vs Causal-Slot ablation.

    Trains three matched-budget world models on identical trajectories with strong moving
    visual distractors (``distractor_strength=0.6``) and evaluates:
      - Multi-step LRC rollout drift at ``h=8``
      - Semigroup associativity defect ``||P_{4+4} - P_4 o P_4||``
      - Action-sensitivity counterfactual ranking accuracy under visual distractors
      - Linear state probe ``R^2`` on controllable agent ``(x, y)`` vs distractor ``(dx, dy)``

    Args:
        seed: Master seed for full determinism.
        num_train_episodes: Offline training trajectories.
        num_eval_episodes: Held-out evaluation trajectories.
        horizon: Rollout evaluation horizon (default ``8``).
        steps: Matched gradient update steps per model.
        distractor_strength: Visual distractor intensity.

    Returns:
        Dictionary containing metrics for ``standard_1step_jepa``, ``semigroup_fork_jepa``,
        ``causal_slot_jepa``, and summary ``comparisons``.
    """
    env = MultiTimescalePointMassEnv()
    train_data = collect_forked_distractor_dataset(
        env,
        num_episodes=num_train_episodes,
        horizon=horizon,
        distractor_strength=distractor_strength,
        seed=seed,
    )
    eval_data = collect_forked_distractor_dataset(
        env,
        num_episodes=num_eval_episodes,
        horizon=horizon,
        distractor_strength=distractor_strength,
        seed=seed + 1000,
    )

    # 1. Baseline: Standard 1-Step JEPA (SIGReg only, no semigroup composition, no Fork contrast)
    torch.manual_seed(seed)
    standard_model = SemigroupForkWorldModel(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.10,
        semigroup_weight=0.0,
        fork_weight=0.0,
        use_causal_slots=False,
    )
    train_semigroup_fork_model(
        standard_model,
        train_data,
        steps=steps,
        batch_size=16,
        lr=4.5e-3,
        horizons=(1,),
        use_forks=False,
        seed=seed + 1,
    )
    standard_metrics = evaluate_world_model_suite(
        standard_model,
        env,
        train_data,
        eval_data,
        distractor_strength=distractor_strength,
        seed=seed,
    )

    # 2. Semigroup-Fork World Model (SG-JEPA + Fork-JEPA + SIGReg)
    torch.manual_seed(seed)
    sg_fork_model = SemigroupForkWorldModel(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.10,
        semigroup_weight=3.0,
        fork_weight=0.8,
        fork_margin_scale=0.25,
        use_causal_slots=False,
    )
    train_semigroup_fork_model(
        sg_fork_model,
        train_data,
        steps=steps,
        batch_size=16,
        fork_batch_size=12,
        lr=4.5e-3,
        horizons=(1, 2, 4, 8),
        use_forks=True,
        seed=seed + 1,
    )
    sg_fork_metrics = evaluate_world_model_suite(
        sg_fork_model,
        env,
        train_data,
        eval_data,
        distractor_strength=distractor_strength,
        seed=seed,
    )

    # 3. Causal-Slot Ablation (C-JEPA Slot Attention + Object Masking + SG-JEPA + Fork-JEPA + SIGReg)
    torch.manual_seed(seed)
    causal_slot_model = SemigroupForkWorldModel(
        in_channels=2,
        latent_dim=16,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.10,
        semigroup_weight=3.0,
        fork_weight=0.8,
        fork_margin_scale=0.25,
        slot_mask_weight=0.2,
        use_causal_slots=True,
        num_slots=4,
        slot_dim=16,
        slot_iters=2,
    )
    train_semigroup_fork_model(
        causal_slot_model,
        train_data,
        steps=steps,
        batch_size=16,
        fork_batch_size=12,
        lr=4.5e-3,
        horizons=(1, 2, 4, 8),
        use_forks=True,
        seed=seed + 1,
    )
    causal_slot_metrics = evaluate_world_model_suite(
        causal_slot_model,
        env,
        train_data,
        eval_data,
        distractor_strength=distractor_strength,
        seed=seed,
    )

    # Summary comparisons
    lrc_reduction_ratio = standard_metrics["lrc_h8"] / max(sg_fork_metrics["lrc_h8"], 1e-8)
    sg_defect_reduction_ratio = standard_metrics["semigroup_defect_mse"] / max(
        sg_fork_metrics["semigroup_defect_mse"], 1e-8
    )
    direct_vs_1step_ratio = standard_metrics["direct_vs_1step_mse"] / max(
        sg_fork_metrics["direct_vs_1step_mse"], 1e-8
    )
    cf_acc_gain = (
        sg_fork_metrics["counterfactual_ranking_acc"]
        - standard_metrics["counterfactual_ranking_acc"]
    )
    distractor_gap_gain = (
        sg_fork_metrics["distractor_suppression_gap"]
        - standard_metrics["distractor_suppression_gap"]
    )

    return {
        "standard_1step_jepa": standard_metrics,
        "semigroup_fork_jepa": sg_fork_metrics,
        "causal_slot_jepa": causal_slot_metrics,
        "comparisons": {
            "lrc_h8_reduction_factor": float(lrc_reduction_ratio),
            "semigroup_defect_reduction_factor": float(sg_defect_reduction_ratio),
            "direct_vs_1step_reduction_factor": float(direct_vs_1step_ratio),
            "counterfactual_ranking_acc_gain": float(cf_acc_gain),
            "distractor_suppression_gap_gain": float(distractor_gap_gain),
        },
    }
