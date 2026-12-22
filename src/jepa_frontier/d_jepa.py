"""D-JEPA: A Decision-Aligned Latent World Model.

Reference:
    Shuaijun Liu, Chengyu Wu, Qifu Wen, Feiyang You, Chenglong Zhang,
    Shuyang Hao, Xi Lin, and Ningxin Su (Sep 21, 2026).
    "D-JEPA: A Decision-Aligned Latent World Model."
    arXiv:2609.24749.

Key ideas implemented in this module:
  1. **Decision-local prediction gap** (``measure_decision_local_gap``):
     Global correlation between predicted and realized costs can stay high
     (e.g., > 0.90) while ranking fidelity collapses inside the top-k shortlist
     of candidates actually competing for execution.
  2. **Bounded permutation-equivariant alignment operator**
     (``DecisionAlignmentOperator``):
     A Set-Transformer (self-attention over candidates with NO positional
     encoding) taking goal-relative latent features together with within-set
     normalized cost and tie-safe ordinal rank:
         ``[z_pred - z_goal, native_cost_norm, native_rank_norm]``
     It predicts a bounded additive correction
         ``delta = epsilon * tanh(raw) in [-epsilon, +epsilon]``,
     yielding ``aligned_costs = native_costs + delta``.
     By Proposition 2, any native winner separated from all alternatives by
     more than ``2 * epsilon`` can never be overturned regardless of weights.
  3. **Decision-local alignment loss** (``compute_decision_alignment_loss``):
     Pairwise logistic ranking loss over counterfactual executed outcomes
     ``realized_costs`` with extra weight concentrated on the competing top-k
     shortlist, combined with a temperature-scaled listwise softmax term.
  4. **Rescoring & action-selection wrapper** (``DJEPARescorer``):
     Convenience interface providing ``fit_counterfactual``,
     ``rescore_candidates``, and ``select_best_action``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecisionAlignmentOutput(NamedTuple):
    """Structured output returned by :class:`DecisionAlignmentOperator`.

    Attributes:
        aligned_costs: Decision-aligned candidate costs ``native_costs + delta``.
        delta: Bounded per-candidate corrections strictly in ``[-epsilon, +epsilon]``.
    """

    aligned_costs: torch.Tensor
    delta: torch.Tensor


def _average_rank_normalized(values: torch.Tensor) -> torch.Tensor:
    """Compute tie-safe average ranks normalized to ``[0, 1]`` along ``dim=-1``.

    Uses pairwise comparisons rather than ``argsort`` so exact ties receive the
    identical mid-rank, guaranteeing strict permutation equivariance even under
    degenerate or tied cost profiles.

    Args:
        values: Cost tensor of shape ``(..., K)`` where lower is better.

    Returns:
        Normalized ordinal ranks of shape ``(..., K)`` with ``0.0`` for the
        lowest cost and ``1.0`` for the highest cost (``0.0`` when ``K == 1``).
    """
    k = values.shape[-1]
    if k <= 1:
        return torch.zeros_like(values)
    diff = values.unsqueeze(-1) - values.unsqueeze(-2)  # (..., K, K)
    less_count = (diff > 0).to(values.dtype).sum(dim=-1)
    eq_count = (diff == 0).to(values.dtype).sum(dim=-1)
    avg_rank = less_count + 0.5 * (eq_count - 1.0)
    return avg_rank / float(k - 1)


def _less_than_rank(values: torch.Tensor) -> torch.Tensor:
    """Count strictly smaller elements along ``dim=-1`` (permutation-equivariant)."""
    diff = values.unsqueeze(-1) - values.unsqueeze(-2)  # (..., K, K)
    return (diff > 0).sum(dim=-1)


class _SetAttentionBlock(nn.Module):
    """Pre-LN Set-Transformer self-attention block with NO positional encoding."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        ffn_dim = hidden_dim * mlp_ratio
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class DecisionAlignmentOperator(nn.Module):
    """Bounded, permutation-equivariant Set-Transformer alignment operator.

    Jointly reasons over a competing set of ``K`` candidate futures using
    goal-relative latent differences and within-set ordinal evidence, outputting
    bounded additive refinements ``delta`` to the pretrained world model's
    native costs:
        ``aligned_costs = native_costs + epsilon * tanh(raw)``.

    Proposition 2 guarantee:
        Because ``|delta_i| <= epsilon`` for every candidate ``i``, any native
        minimum ``i*`` satisfying ``c_{i*} + 2 * epsilon < c_j`` for all
        ``j != i*`` can never be overturned by this operator regardless of its
        parameter values.

    Args:
        latent_dim: Dimensionality ``D`` of predicted and goal latents.
        hidden_dim: Set-Transformer token width (must be divisible by ``num_heads``).
        num_heads: Number of self-attention heads per Set-Transformer block.
        num_layers: Number of Set-Transformer self-attention layers (default ``2``).
        epsilon: Strict correction bound ``|delta| <= epsilon`` (default ``0.2``).
        mlp_ratio: Expansion ratio of each block's feed-forward sublayer.
        dropout: Dropout probability inside attention/FFN layers (default ``0.0``).
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        epsilon: float = 0.2,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by positive num_heads ({num_heads})."
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        if epsilon < 0.0:
            raise ValueError(f"epsilon must be non-negative, got {epsilon}.")

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.epsilon = float(epsilon)

        in_dim = latent_dim + 2  # [z_pred - z_goal, native_cost_norm, native_rank_norm]
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                _SetAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Keep initial perturbations small while preserving step-1 gradient flow.
        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.1)
        nn.init.zeros_(self.head[-1].bias)

    @property
    def margin_guarantee(self) -> float:
        """Minimum native cost gap ``2 * epsilon`` that cannot be overturned (Prop. 2)."""
        return 2.0 * self.epsilon

    def build_descriptors(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
    ) -> torch.Tensor:
        """Construct permutation-equivariant candidate descriptors ``(B, K, D + 2)``."""
        if z_pred.ndim != 3:
            raise ValueError(f"z_pred must have shape (B, K, D), got {tuple(z_pred.shape)}.")
        bsz, num_cand, dim = z_pred.shape
        if dim != self.latent_dim:
            raise ValueError(
                f"Expected z_pred latent dim {self.latent_dim}, got {dim}."
            )
        if z_goal.ndim == 3 and z_goal.shape[1] == 1:
            z_goal = z_goal.squeeze(1)
        if z_goal.ndim != 2 or z_goal.shape != (bsz, dim):
            raise ValueError(
                f"z_goal must have shape ({bsz}, {dim}), got {tuple(z_goal.shape)}."
            )
        if native_costs.ndim != 2 or native_costs.shape != (bsz, num_cand):
            raise ValueError(
                f"native_costs must have shape ({bsz}, {num_cand}), got {tuple(native_costs.shape)}."
            )

        goal_rel = z_pred - z_goal.unsqueeze(1)
        cost_mean = native_costs.mean(dim=-1, keepdim=True)
        cost_std = native_costs.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        native_cost_norm = (native_costs - cost_mean) / cost_std
        native_rank_norm = _average_rank_normalized(native_costs).detach()

        return torch.cat(
            [
                goal_rel,
                native_cost_norm.unsqueeze(-1),
                native_rank_norm.unsqueeze(-1),
            ],
            dim=-1,
        )

    def forward(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
    ) -> DecisionAlignmentOutput:
        """Compute bounded, permutation-equivariant cost refinements.

        Args:
            z_pred: Predicted candidate future latents of shape ``(B, K, D)``.
            z_goal: Goal latent embeddings of shape ``(B, D)``.
            native_costs: Pretrained world-model costs of shape ``(B, K)`` (lower is better).

        Returns:
            :class:`DecisionAlignmentOutput` with ``aligned_costs`` and ``delta``,
            both of shape ``(B, K)``.
        """
        descriptors = self.build_descriptors(z_pred, z_goal, native_costs)
        h = self.encoder(descriptors)
        for block in self.blocks:
            h = block(h)
        raw = self.head(h).squeeze(-1)
        delta = self.epsilon * torch.tanh(raw)
        aligned_costs = native_costs + delta
        return DecisionAlignmentOutput(aligned_costs=aligned_costs, delta=delta)


def compute_decision_alignment_loss(
    aligned_costs: torch.Tensor,
    realized_costs: torch.Tensor,
    temperature: float = 0.5,
    *,
    top_focus: int | None = 4,
    local_weight: float = 3.0,
    listwise_weight: float = 0.25,
) -> torch.Tensor:
    """Compute decision-local pairwise + listwise ranking loss.

    Trains ``aligned_costs`` to match the ordinal ranking of counterfactual
    executed outcomes ``realized_costs`` (where lower is better), placing extra
    weight on pairs involving the top-ranked competing candidates where the
    decision-local prediction gap occurs.

    Args:
        aligned_costs: Predicted aligned costs of shape ``(B, K)`` (or ``(K,)``).
        realized_costs: Executed outcome costs of matching shape.
        temperature: Positive logistic/softmax temperature scaling cost margins.
        top_focus: Shortlist size defining decision-local candidates. If ``None``,
            all pairs receive uniform weight.
        local_weight: Extra weight multiplier for pairs inside the decision-local
            shortlist (union of detached predicted top-k and realized top-k).
        listwise_weight: Coefficient for the complementary listwise soft-selection
            cross-entropy term targeting the realized minimum.

    Returns:
        Scalar loss tensor suitable for backpropagation.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if aligned_costs.shape != realized_costs.shape:
        raise ValueError(
            f"aligned_costs shape {tuple(aligned_costs.shape)} must match "
            f"realized_costs shape {tuple(realized_costs.shape)}."
        )
    if aligned_costs.ndim == 1:
        aligned_costs = aligned_costs.unsqueeze(0)
        realized_costs = realized_costs.unsqueeze(0)
    elif aligned_costs.ndim != 2:
        raise ValueError(
            f"Expected 1D or 2D cost tensors, got shape {tuple(aligned_costs.shape)}."
        )

    _, num_cand = aligned_costs.shape
    if num_cand < 2:
        return aligned_costs.sum() * 0.0

    # Pair (i, j) is active iff candidate i achieved a strictly lower realized cost than j.
    realized_diff = realized_costs.unsqueeze(-1) - realized_costs.unsqueeze(-2)  # (B, K, K)
    valid_pairs = realized_diff < 0.0

    if valid_pairs.any():
        aligned_diff = aligned_costs.unsqueeze(-1) - aligned_costs.unsqueeze(-2)
        pair_losses = F.softplus(aligned_diff / temperature)

        weights = valid_pairs.to(aligned_costs.dtype)
        if top_focus is not None and top_focus > 0 and local_weight > 0.0:
            k_eff = min(int(top_focus), num_cand)
            pred_local = _less_than_rank(aligned_costs.detach()) < k_eff  # (B, K)
            real_local = _less_than_rank(realized_costs.detach()) < k_eff  # (B, K)
            in_local = pred_local | real_local
            both_local = in_local.unsqueeze(-1) & in_local.unsqueeze(-2)
            either_local = in_local.unsqueeze(-1) | in_local.unsqueeze(-2)
            focus_mult = torch.ones_like(weights)
            focus_mult = torch.where(either_local, 1.0 + 0.5 * local_weight, focus_mult)
            focus_mult = torch.where(both_local, 1.0 + local_weight, focus_mult)
            weights = weights * focus_mult

        pairwise_loss = (pair_losses * weights).sum() / weights.sum().clamp_min(1e-8)
    else:
        pairwise_loss = aligned_costs.sum() * 0.0

    if listwise_weight > 0.0:
        target_probs = F.softmax(-realized_costs.detach() / temperature, dim=-1)
        log_pred_probs = F.log_softmax(-aligned_costs / temperature, dim=-1)
        listwise_loss = -(target_probs * log_pred_probs).sum(dim=-1).mean()
        return pairwise_loss + listwise_weight * listwise_loss

    return pairwise_loss


def _to_numpy_2d(values: torch.Tensor | np.ndarray, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().to(torch.float64).numpy()
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}.")
    return arr


def _average_ranks_1d(x: np.ndarray) -> np.ndarray:
    """Compute tie-aware average ranks for a 1D numpy array."""
    n = x.shape[0]
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware Spearman rank correlation returning NaN if either vector is constant."""
    if x.shape[0] < 2:
        return float("nan")
    rx = _average_ranks_1d(x)
    ry = _average_ranks_1d(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(rx * ry) / denom)


def _nanmean_or_zero(vals: list[float]) -> float:
    finite = [v for v in vals if np.isfinite(v)]
    if not finite:
        return 0.0
    return float(np.mean(finite))


def measure_decision_local_gap(
    native_costs: torch.Tensor | np.ndarray,
    realized_costs: torch.Tensor | np.ndarray,
    top_k: int = 4,
    *,
    success_labels: torch.Tensor | np.ndarray | None = None,
) -> dict[str, float | int]:
    """Quantify the decision-local prediction gap between predicted and realized costs.

    Compares global Spearman rank correlation across all ``K`` candidates against
    Spearman rank correlation restricted to the ``top_k`` lowest predicted-cost
    candidates (the shortlist competing for execution).

    Args:
        native_costs: Predicted costs of shape ``(B, K)`` or ``(K,)`` (lower is better).
        realized_costs: Counterfactual executed costs of matching shape.
        top_k: Shortlist size for decision-local ranking evaluation (default ``4``).
        success_labels: Optional binary labels ``{0, 1}`` of matching shape. If
            provided, ``success_rate`` measures execution success of the chosen
            candidate; otherwise it equals ``optimal_rate``.

    Returns:
        Dictionary containing:
            - ``global_spearman``: Mean within-start Spearman correlation across all ``K``.
            - ``top_k_spearman``: Mean within-start Spearman correlation on top-``k`` native.
            - ``gap``: ``global_spearman - top_k_spearman``.
            - ``top_1_regret``: Mean ``realized[argmin(native)] - min(realized)``.
            - ``optimal_rate``: Fraction of starts selecting a realized-optimal candidate.
            - ``success_rate``: Fraction of starts selecting a succeeding (or optimal) candidate.
            - ``top_k_inversion_rate``: Fraction of strictly ordered native pairs in top-``k``
              whose realized order is inverted.
            - ``top_k``: Effective shortlist size ``min(top_k, K)``.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    native = _to_numpy_2d(native_costs, "native_costs")
    realized = _to_numpy_2d(realized_costs, "realized_costs")
    if native.shape != realized.shape:
        raise ValueError(
            f"native_costs shape {native.shape} must match realized_costs shape {realized.shape}."
        )
    success_arr: np.ndarray | None = None
    if success_labels is not None:
        success_arr = _to_numpy_2d(success_labels, "success_labels")
        if success_arr.shape != native.shape:
            raise ValueError(
                f"success_labels shape {success_arr.shape} must match costs shape {native.shape}."
            )

    bsz, num_cand = native.shape
    k_eff = min(int(top_k), num_cand)

    global_corrs: list[float] = []
    topk_corrs: list[float] = []
    regrets: list[float] = []
    optimal_flags: list[float] = []
    success_flags: list[float] = []
    inversion_rates: list[float] = []

    for b in range(bsz):
        nat = native[b]
        real = realized[b]

        global_corrs.append(_spearman_1d(nat, real))

        top_idx = np.argsort(nat, kind="stable")[:k_eff]
        topk_corrs.append(_spearman_1d(nat[top_idx], real[top_idx]))

        chosen = int(np.argmin(nat))
        best_real = float(np.min(real))
        regrets.append(float(real[chosen] - best_real))
        is_opt = 1.0 if real[chosen] <= best_real + 1e-9 else 0.0
        optimal_flags.append(is_opt)
        if success_arr is not None:
            success_flags.append(float(success_arr[b, chosen]))
        else:
            success_flags.append(is_opt)

        # Pair inversion rate within the top-k native shortlist.
        total_pairs = 0
        inverted_pairs = 0
        for ii in range(k_eff):
            for jj in range(ii + 1, k_eff):
                a, c = top_idx[ii], top_idx[jj]
                if nat[a] < nat[c] and real[a] != real[c]:
                    total_pairs += 1
                    if real[a] > real[c]:
                        inverted_pairs += 1
        if total_pairs > 0:
            inversion_rates.append(inverted_pairs / float(total_pairs))

    global_spearman = _nanmean_or_zero(global_corrs)
    top_k_spearman = _nanmean_or_zero(topk_corrs)

    return {
        "global_spearman": global_spearman,
        "top_k_spearman": top_k_spearman,
        "gap": global_spearman - top_k_spearman,
        "top_1_regret": float(np.mean(regrets)),
        "optimal_rate": float(np.mean(optimal_flags)),
        "success_rate": float(np.mean(success_flags)),
        "top_k_inversion_rate": _nanmean_or_zero(inversion_rates),
        "top_k": k_eff,
    }


class DJEPARescorer:
    """High-level wrapper for counterfactual training and candidate rescoring.

    Wraps a :class:`DecisionAlignmentOperator` with convenient utilities to fit
    on counterfactual execution rollouts, rescore candidate sets, and pick the
    decision-aligned action.

    Args:
        operator: Optional preconstructed :class:`DecisionAlignmentOperator`.
        latent_dim: Required when ``operator`` is ``None`` to construct a default operator.
        hidden_dim: Hidden width when constructing a default operator.
        num_heads: Attention heads when constructing a default operator.
        num_layers: Set-Transformer layers when constructing a default operator.
        epsilon: Correction bound when constructing a default operator.
        lr: Default learning rate for :meth:`fit_counterfactual`.
        weight_decay: Default AdamW weight decay for :meth:`fit_counterfactual`.
        temperature: Default temperature for :func:`compute_decision_alignment_loss`.
        device: Optional target device for the operator and input tensors.
    """

    def __init__(
        self,
        operator: DecisionAlignmentOperator | None = None,
        *,
        latent_dim: int | None = None,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        epsilon: float = 0.2,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        temperature: float = 0.5,
        device: str | torch.device | None = None,
    ) -> None:
        if operator is None:
            if latent_dim is None:
                raise ValueError("Provide either `operator` or `latent_dim`.")
            operator = DecisionAlignmentOperator(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                epsilon=epsilon,
            )
        self.operator = operator
        self.device = (
            torch.device(device)
            if device is not None
            else next(self.operator.parameters()).device
        )
        self.operator.to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature

    def _prepare_batch(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        unbatched = z_pred.ndim == 2
        if unbatched:
            z_pred = z_pred.unsqueeze(0)
            z_goal = z_goal.unsqueeze(0)
            native_costs = native_costs.unsqueeze(0)
        dtype = next(self.operator.parameters()).dtype
        return (
            z_pred.to(device=self.device, dtype=dtype),
            z_goal.to(device=self.device, dtype=dtype),
            native_costs.to(device=self.device, dtype=dtype),
            unbatched,
        )

    def fit_counterfactual(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
        realized_costs: torch.Tensor,
        *,
        epochs: int = 80,
        batch_size: int = 32,
        lr: float | None = None,
        weight_decay: float | None = None,
        temperature: float | None = None,
        top_focus: int | None = 4,
        local_weight: float = 3.0,
        listwise_weight: float = 0.25,
        grad_clip: float = 1.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Train the alignment operator on counterfactual candidate outcomes.

        Args:
            z_pred: Predicted candidate latents of shape ``(N, K, D)``.
            z_goal: Goal latents of shape ``(N, D)``.
            native_costs: Native world-model costs of shape ``(N, K)``.
            realized_costs: Counterfactual executed outcome costs of shape ``(N, K)``.
            epochs: Number of full passes over the dataset.
            batch_size: Mini-batch size.
            lr: Optional override for AdamW learning rate.
            weight_decay: Optional override for AdamW weight decay.
            temperature: Optional override for ranking-loss temperature.
            top_focus: Decision-local shortlist size emphasized in pairwise loss.
            local_weight: Extra weight multiplier for shortlist pairs.
            listwise_weight: Weight of the listwise soft-selection term.
            grad_clip: Maximum gradient norm (``<= 0`` disables clipping).
            seed: Optional RNG seed for deterministic batch shuffling.

        Returns:
            Dictionary containing per-epoch ``loss`` history and ``before`` /
            ``after`` metrics from :func:`measure_decision_local_gap`.
        """
        dtype = next(self.operator.parameters()).dtype
        zp = z_pred.to(device=self.device, dtype=dtype)
        zg = z_goal.to(device=self.device, dtype=dtype)
        nc = native_costs.to(device=self.device, dtype=dtype)
        rc = realized_costs.to(device=self.device, dtype=dtype)

        num_samples = zp.shape[0]
        if num_samples == 0:
            raise ValueError("Cannot fit on an empty counterfactual dataset.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}.")

        temp = self.temperature if temperature is None else temperature
        metric_k = top_focus if (top_focus is not None and top_focus > 0) else 4
        before = measure_decision_local_gap(nc, rc, top_k=metric_k)

        optimizer = torch.optim.AdamW(
            self.operator.parameters(),
            lr=self.lr if lr is None else lr,
            weight_decay=self.weight_decay if weight_decay is None else weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        loss_history: list[float] = []
        self.operator.train()
        for _ in range(epochs):
            perm = torch.randperm(num_samples, generator=generator).to(self.device)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, num_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                out = self.operator(zp[idx], zg[idx], nc[idx])
                loss = compute_decision_alignment_loss(
                    out.aligned_costs,
                    rc[idx],
                    temperature=temp,
                    top_focus=top_focus,
                    local_weight=local_weight,
                    listwise_weight=listwise_weight,
                )
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.operator.parameters(), grad_clip)
                optimizer.step()
                bsz = idx.numel()
                epoch_loss += float(loss.detach().item()) * bsz
                seen += bsz
            scheduler.step()
            loss_history.append(epoch_loss / float(max(seen, 1)))

        self.operator.eval()
        with torch.no_grad():
            final_aligned = self.operator(zp, zg, nc).aligned_costs
        after = measure_decision_local_gap(final_aligned, rc, top_k=metric_k)

        return {
            "loss": loss_history,
            "before": before,
            "after": after,
        }

    def rescore_candidates(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
    ) -> DecisionAlignmentOutput:
        """Rescore candidate futures without modifying model gradients.

        Supports both batched ``(B, K, D)`` and unbatched ``(K, D)`` inputs.
        """
        zp, zg, nc, unbatched = self._prepare_batch(z_pred, z_goal, native_costs)
        was_training = self.operator.training
        self.operator.eval()
        try:
            with torch.no_grad():
                out = self.operator(zp, zg, nc)
        finally:
            if was_training:
                self.operator.train()
        if unbatched:
            return DecisionAlignmentOutput(
                aligned_costs=out.aligned_costs.squeeze(0),
                delta=out.delta.squeeze(0),
            )
        return out

    def select_best_action(
        self,
        candidate_actions: torch.Tensor | np.ndarray | Sequence[Any],
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        native_costs: torch.Tensor,
        *,
        return_scores: bool = False,
    ) -> Any:
        """Select the action achieving minimum decision-aligned cost.

        Args:
            candidate_actions: Candidate actions of shape ``(B, K, ...)`` (batched)
                or ``(K, ...)`` / length-``K`` sequence (unbatched).
            z_pred: Predicted candidate latents ``(B, K, D)`` or ``(K, D)``.
            z_goal: Goal latents ``(B, D)`` or ``(D,)``.
            native_costs: Native costs ``(B, K)`` or ``(K,)``.
            return_scores: If ``True``, return ``(action, indices, aligned_costs, delta)``.

        Returns:
            Selected action(s), or a 4-tuple when ``return_scores=True``.
        """
        out = self.rescore_candidates(z_pred, z_goal, native_costs)
        aligned = out.aligned_costs
        delta = out.delta
        best_idx = aligned.argmin(dim=-1)

        if aligned.ndim == 1:
            idx_int = int(best_idx.item())
            selected: Any = candidate_actions[idx_int]
        else:
            bsz = aligned.shape[0]
            if isinstance(candidate_actions, torch.Tensor):
                idx_cpu = best_idx.to(candidate_actions.device)
                batch_idx = torch.arange(bsz, device=candidate_actions.device)
                selected = candidate_actions[batch_idx, idx_cpu]
            elif isinstance(candidate_actions, np.ndarray):
                idx_np = best_idx.detach().cpu().numpy()
                selected = candidate_actions[np.arange(bsz), idx_np]
            else:
                idx_list = best_idx.detach().cpu().tolist()
                selected = [candidate_actions[b][idx_list[b]] for b in range(bsz)]

        if return_scores:
            return selected, best_idx, aligned, delta
        return selected
