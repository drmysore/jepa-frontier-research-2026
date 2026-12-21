"""Time-to-Goal JEPA (T2G) Metric & Faithful Latent World Model Diagnostics (LRC & Probes).

References:
    1. Time-to-Goal JEPA (Nov 2026). arXiv:2611.05847.
       Learns a lightweight asymmetric temporal distance head ``d_theta(z_a, z_b) >= 0``
       on frozen latent trajectories via margin ranking loss on temporal triples
       ``(z_t, z_{t + delta_near}, z_{t + delta_far})`` with ``delta_near < delta_far``,
       requiring zero rewards, actions, or policy labels.
    2. Faithful Latent World Models & Latent Rollout Consistency (Oct 2026). arXiv:2610.37588.
       Evaluates multi-step equivariance defect (LRC) between true environment
       transitions encoded into latent space and autoregressive latent rollouts,
       together with closed-form ridge linear state probes for per-dimension R^2.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


POINT_MASS_STATE_NAMES: tuple[str, ...] = (
    "x",
    "y",
    "vx",
    "vy",
    "cos_theta",
    "sin_theta",
)


class TimeToGoalMetric(nn.Module):
    """Lightweight asymmetric temporal distance head ``d_theta(z_a, z_b) >= 0`` (T2G-JEPA).

    Takes ordered pairs ``(z_a, z_b)`` and builds asymmetric directional features
    ``[z_a, z_b, z_b - z_a]`` mapped through an MLP with a smooth non-negative
    ``softplus`` output.

    Args:
        latent_dim: Dimensionality ``D`` of the frozen latent embeddings.
        hidden_dim: Hidden width of the distance head MLP.
    """

    def __init__(self, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(3 * latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Compute non-negative asymmetric temporal distance ``d_theta(z_a, z_b)``.

        Args:
            z_a: Source latents of shape ``(..., D)``.
            z_b: Target latents of shape ``(..., D)``.

        Returns:
            Non-negative distances of shape ``(...)``.
        """
        if z_a.shape != z_b.shape:
            raise ValueError(
                f"Expected z_a and z_b to have identical shapes, got {tuple(z_a.shape)} vs {tuple(z_b.shape)}"
            )
        if z_a.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected last dim {self.latent_dim}, got {z_a.shape[-1]}"
            )
        orig_shape = z_a.shape[:-1]
        za = z_a.reshape(-1, self.latent_dim)
        zb = z_b.reshape(-1, self.latent_dim)
        feats = torch.cat([za, zb, zb - za], dim=-1)
        dist = F.softplus(self.net(feats)).squeeze(-1)
        return dist.reshape(orig_shape)

    def margin_ranking_loss(
        self,
        z_anchor: torch.Tensor,
        z_near: torch.Tensor,
        z_far: torch.Tensor,
        margin: float = 0.2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute temporal margin ranking loss on ``(z_anchor, z_near, z_far)`` triples.

        Enforces ``d_theta(z_anchor, z_near) + margin <= d_theta(z_anchor, z_far)``.

        Returns:
            Tuple ``(loss, d_near, d_far)``.
        """
        d_near = self.forward(z_anchor, z_near)
        d_far = self.forward(z_anchor, z_far)
        loss = F.relu(d_near - d_far + margin).mean()
        return loss, d_near, d_far


def sample_temporal_triples(
    latents: torch.Tensor,
    num_triples: int,
    max_delta: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample temporal triples ``(z_t, z_{t + delta_near}, z_{t + delta_far})`` with ``delta_near < delta_far``.

    Args:
        latents: Frozen latent trajectories of shape ``(E, T, D)`` with ``T >= 3``.
        num_triples: Number of triples to sample.
        max_delta: Optional cap on ``delta_far`` (must be ``>= 2`` if given).
        generator: Optional PRNG generator for reproducibility.

    Returns:
        Tuple ``(z_anchor, z_near, z_far)``, each of shape ``(num_triples, D)``.
    """
    if latents.ndim != 3:
        raise ValueError(f"Expected latents of shape (E, T, D), got {tuple(latents.shape)}")
    num_episodes, seq_len, _ = latents.shape
    if seq_len < 3:
        raise ValueError(f"Trajectory length T must be >= 3 to form triples, got {seq_len}")
    if max_delta is not None and max_delta < 2:
        raise ValueError(f"max_delta must be >= 2 when specified, got {max_delta}")

    device = latents.device
    ep_idx = torch.randint(0, num_episodes, (num_triples,), generator=generator, device=device)

    if max_delta is None or max_delta >= seq_len - 1:
        # Sample 3 distinct sorted time indices t < t_near < t_far in [0, seq_len - 1]
        # Draw t in [0, seq_len - 3], then two distinct offsets from remaining horizon.
        # Uniformly sampling 3 distinct indices via random keys guarantees exact ordering.
        rand_scores = torch.rand((num_triples, seq_len), generator=generator, device=device)
        chosen = torch.topk(rand_scores, k=3, dim=1, largest=False).indices
        chosen, _ = torch.sort(chosen, dim=1)
        t_idx = chosen[:, 0]
        near_idx = chosen[:, 1]
        far_idx = chosen[:, 2]
    else:
        # Anchor t in [0, seq_len - 3]; upper offset cap = min(max_delta, seq_len - 1 - t)
        t_idx = torch.randint(0, seq_len - 2, (num_triples,), generator=generator, device=device)
        avail = torch.clamp(seq_len - 1 - t_idx, max=max_delta)  # >= 2
        # Sample delta_far in [2, avail], then delta_near in [1, delta_far - 1]
        u1 = torch.rand((num_triples,), generator=generator, device=device)
        delta_far = 2 + torch.floor(u1 * (avail - 1).float()).long()
        u2 = torch.rand((num_triples,), generator=generator, device=device)
        delta_near = 1 + torch.floor(u2 * (delta_far - 1).float()).long()
        near_idx = t_idx + delta_near
        far_idx = t_idx + delta_far

    z_anchor = latents[ep_idx, t_idx]
    z_near = latents[ep_idx, near_idx]
    z_far = latents[ep_idx, far_idx]
    return z_anchor, z_near, z_far


def temporal_ranking_accuracy(
    metric_or_l2: TimeToGoalMetric | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | str | None,
    latents: torch.Tensor,
    num_triples: int = 2048,
    max_delta: int | None = None,
    seed: int = 0,
) -> float:
    """Measure near-vs-far temporal ordering accuracy on latent trajectories.

    Evaluates the fraction of sampled triples ``(z_t, z_{t+delta_near}, z_{t+delta_far})``
    where ``d(z_t, z_near) < d(z_t, z_far)``.

    Args:
        metric_or_l2: ``"l2"`` / ``"euclidean"`` / ``None`` for Euclidean distance,
            or a ``TimeToGoalMetric`` / callable ``(z_a, z_b) -> distances``.
        latents: Latent trajectories of shape ``(E, T, D)``.
        num_triples: Number of evaluation triples.
        max_delta: Optional cap on ``delta_far``.
        seed: PRNG seed for deterministic triple sampling.

    Returns:
        Ranking accuracy in ``[0.0, 1.0]``.
    """
    gen = torch.Generator(device=latents.device).manual_seed(seed)
    z_anchor, z_near, z_far = sample_temporal_triples(
        latents.detach(),
        num_triples=num_triples,
        max_delta=max_delta,
        generator=gen,
    )

    if metric_or_l2 is None or (
        isinstance(metric_or_l2, str) and metric_or_l2.lower() in ("l2", "euclidean")
    ):
        with torch.no_grad():
            d_near = torch.linalg.norm(z_near - z_anchor, dim=-1)
            d_far = torch.linalg.norm(z_far - z_anchor, dim=-1)
            return float((d_near < d_far).float().mean().item())

    if isinstance(metric_or_l2, str):
        raise ValueError(f"Unknown distance mode {metric_or_l2!r}; expected 'l2' or callable.")

    was_training = isinstance(metric_or_l2, nn.Module) and metric_or_l2.training
    if isinstance(metric_or_l2, nn.Module):
        metric_or_l2.eval()
    try:
        with torch.no_grad():
            d_near = metric_or_l2(z_anchor, z_near)
            d_far = metric_or_l2(z_anchor, z_far)
            return float((d_near < d_far).float().mean().item())
    finally:
        if was_training and isinstance(metric_or_l2, nn.Module):
            metric_or_l2.train()


def train_t2g_metric(
    metric: TimeToGoalMetric,
    latents: torch.Tensor,
    steps: int = 250,
    batch_size: int = 256,
    lr: float = 3e-3,
    margin: float = 0.2,
    weight_decay: float = 1e-4,
    max_delta: int | None = None,
    eval_triples: int = 2048,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a ``TimeToGoalMetric`` on frozen latent trajectories via margin ranking loss.

    Requires zero rewards, actions, or policy labels.

    Args:
        metric: ``TimeToGoalMetric`` instance trained in-place.
        latents: Frozen latent trajectories of shape ``(E, T, D)``.
        steps: Number of optimizer steps.
        batch_size: Number of temporal triples per optimization step.
        lr: AdamW learning rate.
        margin: Margin ``m`` enforcing ``d(z_t, z_near) + m <= d(z_t, z_far)``.
        weight_decay: AdamW weight decay.
        max_delta: Optional cap on ``delta_far``.
        eval_triples: Number of triples used to report final near-far accuracy.
        seed: PRNG seed for reproducibility.

    Returns:
        Dictionary with ``losses``, ``step_accuracies``, ``initial_accuracy``,
        ``final_accuracy``, and ``l2_accuracy``.
    """
    frozen_latents = latents.detach()
    gen = torch.Generator(device=frozen_latents.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(metric.parameters(), lr=lr, weight_decay=weight_decay)

    initial_acc = temporal_ranking_accuracy(
        metric, frozen_latents, num_triples=eval_triples, max_delta=max_delta, seed=seed + 101
    )
    l2_acc = temporal_ranking_accuracy(
        "l2", frozen_latents, num_triples=eval_triples, max_delta=max_delta, seed=seed + 101
    )

    losses: list[float] = []
    step_accuracies: list[float] = []

    metric.train()
    for _ in range(steps):
        z_a, z_near, z_far = sample_temporal_triples(
            frozen_latents,
            num_triples=batch_size,
            max_delta=max_delta,
            generator=gen,
        )
        optimizer.zero_grad()
        loss, d_near, d_far = metric.margin_ranking_loss(z_a, z_near, z_far, margin=margin)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().item()))
        step_accuracies.append(float((d_near.detach() < d_far.detach()).float().mean().item()))

    final_acc = temporal_ranking_accuracy(
        metric, frozen_latents, num_triples=eval_triples, max_delta=max_delta, seed=seed + 202
    )

    return {
        "losses": losses,
        "step_accuracies": step_accuracies,
        "initial_accuracy": initial_acc,
        "final_accuracy": final_acc,
        "l2_accuracy": l2_acc,
    }


def latent_rollout_consistency(
    z_true_seq: torch.Tensor,
    z_pred_seq: torch.Tensor,
    include_start: bool | None = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute normalized multi-step Latent Rollout Consistency (LRC) error curve.

    Measures the scale- and translation-invariant equivariance defect across
    rollout horizons ``h = 1..H``:
        ``LRC(h) = E[||z_pred[:, h] - z_true[:, h]||_2^2] / (E[||z_true - mean(z_true)||_2^2] + eps)``

    Args:
        z_true_seq: Ground-truth encoded latents of shape ``(B, T, D)``.
        z_pred_seq: Predicted autoregressive rollout latents of shape ``(B, T, D)``.
        include_start: Whether index 0 is the shared start state ``h=0`` to drop
            before computing ``h = 1..H``. When ``None`` (default), index 0 is
            dropped automatically if ``T > 1`` and ``z_true_seq[:, 0]`` matches
            ``z_pred_seq[:, 0]`` within ``1e-6``.
        eps: Numerical stability floor for variance normalization.

    Returns:
        Dictionary with:
          - ``lrc_curve``: Tensor of shape ``(H,)`` with normalized LRC per horizon.
          - ``raw_mse_curve``: Tensor of shape ``(H,)`` with unnormalized L2^2 error.
          - ``mean_lrc``: Scalar mean LRC across horizons ``1..H``.
          - ``final_lrc``: Scalar LRC at final horizon ``H``.
          - ``horizons``: List ``[1, ..., H]``.
    """
    if z_true_seq.shape != z_pred_seq.shape:
        raise ValueError(
            f"Shape mismatch: z_true_seq {tuple(z_true_seq.shape)} vs z_pred_seq {tuple(z_pred_seq.shape)}"
        )
    if z_true_seq.ndim != 3:
        raise ValueError(
            f"Expected 3D latent sequences (B, T, D), got shape {tuple(z_true_seq.shape)}"
        )

    z_t = z_true_seq.detach().float()
    z_p = z_pred_seq.detach().float()

    drop_first = include_start
    if drop_first is None:
        drop_first = z_t.shape[1] > 1 and torch.allclose(z_t[:, 0], z_p[:, 0], atol=1e-6, rtol=1e-5)

    if drop_first:
        if z_t.shape[1] < 2:
            raise ValueError("include_start=True requires sequence length >= 2")
        z_t_eval = z_t[:, 1:, :]
        z_p_eval = z_p[:, 1:, :]
    else:
        z_t_eval = z_t
        z_p_eval = z_p

    sq_err = (z_p_eval - z_t_eval).pow(2).sum(dim=-1)  # (B, H)
    raw_mse_curve = sq_err.mean(dim=0)  # (H,)

    # Global true-latent energy around its mean for scale & translation invariance
    centered = z_t_eval - z_t_eval.mean(dim=(0, 1), keepdim=True)
    total_var = centered.pow(2).sum(dim=-1).mean()
    lrc_curve = raw_mse_curve / (total_var + eps)

    horizon = lrc_curve.shape[0]
    return {
        "lrc_curve": lrc_curve,
        "raw_mse_curve": raw_mse_curve,
        "mean_lrc": float(lrc_curve.mean().item()),
        "final_lrc": float(lrc_curve[-1].item()),
        "horizons": list(range(1, horizon + 1)),
    }


def evaluate_world_model_lrc(
    world_model: Any,
    obs_seq: torch.Tensor,
    action_seq: torch.Tensor,
    horizon: int | None = None,
) -> dict[str, Any]:
    """Evaluate LRC for any duck-typed world model exposing ``encode`` and ``rollout``.

    Args:
        world_model: Object with ``encode(obs)`` and ``rollout(z_start, actions)``.
        obs_seq: Observations of shape ``(B, T+1, ...)``.
        action_seq: Actions of shape ``(B, T, A)``.
        horizon: Optional rollout horizon ``H <= T`` (defaults to ``T``).

    Returns:
        Output dictionary from :func:`latent_rollout_consistency`.
    """
    max_h = action_seq.shape[1]
    h = max_h if horizon is None else min(horizon, max_h)
    was_training = isinstance(world_model, nn.Module) and world_model.training
    if isinstance(world_model, nn.Module):
        world_model.eval()
    try:
        with torch.no_grad():
            z_true = world_model.encode(obs_seq[:, : h + 1])
            z_pred = world_model.rollout(z_true[:, 0], action_seq[:, :h])
            include_start = z_pred.shape[1] == h + 1
            if not include_start:
                z_true = z_true[:, 1:]
            return latent_rollout_consistency(z_true, z_pred, include_start=include_start)
    finally:
        if was_training and isinstance(world_model, nn.Module):
            world_model.train()


def fit_linear_state_probe(
    latents: torch.Tensor,
    true_states: torch.Tensor,
    ridge: float = 1e-3,
    train_frac: float = 0.8,
    eval_latents: torch.Tensor | None = None,
    eval_states: torch.Tensor | None = None,
    feature_names: Sequence[str] | None = None,
    seed: int = 0,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Fit a closed-form ridge regression probe from latents to ground-truth physical states.

    Evaluates per-dimension ``R^2`` so slow vs. fast state recoverability (e.g.,
    position ``(x, y)`` and velocity ``(vx, vy)`` vs. fast nuisance
    ``(cos theta, sin theta)``) can be quantified directly without iterative SGD.

    If ``eval_latents`` and ``eval_states`` are omitted and ``0 < train_frac < 1``,
    automatically splits along dim 0 (episode-level split for 3D ``(E, T, D)``
    inputs to prevent temporal leakage across train and test sets).

    Args:
        latents: Embeddings of shape ``(..., D)``.
        true_states: Ground-truth states of shape ``(..., S)`` with matching leading dims.
        ridge: L2 regularization strength ``alpha >= 0`` applied to weights (not bias).
        train_frac: Fraction of leading-axis samples/episodes used for fitting when
            ``eval_latents`` / ``eval_states`` are not provided.
        eval_latents: Optional held-out embeddings of shape ``(..., D)``.
        eval_states: Optional held-out states of shape ``(..., S)``.
        feature_names: Optional names of length ``S`` for ``r2_by_name``.
        seed: PRNG seed for deterministic train/eval splitting.
        eps: Numerical stability floor in the ``R^2`` denominator.

    Returns:
        Dictionary containing ``r2_per_dim`` (Tensor ``(S,)``), ``r2_by_name`` (dict),
        ``mean_r2`` (float), ``mse_per_dim`` (Tensor ``(S,)``), ``weights`` ``(D, S)``,
        and ``bias`` ``(S,)``.
    """
    if latents.shape[:-1] != true_states.shape[:-1]:
        raise ValueError(
            f"Leading shapes must match: latents {tuple(latents.shape)} vs true_states {tuple(true_states.shape)}"
        )
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")

    d_dim = latents.shape[-1]
    s_dim = true_states.shape[-1]

    if (eval_latents is None) != (eval_states is None):
        raise ValueError("Provide both eval_latents and eval_states, or neither.")

    if eval_latents is not None and eval_states is not None:
        x_train = latents.detach().reshape(-1, d_dim).double()
        y_train = true_states.detach().reshape(-1, s_dim).double()
        x_eval = eval_latents.detach().reshape(-1, d_dim).double()
        y_eval = eval_states.detach().reshape(-1, s_dim).double()
    elif 0.0 < train_frac < 1.0 and latents.shape[0] >= 2:
        n_outer = latents.shape[0]
        n_train = max(1, min(n_outer - 1, int(round(n_outer * train_frac))))
        gen = torch.Generator(device=latents.device).manual_seed(seed)
        perm = torch.randperm(n_outer, generator=gen, device=latents.device)
        tr_idx = perm[:n_train]
        ev_idx = perm[n_train:]
        x_train = latents.detach()[tr_idx].reshape(-1, d_dim).double()
        y_train = true_states.detach()[tr_idx].reshape(-1, s_dim).double()
        x_eval = latents.detach()[ev_idx].reshape(-1, d_dim).double()
        y_eval = true_states.detach()[ev_idx].reshape(-1, s_dim).double()
    else:
        x_train = latents.detach().reshape(-1, d_dim).double()
        y_train = true_states.detach().reshape(-1, s_dim).double()
        x_eval = x_train
        y_eval = y_train

    x_mean = x_train.mean(dim=0, keepdim=True)
    y_mean = y_train.mean(dim=0, keepdim=True)
    xc = x_train - x_mean
    yc = y_train - y_mean

    # Closed-form ridge solve: (X^T X + alpha I) W = X^T Y
    eye = torch.eye(d_dim, device=xc.device, dtype=xc.dtype)
    gram = xc.T @ xc + ridge * eye
    rhs = xc.T @ yc
    weights = torch.linalg.solve(gram, rhs)  # (D, S)
    bias = (y_mean - x_mean @ weights).squeeze(0)  # (S,)

    y_pred = x_eval @ weights + bias.unsqueeze(0)
    ss_res = (y_eval - y_pred).pow(2).sum(dim=0)
    ss_tot = (y_eval - y_eval.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    r2_per_dim = (1.0 - ss_res / (ss_tot + eps)).float()
    mse_per_dim = (y_eval - y_pred).pow(2).mean(dim=0).float()

    if feature_names is not None:
        if len(feature_names) != s_dim:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) must match state dim ({s_dim})"
            )
        names = list(feature_names)
    else:
        names = [f"dim_{i}" for i in range(s_dim)]

    r2_by_name = {name: float(r2_per_dim[i].item()) for i, name in enumerate(names)}

    return {
        "r2_per_dim": r2_per_dim,
        "r2_by_name": r2_by_name,
        "mean_r2": float(r2_per_dim.mean().item()),
        "mse_per_dim": mse_per_dim,
        "weights": weights.float(),
        "bias": bias.float(),
    }
