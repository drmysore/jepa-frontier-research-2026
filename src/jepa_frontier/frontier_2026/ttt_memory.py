"""Fast-Weight Test-Time Training (TTT-Linear & Context Distillation TTT).

Implements differentiable fast-weight recurrent memory layers that compress
in-context observations into an online-adapted weight matrix W_t via analytical
inner-loop gradient descent on a self-supervised key-value reconstruction loss,
plus a Context Distillation TTT layer that distills long-window teacher hidden
states into fast weights for constant-memory retrieval.

References:
    - Yu Sun et al. (Jul 2024; rev. Aug 2025).
      "Learning to (Learn at Test Time): RNNs with Expressive Hidden States."
      arXiv:2407.04620 (Stanford University, UCSD, UC Berkeley, Meta).
    - Arnuv Tandon, Karan Dalal, ..., Yu Sun (Dec 2025).
      "End-to-End Test-Time Training for Long Context."
      arXiv:2512.23675 (Stanford University, UCSD, NVIDIA).
    - Mert Yuksekgonul, Daniel Koceja, ..., Carlos Guestrin, Yu Sun (Jan 2026).
      "Learning to Discover at Test Time."
      arXiv:2601.16175 (Stanford University, UCSD, NVIDIA).
    - Zixuan Wang, Xingyu Dang, ..., Jason D. Lee (Aug 2026).
      "Learning What to Remember: Test-Time Training via Context Distillation."
      arXiv:2608.01672 (Princeton University, UCSC, CMU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TTTAdaptationMetrics:
    """Diagnostics comparing pre-adaptation vs. post-adaptation recall."""

    pre_loss: float
    post_loss: float
    loss_trajectory: list[float]
    adapted_weights: torch.Tensor
    readout: torch.Tensor


class TTTLinearLayer(nn.Module):
    """Multi-head Fast-Weight Test-Time Training layer with analytical inner SGD.

    For each head h in {1, ..., H}, the layer maintains a fast-weight matrix
    W_t in R^{d_h x d_h} initialized from a learnable slow parameter W_0.
    Given a chunk (or single token) of normalized keys K_c in R^{C x d_h} and
    values V_c in R^{C x d_h}, the inner self-supervised loss is:

        L_ssl(W; K_c, V_c) = (1 / (2 C)) * sum_{i=1}^C || W k_i - v_i ||_2^2

    Its exact analytical gradient is:

        grad_W L_ssl = (1 / C) * (K_c W^T - V_c)^T K_c

    The fast weight is updated with data-dependent decay and learning rate:

        W_{t+1} = decay_t * W_t - eta_t * grad_W L_ssl(W_t; K_c, V_c)

    and queried immediately via o_t = f_{W_{t+1}}(q_t) = W_{t+1} q_t. Because all
    inner updates use differentiable tensor operations, outer-loop gradients flow
    cleanly into W_0 and all projection/gating parameters.

    Args:
        d_model: Model embedding dimension.
        n_heads: Number of fast-weight memory heads.
        chunk_size: Number of tokens per inner-loop mini-batch update (>= 1).
        base_lr: Upper bound on data-dependent inner learning rate eta_t.
        init_decay_bias: Initial bias for the retention gate logit.
        use_output_norm: Apply per-head LayerNorm + residual scale to readouts.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        chunk_size: int = 8,
        base_lr: float = 0.8,
        init_decay_bias: float = 2.5,
        use_output_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if base_lr <= 0.0:
            raise ValueError(f"base_lr must be > 0, got {base_lr}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.base_lr = float(base_lr)
        self.use_output_norm = use_output_norm

        # Slow outer-loop projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Data-dependent per-head inner learning rate and retention/decay gates
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.decay_proj = nn.Linear(d_model, n_heads)
        nn.init.zeros_(self.eta_proj.bias)
        nn.init.constant_(self.decay_proj.bias, init_decay_bias)

        # Learnable slow initial fast-weight parameter W_0: (H, d_h, d_h)
        w0 = torch.empty(n_heads, self.head_dim, self.head_dim)
        nn.init.normal_(w0, mean=0.0, std=1.0 / math.sqrt(self.head_dim))
        self.W_0 = nn.Parameter(w0)

        if use_output_norm:
            self.head_norm = nn.LayerNorm(self.head_dim)
        else:
            self.head_norm = nn.Identity()

    def initial_fast_weights(self, batch_size: int) -> torch.Tensor:
        """Return broadcast initial fast-weight tensor of shape (B, H, d_h, d_h)."""
        return self.W_0.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()

    @staticmethod
    def fast_weight_apply(W: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply linear fast weights ``f_W(x) = x @ W^T``.

        Args:
            W: Fast-weight matrix of shape ``(B, H, d_h, d_h)``.
            x: Queries or keys of shape ``(B, H, C, d_h)`` or ``(B, H, d_h)``.

        Returns:
            Tensor with the same shape as ``x``.
        """
        if x.ndim == 3:
            return torch.einsum("bhde,bhe->bhd", W, x)
        if x.ndim == 4:
            return torch.einsum("bhcd,bhed->bhce", x, W)
        raise ValueError(f"Expected 3D or 4D x, got shape {tuple(x.shape)}")

    @staticmethod
    def ssl_reconstruction_loss(
        W: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-head inner SSL reconstruction loss.

        ``L_ssl(W; K, V) = (1 / (2 C)) * sum_{i=1}^C || W k_i - v_i ||_2^2``

        Args:
            W: Fast weights ``(B, H, d_h, d_h)``.
            k: Normalized keys ``(B, H, C, d_h)``.
            v: Target values ``(B, H, C, d_h)``.

        Returns:
            Tensor of shape ``(B, H)`` with per-head losses.
        """
        pred = TTTLinearLayer.fast_weight_apply(W, k)
        err = pred - v
        return 0.5 * err.pow(2).sum(dim=-1).mean(dim=-1)

    @staticmethod
    def analytical_ssl_grad(
        W: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Exact analytical gradient of ``ssl_reconstruction_loss`` w.r.t. ``W``.

        Args:
            W: Fast weights ``(B, H, d_h, d_h)``.
            k: Keys ``(B, H, C, d_h)``.
            v: Values ``(B, H, C, d_h)``.

        Returns:
            Gradient tensor of shape ``(B, H, d_h, d_h)``.
        """
        pred = TTTLinearLayer.fast_weight_apply(W, k)  # (B, H, C, d_h)
        err = pred - v  # (B, H, C, d_h)
        c = k.shape[2]
        # dL/dW_{e, d} = (1 / C) * sum_c err_{c, e} * k_{c, d}
        return torch.einsum("bhce,bhcd->bhed", err, k) / float(c)

    def _project_qkv_gates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)

        # Transpose to (B, H, T, d_h) and L2-normalize queries/keys for bounded inner step
        q = F.normalize(q.transpose(1, 2), p=2, dim=-1)
        k = F.normalize(k.transpose(1, 2), p=2, dim=-1)
        v = v.transpose(1, 2)

        # Data-dependent per-head inner lr eta_t in (0, base_lr) and decay_t in (0, 1)
        eta = self.base_lr * torch.sigmoid(self.eta_proj(x)).transpose(1, 2)  # (B, H, T)
        decay = torch.sigmoid(self.decay_proj(x)).transpose(1, 2)  # (B, H, T)
        return q, k, v, eta, decay

    def forward(
        self,
        x: torch.Tensor,
        init_W: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run chunked fast-weight test-time training over input sequence ``x``.

        Args:
            x: Input sequence of shape ``(B, T, d_model)``.
            init_W: Optional initial fast weights ``(B, H, d_h, d_h)``.
                Defaults to learnable ``self.W_0``.
            return_state: If True, returns ``(output, final_W, mean_ssl_loss)``.

        Returns:
            Output tensor of shape ``(B, T, d_model)``, or tuple if ``return_state=True``.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, D), got {tuple(x.shape)}")
        batch_size, seq_len, _ = x.shape

        q, k, v, eta, decay = self._project_qkv_gates(x)
        W = self.initial_fast_weights(batch_size) if init_W is None else init_W

        outputs: list[torch.Tensor] = []
        ssl_losses: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            q_c = q[:, :, start:end, :]
            k_c = k[:, :, start:end, :]
            v_c = v[:, :, start:end, :]

            # Aggregate chunk gates cleanly (mean over chunk positions)
            eta_c = eta[:, :, start:end].mean(dim=-1, keepdim=True).unsqueeze(-1)
            decay_c = decay[:, :, start:end].mean(dim=-1, keepdim=True).unsqueeze(-1)

            if return_state:
                ssl_losses.append(self.ssl_reconstruction_loss(W, k_c, v_c).mean())

            grad_W = self.analytical_ssl_grad(W, k_c, v_c)
            W = decay_c * W - eta_c * grad_W

            # Read out from updated fast weight W_{t+1}
            o_c = self.fast_weight_apply(W, q_c)  # (B, H, C, d_h)
            outputs.append(o_c)

        out = torch.cat(outputs, dim=2)  # (B, H, T, d_h)
        out = self.head_norm(out)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.o_proj(out)

        if return_state:
            mean_ssl = torch.stack(ssl_losses).mean()
            return out, W, mean_ssl
        return out

    @torch.no_grad()
    def adapt_in_context_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        queries: torch.Tensor | None = None,
        num_steps: int = 8,
        inner_lr: float = 0.8,
        decay: float = 1.0,
    ) -> TTTAdaptationMetrics:
        """Adapt fast weights at test time on novel key-value pairs without touching slow weights.

        Demonstrates pure inner-loop fast-weight adaptation: outer slow parameters
        (including ``W_0``) remain completely frozen while ``W_t`` is updated by
        analytical gradient descent on ``L_ssl(W; keys, values)``.

        Args:
            keys: Context keys of shape ``(B, H, N, d_h)`` or ``(B, N, d_model)``.
            values: Context values with the same shape as ``keys``.
            queries: Optional query keys to read out after adaptation (defaults to ``keys``).
            num_steps: Number of inner-loop fast-weight gradient steps.
            inner_lr: Inner-loop step size ``eta``.
            decay: Inner-loop retention factor in ``(0, 1]``.

        Returns:
            ``TTTAdaptationMetrics`` with pre/post recall loss, trajectory, ``W_adapted``, and readout.
        """
        if keys.ndim == 3:
            b, n, _ = keys.shape
            k = F.normalize(
                keys.view(b, n, self.n_heads, self.head_dim).transpose(1, 2),
                p=2,
                dim=-1,
            )
            v = values.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
            q_in = keys if queries is None else queries
            q = F.normalize(
                q_in.view(b, q_in.shape[1], self.n_heads, self.head_dim).transpose(1, 2),
                p=2,
                dim=-1,
            )
        elif keys.ndim == 4:
            k = F.normalize(keys, p=2, dim=-1)
            v = values
            q = k if queries is None else F.normalize(queries, p=2, dim=-1)
        else:
            raise ValueError(f"Expected 3D or 4D keys, got shape {tuple(keys.shape)}")

        W = self.initial_fast_weights(k.shape[0])
        pre_loss = float(self.ssl_reconstruction_loss(W, k, v).mean().item())
        trajectory = [pre_loss]

        for _ in range(num_steps):
            grad_W = self.analytical_ssl_grad(W, k, v)
            W = decay * W - inner_lr * grad_W
            trajectory.append(float(self.ssl_reconstruction_loss(W, k, v).mean().item()))

        post_loss = trajectory[-1]
        readout = self.fast_weight_apply(W, q)
        return TTTAdaptationMetrics(
            pre_loss=pre_loss,
            post_loss=post_loss,
            loss_trajectory=trajectory,
            adapted_weights=W,
            readout=readout,
        )


class ContextDistillationTTT(nn.Module):
    """Test-Time Training via Context Distillation (inspired by arXiv:2608.01672).

    Combines a short-window local student attention branch with a fast-weight
    memory matrix W_t trained online to absorb the hidden-state discrepancy
    between a long-window teacher and the short-window student:

        delta_t = stopgrad(h_teacher_t) - h_student_t
        L_cd(W; k_t, delta_t) = 0.5 * || f_W(k_t) - delta_t ||_2^2
        W_{t+1} = decay_t * W_t - eta_t * grad_W L_cd

    At readout, the student adds the fast-weight residual prediction f_W(q_t) to
    its short-window hidden state, compressing long-range contextual cues into
    fixed-size fast weights.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of heads.
        short_window: Student local causal attention window size.
        chunk_size: Fast-weight distillation update chunk size.
        base_lr: Upper bound on inner distillation learning rate.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        short_window: int = 4,
        chunk_size: int = 4,
        base_lr: float = 0.6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if short_window < 1:
            raise ValueError(f"short_window must be >= 1, got {short_window}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.short_window = short_window
        self.chunk_size = chunk_size
        self.base_lr = float(base_lr)

        # Shared QKV attention projections for teacher (full causal) and student (short window)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Fast-weight distillation gates and slow initialization
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.decay_proj = nn.Linear(d_model, n_heads)
        nn.init.zeros_(self.eta_proj.bias)
        nn.init.constant_(self.decay_proj.bias, 2.5)

        w0 = torch.empty(n_heads, self.head_dim, self.head_dim)
        nn.init.normal_(w0, mean=0.0, std=0.02)
        self.W_0 = nn.Parameter(w0)
        self.norm = nn.LayerNorm(d_model)

    def _causal_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window_size: int | None,
    ) -> torch.Tensor:
        seq_len = q.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # (B, H, T, T)

        idx = torch.arange(seq_len, device=q.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - j
        if window_size is None:
            mask = diff >= 0
        else:
            mask = (diff >= 0) & (diff < window_size)

        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, v)  # (B, H, T, d_h)

    def forward(
        self,
        x: torch.Tensor,
        init_W: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass with online teacher-to-student context distillation.

        Args:
            x: Input sequence of shape ``(B, T, d_model)``.
            init_W: Optional initial fast weights ``(B, H, d_h, d_h)``.
            return_diagnostics: If True, returns ``(output, diagnostics_dict)``.

        Returns:
            Output tensor ``(B, T, d_model)``, plus optional diagnostics dictionary.
        """
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        h_student = self._causal_attention(q, k, v, window_size=self.short_window)
        with torch.no_grad():
            h_teacher = self._causal_attention(q, k, v, window_size=None)

        # Target residual that the short-window student misses relative to long-window teacher
        target_delta = h_teacher - h_student.detach()

        q_mem = F.normalize(q, p=2, dim=-1)
        k_mem = F.normalize(k, p=2, dim=-1)
        eta = self.base_lr * torch.sigmoid(self.eta_proj(x)).transpose(1, 2)
        decay = torch.sigmoid(self.decay_proj(x)).transpose(1, 2)

        W = (
            self.W_0.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
            if init_W is None
            else init_W
        )

        readouts: list[torch.Tensor] = []
        pre_distill_losses: list[torch.Tensor] = []
        post_distill_losses: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            q_c = q_mem[:, :, start:end, :]
            k_c = k_mem[:, :, start:end, :]
            tgt_c = target_delta[:, :, start:end, :]

            eta_c = eta[:, :, start:end].mean(dim=-1, keepdim=True).unsqueeze(-1)
            decay_c = decay[:, :, start:end].mean(dim=-1, keepdim=True).unsqueeze(-1)

            pre_distill_losses.append(TTTLinearLayer.ssl_reconstruction_loss(W, k_c, tgt_c).mean())
            grad_W = TTTLinearLayer.analytical_ssl_grad(W, k_c, tgt_c)
            W = decay_c * W - eta_c * grad_W
            post_distill_losses.append(TTTLinearLayer.ssl_reconstruction_loss(W, k_c, tgt_c).mean())

            mem_delta = TTTLinearLayer.fast_weight_apply(W, q_c)
            readouts.append(h_student[:, :, start:end, :] + mem_delta)

        combined = torch.cat(readouts, dim=2)
        combined = combined.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.norm(self.o_proj(combined))

        if return_diagnostics:
            diag = {
                "final_W": W,
                "pre_distill_loss": torch.stack(pre_distill_losses).mean(),
                "post_distill_loss": torch.stack(post_distill_losses).mean(),
            }
            return out, diag
        return out
