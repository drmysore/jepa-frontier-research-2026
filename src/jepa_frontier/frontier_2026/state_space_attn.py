"""Switching Linear / State Space Attention with Context-Dependent Retention.

Implements a hybrid constant-memory attention layer unifying:
1. Context-dependent retention state-space recurrence:
       alpha_t = sigmoid(W_alpha x_t) in (0, 1)
       S_t     = alpha_t * S_{t-1} + k_t v_t^T
       y_ssm_t = Norm(q_t^T S_t)
2. Local windowed exact softmax attention over the most recent ``window_size`` tokens.
3. A learned switching gate ``g_t = sigmoid(W_g x_t) in [0, 1]`` blending the
   sharp local associative branch with the long-range O(1)-memory recurrent branch:
       y_t = g_t * y_loc_t + (1 - g_t) * y_ssm_t

Supports both chunked-parallel full-sequence forward (via State Space Duality)
and exact token-by-token streaming inference via ``step(x_t, state)``.

References:
    - Songlin Yang, Jan Kautz, Ali Hatamizadeh (Dec 2024; rev. Mar 2025).
      "Gated Delta Networks: Improving Mamba2 with Delta Rule."
      arXiv:2412.06464 (MIT CSAIL, NVIDIA).
    - Hyun Dong Lee, Xavier Gonzalez, Nicolas Zucchet, E. Kelly Buchanan,
      Emily B. Fox, Scott W. Linderman (Sep 2026, COLM 2026).
      "Switching Linear Attention."
      arXiv:2609.39034 (Stanford University).
    - Ege Çakar, Cengiz Pehlevan (Nov 2026).
      "State Space Attention: Learning Context-Dependent Memory Retention."
      arXiv:2611.33625 (Harvard University).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StateSpaceAttentionState:
    """Constant-size recurrent state for streaming ``StateSpaceAttention.step``.

    Attributes:
        ssm_state: Recurrent matrix state ``S_t`` of shape ``(B, H, d_h, d_h)``.
        k_window: Rolling local key buffer of shape ``(B, H, L_win, d_h)``
            with ``L_win <= window_size``.
        v_window: Rolling local value buffer of shape ``(B, H, L_win, d_h)``
            with ``L_win <= window_size``.
    """

    ssm_state: torch.Tensor
    k_window: torch.Tensor
    v_window: torch.Tensor


class StateSpaceAttention(nn.Module):
    """Multi-head State Space Attention with context-dependent retention & switching gate.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention / state-space heads.
        window_size: Causal local softmax attention window length (>= 1).
        chunk_size: Chunk length for numerically stable parallel SSD forward.
        init_retention_bias: Initial bias on retention logit so ``alpha_t`` starts high.
        init_switch_bias: Initial bias on switching gate logit (0 -> 50/50 blend).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        window_size: int = 8,
        chunk_size: int = 32,
        init_retention_bias: float = 2.0,
        init_switch_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Data-dependent per-head retention gate alpha_t = sigmoid(W_alpha x_t)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.alpha_proj.bias, init_retention_bias)

        # Learned switching gate g_t = sigmoid(W_g x_t) in [0, 1]
        self.switch_proj = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.switch_proj.bias, init_switch_bias)

        # Token-local per-head RMS-like LayerNorm on the SSM branch
        self.ssm_norm = nn.LayerNorm(self.head_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> StateSpaceAttentionState:
        """Allocate an empty constant-memory recurrent state."""
        if device is None:
            device = self.q_proj.weight.device
        if dtype is None:
            dtype = self.q_proj.weight.dtype
        ssm_state = torch.zeros(
            batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=dtype
        )
        k_window = torch.zeros(
            batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype
        )
        v_window = torch.zeros(
            batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype
        )
        return StateSpaceAttentionState(
            ssm_state=ssm_state,
            k_window=k_window,
            v_window=v_window,
        )

    def _project_inputs(
        self, x: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Normalized keys/queries for bounded linear state-space updates
        q_ssm = F.normalize(q, p=2, dim=-1)
        k_ssm = F.normalize(k, p=2, dim=-1)

        alpha_logits = self.alpha_proj(x).transpose(1, 2)  # (B, H, T)
        switch_gate = torch.sigmoid(self.switch_proj(x)).transpose(1, 2)  # (B, H, T)
        return q, k, v, q_ssm, k_ssm, alpha_logits, switch_gate

    def _chunked_ssm_forward(
        self,
        q_ssm: torch.Tensor,
        k_ssm: torch.Tensor,
        v: torch.Tensor,
        alpha_logits: torch.Tensor,
        init_ssm_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunkwise-parallel evaluation of ``S_t = alpha_t S_{t-1} + k_t v_t^T``."""
        batch_size, n_heads, seq_len, head_dim = q_ssm.shape
        log_alpha = F.logsigmoid(alpha_logits)  # (B, H, T), <= 0

        if init_ssm_state is None:
            S = torch.zeros(
                batch_size, n_heads, head_dim, head_dim, device=q_ssm.device, dtype=q_ssm.dtype
            )
        else:
            S = init_ssm_state

        chunk_outputs: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            c = end - start

            q_c = q_ssm[:, :, start:end, :]  # (B, H, C, d)
            k_c = k_ssm[:, :, start:end, :]  # (B, H, C, d)
            v_c = v[:, :, start:end, :]  # (B, H, C, d)
            la_c = log_alpha[:, :, start:end]  # (B, H, C)

            # Cumulative log retention within chunk: L_i = sum_{m=0}^i log(alpha_m)
            cum_la = torch.cumsum(la_c, dim=-1)  # (B, H, C)

            # 1. Inter-chunk contribution from incoming state S:
            #    exp(L_i) * (q_i^T S)
            inter_decay = torch.exp(cum_la).unsqueeze(-1)  # (B, H, C, 1)
            y_inter = inter_decay * torch.matmul(q_c, S)  # (B, H, C, d)

            # 2. Intra-chunk causal contribution:
            #    sum_{j=0}^i exp(L_i - L_j) * (q_i^T k_j) * v_j
            idx = torch.arange(c, device=q_ssm.device)
            causal_mask = idx.unsqueeze(1) >= idx.unsqueeze(0)  # (C, C)
            log_decay_mat = cum_la.unsqueeze(-1) - cum_la.unsqueeze(-2)  # (B, H, C, C)
            log_decay_mat = log_decay_mat.masked_fill(~causal_mask, float("-inf"))
            decay_mat = torch.exp(log_decay_mat)  # 0 on strict upper triangle

            qk = torch.matmul(q_c, k_c.transpose(-1, -2))  # (B, H, C, C)
            y_intra = torch.matmul(qk * decay_mat, v_c)  # (B, H, C, d)

            chunk_outputs.append(y_inter + y_intra)

            # 3. Advance recurrent state to end of chunk:
            #    S_next = exp(L_{C-1}) * S + sum_{j=0}^{C-1} exp(L_{C-1} - L_j) * k_j v_j^T
            end_la = cum_la[:, :, -1:]  # (B, H, 1)
            state_decay = torch.exp(end_la).unsqueeze(-1)  # (B, H, 1, 1)
            key_decay = torch.exp(end_la - cum_la).unsqueeze(-1)  # (B, H, C, 1)
            S = state_decay * S + torch.matmul((k_c * key_decay).transpose(-1, -2), v_c)

        y_ssm = torch.cat(chunk_outputs, dim=2)  # (B, H, T, d)
        return self.ssm_norm(y_ssm), S

    def _windowed_softmax_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Exact causal local windowed softmax attention over last ``window_size`` tokens."""
        seq_len = q.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # (B, H, T, T)

        idx = torch.arange(seq_len, device=q.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - j
        window_mask = (diff >= 0) & (diff < self.window_size)

        scores = scores.masked_fill(~window_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v)

    def forward(
        self,
        x: torch.Tensor,
        state: StateSpaceAttentionState | None = None,
        return_state: bool = False,
        return_aux: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, StateSpaceAttentionState]
        | tuple[torch.Tensor, StateSpaceAttentionState, dict[str, torch.Tensor]]
    ):
        """Parallel/chunked forward pass over a full sequence ``x``.

        Args:
            x: Input sequence of shape ``(B, T, d_model)``.
            state: Optional initial ``StateSpaceAttentionState``. When ``state`` is
                provided with a non-empty local window, keys/values are prepended so
                that local window continuity is preserved.
            return_state: If True, also return the updated ``StateSpaceAttentionState``.
            return_aux: If True, also return a dict with ``alpha`` and ``switch_gate``.

        Returns:
            Output tensor of shape ``(B, T, d_model)`` (or tuple with state / aux).
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, D), got {tuple(x.shape)}")
        batch_size, seq_len, _ = x.shape

        q, k, v, q_ssm, k_ssm, alpha_logits, g = self._project_inputs(x)
        init_ssm = None if state is None else state.ssm_state

        y_ssm, final_ssm = self._chunked_ssm_forward(
            q_ssm, k_ssm, v, alpha_logits, init_ssm_state=init_ssm
        )

        # Handle optional prefix local KV window when continuing from an existing state
        if state is not None and state.k_window.shape[2] > 0:
            prefix_len = state.k_window.shape[2]
            k_full = torch.cat([state.k_window, k], dim=2)
            v_full = torch.cat([state.v_window, v], dim=2)
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_full.transpose(-1, -2)) * scale  # (B, H, T, P+T)
            q_idx = torch.arange(prefix_len, prefix_len + seq_len, device=x.device)
            k_idx = torch.arange(prefix_len + seq_len, device=x.device)
            diff = q_idx.unsqueeze(1) - k_idx.unsqueeze(0)
            window_mask = (diff >= 0) & (diff < self.window_size)
            scores = scores.masked_fill(~window_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            y_loc = torch.matmul(F.softmax(scores, dim=-1), v_full)
            new_k_win = k_full[:, :, -self.window_size :, :]
            new_v_win = v_full[:, :, -self.window_size :, :]
        else:
            y_loc = self._windowed_softmax_forward(q, k, v)
            new_k_win = k[:, :, -self.window_size :, :]
            new_v_win = v[:, :, -self.window_size :, :]

        # Blend via learned switching gate g_t in [0, 1]
        g_exp = g.unsqueeze(-1)  # (B, H, T, 1)
        y = g_exp * y_loc + (1.0 - g_exp) * y_ssm
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.o_proj(y)

        new_state = StateSpaceAttentionState(
            ssm_state=final_ssm,
            k_window=new_k_win,
            v_window=new_v_win,
        )

        if return_aux:
            aux = {
                "alpha": torch.sigmoid(alpha_logits),
                "switch_gate": g,
            }
            return out, new_state, aux
        if return_state:
            return out, new_state
        return out

    def step(
        self,
        x_t: torch.Tensor,
        state: StateSpaceAttentionState | None = None,
    ) -> tuple[torch.Tensor, StateSpaceAttentionState]:
        """Exact O(1)-memory token-by-token streaming recurrent step.

        Numerically equivalent to ``forward`` on the full sequence up to floating-point
        rounding (< 1e-5).

        Args:
            x_t: Single-step input of shape ``(B, d_model)`` or ``(B, 1, d_model)``.
            state: Previous ``StateSpaceAttentionState`` (or None to initialize at t=0).

        Returns:
            Tuple ``(y_t, next_state)`` where ``y_t`` matches the rank of ``x_t``.
        """
        squeeze_time = False
        if x_t.ndim == 2:
            x_in = x_t.unsqueeze(1)
            squeeze_time = True
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            x_in = x_t
        else:
            raise ValueError(
                f"Expected x_t of shape (B, D) or (B, 1, D), got {tuple(x_t.shape)}"
            )

        batch_size = x_in.shape[0]
        if state is None:
            state = self.init_state(batch_size, device=x_in.device, dtype=x_in.dtype)

        q, k, v, q_ssm, k_ssm, alpha_logits, g = self._project_inputs(x_in)

        # Squeeze time axis (T = 1)
        q_t = q[:, :, 0, :]  # (B, H, d)
        k_t = k[:, :, 0, :]
        v_t = v[:, :, 0, :]
        q_ssm_t = q_ssm[:, :, 0, :]
        k_ssm_t = k_ssm[:, :, 0, :]
        alpha_t = torch.sigmoid(alpha_logits[:, :, 0])  # (B, H)
        g_t = g[:, :, 0]  # (B, H)

        # 1. Constant-memory state-space recurrence: S_t = alpha_t * S_{t-1} + k_t v_t^T
        ssm_state = (
            alpha_t.unsqueeze(-1).unsqueeze(-1) * state.ssm_state
            + torch.einsum("bhd,bhe->bhde", k_ssm_t, v_t)
        )
        y_ssm_t = self.ssm_norm(torch.einsum("bhd,bhde->bhe", q_ssm_t, ssm_state))

        # 2. Local windowed exact softmax attention over rolling KV buffer
        k_win = torch.cat([state.k_window, k_t.unsqueeze(2)], dim=2)
        v_win = torch.cat([state.v_window, v_t.unsqueeze(2)], dim=2)
        if k_win.shape[2] > self.window_size:
            k_win = k_win[:, :, -self.window_size :, :]
            v_win = v_win[:, :, -self.window_size :, :]

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.einsum("bhd,bhld->bhl", q_t, k_win) * scale  # (B, H, L_win)
        attn = F.softmax(scores, dim=-1)
        y_loc_t = torch.einsum("bhl,bhld->bhd", attn, v_win)

        # 3. Switching gate blend
        g_exp = g_t.unsqueeze(-1)
        y_t = g_exp * y_loc_t + (1.0 - g_exp) * y_ssm_t
        y_t = y_t.reshape(batch_size, self.d_model)
        out_t = self.o_proj(y_t)

        if not squeeze_time:
            out_t = out_t.unsqueeze(1)

        next_state = StateSpaceAttentionState(
            ssm_state=ssm_state,
            k_window=k_win,
            v_window=v_win,
        )
        return out_t, next_state
