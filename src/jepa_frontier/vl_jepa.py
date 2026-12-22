"""VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language.

Reference:
    Meta FAIR (Dec 2025 / Feb 2026 v2).
    "VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language."
    arXiv:2512.10942.

Instead of predicting discrete next tokens via autoregressive cross-entropy,
VL-JEPA predicts continuous semantic target text embeddings directly in latent
space:
  1. X-Encoder (Vision): encodes image frames ``(B, C, H, W)`` or video clips
     ``(B, T, C, H, W)`` into visual tokens ``S_V``.
  2. Query Encoder: embeds task prompt / question tokens ``(B, L_q)`` into
     query representations ``S_Q``.
  3. Y-Encoder (Target Text): encodes target captions / answers ``(B, L_y)``
     into L2-normalized continuous semantic embeddings ``S_Y in R^{B x D}``.
  4. Cross-Modal Predictor ``P(S_V, S_Q) -> S_Y_hat``: predicts the continuous
     target embedding directly via bidirectional cross-modal attention (no
     autoregressive token cross-entropy during JEPA training).
  5. Training Objective: bidirectional InfoNCE alignment between ``S_Y_hat``
     and ``S_Y``, plus an optional SIGReg isotropic Gaussian regularizer on
     pre-normalized embeddings to prevent dimensional collapse.
  6. Unified Multi-Task Inference & Selective Streaming Decoding:
     - Zero-shot classification and text-to-vision retrieval directly in
       continuous target embedding space without invoking any text decoder.
     - Lightweight on-demand ``LatentTextDecoder`` invoked only when discrete
       text is needed.
     - ``SelectiveStreamDecoder`` computes continuous ``S_Y_hat_t`` per frame
       and triggers the text decoder only when semantic cosine distance
       exceeds a threshold (or smoothed change-point), cutting decoding cost
       on piecewise-stationary video streams.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg


def _make_padding_mask(
    tokens: torch.Tensor,
    pad_token_id: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return boolean key-padding mask (True = ignore/pad) of shape ``(B, L)``."""
    if attention_mask is not None:
        if attention_mask.shape != tokens.shape:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                f"tokens shape {tuple(tokens.shape)}"
            )
        pad_mask = ~attention_mask.bool()
    else:
        pad_mask = tokens.eq(pad_token_id)

    # Guard against all-padding rows causing NaNs inside MultiheadAttention
    all_pad = pad_mask.all(dim=-1)
    if all_pad.any():
        pad_mask = pad_mask.clone()
        pad_mask[all_pad, 0] = False
    return pad_mask


def bidirectional_infonce_loss(
    pred_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    temperature: float | torch.Tensor = 0.07,
    pos_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute symmetric bidirectional InfoNCE alignment loss.

    When ``pos_mask`` is ``None`` (or equals the identity matrix), this is
    exact bidirectional InfoNCE:
        0.5 * (CE(S_hat @ S^T / tau, arange(B)) + CE(S @ S_hat^T / tau, arange(B)))

    When ``pos_mask`` indicates multiple semantic positives within a mini-batch
    (e.g., two samples sharing the exact same target label sequence), row/column
    soft targets avoid false-negative repulsion while reducing identically to
    standard bidirectional InfoNCE whenever all batch targets are unique.

    Args:
        pred_embeddings: L2-normalized predicted embeddings ``(B, D)``.
        target_embeddings: L2-normalized target embeddings ``(B, D)``.
        temperature: Positive temperature scalar or 0-D tensor.
        pos_mask: Optional binary/float positive correspondence matrix ``(B, B)``.

    Returns:
        Scalar bidirectional InfoNCE loss.
    """
    if pred_embeddings.ndim != 2 or target_embeddings.ndim != 2:
        raise ValueError(
            "Expected 2D embeddings (B, D), got "
            f"{tuple(pred_embeddings.shape)} and {tuple(target_embeddings.shape)}"
        )
    if pred_embeddings.shape != target_embeddings.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(pred_embeddings.shape)} vs {tuple(target_embeddings.shape)}"
        )

    batch_size = pred_embeddings.shape[0]
    pred_norm = F.normalize(pred_embeddings, p=2, dim=-1)
    target_norm = F.normalize(target_embeddings, p=2, dim=-1)
    logits = (pred_norm @ target_norm.T) / temperature

    if pos_mask is None:
        labels = torch.arange(batch_size, device=logits.device)
        loss_p2t = F.cross_entropy(logits, labels)
        loss_t2p = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_p2t + loss_t2p)

    mask = pos_mask.to(device=logits.device, dtype=logits.dtype)
    eye = torch.eye(batch_size, device=logits.device, dtype=logits.dtype)
    mask = torch.maximum(mask, eye)

    p_row = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_col = mask.T / mask.T.sum(dim=-1, keepdim=True).clamp_min(1.0)

    log_p_row = torch.where(
        p_row > 0, p_row.clamp_min(1e-12).log(), torch.zeros_like(p_row)
    )
    log_p_col = torch.where(
        p_col > 0, p_col.clamp_min(1e-12).log(), torch.zeros_like(p_col)
    )

    loss_p2t = (p_row * (log_p_row - F.log_softmax(logits, dim=-1))).sum(dim=-1).mean()
    loss_t2p = (p_col * (log_p_col - F.log_softmax(logits.T, dim=-1))).sum(dim=-1).mean()
    return 0.5 * (loss_p2t + loss_t2p)


class VisionXEncoder(nn.Module):
    """Lightweight patch/CNN X-Encoder mapping frames or video clips to tokens ``S_V``.

    Accepts either:
      - Single frames of shape ``(B, C, H, W)`` -> ``(B, grid_size**2, d_model)``
      - Video clips of shape ``(B, T, C, H, W)`` -> ``(B, T * grid_size**2, d_model)``

    Uses LayerNorm (no BatchNorm) so batched stream encoding and single-frame
    streaming produce identical visual representations.

    Args:
        in_channels: Number of input visual channels (default ``3``).
        d_model: Output token feature dimension.
        grid_size: Spatial feature grid resolution ``G`` producing ``G * G`` tokens per frame.
        base_channels: Intermediate convolutional channel width.
        max_frames: Maximum number of temporal frames for learned temporal embeddings.
    """

    def __init__(
        self,
        in_channels: int = 3,
        d_model: int = 64,
        grid_size: int = 4,
        base_channels: int = 32,
        max_frames: int = 64,
    ) -> None:
        super().__init__()
        if in_channels < 1 or d_model < 1 or grid_size < 1:
            raise ValueError("in_channels, d_model, and grid_size must be >= 1")
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")

        self.in_channels = in_channels
        self.d_model = d_model
        self.grid_size = grid_size
        self.num_spatial_tokens = grid_size * grid_size
        self.max_frames = max_frames

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )
        self.spatial_pos_embed = nn.Parameter(
            torch.randn(1, self.num_spatial_tokens, d_model) * 0.02
        )
        self.temporal_pos_embed = nn.Parameter(
            torch.randn(1, max_frames, 1, d_model) * 0.02
        )
        self.norm = nn.LayerNorm(d_model)

    def _get_temporal_embed(self, num_frames: int) -> torch.Tensor:
        if num_frames <= self.max_frames:
            return self.temporal_pos_embed[:, :num_frames]
        # Interpolate temporal positional embeddings for clips longer than max_frames
        temp = self.temporal_pos_embed.squeeze(2).transpose(1, 2)  # (1, D, max_T)
        interp = F.interpolate(temp, size=num_frames, mode="linear", align_corners=False)
        return interp.transpose(1, 2).unsqueeze(2)  # (1, T, 1, D)

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, C, H, W)`` or ``(B, T, C, H, W)`` visual inputs into ``S_V``."""
        if vision.ndim == 4:
            batch_size, channels, _, _ = vision.shape
            if channels != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} channels, got {channels}"
                )
            feat = self.conv(vision)  # (B, D, G, G)
            tokens = feat.flatten(2).transpose(1, 2)  # (B, G*G, D)
            tokens = tokens + self.spatial_pos_embed
            return self.norm(tokens)

        if vision.ndim == 5:
            batch_size, num_frames, channels, height, width = vision.shape
            if channels != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} channels, got {channels}"
                )
            flat = vision.reshape(batch_size * num_frames, channels, height, width)
            feat = self.conv(flat)  # (B*T, D, G, G)
            tokens = feat.flatten(2).transpose(1, 2)  # (B*T, G*G, D)
            tokens = tokens.reshape(
                batch_size, num_frames, self.num_spatial_tokens, self.d_model
            )
            tokens = (
                tokens
                + self.spatial_pos_embed.unsqueeze(1)
                + self._get_temporal_embed(num_frames)
            )
            tokens = tokens.reshape(
                batch_size, num_frames * self.num_spatial_tokens, self.d_model
            )
            return self.norm(tokens)

        raise ValueError(
            "Expected vision tensor of shape (B, C, H, W) or (B, T, C, H, W), "
            f"got {tuple(vision.shape)}"
        )


class QueryEncoder(nn.Module):
    """Encodes prompt/query token sequences ``(B, L_q)`` into ``S_Q``."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        max_len: int = 64,
        pad_token_id: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.pad_token_id = pad_token_id

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, L_q)`` query tokens into ``(S_Q, pad_mask)``."""
        if query_tokens.ndim != 2:
            raise ValueError(
                f"Expected query_tokens of shape (B, L_q), got {tuple(query_tokens.shape)}"
            )
        seq_len = query_tokens.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"Query length {seq_len} exceeds max_len={self.max_len}"
            )
        pad_mask = _make_padding_mask(query_tokens, self.pad_token_id, attention_mask)
        x = self.token_embed(query_tokens) + self.pos_embed[:, :seq_len]
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.norm(x), pad_mask


class TextYEncoder(nn.Module):
    """Target Text Y-Encoder mapping target tokens ``(B, L_y)`` to ``S_Y in R^{B x D}``.

    Produces both pre-normalized continuous representations (for optional SIGReg
    regularization) and L2-normalized semantic embeddings ``S_Y``.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        embed_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        max_len: int = 64,
        pad_token_id: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.pad_token_id = pad_token_id

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )
        nn.init.orthogonal_(self.proj[-1].weight, gain=1.5)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        target_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, L_y)`` target text tokens into L2-normalized ``S_Y``."""
        if target_tokens.ndim != 2:
            raise ValueError(
                f"Expected target_tokens of shape (B, L_y), got {tuple(target_tokens.shape)}"
            )
        seq_len = target_tokens.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"Target length {seq_len} exceeds max_len={self.max_len}"
            )
        pad_mask = _make_padding_mask(target_tokens, self.pad_token_id, attention_mask)
        x = self.token_embed(target_tokens) + self.pos_embed[:, :seq_len]
        x = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        # Masked attention pooling over non-padding tokens
        attn_logits = self.pool_attn(x).squeeze(-1)  # (B, L_y)
        attn_logits = attn_logits.masked_fill(pad_mask, -1e9)
        weights = F.softmax(attn_logits, dim=-1).unsqueeze(-1)  # (B, L_y, 1)
        pooled = (x * weights).sum(dim=1)  # (B, d_model)

        raw = self.proj(pooled)  # (B, embed_dim)
        normalized = F.normalize(raw, p=2, dim=-1)
        if return_raw:
            return normalized, raw
        return normalized


class _CrossModalPredictorBlock(nn.Module):
    """Pre-LN bidirectional self-attention + cross-attention to vision + FFN."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        q_tokens: torch.Tensor,
        v_tokens: torch.Tensor,
        q_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_norm = self.norm1(q_tokens)
        sa_out, _ = self.self_attn(
            q_norm, q_norm, q_norm, key_padding_mask=q_pad_mask, need_weights=False
        )
        x = q_tokens + sa_out

        x_norm = self.norm2(x)
        ca_out, _ = self.cross_attn(
            x_norm, v_tokens, v_tokens, need_weights=False
        )
        x = x + ca_out

        return x + self.ffn(self.norm3(x))


class CrossModalPredictor(nn.Module):
    """Cross-Modal Predictor ``P(S_V, S_Q) -> S_Y_hat``.

    Prepends a learnable ``[PRED]`` readout token to the query tokens ``S_Q``
    and applies bidirectional self-attention + cross-attention over visual
    tokens ``S_V``, projecting the readout directly into continuous target
    embedding space ``R^{B x D}``.
    """

    def __init__(
        self,
        d_model: int = 64,
        embed_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed_dim = embed_dim

        self.pred_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _CrossModalPredictorBlock(d_model, num_heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )
        nn.init.orthogonal_(self.proj[-1].weight, gain=1.5)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
        query_pad_mask: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict continuous target embedding ``S_Y_hat`` from ``(S_V, S_Q)``."""
        batch_size = visual_tokens.shape[0]
        pred_tok = self.pred_token.expand(batch_size, 1, -1)
        x = torch.cat([pred_tok, query_tokens], dim=1)  # (B, 1 + L_q, D)

        if query_pad_mask is not None:
            pred_pad = torch.zeros(
                (batch_size, 1), dtype=torch.bool, device=query_pad_mask.device
            )
            full_pad_mask = torch.cat([pred_pad, query_pad_mask], dim=1)
        else:
            full_pad_mask = None

        for block in self.blocks:
            x = block(x, visual_tokens, q_pad_mask=full_pad_mask)

        x = self.norm(x)
        readout = x[:, 0]  # [PRED] token readout
        raw = self.proj(readout)
        normalized = F.normalize(raw, p=2, dim=-1)
        if return_raw:
            return normalized, raw
        return normalized


class LatentTextDecoder(nn.Module):
    """Lightweight on-demand decoder mapping continuous ``S_Y_hat`` to discrete tokens.

    In VL-JEPA, this decoder is decoupled from JEPA representation learning and
    invoked ONLY on demand (e.g., for open-ended generation or triggered frames
    in ``SelectiveStreamDecoder``). Tracks ``decode_calls`` and
    ``decoded_samples`` to verify on-demand execution.

    Args:
        vocab_size: Output vocabulary size.
        embed_dim: Dimension of input continuous embedding ``S_Y_hat``.
        hidden_dim: Recurrent hidden dimension.
        max_len: Default maximum generated token length.
        pad_token_id: Padding token id (default ``0``).
        bos_token_id: Beginning-of-sequence token id (default ``1``).
        eos_token_id: End-of-sequence token id (default ``2``).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        max_len: int = 8,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        self.token_embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_token_id)
        self.init_hidden = nn.Linear(embed_dim, hidden_dim)
        self.cond_proj = nn.Linear(embed_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)

        self.decode_calls: int = 0
        self.decoded_samples: int = 0

    def reset_counters(self) -> None:
        """Reset on-demand invocation counters."""
        self.decode_calls = 0
        self.decoded_samples = 0

    def forward(
        self,
        embeddings: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced decoding logits ``(B, L, V)`` predicting ``target_tokens``."""
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected embeddings of shape (B, D), got {tuple(embeddings.shape)}"
            )
        if target_tokens.ndim != 2:
            raise ValueError(
                f"Expected target_tokens of shape (B, L), got {tuple(target_tokens.shape)}"
            )
        batch_size, seq_len = target_tokens.shape
        bos = torch.full(
            (batch_size, 1),
            self.bos_token_id,
            dtype=target_tokens.dtype,
            device=target_tokens.device,
        )
        decoder_in = torch.cat([bos, target_tokens[:, :-1]], dim=1)  # (B, L)

        tok_emb = self.token_embed(decoder_in)  # (B, L, H)
        cond = self.cond_proj(embeddings).unsqueeze(1).expand(-1, seq_len, -1)
        gru_in = torch.cat([tok_emb, cond], dim=-1)  # (B, L, 2H)

        h0 = torch.tanh(self.init_hidden(embeddings)).unsqueeze(0)  # (1, B, H)
        out, _ = self.gru(gru_in, h0)
        return self.lm_head(self.out_norm(out))

    def compute_loss(
        self,
        embeddings: torch.Tensor,
        target_tokens: torch.Tensor,
        detach_embeddings: bool = True,
    ) -> torch.Tensor:
        """Compute token cross-entropy loss for training the lightweight decoder."""
        emb = embeddings.detach() if detach_embeddings else embeddings
        logits = self.forward(emb, target_tokens)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            target_tokens.reshape(-1),
            ignore_index=self.pad_token_id,
        )

    @torch.no_grad()
    def generate(
        self,
        embeddings: torch.Tensor,
        max_len: int | None = None,
    ) -> torch.Tensor:
        """Greedily decode continuous embeddings ``(B, D)`` into token ids ``(B, L)``."""
        if embeddings.ndim == 1:
            embeddings = embeddings.unsqueeze(0)
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected embeddings of shape (B, D) or (D,), got {tuple(embeddings.shape)}"
            )

        steps = self.max_len if max_len is None else max_len
        batch_size = embeddings.shape[0]
        device = embeddings.device

        self.decode_calls += 1
        self.decoded_samples += batch_size

        h = torch.tanh(self.init_hidden(embeddings)).unsqueeze(0)  # (1, B, H)
        cond = self.cond_proj(embeddings).unsqueeze(1)  # (B, 1, H)
        prev_tok = torch.full(
            (batch_size, 1), self.bos_token_id, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        outputs = torch.full(
            (batch_size, steps), self.pad_token_id, dtype=torch.long, device=device
        )

        for step in range(steps):
            tok_emb = self.token_embed(prev_tok)  # (B, 1, H)
            gru_in = torch.cat([tok_emb, cond], dim=-1)
            out, h = self.gru(gru_in, h)
            logits = self.lm_head(self.out_norm(out.squeeze(1)))  # (B, V)
            next_tok = logits.argmax(dim=-1)  # (B,)
            next_tok = torch.where(
                finished,
                torch.full_like(next_tok, self.pad_token_id),
                next_tok,
            )
            outputs[:, step] = next_tok
            finished = finished | next_tok.eq(self.eos_token_id)
            prev_tok = next_tok.unsqueeze(1)
            if finished.all():
                break

        return outputs


class VLJEPA(nn.Module):
    """Vision-Language Joint Embedding Predictive Architecture (Meta FAIR, 2025/2026).

    Combines an X-Encoder (vision), Query Encoder (prompt/question), Y-Encoder
    (target text), Cross-Modal Predictor ``P(S_V, S_Q) -> S_Y_hat``, bidirectional
    InfoNCE + optional SIGReg loss, unified zero-shot classification / retrieval
    in continuous latent space, and an on-demand ``LatentTextDecoder``.

    Args:
        vocab_size: Token vocabulary size shared across query, target, and decoder.
        in_channels: Input visual channels (default ``3``).
        d_model: Internal Transformer / token width (default ``64``).
        embed_dim: Shared continuous target embedding dimension ``D`` (default ``32``).
        grid_size: Visual spatial token grid size ``G`` (default ``4`` -> 16 tokens/frame).
        num_heads: Multi-head attention heads (default ``4``).
        predictor_layers: Number of cross-modal predictor blocks (default ``2``).
        text_layers: Number of Transformer layers in query and target encoders (default ``1``).
        max_query_len: Maximum query sequence length (default ``32``).
        max_target_len: Maximum target sequence length (default ``16``).
        max_frames: Maximum temporal frames for video clip embeddings (default ``64``).
        pad_token_id: Padding token id (default ``0``).
        bos_token_id: Beginning-of-sequence token id for on-demand decoder (default ``1``).
        eos_token_id: End-of-sequence token id for on-demand decoder (default ``2``).
        temperature: Initial InfoNCE temperature ``tau`` (default ``0.07``).
        learnable_temperature: Whether to optimize temperature via log logit-scale.
        sigreg_weight: Optional SIGReg weight preventing collapse (default ``0.05``;
            set to ``0.0`` to disable SIGReg).
        sigreg_num_slices: Number of random unit projections for SIGReg (default ``128``).
        dropout: Dropout rate (default ``0.0``).
    """

    def __init__(
        self,
        vocab_size: int,
        in_channels: int = 3,
        d_model: int = 64,
        embed_dim: int = 32,
        grid_size: int = 4,
        num_heads: int = 4,
        predictor_layers: int = 2,
        text_layers: int = 1,
        max_query_len: int = 32,
        max_target_len: int = 16,
        max_frames: int = 64,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        temperature: float = 0.07,
        learnable_temperature: bool = True,
        sigreg_weight: float = 0.05,
        sigreg_num_slices: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {vocab_size}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if sigreg_weight < 0.0:
            raise ValueError(f"sigreg_weight must be >= 0, got {sigreg_weight}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed_dim = embed_dim
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.sigreg_weight = float(sigreg_weight)

        self.x_encoder = VisionXEncoder(
            in_channels=in_channels,
            d_model=d_model,
            grid_size=grid_size,
            base_channels=max(16, d_model // 2),
            max_frames=max_frames,
        )
        self.query_encoder = QueryEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=text_layers,
            max_len=max_query_len,
            pad_token_id=pad_token_id,
            dropout=dropout,
        )
        self.y_encoder = TextYEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=text_layers,
            max_len=max_target_len,
            pad_token_id=pad_token_id,
            dropout=dropout,
        )
        self.predictor = CrossModalPredictor(
            d_model=d_model,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=predictor_layers,
            dropout=dropout,
        )
        self.sigreg = SIGReg(num_slices=sigreg_num_slices)

        init_logit_scale = math.log(1.0 / temperature)
        if learnable_temperature:
            self.logit_scale = nn.Parameter(torch.tensor(init_logit_scale))
        else:
            self.register_buffer("logit_scale", torch.tensor(init_logit_scale))

        # On-demand decoder: NEVER invoked during JEPA training, classification, or retrieval
        self.text_decoder = LatentTextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=d_model,
            max_len=max_target_len,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )

    @property
    def temperature(self) -> torch.Tensor:
        """Current InfoNCE temperature clamped to a numerically safe range."""
        scale = self.logit_scale.exp().clamp(min=1.0, max=50.0)
        return 1.0 / scale

    def _broadcast_query(
        self, query: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """Normalize query shape ``(L_q,)``, ``(1, L_q)``, or ``(B, L_q)`` to ``(B, L_q)``."""
        if query.ndim == 1:
            query = query.unsqueeze(0)
        if query.ndim != 2:
            raise ValueError(
                f"Expected query of shape (L_q,) or (B, L_q), got {tuple(query.shape)}"
            )
        if query.shape[0] == 1 and batch_size > 1:
            return query.expand(batch_size, -1)
        if query.shape[0] != batch_size:
            raise ValueError(
                f"Query batch size {query.shape[0]} does not match vision batch size {batch_size}"
            )
        return query

    def encode_vision(self, vision: torch.Tensor) -> torch.Tensor:
        """Encode image frames ``(B, C, H, W)`` or video clips ``(B, T, C, H, W)`` to ``S_V``."""
        return self.x_encoder(vision)

    def encode_query(
        self,
        query_tokens: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode query tokens ``(B, L_q)`` to ``(S_Q, pad_mask)``."""
        return self.query_encoder(query_tokens, attention_mask=query_mask)

    def encode_target(
        self,
        target_tokens: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode target text tokens ``(B, L_y)`` to L2-normalized ``S_Y``."""
        return self.y_encoder(
            target_tokens, attention_mask=target_mask, return_raw=return_raw
        )

    def predict(
        self,
        vision: torch.Tensor,
        query_tokens: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict continuous semantic target embedding ``S_Y_hat = P(S_V, S_Q)``."""
        batch_size = vision.shape[0]
        q_tokens = self._broadcast_query(query_tokens, batch_size)
        s_v = self.encode_vision(vision)
        s_q, q_pad_mask = self.encode_query(q_tokens, query_mask=query_mask)
        return self.predictor(
            s_v, s_q, query_pad_mask=q_pad_mask, return_raw=return_raw
        )

    def forward(
        self,
        vision: torch.Tensor,
        query_tokens: torch.Tensor,
        target_tokens: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run VL-JEPA forward pass in continuous embedding space."""
        batch_size = vision.shape[0]
        q_tokens = self._broadcast_query(query_tokens, batch_size)
        s_v = self.encode_vision(vision)
        s_q, q_pad_mask = self.encode_query(q_tokens, query_mask=query_mask)
        pred_emb = self.predictor(s_v, s_q, query_pad_mask=q_pad_mask)
        result: dict[str, torch.Tensor] = {
            "pred_embeddings": pred_emb,
            "visual_tokens": s_v,
            "query_tokens": s_q,
        }
        if target_tokens is not None:
            result["target_embeddings"] = self.encode_target(
                target_tokens, target_mask=target_mask
            )
        return result

    def compute_loss(
        self,
        vision: torch.Tensor,
        query_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        sigreg_weight: float | None = None,
        multi_positive: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute VL-JEPA training loss: bidirectional InfoNCE + optional SIGReg.

        Strictly operates in continuous embedding space without calling the
        text decoder or computing autoregressive token cross-entropy.

        Args:
            vision: Visual input ``(B, C, H, W)`` or ``(B, T, C, H, W)``.
            query_tokens: Query tokens ``(B, L_q)`` (or broadcastable ``(1, L_q)``/``(L_q,)``).
            target_tokens: Target text tokens ``(B, L_y)``.
            query_mask: Optional binary mask (1=valid, 0=pad) for ``query_tokens``.
            target_mask: Optional binary mask (1=valid, 0=pad) for ``target_tokens``.
            sigreg_weight: Optional override for ``self.sigreg_weight``.
            multi_positive: If ``True``, treat samples with identical target token
                sequences in the batch as shared positives (identical to standard
                diagonal InfoNCE when all batch targets are unique).
            generator: Optional PRNG generator for deterministic SIGReg slices.

        Returns:
            Dictionary with ``loss``, ``infonce_loss``, ``sigreg_loss``,
            ``pred_embeddings``, ``target_embeddings``, and ``temperature``.
        """
        pred_emb, pred_raw = self.predict(
            vision, query_tokens, query_mask=query_mask, return_raw=True
        )
        target_emb, target_raw = self.encode_target(
            target_tokens, target_mask=target_mask, return_raw=True
        )

        pos_mask: torch.Tensor | None = None
        if multi_positive:
            pos_mask = (
                target_tokens.unsqueeze(1) == target_tokens.unsqueeze(0)
            ).all(dim=-1)

        temp = self.temperature
        infonce_loss = bidirectional_infonce_loss(
            pred_emb, target_emb, temperature=temp, pos_mask=pos_mask
        )

        weight = self.sigreg_weight if sigreg_weight is None else float(sigreg_weight)
        if weight > 0.0:
            sigreg_loss = 0.5 * (
                self.sigreg(pred_raw, generator=generator)
                + self.sigreg(target_raw, generator=generator)
            )
            total_loss = infonce_loss + weight * sigreg_loss
        else:
            sigreg_loss = torch.zeros((), device=pred_emb.device, dtype=pred_emb.dtype)
            total_loss = infonce_loss

        return {
            "loss": total_loss,
            "infonce_loss": infonce_loss,
            "sigreg_loss": sigreg_loss,
            "pred_embeddings": pred_emb,
            "target_embeddings": target_emb,
            "temperature": temp.detach(),
        }

    def compute_decoder_loss(
        self,
        vision: torch.Tensor,
        query_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        use_target_embeddings: bool = False,
        detach_embeddings: bool = True,
    ) -> torch.Tensor:
        """Train the lightweight on-demand ``LatentTextDecoder`` from continuous embeddings.

        By default detaches JEPA embeddings so decoder training does not disturb
        the continuous JEPA latent space.
        """
        if use_target_embeddings:
            emb = self.encode_target(target_tokens)
        else:
            emb = self.predict(vision, query_tokens)
        return self.text_decoder.compute_loss(
            emb, target_tokens, detach_embeddings=detach_embeddings
        )

    @torch.no_grad()
    def decode_embeddings(
        self,
        embeddings: torch.Tensor,
        max_len: int | None = None,
    ) -> torch.Tensor:
        """Invoke the lightweight ``LatentTextDecoder`` on demand."""
        return self.text_decoder.generate(embeddings, max_len=max_len)

    @torch.no_grad()
    def classify_zero_shot(
        self,
        vision: torch.Tensor,
        query: torch.Tensor,
        candidate_target_tokens: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        candidate_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Rank candidate classes via cosine similarity in continuous target space.

        Does NOT invoke the text decoder.

        Args:
            vision: Visual inputs ``(B, C, H, W)`` or ``(B, T, C, H, W)``.
            query: Prompt tokens ``(B, L_q)``, ``(1, L_q)``, or ``(L_q,)``.
            candidate_target_tokens: Candidate class token sequences ``(K, L_y)``.
            query_mask: Optional attention mask for ``query``.
            candidate_mask: Optional attention mask for ``candidate_target_tokens``.

        Returns:
            Dictionary containing ``similarities`` ``(B, K)``, ``rankings`` ``(B, K)``,
            ``pred_indices`` ``(B,)``, ``pred_embeddings`` ``(B, D)``, and
            ``candidate_embeddings`` ``(K, D)``.
        """
        pred_emb = self.predict(vision, query, query_mask=query_mask)  # (B, D)
        cand_emb = self.encode_target(
            candidate_target_tokens, target_mask=candidate_mask
        )  # (K, D)
        similarities = pred_emb @ cand_emb.T  # (B, K)
        rankings = torch.argsort(similarities, dim=-1, descending=True)
        return {
            "similarities": similarities,
            "rankings": rankings,
            "pred_indices": rankings[:, 0],
            "pred_embeddings": pred_emb,
            "candidate_embeddings": cand_emb,
        }

    @torch.no_grad()
    def retrieve_text_to_vision(
        self,
        vision_bank: torch.Tensor,
        query: torch.Tensor,
        text_queries: torch.Tensor,
        top_k: int | None = None,
        query_mask: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Cross-modal text-to-vision retrieval in shared continuous target space.

        Does NOT invoke the text decoder.

        Args:
            vision_bank: Gallery of visual items ``(N_v, C, H, W)`` or ``(N_v, T, C, H, W)``.
            query: Query prompt used to map visual items into target space
                (``(L_q,)``, ``(1, L_q)``, or ``(N_v, L_q)``).
            text_queries: Target text queries ``(N_q, L_y)``.
            top_k: Optional number of top retrieved visual indices to return.
            query_mask: Optional mask for ``query``.
            text_mask: Optional mask for ``text_queries``.

        Returns:
            Dictionary with ``similarities`` ``(N_q, N_v)``, ``rankings``
            ``(N_q, K)``, ``top1_indices`` ``(N_q,)``, ``text_embeddings``
            ``(N_q, D)``, and ``vision_embeddings`` ``(N_v, D)``.
        """
        vision_emb = self.predict(vision_bank, query, query_mask=query_mask)  # (N_v, D)
        text_emb = self.encode_target(text_queries, target_mask=text_mask)  # (N_q, D)
        similarities = text_emb @ vision_emb.T  # (N_q, N_v)
        rankings = torch.argsort(similarities, dim=-1, descending=True)
        if top_k is not None:
            k = min(int(top_k), vision_emb.shape[0])
            rankings = rankings[:, :k]
        return {
            "similarities": similarities,
            "rankings": rankings,
            "top1_indices": rankings[:, 0],
            "text_embeddings": text_emb,
            "vision_embeddings": vision_emb,
        }


@dataclass
class SelectiveDecodeResult:
    """Output of ``SelectiveStreamDecoder`` over a streaming frame sequence."""

    decoded_indices: list[int]
    decoded_outputs: torch.Tensor
    frame_outputs: torch.Tensor
    embeddings: torch.Tensor
    smoothed_embeddings: torch.Tensor
    distances: torch.Tensor
    total_frames: int
    num_decodes: int
    decode_ratio: float
    speedup_factor: float

    def __getitem__(self, key: str):
        return getattr(self, key)


class SelectiveStreamDecoder:
    """VL-JEPA Embedding-Guided Selective Streaming Decoder (arXiv:2512.10942).

    Given a streaming frame sequence ``(T, C, H, W)`` and query prompt:
      1. Computes continuous semantic embeddings ``S_Y_hat_t`` at every frame.
      2. Tracks optional smoothed embeddings (moving window or EMA) for
         noise-robust semantic change-point detection.
      3. Invokes the text decoder on frame 0 and thereafter ONLY when the
         semantic cosine distance ``1 - cos(S_smooth_t, S_last_decoded)``
         reaches or exceeds ``threshold`` (respecting ``min_gap``).
      4. Carries forward the most recent decoded output across semantically
         stationary frames, yielding ``speedup_factor = T / num_decodes``.

    Args:
        model: Trained ``VLJEPA`` model.
        threshold: Cosine distance trigger threshold in ``[0.0, 2.0]`` (default ``0.25``).
        ema_alpha: Exponential moving average smoothing factor in ``(0.0, 1.0]``
            (``1.0`` disables EMA smoothing for raw frame-to-last-decoded distance).
        smoothing_window: Causal sliding-window average length ``>= 1``
            (``1`` disables window smoothing).
        min_gap: Minimum frame interval between consecutive decodes (default ``1``).
        max_decode_len: Optional maximum token length passed to ``LatentTextDecoder``.
    """

    def __init__(
        self,
        model: VLJEPA,
        threshold: float = 0.25,
        ema_alpha: float = 1.0,
        smoothing_window: int = 1,
        min_gap: int = 1,
        max_decode_len: int | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 2.0:
            raise ValueError(f"threshold must be in [0, 2], got {threshold}")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if smoothing_window < 1:
            raise ValueError(f"smoothing_window must be >= 1, got {smoothing_window}")
        if min_gap < 1:
            raise ValueError(f"min_gap must be >= 1, got {min_gap}")

        self.model = model
        self.threshold = float(threshold)
        self.ema_alpha = float(ema_alpha)
        self.smoothing_window = int(smoothing_window)
        self.min_gap = int(min_gap)
        self.max_decode_len = max_decode_len

    @torch.no_grad()
    def decode_stream(
        self,
        frames: torch.Tensor,
        query: torch.Tensor,
        decoder_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> SelectiveDecodeResult:
        """Run embedding-guided selective decoding on a video frame stream.

        Args:
            frames: Streaming frames of shape ``(T, C, H, W)`` (or ``(1, T, C, H, W)``).
            query: Prompt tokens of shape ``(L_q,)``, ``(1, L_q)``, or ``(T, L_q)``.
            decoder_fn: Optional custom callable mapping ``(1, D)`` embedding to
                decoded output tensor ``(1, L)``; defaults to ``model.decode_embeddings``.

        Returns:
            ``SelectiveDecodeResult`` with ``decoded_indices``, ``decoded_outputs``,
            ``frame_outputs``, ``decode_ratio``, ``speedup_factor``, ``distances``,
            and continuous ``embeddings``.
        """
        if frames.ndim == 5 and frames.shape[0] == 1:
            frames = frames.squeeze(0)
        if frames.ndim != 4 or frames.shape[0] < 1:
            raise ValueError(
                f"Expected frames of shape (T>=1, C, H, W), got {tuple(frames.shape)}"
            )

        total_frames = frames.shape[0]
        decode = (
            decoder_fn
            if decoder_fn is not None
            else lambda emb: self.model.decode_embeddings(
                emb, max_len=self.max_decode_len
            )
        )

        # Compute continuous S_Y_hat_t for every frame in latent space
        embeddings = self.model.predict(frames, query)  # (T, D), L2-normalized

        smoothed_list: list[torch.Tensor] = []
        distances = torch.zeros(total_frames, device=embeddings.device, dtype=embeddings.dtype)
        decoded_indices: list[int] = []
        decoded_outputs_list: list[torch.Tensor] = []
        frame_outputs_list: list[torch.Tensor] = []

        window_buffer: list[torch.Tensor] = []
        ema_state: torch.Tensor | None = None
        last_decoded_emb: torch.Tensor | None = None
        last_decode_idx = -self.min_gap
        active_output: torch.Tensor | None = None

        for t in range(total_frames):
            e_t = embeddings[t]

            if t == 0:
                s_t = e_t
                dist = torch.zeros((), device=embeddings.device, dtype=embeddings.dtype)
                should_decode = True
            else:
                if self.smoothing_window > 1:
                    window_buffer.append(e_t)
                    if len(window_buffer) > self.smoothing_window:
                        window_buffer.pop(0)
                    s_t = F.normalize(torch.stack(window_buffer, dim=0).mean(dim=0), p=2, dim=-1)
                elif self.ema_alpha < 1.0:
                    assert ema_state is not None
                    s_t = F.normalize(
                        self.ema_alpha * e_t + (1.0 - self.ema_alpha) * ema_state,
                        p=2,
                        dim=-1,
                    )
                else:
                    s_t = e_t

                assert last_decoded_emb is not None
                cos_sim = torch.dot(s_t, last_decoded_emb).clamp(-1.0, 1.0)
                dist = (1.0 - cos_sim).clamp(0.0, 2.0)
                should_decode = bool(
                    dist.item() >= self.threshold
                    and (t - last_decode_idx) >= self.min_gap
                )

            distances[t] = dist
            smoothed_list.append(s_t)

            if should_decode:
                out_t = decode(e_t.unsqueeze(0)).squeeze(0)
                decoded_indices.append(t)
                decoded_outputs_list.append(out_t)
                active_output = out_t
                last_decoded_emb = e_t
                last_decode_idx = t
                # Reset smoothing state at detected change-point to avoid blending scenes
                ema_state = e_t
                window_buffer = [e_t]
            else:
                ema_state = s_t

            assert active_output is not None
            frame_outputs_list.append(active_output)

        decoded_outputs = torch.stack(decoded_outputs_list, dim=0)
        frame_outputs = torch.stack(frame_outputs_list, dim=0)
        smoothed_embeddings = torch.stack(smoothed_list, dim=0)
        num_decodes = len(decoded_indices)
        decode_ratio = num_decodes / total_frames
        speedup_factor = total_frames / num_decodes

        return SelectiveDecodeResult(
            decoded_indices=decoded_indices,
            decoded_outputs=decoded_outputs,
            frame_outputs=frame_outputs,
            embeddings=embeddings,
            smoothed_embeddings=smoothed_embeddings,
            distances=distances,
            total_frames=total_frames,
            num_decodes=num_decodes,
            decode_ratio=decode_ratio,
            speedup_factor=speedup_factor,
        )

    def __call__(
        self,
        frames: torch.Tensor,
        query: torch.Tensor,
        decoder_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> SelectiveDecodeResult:
        return self.decode_stream(frames, query, decoder_fn=decoder_fn)


__all__ = [
    "bidirectional_infonce_loss",
    "VisionXEncoder",
    "QueryEncoder",
    "TextYEncoder",
    "CrossModalPredictor",
    "LatentTextDecoder",
    "VLJEPA",
    "SelectiveDecodeResult",
    "SelectiveStreamDecoder",
]
