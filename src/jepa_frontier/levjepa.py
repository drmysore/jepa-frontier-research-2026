"""LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics.

Reference:
    "LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics."
    arXiv:2608.27395 (Aug 27, 2026), MLO-lab/LeVJEPA.

Key architectural & algorithmic components:
  1. Single unified video encoder + small projector MLP: ZERO EMA teacher,
     ZERO stop-gradient, and ZERO separate predictor network.
  2. Single-hyperparameter (``lambd``) collapse-free objective combining
     multi-view MSE invariance (pulling local views toward global views) with
     ``lambd * SIGReg`` (Sketched Isotropic Gaussian Regularization).
  3. Aggressive uniform random token dropping (up to ``drop_ratio=0.95``) while
     guaranteeing at least ``min_keep`` tokens per frame so attention/FFN compute
     scales strictly with the kept tokens.
  4. Optional block-causal cross-frame attention so tokens in frame ``t`` attend
     freely to all visible tokens in frames ``<= t`` and never to future frames
     ``> t``, enabling streaming and autoregressive world modeling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    if len(value) != 2:
        raise ValueError(f"Expected int or 2-tuple, got {value!r}")
    return (int(value[0]), int(value[1]))


def build_block_causal_mask_from_frame_ids(
    frame_ids: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build an additive block-causal attention mask from per-token frame indices.

    Tokens with frame index ``t`` may attend to all tokens with frame index ``<= t``
    and are masked (``-inf``) from attending to tokens with frame index ``> t``.

    Args:
        frame_ids: Integer tensor of shape ``(L,)`` or ``(B, L)``.
        dtype: Floating-point dtype for the returned additive mask.

    Returns:
        Additive float mask of shape ``(L, L)`` (for 1D input) or ``(B, 1, L, L)``
        (for 2D input), with ``0.0`` for allowed entries and ``-inf`` for future
        entries. Compatible with both ``F.scaled_dot_product_attention`` and
        ``nn.MultiheadAttention``.
    """
    if frame_ids.ndim == 1:
        future = frame_ids.unsqueeze(0) > frame_ids.unsqueeze(1)  # (L, L)
        mask = torch.zeros(future.shape, dtype=dtype, device=frame_ids.device)
        mask.masked_fill_(future, float("-inf"))
        return mask
    if frame_ids.ndim == 2:
        future = frame_ids.unsqueeze(1) > frame_ids.unsqueeze(2)  # (B, L, L)
        mask = torch.zeros(future.shape, dtype=dtype, device=frame_ids.device)
        mask.masked_fill_(future, float("-inf"))
        return mask.unsqueeze(1)  # (B, 1, L, L)
    raise ValueError(
        f"Expected frame_ids of shape (L,) or (B, L), got {tuple(frame_ids.shape)}"
    )


def build_block_causal_mask(
    num_frames: int,
    tokens_per_frame: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build an additive block-causal cross-frame attention mask.

    Tokens belonging to frame ``t`` attend freely to all tokens in frames
    ``0..t`` and never to future frames ``> t``.

    Args:
        num_frames: Number of video frames ``T >= 1``.
        tokens_per_frame: Number of spatial tokens per frame ``S >= 1``.
        device: Optional target device for the mask tensor.

    Returns:
        Additive float mask of shape ``(T * S, T * S)`` containing ``0.0`` for
        allowed query-key pairs and ``-inf`` for future-frame key pairs.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if tokens_per_frame < 1:
        raise ValueError(f"tokens_per_frame must be >= 1, got {tokens_per_frame}")
    frame_ids = torch.arange(
        num_frames, device=device, dtype=torch.long
    ).repeat_interleave(tokens_per_frame)
    return build_block_causal_mask_from_frame_ids(frame_ids, dtype=torch.float32)


def random_token_drop(
    tokens: torch.Tensor,
    pos_ids: torch.Tensor,
    drop_ratio: float,
    generator: torch.Generator | None = None,
    min_keep: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Uniformly drop patch tokens while preserving at least ``min_keep`` per frame.

    Supports aggressive dropping (e.g. ``drop_ratio=0.75`` up to ``0.95``) and
    returns a compact dense tensor containing only kept tokens so downstream
    Transformer compute scales strictly with the kept sequence length.

    Args:
        tokens: Patch token tensor of shape ``(B, L, D)``.
        pos_ids: Integer frame-index tensor of shape ``(L,)`` or ``(B, L)``.
        drop_ratio: Fraction of tokens to drop, in ``[0.0, 1.0)``.
        generator: Optional PRNG generator for deterministic token sampling.
        min_keep: Minimum number of tokens guaranteed to survive per frame
            (capped by the number of tokens available in that frame).

    Returns:
        Tuple ``(kept_tokens, kept_frame_ids, keep_ratio)`` where:
            - ``kept_tokens`` has shape ``(B, K, D)`` (chronologically sorted),
            - ``kept_frame_ids`` has shape ``(B, K)`` aligned with ``kept_tokens``,
            - ``keep_ratio`` is the realized fraction ``K / L`` as a float.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected tokens of shape (B, L, D), got {tuple(tokens.shape)}")
    if not 0.0 <= drop_ratio < 1.0:
        raise ValueError(f"drop_ratio must be in [0.0, 1.0), got {drop_ratio}")
    if min_keep < 1:
        raise ValueError(f"min_keep must be >= 1, got {min_keep}")

    batch_size, seq_len, dim = tokens.shape
    if seq_len == 0:
        raise ValueError("tokens sequence length L must be >= 1")

    if pos_ids.ndim == 1:
        if pos_ids.shape[0] != seq_len:
            raise ValueError(
                f"pos_ids length {pos_ids.shape[0]} does not match tokens length {seq_len}"
            )
        shared_layout = True
        frame_ids_1d = pos_ids.to(device=tokens.device, dtype=torch.long)
        frame_ids_b = frame_ids_1d.unsqueeze(0).expand(batch_size, seq_len)
    elif pos_ids.ndim == 2:
        if pos_ids.shape != (batch_size, seq_len):
            raise ValueError(
                f"Expected pos_ids shape {(batch_size, seq_len)}, got {tuple(pos_ids.shape)}"
            )
        shared_layout = False
        frame_ids_b = pos_ids.to(device=tokens.device, dtype=torch.long)
    else:
        raise ValueError(
            f"Expected pos_ids of shape (L,) or (B, L), got {tuple(pos_ids.shape)}"
        )

    if drop_ratio == 0.0:
        return tokens, frame_ids_b.clone(), 1.0

    # Uniform random priorities in [0, 1).
    scores = torch.rand(
        (batch_size, seq_len),
        device=tokens.device,
        dtype=torch.float32,
        generator=generator,
    )

    if shared_layout:
        unique_frames = torch.unique(frame_ids_1d, sorted=True)
        total_min_keep = 0
        for f in unique_frames.tolist():
            f_idx = torch.nonzero(frame_ids_1d == f, as_tuple=False).squeeze(-1)
            m_f = min(min_keep, int(f_idx.numel()))
            total_min_keep += m_f
            # Boost m_f uniformly random tokens in frame f strictly above [0, 1).
            f_scores = scores.index_select(1, f_idx)  # (B, count_f)
            top_local = torch.topk(f_scores, k=m_f, dim=1, sorted=False).indices
            boost_idx = f_idx[top_local]  # (B, m_f)
            scores.scatter_add_(
                1,
                boost_idx,
                torch.full_like(boost_idx, 2.0, dtype=scores.dtype),
            )
    else:
        unique_frames = torch.unique(frame_ids_b, sorted=True)
        per_sample_min_keep = torch.zeros(
            batch_size, dtype=torch.long, device=tokens.device
        )
        for f in unique_frames.tolist():
            in_frame = frame_ids_b == f  # (B, L)
            counts = in_frame.sum(dim=1)  # (B,)
            m_b = torch.clamp(counts, max=min_keep)
            per_sample_min_keep = per_sample_min_keep + m_b
            # Mask non-frame positions to -inf so topk only picks from frame f.
            masked_scores = scores.masked_fill(~in_frame, float("-inf"))
            max_m = int(m_b.max().item())
            if max_m > 0:
                top_idx = torch.topk(masked_scores, k=max_m, dim=1, sorted=False).indices
                valid = (
                    torch.arange(max_m, device=tokens.device).unsqueeze(0)
                    < m_b.unsqueeze(1)
                )
                boost = torch.where(
                    valid,
                    torch.full((batch_size, max_m), 2.0, dtype=scores.dtype, device=tokens.device),
                    torch.zeros((batch_size, max_m), dtype=scores.dtype, device=tokens.device),
                )
                scores.scatter_add_(1, top_idx, boost)
        total_min_keep = int(per_sample_min_keep.max().item())

    k_target = max(total_min_keep, min(seq_len, int(round((1.0 - drop_ratio) * seq_len))))
    if k_target >= seq_len:
        return tokens, frame_ids_b.clone(), 1.0

    keep_idx = torch.topk(scores, k=k_target, dim=1, sorted=False).indices
    keep_idx, _ = torch.sort(keep_idx, dim=1)

    kept_tokens = torch.gather(
        tokens, 1, keep_idx.unsqueeze(-1).expand(-1, -1, dim)
    )
    kept_frame_ids = torch.gather(frame_ids_b, 1, keep_idx)
    keep_ratio = float(k_target) / float(seq_len)
    return kept_tokens, kept_frame_ids, keep_ratio


class _MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention backed by ``F.scaled_dot_product_attention``."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, hd)
        q, k, v = qkv.unbind(0)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
        )
        out = out.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        return self.proj(out)


class PreLNTransformerBlock(nn.Module):
    """Compact Pre-LN Transformer encoder block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        mlp_hidden = int(round(embed_dim * mlp_ratio))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = _MultiHeadSelfAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LeVJEPA(nn.Module):
    """Unified single-encoder LeVJEPA video representation learner.

    Eliminates EMA target networks, stop-gradient operators, and separate
    predictor networks by training a single Pre-LN Transformer encoder + small
    projector MLP directly with multi-view invariance + ``SIGReg``.

    Args:
        in_channels: Number of input video channels ``C``.
        img_size: Expected spatial frame size ``(H, W)`` (or int for square).
        patch_size: Spatial patch size ``(pH, pW)`` (or int for square).
        max_frames: Maximum number of frames supported by learned temporal embeddings.
        embed_dim: Transformer token embedding dimension ``D``.
        depth: Number of Pre-LN Transformer blocks.
        num_heads: Number of attention heads per block.
        mlp_ratio: Expansion ratio of the Transformer MLP hidden layer.
        proj_dim: Output dimension of the projector MLP (where loss is computed).
        proj_hidden_dim: Hidden dimension of the projector MLP (defaults to ``embed_dim``).
        causal: If ``True``, use block-causal cross-frame attention by default.
        use_cls_token: If ``True``, prepend a learnable clip ``[CLS]`` token.
            Under causal attention, ``[CLS]`` is assigned a virtual future frame id
            so it summarizes all frames while no patch token ever attends to it.
        dropout: Dropout rate inside Transformer blocks.
        num_slices: Number of random 1D projections ``M`` for ``SIGReg``.
        num_knots: Quadrature nodes ``K`` for ``SIGReg``.
        t_max: Upper integration limit for ``SIGReg``.
        scale_by_n: Whether to multiply the Epps-Pulley statistic by batch size.
    """

    def __init__(
        self,
        in_channels: int = 3,
        img_size: int | tuple[int, int] = 32,
        patch_size: int | tuple[int, int] = 8,
        max_frames: int = 16,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        proj_dim: int = 64,
        proj_hidden_dim: int | None = None,
        causal: bool = True,
        use_cls_token: bool = True,
        dropout: float = 0.0,
        num_slices: int = 256,
        num_knots: int = 17,
        t_max: float = 3.0,
        scale_by_n: bool = True,
    ) -> None:
        super().__init__()
        img_h, img_w = _to_2tuple(img_size)
        patch_h, patch_w = _to_2tuple(patch_size)
        if img_h % patch_h != 0 or img_w % patch_w != 0:
            raise ValueError(
                f"img_size {(img_h, img_w)} must be divisible by patch_size {(patch_h, patch_w)}"
            )
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        self.in_channels = in_channels
        self.img_size = (img_h, img_w)
        self.patch_size = (patch_h, patch_w)
        self.grid_h = img_h // patch_h
        self.grid_w = img_w // patch_w
        self.max_frames = max_frames
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
        self.causal = causal
        self.use_cls_token = use_cls_token

        # Unified patch embedding + factorized learned spatial/temporal pos embeds.
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(1, 1, self.grid_h * self.grid_w, embed_dim)
        )
        self.temporal_pos_embed = nn.Parameter(
            torch.zeros(1, max_frames, 1, embed_dim)
        )
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.register_parameter("cls_token", None)

        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        hidden = embed_dim if proj_hidden_dim is None else proj_hidden_dim
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )
        self.sigreg = SIGReg(
            num_slices=num_slices,
            num_knots=num_knots,
            t_max=t_max,
            scale_by_n=scale_by_n,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _get_spatial_pos_embed(
        self,
        grid_h: int,
        grid_w: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if grid_h == self.grid_h and grid_w == self.grid_w:
            return self.spatial_pos_embed.to(dtype=dtype)
        # Interpolate learned spatial positional embeddings for multi-crop local views.
        pos = self.spatial_pos_embed.reshape(
            1, self.grid_h, self.grid_w, self.embed_dim
        ).permute(0, 3, 1, 2)
        pos = F.interpolate(
            pos,
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        )
        return pos.permute(0, 2, 3, 1).reshape(1, 1, grid_h * grid_w, self.embed_dim).to(dtype=dtype)

    def patchify(self, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Patchify a video clip ``(B, T, C, H, W)`` into spatio-temporal tokens.

        Returns:
            Tuple ``(tokens, frame_ids, num_frames, tokens_per_frame)`` where:
                - ``tokens`` has shape ``(B, T * S, D)``,
                - ``frame_ids`` has shape ``(T * S,)``.
        """
        if clip.ndim != 5:
            raise ValueError(
                f"Expected video clip of shape (B, T, C, H, W), got {tuple(clip.shape)}"
            )
        batch_size, num_frames, channels, height, width = clip.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, got {channels}"
            )
        if num_frames < 1 or num_frames > self.max_frames:
            raise ValueError(
                f"num_frames ({num_frames}) must be in [1, {self.max_frames}]"
            )
        if height % self.patch_size[0] != 0 or width % self.patch_size[1] != 0:
            raise ValueError(
                f"Frame size {(height, width)} must be divisible by patch_size {self.patch_size}"
            )

        x = clip.reshape(batch_size * num_frames, channels, height, width)
        x = self.patch_embed(x)  # (B*T, D, Hp, Wp)
        grid_h, grid_w = x.shape[-2], x.shape[-1]
        tokens_per_frame = grid_h * grid_w

        x = x.flatten(2).transpose(1, 2)  # (B*T, S, D)
        x = x.reshape(batch_size, num_frames, tokens_per_frame, self.embed_dim)

        spatial_pos = self._get_spatial_pos_embed(grid_h, grid_w, dtype=x.dtype)
        temporal_pos = self.temporal_pos_embed[:, :num_frames, :, :].to(dtype=x.dtype)
        x = x + spatial_pos + temporal_pos

        tokens = x.reshape(batch_size, num_frames * tokens_per_frame, self.embed_dim)
        frame_ids = torch.arange(
            num_frames, device=clip.device, dtype=torch.long
        ).repeat_interleave(tokens_per_frame)
        return tokens, frame_ids, num_frames, tokens_per_frame

    def _run_transformer(
        self,
        tokens: torch.Tensor,
        frame_ids: torch.Tensor,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the unified Pre-LN Transformer on (possibly dropped) tokens.

        Returns:
            ``(clip_embed, patch_out)`` with shapes ``(B, D)`` and ``(B, K, D)``.
        """
        batch_size = tokens.shape[0]
        if self.cls_token is not None:
            cls = self.cls_token.to(dtype=tokens.dtype).expand(batch_size, 1, -1)
            x = torch.cat([cls, tokens], dim=1)
            if causal:
                # Assign [CLS] a frame id strictly beyond all video frames so it can
                # aggregate the entire clip without leaking future information into
                # any patch token t < max_frames.
                cls_id_val = self.max_frames
                if frame_ids.ndim == 1:
                    cls_id = torch.tensor(
                        [cls_id_val], device=tokens.device, dtype=frame_ids.dtype
                    )
                    full_frame_ids = torch.cat([cls_id, frame_ids], dim=0)
                else:
                    cls_id = torch.full(
                        (batch_size, 1),
                        cls_id_val,
                        device=tokens.device,
                        dtype=frame_ids.dtype,
                    )
                    full_frame_ids = torch.cat([cls_id, frame_ids], dim=1)
                attn_mask = build_block_causal_mask_from_frame_ids(
                    full_frame_ids, dtype=tokens.dtype
                )
            else:
                attn_mask = None
        else:
            x = tokens
            attn_mask = (
                build_block_causal_mask_from_frame_ids(frame_ids, dtype=tokens.dtype)
                if causal
                else None
            )

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        x = self.norm(x)

        if self.cls_token is not None:
            return x[:, 0], x[:, 1:]
        return x.mean(dim=1), x

    def _encode_clip_with_ratio(
        self,
        clip: torch.Tensor,
        drop_ratio: float = 0.0,
        generator: torch.Generator | None = None,
        causal: bool | None = None,
        min_keep: int = 1,
    ) -> tuple[torch.Tensor, float]:
        use_causal = self.causal if causal is None else causal
        tokens, frame_ids, _, _ = self.patchify(clip)
        if drop_ratio > 0.0:
            tokens, kept_frame_ids, keep_ratio = random_token_drop(
                tokens,
                frame_ids,
                drop_ratio=drop_ratio,
                generator=generator,
                min_keep=min_keep,
            )
        else:
            kept_frame_ids = frame_ids
            keep_ratio = 1.0
        clip_embed, _ = self._run_transformer(tokens, kept_frame_ids, causal=use_causal)
        return clip_embed, keep_ratio

    def encode_clip(
        self,
        clip: torch.Tensor,
        drop_ratio: float = 0.0,
        generator: torch.Generator | None = None,
        return_projected: bool = False,
        causal: bool | None = None,
        min_keep: int = 1,
    ) -> torch.Tensor:
        """Encode a video clip ``(B, T, C, H, W)`` into a clip embedding."""
        embed, _ = self._encode_clip_with_ratio(
            clip,
            drop_ratio=drop_ratio,
            generator=generator,
            causal=causal,
            min_keep=min_keep,
        )
        return self.projector(embed) if return_projected else embed

    def encode_frames_causal(self, clip: torch.Tensor) -> torch.Tensor:
        """Return strictly causal per-frame representations of shape ``(B, T, D)``.

        Always enforces block-causal cross-frame attention with zero token
        dropping, so perturbing any future frame ``t' > t`` produces zero change
        in output frame ``t``.
        """
        tokens, frame_ids, num_frames, tokens_per_frame = self.patchify(clip)
        _, patch_out = self._run_transformer(tokens, frame_ids, causal=True)
        batch_size = clip.shape[0]
        frame_tokens = patch_out.reshape(
            batch_size, num_frames, tokens_per_frame, self.embed_dim
        )
        return frame_tokens.mean(dim=2)

    def forward(
        self,
        clips: torch.Tensor,
        drop_ratio: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Encode clips and return projected embeddings of shape ``(B, proj_dim)``."""
        return self.encode_clip(
            clips,
            drop_ratio=drop_ratio,
            generator=generator,
            return_projected=True,
        )

    def compute_loss(
        self,
        global_clips: torch.Tensor,
        local_clips: torch.Tensor,
        drop_ratio: float = 0.75,
        lambd: float = 0.02,
        generator: torch.Generator | None = None,
        min_keep: int = 1,
    ) -> dict[str, torch.Tensor | float]:
        """Compute LeVJEPA's single-hyperparameter collapse-free objective.

        Encodes both global and local views through the same unified encoder
        and projector (zero EMA teacher, zero stop-gradient, zero predictor)
        with aggressive uniform random token dropping, and minimizes:
            ``L = MSE(z_local, z_global_mean) + lambd * mean_v SIGReg(z_v)``

        Args:
            global_clips: Tensor of shape ``(B, T_g, C, H_g, W_g)`` or
                ``(V_g, B, T_g, C, H_g, W_g)``.
            local_clips: Tensor of shape ``(B, T_l, C, H_l, W_l)`` or
                ``(V_l, B, T_l, C, H_l, W_l)``.
            drop_ratio: Fraction of patch tokens to drop uniformly per view.
            lambd: Non-negative SIGReg regularization weight.
            generator: Optional PRNG generator for token dropping and SIGReg slices.
            min_keep: Minimum kept tokens per frame during random token dropping.

        Returns:
            Dictionary containing ``loss``, ``inv_loss``, ``sigreg_loss``,
            ``global_embeddings``, ``local_embeddings``, ``keep_ratio``,
            ``global_keep_ratio``, and ``local_keep_ratio``.
        """
        if lambd < 0.0:
            raise ValueError(f"lambd must be >= 0.0, got {lambd}")

        if global_clips.ndim == 5:
            g_views = global_clips.unsqueeze(0)
        elif global_clips.ndim == 6:
            g_views = global_clips
        else:
            raise ValueError(
                f"Expected global_clips with 5 or 6 dims, got {tuple(global_clips.shape)}"
            )

        if local_clips.ndim == 5:
            l_views = local_clips.unsqueeze(0)
        elif local_clips.ndim == 6:
            l_views = local_clips
        else:
            raise ValueError(
                f"Expected local_clips with 5 or 6 dims, got {tuple(local_clips.shape)}"
            )

        if g_views.shape[1] != l_views.shape[1]:
            raise ValueError(
                f"Batch size mismatch: global {g_views.shape[1]} vs local {l_views.shape[1]}"
            )

        num_g, num_l = g_views.shape[0], l_views.shape[0]
        g_embeds: list[torch.Tensor] = []
        g_ratios: list[float] = []
        for v in range(num_g):
            emb, ratio = self._encode_clip_with_ratio(
                g_views[v],
                drop_ratio=drop_ratio,
                generator=generator,
                min_keep=min_keep,
            )
            g_embeds.append(self.projector(emb))
            g_ratios.append(ratio)

        l_embeds: list[torch.Tensor] = []
        l_ratios: list[float] = []
        for v in range(num_l):
            emb, ratio = self._encode_clip_with_ratio(
                l_views[v],
                drop_ratio=drop_ratio,
                generator=generator,
                min_keep=min_keep,
            )
            l_embeds.append(self.projector(emb))
            l_ratios.append(ratio)

        z_global = torch.stack(g_embeds, dim=0)  # (V_g, B, proj_dim)
        z_local = torch.stack(l_embeds, dim=0)   # (V_l, B, proj_dim)

        # Pull local-view embeddings toward global-view centroid (NO stop-gradient).
        global_centroid = z_global.mean(dim=0, keepdim=True)
        inv_loss = F.mse_loss(z_local, global_centroid.expand_as(z_local))
        if num_g > 1:
            inv_loss = inv_loss + F.mse_loss(
                z_global, global_centroid.expand_as(z_global)
            )

        # SIGReg across all views enforces isotropic Gaussian distribution.
        all_views = torch.cat([z_global, z_local], dim=0)
        sigreg_terms = [
            self.sigreg(all_views[v], generator=generator)
            for v in range(all_views.shape[0])
        ]
        sigreg_loss = torch.stack(sigreg_terms).mean()

        total_loss = inv_loss + lambd * sigreg_loss

        g_ratio = sum(g_ratios) / len(g_ratios)
        l_ratio = sum(l_ratios) / len(l_ratios)
        avg_ratio = (sum(g_ratios) + sum(l_ratios)) / (len(g_ratios) + len(l_ratios))

        return {
            "loss": total_loss,
            "inv_loss": inv_loss,
            "sigreg_loss": sigreg_loss,
            "global_embeddings": z_global,
            "local_embeddings": z_local,
            "keep_ratio": avg_ratio,
            "global_keep_ratio": g_ratio,
            "local_keep_ratio": l_ratio,
        }


__all__ = [
    "LeVJEPA",
    "PreLNTransformerBlock",
    "build_block_causal_mask",
    "build_block_causal_mask_from_frame_ids",
    "random_token_drop",
]
