"""MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning.

Reference:
    Revant Teotia, Adrien Bardes, Michael Rabbat, Sumit Chopra, Matthew Muckley,
    & Nicolas Ballas (Jun 2026).
    "MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for
    Audio-Visual Learning."
    arXiv:2606.25225.

Core architectural principles:
  1. Single unified Transformer encoder ``E_theta`` shared across three modes:
     - Audio-only tokens ``(B, T_a, d_model)``
     - Video-only tokens ``(B, T_v, d_model)``
     - Joint concatenated audio-video tokens ``(B, T_a + T_v, d_model)``
     Each modality uses only a lightweight tokenizer projection plus a learned
     modality-type embedding and positional embedding before entering ``E_theta``.
  2. Single shared latent predictor ``P_phi`` trained with a purely predictive
     latent-space objective across BOTH:
     - Within-modal masked prediction (audio context -> masked audio target;
       video context -> masked video target).
     - Cross-modal pooled prediction (audio -> video pooled latent target and
       video -> audio pooled latent target). Pooling is used because audio and
       video have no natural token-by-token correspondence.
     Central finding of arXiv:2606.25225: naively sharing an encoder across
     modalities without cross-modal prediction causes interference and degrades
     both modalities; adding cross-modal prediction induces positive transfer
     across audio-only, video-only, and joint audio-visual evaluation.
  3. Collapse prevention via ``SIGReg`` (Balestriero & LeCun, 2025) by default
     so training runs cleanly with a single encoder on CPU without EMA/stop-grad
     heuristics. An optional ``ema_target=True`` toggle is also provided for
     comparison with the paper's EMA target encoder setup.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg

MOD_AUDIO = 0
MOD_VIDEO = 1


class ModalityTokenizer(nn.Module):
    """Lightweight modality projection mapping raw frame features to ``d_model``."""

    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SharedLatentPredictor(nn.Module):
    """Shared cross-attention latent predictor ``P_phi``.

    Used for both within-modal masked token prediction (where ``query`` holds
    mask tokens + target positional/modality embeddings) and cross-modal pooled
    prediction (where ``query`` is a single source-anchored target-modality query).
    """

    def __init__(
        self,
        d_model: int,
        pred_hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_out_proj = nn.Linear(d_model, d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, pred_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pred_hidden_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

        # Small residual output initialization keeps gradients live on step 0
        # while anchoring cross-modal queries near the source latent frame.
        nn.init.normal_(self.attn_out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.attn_out_proj.bias)
        nn.init.normal_(self.ffn[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        context: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target latent representations from context and queries.

        Args:
            context: Context token representations ``(B, L_ctx, d_model)``.
            query: Target query tokens ``(B, L_tgt, d_model)``.

        Returns:
            Predicted target latent tokens ``(B, L_tgt, d_model)``.
        """
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(context)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm, need_weights=False)
        h = query + self.dropout(self.attn_out_proj(attn_out))
        out = h + self.dropout(self.ffn(self.norm_ffn(h)))
        return out


class MJEPA(nn.Module):
    """Unified Audio-Visual Joint-Embedding Predictive Architecture (arXiv:2606.25225).

    Args:
        audio_dim: Input feature dimension per audio token.
        video_dim: Input feature dimension per video token.
        d_model: Shared Transformer hidden and latent dimension.
        num_heads: Number of attention heads in encoder and predictor.
        num_layers: Number of Transformer encoder layers in ``E_theta``.
        pred_hidden_dim: Hidden dimension inside the shared predictor FFN.
        sigreg_weight: Weight on the SIGReg collapse-prevention regularizer.
        max_audio_len: Maximum supported audio sequence length.
        max_video_len: Maximum supported video sequence length.
        dropout: Dropout rate used in tokenizers, encoder, and predictor.
        num_slices: Number of random 1D unit projections for SIGReg.
        ema_target: If ``True``, maintain an EMA target copy of the encoder and
            tokenizers for target latent computation (default ``False``, using
            single-encoder SIGReg stabilization).
        ema_decay: Momentum factor for EMA target updates when ``ema_target=True``.
    """

    def __init__(
        self,
        audio_dim: int,
        video_dim: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        pred_hidden_dim: int = 64,
        sigreg_weight: float = 0.05,
        max_audio_len: int = 64,
        max_video_len: int = 64,
        dropout: float = 0.0,
        num_slices: int = 128,
        ema_target: bool = False,
        ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        if not 0.0 <= ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {ema_decay}")

        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.pred_hidden_dim = pred_hidden_dim
        self.sigreg_weight = float(sigreg_weight)
        self.max_audio_len = max_audio_len
        self.max_video_len = max_video_len
        self.ema_target = ema_target
        self.ema_decay = float(ema_decay)

        # Lightweight modality tokenizers + learned modality & positional embeddings
        self.audio_tokenizer = ModalityTokenizer(audio_dim, d_model, dropout=dropout)
        self.video_tokenizer = ModalityTokenizer(video_dim, d_model, dropout=dropout)
        self.modality_embed = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.audio_pos_embed = nn.Parameter(torch.randn(1, max_audio_len, d_model) * 0.02)
        self.video_pos_embed = nn.Parameter(torch.randn(1, max_video_len, d_model) * 0.02)

        # Single unified Transformer encoder E_theta shared across A, V, and A-V
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Shared latent predictor P_phi for within-modal and cross-modal prediction
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_target_embed = nn.Parameter(torch.zeros(2, d_model))
        self.predictor = SharedLatentPredictor(
            d_model=d_model,
            pred_hidden_dim=pred_hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # SIGReg regularizer (collapse-free isotropic Gaussian embeddings)
        self.sigreg = SIGReg(num_slices=num_slices)

        # Optional EMA target modules
        if self.ema_target:
            self.target_audio_tokenizer: nn.Module | None = copy.deepcopy(self.audio_tokenizer)
            self.target_video_tokenizer: nn.Module | None = copy.deepcopy(self.video_tokenizer)
            self.target_encoder: nn.Module | None = copy.deepcopy(self.encoder)
            self.target_modality_embed: nn.Parameter | None = nn.Parameter(
                self.modality_embed.detach().clone(), requires_grad=False
            )
            self.target_audio_pos_embed: nn.Parameter | None = nn.Parameter(
                self.audio_pos_embed.detach().clone(), requires_grad=False
            )
            self.target_video_pos_embed: nn.Parameter | None = nn.Parameter(
                self.video_pos_embed.detach().clone(), requires_grad=False
            )
            for mod in (
                self.target_audio_tokenizer,
                self.target_video_tokenizer,
                self.target_encoder,
            ):
                for param in mod.parameters():
                    param.requires_grad_(False)
        else:
            self.target_audio_tokenizer = None
            self.target_video_tokenizer = None
            self.target_encoder = None
            self.target_modality_embed = None
            self.target_audio_pos_embed = None
            self.target_video_pos_embed = None

    @torch.no_grad()
    def update_target_encoder(self, decay: float | None = None) -> None:
        """EMA-update target encoder and tokenizers when ``ema_target=True``."""
        if not self.ema_target or self.target_encoder is None:
            return
        m = self.ema_decay if decay is None else float(decay)
        pairs = [
            (self.audio_tokenizer, self.target_audio_tokenizer),
            (self.video_tokenizer, self.target_video_tokenizer),
            (self.encoder, self.target_encoder),
        ]
        for online, target in pairs:
            assert target is not None
            for p_on, p_tg in zip(online.parameters(), target.parameters()):
                p_tg.data.mul_(m).add_(p_on.data, alpha=1.0 - m)
        param_pairs = [
            (self.modality_embed, self.target_modality_embed),
            (self.audio_pos_embed, self.target_audio_pos_embed),
            (self.video_pos_embed, self.target_video_pos_embed),
        ]
        for p_on, p_tg in param_pairs:
            assert p_tg is not None
            p_tg.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def _validate_stream(self, x: torch.Tensor, expected_dim: int, max_len: int, name: str) -> None:
        if x.ndim != 3:
            raise ValueError(
                f"Expected {name} tensor of shape (B, T, {expected_dim}), got {tuple(x.shape)}"
            )
        if x.shape[-1] != expected_dim:
            raise ValueError(
                f"Expected {name} feature dim {expected_dim}, got {x.shape[-1]}"
            )
        if x.shape[1] < 1 or x.shape[1] > max_len:
            raise ValueError(
                f"Expected {name} sequence length in [1, {max_len}], got {x.shape[1]}"
            )

    def _tokenize(
        self,
        x: torch.Tensor,
        mod_id: int,
        use_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(tokens, pos_plus_mod_embed)`` of shape ``(B, T, d_model)``."""
        seq_len = x.shape[1]
        if use_target and self.ema_target:
            assert self.target_audio_tokenizer is not None
            assert self.target_video_tokenizer is not None
            assert self.target_audio_pos_embed is not None
            assert self.target_video_pos_embed is not None
            assert self.target_modality_embed is not None
            tokenizer = self.target_audio_tokenizer if mod_id == MOD_AUDIO else self.target_video_tokenizer
            pos = self.target_audio_pos_embed if mod_id == MOD_AUDIO else self.target_video_pos_embed
            mod_emb = self.target_modality_embed[mod_id]
        else:
            tokenizer = self.audio_tokenizer if mod_id == MOD_AUDIO else self.video_tokenizer
            pos = self.audio_pos_embed if mod_id == MOD_AUDIO else self.video_pos_embed
            mod_emb = self.modality_embed[mod_id]

        pos_mod = pos[:, :seq_len, :] + mod_emb.view(1, 1, -1)
        tokens = tokenizer(x) + pos_mod
        return tokens, pos_mod

    def tokenize_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Project audio stream ``(B, T_a, audio_dim)`` to ``(B, T_a, d_model)``."""
        self._validate_stream(audio, self.audio_dim, self.max_audio_len, "audio")
        tokens, _ = self._tokenize(audio, MOD_AUDIO, use_target=False)
        return tokens

    def tokenize_video(self, video: torch.Tensor) -> torch.Tensor:
        """Project video stream ``(B, T_v, video_dim)`` to ``(B, T_v, d_model)``."""
        self._validate_stream(video, self.video_dim, self.max_video_len, "video")
        tokens, _ = self._tokenize(video, MOD_VIDEO, use_target=False)
        return tokens

    def encode_audio(self, audio: torch.Tensor, pool: bool = True) -> torch.Tensor:
        """Encode audio-only input with the unified encoder ``E_theta``.

        Args:
            audio: Audio feature sequence ``(B, T_a, audio_dim)``.
            pool: If ``True``, return mean-pooled clip embedding ``(B, d_model)``;
                otherwise return token sequence ``(B, T_a, d_model)``.
        """
        tokens = self.tokenize_audio(audio)
        z = self.encoder(tokens)
        return z.mean(dim=1) if pool else z

    def encode_video(self, video: torch.Tensor, pool: bool = True) -> torch.Tensor:
        """Encode video-only input with the unified encoder ``E_theta``.

        Args:
            video: Video feature sequence ``(B, T_v, video_dim)``.
            pool: If ``True``, return mean-pooled clip embedding ``(B, d_model)``;
                otherwise return token sequence ``(B, T_v, d_model)``.
        """
        tokens = self.tokenize_video(video)
        z = self.encoder(tokens)
        return z.mean(dim=1) if pool else z

    def encode_joint(
        self,
        audio: torch.Tensor,
        video: torch.Tensor,
        pool: bool = True,
    ) -> torch.Tensor:
        """Encode concatenated audio-video tokens with the unified encoder ``E_theta``.

        Args:
            audio: Audio feature sequence ``(B, T_a, audio_dim)``.
            video: Video feature sequence ``(B, T_v, video_dim)``.
            pool: If ``True``, return mean-pooled clip embedding ``(B, d_model)``;
                otherwise return joint token sequence ``(B, T_a + T_v, d_model)``.
        """
        tok_a = self.tokenize_audio(audio)
        tok_v = self.tokenize_video(video)
        if tok_a.shape[0] != tok_v.shape[0]:
            raise ValueError(
                f"Batch size mismatch between audio ({tok_a.shape[0]}) and video ({tok_v.shape[0]})"
            )
        tokens = torch.cat([tok_a, tok_v], dim=1)
        z = self.encoder(tokens)
        return z.mean(dim=1) if pool else z

    @staticmethod
    def _gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather ``(B, K, D)`` from ``(B, T, D)`` using indices ``(B, K)``."""
        d = tokens.shape[-1]
        return torch.gather(tokens, dim=1, index=indices.unsqueeze(-1).expand(-1, -1, d))

    def _within_modal_loss(
        self,
        tokens: torch.Tensor,
        pos_mod: torch.Tensor,
        z_target_full: torch.Tensor,
        mask_ratio: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Masked within-modal latent prediction loss via shared predictor ``P_phi``."""
        batch_size, seq_len, _ = tokens.shape
        if seq_len < 2 or mask_ratio <= 0.0:
            return tokens.new_zeros(())

        num_mask = max(1, min(seq_len - 1, int(round(seq_len * mask_ratio))))
        num_ctx = seq_len - num_mask

        noise = torch.rand(
            (batch_size, seq_len),
            device=tokens.device,
            generator=generator,
        )
        perm = noise.argsort(dim=1)
        ctx_idx = perm[:, :num_ctx].sort(dim=1).values
        tgt_idx = perm[:, num_ctx:].sort(dim=1).values

        ctx_tokens = self._gather_tokens(tokens, ctx_idx)
        z_ctx = self.encoder(ctx_tokens)

        tgt_pos_mod = self._gather_tokens(pos_mod.expand(batch_size, -1, -1), tgt_idx)
        queries = self.mask_token.expand(batch_size, num_mask, -1) + tgt_pos_mod
        z_pred = self.predictor(z_ctx, queries)

        z_tgt = self._gather_tokens(z_target_full, tgt_idx)
        return F.mse_loss(z_pred, z_tgt)

    def _cross_modal_loss(
        self,
        z_src_tokens: torch.Tensor,
        z_src_pool: torch.Tensor,
        z_tgt_pool: torch.Tensor,
        target_mod_id: int,
    ) -> torch.Tensor:
        """Cross-modal pooled latent prediction loss via shared predictor ``P_phi``."""
        query = (
            z_src_pool + self.cross_target_embed[target_mod_id].unsqueeze(0)
        ).unsqueeze(1)
        pred_tgt = self.predictor(z_src_tokens, query).squeeze(1)
        return F.mse_loss(pred_tgt, z_tgt_pool)

    def compute_loss(
        self,
        audio: torch.Tensor,
        video: torch.Tensor,
        cross_modal_weight: float = 1.0,
        within_modal_weight: float = 1.0,
        mask_ratio: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute MJEPA within-modal, cross-modal, and SIGReg losses.

        Args:
            audio: Audio token features ``(B, T_a, audio_dim)``.
            video: Video token features ``(B, T_v, video_dim)``.
            cross_modal_weight: Weight on the bidirectional cross-modal prediction
                loss (``0.0`` recovers the naive shared-encoder ablation from
                arXiv:2606.25225).
            within_modal_weight: Weight on the within-modal masked prediction loss.
            mask_ratio: Fraction of tokens masked for within-modal prediction.
            generator: Optional PRNG generator for reproducible masking and SIGReg.

        Returns:
            Dictionary containing ``loss``, ``within_audio_loss``,
            ``within_video_loss``, ``cross_a2v_loss``, ``cross_v2a_loss``,
            ``sigreg_loss``, ``audio_embed``, and ``video_embed``.
        """
        self._validate_stream(audio, self.audio_dim, self.max_audio_len, "audio")
        self._validate_stream(video, self.video_dim, self.max_video_len, "video")
        if audio.shape[0] != video.shape[0]:
            raise ValueError(
                f"Batch size mismatch between audio ({audio.shape[0]}) and video ({video.shape[0]})"
            )
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in [0, 1), got {mask_ratio}")

        tok_a, pos_mod_a = self._tokenize(audio, MOD_AUDIO, use_target=False)
        tok_v, pos_mod_v = self._tokenize(video, MOD_VIDEO, use_target=False)

        z_a_full = self.encoder(tok_a)
        z_v_full = self.encoder(tok_v)
        z_a_pool = z_a_full.mean(dim=1)
        z_v_pool = z_v_full.mean(dim=1)

        if self.ema_target and self.target_encoder is not None:
            with torch.no_grad():
                t_tok_a, _ = self._tokenize(audio, MOD_AUDIO, use_target=True)
                t_tok_v, _ = self._tokenize(video, MOD_VIDEO, use_target=True)
                z_a_tgt_full = self.target_encoder(t_tok_a)
                z_v_tgt_full = self.target_encoder(t_tok_v)
                z_a_tgt_pool = z_a_tgt_full.mean(dim=1)
                z_v_tgt_pool = z_v_tgt_full.mean(dim=1)
        else:
            z_a_tgt_full = z_a_full
            z_v_tgt_full = z_v_full
            z_a_tgt_pool = z_a_pool
            z_v_tgt_pool = z_v_pool

        within_audio_loss = self._within_modal_loss(
            tok_a, pos_mod_a, z_a_tgt_full, mask_ratio=mask_ratio, generator=generator
        )
        within_video_loss = self._within_modal_loss(
            tok_v, pos_mod_v, z_v_tgt_full, mask_ratio=mask_ratio, generator=generator
        )

        cross_a2v_loss = self._cross_modal_loss(
            z_a_full, z_a_pool, z_v_tgt_pool, target_mod_id=MOD_VIDEO
        )
        cross_v2a_loss = self._cross_modal_loss(
            z_v_full, z_v_pool, z_a_tgt_pool, target_mod_id=MOD_AUDIO
        )

        sigreg_loss = 0.5 * (
            self.sigreg(z_a_pool, generator=generator)
            + self.sigreg(z_v_pool, generator=generator)
        )

        within_loss = 0.5 * (within_audio_loss + within_video_loss)
        cross_loss = 0.5 * (cross_a2v_loss + cross_v2a_loss)

        total_loss = (
            within_modal_weight * within_loss
            + cross_modal_weight * cross_loss
            + self.sigreg_weight * sigreg_loss
        )

        return {
            "loss": total_loss,
            "within_audio_loss": within_audio_loss,
            "within_video_loss": within_video_loss,
            "cross_a2v_loss": cross_a2v_loss,
            "cross_v2a_loss": cross_v2a_loss,
            "sigreg_loss": sigreg_loss,
            "audio_embed": z_a_pool,
            "video_embed": z_v_pool,
        }
