"""Masked Discrete Diffusion Language Model & Stratified Test-Time Scaling Search.

Implements:
1. ``MaskedDiscreteDiffusionLM``: Bidirectional Transformer denoiser with
   absorbing-state ``[MASK]`` forward corruption ``q(x_t | x_0)`` supporting
   Fisher-Rao-optimal cosine and linear masking schedules, exact masked
   cross-entropy ELBO loss, and iterative parallel unmasking with
   confidence-based remasking.
2. ``stratified_test_time_search``: Verifier-guided Stratified Scaling Search
   (S^3) partitioning candidate denoising trajectories across stratified
   temperature/confidence branches and resampling within strata at each
   denoising step to approximate a reward-tilted target distribution while
   preserving frontier diversity.

References:
    - Leo Zhang, Saifuddin Syed (Aug 2025; rev. Oct 2025).
      "The Cosine Schedule is Fisher-Rao-Optimal for Masked Discrete Diffusion Models."
      arXiv:2508.04884 (University of Oxford).
    - Mingyu Jo, Jaesik Yoon, Justin Deschenaux, Caglar Gulcehre, Sungjin Ahn
      (Oct 2025; rev. May 2026, ICLR 2026).
      "Loopholing Discrete Diffusion: Deterministic Bypass of the Sampling Wall."
      arXiv:2510.19304 (KAIST, EPFL).
    - Ahsan Bilal, Muhammad Ahmed Mohsin, ..., Emily Fox, Dean F. Hougen (Apr 2026).
      "S^3: Stratified Scaling Search for Test-Time in Diffusion Language Models."
      arXiv:2604.06260 (University of Oklahoma, Stanford University).
    - Ye Yuan, Weien Li, ..., Dawn Song, Philip S. Yu, Xue Liu (Jul 2026; rev. Aug 2026).
      "Discrete Diffusion Models: A Unified Framework from Tokenization to Generation."
      arXiv:2607.13431 (McGill, Mila, Cambridge, UC Berkeley, UIC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StratifiedSearchResult:
    """Output of ``stratified_test_time_search``."""

    best_tokens: torch.Tensor
    best_score: torch.Tensor
    all_candidates: torch.Tensor
    all_scores: torch.Tensor
    stratum_temperatures: list[float]
    step_best_scores: list[float]


class _SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous diffusion time ``t in [0, 1]``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.mlp(emb)


class _BidirectionalTransformerBlock(nn.Module):
    """Lightweight Pre-LN bidirectional Transformer block optimized for CPU & GPU."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, seq_len, d)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class MaskedDiscreteDiffusionLM(nn.Module):
    """Bidirectional Masked Discrete Diffusion Language Model (MDLM).

    Uses an absorbing-state forward corruption kernel:

        q(x_t | x_0) = (1 - gamma(t)) * delta(x_t, x_0) + gamma(t) * delta(x_t, [MASK])

    with either the Fisher-Rao-optimal cosine schedule
    ``gamma(t) = sin^2(t * pi / 2)`` (survival ``alpha(t) = cos^2(t * pi / 2)``)
    or the linear schedule ``gamma(t) = t``.

    Args:
        vocab_size: Total vocabulary size (including ``mask_token_id``).
        mask_token_id: Integer token ID reserved for ``[MASK]`` in ``[0, vocab_size)``.
        d_model: Transformer hidden size.
        n_heads: Number of bidirectional attention heads.
        n_layers: Number of Transformer encoder blocks.
        max_len: Maximum supported sequence length.
        schedule: Masking schedule, ``"cosine"`` (default) or ``"linear"``.
        dropout: Transformer dropout probability.
    """

    def __init__(
        self,
        vocab_size: int,
        mask_token_id: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = 128,
        schedule: str = "cosine",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0 <= mask_token_id < vocab_size:
            raise ValueError(
                f"mask_token_id ({mask_token_id}) must be in [0, vocab_size={vocab_size})"
            )
        if schedule not in ("cosine", "linear"):
            raise ValueError(f"Unsupported schedule '{schedule}', expected 'cosine' or 'linear'")

        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_len = max_len
        self.schedule = schedule

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.time_emb = _SinusoidalTimeEmbedding(d_model)

        self.blocks = nn.ModuleList(
            [_BidirectionalTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def mask_prob(self, t: torch.Tensor) -> torch.Tensor:
        """Forward absorption probability ``gamma(t) in [0, 1]``."""
        t_clamped = t.clamp(0.0, 1.0)
        if self.schedule == "cosine":
            # Survival alpha(t) = cos^2(t * pi / 2) => gamma(t) = sin^2(t * pi / 2)
            return torch.sin(0.5 * math.pi * t_clamped).pow(2)
        return t_clamped

    def mask_prob_derivative(self, t: torch.Tensor) -> torch.Tensor:
        """Derivative ``gamma'(t) >= 0`` for exact continuous-time ELBO weighting."""
        t_clamped = t.clamp(0.0, 1.0)
        if self.schedule == "cosine":
            return 0.5 * math.pi * torch.sin(math.pi * t_clamped)
        return torch.ones_like(t_clamped)

    def corrupt(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``x_t ~ q(x_t | x_0)`` by independently masking tokens with prob ``gamma(t)``.

        Args:
            x_0: Clean token indices of shape ``(B, L)``.
            t: Diffusion timesteps of shape ``(B,)`` in ``[0, 1]``.
            prompt_mask: Optional boolean tensor ``(B, L)`` where True marks
                uncorrupted conditioning prompt tokens.
            generator: Optional PRNG generator.

        Returns:
            Tuple ``(x_t, is_masked)`` where ``is_masked`` is a boolean mask ``(B, L)``.
        """
        batch_size, seq_len = x_0.shape
        gamma = self.mask_prob(t).view(batch_size, 1)  # (B, 1)
        u = torch.rand(
            (batch_size, seq_len), device=x_0.device, dtype=gamma.dtype, generator=generator
        )
        is_masked = u < gamma
        if prompt_mask is not None:
            is_masked = is_masked & (~prompt_mask.bool())

        # Guarantee at least one masked position per sample when non-prompt positions exist
        for b in range(batch_size):
            eligible = (
                torch.ones(seq_len, dtype=torch.bool, device=x_0.device)
                if prompt_mask is None
                else ~prompt_mask[b].bool()
            )
            if eligible.any() and not is_masked[b].any():
                eligible_idx = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
                pick = int(
                    torch.randint(
                        0, eligible_idx.numel(), (1,), device=x_0.device, generator=generator
                    ).item()
                )
                is_masked[b, eligible_idx[pick]] = True

        x_t = torch.where(is_masked, torch.full_like(x_0, self.mask_token_id), x_0)
        return x_t, is_masked

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict clean-token logits ``p_theta(x_0 | x_t, t)``.

        Applies SUBS-style zeroing of the ``[MASK]`` token probability by setting
        ``logits[..., mask_token_id] = -inf``.

        Args:
            x_t: Corrupted token IDs of shape ``(B, L)``.
            t: Diffusion times of shape ``(B,)`` (or scalar) in ``[0, 1]``.

        Returns:
            Logits of shape ``(B, L, vocab_size)``.
        """
        if x_t.ndim != 2:
            raise ValueError(f"Expected 2D x_t (B, L), got shape {tuple(x_t.shape)}")
        batch_size, seq_len = x_t.shape
        if seq_len > self.max_len:
            raise ValueError(f"seq_len ({seq_len}) exceeds max_len ({self.max_len})")

        if t.ndim == 0:
            t_vec = t.expand(batch_size).to(device=x_t.device, dtype=self.token_emb.weight.dtype)
        else:
            t_vec = t.to(device=x_t.device, dtype=self.token_emb.weight.dtype)

        pos = torch.arange(seq_len, device=x_t.device).unsqueeze(0)
        h = self.token_emb(x_t) + self.pos_emb(pos) + self.time_emb(t_vec).unsqueeze(1)
        for block in self.blocks:
            h = block(h)
        logits = self.lm_head(self.final_norm(h))

        # SUBS parameterization: never assign probability mass to [MASK]
        logits = logits.clone()
        logits[..., self.mask_token_id] = float("-inf")
        return logits

    def compute_loss(
        self,
        x_0: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        t_min: float = 0.05,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact masked cross-entropy ELBO loss.

        Under absorbing-state continuous-time masked diffusion:
            L_ELBO = E_t [ (gamma'(t) / gamma(t)) * (1 / L_gen) * sum_{i masked} CE_i ]

        Args:
            x_0: Clean token targets ``(B, L)``.
            prompt_mask: Optional boolean prompt mask ``(B, L)``.
            t_min: Lower bound on sampled timestep ``t`` for low-variance importance weighting.
            generator: Optional PRNG generator.

        Returns:
            Dictionary containing ``loss`` (ELBO), ``ce_loss`` (unweighted masked CE),
            and ``mask_ratio``.
        """
        batch_size, seq_len = x_0.shape
        # Low-discrepancy stratified timestep sampling across the batch
        u0 = torch.rand((batch_size,), device=x_0.device, generator=generator)
        strata = (torch.arange(batch_size, device=x_0.device, dtype=u0.dtype) + u0) / batch_size
        t = t_min + (1.0 - t_min) * strata

        x_t, is_masked = self.corrupt(x_0, t, prompt_mask=prompt_mask, generator=generator)
        logits = self.forward(x_t, t)  # (B, L, V)

        token_ce = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            x_0.reshape(-1),
            reduction="none",
        ).view(batch_size, seq_len)

        masked_float = is_masked.to(token_ce.dtype)
        num_masked = masked_float.sum(dim=-1).clamp_min(1.0)  # (B,)
        per_seq_ce = (token_ce * masked_float).sum(dim=-1) / num_masked

        # Exact continuous-time ELBO importance weight: w(t) = gamma'(t) / gamma(t)
        gamma = self.mask_prob(t).clamp_min(1e-3)
        gamma_prime = self.mask_prob_derivative(t)
        elbo_weight = (gamma_prime / gamma).clamp(max=10.0)

        # Multiply by empirical masked fraction so E[sum_{i masked} CE_i / L] * (gamma'/gamma) matches ELBO
        gen_len = (
            torch.full((batch_size,), float(seq_len), device=x_0.device, dtype=token_ce.dtype)
            if prompt_mask is None
            else (~prompt_mask.bool()).to(token_ce.dtype).sum(dim=-1).clamp_min(1.0)
        )
        elbo_per_seq = elbo_weight * ((token_ce * masked_float).sum(dim=-1) / gen_len)

        return {
            "loss": elbo_per_seq.mean(),
            "ce_loss": per_seq_ce.mean(),
            "mask_ratio": masked_float.mean(),
        }

    @torch.no_grad()
    def _denoise_proposal_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        r_next: float,
        prompt_mask: torch.Tensor,
        prompt_tokens: torch.Tensor,
        temperature: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one parallel unmasking + confidence-remasking step.

        Returns:
            Tuple ``(x_next, x0_hat, conf)`` where ``x0_hat`` is the full clean-token
            proposal (containing zero ``[MASK]`` tokens) and ``x_next`` remasks the
            lowest-confidence ``round(r_next * N_gen)`` non-prompt positions.
        """
        batch_size, seq_len = x_t.shape
        t_tensor = torch.full((batch_size,), t_cur, device=x_t.device)
        logits = self.forward(x_t, t_tensor)  # (B, L, V), [MASK] logit is -inf
        base_probs = F.softmax(logits, dim=-1)

        if temperature <= 0.0:
            sampled = logits.argmax(dim=-1)
        else:
            scaled_probs = F.softmax(logits / temperature, dim=-1)
            sampled = torch.multinomial(
                scaled_probs.reshape(-1, self.vocab_size),
                num_samples=1,
                generator=generator,
            ).view(batch_size, seq_len)

        # Keep already-unmasked tokens fixed for clean proposal; fill masked positions
        currently_masked = x_t.eq(self.mask_token_id) & (~prompt_mask)
        x0_hat = torch.where(currently_masked, sampled, x_t)
        x0_hat = torch.where(prompt_mask, prompt_tokens, x0_hat)

        # Log-confidence of each token under the model's clean-token distribution.
        # Add MaskGIT-style temperature-scaled Gumbel noise on masked positions when
        # temperature > 0 so exploratory strata can commit minority/high-reward tokens.
        token_prob = base_probs.gather(-1, x0_hat.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
        conf = torch.log(token_prob)
        if temperature > 0.0:
            u_gumbel = torch.rand(
                conf.shape, device=conf.device, dtype=conf.dtype, generator=generator
            ).clamp(1e-6, 1.0 - 1e-6)
            gumbel_noise = -torch.log(-torch.log(u_gumbel))
            conf = conf + temperature * gumbel_noise

        # Prompt tokens and previously committed tokens are kept fixed
        conf = conf.masked_fill(~currently_masked, float("inf"))

        if r_next <= 0.0:
            return x0_hat, x0_hat, conf

        x_next = x0_hat.clone()
        for b in range(batch_size):
            n_gen = int((~prompt_mask[b]).sum().item())
            n_cur_masked = int(currently_masked[b].sum().item())
            k_remask = int(round(r_next * n_gen))
            k_remask = max(0, min(k_remask, n_cur_masked))
            if k_remask > 0:
                _, lowest_idx = torch.topk(conf[b], k=k_remask, largest=False)
                x_next[b, lowest_idx] = self.mask_token_id
        x_next = torch.where(prompt_mask, prompt_tokens, x_next)
        return x_next, x0_hat, conf

    @torch.no_grad()
    def sample_unmasking(
        self,
        batch_size: int = 1,
        seq_len: int | None = None,
        steps: int = 8,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Iterative parallel unmasking sampler with confidence-based remasking.

        Args:
            batch_size: Number of sequences to sample (ignored if ``prompt_tokens`` is given).
            seq_len: Sequence length (required if ``prompt_tokens`` is None).
            steps: Number of iterative denoising steps ``T >= 1``.
            prompt_tokens: Optional conditioning tokens of shape ``(B, L)``.
            prompt_mask: Optional boolean mask ``(B, L)`` indicating fixed prompt positions.
            temperature: Sampling temperature (``0.0`` for greedy decoding).
            generator: Optional PRNG generator.

        Returns:
            Fully unmasked token tensor of shape ``(B, L)`` with zero ``[MASK]`` tokens.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        device = self.token_emb.weight.device

        if prompt_tokens is not None:
            if prompt_tokens.ndim == 1:
                prompt_tokens = prompt_tokens.unsqueeze(0)
            batch_size, seq_len = prompt_tokens.shape
            prompt_tokens = prompt_tokens.to(device=device, dtype=torch.long)
            if prompt_mask is None:
                prompt_mask = prompt_tokens.ne(self.mask_token_id)
            else:
                if prompt_mask.ndim == 1:
                    prompt_mask = prompt_mask.unsqueeze(0)
                prompt_mask = prompt_mask.to(device=device, dtype=torch.bool)
        else:
            if seq_len is None:
                raise ValueError("Either prompt_tokens or seq_len must be specified")
            prompt_tokens = torch.full(
                (batch_size, seq_len), self.mask_token_id, device=device, dtype=torch.long
            )
            prompt_mask = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)

        x = torch.where(
            prompt_mask,
            prompt_tokens,
            torch.full((batch_size, seq_len), self.mask_token_id, device=device, dtype=torch.long),
        )

        for s in range(steps):
            t_cur = 1.0 - float(s) / float(steps)
            t_next = 1.0 - float(s + 1) / float(steps)
            r_next = 0.0 if s == steps - 1 else float(self.mask_prob(torch.tensor(t_next)).item())
            x, _, _ = self._denoise_proposal_step(
                x_t=x,
                t_cur=t_cur,
                r_next=r_next,
                prompt_mask=prompt_mask,
                prompt_tokens=prompt_tokens,
                temperature=temperature,
                generator=generator,
            )

        return x


@torch.no_grad()
def stratified_test_time_search(
    model: MaskedDiscreteDiffusionLM,
    prompt_mask: torch.Tensor,
    prompt_tokens: torch.Tensor,
    verifier_fn: Callable[[torch.Tensor], torch.Tensor],
    num_strata: int = 4,
    particles_per_stratum: int = 4,
    steps: int = 6,
    temp_range: tuple[float, float] = (0.35, 1.35),
    reward_beta: float = 4.0,
    generator: torch.Generator | None = None,
) -> StratifiedSearchResult:
    """Stratified Scaling Search (S^3) for test-time scaling in diffusion LMs.

    Partitions ``num_strata * particles_per_stratum`` candidate denoising
    trajectories across ``num_strata`` temperature/exploration strata. At each
    denoising step:
      1. Expands every particle under its stratum's temperature, obtaining both
         the next partially-masked state ``x_{t_next}`` and a clean rollout ``x0_hat``.
      2. Scores every ``x0_hat`` with ``verifier_fn``.
      3. Resamples particles *within each stratum* according to a reward-tilted
         distribution ``p_i proportional to exp(reward_beta * r_i)`` (with elitist
         preservation of the top particle in each stratum), focusing compute on
         high-reward paths while preventing mode collapse across strata.

    Args:
        model: Trained ``MaskedDiscreteDiffusionLM``.
        prompt_mask: Boolean mask of shape ``(L,)`` or ``(B, L)``.
        prompt_tokens: Conditioning token IDs of shape ``(L,)`` or ``(B, L)``.
        verifier_fn: Callable mapping candidate tokens ``(N, L)`` to reward scores ``(N,)``.
        num_strata: Number of stratified temperature/confidence branches.
        particles_per_stratum: Candidate particles maintained per stratum.
        steps: Number of iterative denoising steps.
        temp_range: ``(min_temp, max_temp)`` across strata.
        reward_beta: Inverse temperature for reward-tilted resampling.
        generator: Optional PRNG generator.

    Returns:
        ``StratifiedSearchResult`` containing the highest-scoring trajectory and all candidates.
    """
    if num_strata < 1 or particles_per_stratum < 1:
        raise ValueError("num_strata and particles_per_stratum must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")

    squeeze_batch = False
    if prompt_tokens.ndim == 1:
        prompt_tokens = prompt_tokens.unsqueeze(0)
        prompt_mask = prompt_mask.unsqueeze(0)
        squeeze_batch = True

    device = model.token_emb.weight.device
    prompt_tokens = prompt_tokens.to(device=device, dtype=torch.long)
    prompt_mask = prompt_mask.to(device=device, dtype=torch.bool)
    batch_size, seq_len = prompt_tokens.shape

    total_particles = num_strata * particles_per_stratum
    if num_strata == 1:
        stratum_temps = [float(0.5 * (temp_range[0] + temp_range[1]))]
    else:
        stratum_temps = torch.linspace(temp_range[0], temp_range[1], num_strata).tolist()

    # Initialize particles: (B, M, P, L)
    init_x = torch.where(
        prompt_mask,
        prompt_tokens,
        torch.full((batch_size, seq_len), model.mask_token_id, device=device, dtype=torch.long),
    )
    particles = init_x.unsqueeze(1).unsqueeze(2).expand(
        batch_size, num_strata, particles_per_stratum, seq_len
    ).clone()

    p_mask_stratum = (
        prompt_mask.unsqueeze(1)
        .expand(batch_size, particles_per_stratum, seq_len)
        .reshape(batch_size * particles_per_stratum, seq_len)
    )
    p_tok_stratum = (
        prompt_tokens.unsqueeze(1)
        .expand(batch_size, particles_per_stratum, seq_len)
        .reshape(batch_size * particles_per_stratum, seq_len)
    )

    step_best_scores: list[float] = []
    final_scores = torch.zeros(batch_size, total_particles, device=device)

    for s in range(steps):
        t_cur = 1.0 - float(s) / float(steps)
        t_next = 1.0 - float(s + 1) / float(steps)
        r_next = 0.0 if s == steps - 1 else float(model.mask_prob(torch.tensor(t_next)).item())

        next_strata_particles: list[torch.Tensor] = []
        strata_scores: list[torch.Tensor] = []

        for m, tau in enumerate(stratum_temps):
            x_m = particles[:, m, :, :].reshape(batch_size * particles_per_stratum, seq_len)
            x_next_m, _, _ = model._denoise_proposal_step(
                x_t=x_m,
                t_cur=t_cur,
                r_next=r_next,
                prompt_mask=p_mask_stratum,
                prompt_tokens=p_tok_stratum,
                temperature=tau,
                generator=generator,
            )

            # Evaluate the actual post-transition state x_next_m via a clean one-step
            # rollout completion (so verifier rewards reflect committed tokens in x_next_m)
            if s < steps - 1:
                t_eval = torch.full((x_next_m.shape[0],), t_next, device=device)
                eval_logits = model.forward(x_next_m, t_eval)
                eval_pred = eval_logits.argmax(dim=-1)
                still_masked = x_next_m.eq(model.mask_token_id) & (~p_mask_stratum)
                x_eval_m = torch.where(still_masked, eval_pred, x_next_m)
                x_eval_m = torch.where(p_mask_stratum, p_tok_stratum, x_eval_m)
            else:
                x_eval_m = x_next_m

            raw_scores = verifier_fn(x_eval_m)
            if not isinstance(raw_scores, torch.Tensor):
                raw_scores = torch.as_tensor(raw_scores, device=device, dtype=torch.float32)
            scores_m = raw_scores.to(device=device, dtype=torch.float32).view(
                batch_size, particles_per_stratum
            )
            x_next_m = x_next_m.view(batch_size, particles_per_stratum, seq_len)

            # Stratified reward-tilted resampling within stratum m (before final step)
            if s < steps - 1 and particles_per_stratum > 1:
                resampled = torch.empty_like(x_next_m)
                for b in range(batch_size):
                    sc = scores_m[b]
                    elite_idx = int(sc.argmax().item())
                    # Reward-tilted distribution: p_i \propto exp(beta * (r_i - max r))
                    logits_w = reward_beta * (sc - sc.max())
                    probs_w = F.softmax(logits_w, dim=-1)
                    sampled_idx = torch.multinomial(
                        probs_w,
                        num_samples=particles_per_stratum,
                        replacement=True,
                        generator=generator,
                    )
                    # Preserve elite candidate in slot 0 so best trajectory is never dropped
                    sampled_idx[0] = elite_idx
                    resampled[b] = x_next_m[b, sampled_idx]
                x_next_m = resampled

            next_strata_particles.append(x_next_m)
            strata_scores.append(scores_m)

        particles = torch.stack(next_strata_particles, dim=1)  # (B, M, P, L)
        all_step_scores = torch.cat(strata_scores, dim=1)  # (B, M * P)
        step_best_scores.append(float(all_step_scores.max(dim=1).values.mean().item()))
        final_scores = all_step_scores

    all_candidates = particles.reshape(batch_size, total_particles, seq_len)
    best_idx = final_scores.argmax(dim=1)  # (B,)
    best_tokens = all_candidates[torch.arange(batch_size, device=device), best_idx]
    best_score = final_scores[torch.arange(batch_size, device=device), best_idx]

    if squeeze_batch:
        best_tokens = best_tokens.squeeze(0)
        best_score = best_score.squeeze(0)
        all_candidates = all_candidates.squeeze(0)
        final_scores = final_scores.squeeze(0)

    return StratifiedSearchResult(
        best_tokens=best_tokens,
        best_score=best_score,
        all_candidates=all_candidates,
        all_scores=final_scores,
        stratum_temperatures=stratum_temps,
        step_best_scores=step_best_scores,
    )
