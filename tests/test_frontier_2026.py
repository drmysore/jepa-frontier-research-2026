"""Unit and property tests for 2026 Frontier Architectures.

Covers:
1. Fast-Weight Test-Time Training (TTTLinearLayer & ContextDistillationTTT)
2. Switching Linear / State Space Attention (StateSpaceAttention)
3. Masked Discrete Diffusion LM & Stratified Test-Time Scaling Search (S^3)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.frontier_2026 import (
    ContextDistillationTTT,
    MaskedDiscreteDiffusionLM,
    StateSpaceAttention,
    TTTLinearLayer,
    stratified_test_time_search,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> None:
    """Prevent OpenMP spin-wait overhead on small CPU tensors during unit tests."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


# ---------------------------------------------------------------------------
# 1. Fast-Weight Test-Time Training (TTTLinearLayer & ContextDistillationTTT)
# ---------------------------------------------------------------------------


def test_ttt_analytical_grad_matches_autograd() -> None:
    """Analytical inner-loop SSL gradient must match torch.autograd exactly."""
    torch.manual_seed(0)
    b, h, c, d = 2, 4, 6, 8
    W = torch.randn(b, h, d, d, requires_grad=True)
    k = F.normalize(torch.randn(b, h, c, d), p=2, dim=-1)
    v = torch.randn(b, h, c, d)

    loss = TTTLinearLayer.ssl_reconstruction_loss(W, k, v).sum()
    (autograd_W,) = torch.autograd.grad(loss, W)
    analytic_W = TTTLinearLayer.analytical_ssl_grad(W.detach(), k, v)

    assert torch.allclose(analytic_W, autograd_W, atol=1e-6, rtol=1e-5)


def test_ttt_linear_outer_loop_differentiability() -> None:
    """Outer-loop gradients must flow cleanly into W_0 and all slow projections."""
    torch.manual_seed(42)
    layer = TTTLinearLayer(d_model=32, n_heads=4, chunk_size=4, base_lr=0.8)
    x = torch.randn(2, 12, 32, requires_grad=True)

    out, final_W, ssl_loss = layer(x, return_state=True)
    assert out.shape == x.shape
    assert final_W.shape == (2, 4, 8, 8)
    assert ssl_loss.ndim == 0 and torch.isfinite(ssl_loss)

    target = torch.randn_like(out)
    outer_loss = F.mse_loss(out, target)
    outer_loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_ttt_in_context_recall_improvement_without_outer_updates() -> None:
    """Test-time fast-weight updates must reduce recall loss on novel KV pairs while keeping outer weights frozen."""
    torch.manual_seed(7)
    layer = TTTLinearLayer(d_model=32, n_heads=4, chunk_size=1, base_lr=0.8)
    slow_snapshot = {k: v.detach().clone() for k, v in layer.named_parameters()}

    # Construct orthogonal novel keys per head so exact memorization is well-conditioned
    b, h, d = 2, 4, 8
    n_pairs = 6
    rand_mat = torch.randn(b, h, d, d)
    q_orth, _ = torch.linalg.qr(rand_mat)
    keys = q_orth[:, :, :n_pairs, :]  # (B, H, N, d) orthonormal rows
    values = torch.randn(b, h, n_pairs, d)

    metrics = layer.adapt_in_context_kv(
        keys=keys,
        values=values,
        queries=keys,
        num_steps=10,
        inner_lr=0.9,
        decay=1.0,
    )

    # Recall loss must drop substantially and monotonically
    assert metrics.post_loss < 0.1 * metrics.pre_loss
    assert all(
        metrics.loss_trajectory[i + 1] <= metrics.loss_trajectory[i] + 1e-6
        for i in range(len(metrics.loss_trajectory) - 1)
    )
    assert metrics.readout.shape == values.shape

    # Outer slow parameters (including W_0) must remain bit-for-bit unchanged
    for name, param in layer.named_parameters():
        assert torch.equal(param.detach(), slow_snapshot[name]), (
            f"Slow parameter {name} was mutated during test-time adaptation"
        )


def test_context_distillation_ttt_forward_and_grad() -> None:
    """ContextDistillationTTT must reduce per-chunk distillation residual and backprop cleanly."""
    torch.manual_seed(11)
    layer = ContextDistillationTTT(d_model=32, n_heads=4, short_window=3, chunk_size=4)
    x = torch.randn(2, 16, 32, requires_grad=True)

    out, diag = layer(x, return_diagnostics=True)
    assert out.shape == x.shape
    assert diag["final_W"].shape == (2, 4, 8, 8)
    assert diag["post_distill_loss"].item() < diag["pre_distill_loss"].item()

    out.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.W_0.grad is not None and layer.W_0.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 2. Switching Linear / State Space Attention (StateSpaceAttention)
# ---------------------------------------------------------------------------


def test_state_space_attention_parallel_vs_streaming_equivalence() -> None:
    """Full-sequence chunked forward and token-by-token step() must agree within 1e-5."""
    torch.manual_seed(123)
    d_model = 32
    n_heads = 4
    window_size = 5
    seq_len = 23  # spans multiple chunks (chunk_size=7) and exceeds window_size

    attn = StateSpaceAttention(
        d_model=d_model,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=7,
    )
    attn.eval()

    x = torch.randn(2, seq_len, d_model)
    with torch.no_grad():
        y_parallel, state_parallel, aux = attn(x, return_aux=True)

        # Token-by-token streaming recurrence
        state_stream = attn.init_state(batch_size=2)
        stream_outputs = []
        for t in range(seq_len):
            y_t, state_stream = attn.step(x[:, t, :], state_stream)
            stream_outputs.append(y_t)
            # Local KV window must remain bounded by window_size at every step
            assert state_stream.k_window.shape[2] == min(t + 1, window_size)
            assert state_stream.v_window.shape[2] == min(t + 1, window_size)
        y_stream = torch.stack(stream_outputs, dim=1)

    max_out_diff = (y_parallel - y_stream).abs().max().item()
    max_ssm_diff = (state_parallel.ssm_state - state_stream.ssm_state).abs().max().item()
    max_kwin_diff = (state_parallel.k_window - state_stream.k_window).abs().max().item()

    assert max_out_diff < 1e-5, f"Parallel vs streaming output diff too large: {max_out_diff}"
    assert max_ssm_diff < 1e-5, f"SSM final state diff too large: {max_ssm_diff}"
    assert max_kwin_diff < 1e-6, f"Local window buffer diff too large: {max_kwin_diff}"

    # Verify gate bounds: alpha_t in (0, 1), switching gate g_t in [0, 1]
    assert (aux["alpha"] > 0.0).all() and (aux["alpha"] < 1.0).all()
    assert (aux["switch_gate"] >= 0.0).all() and (aux["switch_gate"] <= 1.0).all()


def test_state_space_attention_gradient_flow() -> None:
    """Gradients must flow through both SSM retention and local switching branches."""
    torch.manual_seed(99)
    attn = StateSpaceAttention(d_model=32, n_heads=4, window_size=4, chunk_size=6)
    x = torch.randn(2, 14, 32, requires_grad=True)

    y = attn(x)
    assert y.shape == x.shape
    loss = y.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in attn.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


# ---------------------------------------------------------------------------
# 3. Masked Discrete Diffusion LM & Stratified Test-Time Scaling Search
# ---------------------------------------------------------------------------


def _make_structured_sequences(n_samples: int, seq_len: int, vocab_clean: int) -> torch.Tensor:
    """Create synthetic structured sequences from 4 distinct modular progressions."""
    templates = []
    pos = torch.arange(seq_len)
    for k in range(4):
        base = (k * 3) % vocab_clean
        stride = k + 1
        templates.append((base + stride * pos) % vocab_clean)
    bank = torch.stack(templates, dim=0)  # (4, seq_len)
    choice = torch.randint(0, 4, (n_samples,))
    return bank[choice]


def test_masked_discrete_diffusion_training_and_unmasking() -> None:
    """MaskedDiscreteDiffusionLM must converge on structured sequences and unmask with zero [MASK] tokens."""
    torch.manual_seed(2026)
    vocab_clean = 16
    mask_token_id = vocab_clean
    vocab_size = vocab_clean + 1
    seq_len = 10

    model = MaskedDiscreteDiffusionLM(
        vocab_size=vocab_size,
        mask_token_id=mask_token_id,
        d_model=48,
        n_heads=4,
        n_layers=2,
        max_len=24,
        schedule="cosine",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    data = _make_structured_sequences(n_samples=160, seq_len=seq_len, vocab_clean=vocab_clean)
    losses: list[float] = []

    model.train()
    for _ in range(55):
        idx = torch.randint(0, data.shape[0], (32,))
        batch = data[idx]
        out = model.compute_loss(batch)
        optimizer.zero_grad()
        out["loss"].backward()
        optimizer.step()
        losses.append(float(out["ce_loss"].item()))

    early_loss = sum(losses[:5]) / 5.0
    late_loss = sum(losses[-5:]) / 5.0
    assert late_loss < 0.35 * early_loss, (
        f"Diffusion LM failed to converge: early={early_loss:.3f}, late={late_loss:.3f}"
    )

    model.eval()
    gen = torch.Generator().manual_seed(1234)
    # Unconditional sampling: zero [MASK] tokens
    uncond = model.sample_unmasking(
        batch_size=6, seq_len=seq_len, steps=6, temperature=0.8, generator=gen
    )
    assert uncond.shape == (6, seq_len)
    assert not uncond.eq(mask_token_id).any()

    # Prompt-conditioned sampling: preserves prompt verbatim and emits zero [MASK]
    prompts = data[:4].clone()
    prompt_mask = torch.zeros_like(prompts, dtype=torch.bool)
    prompt_mask[:, :3] = True
    cond = model.sample_unmasking(
        steps=6, prompt_tokens=prompts, prompt_mask=prompt_mask, temperature=0.0
    )
    assert cond.shape == prompts.shape
    assert not cond.eq(mask_token_id).any()
    assert torch.equal(cond[:, :3], prompts[:, :3])


def test_stratified_test_time_search_outperforms_greedy() -> None:
    """S^3 stratified_test_time_search must beat greedy decoding under a verifier."""
    torch.manual_seed(77)
    vocab_clean = 12
    mask_token_id = vocab_clean
    vocab_size = vocab_clean + 1
    seq_len = 10

    # Train on a bimodal distribution conditioned on the same prefix [p0, p1]:
    #   - Majority mode (70%): suffix tokens in {0, 1, 2, 3} (low verifier reward)
    #   - Minority high-value mode (30%): suffix tokens in {8, 9, 10, 11} (high verifier reward)
    # Greedy decoding locks onto the 70% majority mode, while S^3 explores across
    # stratified temperature branches and selects high-reward trajectories.
    model = MaskedDiscreteDiffusionLM(
        vocab_size=vocab_size,
        mask_token_id=mask_token_id,
        d_model=48,
        n_heads=4,
        n_layers=2,
        max_len=16,
        schedule="cosine",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)

    n_data = 300
    n_maj = int(0.7 * n_data)
    n_min = n_data - n_maj

    prefix = torch.tensor([[1, 2]]).expand(n_data, 2)
    maj_suffix = torch.randint(0, 4, (n_maj, seq_len - 2))
    min_suffix = torch.randint(8, 12, (n_min, seq_len - 2))
    dataset = torch.cat(
        [
            torch.cat([prefix[:n_maj], maj_suffix], dim=1),
            torch.cat([prefix[n_maj:], min_suffix], dim=1),
        ],
        dim=0,
    )

    model.train()
    for _ in range(45):
        idx = torch.randint(0, n_data, (32,))
        batch = dataset[idx]
        p_mask = torch.zeros_like(batch, dtype=torch.bool)
        p_mask[:, :2] = True
        loss_dict = model.compute_loss(batch, prompt_mask=p_mask)
        optimizer.zero_grad()
        loss_dict["loss"].backward()
        optimizer.step()

    model.eval()

    # Verifier rewards high-value tokens (>= 8) and penalizes [MASK]
    def verifier_fn(tokens: torch.Tensor) -> torch.Tensor:
        suffix = tokens[:, 2:]
        high_val_frac = (suffix >= 8).float().mean(dim=-1)
        has_mask_penalty = tokens.eq(mask_token_id).float().mean(dim=-1) * 10.0
        return high_val_frac - has_mask_penalty

    batch_eval = 6
    prompt_tokens = torch.full((batch_eval, seq_len), mask_token_id, dtype=torch.long)
    prompt_tokens[:, 0] = 1
    prompt_tokens[:, 1] = 2
    prompt_mask = torch.zeros((batch_eval, seq_len), dtype=torch.bool)
    prompt_mask[:, :2] = True

    greedy_tokens = model.sample_unmasking(
        steps=6,
        prompt_tokens=prompt_tokens,
        prompt_mask=prompt_mask,
        temperature=0.0,
    )
    greedy_scores = verifier_fn(greedy_tokens)

    gen = torch.Generator().manual_seed(2026)
    search_res = stratified_test_time_search(
        model=model,
        prompt_mask=prompt_mask,
        prompt_tokens=prompt_tokens,
        verifier_fn=verifier_fn,
        num_strata=4,
        particles_per_stratum=4,
        steps=6,
        generator=gen,
    )

    assert search_res.best_tokens.shape == (batch_eval, seq_len)
    assert not search_res.best_tokens.eq(mask_token_id).any()
    assert torch.equal(search_res.best_tokens[:, :2], prompt_tokens[:, :2])
    assert search_res.best_score.mean().item() > greedy_scores.mean().item() + 0.25, (
        f"Expected S^3 ({search_res.best_score.mean().item():.3f}) to substantially "
        f"outperform greedy ({greedy_scores.mean().item():.3f})"
    )
