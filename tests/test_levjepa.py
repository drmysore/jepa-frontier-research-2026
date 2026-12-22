"""Unit tests for LeVJEPA (arXiv:2608.27395)."""

from __future__ import annotations

from collections.abc import Iterator
import time

import pytest
import torch
import torch.nn.functional as F

from jepa_frontier.levjepa import (
    LeVJEPA,
    build_block_causal_mask,
    build_block_causal_mask_from_frame_ids,
    random_token_drop,
)
from jepa_frontier.sigreg import effective_rank


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on small CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _make_moving_blob_clips(
    num_clips: int = 32,
    num_frames: int = 4,
    height: int = 16,
    width: int = 16,
    channels: int = 3,
    num_blobs: int = 3,
    seed: int = 0,
) -> torch.Tensor:
    """Generate synthetic zero-mean RGB video clips of multiple moving 2D Gaussian blobs."""
    gen = torch.Generator().manual_seed(seed)
    ys = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1)
    xs = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width)

    clips = torch.zeros((num_clips, num_frames, channels, height, width), dtype=torch.float32)
    for _ in range(num_blobs):
        start_pos = (torch.rand((num_clips, 2), generator=gen) * 1.4) - 0.7
        velocity = (torch.rand((num_clips, 2), generator=gen) * 0.5) - 0.25
        sigma = 0.25 + 0.15 * torch.rand((num_clips, 1), generator=gen)
        colors = torch.randn((num_clips, channels), generator=gen)
        for t in range(num_frames):
            pos = start_pos + float(t) * velocity
            py = pos[:, 0].view(num_clips, 1, 1, 1)
            px = pos[:, 1].view(num_clips, 1, 1, 1)
            sig = sigma.view(num_clips, 1, 1, 1)
            dist_sq = (ys - py).pow(2) + (xs - px).pow(2)
            blob = torch.exp(-dist_sq / (2.0 * sig.pow(2)))
            clips[:, t] += blob * colors.view(num_clips, channels, 1, 1)

    return (clips - clips.mean()) / (clips.std() + 1e-6)


def _augment_view(clips: torch.Tensor, gen: torch.Generator, noise_std: float = 0.05) -> torch.Tensor:
    """Create a correlated view via mild intensity jitter and additive Gaussian noise."""
    scale = 0.85 + 0.30 * torch.rand((clips.shape[0], 1, 1, 1, 1), generator=gen)
    noise = torch.randn(clips.shape, generator=gen) * noise_std
    return clips * scale + noise


def test_build_block_causal_mask_structure_and_attention() -> None:
    num_frames, tokens_per_frame = 4, 3
    total = num_frames * tokens_per_frame
    mask = build_block_causal_mask(num_frames, tokens_per_frame)

    assert mask.shape == (total, total)
    assert mask.dtype == torch.float32

    for q in range(total):
        qf = q // tokens_per_frame
        for k in range(total):
            kf = k // tokens_per_frame
            if kf <= qf:
                assert mask[q, k].item() == 0.0
            else:
                assert torch.isneginf(mask[q, k]) and mask[q, k].item() < 0

    # Verify compatibility with F.scaled_dot_product_attention and zero future leak.
    gen = torch.Generator().manual_seed(11)
    q = torch.randn(2, 2, total, 8, generator=gen)
    k = torch.randn(2, 2, total, 8, generator=gen)
    v = torch.randn(2, 2, total, 8, generator=gen)
    out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    k2, v2 = k.clone(), v.clone()
    k2[:, :, 2 * tokens_per_frame :, :] += 100.0
    v2[:, :, 2 * tokens_per_frame :, :] -= 50.0
    out2 = F.scaled_dot_product_attention(q, k2, v2, attn_mask=mask)

    prefix = 2 * tokens_per_frame
    assert torch.allclose(out1[:, :, :prefix, :], out2[:, :, :prefix, :], atol=1e-6, rtol=0.0)
    assert (out1[:, :, prefix:, :] - out2[:, :, prefix:, :]).abs().max().item() > 1e-2

    with pytest.raises(ValueError):
        build_block_causal_mask(0, 4)
    with pytest.raises(ValueError):
        build_block_causal_mask(4, 0)


@pytest.mark.parametrize("drop_ratio", [0.0, 0.50, 0.75, 0.90, 0.95])
def test_random_token_drop_ratios_and_alignment(drop_ratio: float) -> None:
    batch_size, num_frames, tokens_per_frame, dim = 6, 4, 50, 12
    seq_len = num_frames * tokens_per_frame
    gen_data = torch.Generator().manual_seed(123)
    tokens = torch.randn((batch_size, seq_len, dim), generator=gen_data)
    # Encode original index into channel 0 to verify exact gather alignment.
    pos_vals = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len)
    tokens[:, :, 0] = pos_vals
    frame_ids = torch.arange(num_frames, dtype=torch.long).repeat_interleave(tokens_per_frame)

    kept_tokens, kept_frame_ids, keep_ratio = random_token_drop(
        tokens,
        frame_ids,
        drop_ratio=drop_ratio,
        generator=torch.Generator().manual_seed(99),
        min_keep=1,
    )

    expected_k = max(num_frames, round((1.0 - drop_ratio) * seq_len))
    assert kept_tokens.shape == (batch_size, expected_k, dim)
    assert kept_frame_ids.shape == (batch_size, expected_k)
    assert abs(keep_ratio - expected_k / seq_len) < 1e-12

    for b in range(batch_size):
        # Chronological sorting preserved.
        assert torch.all(kept_frame_ids[b, 1:] >= kept_frame_ids[b, :-1])
        # Every frame keeps at least 1 token.
        for f in range(num_frames):
            assert int((kept_frame_ids[b] == f).sum().item()) >= 1
        # Kept frame IDs exactly match original token indices stored in channel 0.
        orig_indices = kept_tokens[b, :, 0].long()
        assert torch.equal(kept_frame_ids[b], frame_ids[orig_indices])

    # Causal mask built from kept_frame_ids aligns with kept tokens.
    causal_mask = build_block_causal_mask_from_frame_ids(kept_frame_ids)
    assert causal_mask.shape == (batch_size, 1, expected_k, expected_k)
    future = kept_frame_ids.unsqueeze(1) > kept_frame_ids.unsqueeze(2)
    assert torch.equal(torch.isneginf(causal_mask.squeeze(1)), future)

    # Determinism with identical seed.
    kept_tokens_2, kept_frame_ids_2, keep_ratio_2 = random_token_drop(
        tokens,
        frame_ids,
        drop_ratio=drop_ratio,
        generator=torch.Generator().manual_seed(99),
        min_keep=1,
    )
    assert torch.equal(kept_tokens, kept_tokens_2)
    assert torch.equal(kept_frame_ids, kept_frame_ids_2)
    assert keep_ratio == keep_ratio_2


def test_random_token_drop_min_keep_floor_and_2d_pos_ids() -> None:
    # At drop_ratio=0.95 with T=4, S=4 (L=16), min_keep=1 guarantees at least 4 tokens.
    tokens = torch.randn(3, 16, 8)
    frame_ids_1d = torch.arange(4).repeat_interleave(4)
    kept, kept_ids, ratio = random_token_drop(
        tokens,
        frame_ids_1d,
        drop_ratio=0.95,
        generator=torch.Generator().manual_seed(7),
        min_keep=1,
    )
    assert kept.shape == (3, 4, 8)
    assert kept_ids.shape == (3, 4)
    assert ratio == pytest.approx(4 / 16)
    for b in range(3):
        assert torch.equal(kept_ids[b], torch.tensor([0, 1, 2, 3]))

    # Heterogeneous 2D pos_ids (B, L)
    pos_ids_2d = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 2, 2],
            [0, 1, 1, 1, 2, 2, 3, 3],
        ],
        dtype=torch.long,
    )
    tokens_2d = torch.randn(2, 8, 6)
    kept_2d, kept_ids_2d, _ = random_token_drop(
        tokens_2d,
        pos_ids_2d,
        drop_ratio=0.90,
        generator=torch.Generator().manual_seed(5),
        min_keep=1,
    )
    # Sample 1 has 4 unique frames, so dense K >= 4.
    assert kept_2d.shape[1] == 4
    for f in [0, 1, 2]:
        assert int((kept_ids_2d[0] == f).sum().item()) >= 1
    for f in [0, 1, 2, 3]:
        assert int((kept_ids_2d[1] == f).sum().item()) >= 1


@pytest.mark.parametrize("use_cls_token", [True, False])
@pytest.mark.parametrize("model_causal", [True, False])
def test_strict_block_causality(use_cls_token: bool, model_causal: bool) -> None:
    torch.manual_seed(17)
    model = LeVJEPA(
        in_channels=3,
        img_size=16,
        patch_size=8,
        max_frames=6,
        embed_dim=32,
        depth=3,
        num_heads=4,
        proj_dim=16,
        causal=model_causal,
        use_cls_token=use_cls_token,
        dropout=0.0,
    )
    model.eval()

    clip = torch.randn(3, 5, 3, 16, 16)
    with torch.no_grad():
        base_out = model.encode_frames_causal(clip)
    assert base_out.shape == (3, 5, 32)

    # Perturbing any future frame t' > t MUST leave frames 0..t strictly unchanged.
    for t in range(4):
        perturbed = clip.clone()
        perturbed[:, t + 1 :, :, :, :] = perturbed[:, t + 1 :, :, :, :] + 25.0 * torch.randn_like(
            perturbed[:, t + 1 :, :, :, :]
        )
        with torch.no_grad():
            pert_out = model.encode_frames_causal(perturbed)

        max_diff = (base_out[:, : t + 1] - pert_out[:, : t + 1]).abs().max().item()
        assert max_diff <= 1e-6, f"Causal leak at t={t}: max_diff={max_diff}"
        # Sanity check: future frames themselves DO change substantially.
        future_diff = (base_out[:, t + 1 :] - pert_out[:, t + 1 :]).abs().max().item()
        assert future_diff > 1e-2


def test_bidirectional_mode_attends_to_future() -> None:
    torch.manual_seed(21)
    model = LeVJEPA(
        in_channels=3,
        img_size=16,
        patch_size=8,
        max_frames=4,
        embed_dim=32,
        depth=2,
        num_heads=4,
        proj_dim=16,
        causal=False,
        use_cls_token=True,
    )
    model.eval()
    clip = torch.randn(2, 4, 3, 16, 16)
    pert = clip.clone()
    pert[:, -1] += 10.0

    with torch.no_grad():
        t0, ids0, _, _ = model.patchify(clip)
        t1, ids1, _, _ = model.patchify(pert)
        _, p0 = model._run_transformer(t0, ids0, causal=False)
        _, p1 = model._run_transformer(t1, ids1, causal=False)

    # Frame 0 tokens see the perturbed final frame in bidirectional mode.
    assert (p0[:, :4] - p1[:, :4]).abs().max().item() > 1e-2


def test_single_encoder_no_ema_no_predictor_and_multicrop() -> None:
    model = LeVJEPA(
        in_channels=3,
        img_size=32,
        patch_size=8,
        max_frames=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        proj_dim=16,
        causal=True,
    )
    forbidden = ("ema", "teacher", "predictor", "target")
    for name, _ in model.named_modules():
        lowered = name.lower()
        for word in forbidden:
            assert word not in lowered, f"Unexpected heuristic module {name!r}"

    # Multi-crop: global (B, 4, 3, 32, 32) and 2 local views (2, B, 2, 3, 16, 16).
    g_clips = torch.randn(4, 4, 3, 32, 32)
    l_clips = torch.randn(2, 4, 2, 3, 16, 16)
    out = model.compute_loss(
        g_clips,
        l_clips,
        drop_ratio=0.75,
        lambd=0.02,
        generator=torch.Generator().manual_seed(0),
    )
    assert out["global_embeddings"].shape == (1, 4, 16)
    assert out["local_embeddings"].shape == (2, 4, 16)
    assert 0.2 <= float(out["keep_ratio"]) <= 0.35
    out["loss"].backward()
    grads_present = sum(
        1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0
    )
    assert grads_present > 0


def test_moving_blobs_training_loss_and_effective_rank() -> None:
    torch.manual_seed(0)
    num_clips = 48
    clips = _make_moving_blob_clips(num_clips=num_clips, num_frames=4, height=16, width=16, seed=42)
    aug_gen = torch.Generator().manual_seed(101)
    global_views = _augment_view(clips, aug_gen, noise_std=0.05)
    local_views = _augment_view(clips, aug_gen, noise_std=0.10)

    model = LeVJEPA(
        in_channels=3,
        img_size=16,
        patch_size=4,  # 16 patches/frame -> 64 tokens/clip
        max_frames=4,
        embed_dim=32,
        depth=2,
        num_heads=4,
        proj_dim=16,
        causal=True,
        num_slices=48,
        num_knots=17,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.0)

    losses: list[float] = []
    train_gen = torch.Generator().manual_seed(7)
    for _ in range(35):
        opt.zero_grad()
        out = model.compute_loss(
            global_views,
            local_views,
            drop_ratio=0.75,
            lambd=0.05,
            generator=train_gen,
        )
        loss = out["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"
    with torch.no_grad():
        embeds = model(global_views, drop_ratio=0.0)
    rank = effective_rank(embeds)
    z_std = float(embeds.std(dim=0).mean().item())
    print(
        f"\n[moving_blobs] start_loss={losses[0]:.4f} end_loss={losses[-1]:.4f} "
        f"effective_rank={rank:.2f}/16 z_std={z_std:.3f}"
    )
    assert rank > 5.0, f"Embeddings collapsed! effective_rank={rank:.2f}"
    assert z_std > 0.4, f"Embedding variance collapsed! z_std={z_std:.3f}"


def test_high_drop_ratio_is_measurably_faster() -> None:
    torch.manual_seed(3)
    model = LeVJEPA(
        in_channels=3,
        img_size=32,
        patch_size=4,  # 8x8 = 64 patches/frame -> 256 tokens/clip
        max_frames=4,
        embed_dim=64,
        depth=2,
        num_heads=4,
        proj_dim=16,
        causal=True,
        num_slices=32,
    )
    g_clips = torch.randn(4, 4, 3, 32, 32)
    l_clips = torch.randn(4, 4, 3, 32, 32)

    def _bench(drop_ratio: float, warmup: int = 1, steps: int = 3) -> float:
        gen = torch.Generator().manual_seed(19)
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            model.compute_loss(g_clips, l_clips, drop_ratio=drop_ratio, lambd=0.02, generator=gen)["loss"].backward()
        t0 = time.perf_counter()
        for _ in range(steps):
            model.zero_grad(set_to_none=True)
            model.compute_loss(g_clips, l_clips, drop_ratio=drop_ratio, lambd=0.02, generator=gen)["loss"].backward()
        return (time.perf_counter() - t0) / steps

    t_full = _bench(0.0)
    t_drop = _bench(0.80)
    speedup = t_full / t_drop
    print(f"\n[speedup] drop=0.0: {t_full*1e3:.2f}ms/step | drop=0.80: {t_drop*1e3:.2f}ms/step | speedup={speedup:.2f}x")
    assert t_drop < t_full
    assert speedup > 1.5, f"Expected meaningful speedup at drop_ratio=0.80, got {speedup:.2f}x"
