"""Unit and end-to-end tests for VL-JEPA (arXiv:2512.10942)."""

from __future__ import annotations

import pytest
import torch

from jepa_frontier.sigreg import effective_rank
from jepa_frontier.vl_jepa import (
    LatentTextDecoder,
    SelectiveStreamDecoder,
    VLJEPA,
    bidirectional_infonce_loss,
)

# ---------------------------------------------------------------------------
# Synthetic Grounded Visual-Concept Dataset (16x16 RGB shapes + multi-query)
# ---------------------------------------------------------------------------

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

Q_DESCRIBE = 3
Q_COLOR = 4
Q_POS = 5

COLOR_IDS = (7, 8, 9)  # red, green, blue
SHAPE_IDS = (10, 11)  # filled square, cross
POS_IDS = (12, 13)  # left, right
VOCAB_SIZE = 16

COLOR_RGB = {
    7: (0.95, 0.10, 0.10),  # red
    8: (0.10, 0.95, 0.10),  # green
    9: (0.10, 0.15, 0.95),  # blue
}

ALL_CONCEPTS: list[tuple[int, int, int]] = [
    (c, s, p) for c in COLOR_IDS for s in SHAPE_IDS for p in POS_IDS
]  # 12 grounded concepts


def render_concept_image(
    color_id: int,
    shape_id: int,
    pos_id: int,
    generator: torch.Generator,
    noise_std: float = 0.04,
    jitter: bool = True,
) -> torch.Tensor:
    """Render a 16x16 RGB image of a colored, shaped, positioned object."""
    img = torch.full((3, 16, 16), 0.05, dtype=torch.float32)
    r, g, b = COLOR_RGB[color_id]
    color_vec = torch.tensor([r, g, b], dtype=torch.float32).view(3, 1, 1)

    dy = int(torch.randint(-1, 2, (1,), generator=generator).item()) if jitter else 0
    dx = int(torch.randint(-1, 2, (1,), generator=generator).item()) if jitter else 0
    cy = 8 + dy
    cx = (4 if pos_id == POS_IDS[0] else 11) + dx

    if shape_id == SHAPE_IDS[0]:
        # Horizontal bar (3 x 7)
        img[:, cy - 1 : cy + 2, max(0, cx - 3) : min(16, cx + 4)] = color_vec
    else:
        # Vertical bar (9 x 3)
        img[:, max(0, cy - 4) : min(16, cy + 5), cx - 1 : cx + 2] = color_vec

    if noise_std > 0.0:
        noise = torch.randn(img.shape, generator=generator) * noise_std
        img = (img + noise).clamp(0.0, 1.0)
    return img


def concept_target_tokens(color_id: int, shape_id: int, pos_id: int) -> list[int]:
    return [color_id, shape_id, pos_id, EOS_ID]


def build_concept_dataset(
    samples_per_concept: int,
    seed: int,
    include_attribute_queries: bool = True,
    noise_std: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate grounded (images, queries, targets, concept_indices) tensors."""
    gen = torch.Generator().manual_seed(seed)
    images: list[torch.Tensor] = []
    queries: list[list[int]] = []
    targets: list[list[int]] = []
    concept_indices: list[int] = []

    for c_idx, (color_id, shape_id, pos_id) in enumerate(ALL_CONCEPTS):
        for _ in range(samples_per_concept):
            img = render_concept_image(
                color_id, shape_id, pos_id, generator=gen, noise_std=noise_std
            )
            # Full scene description query
            images.append(img)
            queries.append([Q_DESCRIBE, PAD_ID])
            targets.append(concept_target_tokens(color_id, shape_id, pos_id))
            concept_indices.append(c_idx)

            if include_attribute_queries:
                # Color-only query on same image
                images.append(img)
                queries.append([Q_COLOR, PAD_ID])
                targets.append([color_id, EOS_ID, PAD_ID, PAD_ID])
                concept_indices.append(c_idx)

                # Position-only query on same image
                images.append(img)
                queries.append([Q_POS, PAD_ID])
                targets.append([pos_id, EOS_ID, PAD_ID, PAD_ID])
                concept_indices.append(c_idx)

    return (
        torch.stack(images, dim=0),
        torch.tensor(queries, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(concept_indices, dtype=torch.long),
    )


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu():
    """Avoid OpenMP thread contention overhead on tiny CPU test batches."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)


@pytest.fixture(scope="module")
def trained_vl_jepa() -> dict[str, object]:
    """Train VLJEPA + on-demand LatentTextDecoder once on synthetic grounded concepts."""
    torch.manual_seed(42)
    images, queries, targets, _ = build_concept_dataset(
        samples_per_concept=10, seed=101, include_attribute_queries=True
    )

    model = VLJEPA(
        vocab_size=VOCAB_SIZE,
        in_channels=3,
        d_model=48,
        embed_dim=32,
        grid_size=4,
        num_heads=4,
        predictor_layers=2,
        text_layers=1,
        max_query_len=8,
        max_target_len=8,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        temperature=0.1,
        sigreg_weight=0.05,
        sigreg_num_slices=64,
    )

    # Phase 1: Pure JEPA continuous-embedding training (excluding text_decoder)
    jepa_params = [
        p
        for name, p in model.named_parameters()
        if not name.startswith("text_decoder.")
    ]
    optimizer = torch.optim.AdamW(jepa_params, lr=4e-3, weight_decay=1e-4)

    batch_size = 72
    num_samples = images.shape[0]
    sigreg_gen = torch.Generator().manual_seed(7)
    perm_gen = torch.Generator().manual_seed(13)
    epoch_infonce: list[float] = []

    model.train()
    for _epoch in range(22):
        perm = torch.randperm(num_samples, generator=perm_gen)
        running_infonce = 0.0
        steps = 0
        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            out = model.compute_loss(
                images[idx],
                queries[idx],
                targets[idx],
                multi_positive=True,
                generator=sigreg_gen,
            )
            optimizer.zero_grad()
            out["loss"].backward()
            optimizer.step()
            running_infonce += float(out["infonce_loss"].item())
            steps += 1
        epoch_infonce.append(running_infonce / steps)

    # Phase 2: Train lightweight on-demand LatentTextDecoder on frozen embeddings
    dec_opt = torch.optim.AdamW(model.text_decoder.parameters(), lr=1e-2)
    with torch.no_grad():
        cached_pred_emb = model.predict(images, queries)

    for _epoch in range(35):
        perm = torch.randperm(num_samples, generator=perm_gen)
        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            dec_loss = model.text_decoder.compute_loss(
                cached_pred_emb[idx], targets[idx], detach_embeddings=True
            )
            dec_opt.zero_grad()
            dec_loss.backward()
            dec_opt.step()

    model.eval()
    model.text_decoder.reset_counters()
    return {
        "model": model,
        "epoch_infonce": epoch_infonce,
    }


# ---------------------------------------------------------------------------
# Architecture & Objective Tests
# ---------------------------------------------------------------------------


def test_vl_jepa_shapes_frame_and_video_clip() -> None:
    """Verify both (B, C, H, W) frames and (B, T, C, H, W) clips map cleanly to S_Y_hat."""
    torch.manual_seed(0)
    model = VLJEPA(
        vocab_size=VOCAB_SIZE,
        in_channels=3,
        d_model=32,
        embed_dim=24,
        grid_size=4,
        num_heads=4,
        predictor_layers=1,
        text_layers=1,
    )
    model.eval()

    frames = torch.randn(5, 3, 16, 16)
    clips = torch.randn(5, 3, 3, 16, 16)  # B=5, T=3 frames
    query = torch.tensor([[Q_DESCRIBE, PAD_ID]] * 5, dtype=torch.long)
    target = torch.tensor([[7, 10, 12, EOS_ID]] * 5, dtype=torch.long)

    s_v_frame = model.encode_vision(frames)
    s_v_clip = model.encode_vision(clips)
    assert s_v_frame.shape == (5, 16, 32)
    assert s_v_clip.shape == (5, 3 * 16, 32)

    out_frame = model(frames, query, target)
    out_clip = model(clips, query, target)
    assert out_frame["pred_embeddings"].shape == (5, 24)
    assert out_frame["target_embeddings"].shape == (5, 24)
    assert out_clip["pred_embeddings"].shape == (5, 24)

    # Both S_Y_hat and S_Y must be L2-normalized
    for emb in (
        out_frame["pred_embeddings"],
        out_frame["target_embeddings"],
        out_clip["pred_embeddings"],
    ):
        norms = emb.norm(p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_jepa_training_never_invokes_text_decoder_and_sigreg_toggle() -> None:
    """JEPA compute_loss must operate purely in embedding space with optional SIGReg."""
    torch.manual_seed(1)
    model = VLJEPA(
        vocab_size=VOCAB_SIZE,
        in_channels=3,
        d_model=32,
        embed_dim=16,
        grid_size=4,
        num_heads=4,
        sigreg_weight=0.05,
        sigreg_num_slices=32,
    )
    frames = torch.randn(8, 3, 16, 16)
    query = torch.tensor([[Q_DESCRIBE, PAD_ID]] * 8, dtype=torch.long)
    targets = torch.tensor(
        [concept_target_tokens(*ALL_CONCEPTS[i]) for i in range(8)],
        dtype=torch.long,
    )

    # With SIGReg disabled
    out_no_reg = model.compute_loss(frames, query, targets, sigreg_weight=0.0)
    assert float(out_no_reg["sigreg_loss"].item()) == 0.0
    assert torch.allclose(out_no_reg["loss"], out_no_reg["infonce_loss"])

    # With SIGReg enabled
    gen = torch.Generator().manual_seed(99)
    out_reg = model.compute_loss(
        frames, query, targets, sigreg_weight=0.05, generator=gen
    )
    assert float(out_reg["sigreg_loss"].item()) > 0.0
    assert float(out_reg["loss"].item()) > float(out_reg["infonce_loss"].item())

    model.zero_grad()
    out_reg["loss"].backward()

    # Text decoder must never be called or receive gradients during JEPA training
    assert model.text_decoder.decode_calls == 0
    assert all(p.grad is None for p in model.text_decoder.parameters())

    # Core JEPA modules must all receive finite gradients
    for module in (model.x_encoder, model.query_encoder, model.y_encoder, model.predictor):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)


def test_bidirectional_infonce_identity_and_alignment() -> None:
    """Verify exact equivalence between pos_mask=None and identity mask, plus alignment."""
    torch.manual_seed(2)
    z1 = torch.randn(10, 16)
    z2 = torch.randn(10, 16)

    loss_none = bidirectional_infonce_loss(z1, z2, temperature=0.1, pos_mask=None)
    loss_eye = bidirectional_infonce_loss(
        z1, z2, temperature=0.1, pos_mask=torch.eye(10)
    )
    assert torch.allclose(loss_none, loss_eye, atol=1e-6)

    # Perfectly aligned embeddings must have strictly lower loss than random pairs
    loss_aligned = bidirectional_infonce_loss(z1, z1.clone(), temperature=0.1)
    assert float(loss_aligned.item()) < float(loss_none.item()) * 0.2


# ---------------------------------------------------------------------------
# End-to-End Grounded Concept Training, Zero-Shot, Retrieval & On-Demand Decoding
# ---------------------------------------------------------------------------


def test_vl_jepa_training_convergence_and_zero_shot_classification(
    trained_vl_jepa: dict[str, object],
) -> None:
    """InfoNCE drops sharply and zero-shot classification exceeds 90% without a decoder."""
    model: VLJEPA = trained_vl_jepa["model"]  # type: ignore[assignment]
    epoch_infonce: list[float] = trained_vl_jepa["epoch_infonce"]  # type: ignore[assignment]

    # Verify sharp drop in InfoNCE alignment loss
    assert epoch_infonce[-1] < epoch_infonce[0] * 0.25
    assert epoch_infonce[-1] < 0.35

    # Evaluate on held-out noisy images (8 samples x 12 concepts = 96 images)
    test_images, test_queries, _, true_concept_idx = build_concept_dataset(
        samples_per_concept=8, seed=999, include_attribute_queries=False, noise_std=0.05
    )
    candidate_tokens = torch.tensor(
        [concept_target_tokens(*c) for c in ALL_CONCEPTS], dtype=torch.long
    )

    calls_before = model.text_decoder.decode_calls
    zs = model.classify_zero_shot(test_images, test_queries, candidate_tokens)
    calls_after = model.text_decoder.decode_calls

    assert calls_after == calls_before  # Zero text decoder calls!
    assert zs["similarities"].shape == (test_images.shape[0], len(ALL_CONCEPTS))
    assert zs["rankings"].shape == (test_images.shape[0], len(ALL_CONCEPTS))

    acc = (zs["pred_indices"] == true_concept_idx).float().mean().item()
    assert acc > 0.90, f"Expected >90% zero-shot accuracy, got {acc:.3f}"

    # Verify embeddings did not collapse (collapsed rank ~1; 3x2x2 factors span >=4 DoF)
    eff_rank = effective_rank(zs["pred_embeddings"])
    assert eff_rank > 4.0, f"Embedding collapse detected: effective_rank={eff_rank:.2f}"

    # Verify query-conditioned zero-shot classification on the SAME images
    color_cands = torch.tensor(
        [[c, EOS_ID, PAD_ID, PAD_ID] for c in COLOR_IDS], dtype=torch.long
    )
    pos_cands = torch.tensor(
        [[p, EOS_ID, PAD_ID, PAD_ID] for p in POS_IDS], dtype=torch.long
    )
    zs_color = model.classify_zero_shot(
        test_images, torch.tensor([Q_COLOR, PAD_ID]), color_cands
    )
    zs_pos = model.classify_zero_shot(
        test_images, torch.tensor([Q_POS, PAD_ID]), pos_cands
    )

    true_colors = torch.tensor(
        [COLOR_IDS.index(ALL_CONCEPTS[i][0]) for i in true_concept_idx.tolist()]
    )
    true_pos = torch.tensor(
        [POS_IDS.index(ALL_CONCEPTS[i][2]) for i in true_concept_idx.tolist()]
    )
    color_acc = (zs_color["pred_indices"] == true_colors).float().mean().item()
    pos_acc = (zs_pos["pred_indices"] == true_pos).float().mean().item()
    assert color_acc > 0.90, f"Expected >90% color zero-shot acc, got {color_acc:.3f}"
    assert pos_acc > 0.90, f"Expected >90% pos zero-shot acc, got {pos_acc:.3f}"

    # Different queries on identical images must produce distinct latent embeddings
    cos_diff_queries = (
        zs_color["pred_embeddings"] * zs_pos["pred_embeddings"]
    ).sum(dim=-1).mean().item()
    assert cos_diff_queries < 0.7


def test_vl_jepa_text_to_vision_retrieval(
    trained_vl_jepa: dict[str, object],
) -> None:
    """Verify cross-modal text-to-vision retrieval in shared continuous latent space."""
    model: VLJEPA = trained_vl_jepa["model"]  # type: ignore[assignment]
    gen = torch.Generator().manual_seed(2026)

    vision_bank = torch.stack(
        [
            render_concept_image(c, s, p, generator=gen, noise_std=0.05)
            for (c, s, p) in ALL_CONCEPTS
        ],
        dim=0,
    )
    text_queries = torch.tensor(
        [concept_target_tokens(*c) for c in ALL_CONCEPTS], dtype=torch.long
    )
    prompt = torch.tensor([Q_DESCRIBE, PAD_ID], dtype=torch.long)

    calls_before = model.text_decoder.decode_calls
    ret = model.retrieve_text_to_vision(vision_bank, prompt, text_queries, top_k=3)
    assert model.text_decoder.decode_calls == calls_before

    assert ret["similarities"].shape == (12, 12)
    assert ret["rankings"].shape == (12, 3)

    expected = torch.arange(len(ALL_CONCEPTS))
    recall_at_1 = (ret["top1_indices"] == expected).float().mean().item()
    recall_at_3 = (ret["rankings"] == expected.unsqueeze(1)).any(dim=1).float().mean().item()
    assert recall_at_1 >= 0.90, f"Expected Recall@1 >= 0.90, got {recall_at_1:.3f}"
    assert recall_at_3 >= 0.95, f"Expected Recall@3 >= 0.95, got {recall_at_3:.3f}"


def test_latent_text_decoder_on_demand(
    trained_vl_jepa: dict[str, object],
) -> None:
    """Verify lightweight LatentTextDecoder accurately inverts S_Y_hat on demand."""
    model: VLJEPA = trained_vl_jepa["model"]  # type: ignore[assignment]
    test_images, test_queries, test_targets, _ = build_concept_dataset(
        samples_per_concept=4, seed=777, include_attribute_queries=False, noise_std=0.05
    )

    model.text_decoder.reset_counters()
    with torch.no_grad():
        pred_emb = model.predict(test_images, test_queries)
    assert model.text_decoder.decode_calls == 0

    decoded = model.decode_embeddings(pred_emb, max_len=test_targets.shape[1])
    assert model.text_decoder.decode_calls == 1
    assert model.text_decoder.decoded_samples == test_images.shape[0]
    assert decoded.shape == test_targets.shape

    exact_match = (decoded == test_targets).all(dim=-1).float().mean().item()
    assert exact_match >= 0.90, f"Expected >=90% exact decode match, got {exact_match:.3f}"


# ---------------------------------------------------------------------------
# SelectiveStreamDecoder Tests (Embedding-Guided Selective Decoding)
# ---------------------------------------------------------------------------


def _build_piecewise_event_stream(
    segment_concepts: list[int],
    frames_per_segment: int,
    seed: int,
    noise_std: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Create a piecewise-constant multi-event visual stream with per-frame noise."""
    gen = torch.Generator().manual_seed(seed)
    frames: list[torch.Tensor] = []
    gt_tokens: list[list[int]] = []
    transition_frames: list[int] = []

    for seg_i, c_idx in enumerate(segment_concepts):
        if seg_i > 0:
            transition_frames.append(seg_i * frames_per_segment)
        c, s, p = ALL_CONCEPTS[c_idx]
        tok = concept_target_tokens(c, s, p)
        for _ in range(frames_per_segment):
            frames.append(
                render_concept_image(c, s, p, generator=gen, noise_std=noise_std)
            )
            gt_tokens.append(tok)

    return (
        torch.stack(frames, dim=0),
        torch.tensor(gt_tokens, dtype=torch.long),
        transition_frames,
    )


def test_selective_stream_decoder_piecewise_constant_events(
    trained_vl_jepa: dict[str, object],
) -> None:
    """40-frame stream with 4 scene transitions: triggers near transitions, >=2.5x speedup, high accuracy."""
    model: VLJEPA = trained_vl_jepa["model"]  # type: ignore[assignment]
    # 5 distinct semantic events x 8 frames = 40 frames (4 scene transitions at 8, 16, 24, 32)
    segment_concepts = [0, 5, 11, 2, 9]
    frames, gt_tokens, true_transitions = _build_piecewise_event_stream(
        segment_concepts=segment_concepts,
        frames_per_segment=8,
        seed=31415,
        noise_std=0.04,
    )
    assert frames.shape == (40, 3, 16, 16)
    assert true_transitions == [8, 16, 24, 32]

    query = torch.tensor([Q_DESCRIBE, PAD_ID], dtype=torch.long)
    stream_decoder = SelectiveStreamDecoder(
        model=model,
        threshold=0.25,
        ema_alpha=1.0,
        min_gap=1,
        max_decode_len=gt_tokens.shape[1],
    )

    model.text_decoder.reset_counters()
    result = stream_decoder.decode_stream(frames, query)

    # Decoder must ONLY be invoked on triggered frames (never all 40 frames!)
    assert model.text_decoder.decode_calls == result.num_decodes
    assert result.total_frames == 40
    assert result.decoded_indices[0] == 0
    assert result.decoded_outputs.shape == (result.num_decodes, gt_tokens.shape[1])
    assert result.frame_outputs.shape == gt_tokens.shape
    assert result["speedup_factor"] == pytest.approx(40.0 / result.num_decodes)
    assert result["decode_ratio"] == pytest.approx(result.num_decodes / 40.0)

    # Must cut decode operations by >= 2.5x vs per-frame decoding
    assert result.speedup_factor >= 2.5, (
        f"Expected >=2.5x speedup, got {result.speedup_factor:.2f}x "
        f"(decoded at {result.decoded_indices})"
    )
    assert result.decode_ratio <= 0.4

    # Every true semantic scene transition must trigger a decode within +/- 1 frame
    for t_true in true_transitions:
        min_offset = min(abs(idx - t_true) for idx in result.decoded_indices)
        assert min_offset <= 1, (
            f"Missed transition at frame {t_true}; decoded_indices={result.decoded_indices}"
        )

    # High per-frame event accuracy across the entire 40-frame stream
    frame_exact_acc = (result.frame_outputs == gt_tokens).all(dim=-1).float().mean().item()
    assert frame_exact_acc >= 0.90, (
        f"Expected >=90% stream event accuracy, got {frame_exact_acc:.3f}"
    )


def test_selective_stream_decoder_smoothed_change_point_detection(
    trained_vl_jepa: dict[str, object],
) -> None:
    """Verify EMA-smoothed change-point detection remains accurate and fast under noise."""
    model: VLJEPA = trained_vl_jepa["model"]  # type: ignore[assignment]
    segment_concepts = [1, 6, 10, 4, 8]
    frames, gt_tokens, true_transitions = _build_piecewise_event_stream(
        segment_concepts=segment_concepts,
        frames_per_segment=8,
        seed=27182,
        noise_std=0.06,
    )
    query = torch.tensor([Q_DESCRIBE, PAD_ID], dtype=torch.long)

    smoothed_decoder = SelectiveStreamDecoder(
        model=model,
        threshold=0.22,
        ema_alpha=0.75,
        min_gap=2,
        max_decode_len=gt_tokens.shape[1],
    )
    result = smoothed_decoder(frames, query)

    assert result.speedup_factor >= 2.5
    for t_true in true_transitions:
        min_offset = min(abs(idx - t_true) for idx in result.decoded_indices)
        assert min_offset <= 2, (
            f"Smoothed detector missed transition {t_true}; indices={result.decoded_indices}"
        )

    frame_acc = (result.frame_outputs == gt_tokens).all(dim=-1).float().mean().item()
    assert frame_acc >= 0.85, f"Expected >=85% smoothed stream acc, got {frame_acc:.3f}"


def test_validation_errors() -> None:
    """Verify input validation raises informative ValueErrors."""
    with pytest.raises(ValueError):
        VLJEPA(vocab_size=2)
    with pytest.raises(ValueError):
        VLJEPA(vocab_size=VOCAB_SIZE, temperature=0.0)
    with pytest.raises(ValueError):
        VLJEPA(vocab_size=VOCAB_SIZE, sigreg_weight=-0.1)

    model = VLJEPA(vocab_size=VOCAB_SIZE, d_model=16, embed_dim=8, num_heads=2)
    with pytest.raises(ValueError):
        SelectiveStreamDecoder(model, threshold=2.5)
    with pytest.raises(ValueError):
        SelectiveStreamDecoder(model, ema_alpha=0.0)
    with pytest.raises(ValueError):
        model.encode_vision(torch.randn(2, 16, 16))  # missing channel dim
    with pytest.raises(ValueError):
        LatentTextDecoder(vocab_size=VOCAB_SIZE, embed_dim=8).generate(torch.randn(2, 3, 8))
