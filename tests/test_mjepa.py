"""Tests for MJEPA (arXiv:2606.25225): unified audio-visual JEPA."""

from __future__ import annotations

from collections.abc import Iterator
import math
import time
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.mjepa import MJEPA
from jepa_frontier.sigreg import effective_rank


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on tiny CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def make_synthetic_av_dataset(
    n_train: int = 240,
    n_test: int = 180,
    num_classes: int = 6,
    t_audio: int = 8,
    t_video: int = 6,
    audio_dim: int = 24,
    video_dim: int = 32,
    semantic_scale: float = 1.0,
    nuisance_scale: float = 2.2,
    nuisance_rank: int = 6,
    noise_std: float = 0.3,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Generate a coupled synthetic audio-visual event dataset with modality-specific nuisances.

    Each clip belongs to one of ``num_classes`` semantic events that drive both a
    spectral audio signature and a visual frame signature. Each modality is also
    corrupted by an independent, temporally smooth nuisance factor (analogous to
    channel/room acoustics in audio and static background/lighting in video).
    Because the nuisance is predictable *within* a modality but unpredictable
    *across* modalities, naive within-modal shared-encoder training wastes
    capacity on nuisance prediction, whereas cross-modal prediction aligns the
    two streams around the shared semantic event.
    """
    gen = torch.Generator().manual_seed(seed)

    # Distinct semantic class prototypes in audio and video spaces
    audio_proto = F.normalize(torch.randn(num_classes, audio_dim, generator=gen), dim=-1) * math.sqrt(audio_dim / 4.0)
    video_proto = F.normalize(torch.randn(num_classes, video_dim, generator=gen), dim=-1) * math.sqrt(video_dim / 4.0)

    # Low-rank modality-specific nuisance bases (independent of class & each other)
    audio_nuis_basis = torch.randn(nuisance_rank, audio_dim, generator=gen) / math.sqrt(nuisance_rank)
    video_nuis_basis = torch.randn(nuisance_rank, video_dim, generator=gen) / math.sqrt(nuisance_rank)

    # Gentle deterministic temporal envelopes
    a_env = 1.0 + 0.15 * torch.sin(torch.linspace(0.0, math.pi, t_audio)).view(1, t_audio, 1)
    v_env = 1.0 + 0.15 * torch.cos(torch.linspace(0.0, math.pi, t_video)).view(1, t_video, 1)

    def _sample(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        labels = torch.arange(n) % num_classes
        perm = torch.randperm(n, generator=gen)
        labels = labels[perm]

        a_sem = semantic_scale * audio_proto[labels].unsqueeze(1) * a_env
        v_sem = semantic_scale * video_proto[labels].unsqueeze(1) * v_env

        # Temporally smooth independent modality-specific nuisances
        a_coeff = torch.randn(n, nuisance_rank, generator=gen)
        v_coeff = torch.randn(n, nuisance_rank, generator=gen)
        a_nuis = nuisance_scale * (a_coeff @ audio_nuis_basis).unsqueeze(1)
        v_nuis = nuisance_scale * (v_coeff @ video_nuis_basis).unsqueeze(1)

        a_noise = noise_std * torch.randn(n, t_audio, audio_dim, generator=gen)
        v_noise = noise_std * torch.randn(n, t_video, video_dim, generator=gen)

        audio = a_sem + a_nuis + a_noise
        video = v_sem + v_nuis + v_noise
        return audio, video, labels

    tr_a, tr_v, tr_y = _sample(n_train)
    te_a, te_v, te_y = _sample(n_test)
    return {
        "train_audio": tr_a,
        "train_video": tr_v,
        "train_labels": tr_y,
        "test_audio": te_a,
        "test_video": te_v,
        "test_labels": te_y,
    }


def _train_mjepa(
    audio: torch.Tensor,
    video: torch.Tensor,
    cross_modal_weight: float,
    within_modal_weight: float = 1.0,
    steps: int = 110,
    batch_size: int = 60,
    lr: float = 2.5e-3,
    sigreg_weight: float = 0.05,
    seed: int = 7,
) -> tuple[MJEPA, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = MJEPA(
        audio_dim=audio.shape[-1],
        video_dim=video.shape[-1],
        d_model=64,
        num_heads=4,
        num_layers=2,
        pred_hidden_dim=64,
        sigreg_weight=sigreg_weight,
        num_slices=64,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n = audio.shape[0]
    last_out: dict[str, torch.Tensor] = {}
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen)
        opt.zero_grad()
        out = model.compute_loss(
            audio[idx],
            video[idx],
            cross_modal_weight=cross_modal_weight,
            within_modal_weight=within_modal_weight,
            mask_ratio=0.5,
            generator=gen,
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_out = out

    model.eval()
    return model, last_out


def _fit_and_eval_linear_probe(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    reg: float = 1e-2,
) -> float:
    """Closed-form ridge linear probe on frozen embeddings."""
    x_tr = z_train.detach().float()
    x_te = z_test.detach().float()
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    # Augment with bias column
    x_tr_b = torch.cat([x_tr, torch.ones(x_tr.shape[0], 1)], dim=1)
    x_te_b = torch.cat([x_te, torch.ones(x_te.shape[0], 1)], dim=1)

    targets = F.one_hot(y_train, num_classes=num_classes).float()
    d = x_tr_b.shape[1]
    eye = torch.eye(d)
    eye[-1, -1] = 0.0  # do not regularize bias
    w = torch.linalg.solve(x_tr_b.T @ x_tr_b + reg * eye, x_tr_b.T @ targets)
    preds = (x_te_b @ w).argmax(dim=-1)
    return float((preds == y_test).float().mean().item())


def _cross_modal_cosine_distance(z_audio: torch.Tensor, z_video: torch.Tensor) -> float:
    cos_sim = F.cosine_similarity(z_audio.detach().float(), z_video.detach().float(), dim=-1)
    return float((1.0 - cos_sim).mean().item())


def test_shapes_and_unified_encoder_sharing() -> None:
    torch.manual_seed(0)
    batch, t_a, t_v, a_dim, v_dim, d_model = 8, 7, 5, 16, 24, 64
    model = MJEPA(
        audio_dim=a_dim,
        video_dim=v_dim,
        d_model=d_model,
        num_heads=4,
        num_layers=2,
        pred_hidden_dim=64,
        sigreg_weight=0.05,
    )

    audio = torch.randn(batch, t_a, a_dim)
    video = torch.randn(batch, t_v, v_dim)

    # Pooled outputs
    z_a = model.encode_audio(audio)
    z_v = model.encode_video(video)
    z_av = model.encode_joint(audio, video)
    assert z_a.shape == (batch, d_model)
    assert z_v.shape == (batch, d_model)
    assert z_av.shape == (batch, d_model)

    # Token sequence outputs
    zt_a = model.encode_audio(audio, pool=False)
    zt_v = model.encode_video(video, pool=False)
    zt_av = model.encode_joint(audio, video, pool=False)
    assert zt_a.shape == (batch, t_a, d_model)
    assert zt_v.shape == (batch, t_v, d_model)
    assert zt_av.shape == (batch, t_a + t_v, d_model)

    # Confirm the exact same unified Transformer encoder runs in all 3 modes
    seen_seq_lens: list[int] = []

    def _hook(module: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        assert module is model.encoder
        seen_seq_lens.append(inp[0].shape[1])

    handle = model.encoder.register_forward_hook(_hook)
    try:
        model.encode_audio(audio)
        model.encode_video(video)
        model.encode_joint(audio, video)
    finally:
        handle.remove()
    assert seen_seq_lens == [t_a, t_v, t_a + t_v]

    # Confirm a single encoder handles all modes (no separate video_encoder / audio_encoder)
    assert not hasattr(model, "audio_encoder")
    assert not hasattr(model, "video_encoder")

    # Gradients flow into the shared encoder from each mode independently
    for mode_out in (
        model.encode_audio(audio).sum(),
        model.encode_video(video).sum(),
        model.encode_joint(audio, video).sum(),
    ):
        model.zero_grad()
        mode_out.backward()
        enc_grad_norm = sum(
            p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None
        )
        assert enc_grad_norm > 0.0

    # compute_loss returns all required keys and drives gradients into predictor & encoder
    model.zero_grad()
    loss_dict = model.compute_loss(audio, video, cross_modal_weight=1.0, within_modal_weight=1.0)
    expected_keys = {
        "loss",
        "within_audio_loss",
        "within_video_loss",
        "cross_a2v_loss",
        "cross_v2a_loss",
        "sigreg_loss",
    }
    assert expected_keys.issubset(loss_dict.keys())
    for k in expected_keys:
        assert loss_dict[k].ndim == 0
        assert torch.isfinite(loss_dict[k])

    loss_dict["loss"].backward()
    pred_grad_norm = sum(
        p.grad.norm().item() for p in model.predictor.parameters() if p.grad is not None
    )
    assert pred_grad_norm > 0.0

    # Validation checks
    with pytest.raises(ValueError):
        model.encode_audio(torch.randn(batch, a_dim))
    with pytest.raises(ValueError):
        model.encode_video(torch.randn(batch, t_v, a_dim))
    with pytest.raises(ValueError):
        model.encode_joint(audio, video[: batch - 1])


def test_ema_target_mode_updates_cleanly() -> None:
    torch.manual_seed(1)
    model = MJEPA(
        audio_dim=12,
        video_dim=16,
        d_model=32,
        num_heads=4,
        num_layers=1,
        pred_hidden_dim=32,
        sigreg_weight=0.05,
        ema_target=True,
        ema_decay=0.9,
    )
    assert model.target_encoder is not None
    assert all(not p.requires_grad for p in model.target_encoder.parameters())

    p_on = next(model.encoder.parameters())
    p_tg = next(model.target_encoder.parameters())
    tg_before = p_tg.detach().clone()

    audio = torch.randn(10, 6, 12)
    video = torch.randn(10, 4, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad()
    out = model.compute_loss(audio, video)
    out["loss"].backward()
    opt.step()

    # Target encoder stays unchanged until update_target_encoder is called
    assert torch.equal(p_tg.detach(), tg_before)
    model.update_target_encoder()
    expected = 0.9 * tg_before + 0.1 * p_on.detach()
    assert torch.allclose(p_tg.detach(), expected, atol=1e-6)


def test_cross_modal_prediction_enables_alignment_positive_transfer_and_non_collapse() -> None:
    t0 = time.perf_counter()
    data = make_synthetic_av_dataset()
    tr_a, tr_v, tr_y = data["train_audio"], data["train_video"], data["train_labels"]
    te_a, te_v, te_y = data["test_audio"], data["test_video"], data["test_labels"]
    num_classes = int(tr_y.max().item()) + 1

    # Ablation: naive shared encoder (within-modal only, cross_modal_weight=0.0)
    naive_model, _ = _train_mjepa(tr_a, tr_v, cross_modal_weight=0.0, within_modal_weight=1.0)
    # Full MJEPA: within-modal + bidirectional cross-modal prediction
    full_model, _ = _train_mjepa(tr_a, tr_v, cross_modal_weight=1.0, within_modal_weight=1.0)

    with torch.no_grad():
        naive_tr_a = naive_model.encode_audio(tr_a)
        naive_tr_v = naive_model.encode_video(tr_v)
        naive_tr_av = naive_model.encode_joint(tr_a, tr_v)
        naive_te_a = naive_model.encode_audio(te_a)
        naive_te_v = naive_model.encode_video(te_v)
        naive_te_av = naive_model.encode_joint(te_a, te_v)

        full_tr_a = full_model.encode_audio(tr_a)
        full_tr_v = full_model.encode_video(tr_v)
        full_tr_av = full_model.encode_joint(tr_a, tr_v)
        full_te_a = full_model.encode_audio(te_a)
        full_te_v = full_model.encode_video(te_v)
        full_te_av = full_model.encode_joint(te_a, te_v)

    naive_cos_dist = _cross_modal_cosine_distance(naive_te_a, naive_te_v)
    full_cos_dist = _cross_modal_cosine_distance(full_te_a, full_te_v)

    naive_acc_a = _fit_and_eval_linear_probe(naive_tr_a, tr_y, naive_te_a, te_y, num_classes)
    naive_acc_v = _fit_and_eval_linear_probe(naive_tr_v, tr_y, naive_te_v, te_y, num_classes)
    naive_acc_av = _fit_and_eval_linear_probe(naive_tr_av, tr_y, naive_te_av, te_y, num_classes)

    full_acc_a = _fit_and_eval_linear_probe(full_tr_a, tr_y, full_te_a, te_y, num_classes)
    full_acc_v = _fit_and_eval_linear_probe(full_tr_v, tr_y, full_te_v, te_y, num_classes)
    full_acc_av = _fit_and_eval_linear_probe(full_tr_av, tr_y, full_te_av, te_y, num_classes)

    full_erank_a = effective_rank(full_te_a)
    full_erank_v = effective_rank(full_te_v)
    naive_erank_a = effective_rank(naive_te_a)
    naive_erank_v = effective_rank(naive_te_v)
    full_std_a = float(full_te_a.std(dim=0).mean().item())
    full_std_v = float(full_te_v.std(dim=0).mean().item())
    elapsed = time.perf_counter() - t0

    print(
        f"\n[MJEPA ablation elapsed={elapsed:.2f}s]\n"
        f"  Naive (cross=0.0): cos_dist={naive_cos_dist:.4f}, "
        f"acc_A={naive_acc_a:.3f}, acc_V={naive_acc_v:.3f}, acc_AV={naive_acc_av:.3f}, "
        f"erank_A={naive_erank_a:.2f}, erank_V={naive_erank_v:.2f}\n"
        f"  Full  (cross=1.0): cos_dist={full_cos_dist:.4f}, "
        f"acc_A={full_acc_a:.3f}, acc_V={full_acc_v:.3f}, acc_AV={full_acc_av:.3f}, "
        f"erank_A={full_erank_a:.2f}, erank_V={full_erank_v:.2f}, "
        f"std_A={full_std_a:.3f}, std_V={full_std_v:.3f}"
    )

    # 1. Cross-modal prediction drives strong alignment (much lower cosine distance)
    assert full_cos_dist < naive_cos_dist - 0.15, (
        f"Expected lower cross-modal cosine distance with full MJEPA: "
        f"full={full_cos_dist:.4f} vs naive={naive_cos_dist:.4f}"
    )

    # 2. High frozen linear-probe accuracy across ALL 3 settings
    assert full_acc_a >= 0.85, f"Low full audio-only accuracy: {full_acc_a:.3f}"
    assert full_acc_v >= 0.85, f"Low full video-only accuracy: {full_acc_v:.3f}"
    assert full_acc_av >= 0.90, f"Low full joint A-V accuracy: {full_acc_av:.3f}"

    # 3. Positive transfer over naive shared-encoder training across all 3 settings
    assert full_acc_a > naive_acc_a, (
        f"Expected audio positive transfer: full={full_acc_a:.3f} vs naive={naive_acc_a:.3f}"
    )
    assert full_acc_v > naive_acc_v, (
        f"Expected video positive transfer: full={full_acc_v:.3f} vs naive={naive_acc_v:.3f}"
    )
    assert full_acc_av > naive_acc_av, (
        f"Expected joint A-V positive transfer: full={full_acc_av:.3f} vs naive={naive_acc_av:.3f}"
    )

    # 4. Collapse-free representations in both modalities:
    #    - For K=6 semantic event classes, an equidistant class simplex spans rank K - 1 = 5.0;
    #      maintaining effective_rank >= 4.5 (while unregularized std collapses to ~0.02)
    #      confirms neither dimensional collapse nor scale collapse.
    min_semantic_erank = float(num_classes - 1) - 0.5
    assert full_erank_a >= min_semantic_erank, (
        f"Audio latent space collapsed: erank={full_erank_a:.2f} < {min_semantic_erank:.2f}"
    )
    assert full_erank_v >= min_semantic_erank, (
        f"Video latent space collapsed: erank={full_erank_v:.2f} < {min_semantic_erank:.2f}"
    )
    assert full_std_a >= 0.4, f"Audio latent variance collapsed: std={full_std_a:.3f}"
    assert full_std_v >= 0.4, f"Video latent variance collapsed: std={full_std_v:.3f}"
