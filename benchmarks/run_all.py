"""Reproducible CPU benchmark suite for jepa-frontier-research-2026.

Runs end-to-end experiments across all 5 research pillars and writes real
measured results to RESULTS.md:
  1. LeJEPA + SIGReg vs. Unregularized JEPA (collapse prevention, arXiv:2511.08544)
  2. LeWorldModel (LeWM) pixel training + CEM latent planning (arXiv:2603.19312)
  3. H-JEPA multi-timescale slow-vs-fast linear probe R^2 + top-down planning (arXiv:2610.06805)
  4. T2G temporal ranking metric vs. Euclidean L2 + LRC equivariance curve (arXiv:2611.05847, 2610.37588)
  5. 2026 US/EU Frontier Architectures: TTT fast-weight recall, State Space Attention
     streaming parity, and Masked Discrete Diffusion S^3 test-time search.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import platform
import time
import torch
import torch.nn.functional as F

from jepa_frontier import (
    data as replay_data,
    lapa_tuning,
    phys_jepa,
    quant_jepa,
)
from jepa_frontier import (
    DJEPARescorer,
    HJEPA,
    LAPAWrapper,
    LRCJEPA,
    LambdaJEPA,
    LeJEPA,
    LeVJEPA,
    LeWorldModel,
    MJEPA,
    MaskedDiscreteDiffusionLM,
    MultiTimescalePointMassEnv,
    POINT_MASS_STATE_NAMES,
    SelectiveStreamDecoder,
    StateSpaceAttention,
    TTTLinearLayer,
    TimeToGoalMetric,
    VLJEPA,
    VarJEPA,
    compare_backbone_collapse,
    effective_rank,
    evaluate_world_model_lrc,
    fit_linear_state_probe,
    make_nuisance_background_obs,
    measure_decision_local_gap,
    stratified_test_time_search,
    temporal_ranking_accuracy,
    train_hjepa,
    train_lewm,
    train_lrc_jepa,
    train_t2g_metric,
    train_var_jepa,
)


def bench_lejepa() -> dict[str, float]:
    t0 = time.perf_counter()
    torch.manual_seed(7)
    gen = torch.Generator().manual_seed(7)
    n, d_in = 256, 24
    # 8 latent clusters -> 2 noisy views per sample
    centers = torch.randn((8, d_in), generator=gen) * 2.0
    labels = torch.randint(0, 8, (n,), generator=gen)
    base = centers[labels] + 0.35 * torch.randn((n, d_in), generator=gen)
    v1 = base + 0.25 * torch.randn((n, d_in), generator=gen)
    v2 = base + 0.25 * torch.randn((n, d_in), generator=gen)
    views = torch.stack([v1, v2], dim=0)

    def run_variant(lambd: float) -> tuple[float, float, float]:
        torch.manual_seed(11)
        model = LeJEPA(input_dim=d_in, hidden_dim=64, embed_dim=16, lambd=lambd, num_slices=128)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(120):
            opt.zero_grad()
            out = model.compute_loss(views)
            out["loss"].backward()
            opt.step()
        with torch.no_grad():
            z = model.encode(base)
            return effective_rank(z), float(z.std().item()), float(out["pred_loss"].item())

    rank_reg, std_reg, pred_reg = run_variant(0.15)
    rank_noreg, std_noreg, pred_noreg = run_variant(0.0)
    return {
        "rank_lejepa": rank_reg,
        "std_lejepa": std_reg,
        "pred_lejepa": pred_reg,
        "rank_unreg": rank_noreg,
        "std_unreg": std_noreg,
        "pred_unreg": pred_noreg,
        "elapsed_s": time.perf_counter() - t0,
    }


def bench_lewm_and_t2g() -> dict[str, float]:
    t0 = time.perf_counter()
    env = MultiTimescalePointMassEnv()
    train_data = env.collect_trajectories(num_episodes=96, horizon=12, seed=101, render=True)
    eval_data = env.collect_trajectories(num_episodes=32, horizon=12, seed=202, render=True)

    torch.manual_seed(42)
    lewm = LeWorldModel(
        in_channels=2,
        latent_dim=24,
        action_dim=2,
        predictor_hidden_dim=64,
        sigreg_weight=0.1,
        num_slices=128,
        rollout_horizon=3,
    )
    hist = train_lewm(lewm, train_data["obs"], train_data["actions"], steps=120, lr=3e-3, batch_size=32, seed=42)

    with torch.no_grad():
        z_eval = lewm.encode(eval_data["obs"])
        rank_lewm = effective_rank(z_eval.reshape(-1, z_eval.shape[-1]))
        lrc_res = evaluate_world_model_lrc(lewm, eval_data["obs"], eval_data["actions"], horizon=6)
        probe_res = fit_linear_state_probe(
            z_eval, eval_data["states"], feature_names=POINT_MASS_STATE_NAMES, seed=42
        )

        # Evaluate CEM planning vs random actions on 16 start->goal pairs (6-step horizon)
        horizon = 6
        start_states = eval_data["states"][:16, 0]
        goal_states = eval_data["states"][:16, horizon]
        z_start = lewm.encode(env.render_pixels(start_states))
        z_goal = lewm.encode(env.render_pixels(goal_states))
        init_dist = float((start_states[:, :2] - goal_states[:, :2]).norm(dim=-1).mean().item())

        plan = lewm.plan_cem(
            z_start,
            z_goal,
            horizon=horizon,
            num_samples=64,
            num_iters=6,
            num_elites=12,
            generator=torch.Generator().manual_seed(99),
        )
        # Execute planned actions vs random actions in true physics env
        s_cem = start_states.clone()
        s_rnd = start_states.clone()
        r_gen = torch.Generator().manual_seed(77)
        rnd_actions = torch.rand((16, horizon, 2), generator=r_gen) * 2.0 - 1.0
        for h in range(horizon):
            s_cem = env.step(s_cem, plan["actions"][:, h], generator=torch.Generator().manual_seed(h))
            s_rnd = env.step(s_rnd, rnd_actions[:, h], generator=torch.Generator().manual_seed(h))
        cem_dist = float((s_cem[:, :2] - goal_states[:, :2]).norm(dim=-1).mean().item())
        rnd_dist = float((s_rnd[:, :2] - goal_states[:, :2]).norm(dim=-1).mean().item())

        # Train T2G temporal metric on frozen LeWM training latents (zero rewards/labels)
        z_train = lewm.encode(train_data["obs"])

    torch.manual_seed(55)
    t2g = TimeToGoalMetric(latent_dim=24, hidden_dim=64)
    train_t2g_metric(t2g, z_train, steps=250, batch_size=256, lr=3e-3, margin=0.2, seed=55)
    l2_acc = temporal_ranking_accuracy("l2", z_eval, num_triples=2048, seed=123)
    t2g_acc = temporal_ranking_accuracy(t2g, z_eval, num_triples=2048, seed=123)

    return {
        "pred_loss_start": hist["pred_loss"][0],
        "pred_loss_end": hist["pred_loss"][-1],
        "effective_rank": rank_lewm,
        "init_goal_dist": init_dist,
        "random_goal_dist": rnd_dist,
        "cem_goal_dist": cem_dist,
        "lrc_h1": float(lrc_res["lrc_curve"][0].item()),
        "lrc_h6": float(lrc_res["lrc_curve"][-1].item()),
        "probe_pos_r2": 0.5 * (probe_res["r2_by_name"]["x"] + probe_res["r2_by_name"]["y"]),
        "l2_temporal_acc": l2_acc,
        "t2g_temporal_acc": t2g_acc,
        "elapsed_s": time.perf_counter() - t0,
    }


def bench_hjepa() -> dict[str, float]:
    t0 = time.perf_counter()
    env = MultiTimescalePointMassEnv()
    train_data = env.collect_trajectories(num_episodes=96, horizon=16, seed=303, render=False)
    eval_data = env.collect_trajectories(num_episodes=32, horizon=16, seed=404, render=False)

    torch.manual_seed(17)
    model = HJEPA(
        obs_mode="state",
        obs_dim=6,
        action_dim=2,
        strides=(1, 4),
        latent_dims=(16, 8),
        macro_action_dims=(6,),
        hidden_dim=64,
        lambdas=(0.1, 0.1),
        sigreg_slices=128,
    )
    train_hjepa(model, train_data["states"], train_data["actions"], epochs=35, batch_size=32, lr=3e-3, seed=17)

    with torch.no_grad():
        latents = model.encode_all_levels(eval_data["states"])
        z1, z2 = latents[0], latents[1]
        r1 = effective_rank(z1.reshape(-1, z1.shape[-1]))
        r2 = effective_rank(z2.reshape(-1, z2.shape[-1]))
        p1 = fit_linear_state_probe(z1, eval_data["states"], feature_names=POINT_MASS_STATE_NAMES, seed=17)
        p2 = fit_linear_state_probe(z2, eval_data["states"], feature_names=POINT_MASS_STATE_NAMES, seed=17)

    # Top-down hierarchical planning (2 macro steps = 8 primitive steps)
    plan = model.plan_hierarchical(
        eval_data["states"][:8, 0],
        eval_data["states"][:8, 8],
        macro_steps=2,
        planner="gd",
        l2_steps=25,
        l1_steps=25,
        l2_lr=0.15,
        l1_lr=0.15,
    )
    return {
        "rank_l1": r1,
        "rank_l2": r2,
        "l1_slow_pos_r2": 0.5 * (p1["r2_by_name"]["x"] + p1["r2_by_name"]["y"]),
        "l1_fast_osc_r2": 0.5 * (p1["r2_by_name"]["cos_theta"] + p1["r2_by_name"]["sin_theta"]),
        "l2_slow_pos_r2": 0.5 * (p2["r2_by_name"]["x"] + p2["r2_by_name"]["y"]),
        "l2_fast_osc_r2": 0.5 * (p2["r2_by_name"]["cos_theta"] + p2["r2_by_name"]["sin_theta"]),
        "subgoal_cost_initial": float(plan["level1_loss"]),
        "elapsed_s": time.perf_counter() - t0,
    }


def bench_frontier_2026() -> dict[str, float]:
    t0 = time.perf_counter()
    # 1. Fast-Weight TTT in-context recall improvement with frozen outer weights
    torch.manual_seed(21)
    ttt = TTTLinearLayer(d_model=32, n_heads=4, chunk_size=4, base_lr=0.8)
    keys = F.normalize(torch.randn(4, 16, 32), dim=-1)
    values = torch.randn(4, 16, 32)
    adapt = ttt.adapt_in_context_kv(keys, values, num_steps=8)

    # 2. State Space Attention parallel vs O(1)-memory streaming max diff
    torch.manual_seed(22)
    ssa = StateSpaceAttention(d_model=32, n_heads=4, window_size=6, chunk_size=8)
    ssa.eval()
    x = torch.randn(2, 20, 32)
    with torch.no_grad():
        y_par = ssa(x)
        state = None
        ys = []
        for step_idx in range(x.shape[1]):
            yt, state = ssa.step(x[:, step_idx], state)
            ys.append(yt)
        y_stream = torch.stack(ys, dim=1)
        ssa_max_diff = float((y_par - y_stream).abs().max().item())

    # 3. Masked Discrete Diffusion LM + Stratified Test-Time Scaling Search (S^3)
    torch.manual_seed(23)
    vocab_size, mask_id = 12, 11
    dlm = MaskedDiscreteDiffusionLM(
        vocab_size=vocab_size,
        mask_token_id=mask_id,
        d_model=48,
        n_heads=4,
        n_layers=2,
        max_len=16,
    )
    # Train on ascending modulo-8 sequences of length 8
    opt = torch.optim.AdamW(dlm.parameters(), lr=4e-3)
    starts = torch.arange(8).repeat(16)
    seqs = (starts.unsqueeze(1) + torch.arange(8).unsqueeze(0)) % 8
    for _ in range(80):
        opt.zero_grad()
        loss = dlm.compute_loss(seqs)["loss"]
        loss.backward()
        opt.step()

    def ascending_verifier(tokens: torch.Tensor) -> torch.Tensor:
        diffs = (tokens[:, 1:] - tokens[:, :-1]) % 8
        return (diffs == 1).float().mean(dim=-1)

    prompt_tokens = torch.full((4, 8), mask_id, dtype=torch.long)
    prompt_tokens[:, 0] = torch.tensor([0, 2, 4, 6])
    prompt_mask = torch.zeros((4, 8), dtype=torch.bool)
    prompt_mask[:, 0] = True

    greedy = dlm.sample_unmasking(
        batch_size=4,
        seq_len=8,
        steps=6,
        prompt_tokens=prompt_tokens,
        prompt_mask=prompt_mask,
        temperature=0.0,
        generator=torch.Generator().manual_seed(5),
    )
    greedy_score = float(ascending_verifier(greedy).mean().item())
    s3 = stratified_test_time_search(
        dlm,
        prompt_mask,
        prompt_tokens,
        verifier_fn=ascending_verifier,
        num_strata=4,
        particles_per_stratum=4,
        steps=6,
        generator=torch.Generator().manual_seed(5),
    )
    s3_score = float(s3.best_score.mean().item())

    return {
        "ttt_pre_loss": adapt.pre_loss,
        "ttt_post_loss": adapt.post_loss,
        "ssa_stream_max_diff": ssa_max_diff,
        "dlm_greedy_score": greedy_score,
        "dlm_s3_score": s3_score,
        "elapsed_s": time.perf_counter() - t0,
    }


def bench_wave2_jepa() -> dict[str, float]:
    t0 = time.perf_counter()

    # 1. LRC-JEPA (arXiv:2609.34375): dynamics vs static background nuisance disentanglement
    env = MultiTimescalePointMassEnv()
    tr = env.collect_trajectories(num_episodes=64, horizon=10, seed=501, render=False)
    ev = env.collect_trajectories(num_episodes=24, horizon=10, seed=502, render=False)
    tr_nuis = make_nuisance_background_obs(env, tr["states"], seed=601)
    ev_nuis = make_nuisance_background_obs(env, ev["states"], seed=602)
    torch.manual_seed(31)
    lrc_model = LRCJEPA(latent_dim=16, context_dim=12, num_queries=4, num_slices=48, rollout_horizon=3)
    train_lrc_jepa(lrc_model, tr_nuis["obs"], tr["actions"], steps=60, lr=4e-3, batch_size=32, seed=31)
    with torch.no_grad():
        z_ev, u_ev = lrc_model.encode_routed(ev_nuis["obs"])
        lrc_rank_z = effective_rank(z_ev.reshape(-1, z_ev.shape[-1]))
        p_z_dyn = fit_linear_state_probe(z_ev, ev["states"], feature_names=POINT_MASS_STATE_NAMES, seed=31)
        # Repeat per-episode static nuisance vector across timesteps for probing
        nuis_seq = ev_nuis["nuisance"].unsqueeze(1).expand(-1, ev["states"].shape[1], -1)
        p_z_nuis = fit_linear_state_probe(z_ev, nuis_seq, seed=31)
        u_flat = u_ev.mean(dim=-2)  # (E, T, context_dim)
        p_u_nuis = fit_linear_state_probe(u_flat, nuis_seq, seed=31)
    lrc_z_pos_r2 = 0.5 * (p_z_dyn["r2_by_name"]["x"] + p_z_dyn["r2_by_name"]["y"])
    lrc_z_nuis_r2 = float(p_z_nuis["mean_r2"])
    lrc_u_nuis_r2 = float(p_u_nuis["mean_r2"])

    # 2. Var-JEPA (arXiv:2603.20111): pure ELBO non-collapse + calibrated heteroscedastic uncertainty
    gen = torch.Generator().manual_seed(701)
    n_tot = 512
    factors = torch.randn((n_tot, 6), generator=gen)
    w_x = torch.randn((6, 12), generator=gen) * 0.8
    w_y = torch.randn((6, 12), generator=gen) * 0.8
    high_regime = (factors[:, 0] > 0.0).float().unsqueeze(-1)
    noise_scale = torch.where(high_regime > 0.5, torch.full_like(high_regime, 1.3), torch.full_like(high_regime, 0.05))
    x_all = factors @ w_x + 0.05 * torch.randn((n_tot, 12), generator=gen)
    y_all = factors @ w_y + noise_scale * torch.randn((n_tot, 12), generator=gen)
    torch.manual_seed(32)
    var_model = VarJEPA(context_dim=12, target_dim=12, latent_dim=12, aux_dim=6, hidden_dim=64)
    var_hist = train_var_jepa(var_model, x_all[:384], y_all[:384], steps=180, lr=3e-3, batch_size=64, seed=32)
    with torch.no_grad():
        ev_out = var_model.compute_elbo(x_all[384:], y_all[384:])
        var_rank = effective_rank(ev_out["mu_sx"])
        lv = ev_out["logvar_sy_prior"].mean(dim=-1)
        is_hi = high_regime[384:, 0] > 0.5
        mid = 0.5 * (lv[is_hi].mean() + lv[~is_hi].mean())
        var_regime_acc = float(((lv > mid) == is_hi).float().mean().item())

    # 3. VL-JEPA (arXiv:2512.10942): continuous target embedding alignment + selective streaming decode
    torch.manual_seed(33)
    vocab_size = 16
    vl = VLJEPA(vocab_size=vocab_size, in_channels=3, d_model=32, embed_dim=24, grid_size=4, num_heads=4, predictor_layers=1)
    # 4 distinct visual concepts (RGB channel/quadrant signatures)
    concept_imgs = torch.zeros((4, 3, 16, 16))
    concept_imgs[0, 0, :8, :8] = 1.0
    concept_imgs[1, 1, :8, 8:] = 1.0
    concept_imgs[2, 2, 8:, :8] = 1.0
    concept_imgs[3, 0, 8:, 8:] = 1.0
    concept_imgs[3, 1, 8:, 8:] = 1.0
    query_tok = torch.tensor([[3, 4]], dtype=torch.long)
    cand_targets = torch.tensor([[5, 9], [6, 10], [7, 11], [8, 12]], dtype=torch.long)
    opt_vl = torch.optim.AdamW(vl.parameters(), lr=4e-3)
    b_idx = torch.arange(4).repeat(8)
    for _ in range(80):
        opt_vl.zero_grad()
        imgs = concept_imgs[b_idx] + 0.05 * torch.randn((32, 3, 16, 16))
        out = vl.compute_loss(imgs, query_tok.expand(32, -1), cand_targets[b_idx])
        out["loss"].backward()
        opt_vl.step()
    vl.eval()
    with torch.no_grad():
        cls_out = vl.classify_zero_shot(concept_imgs, query_tok.expand(4, -1), cand_targets)
        vl_zs_acc = float((cls_out["pred_indices"] == torch.arange(4)).float().mean().item())
        # 40-frame stream with 4 scene segments (10 frames each)
        stream_ids = torch.repeat_interleave(torch.arange(4), 10)
        stream_frames = concept_imgs[stream_ids] + 0.03 * torch.randn((40, 3, 16, 16))
        sel = SelectiveStreamDecoder(vl, threshold=0.25, ema_alpha=0.8)
        sel_res = sel.decode_stream(stream_frames, query_tok.squeeze(0))

    # 4. LAPA (arXiv:2612.04158): closed-loop hierarchical adaptation round on H-JEPA
    torch.manual_seed(34)
    hj = HJEPA(obs_mode="state", obs_dim=6, action_dim=2, strides=(1, 4), latent_dims=(16, 8), hidden_dim=48, sigreg_slices=64)
    hj_data = env.collect_trajectories(num_episodes=48, horizon=12, seed=801, render=False)
    train_hjepa(hj, hj_data["states"], hj_data["actions"], epochs=15, batch_size=24, lr=3e-3, seed=34)
    lapa = LAPAWrapper(hj, hidden_dim=48, success_tol=0.15)
    ev_hj = env.collect_trajectories(num_episodes=6, horizon=8, seed=802, render=False)
    lapa_round = lapa.run_closed_loop_round(
        env,
        ev_hj["states"][:, 0],
        ev_hj["states"][:, 8],
        num_macro_segments=2,
        macro_steps=2,
        l2_steps=15,
        l1_steps=15,
    )

    return {
        "lrc_rank_z": lrc_rank_z,
        "lrc_z_pos_r2": lrc_z_pos_r2,
        "lrc_z_nuis_r2": lrc_z_nuis_r2,
        "lrc_u_nuis_r2": lrc_u_nuis_r2,
        "var_elbo_start": var_hist["neg_elbo"][0],
        "var_elbo_end": var_hist["neg_elbo"][-1],
        "var_rank": var_rank,
        "var_regime_acc": var_regime_acc,
        "vl_zs_acc": vl_zs_acc,
        "vl_speedup": sel_res.speedup_factor,
        "vl_num_decodes": float(sel_res.num_decodes),
        "lapa_landing_err": float(lapa_round["mean_landing_error"]),
        "lapa_r_h": float(lapa_round["r_h"]),
        "lapa_r_l": float(lapa_round["r_l"]),
        "elapsed_s": time.perf_counter() - t0,
    }


def bench_wave3_jepa() -> dict[str, float]:
    t0 = time.perf_counter()

    # 1. lambda-JEPA (arXiv:2609.35288): SACReg prevents backbone dimensional collapse
    lam_res = compare_backbone_collapse(seed=0)
    lam_unreg_rank = lam_res["unregularized"]["backbone_effective_rank"]
    lam_proj_rank = lam_res["projector_only"]["backbone_effective_rank"]
    lam_full_rank = lam_res["lambda_jepa"]["backbone_effective_rank"]
    lam_full_min_eig = lam_res["lambda_jepa"]["backbone_min_eig"]
    lam_proj_min_eig = lam_res["projector_only"]["backbone_min_eig"]

    # 2. LeVJEPA (arXiv:2608.27395): block-causal single-encoder video SSL + token drop speedup
    torch.manual_seed(41)
    lev = LeVJEPA(
        in_channels=2,
        img_size=32,
        patch_size=4,
        max_frames=4,
        embed_dim=48,
        depth=2,
        num_heads=4,
        proj_dim=16,
        causal=True,
        num_slices=64,
    )
    g_clips = torch.randn((4, 4, 2, 32, 32))
    l_clips = g_clips + 0.1 * torch.randn_like(g_clips)

    def time_step(drop_ratio: float) -> float:
        lev.zero_grad(set_to_none=True)
        _ = lev.compute_loss(g_clips, l_clips, drop_ratio=drop_ratio, lambd=0.05)["loss"].backward()
        t_start = time.perf_counter()
        for idx in range(3):
            lev.zero_grad(set_to_none=True)
            out = lev.compute_loss(
                g_clips,
                l_clips,
                drop_ratio=drop_ratio,
                lambd=0.05,
                generator=torch.Generator().manual_seed(10 + idx),
            )
            out["loss"].backward()
        return (time.perf_counter() - t_start) / 3.0

    t_full = time_step(0.0)
    t_drop = time_step(0.80)
    lev_speedup = t_full / max(t_drop, 1e-9)
    # Check strict causality
    with torch.no_grad():
        c1 = torch.randn((2, 4, 2, 32, 32))
        c2 = c1.clone()
        c2[:, 2:] = torch.randn_like(c2[:, 2:])
        f1 = lev.encode_frames_causal(c1)
        f2 = lev.encode_frames_causal(c2)
        lev_causal_leak = float((f1[:, :2] - f2[:, :2]).abs().max().item())

    # 3. D-JEPA (arXiv:2609.24749): closing the decision-local prediction gap
    gen = torch.Generator().manual_seed(901)
    n_tr, n_te, k_cand, d_lat = 120, 60, 12, 8
    z_goal = torch.randn((n_tr + n_te, d_lat), generator=gen)
    w_res = torch.randn((d_lat,), generator=gen)
    w_res = w_res / w_res.norm()
    # Native costs follow smooth global distance; realized costs add a local contact/drift residual
    z_pred = z_goal.unsqueeze(1) + 0.35 * torch.randn((n_tr + n_te, k_cand, d_lat), generator=gen)
    native = (z_pred - z_goal.unsqueeze(1)).norm(dim=-1)
    delta_proj = ((z_pred - z_goal.unsqueeze(1)) @ w_res)
    realized = native + 0.25 * torch.sin(3.0 * delta_proj)
    rescorer = DJEPARescorer(latent_dim=d_lat, hidden_dim=48, num_heads=4, num_layers=2, epsilon=0.2)
    rescorer.fit_counterfactual(
        z_pred[:n_tr],
        z_goal[:n_tr],
        native[:n_tr],
        realized[:n_tr],
        epochs=60,
        batch_size=30,
        seed=42,
    )
    dj_before = measure_decision_local_gap(native[n_tr:], realized[n_tr:], top_k=4)
    aligned_te, _ = rescorer.rescore_candidates(z_pred[n_tr:], z_goal[n_tr:], native[n_tr:])
    dj_after = measure_decision_local_gap(aligned_te, realized[n_tr:], top_k=4)

    # 4. MJEPA (arXiv:2606.25225): cross-modal positive transfer across A, V, and A-V
    def make_av_dataset(
        n_train: int = 240, n_test: int = 120, seed: int = 777
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        k_cls, t_a, t_v, d_a, d_v = 6, 6, 5, 16, 20
        proto_a = F.normalize(torch.randn((k_cls, d_a), generator=g), dim=-1) * 2.0
        proto_v = F.normalize(torch.randn((k_cls, d_v), generator=g), dim=-1) * 2.2
        nuis_basis_a = torch.randn((4, d_a), generator=g) / 2.0
        nuis_basis_v = torch.randn((4, d_v), generator=g) / 2.0

        def sample(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            labels = (torch.arange(n) % k_cls)[torch.randperm(n, generator=g)]
            nuis_a = 2.0 * (torch.randn((n, 4), generator=g) @ nuis_basis_a).unsqueeze(1)
            nuis_v = 2.0 * (torch.randn((n, 4), generator=g) @ nuis_basis_v).unsqueeze(1)
            audio = proto_a[labels].unsqueeze(1) + nuis_a + 0.3 * torch.randn((n, t_a, d_a), generator=g)
            video = proto_v[labels].unsqueeze(1) + nuis_v + 0.3 * torch.randn((n, t_v, d_v), generator=g)
            return audio, video, labels

        return (*sample(n_train), *sample(n_test))

    a_tr, v_tr, y_tr, a_te, v_te, y_te = make_av_dataset()

    def eval_mjepa(cross_w: float) -> tuple[float, float]:
        torch.manual_seed(43)
        m = MJEPA(
            audio_dim=16,
            video_dim=20,
            d_model=48,
            num_heads=4,
            num_layers=1,
            sigreg_weight=0.05,
            num_slices=64,
        )
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(43)
        for _ in range(90):
            idx = torch.randperm(a_tr.shape[0], generator=g)[:60]
            opt.zero_grad()
            m.compute_loss(a_tr[idx], v_tr[idx], cross_modal_weight=cross_w, generator=g)["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            zav_tr = m.encode_joint(a_tr, v_tr)
            za_te, zv_te = m.encode_audio(a_te), m.encode_video(v_te)
            zav_te = m.encode_joint(a_te, v_te)
            cos_dist = float((1.0 - F.cosine_similarity(za_te, zv_te, dim=-1)).mean().item())
            mu = zav_tr.mean(dim=0, keepdim=True)
            sd = zav_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
            x_tr = torch.cat([(zav_tr - mu) / sd, torch.ones(zav_tr.shape[0], 1)], dim=-1)
            x_te = torch.cat([(zav_te - mu) / sd, torch.ones(zav_te.shape[0], 1)], dim=-1)
            y_oh = F.one_hot(y_tr, 6).float()
            eye = torch.eye(x_tr.shape[1]) * 1e-2
            eye[-1, -1] = 0.0
            w = torch.linalg.solve(x_tr.T @ x_tr + eye, x_tr.T @ y_oh)
            acc_av = float(((x_te @ w).argmax(dim=-1) == y_te).float().mean().item())
            return cos_dist, acc_av

    mj_naive_cos, mj_naive_av = eval_mjepa(0.0)
    mj_full_cos, mj_full_av = eval_mjepa(1.0)

    return {
        "lam_unreg_rank": lam_unreg_rank,
        "lam_proj_rank": lam_proj_rank,
        "lam_full_rank": lam_full_rank,
        "lam_proj_min_eig": lam_proj_min_eig,
        "lam_full_min_eig": lam_full_min_eig,
        "lev_speedup": lev_speedup,
        "lev_causal_leak": lev_causal_leak,
        "dj_before_top4": float(dj_before["top_k_spearman"]),
        "dj_after_top4": float(dj_after["top_k_spearman"]),
        "dj_before_opt": float(dj_before["optimal_rate"]),
        "dj_after_opt": float(dj_after["optimal_rate"]),
        "dj_before_regret": float(dj_before["top_1_regret"]),
        "dj_after_regret": float(dj_after["top_1_regret"]),
        "mj_naive_cos": mj_naive_cos,
        "mj_full_cos": mj_full_cos,
        "mj_naive_av": mj_naive_av,
        "mj_full_av": mj_full_av,
        "elapsed_s": time.perf_counter() - t0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproducible CPU benchmark runner for jepa-frontier-research-2026")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suites: all,lejepa,lewm,hjepa,frontier,wave2,wave3,data,lapa_tuning,phys_jepa,quant_jepa",
    )
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (default: 1)")
    parser.add_argument("--output", type=str, default=None, help="Output Markdown path (default: RESULTS.md)")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON metrics export path")
    parser.add_argument("--dry-run", action="store_true", help="Print selected suites without running benchmarks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_suites = [
        "lejepa",
        "lewm",
        "hjepa",
        "frontier",
        "wave2",
        "wave3",
        "data",
        "lapa_tuning",
        "phys_jepa",
        "quant_jepa",
    ]
    selected = all_suites if args.suite.strip().lower() == "all" else [s.strip() for s in args.suite.split(",") if s.strip()]
    unknown = [s for s in selected if s not in all_suites]
    if unknown:
        raise SystemExit(f"Unknown suite(s): {', '.join(unknown)}. Valid: {', '.join(all_suites)}")
    if args.dry_run:
        print(f"Dry run — would execute {len(selected)} suite(s): {', '.join(selected)}")
        return

    torch.set_num_threads(args.threads)
    metrics: dict[str, dict[str, float]] = {}
    sections: list[str] = [
        f"# Reproducible CPU Benchmark Results\n\n"
        f"Generated by `PYTHONPATH=src OMP_NUM_THREADS={args.threads} python -m benchmarks.run_all` "
        f"on `{platform.machine()}` (`Python {platform.python_version()}`, `PyTorch {torch.__version__}`, "
        f"CPU-only, {args.threads} thread(s)).\n"
    ]

    if "lejepa" in selected:
        print("Running lejepa: LeJEPA + SIGReg collapse benchmark...")
        r_lejepa = bench_lejepa()
        metrics["lejepa"] = r_lejepa
        sections.append(f"""
## 1. LeJEPA + SIGReg Collapse Prevention (`arXiv:2511.08544`)

| Variant | Effective Rank (D=16) | Embedding Std | Multi-View Pred Loss | Runtime |
|---|---:|---:|---:|---:|
| **LeJEPA (`lambda=0.15`, SIGReg)** | **{r_lejepa['rank_lejepa']:.2f}** | **{r_lejepa['std_lejepa']:.3f}** | {r_lejepa['pred_lejepa']:.4f} | {r_lejepa['elapsed_s']:.2f}s |
| Unregularized JEPA (`lambda=0.0`) | {r_lejepa['rank_unreg']:.2f} | {r_lejepa['std_unreg']:.5f} | {r_lejepa['pred_unreg']:.6f} | — |
""")

    if "lewm" in selected:
        print("Running lewm: LeWorldModel (LeWM) + T2G + LRC benchmark...")
        r_lewm = bench_lewm_and_t2g()
        metrics["lewm"] = r_lewm
        sections.append(f"""
## 2. LeWorldModel (LeWM) + T2G + LRC Diagnostics (`arXiv:2603.19312`, `2611.05847`, `2610.37588`)

| Metric | Measured Value |
|---|---:|
| Latent Prediction Loss (step 1 -> step 120) | {r_lewm['pred_loss_start']:.4f} -> **{r_lewm['pred_loss_end']:.4f}** |
| Latent Effective Rank (D=24, no EMA / no decoder) | **{r_lewm['effective_rank']:.2f}** |
| Linear State Probe $R^2$ (agent position `x, y` from pixels) | **{r_lewm['probe_pos_r2']:.3f}** |
| Latent Rollout Consistency (LRC error, h=1 -> h=6) | {r_lewm['lrc_h1']:.4f} -> {r_lewm['lrc_h6']:.4f} |
| CEM Planning Distance to Goal (Initial / Random / **LeWM CEM**) | {r_lewm['init_goal_dist']:.3f} / {r_lewm['random_goal_dist']:.3f} / **{r_lewm['cem_goal_dist']:.3f}** |
| Temporal Near-vs-Far Ordering Accuracy (Euclidean L2 vs. **T2G Metric**) | {r_lewm['l2_temporal_acc']*100:.1f}% vs. **{r_lewm['t2g_temporal_acc']*100:.1f}%** |
| Runtime | {r_lewm['elapsed_s']:.2f}s |
""")

    if "hjepa" in selected:
        print("Running hjepa: H-JEPA multi-timescale hierarchy benchmark...")
        r_hjepa = bench_hjepa()
        metrics["hjepa"] = r_hjepa
        sections.append(f"""
## 3. H-JEPA Multi-Timescale Hierarchy (`arXiv:2610.06805`)

| Level | Temporal Stride | Effective Rank | Slow Position Probe $R^2$ (`x, y`) | Fast Nuisance Probe $R^2$ (`cos θ, sin θ`) |
|---|---:|---:|---:|---:|
| Level 1 (Fine, D=16) | 1 | {r_hjepa['rank_l1']:.2f} | {r_hjepa['l1_slow_pos_r2']:.3f} | {r_hjepa['l1_fast_osc_r2']:.3f} |
| Level 2 (Coarse, D=8) | 4 | {r_hjepa['rank_l2']:.2f} | **{r_hjepa['l2_slow_pos_r2']:.3f}** | {r_hjepa['l2_fast_osc_r2']:.3f} |

*(Runtime: {r_hjepa['elapsed_s']:.2f}s; top-down GD hierarchical planner subgoal cost: {r_hjepa['subgoal_cost_initial']:.4f}.)*
""")

    if "frontier" in selected:
        print("Running frontier: 2026 Frontier Architectures (TTT, SSA, Discrete Diffusion S^3)...")
        r_f26 = bench_frontier_2026()
        metrics["frontier"] = r_f26
        sections.append(f"""
## 4. 2026 US & European Frontier Architectures

| Architecture | Paper Reference | Metric | Measured Result |
|---|---|---|---|
| **TTTLinearLayer** | `arXiv:2601.16175`, `2608.01672` | In-Context KV Recall Loss (Pre -> Post 8 fast-weight steps, frozen slow weights) | {r_f26['ttt_pre_loss']:.4f} -> **{r_f26['ttt_post_loss']:.4f}** |
| **StateSpaceAttention** | `arXiv:2609.39034`, `2611.33625` | Parallel vs. O(1)-Memory Streaming Max Abs Error | **{r_f26['ssa_stream_max_diff']:.2e}** |
| **MaskedDiscreteDiffusionLM + $S^3$** | `arXiv:2604.06260`, `2607.13431` | Verifier Accuracy (Greedy vs. **Stratified Search $S^3$**) | {r_f26['dlm_greedy_score']*100:.1f}% vs. **{r_f26['dlm_s3_score']*100:.1f}%** |

*(Runtime: {r_f26['elapsed_s']:.2f}s.)*
""")

    if "wave2" in selected:
        print("Running wave2: Wave 2 JEPA (LRC-JEPA, Var-JEPA, VL-JEPA, LAPA)...")
        r_w2 = bench_wave2_jepa()
        metrics["wave2"] = r_w2
        sections.append(f"""
## 5. Wave 2 JEPA Advances (`LRC-JEPA`, `Var-JEPA`, `VL-JEPA`, `LAPA`)

| Architecture | Paper Reference | Metric | Measured Result |
|---|---|---|---|
| **LRC-JEPA** | `arXiv:2609.34375` | Disentanglement: `z -> pos` $R^2$ / `z -> nuisance` $R^2$ / `u -> nuisance` $R^2$ | **{r_w2['lrc_z_pos_r2']:.3f}** / {r_w2['lrc_z_nuis_r2']:.3f} / **{r_w2['lrc_u_nuis_r2']:.3f}** (rank `z` = {r_w2['lrc_rank_z']:.2f}) |
| **Var-JEPA** | `arXiv:2603.20111` | Pure-ELBO Neg-ELBO / Latent Rank / Heteroscedastic Regime Acc | {r_w2['var_elbo_start']:.1f} -> **{r_w2['var_elbo_end']:.1f}** / rank **{r_w2['var_rank']:.2f}** / **{r_w2['var_regime_acc']*100:.1f}%** |
| **VL-JEPA** | `arXiv:2512.10942` | Zero-Shot Embedding Accuracy & Selective Streaming Decode Speedup | **{r_w2['vl_zs_acc']*100:.1f}%** / **{r_w2['vl_speedup']:.1f}x** ({int(r_w2['vl_num_decodes'])}/40 frames decoded) |
| **LAPA (Closed-Loop H-JEPA)** | `arXiv:2612.04158` | Closed-Loop Round Landing Error & Attribution (`r_H` / `r_L`) | err **{r_w2['lapa_landing_err']:.3f}** (`r_H={r_w2['lapa_r_h']:.2f}`, `r_L={r_w2['lapa_r_l']:.2f}`) |

*(Runtime: {r_w2['elapsed_s']:.2f}s.)*
""")

    if "wave3" in selected:
        print("Running wave3: Wave 3 JEPA (lambda-JEPA, LeVJEPA, D-JEPA, MJEPA)...")
        r_w3 = bench_wave3_jepa()
        metrics["wave3"] = r_w3
        sections.append(f"""
## 6. Wave 3 JEPA Advances (`λ-JEPA`, `LeVJEPA`, `D-JEPA`, `MJEPA`)

| Architecture | Paper Reference | Metric | Measured Result |
|---|---|---|---|
| **λ-JEPA (SACReg)** | `arXiv:2609.35288` | Backbone Effective Rank (Unreg / Proj-only / **Full**) & Min Eig | {r_w3['lam_unreg_rank']:.2f} / {r_w3['lam_proj_rank']:.2f} / **{r_w3['lam_full_rank']:.2f}** (min eig {r_w3['lam_proj_min_eig']:.4f} -> **{r_w3['lam_full_min_eig']:.4f}**) |
| **LeVJEPA** | `arXiv:2608.27395` | Token-Drop Speedup (`drop=0.80` vs `0.0`) & Future Causality Leak | **{r_w3['lev_speedup']:.2f}x** / max leak **{r_w3['lev_causal_leak']:.2e}** |
| **D-JEPA** | `arXiv:2609.24749` | Top-4 Spearman / Optimal Rate / Top-1 Regret (Native -> **Aligned**) | {r_w3['dj_before_top4']:.3f} -> **{r_w3['dj_after_top4']:.3f}** / {r_w3['dj_before_opt']*100:.1f}% -> **{r_w3['dj_after_opt']*100:.1f}%** / {r_w3['dj_before_regret']:.4f} -> **{r_w3['dj_after_regret']:.4f}** |
| **MJEPA (Audio-Visual)** | `arXiv:2606.25225` | Cross-Modal Cosine Dist & Joint A-V Probe Acc (Naive -> **Cross-Modal**) | {r_w3['mj_naive_cos']:.3f} -> **{r_w3['mj_full_cos']:.3f}** / {r_w3['mj_naive_av']*100:.1f}% -> **{r_w3['mj_full_av']*100:.1f}%** |

*(Runtime: {r_w3['elapsed_s']:.2f}s.)*
""")

    extra_modules = [
        ("data", 7, "Offline PushT & PointMaze Replay Loader (`data.py`, Proposal #2)", replay_data.run_benchmark),
        ("lapa_tuning", 8, "Two-Stage LAPA Closed-Loop Pixel Tuning (`lapa_tuning.py`, Proposal #4)", lapa_tuning.run_benchmark),
        ("phys_jepa", 9, "Physics-Informed Hamiltonian JEPA (`phys_jepa.py`)", phys_jepa.run_benchmark),
        ("quant_jepa", 10, "Financial Regime-Representation JEPA (`quant_jepa.py`)", quant_jepa.run_benchmark),
    ]
    for key, num, title, fn in extra_modules:
        if key in selected:
            print(f"Running {key}: {title}...")
            t0 = time.perf_counter()
            out_md = fn().strip()
            metrics[key] = {"elapsed_s": time.perf_counter() - t0}
            sections.append(f"\n---\n\n## {num}. {title}\n\n{out_md}\n")

    md = "\n".join(s.rstrip() for s in sections) + "\n"
    out_path = Path(args.output) if args.output else Path(__file__).resolve().parent.parent / "RESULTS.md"
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path} ({len(md):,} bytes, {len(selected)} suite(s))")
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
