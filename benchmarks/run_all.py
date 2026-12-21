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
import platform
import time
import torch
import torch.nn.functional as F

from jepa_frontier import (
    HJEPA,
    POINT_MASS_STATE_NAMES,
    LeJEPA,
    LeWorldModel,
    MaskedDiscreteDiffusionLM,
    MultiTimescalePointMassEnv,
    StateSpaceAttention,
    TTTLinearLayer,
    TimeToGoalMetric,
    effective_rank,
    evaluate_world_model_lrc,
    fit_linear_state_probe,
    stratified_test_time_search,
    temporal_ranking_accuracy,
    train_hjepa,
    train_lewm,
    train_t2g_metric,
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


def main() -> None:
    print("Running 1/4: LeJEPA + SIGReg collapse benchmark...")
    r_lejepa = bench_lejepa()
    print("Running 2/4: LeWorldModel (LeWM) + T2G + LRC benchmark...")
    r_lewm = bench_lewm_and_t2g()
    print("Running 3/4: H-JEPA multi-timescale hierarchy benchmark...")
    r_hjepa = bench_hjepa()
    print("Running 4/4: 2026 Frontier Architectures (TTT, SSA, Discrete Diffusion S^3)...")
    r_f26 = bench_frontier_2026()

    md = f"""# Reproducible CPU Benchmark Results

Generated by `PYTHONPATH=src python -m benchmarks.run_all` on `{platform.machine()}` (`Python {platform.python_version()}`, `PyTorch {torch.__version__}`, CPU-only).

## 1. LeJEPA + SIGReg Collapse Prevention (`arXiv:2511.08544`)

| Variant | Effective Rank (D=16) | Embedding Std | Multi-View Pred Loss | Runtime |
|---|---:|---:|---:|---:|
| **LeJEPA (`lambda=0.15`, SIGReg)** | **{r_lejepa['rank_lejepa']:.2f}** | **{r_lejepa['std_lejepa']:.3f}** | {r_lejepa['pred_lejepa']:.4f} | {r_lejepa['elapsed_s']:.2f}s |
| Unregularized JEPA (`lambda=0.0`) | {r_lejepa['rank_unreg']:.2f} | {r_lejepa['std_unreg']:.5f} | {r_lejepa['pred_unreg']:.6f} | — |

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

## 3. H-JEPA Multi-Timescale Hierarchy (`arXiv:2610.06805`)

| Level | Temporal Stride | Effective Rank | Slow Position Probe $R^2$ (`x, y`) | Fast Nuisance Probe $R^2$ (`cos θ, sin θ`) |
|---|---:|---:|---:|---:|
| Level 1 (Fine, D=16) | 1 | {r_hjepa['rank_l1']:.2f} | {r_hjepa['l1_slow_pos_r2']:.3f} | {r_hjepa['l1_fast_osc_r2']:.3f} |
| Level 2 (Coarse, D=8) | 4 | {r_hjepa['rank_l2']:.2f} | **{r_hjepa['l2_slow_pos_r2']:.3f}** | {r_hjepa['l2_fast_osc_r2']:.3f} |

*(Runtime: {r_hjepa['elapsed_s']:.2f}s; top-down GD hierarchical planner subgoal cost: {r_hjepa['subgoal_cost_initial']:.4f}.)*

## 4. 2026 US & European Frontier Architectures

| Architecture | Paper Reference | Metric | Measured Result |
|---|---|---|---|
| **TTTLinearLayer** | `arXiv:2601.16175`, `2608.01672` | In-Context KV Recall Loss (Pre -> Post 8 fast-weight steps, frozen slow weights) | {r_f26['ttt_pre_loss']:.4f} -> **{r_f26['ttt_post_loss']:.4f}** |
| **StateSpaceAttention** | `arXiv:2609.39034`, `2611.33625` | Parallel vs. O(1)-Memory Streaming Max Abs Error | **{r_f26['ssa_stream_max_diff']:.2e}** |
| **MaskedDiscreteDiffusionLM + $S^3$** | `arXiv:2604.06260`, `2607.13431` | Verifier Accuracy (Greedy vs. **Stratified Search $S^3$**) | {r_f26['dlm_greedy_score']*100:.1f}% vs. **{r_f26['dlm_s3_score']*100:.1f}%** |

*(Runtime: {r_f26['elapsed_s']:.2f}s.)*
"""
    out_path = Path(__file__).resolve().parent.parent / "RESULTS.md"
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path}")
    print(md)


if __name__ == "__main__":
    main()
