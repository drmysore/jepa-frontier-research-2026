# Two-Stage LAPA Closed-Loop Pixel Rollout Tuning (Proposal #4)

Module: [`src/jepa_frontier/lapa_tuning.py`](../src/jepa_frontier/lapa_tuning.py)  
Tests: [`tests/test_lapa_tuning.py`](../tests/test_lapa_tuning.py)

## Overview

`lapa_tuning.py` wraps [`HJEPA`](../src/jepa_frontier/hjepa.py) and [`LAPAWrapper`](../src/jepa_frontier/lapa.py) without modifying either file, adding:

1. **`ScaledLandingModel(LandingModel)`:** Exposes an explicit residual multiplier `s` in `Phi(z_start, z_commanded) = z_commanded + s * delta(z_start, z_commanded)` (fixed or learnable) with separate AdamW parameter groups for residual MLP weights (`residual_lr`) and the scale parameter (`scale_lr`).
2. **`TwoStageLAPA`:**
   - **Stage 1 (`stage1_pretrain`):** Trains the pixel `HJEPA` backbone end-to-end via `train_hjepa`.
   - **Stage 2 (`stage2_tune`):** Supports `backbone_mode="freeze"` (all `HJEPA` weights frozen bit-for-bit, `backbone_max_delta == 0.0`) and `backbone_mode="slow"` (separate `backbone_lr` group with optional auxiliary `HJEPA` predictive loss).
   - **Closed-loop practice (`collect_and_tune`):** Runs a closed-loop pixel rollout, optionally adapts `hjepa.predictors[0]` with multi-step rollout consistency, then fits `ScaledLandingModel`.
3. **Dynamics-shift calibration:** `make_shifted_env(...)` and `evaluate_shift_calibration(...)` compare `mean_landing_error`, `mean_dynamics_error`, `mean_planned_miss`, `r_H`, and `r_L` between nominal and shifted `WorldConfig` environments.
4. **Multi-seed sweep (`sweep_mpc_vs_stride`):** Sweeps `(coarse_stride, mpc_iters)` across multiple seeds, reporting `mean ± std` for matched pixel-mode un-tuned baseline vs. two-stage tuned runs alongside the single-seed Wave 2 `RESULTS.md` reference (`0.862`, `r_H=0.17`, `r_L=0.83`).

## Key APIs

- `ScaledLandingModel(latent_dim, hidden_dim=64, init_scale=1e-5, residual_scale=1.0, learnable_scale=False)`
- `TwoStageLAPAConfig(...)`
- `TwoStageLAPA(config=None, hjepa=None, landing_model=None)`
- `make_shifted_env(base_config=None, *, dt_scale=0.55, damping_override=0.40, max_action_scale=0.60, fast_noise_scale=1.8)`
- `evaluate_shift_calibration(tuner, env_nominal, env_shifted, start_states, goal_states, *, seed=0)`
- `sweep_mpc_vs_stride(strides=(2, 4), mpc_iters=(10, 25), seeds=(0, 1, 2), ...)`
- `run_benchmark() -> str`

## Synthetic CPU Benchmark Output

Generated via `PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from jepa_frontier.lapa_tuning import run_benchmark; print(run_benchmark())"`:

### Proposal #4: Two-Stage LAPA Closed-Loop Pixel Rollout Tuning (CPU Synthetic Run)

Environment: CPU-only, 1 thread (`torch.set_num_threads(1)`), synthetic `MultiTimescalePointMassEnv` `16x16` 2-channel pixels.
Reference single-seed Wave 2 `RESULTS.md` baseline (state-mode): landing err `0.862`, `r_H=0.17`, `r_L=0.83`.
Below reports matched multi-seed (`n=3`) **pixel-mode** un-tuned baseline vs. two-stage tuned (`freeze` backbone + `ScaledLandingModel` + multi-step Level-1 consistency):

| Stride K | MPC Iters | Baseline Err | Tuned Err | Baseline `r_H` | Tuned `r_H` | Baseline `r_L` | Tuned `r_L` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 0.373 ± 0.289 | 0.490 ± 0.297 | 0.083 ± 0.144 | 0.292 ± 0.072 | 0.458 ± 0.402 | 0.417 ± 0.382 |
| 2 | 24 | 0.328 ± 0.228 | 0.514 ± 0.367 | 0.042 ± 0.072 | 0.208 ± 0.191 | 0.375 ± 0.331 | 0.333 ± 0.289 |
| 4 | 8 | 0.442 ± 0.294 | 0.570 ± 0.401 | 0.167 ± 0.191 | 0.292 ± 0.315 | 0.458 ± 0.402 | 0.333 ± 0.191 |
| 4 | 24 | 0.536 ± 0.328 | 0.515 ± 0.359 | 0.292 ± 0.144 | 0.333 ± 0.260 | 0.375 ± 0.331 | 0.417 ± 0.072 |

### Injected Dynamics-Shift Calibration (CPU Synthetic Run)

| Regime | Landing Err | Dynamics Err | Planned Miss | `r_H` | `r_L` |
|---|---:|---:|---:|---:|---:|
| Nominal | 0.973 | 0.614 | 0.593 | 0.50 | 0.50 |
| Shifted (`dt*0.5`, `damping=0.35`) | 0.642 | 0.255 | 0.576 | 1.00 | 0.00 |

Runtime: 53.42s (synthetic CPU-only, 1 thread).

## Candid Findings

- Compared against the single-seed Wave 2 `RESULTS.md` state-mode reference (`0.862`, `r_L=0.83`), this synthetic pixel-mode sweep measures lower landing error (`0.328–0.570`) and lower `r_L` (`0.333–0.458`).
- Against its own matched `n=3` pixel-mode baseline under this very small CPU budget (`stage1_episodes=20`, `fit_steps=60`, `8` pooled practice segments per seed), Stage-2 tuning lowers mean `r_L` in 3/4 cells (`0.458 -> 0.417`, `0.375 -> 0.333`, `0.458 -> 0.333`) but **increases** mean landing error in 3/4 cells (`K=2, iters=8/24`; `K=4, iters=8`) with wide `±0.23–0.40` variance. Only `K=4, iters=24` lowers mean landing error (`0.536 -> 0.515`). This indicates overfitting of the residual `Phi` when fit on only 8 practice segments; larger practice pools, stronger regularization, or smaller `residual_scale` / `residual_lr` should be swept on longer runs before claiming consistent landing-error gains.
- In the single-seed injected shift check (`dt*0.5`, `damping=0.35`, `max_action*0.55`), smaller agent displacement lowered latent step variance and shifted attribution sharply (`r_H: 0.50 -> 1.00`, `r_L: 0.50 -> 0.00`) while `dynamics_error` fell from `0.614` to `0.255`. Real calibration checks should test both damping/step-size reductions and sign/gain perturbations across multiple seeds.
