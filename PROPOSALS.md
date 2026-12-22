# Engineering Proposals

Five next changes ranked by signal per line of code. Each keeps the CPU-only default path (`torch>=2.2`, `numpy>=1.26`) intact.

## 1. Fused Triton/CUDA Kernel for Epps–Pulley Slice Projection

- **Where:** [`src/jepa_frontier/sigreg.py`](src/jepa_frontier/sigreg.py) (`epps_pulley_1d`, `SIGReg`)
- **Problem:** `epps_pulley_1d` materializes the full `(N, M, K)` tensor for `phases`, plus `cos` and `sin` buffers before reducing over `dim=0`. At default `M=256`, `K=17`, and batch size `N=4096`, each FP32 intermediate consumes ~71 MB (and autograd retains activations for backward).
- **Change:** Add an optional tiled Triton kernel that fuses slice projection `x = Z @ A`, `cos(t * x)`/`sin(t * x)` accumulation over `N`, and weighted L2 loss across `K` knots. Keep the eager PyTorch path for CPU and unit-test parity.
- **Done when:** Backward and forward match eager within `1e-5` (FP32) / `1e-3` (BF16), peak memory drops below 10 MB at `(4096, 256, 17)`, and a GPU microbenchmark reports step time vs. eager.

## 2. Optional PushT / PointMaze Replay Loader

- **Where:** New `src/jepa_frontier/data.py`; optional flag in [`benchmarks/run_all.py`](benchmarks/run_all.py)
- **Problem:** All six suites train and evaluate on [`MultiTimescalePointMassEnv`](src/jepa_frontier/env.py) (`16x16` synthetic 2-channel frames). That keeps CI fast, but misses contact mechanics, occlusion, and multi-object dynamics.
- **Change:** Add lazy-imported adapters for offline PushT and PointMaze trajectories (HDF5 or Zarr) returning `(obs, action, next_obs, state)` tensors matching the existing environment schema. Keep synthetic data as the default so core install requires zero extra packages.
- **Done when:** `lewm` and `hjepa` benchmarks run against a local PushT/PointMaze shard via `--dataset pusht|pointmaze`, and core `pytest` passes without optional dependencies installed.

## 3. Multi-Seed Variance Bands in Benchmarks and CI

- **Where:** [`benchmarks/run_all.py`](benchmarks/run_all.py), [`RESULTS.md`](RESULTS.md), `.github/workflows/ci.yml`
- **Problem:** Current numbers in `RESULTS.md` come from a single seed. Small CPU runs show visible variance—for instance, `LRC-JEPA` reports `z -> pos` $R^2 = 0.332$ and `z -> nuisance` $R^2 = -1.297$, and the `T2G` temporal metric scores `87.8%` vs. `94.5%` Euclidean L2. Single runs hide whether a delta is signal or noise.
- **Change:** Run each suite across `--seeds` (default 5 for full benchmark runs), write `mean ± std` into `RESULTS.md`, and emit machine-readable `results.json`. Add a lightweight CI assertion that flags regressions outside tolerance on core invariants (effective rank, state-probe $R^2$, streaming parity).
- **Done when:** `RESULTS.md` reports error bars over 5 seeds per suite and CI compares current JSON metrics against checked-in bounds.

## 4. LAPA Closed-Loop Pixel Rollout Tuning

- **Where:** [`src/jepa_frontier/lapa.py`](src/jepa_frontier/lapa.py) (`LandingModel`, `LAPAWrapper`, `attribute_segment_failure`)
- **Problem:** In the Wave 2 benchmark (`RESULTS.md`), closed-loop round landing error sits at `0.862` with attribution `r_H = 0.17` / `r_L = 0.83`. Most of the error comes from low-level MPC competence rather than high-level dynamics, and `LandingModel` is only tested on a short synthetic loop.
- **Change:** Add a two-stage training schedule (pretrain `HJEPA` backbone, then freeze or slow-update it while fitting residual `Phi(z_start, z_commanded)`), expose residual output scaling separately from backbone LR, and sweep MPC iterations vs. macro-stride on pixel rollouts.
- **Done when:** Multi-seed Wave 2 runs lower mean landing error and `r_L` reproducibly relative to the `0.862` / `0.83` baseline while keeping `r_H` calibrated under injected dynamics shifts.

## 5. Unified CLI Benchmark Runner

- **Where:** [`benchmarks/run_all.py`](benchmarks/run_all.py), [`pyproject.toml`](pyproject.toml)
- **Problem:** `main()` always runs all six suites back-to-back (~58s on 1 CPU thread) and overwrites `RESULTS.md`. Iterating on one module requires editing `run_all.py` or calling internal functions from Python.
- **Change:** Add `argparse` flags: `--suite` (comma-separated subset of `lejepa,lewm,hjepa,frontier,wave2,wave3`), `--seeds`, `--steps-scale`, `--threads`, `--output`, `--json`, and `--dry-run`. Wire a `[project.scripts]` entry point so it runs cleanly after `pip install -e .`.
- **Done when:** Developers can run a single suite without touching `RESULTS.md` and reproduce the full table with one CLI command.
