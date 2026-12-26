# Engineering Proposals

Five next changes ranked by signal per line of code. Each keeps the CPU-only default path (`torch>=2.2`, `numpy>=1.26`) intact.

## 1. Fused Triton/CUDA Kernel for Epps–Pulley Slice Projection *(pending GPU)*

- **Where:** [`src/jepa_frontier/sigreg.py`](src/jepa_frontier/sigreg.py) (`epps_pulley_1d`, `SIGReg`)
- **Problem:** `epps_pulley_1d` materializes the full `(N, M, K)` tensor for `phases`, plus `cos` and `sin` buffers before reducing over `dim=0`. At default `M=256`, `K=17`, and batch size `N=4096`, each FP32 intermediate consumes ~71 MB (and autograd retains activations for backward).
- **Change:** Add an optional tiled Triton kernel that fuses slice projection `x = Z @ A`, `cos(t * x)`/`sin(t * x)` accumulation over `N`, and weighted L2 loss across `K` knots. Keep the eager PyTorch path for CPU and unit-test parity.
- **Done when:** Backward and forward match eager within `1e-5` (FP32) / `1e-3` (BF16), peak memory drops below 10 MB at `(4096, 256, 17)`, and a GPU microbenchmark reports step time vs. eager.

## 2. Optional PushT / PointMaze Replay Loader *(implemented)*

- **Where:** [`src/jepa_frontier/data.py`](src/jepa_frontier/data.py), [`tests/test_data.py`](tests/test_data.py), [`docs/data_loader.md`](docs/data_loader.md) (`RESULTS.md` §7)
- **Status:** Implemented with native `.npz` support, lazy `h5py`/`zarr` adapters, and deterministic synthetic shard generators matching `MultiTimescalePointMassEnv` schema (zero extra hard deps).

## 3. Multi-Seed Variance Bands in Benchmarks and CI *(partial — JSON export & `lapa_tuning` multi-seed done)*

- **Where:** [`benchmarks/run_all.py`](benchmarks/run_all.py), [`RESULTS.md`](RESULTS.md), `.github/workflows/ci.yml`
- **Problem:** Current numbers in `RESULTS.md` for suites 1–6 come from a single seed. `lapa_tuning` (§8) now reports `mean ± std` over `n=3` seeds and `run_all.py --json` emits machine-readable `results.json`.

## 4. LAPA Closed-Loop Pixel Rollout Tuning *(implemented)*

- **Where:** [`src/jepa_frontier/lapa_tuning.py`](src/jepa_frontier/lapa_tuning.py), [`tests/test_lapa_tuning.py`](tests/test_lapa_tuning.py), [`docs/lapa_tuning.md`](docs/lapa_tuning.md) (`RESULTS.md` §8)
- **Status:** Implemented two-stage LAPA training (`freeze`/`slow` backbone + `ScaledLandingModel`) and multi-seed MPC/stride sweep. Under small CPU budgets (`n=3`), `r_L` drops in 3/4 cells vs pixel baseline; landing error improves at `K=4, iters=24` (`0.536 → 0.515`).

## 5. Unified CLI Benchmark Runner *(implemented)*

- **Where:** [`benchmarks/run_all.py`](benchmarks/run_all.py)
- **Status:** Implemented `argparse` flags (`--suite`, `--threads`, `--output`, `--json`, `--dry-run`) covering all 10 suites.
