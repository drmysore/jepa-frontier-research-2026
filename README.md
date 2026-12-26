# JEPA & 2026 Frontier AI Research Suite

[![CI](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml)

PyTorch reference implementations, **106 passing CPU unit tests**, reproducible benchmarks (`10` suites in `RESULTS.md` with CLI runner), and a literature/repo comparison covering the **2025–Dec 2026 JEPA and world-model** wave alongside 2026 sequence and reasoning architectures from US and European labs (Brown, NYU, Mila, Meta FAIR / AMI Labs, Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL). Includes an end-to-end `LeWM → LRC/Probe → T2G → D-JEPA` pipeline in [`pipeline.py`](src/jepa_frontier/pipeline.py).

Dependencies are minimal (`torch>=2.2`, `numpy>=1.26`). Every module trains and passes tests on CPU in seconds.

## Implemented Papers & Modules

### Waves 1–3 — JEPA & Latent World Models (12 Papers)

| Wave | Module | Paper & Lineage | Key Mechanism |
|---|---|---|---|
| W1 | [`sigreg.py`](src/jepa_frontier/sigreg.py) | **LeJEPA** (`arXiv:2511.08544`, Balestriero & LeCun) | **SIGReg**: Sketched 1D Epps–Pulley characteristic-function regularizer enforcing isotropic $\mathcal{N}(0, I_D)$ without EMA or stop-grad |
| W2 | [`vl_jepa.py`](src/jepa_frontier/vl_jepa.py) | **VL-JEPA** (`arXiv:2512.10942`, Meta FAIR) | Continuous target text-embedding prediction via bidirectional InfoNCE + **embedding-guided selective streaming decoding** |
| W1 | [`lewm.py`](src/jepa_frontier/lewm.py) | **LeWorldModel (LeWM)** (`arXiv:2603.19312`, Mila/NYU/Brown/AMI Labs) | End-to-end pixel JEPA world model with two loss terms (`pred_loss + λ·SIGReg`) + latent CEM planner |
| W2 | [`var_jepa.py`](src/jepa_frontier/var_jepa.py) | **Var-JEPA** (`arXiv:2603.20111`) | Variational JEPA under a single ELBO with calibrated predictive latent uncertainty and no ad-hoc regularizers |
| W3 | [`mjepa.py`](src/jepa_frontier/mjepa.py) | **MJEPA** (`arXiv:2606.25225`) | Single audio-visual encoder with within-modal + cross-modal latent prediction for transfer across A, V, and A-V |
| W3 | [`levjepa.py`](src/jepa_frontier/levjepa.py) | **LeVJEPA** (`arXiv:2608.27395`, `MLO-lab/LeVJEPA`) | Single-encoder video JEPA with up to 95% uniform random token dropping and block-causal cross-frame attention |
| W3 | [`d_jepa.py`](src/jepa_frontier/d_jepa.py) | **D-JEPA** (`arXiv:2609.24749`) | Permutation-equivariant Set-Transformer operator with bounded `ε·tanh` correction closing the decision-local prediction gap (Proposition 2) |
| W2 | [`lrc_jepa.py`](src/jepa_frontier/lrc_jepa.py) | **LRC-JEPA** (`arXiv:2609.34375`) | Splits SIGReg dynamic latent $z_t$ from learned-query residual context $u_t$ via cross-attention residual reconstruction |
| W3 | [`lambda_jepa.py`](src/jepa_frontier/lambda_jepa.py) | **$\lambda$-JEPA** (`arXiv:2609.35288`) | **SACReg** (`λ_mean‖μ‖² + λ_cov Tr(C) − γ logdet(C + εI)`) on view-centered backbone and projected features |
| W1 | [`hjepa.py`](src/jepa_frontier/hjepa.py) | **H-JEPA** (`arXiv:2610.06805`, Zhang, Terver, Rabbat, LeCun & Balestriero) | Multi-timescale hierarchical JEPA with per-level latent spaces, macro-actions, and top-down subgoal planning |
| W1 | [`t2g_lrc.py`](src/jepa_frontier/t2g_lrc.py) | **T2G-JEPA** (`arXiv:2611.05847`) & **Faithful WM / LRC** (`arXiv:2610.37588`) | Reward-free margin-ranking temporal distance metric + Latent Rollout Consistency (LRC) equivariance and ridge probes |
| W2 | [`lapa.py`](src/jepa_frontier/lapa.py) | **LAPA: Plan Where You Land** (`arXiv:2612.04158`, Dec 2026) | Closed-loop adaptation for H-JEPA: landing model $\Phi(z_k, c_k)$ separates commanding from predicting, with competence vs. dynamics failure attribution |

### Wave 4 — Replay Loaders, Closed-Loop Tuning & Domain-Specific JEPAs

| Module | Scope | Key Mechanism & CPU Synthetic Result (`RESULTS.md`) |
|---|---|---|
| [`data.py`](src/jepa_frontier/data.py) | Offline PushT / PointMaze replay loader (Proposal #2) | Native `.npz` + lazy `h5py`/`zarr` adapters matching `MultiTimescalePointMassEnv` schema; synthetic shards train `HJEPA` cleanly |
| [`lapa_tuning.py`](src/jepa_frontier/lapa_tuning.py) | Two-stage LAPA pixel rollout tuning (Proposal #4) | Frozen backbone + `ScaledLandingModel` + multi-seed MPC/stride sweep; lowers `r_L` in 3/4 cells vs pixel baseline (high small-budget variance documented) |
| [`phys_jepa.py`](src/jepa_frontier/phys_jepa.py) | Physics-informed Hamiltonian JEPA | `SIGReg` + unsupervised latent energy conservation `\|Ĥ(z_{t+k}) - Ĥ(z_t)\|²`; pixel pendulum `\|corr(Ĥ,H)\|=0.959` vs `0.485` SIGReg-only |
| [`quant_jepa.py`](src/jepa_frontier/quant_jepa.py) | Financial regime-representation JEPA *(synthetic, not advice)* | Regime-switching AUROC `0.808` vs `0.705` raw linear; pure random-walk control `0.490` dir acc / `-0.011` return R² |

### 2026 US & European Frontier Sequence / Reasoning Architectures

| Module | Papers | Key Mechanism |
|---|---|---|
| [`frontier_2026/ttt_memory.py`](src/jepa_frontier/frontier_2026/ttt_memory.py) | **TTT-Discover** (`arXiv:2601.16175`, Stanford) & **Context Distillation TTT** (`arXiv:2608.01672`) | Analytical fast-weight inner-loop gradient updates for test-time in-context memory adaptation |
| [`frontier_2026/state_space_attn.py`](src/jepa_frontier/frontier_2026/state_space_attn.py) | **Switching Linear Attention** (`arXiv:2609.39034`) & **State Space Attention** (`arXiv:2611.33625`) | Context-dependent retention recurrence blended with local windowed softmax attention (parallel and $O(1)$-memory streaming parity) |
| [`frontier_2026/discrete_diffusion.py`](src/jepa_frontier/frontier_2026/discrete_diffusion.py) | **Discrete Diffusion Unified** (`arXiv:2607.13431`) & **Stratified Scaling Search ($S^3$)** (`arXiv:2604.06260`) | Absorbing `[MASK]` discrete diffusion LM + confidence unmasking + verifier-guided stratified test-time search |

## Docs, Examples & Benchmarks

- [`examples/quickstart.py`](examples/quickstart.py) — Minimal runnable walkthrough of core modules.
- [`RESULTS.md`](RESULTS.md) — Measured CPU benchmark output across all 10 suites (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).
- [`PROPOSALS.md`](PROPOSALS.md) — Engineering follow-ups (#2, #4, #5 implemented; #1 pending GPU; #3 partial).
- Research notes: [`data_loader`](docs/data_loader.md) · [`lapa_tuning`](docs/lapa_tuning.md) · [`phys_jepa`](docs/phys_jepa.md) · [`quant_jepa`](docs/quant_jepa.md).
- [`docs/PAPER_AND_REPO_COMPARISON_2026.md`](docs/PAPER_AND_REPO_COMPARISON_2026.md) — Matrix of **17 JEPA papers (2023–Dec 2026)**, **12 official/ecosystem GitHub repos**, anti-collapse taxonomy, and decision flowchart.
- [`docs/RESEARCH_SURVEY_2026.md`](docs/RESEARCH_SURVEY_2026.md) — Literature survey and core math.

## Quickstart

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -v
PYTHONPATH=src OMP_NUM_THREADS=1 python examples/quickstart.py
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all --suite all --json results.json
```
