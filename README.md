# JEPA & 2026 Frontier AI Research Suite

[![CI](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml)

PyTorch reference implementations, **139 passing CPU unit tests**, reproducible benchmarks, and a literature/repo comparison covering the **2025–Dec 22, 2026 JEPA, Beyond-JEPA, and world-model** wave alongside 2026 sequence and reasoning architectures from US and European labs (Brown, NYU, Mila, Meta FAIR / AMI Labs, Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL). Includes an end-to-end `LeWM → LRC/Probe → T2G → D-JEPA` pipeline in [`pipeline.py`](src/jepa_frontier/pipeline.py) and our unified **`OmniFlow-WM`** Beyond-JEPA architecture in [`beyond_jepa/omniflow_wm.py`](src/jepa_frontier/beyond_jepa/omniflow_wm.py).

Dependencies are minimal (`torch>=2.2`, `numpy>=1.26`). Every module trains and passes tests on CPU in seconds.

## Implemented Papers & Modules

### Wave 4 — Beyond-JEPA, Unified `OmniFlow-WM` & Dec 2026 World-Model Composition (Late 2026)

| Module | Paper / Architecture | Core Innovation Over Standard Deterministic JEPA |
|---|---|---|
| [`beyond_jepa/flow_jepa.py`](src/jepa_frontier/beyond_jepa/flow_jepa.py) | **Flow-JEPA** (`arXiv:2608.29029`) | Conditional rectified-flow multi-step trajectory transport + ODE test-time scaling (`N=1→8`, **3.20×** lower MSE; OOD probe $R^2$ `0.541 → 0.845`; OOD CEM `68.8% → 81.3%`) |
| [`beyond_jepa/stochastic_mop_jepa.py`](src/jepa_frontier/beyond_jepa/stochastic_mop_jepa.py) | **S-JEPA** (`arXiv:2611.09302`) & **MoP-JEPA** (`arXiv:2607.05238`) | Variational latent + hard-assigned Relaxed-WTA predictor mixture defeating **The JEPA Paradox** (`arXiv:2607.23531`): cuts midpoint collapse `100.0% → 0.46%` & Chamfer error **14.5×** |
| [`beyond_jepa/semigroup_fork_jepa.py`](src/jepa_frontier/beyond_jepa/semigroup_fork_jepa.py) | **SG-JEPA** (`arXiv:2609.10464`), **Fork-JEPA** (Meta Nov 2026), **C-JEPA** (`arXiv:2602.11389`) | Chapman-Kolmogorov semigroup associativity (`h=8` LRC drift **3.06×** lower), paired counterfactual action contrast (`97.3%` ranking acc), and iterative causal slot masking |
| [`beyond_jepa/omniflow_wm.py`](src/jepa_frontier/beyond_jepa/omniflow_wm.py) | **`OmniFlow-WM` (Original Beyond-JEPA)** | Unifies Rectified-Flow + Semigroup + Fork-Contrast + SIGReg + Risk-Sensitive Epistemic MPPI: beats parameter-matched `DeterministicJEPA` across all 4 axes (**5.9×** multimodal, **14.1×** OOD MSE, **6.0×** `h=8` drift, **100% vs 12.5%** planning, **`0.990`** OOD AUROC) |
| [`beyond_jepa/dec2026_calico_metaplan.py`](src/jepa_frontier/beyond_jepa/dec2026_calico_metaplan.py) | **CALICO** (`arXiv:2612.03945`), **MeTAPlan** (`arXiv:2612.03543`), **Escape Push** (`arXiv:2612.08401`) | Pairwise-calibrated world-model composition cuts overconfidence **`-95.0%`** & failure `47.8% → 4.2%` (`9.76×` lower regret); MeTAPlan counterfactual-safe TTA cuts shifted-physics counterfactual MSE **`-55.4%`** & lifts planning `30% → 50%`; label-free Escape Push exploits intuition potential (`0.713` AUROC) to repair stuck looped reasoning |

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

### 2026 US & European Frontier Sequence / Reasoning Architectures

| Module | Papers | Key Mechanism |
|---|---|---|
| [`frontier_2026/ttt_memory.py`](src/jepa_frontier/frontier_2026/ttt_memory.py) | **TTT-Discover** (`arXiv:2601.16175`, Stanford) & **Context Distillation TTT** (`arXiv:2608.01672`) | Analytical fast-weight inner-loop gradient updates for test-time in-context memory adaptation |
| [`frontier_2026/state_space_attn.py`](src/jepa_frontier/frontier_2026/state_space_attn.py) | **Switching Linear Attention** (`arXiv:2609.39034`) & **State Space Attention** (`arXiv:2611.33625`) | Context-dependent retention recurrence blended with local windowed softmax attention (parallel and $O(1)$-memory streaming parity) |
| [`frontier_2026/discrete_diffusion.py`](src/jepa_frontier/frontier_2026/discrete_diffusion.py) | **Discrete Diffusion Unified** (`arXiv:2607.13431`) & **Stratified Scaling Search ($S^3$)** (`arXiv:2604.06260`) | Absorbing `[MASK]` discrete diffusion LM + confidence unmasking + verifier-guided stratified test-time search |

## Docs, Examples & Benchmarks

- [`docs/BEYOND_JEPA_INNOVATION_2026.md`](docs/BEYOND_JEPA_INNOVATION_2026.md) — Technical write-up of the 4 failure modes of deterministic JEPA, Wave 4 implementations, and the unified `OmniFlow-WM` ablation suite.
- [`examples/quickstart.py`](examples/quickstart.py) — Minimal runnable walkthrough of core modules.
- [`RESULTS.md`](RESULTS.md) — Measured CPU benchmark output across all 7 suites (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).
- [`PROPOSALS.md`](PROPOSALS.md) — Five concrete engineering follow-ups (kernels, real replay data, multi-seed variance, LAPA tuning, CLI runner).
- [`docs/PAPER_AND_REPO_COMPARISON_2026.md`](docs/PAPER_AND_REPO_COMPARISON_2026.md) — Matrix of **17 JEPA papers (2023–Dec 2026)**, **12 official/ecosystem GitHub repos**, anti-collapse taxonomy, and decision flowchart.
- [`docs/RESEARCH_SURVEY_2026.md`](docs/RESEARCH_SURVEY_2026.md) — Literature survey and core math.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python examples/quickstart.py
PYTHONPATH=src python -m benchmarks.run_all
PYTHONPATH=src python -m benchmarks.run_beyond_jepa
```
