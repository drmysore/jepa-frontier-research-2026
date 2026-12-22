# JEPA & 2026 Frontier AI Research Suite

[![CI](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/jepa-frontier-research-2026/actions/workflows/ci.yml)

Self-contained, mathematically faithful PyTorch implementations, **81 passing CPU unit tests**, reproducible benchmarks, and a comparative paper + repository dossier covering the **2025–Dec 2026 Joint-Embedding Predictive Architecture (JEPA) & World Model** wave alongside 2026 frontier architectures from leading US and European research institutions (Brown, NYU, Mila, Meta FAIR / AMI Labs, Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL).

## Implemented Papers & Modules

### Waves 1–3 — JEPA & Latent World Models (12 Papers)

| Wave | Module | Paper & Lineage | Key Mechanism |
|---|---|---|---|
| W1 | [`sigreg.py`](src/jepa_frontier/sigreg.py) | **LeJEPA** (`arXiv:2511.08544`, Balestriero & LeCun) | **SIGReg**: Sketched 1D Epps–Pulley characteristic-function regularizer enforcing isotropic $\mathcal{N}(0, I_D)$ without EMA or stop-grad |
| W2 | [`vl_jepa.py`](src/jepa_frontier/vl_jepa.py) | **VL-JEPA** (`arXiv:2512.10942`, Meta FAIR) | Predicts continuous target text embeddings via bidirectional InfoNCE + **embedding-guided selective streaming decoding** |
| W1 | [`lewm.py`](src/jepa_frontier/lewm.py) | **LeWorldModel (LeWM)** (`arXiv:2603.19312`, Mila/NYU/Brown/AMI Labs) | Stable end-to-end pixel JEPA world model with 2 loss terms (`pred_loss + λ·SIGReg`) + latent CEM planner |
| W2 | [`var_jepa.py`](src/jepa_frontier/var_jepa.py) | **Var-JEPA** (`arXiv:2603.20111`) | Probabilistic variational formulation of JEPA under a single unified ELBO with calibrated predictive latent uncertainty and zero ad-hoc regularizers |
| W3 | [`mjepa.py`](src/jepa_frontier/mjepa.py) | **MJEPA** (`arXiv:2606.25225`) | Single unified audio-visual encoder trained with within-modal + cross-modal latent prediction enabling positive transfer across A, V, and A-V |
| W3 | [`levjepa.py`](src/jepa_frontier/levjepa.py) | **LeVJEPA** (`arXiv:2608.27395`, `MLO-lab/LeVJEPA`) | Single-encoder collapse-free video JEPA with up to 95% uniform random token dropping and strict block-causal cross-frame attention |
| W3 | [`d_jepa.py`](src/jepa_frontier/d_jepa.py) | **D-JEPA** (`arXiv:2609.24749`) | Permutation-equivariant Set-Transformer operator with bounded `ε·tanh` correction closing the decision-local prediction gap (Proposition 2) |
| W2 | [`lrc_jepa.py`](src/jepa_frontier/lrc_jepa.py) | **LRC-JEPA** (`arXiv:2609.34375`) | Functional routing splitting SIGReg dynamic latent $z_t$ from learned-query residual context $u_t$ via cross-attention residual reconstruction |
| W3 | [`lambda_jepa.py`](src/jepa_frontier/lambda_jepa.py) | **$\lambda$-JEPA** (`arXiv:2609.35288`) | **SACReg** (`λ_mean‖μ‖² + λ_cov Tr(C) − γ logdet(C + εI)`) on view-centered backbone & projected features preventing backbone collapse |
| W1 | [`hjepa.py`](src/jepa_frontier/hjepa.py) | **H-JEPA** (`arXiv:2610.06805`, Zhang, Terver, Rabbat, LeCun & Balestriero) | Multi-timescale hierarchical JEPA with per-level latent spaces, macro-actions, and top-down subgoal planning |
| W1 | [`t2g_lrc.py`](src/jepa_frontier/t2g_lrc.py) | **T2G-JEPA** (`arXiv:2611.05847`) & **Faithful WM / LRC** (`arXiv:2610.37588`) | Reward-free margin-ranking temporal distance metric + Latent Rollout Consistency (LRC) equivariance & ridge probes |
| W2 | [`lapa.py`](src/jepa_frontier/lapa.py) | **LAPA: Plan Where You Land** (`arXiv:2612.04158`, Dec 2026) | Closed-loop adaptation for H-JEPA: landing model $\Phi(z_k, c_k)$ decoupling commanding from predicting + competence vs. dynamics failure attribution |

### 2026 US & European Frontier Sequence / Reasoning Architectures

| Module | Papers | Key Mechanism |
|---|---|---|
| [`frontier_2026/ttt_memory.py`](src/jepa_frontier/frontier_2026/ttt_memory.py) | **TTT-Discover** (`arXiv:2601.16175`, Stanford) & **Context Distillation TTT** (`arXiv:2608.01672`) | Analytical fast-weight inner-loop gradient updates for test-time in-context memory adaptation |
| [`frontier_2026/state_space_attn.py`](src/jepa_frontier/frontier_2026/state_space_attn.py) | **Switching Linear Attention** (`arXiv:2609.39034`) & **State Space Attention** (`arXiv:2611.33625`) | Context-dependent retention recurrence blended with local windowed exact softmax attention (parallel & $O(1)$-memory streaming parity) |
| [`frontier_2026/discrete_diffusion.py`](src/jepa_frontier/frontier_2026/discrete_diffusion.py) | **Discrete Diffusion Unified** (`arXiv:2607.13431`) & **Stratified Scaling Search ($S^3$)** (`arXiv:2604.06260`) | Absorbing `[MASK]` discrete diffusion LM + confidence unmasking + verifier-guided stratified test-time search |

## Documentation & Benchmarks

- [`docs/PAPER_AND_REPO_COMPARISON_2026.md`](docs/PAPER_AND_REPO_COMPARISON_2026.md) — Comparative matrix of **17 JEPA papers (2023–Dec 2026)**, **12 official/ecosystem GitHub repositories**, anti-collapse taxonomy & decision flowchart, and cross-paradigm comparison.
- [`docs/RESEARCH_SURVEY_2026.md`](docs/RESEARCH_SURVEY_2026.md) — Literature survey & core mathematical formulations.
- [`RESULTS.md`](RESULTS.md) — Measured CPU-only reproducible benchmark results across all 6 suites.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python -m benchmarks.run_all
```
