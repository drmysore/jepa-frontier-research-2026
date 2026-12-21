# JEPA & 2026 Frontier AI Research Suite

Self-contained, mathematically faithful PyTorch implementations, unit tests, and CPU-reproducible benchmarks covering the 2025–2026 **Joint-Embedding Predictive Architecture (JEPA) & World Model** wave alongside 2026 frontier architectures from leading US and European research institutions (Brown, NYU, Mila, Meta FAIR / AMI Labs, Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL).

## Implemented Papers & Modules

| Module | Papers & Institutions | Key Mechanism |
|---|---|---|
| [`sigreg.py`](src/jepa_frontier/sigreg.py) | **LeJEPA** (`arXiv:2511.08544`, Balestriero & LeCun, Brown/NYU/Meta) | **SIGReg**: Sketched 1D Epps–Pulley characteristic-function regularizer enforcing isotropic $\mathcal{N}(0, I_D)$ without EMA or stop-grad |
| [`lewm.py`](src/jepa_frontier/lewm.py) | **LeWorldModel (LeWM)** (`arXiv:2603.19312`, Mila/NYU/Brown/AMI Labs) | Stable end-to-end pixel JEPA world model with 2 loss terms (`pred_loss + λ·SIGReg`) + latent CEM planner |
| [`hjepa.py`](src/jepa_frontier/hjepa.py) | **H-JEPA** (`arXiv:2610.06805`, Zhang, Terver, Rabbat, LeCun & Balestriero) | Multi-timescale hierarchical JEPA with per-level latent spaces, macro-actions, and top-down subgoal planning |
| [`t2g_lrc.py`](src/jepa_frontier/t2g_lrc.py) | **T2G-JEPA** (`arXiv:2611.05847`) & **Faithful World Models / LRC** (`arXiv:2610.37588`) | Reward-free margin-ranking temporal distance metric + Latent Rollout Consistency (LRC) equivariance & ridge probes |
| [`frontier_2026/ttt_memory.py`](src/jepa_frontier/frontier_2026/ttt_memory.py) | **TTT-Discover** (`arXiv:2601.16175`, Stanford) & **Context Distillation TTT** (`arXiv:2608.01672`) | Analytical fast-weight inner-loop gradient updates for test-time in-context memory adaptation |
| [`frontier_2026/state_space_attn.py`](src/jepa_frontier/frontier_2026/state_space_attn.py) | **Switching Linear Attention** (`arXiv:2609.39034`) & **State Space Attention** (`arXiv:2611.33625`) | Context-dependent retention recurrence blended with local windowed exact softmax attention (parallel & O(1)-memory streaming parity) |
| [`frontier_2026/discrete_diffusion.py`](src/jepa_frontier/frontier_2026/discrete_diffusion.py) | **Discrete Diffusion Unified** (`arXiv:2607.13431`) & **Stratified Scaling Search ($S^3$)** (`arXiv:2604.06260`) | Absorbing `[MASK]` discrete diffusion LM + confidence unmasking + verifier-guided stratified test-time search |

See [`docs/RESEARCH_SURVEY_2026.md`](docs/RESEARCH_SURVEY_2026.md) for the full 22-paper literature dossier and equations, and [`RESULTS.md`](RESULTS.md) for measured CPU benchmark results.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python -m benchmarks.run_all
```
