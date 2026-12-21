# Frontier AI Architectures Survey (2025–2026)

A technical synthesis of four converging 2025–2026 architectural lines implemented in `jepa-frontier-research-2026`: **JEPA World Models**, **Fast-Weight Test-Time Training (TTT)**, **Switching Linear & State Space Attention**, and **Masked Discrete Diffusion Language Models with Test-Time Scaling**.

Every citation in this survey corresponds to a verified, publicly archived arXiv paper.

---

## 1. Taxonomy & Verified Paper Registry

| Pillar | Paper & arXiv ID | Date | Lead Institutions | Core Innovation |
|---|---|---|---|---|
| **JEPA World Models** | **V-JEPA 2** — Assran et al., [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985) | Jun 2025 | Meta FAIR | 1M-hour self-supervised video JEPA + action-conditioned `V-JEPA 2-AC` for zero-shot robotic planning |
| **JEPA World Models** | **TD-JEPA** — Bagatella et al., [`arXiv:2510.00739`](https://arxiv.org/abs/2510.00739) | Oct 2025 | ETH Zurich, Meta FAIR | Temporal-difference latent prediction recovering multi-step successor features for zero-shot RL |
| **JEPA World Models** | **LeJEPA** — Balestriero & LeCun, [`arXiv:2511.08544`](https://arxiv.org/abs/2511.08544) | Nov 2025 | Brown University, NYU | Proves isotropic Gaussian is optimal embedding law; introduces $O(NMK)$ `SIGReg` Epps–Pulley test, removing EMA & stop-gradient |
| **JEPA World Models** | **VL-JEPA** — Chen et al., [`arXiv:2512.10942`](https://arxiv.org/abs/2512.10942) | Dec 2025 (rev. Feb 2026) | Meta FAIR, HKUST | Predicts continuous text embeddings rather than autoregressive tokens; 50% fewer trainable params & $2.85\times$ selective decoding reduction |
| **JEPA World Models** | **V-JEPA 2.1** — Mur-Labadia et al., [`arXiv:2603.14482`](https://arxiv.org/abs/2603.14482) | Mar 2026 (rev. Jun 2026) | Meta FAIR | Dense visible+masked predictive loss & deep multi-layer self-supervision (+20 pts robot grasping) |
| **JEPA World Models** | **LeWorldModel (LeWM)** — Maes, Le Lidec, Scieur, LeCun, Balestriero, [`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312) | Mar 2026 (rev. Jun 2026) | Mila, NYU, Samsung, Brown University | End-to-end pixel-to-latent world model (~15M params) trained with only next-embedding prediction + `SIGReg`; up to $48\times$ faster planning |
| **JEPA World Models** | **LRC-JEPA** — Huang, Chu, Liang, Zhao, [`arXiv:2609.34375`](https://arxiv.org/abs/2609.34375) | Sep 2026 | — | Disentangles compact controllable dynamics $\mathbf{z}$ from learned-query residual context $\mathbf{u}$ (+9 pp over LeWM) |
| **JEPA World Models** | **H-JEPA** — Zhang, Terver, Rabbat, LeCun, Balestriero, [`arXiv:2610.06805`](https://arxiv.org/abs/2610.06805) | Oct 2026 (rev. Nov 2026) | AMI Labs, NYU, Inria Paris, Brown University | End-to-end hierarchical JEPAs predicting at coarser strides in distinct latent spaces (Visual AntMaze 18% $\to$ 73%) |
| **JEPA World Models** | **Latent Rollout Consistency (LRC)** — Gonzalez Laiz & Schneider, [`arXiv:2610.37588`](https://arxiv.org/abs/2610.37588) | Oct 2026 (rev. Nov 2026) | — | Equivariance diagnostic measuring faithfulness of action-conditioned latent world-model rollouts |
| **JEPA World Models** | **Time-to-Goal (T2G)** — Yu & Ye, [`arXiv:2611.05847`](https://arxiv.org/abs/2611.05847) | Nov 2026 | UESTC | Lightweight temporal metric trained with margin ranking on offline latent triples (flat LeWM 32.7% $\to$ 63.0%) |
| **Fast-Weight TTT** | **TTT Layers** — Sun et al., [`arXiv:2407.04620`](https://arxiv.org/abs/2407.04620) | Jul 2024 (rev. Aug 2025) | Stanford, UCSD, UC Berkeley, Meta | Expressive RNN hidden state as a self-supervised model (`TTT-Linear`, `TTT-MLP`) updated by test-time gradient descent |
| **Fast-Weight TTT** | **TTT-E2E** — Tandon, Dalal, ..., Sun, [`arXiv:2512.23675`](https://arxiv.org/abs/2512.23675) | Dec 2025 | Stanford, UCSD, NVIDIA | End-to-end meta-learned next-token continual learning at test time; constant latency ($2.7\times$ faster than full attention at 128K) |
| **Fast-Weight TTT** | **TTT-Discover** — Yuksekgonul, Koceja, ..., Guestrin, Sun, [`arXiv:2601.16175`](https://arxiv.org/abs/2601.16175) | Jan 2026 (rev. Feb 2026) | Stanford, UCSD, NVIDIA | Test-time RL with entropic max-seeking objective + PUCT archive reuse for scientific discovery (math, GPU kernels, biology) |
| **Fast-Weight TTT** | **Context Distillation TTT (TTCD / IP-TTCD)** — Wang, Dang, Zhu, Wen, Fu, Chai, Lee, [`arXiv:2608.01672`](https://arxiv.org/abs/2608.01672) | Aug 2026 | Princeton, UCSC, CMU | Supervises short-window student fast weights via long-window teacher hidden-state discrepancy |
| **State Space Attention** | **Gated DeltaNet** — Yang, Kautz, Hatamizadeh, [`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464) | Dec 2024 (rev. Mar 2025) | MIT CSAIL, NVIDIA | Combines data-dependent decay gating with delta-rule memory erasure + chunkwise parallel WY scan |
| **State Space Attention** | **Switching Linear Attention (SwiLA)** — Lee, Gonzalez, Zucchet, Buchanan, Fox, Linderman, [`arXiv:2609.39034`](https://arxiv.org/abs/2609.39034) | Sep 2026 (COLM 2026) | Stanford University | Online EM mixture of linear regressors with fixed recurrent state and dynamic per-dimension switching |
| **State Space Attention** | **State Space Attention (SSA)** — Çakar & Pehlevan, [`arXiv:2611.33625`](https://arxiv.org/abs/2611.33625) | Nov 2026 | Harvard University | Context-dependent learned memory retention over a bounded state read by standard attention |
| **Discrete Diffusion** | **Fisher-Rao Optimal Cosine Schedule** — Zhang & Syed, [`arXiv:2508.04884`](https://arxiv.org/abs/2508.04884) | Aug 2025 (rev. Oct 2025) | University of Oxford | Proves $\alpha_t = \cos^2(\frac{\pi}{2} t)$ is the exact Fisher–Rao geodesic schedule for masked discrete diffusion |
| **Discrete Diffusion** | **Loopholing Discrete Diffusion (LDDM)** — Jo, Yoon, Deschenaux, Gulcehre, Ahn, [`arXiv:2510.19304`](https://arxiv.org/abs/2510.19304) | Oct 2025 (rev. May 2026, ICLR 2026) | KAIST, EPFL | Deterministic latent bypass across sampling steps overcoming one-hot collapse ("sampling wall") |
| **Discrete Diffusion** | **$S^3$: Stratified Scaling Search** — Bilal, Mohsin, ..., Fox, Hougen, [`arXiv:2604.06260`](https://arxiv.org/abs/2604.06260) | Apr 2026 | Univ. of Oklahoma, Stanford | Verifier-guided stratified resampling over intermediate denoising trajectories to approximate a reward-tilted target |
| **Discrete Diffusion** | **Unified Discrete Diffusion Framework** — Yuan, Li, ..., Song, Yu, Liu, [`arXiv:2607.13431`](https://arxiv.org/abs/2607.13431) | Jul 2026 (rev. Aug 2026) | McGill, Mila, Univ. of Cambridge, UC Berkeley, UIC | Unifies transition-matrix, absorbing-state masking, and score/ratio DDMs via discrete state-space construction |
| **Discrete Diffusion** | **Ambient Discrete Diffusion (RefineMix)** — Kleutgens, Tec, Battiloro, Dominici, Daras, [`arXiv:2610.12340`](https://arxiv.org/abs/2610.12340) | Oct 2026 (NeurIPS 2026 W.) | MIT, Harvard | Exploits disjoint supports at low masking noise to leverage OOD data without sampler bias |

---

## 2. Core Mathematical Formulations

### 2.1 JEPA World Models & Heuristic-Free Collapse Prevention
In **LeJEPA** (`arXiv:2511.08544`) and **LeWorldModel** (`arXiv:2603.19312`), an encoder $E_\theta$ and action-conditioned latent predictor $P_\phi$ are trained end-to-end without EMA target networks, stop-gradients, or pixel decoders by pairing latent prediction with **Sketched Isotropic Gaussian Regularization (`SIGReg`)**:

$$\mathcal{L}_{\text{LeWM}}(\theta, \phi) = (1 - \lambda)\,\mathbb{E}\!\left[\|P_\phi(z_t, a_t) - z_{t+1}\|_2^2\right] + \lambda\,\frac{1}{M}\sum_{m=1}^{M} T_{\text{EP}}\!\left(Z \mathbf{u}_m\right)$$

where $\mathbf{u}_m \sim \text{Unif}(\mathbb{S}^{D-1})$ are random unit projections and $T_{\text{EP}}$ is the 1D Epps–Pulley characteristic-function distance to $\mathcal{N}(0, 1)$:

$$T_{\text{EP}}(x) = N \int_{-t_{\max}}^{t_{\max}} \left|\hat{\phi}_N(t) - e^{-t^2/2}\right|^2 e^{-t^2/2}\,dt, \qquad \hat{\phi}_N(t) = \frac{1}{N}\sum_{n=1}^{N} e^{i t x_n}$$

**H-JEPA** (`arXiv:2610.06805`) stacks encoders $E^{(\ell)}$ and predictors $P^{(\ell)}$ across timescales $s_1 < s_2 < \dots < s_L$ with `SIGReg` at every level so upper levels discard fast, unpredictable nuisances and propose abstract subgoals. **T2G** (`arXiv:2611.05847`) complements flat JEPA planners by training a lightweight temporal metric $d_\psi(z_a, z_b)$ via margin ranking on trajectory triples $(z_t, z_{t+k}, z_{t+k+\Delta})$:

$$\mathcal{L}_{\text{T2G}}(\psi) = \mathbb{E}\!\left[\max\!\left(0,\; m + d_\psi(z_t, z_{t+k}) - d_\psi(z_t, z_{t+k+\Delta})\right)\right]$$

---

### 2.2 Fast-Weight Test-Time Training (`ttt_memory.py`)
In **`TTTLinearLayer`** (`arXiv:2407.04620`, `arXiv:2512.23675`, `arXiv:2601.16175`), each head maintains an adaptive fast-weight matrix $W_t \in \mathbb{R}^{d_h \times d_h}$ initialized from a meta-learned slow parameter $W_0$. Given a chunk of normalized keys $K_c \in \mathbb{R}^{C \times d_h}$ and values $V_c \in \mathbb{R}^{C \times d_h}$, the inner self-supervised reconstruction objective and its exact analytical gradient are:

$$\mathcal{L}_{\text{ssl}}(W; K_c, V_c) = \frac{1}{2C}\sum_{i=1}^{C} \|W k_i - v_i\|_2^2, \qquad \nabla_W \mathcal{L}_{\text{ssl}} = \frac{1}{C}(K_c W^\top - V_c)^\top K_c$$

The gated inner-loop update and readout are:

$$W_{t+1} = \gamma_t\,W_t - \eta_t\,\nabla_W \mathcal{L}_{\text{ssl}}(W_t; K_c, V_c), \qquad o_t = W_{t+1} q_t$$

with data-dependent gates $\eta_t = \eta_{\max}\,\sigma(W_\eta x_t)$ and $\gamma_t = \sigma(W_\gamma x_t)$. Because the update is analytically differentiated, outer-loop gradients backpropagate smoothly through time into $W_0$ and all projection weights.

In **`ContextDistillationTTT`** (`arXiv:2608.01672`), the fast-weight target is replaced by the residual discrepancy between a long-window teacher hidden state $h^{\text{teacher}}_t$ and a short-window student hidden state $h^{\text{student}}_t$:

$$\delta_t = \operatorname{sg}(h^{\text{teacher}}_t) - h^{\text{student}}_t, \qquad \mathcal{L}_{\text{cd}}(W) = \frac{1}{2C}\sum_{i=1}^{C} \|W k_i - \delta_i\|_2^2$$

aligning fast-weight memory allocation directly with long-range information that local attention cannot observe.

---

### 2.3 Switching Linear / State Space Attention (`state_space_attn.py`)
Drawing on **Gated DeltaNet** (`arXiv:2412.06464`), **Switching Linear Attention** (`arXiv:2609.39034`), and **State Space Attention** (`arXiv:2611.33625`), `StateSpaceAttention` combines:

1. **Context-Dependent Retention State-Space Recurrence** ($O(d_h^2)$ constant memory per head):
   $$\alpha_t = \sigma(W_\alpha x_t) \in (0, 1), \qquad S_t = \alpha_t S_{t-1} + \hat{k}_t v_t^\top, \qquad y^{\text{ssm}}_t = \operatorname{LayerNorm}\!\left(\hat{q}_t^\top S_t\right)$$
2. **Exact Chunkwise State-Space Duality (SSD)**: For a chunk $c$ of length $C$ with cumulative log-retention $L_i = \sum_{m=0}^{i} \log \alpha_m$:
   $$y^{\text{ssm}}_i = e^{L_i}(\hat{q}_i^\top S_{\text{prev}}) + \sum_{j=0}^{i} e^{L_i - L_j}(\hat{q}_i^\top \hat{k}_j)\,v_j$$
   which is algebraically identical to token-by-token streaming `step()` while admitting parallel matrix multiplications during training.
3. **Local Windowed Softmax + Switching Gate**:
   $$y^{\text{loc}}_t = \sum_{j=\max(0, t-W+1)}^{t} \operatorname{softmax}_j\!\left(\frac{q_t^\top k_j}{\sqrt{d_h}}\right) v_j, \qquad g_t = \sigma(W_g x_t) \in [0, 1]$$
   $$y_t = g_t\,y^{\text{loc}}_t + (1 - g_t)\,y^{\text{ssm}}_t$$

---

### 2.4 Masked Discrete Diffusion & Stratified Test-Time Search (`discrete_diffusion.py`)
In the unified discrete diffusion framework (`arXiv:2607.13431`), an absorbing-state `[MASK]` forward kernel corrupts clean tokens $x_0$ at time $t \in [0, 1]$:

$$q(x_t \mid x_0) = \prod_{i=1}^{L} \Big[(1 - \gamma(t))\,\delta(x_{t,i}, x_{0,i}) + \gamma(t)\,\delta(x_{t,i}, \text{[MASK]})\Big]$$

Under the **Fisher–Rao-optimal cosine schedule** (`arXiv:2508.04884`), the survival probability is $\alpha(t) = \cos^2(\frac{\pi}{2} t)$, yielding $\gamma(t) = \sin^2(\frac{\pi}{2} t)$ and continuous-time negative ELBO:

$$\mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0, 1),\, x_t \sim q(\cdot \mid x_0)}\!\left[\frac{\gamma'(t)}{\gamma(t)} \sum_{i : x_{t,i} = \text{[MASK]}} -\log p_\theta(x_{0,i} \mid x_t, t)\right]$$

At inference time, **`stratified_test_time_search`** ($S^3$, `arXiv:2604.06260`) partitions $M \times P$ denoising trajectories across $M$ stratified temperature/exploration branches $\{\tau_1, \dots, \tau_M\}$. At each denoising step $s$, every particle proposes a clean completion $\hat{x}_0^{(m,p)}$ scored by a verifier $R(\hat{x}_0)$, and particles within each stratum are resampled from the reward-tilted distribution:

$$p^{(m)}_p \propto \exp\!\left(\beta\, R(\hat{x}_0^{(m,p)})\right)$$

with elitist preservation of each stratum's best candidate, concentrating inference compute on high-reward paths without collapsing trajectory diversity across strata.

---

## 3. Cross-Architecture Comparison

| Dimension | JEPA World Models (`LeJEPA` / `LeWM` / `H-JEPA`) | Fast-Weight TTT (`TTTLinear` / `TTCD`) | State Space Attention (`SwiLA` / `SSA`) | Masked Discrete Diffusion (`MDLM` + `$S^3$`) |
|---|---|---|---|---|
| **Core State / Inductive Bias** | Abstract continuous latent $z_t \in \mathbb{R}^D$ regularized to $\mathcal{N}(0, I_D)$ | Adaptive fast-weight matrix $W_t \in \mathbb{R}^{d_h \times d_h}$ trained online via SGD | Constant-size recurrent matrix $S_t$ + bounded local KV window $W$ | Bidirectional token sequence $x_t \in (\mathcal{V} \cup \{\text{[MASK]}\})^L$ |
| **Training Objective** | Latent prediction + `SIGReg` (no pixel reconstruction, no EMA) | Outer meta-learning over inner self-supervised / distillation SGD | Standard next-token CE over chunked SSD + windowed softmax | Exact masked cross-entropy continuous-time ELBO |
| **Inference Memory** | $O(D)$ per horizon step | $O(H d_h^2)$ constant in sequence length | $O(H d_h^2 + H W d_h)$ constant in sequence length | $O(L^2)$ bidirectional attention over fixed canvas $L$ |
| **Inference Compute** | Fast latent rollout + CEM / gradient planning (up to $48\times$ faster than pixel WMs) | $O(T)$ linear in context length; online adaptation without modifying slow weights | $O(T)$ linear in context length with exact chunked/streaming duality | $O(S \cdot L^2)$ with $S \ll L$ parallel unmasking steps; scales via `$S^3$` |
| **Primary Strength** | Long-horizon physical prediction, nuisance abstraction, reward-free planning | Online adaptation to novel in-context associations & continual discovery | Long-range retention paired with sharp local associative recall | Global bidirectional refinement, infilling, verifier-guided path search |
| **Key Open Challenge** | Latent temporal geometry (`T2G`, `LRC`) & language grounding (`VL-JEPA`) | Single-pass optimization of nonlinear fast weights (`DeltaTTT`, `TTCD`) | Expressivity vs. memory budget on dense retrieval (`RULER`) | Sampling wall (`Loopholing`) & inter-trajectory coverage under test-time search |

---

## 4. Mapping to Repository Modules

- **JEPA Core (`SIGReg` / `LeJEPA`)**: `src/jepa_frontier/sigreg.py`
- **Fast-Weight TTT (`TTTLinearLayer`, `ContextDistillationTTT`)**: `src/jepa_frontier/frontier_2026/ttt_memory.py`
- **State Space Attention (`StateSpaceAttention`)**: `src/jepa_frontier/frontier_2026/state_space_attn.py`
- **Masked Discrete Diffusion & $S^3$ (`MaskedDiscreteDiffusionLM`, `stratified_test_time_search`)**: `src/jepa_frontier/frontier_2026/discrete_diffusion.py`
- **Verification Suite**: `tests/test_frontier_2026.py`
