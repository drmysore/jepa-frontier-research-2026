# Quant-JEPA: Latent Regime Representations for Non-Stationary Return Windows

> **Disclaimer:** Purely synthetic CPU research experiment (`OMP_NUM_THREADS=1`,
> `torch.set_num_threads(1)`). This is **not** financial advice, **not** a trading
> strategy, and makes **no** claim of live market alpha. Real financial markets
> exhibit structural breaks, execution costs, regime shifts, and adversarial
> adaptation absent from this synthetic study.

## Overview

[`quant_jepa.py`](../src/jepa_frontier/quant_jepa.py) studies whether a
self-supervised temporal JEPA encoder paired with `SIGReg` anti-collapse
regularization (reused directly from [`sigreg.py`](../src/jepa_frontier/sigreg.py))
recovers latent market regimes from raw causal return windows without regime
labels during pretraining.

Key design choices:

- **Disjoint temporal target window (`horizon = window_size = 24`):** Prevents
  the trivial overlapping-return shortcut. Because regime persistence
  (`stay_prob = 0.978`) is slower than single-step return noise, predicting the
  embedding of a disjoint future window encourages the latent state `z_t` to
  capture persistent distributional properties (drift, volatility, lag-1
  autocorrelation).
- **Leak-free evaluation protocol:** Chronological 70/30 split with an embargo
  gap of `window_size + 2` steps between train and test windows. Return scaling
  is fitted strictly on the training slice.
- **Four synthetic non-stationary regimes:**
  - `bull`: positive drift (`mu = +0.004`), moderate vol (`sigma = 0.008`), slight momentum (`phi = +0.15`).
  - `bear`: negative drift (`mu = -0.004`), moderate vol (`sigma = 0.008`), slight momentum (`phi = +0.15`).
  - `high_vol`: zero drift (`mu = 0.0`), high vol (`sigma = 0.026`), scaled Student-t (`df = 5`) tails.
  - `mean_revert`: zero drift (`mu = 0.0`), moderate vol (`sigma = 0.011`), negative lag-1 (`phi = -0.60`).
  - Modulated by a slow sinusoidal non-stationary drift and volatility envelope.
- **Honest pure random-walk control:** An i.i.d. Gaussian return series
  (`r_t ~ N(0, 0.012^2)`) confirms that the model produces near-zero
  out-of-sample return R^2 and near-chance (~0.50) directional accuracy when no
  signal exists.

## Architecture and Objective

- Encoder `f_theta: R^24 -> R^16` (2-layer GELU MLP with `LayerNorm`).
- Predictor `g_phi: R^16 -> R^16` (2-layer GELU MLP).
- Loss:

```text
L = MSE(g_phi(z_t), z_{t+h}) + sigreg_weight * 0.5 * (SIGReg(z_t) + SIGReg(z_{t+h}))
```

where `h = window_size = 24` and `SIGReg` is reused directly from
`jepa_frontier.sigreg`.

## Baselines and Metrics

- `persistence`: causal baseline predicting `r_hat_{t+1} = r_t` and
  `vol_hat_{t+1} = sqrt(2/pi) * std(window)` (or `std(window)` for latent
  conditional volatility diagnostic).
- `raw_linear`: ridge / L2-regularized multinomial logistic probes directly on
  the raw causal return window `r_{t-W+1:t}`. Because volatility is quadratic in
  returns, `raw_linear` cannot linearly detect `high_vol`.
- `unconstrained_jepa`: same temporal JEPA architecture with `sigreg_weight = 0.0`.
- `quant_jepa`: temporal JEPA with `sigreg_weight = 0.12`.

Metrics (pure NumPy/PyTorch, no `sklearn` required):
- 4-class regime classification accuracy and macro one-vs-rest AUROC (exact Mann-Whitney U rank sum).
- 1-step forward volatility proxy (`|r_{t+1}|`) out-of-sample R^2 and diagnostic true conditional volatility `sigma_{t+1}` R^2.
- 1-step forward return (`r_{t+1}`) out-of-sample R^2 (relative to train mean) and directional accuracy.
- Shannon effective rank via `jepa_frontier.sigreg.effective_rank`.

## Measured Results (CPU Synthetic Benchmark)

Command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from jepa_frontier.quant_jepa import run_benchmark; print(run_benchmark())"
```

### Dataset: regime_switching (bull/bear/high_vol/mean_revert)

| Method | Regime Acc | Regime AUROC | 1-Step \|r\| R2 | Cond Vol R2 | 1-Step Return R2 | Dir Acc | Eff Rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| persistence | n/a | n/a | 0.104 | 0.460 | -0.939 | 0.534 | n/a |
| raw_linear | 0.445 | 0.705 | -0.021 | -0.049 | -0.022 | 0.554 | 23.66 |
| unconstrained_jepa | 0.288 | 0.596 | 0.006 | 0.020 | -0.009 | 0.499 | 13.63 |
| quant_jepa | 0.539 | 0.808 | 0.019 | 0.082 | -0.009 | 0.575 | 14.37 |

### Dataset: pure_random_walk_control (i.i.d. Gaussian)

| Method | Regime Acc | Regime AUROC | 1-Step \|r\| R2 | Cond Vol R2 | 1-Step Return R2 | Dir Acc | Eff Rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| persistence | n/a | n/a | -0.039 | n/a | -1.061 | 0.494 | n/a |
| raw_linear | n/a | n/a | -0.008 | n/a | -0.013 | 0.478 | 23.78 |
| unconstrained_jepa | n/a | n/a | -0.008 | n/a | -0.000 | 0.500 | 13.49 |
| quant_jepa | n/a | n/a | -0.010 | n/a | -0.011 | 0.490 | 14.91 |

## Key Takeaways

1. **Disjoint-horizon temporal JEPA + SIGReg discovers regime structure without labels:**
   On the synthetic regime-switching series, `quant_jepa` reaches **0.808** macro
   OvR AUROC (vs **0.705** for `raw_linear` and **0.596** for `unconstrained_jepa`)
   and **0.539** 4-class accuracy (vs **0.445** and **0.288**), while improving
   1-step `|r|` and conditional volatility R^2 over `raw_linear`.
2. **Causal rolling volatility persistence remains strong for pure vol forecasting:**
   `persistence` (`std(window)`) achieves **0.460** conditional volatility R^2
   and **0.104** 1-step `|r|` R^2 because window standard deviation is an exact
   quadratic estimator of volatility, whereas `quant_jepa` learns a compact
   general-purpose regime representation from raw returns alone (without being
   given squared returns as an input feature).
3. **Pure random-walk honesty check passes:**
   On i.i.d. Gaussian returns, `quant_jepa` yields **-0.011** return R^2 and
   **0.490** directional accuracy (indistinguishable from chance), confirming no
   spurious leakage or fake alpha.
