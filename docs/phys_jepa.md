# Phys-JEPA: Physics-Informed JEPA with Latent Hamiltonian Conservation

## Overview

[`phys_jepa.py`](../src/jepa_frontier/phys_jepa.py) explores a physics-informed
JEPA world model on conservative 1-DOF Hamiltonian systems (harmonic oscillator
and nonlinear pendulum, from noisy state and noisy 2-channel pixel frames).
It reuses `SIGReg` and `effective_rank` directly from
[`sigreg.py`](../src/jepa_frontier/sigreg.py) without duplicating them.

This is an honest **CPU synthetic research experiment** (`OMP_NUM_THREADS=1`,
`torch.set_num_threads(1)`). No ground-truth energy labels are used during
training.

## Formulation

Given trajectory windows `obs_window` of shape `(B, K + 1, obs_dim)`:

1. Encode observations `z_t = encoder(o_t)` into `latent_dim = 12`.
2. Roll out autoregressively from `z_0` with a residual MLP predictor:
   `z_hat_{t+1} = z_hat_t + f_theta(z_hat_t)`.
3. Evaluate a learned scalar energy network `H_hat(z)`.
4. Optimize:

```text
L = L_pred
  + sigreg_weight      * SIGReg(z)
  + hamiltonian_weight * 0.5 * (mean_k (H_hat(z_hat_{t+k}) - H_hat(z_t))^2
                              + mean_k (H_hat(z_{t+k})     - H_hat(z_t))^2)
  + energy_var_weight  * relu(energy_min_std - std(H_hat(z_t)))^2
```

The variance-floor hinge prevents the trivial solution `H_hat(z) = const`, which
would zero out the energy-conservation penalty without learning a physical
invariant.

## Simulators and Observations

Trajectories are integrated with a symplectic leapfrog (Stormer-Verlet) scheme
so true Hamiltonian energy `H(q, p)` is conserved along clean trajectories up to
bounded `O(dt^2)` oscillation:

- `harmonic_oscillator`: `H(q, p) = 0.5 * (p^2 + omega^2 * q^2)`.
- `pendulum`: `H(theta, omega) = 0.5 * omega^2 + (g/l) * (1 - cos(theta))`,
  with initial energies strictly below the separatrix `2 * (g/l)`.
- `obs_mode="state"`: noisy 2D `(q, p)` observations (`obs_noise = 0.05`).
- `obs_mode="pixel"`: noisy flattened 2-channel `10x10` Gaussian blob frames
  encoding position and momentum (`obs_noise = 0.03`).

## Measured Results (CPU Synthetic Benchmark)

Command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from jepa_frontier.phys_jepa import run_benchmark; print(run_benchmark())"
```

### System: harmonic_oscillator (state)

| Variant | Phys E-Drift | Lat H-Drift | Rollout State RMSE | Eff Rank | State R2 | Energy R2 | \|corr(H_hat,H)\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| unconstrained_jepa | 0.598 | 0.453 | 1.024 | 4.11 | 0.655 | 0.918 | 0.603 |
| sigreg_jepa | 0.336 | 0.774 | 0.332 | 4.98 | 0.989 | 0.910 | 0.630 |
| phys_jepa | 0.346 | 0.128 | 0.454 | 4.96 | 0.995 | 0.875 | 0.880 |

### System: pendulum (state)

| Variant | Phys E-Drift | Lat H-Drift | Rollout State RMSE | Eff Rank | State R2 | Energy R2 | \|corr(H_hat,H)\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| unconstrained_jepa | 0.478 | inf | 0.755 | 5.25 | 0.922 | 0.947 | 0.000 |
| sigreg_jepa | 0.222 | 0.950 | 0.327 | 4.77 | 0.992 | 0.931 | 0.226 |
| phys_jepa | 0.244 | 0.099 | 0.220 | 4.78 | 0.993 | 0.926 | 0.951 |

### System: pendulum (pixel)

| Variant | Phys E-Drift | Lat H-Drift | Rollout State RMSE | Eff Rank | State R2 | Energy R2 | \|corr(H_hat,H)\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| unconstrained_jepa | 0.634 | inf | 0.914 | 6.49 | 0.250 | 0.892 | 0.000 |
| sigreg_jepa | 0.276 | 0.778 | 0.337 | 7.63 | 0.978 | 0.946 | 0.485 |
| phys_jepa | 0.249 | 0.103 | 0.343 | 7.52 | 0.977 | 0.953 | 0.959 |

## Key Takeaways

1. **Unsupervised energy discovery:** Without any energy labels, `phys_jepa`
   reduces normalized latent Hamiltonian drift by **6x-9.6x** relative to
   `sigreg_jepa` (`0.774 -> 0.128`, `0.950 -> 0.099`, `0.778 -> 0.103`) and
   discovers a scalar quantity strongly correlated with true physical energy
   (`|corr(H_hat, H)| = 0.880`, `0.951`, and `0.959`).
2. **Preventing representation collapse:** `unconstrained_jepa` collapses on
   pixel pendulum (`State R2 = 0.250`, `Rollout State RMSE = 0.914`) and
   collapses `H_hat` to constant (`Lat H-Drift = inf`) on both pendulum
   benchmarks. Both `SIGReg`-regularized models maintain high state probe R^2
   (`0.977-0.995`).
3. **Honest trade-offs:** Physical energy drift (`Phys E-Drift`) and decoded
   rollout RMSE reflect both conservation and single-seed predictor accuracy at
   `2x` the training horizon (`rollout_steps = 10`, `horizon = 5`): on nonlinear
   pendulum (state), `phys_jepa` lowers rollout RMSE from `0.327` to `0.220`; on
   harmonic oscillator (state) with `32` SIGReg slices, `phys_jepa` had higher
   rollout RMSE (`0.454` vs `0.332`) despite lower latent H-drift and higher
   state probe R^2 (`0.995` vs `0.989`). A symplectic latent predictor or longer
   training horizon is a natural next step if strict physical energy
   preservation is desired.
