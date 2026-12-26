# Offline PushT & PointMaze Replay Loader (Proposal #2)

Module: [`src/jepa_frontier/data.py`](../src/jepa_frontier/data.py)  
Tests: [`tests/test_data.py`](../tests/test_data.py)

## Overview

`data.py` adds offline trajectory replay loading for **PushT** and **PointMaze** trajectories while keeping the core repository zero-extra-dependency (`torch>=2.2`, `numpy>=1.26` only).

- **Native format:** `.npz` (via `numpy.load(..., allow_pickle=False)`).
- **Optional lazy-imported adapters:**
  - `.h5` / `.hdf5` -> lazy `import h5py` (raises actionable `ImportError` when absent).
  - `.zarr` -> lazy `import zarr` (raises actionable `ImportError` when absent).
- **Schema parity:** Returns `(obs, action, next_obs, state)` tuples from `TrajectoryReplayDataset` and `{"obs", "actions", "states"}` episode dictionaries from `load_trajectories(...)` matching [`MultiTimescalePointMassEnv`](../src/jepa_frontier/env.py):
  - `obs`, `next_obs`: `float32` `(C, H, W)` in `[0, 1]` (default `C=2`; auto-converts HWC `uint8` RGB frames and bilinearly resizes if `image_size` is set).
  - `action`: `float32` `(A,)` (default `A=2`).
  - `state`: `float32` `(6,)` when `match_pointmass_schema=True`:
    - **PushT:** converts 5D `[agent_x, agent_y, block_x, block_y, theta]` to 6D `[agent_x, agent_y, block_x, block_y, cos(theta), sin(theta)]`.
    - **PointMaze:** pads 4D `[x, y, vx, vy]` with goal `[goal_x, goal_y]` (or zeros if absent).
- **Episode boundary safety:** Flat buffers segmented by `episode_ends` (Diffusion Policy PushT convention) or `terminals`/`timeouts`/`dones` (D4RL/Minari PointMaze convention) are split into episodes before transition indexing, guaranteeing `(obs, action, next_obs, state)` never crosses episode boundaries.

## Key APIs

- `load_replay_dataset(path, dataset="pusht", *, image_size=None, in_channels=2, match_pointmass_schema=True, target_state_dim=None) -> TrajectoryReplayDataset`
- `load_trajectories(path, dataset="pusht", *, horizon=None, image_size=None, in_channels=2, match_pointmass_schema=True) -> dict[str, torch.Tensor]`
- `generate_pusht_trajectories(...)`, `generate_pointmaze_trajectories(...)`
- `generate_pusht_shard(output_path, ..., layout="episodic"|"flat")`
- `generate_pointmaze_shard(output_path, ..., layout="episodic"|"flat")`
- `run_benchmark() -> str`

## Usage Example

```python
from jepa_frontier.data import generate_pusht_shard, load_replay_dataset, load_trajectories

shard = generate_pusht_shard("/tmp/pusht_flat.npz", num_episodes=16, horizon=12, layout="flat")
replay = load_replay_dataset(shard, dataset="pusht")
obs, action, next_obs, state = replay[0]

episodes = load_trajectories(shard, dataset="pusht")
# {"obs": (16, 13, 2, 16, 16), "actions": (16, 12, 2), "states": (16, 13, 6)}
```

## Synthetic CPU Benchmark Output

Generated via `PYTHONPATH=src OMP_NUM_THREADS=1 python -c "from jepa_frontier.data import run_benchmark; print(run_benchmark())"`:

### Proposal #2: Offline PushT & PointMaze Replay Loader (CPU Synthetic Run)

Environment: CPU-only, 1 thread (`torch.set_num_threads(1)`), zero optional dependencies (`h5py`/`zarr` lazy-imported only).
Note: Shards below are deterministic **synthetic** PushT-like and PointMaze-like `.npz` files, not external benchmark datasets.

| Dataset | Layout | Episodes x Horizon | Transitions | Shard Size (KB) | Load Time (ms) | HJEPA L1 Loss (Start -> End) | Rank L1 / L2 |
|---|---|---|---:|---:|---:|---:|---:|
| `pusht` | `episodic` | 16 x 12 | 192 | 361.7 | 22.41 | 1.1054 -> 0.7453 | 3.11 / 2.30 |
| `pusht` | `flat` | 16 x 12 | 192 | 21.8 | 7.31 | 0.9214 -> 0.7622 | 4.85 / 2.33 |
| `pointmaze` | `episodic` | 16 x 12 | 192 | 220.0 | 16.22 | 0.9689 -> 0.8162 | 3.71 / 2.74 |
| `pointmaze` | `flat` | 16 x 12 | 192 | 18.2 | 7.32 | 0.9489 -> 0.7581 | 4.51 / 2.69 |

### Adapter Status

- `.npz`: native (NumPy, zero extra dependencies).
- `.h5` / `.hdf5`: lazy-imported via `h5py` (raises actionable `ImportError` if absent).
- `.zarr`: lazy-imported via `zarr` (raises actionable `ImportError` if absent).
