"""Unit tests for Proposal #2: offline PushT & PointMaze trajectory replay loader."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from jepa_frontier.data import (
    POINTMASS_ACTION_DIM,
    POINTMASS_OBS_CHANNELS,
    POINTMASS_STATE_DIM,
    TrajectoryReplayDataset,
    generate_pointmaze_shard,
    generate_pointmaze_trajectories,
    generate_pusht_shard,
    generate_pusht_trajectories,
    load_replay_dataset,
    load_trajectories,
)
from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.hjepa import HJEPA, train_hjepa


def test_pusht_and_pointmaze_generators_match_pointmass_schema() -> None:
    """Synthetic generators match MultiTimescalePointMassEnv shapes and are deterministic."""
    env_ref = MultiTimescalePointMassEnv().collect_trajectories(num_episodes=4, horizon=8, seed=0, render=True)

    pt1 = generate_pusht_trajectories(num_episodes=4, horizon=8, image_size=16, seed=7)
    pt2 = generate_pusht_trajectories(num_episodes=4, horizon=8, image_size=16, seed=7)
    pm1 = generate_pointmaze_trajectories(num_episodes=4, horizon=8, image_size=16, seed=11)
    pm2 = generate_pointmaze_trajectories(num_episodes=4, horizon=8, image_size=16, seed=11)

    for data in (pt1, pm1):
        assert data["obs"].shape == env_ref["obs"].shape
        assert data["actions"].shape == env_ref["actions"].shape
        assert data["states"].shape == env_ref["states"].shape
        assert data["obs"].dtype == torch.float32
        assert data["actions"].dtype == torch.float32
        assert data["states"].dtype == torch.float32
        assert float(data["obs"].min().item()) >= 0.0
        assert float(data["obs"].max().item()) <= 1.0
        assert torch.isfinite(data["states"]).all()

    assert torch.allclose(pt1["obs"], pt2["obs"])
    assert torch.allclose(pt1["states"], pt2["states"])
    assert torch.allclose(pm1["obs"], pm2["obs"])
    assert torch.allclose(pm1["states"], pm2["states"])


@pytest.mark.parametrize("dataset", ["pusht", "pointmaze"])
@pytest.mark.parametrize("layout", ["episodic", "flat"])
def test_npz_shard_roundtrip_and_transition_boundaries(
    tmp_path: Path, dataset: str, layout: str
) -> None:
    """Load .npz shards in both episodic and flat layouts without crossing episode boundaries."""
    shard = tmp_path / f"{dataset}_{layout}.npz"
    gen_fn = generate_pusht_shard if dataset == "pusht" else generate_pointmaze_shard
    num_ep, horizon = 5, 6
    gen_fn(shard, num_episodes=num_ep, horizon=horizon, image_size=16, seed=13, layout=layout)

    ds = load_replay_dataset(shard, dataset=dataset)  # type: ignore[arg-type]
    assert isinstance(ds, TrajectoryReplayDataset)
    assert ds.schema.dataset == dataset
    assert ds.schema.source_format == "npz"
    assert ds.schema.num_episodes == num_ep
    assert ds.schema.num_transitions == num_ep * horizon
    assert ds.schema.obs_shape == (POINTMASS_OBS_CHANNELS, 16, 16)
    assert ds.schema.action_dim == POINTMASS_ACTION_DIM
    assert ds.schema.state_dim == POINTMASS_STATE_DIM
    assert len(ds) == num_ep * horizon

    obs, action, next_obs, state = ds[0]
    assert obs.shape == (2, 16, 16)
    assert next_obs.shape == (2, 16, 16)
    assert action.shape == (2,)
    assert state.shape == (6,)

    # Ensure every transition belongs strictly within a single episode.
    meta = ds.transition_meta
    for ep_idx, t_idx in meta:
        assert 0 <= ep_idx < num_ep
        assert 0 <= t_idx < horizon

    # Verify next_obs matches the following step within the same episode.
    assert torch.allclose(ds[0][2], ds[1][0])

    # DataLoader compatibility check.
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    b_obs, b_act, b_next, b_st = next(iter(loader))
    assert b_obs.shape == (8, 2, 16, 16)
    assert b_act.shape == (8, 2)
    assert b_next.shape == (8, 2, 16, 16)
    assert b_st.shape == (8, 6)

    # Episode tensor export check.
    ep = load_trajectories(shard, dataset=dataset)  # type: ignore[arg-type]
    assert ep["obs"].shape == (num_ep, horizon + 1, 2, 16, 16)
    assert ep["actions"].shape == (num_ep, horizon, 2)
    assert ep["states"].shape == (num_ep, horizon + 1, 6)


def test_flat_pusht_angle_conversion_and_rgb_resize(tmp_path: Path) -> None:
    """5D PushT state converts to 6D (cos, sin) and HWC RGB uint8 resizes to 2ch CHW float32."""
    shard = tmp_path / "pusht_rgb.npz"
    rng = np.random.default_rng(0)
    angles = np.linspace(-math.pi, math.pi, 10, dtype=np.float32)
    raw_state = np.stack(
        [
            rng.uniform(-0.5, 0.5, size=10).astype(np.float32),
            rng.uniform(-0.5, 0.5, size=10).astype(np.float32),
            rng.uniform(-0.5, 0.5, size=10).astype(np.float32),
            rng.uniform(-0.5, 0.5, size=10).astype(np.float32),
            angles,
        ],
        axis=-1,
    )
    img_hwc = rng.integers(0, 256, size=(10, 24, 24, 3), dtype=np.uint8)
    actions = rng.uniform(-1.0, 1.0, size=(10, 2)).astype(np.float32)
    episode_ends = np.array([5, 10], dtype=np.int64)
    np.savez(shard, img=img_hwc, action=actions, state=raw_state, episode_ends=episode_ends)

    ds = load_replay_dataset(shard, dataset="pusht", image_size=16, in_channels=2)
    # 2 episodes of 5 frames -> 4 transitions each = 8 transitions total (no boundary crossing).
    assert len(ds) == 8
    obs, act, next_obs, st = ds[0]
    assert obs.shape == (2, 16, 16)
    assert next_obs.shape == (2, 16, 16)
    assert act.shape == (2,)
    assert st.shape == (6,)
    assert torch.isclose(st[4], torch.tensor(math.cos(float(angles[0]))), atol=1e-5)
    assert torch.isclose(st[5], torch.tensor(math.sin(float(angles[0]))), atol=1e-5)
    # Transition 3 -> 4 is the last transition of episode 0; transition 4 starts episode 1 (idx 5).
    assert torch.isclose(ds[4][3][4], torch.tensor(math.cos(float(angles[5]))), atol=1e-5)


def test_lazy_hdf5_and_zarr_missing_dependency_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing optional h5py/zarr packages raise clear ImportError with install guidance."""
    h5_path = tmp_path / "dummy.h5"
    h5_path.write_bytes(b"placeholder")
    zarr_path = tmp_path / "dummy.zarr"
    zarr_path.mkdir()

    real_import = builtins.__import__

    def block_optional(name: str, *args, **kwargs):
        if name in ("h5py", "zarr"):
            raise ImportError(f"blocked optional dep {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_optional)

    with pytest.raises(ImportError, match="h5py"):
        load_replay_dataset(h5_path, dataset="pointmaze")
    with pytest.raises(ImportError, match="zarr"):
        load_replay_dataset(zarr_path, dataset="pusht")


def test_lazy_hdf5_and_zarr_adapters_with_stub_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise HDF5 and Zarr hierarchical group flattening using lightweight stubs."""
    num_ep, horizon = 2, 4
    data = generate_pusht_trajectories(num_episodes=num_ep, horizon=horizon, image_size=16, seed=3)
    arrays = {
        "data": {
            "obs": data["obs"].numpy(),
            "action": data["actions"].numpy(),
            "state": data["states"].numpy(),
        }
    }

    class FakeGroup(dict):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def wrap(obj):
        if isinstance(obj, dict):
            return FakeGroup({k: wrap(v) for k, v in obj.items()})
        return obj

    fake_h5py = types.ModuleType("h5py")
    fake_h5py.File = lambda path, mode="r": wrap(arrays)  # type: ignore[attr-defined]
    fake_zarr = types.ModuleType("zarr")
    fake_zarr.open = lambda path, mode="r": wrap(arrays)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "h5py", fake_h5py)
    monkeypatch.setitem(sys.modules, "zarr", fake_zarr)

    h5_path = tmp_path / "pusht.hdf5"
    h5_path.write_bytes(b"stub")
    zarr_path = tmp_path / "pusht.zarr"
    zarr_path.mkdir()

    ds_h5 = load_replay_dataset(h5_path, dataset="pusht")
    ds_zarr = load_replay_dataset(zarr_path, dataset="pusht")
    assert ds_h5.schema.source_format == "hdf5"
    assert ds_zarr.schema.source_format == "zarr"
    assert len(ds_h5) == num_ep * horizon
    assert len(ds_zarr) == num_ep * horizon
    assert torch.allclose(ds_h5[0][0], ds_zarr[0][0])


def test_hjepa_trains_on_loaded_pusht_and_pointmaze_shards(tmp_path: Path) -> None:
    """Pixel HJEPA consumes loaded PushT and PointMaze shards cleanly on 1 CPU thread."""
    torch.set_num_threads(1)
    for ds_name, gen_fn in (
        ("pusht", generate_pusht_shard),
        ("pointmaze", generate_pointmaze_shard),
    ):
        shard = tmp_path / f"{ds_name}.npz"
        gen_fn(shard, num_episodes=8, horizon=8, image_size=16, seed=9, layout="flat")
        ep = load_trajectories(shard, dataset=ds_name)  # type: ignore[arg-type]

        torch.manual_seed(9)
        model = HJEPA(
            obs_mode="pixels",
            in_channels=2,
            image_size=16,
            action_dim=2,
            strides=(1, 4),
            latent_dims=(8, 4),
            hidden_dim=24,
            sigreg_slices=16,
        )
        hist = train_hjepa(model, ep["obs"], ep["actions"], epochs=2, batch_size=8, lr=3e-3, seed=9)
        assert len(hist["loss"]) == 2
        assert all(math.isfinite(x) for x in hist["loss"])
