"""Offline PushT and PointMaze trajectory replay loader (Proposal #2).

Provides zero-extra-dependency loading for ``.npz`` shards plus lazy-imported
adapters for HDF5 (``h5py``) and Zarr (``zarr``) datasets, returning
``(obs, action, next_obs, state)`` transition tuples and episode dictionaries
matching the ``MultiTimescalePointMassEnv`` schema:
  - ``obs`` / ``next_obs``: float32 ``(C, H, W)`` in ``[0, 1]`` (default ``C=2``)
  - ``action``: float32 ``(A,)`` (default ``A=2`` in ``[-1, 1]``)
  - ``state``: float32 ``(S,)`` (default ``S=6``)
    - PushT: ``[agent_x, agent_y, block_x, block_y, cos(theta), sin(theta)]``
    - PointMaze: ``[x, y, vx, vy, goal_x, goal_y]`` (zero-padded if goals absent)

Also provides deterministic synthetic PushT-like and PointMaze-like physics
and shard generators for fast, zero-dependency CPU testing and benchmarking.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DatasetName = Literal["pusht", "pointmaze"]
ShardLayout = Literal["episodic", "flat"]

DATASET_TYPES: tuple[DatasetName, ...] = ("pusht", "pointmaze")
POINTMASS_OBS_CHANNELS: int = 2
POINTMASS_ACTION_DIM: int = 2
POINTMASS_STATE_DIM: int = 6

# Recognized key aliases across PushT (Zarr/Diffusion Policy), PointMaze (D4RL/Minari),
# and native MultiTimescalePointMassEnv exports.
_OBS_KEYS = ("obs", "img", "image", "images", "observations", "data/img", "data/obs")
_NEXT_OBS_KEYS = ("next_obs", "next_observations", "data/next_obs")
_ACTION_KEYS = ("actions", "action", "data/action", "data/actions")
_STATE_KEYS = ("states", "state", "observation", "data/state", "data/states")
_GOAL_KEYS = ("desired_goal", "goals", "goal", "data/goal")
_EPISODE_END_KEYS = ("episode_ends", "meta/episode_ends")
_TERMINAL_KEYS = ("terminals", "dones", "data/terminals", "data/dones")
_TIMEOUT_KEYS = ("timeouts", "truncations", "data/timeouts")


@dataclass(frozen=True)
class ReplaySchema:
    """Summary schema for a loaded trajectory replay dataset."""

    dataset: DatasetName
    source_format: str
    num_episodes: int
    num_transitions: int
    obs_shape: tuple[int, int, int]
    action_dim: int
    state_dim: int


def _pick_key(mapping: Mapping[str, np.ndarray], keys: tuple[str, ...]) -> np.ndarray | None:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {k: np.asarray(archive[k]) for k in archive.files}


def _collect_hierarchical(node: Any, prefix: str = "") -> dict[str, np.ndarray]:
    """Flatten HDF5/Zarr groups into a ``{path_key: ndarray}`` dictionary."""
    out: dict[str, np.ndarray] = {}
    for key in node.keys():
        item = node[key]
        full_key = f"{prefix}/{key}" if prefix else key
        if hasattr(item, "keys"):
            out.update(_collect_hierarchical(item, prefix=full_key))
        else:
            out[full_key] = np.asarray(item[...])
    return out


def _read_hdf5(path: Path) -> dict[str, np.ndarray]:
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading HDF5 replay shards (.h5/.hdf5) requires optional dependency 'h5py'. "
            "Install it with `pip install h5py` or convert the shard to `.npz`."
        ) from exc

    with h5py.File(path, "r") as handle:
        return _collect_hierarchical(handle)


def _read_zarr(path: Path) -> dict[str, np.ndarray]:
    try:
        import zarr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading Zarr replay shards (.zarr) requires optional dependency 'zarr'. "
            "Install it with `pip install zarr` or convert the shard to `.npz`."
        ) from exc

    store = zarr.open(str(path), mode="r")
    if hasattr(store, "keys"):
        return _collect_hierarchical(store)
    return {"obs": np.asarray(store[...])}


def _load_raw_mapping(path: Path) -> tuple[dict[str, np.ndarray], str]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _read_npz(path), "npz"
    if suffix in (".h5", ".hdf5"):
        return _read_hdf5(path), "hdf5"
    if suffix == ".zarr" or (
        path.is_dir() and ((path / ".zarray").exists() or (path / ".zgroup").exists())
    ):
        return _read_zarr(path), "zarr"
    raise ValueError(
        f"Unsupported replay shard format for {str(path)!r}. "
        "Supported suffixes: '.npz', '.h5', '.hdf5', '.zarr'."
    )


def _to_nchw_float(
    arr: np.ndarray,
    *,
    image_size: int | None = None,
    in_channels: int | None = None,
) -> torch.Tensor:
    """Convert raw image array (N, C, H, W) or (N, H, W, C) to float32 (N, C, H, W) in [0, 1]."""
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D observation array (N, C, H, W) or (N, H, W, C), got shape {arr.shape}")

    x = np.asarray(arr)
    # Heuristic for channels-last HWC arrays (e.g., PushT Zarr RGB uint8 frames).
    if x.shape[-1] in (1, 2, 3, 4) and x.shape[1] not in (1, 2, 3, 4):
        x = np.transpose(x, (0, 3, 1, 2))
    elif x.shape[-1] in (1, 2, 3, 4) and x.shape[1] in (1, 2, 3, 4) and x.shape[1] == x.shape[2]:
        x = np.transpose(x, (0, 3, 1, 2))

    if np.issubdtype(x.dtype, np.integer):
        t = torch.from_numpy(x.astype(np.float32) / 255.0)
    else:
        t = torch.from_numpy(x.astype(np.float32))
        if t.numel() > 0 and float(t.max().item()) > 1.5:
            t = t / 255.0
    t = t.clamp(0.0, 1.0)

    if in_channels is not None and t.shape[1] != in_channels:
        c = t.shape[1]
        if in_channels == 2 and c == 3:
            # Preserve agent/block color separation cleanly in 2 channels.
            ch0 = 0.5 * (t[:, 0:1] + t[:, 1:2])
            ch1 = t[:, 2:3]
            t = torch.cat([ch0, ch1], dim=1)
        elif in_channels == 2 and c == 1:
            t = t.repeat(1, 2, 1, 1)
        elif c > in_channels:
            t = t[:, :in_channels]
        else:
            reps = [t] + [t[:, -1:]] * (in_channels - c)
            t = torch.cat(reps, dim=1)

    if image_size is not None and (t.shape[-2] != image_size or t.shape[-1] != image_size):
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)

    return t.contiguous()


def _normalize_state_tensor(
    state_arr: np.ndarray,
    dataset: DatasetName,
    *,
    goal_arr: np.ndarray | None = None,
    match_pointmass_schema: bool = True,
    target_state_dim: int | None = None,
) -> torch.Tensor:
    """Normalize state vectors to match the repository 6D schema when requested."""
    if state_arr.ndim != 2:
        raise ValueError(f"Expected 2D state array (N, S), got shape {state_arr.shape}")

    s = torch.from_numpy(np.asarray(state_arr, dtype=np.float32))
    dim = s.shape[-1]

    if dataset == "pusht" and dim == 5 and (match_pointmass_schema or target_state_dim == POINTMASS_STATE_DIM):
        # Convert [agent_x, agent_y, block_x, block_y, angle] -> [..., cos(angle), sin(angle)].
        angle = s[:, 4:5]
        s = torch.cat([s[:, :4], torch.cos(angle), torch.sin(angle)], dim=-1)
    elif dataset == "pointmaze" and dim == 4 and (match_pointmass_schema or target_state_dim == POINTMASS_STATE_DIM):
        if goal_arr is not None and goal_arr.ndim == 2 and goal_arr.shape[0] == s.shape[0] and goal_arr.shape[1] >= 2:
            g = torch.from_numpy(np.asarray(goal_arr[:, :2], dtype=np.float32))
        else:
            g = torch.zeros((s.shape[0], 2), dtype=torch.float32)
        s = torch.cat([s, g], dim=-1)

    desired = target_state_dim if target_state_dim is not None else (POINTMASS_STATE_DIM if match_pointmass_schema else None)
    if desired is not None and s.shape[-1] != desired:
        if s.shape[-1] < desired:
            pad = torch.zeros((s.shape[0], desired - s.shape[-1]), dtype=s.dtype)
            s = torch.cat([s, pad], dim=-1)
        else:
            raise ValueError(
                f"State dimension {s.shape[-1]} exceeds target_state_dim={desired}; "
                "pass match_pointmass_schema=False or a larger target_state_dim."
            )
    return s.contiguous()


def _episode_ranges_from_ends(episode_ends: np.ndarray, total_len: int) -> list[tuple[int, int]]:
    ends = np.asarray(episode_ends, dtype=np.int64).reshape(-1)
    if ends.size == 0:
        raise ValueError("episode_ends must be non-empty.")
    if int(ends[-1]) > total_len:
        raise ValueError(f"episode_ends[-1]={int(ends[-1])} exceeds total length {total_len}.")
    ranges: list[tuple[int, int]] = []
    start = 0
    for end in ends:
        end_i = int(end)
        if end_i <= start:
            raise ValueError(f"episode_ends must be strictly increasing, got {ends.tolist()}.")
        ranges.append((start, end_i))
        start = end_i
    return ranges


def _episode_ranges_from_flags(
    terminals: np.ndarray | None,
    timeouts: np.ndarray | None,
    total_len: int,
) -> list[tuple[int, int]]:
    done = np.zeros(total_len, dtype=bool)
    if terminals is not None:
        done |= np.asarray(terminals, dtype=bool).reshape(-1)[:total_len]
    if timeouts is not None:
        done |= np.asarray(timeouts, dtype=bool).reshape(-1)[:total_len]
    end_indices = np.nonzero(done)[0] + 1
    if end_indices.size == 0 or int(end_indices[-1]) < total_len:
        end_indices = np.append(end_indices, total_len)
    return _episode_ranges_from_ends(end_indices, total_len)


def _extract_episodes(
    raw: Mapping[str, np.ndarray],
    dataset: DatasetName,
    *,
    image_size: int | None,
    in_channels: int | None,
    match_pointmass_schema: bool,
    target_state_dim: int | None,
) -> list[dict[str, torch.Tensor]]:
    obs_raw = _pick_key(raw, _OBS_KEYS)
    act_raw = _pick_key(raw, _ACTION_KEYS)
    if obs_raw is None:
        raise KeyError(f"No observation array found. Expected one of {_OBS_KEYS}; got {sorted(raw.keys())}.")
    if act_raw is None:
        raise KeyError(f"No action array found. Expected one of {_ACTION_KEYS}; got {sorted(raw.keys())}.")

    state_raw = _pick_key(raw, _STATE_KEYS)
    goal_raw = _pick_key(raw, _GOAL_KEYS)
    next_obs_raw = _pick_key(raw, _NEXT_OBS_KEYS)

    # Case 1: Pre-batched episodic layout: obs (E, T+1, C, H, W) or (E, T+1, H, W, C).
    if obs_raw.ndim == 5:
        num_ep, t_plus_1 = obs_raw.shape[0], obs_raw.shape[1]
        if act_raw.ndim != 3 or act_raw.shape[0] != num_ep or act_raw.shape[1] != t_plus_1 - 1:
            raise ValueError(
                f"Episodic actions must have shape ({num_ep}, {t_plus_1 - 1}, A), got {act_raw.shape}."
            )
        flat_obs = obs_raw.reshape(num_ep * t_plus_1, *obs_raw.shape[2:])
        obs_t = _to_nchw_float(flat_obs, image_size=image_size, in_channels=in_channels)
        obs_ep = obs_t.reshape(num_ep, t_plus_1, *obs_t.shape[1:])
        act_ep = torch.from_numpy(np.asarray(act_raw, dtype=np.float32)).contiguous()

        if state_raw is not None:
            if state_raw.ndim != 3 or state_raw.shape[:2] != (num_ep, t_plus_1):
                raise ValueError(
                    f"Episodic states must have shape ({num_ep}, {t_plus_1}, S), got {state_raw.shape}."
                )
            flat_goal = (
                goal_raw.reshape(num_ep * t_plus_1, goal_raw.shape[-1])
                if goal_raw is not None and goal_raw.ndim == 3
                else None
            )
            st_t = _normalize_state_tensor(
                state_raw.reshape(num_ep * t_plus_1, state_raw.shape[-1]),
                dataset,
                goal_arr=flat_goal,
                match_pointmass_schema=match_pointmass_schema,
                target_state_dim=target_state_dim,
            )
            st_ep = st_t.reshape(num_ep, t_plus_1, st_t.shape[-1])
        else:
            st_dim = target_state_dim or POINTMASS_STATE_DIM
            st_ep = torch.zeros((num_ep, t_plus_1, st_dim), dtype=torch.float32)

        return [
            {"obs": obs_ep[i], "actions": act_ep[i], "states": st_ep[i]}
            for i in range(num_ep)
        ]

    # Case 2: Flat concatenated buffers (Diffusion Policy Zarr / D4RL HDF5 / flat npz).
    if obs_raw.ndim != 4:
        raise ValueError(f"Expected 4D (flat) or 5D (episodic) observations, got shape {obs_raw.shape}.")
    total_len = obs_raw.shape[0]
    if act_raw.ndim != 2 or act_raw.shape[0] != total_len:
        raise ValueError(f"Flat actions must have shape ({total_len}, A), got {act_raw.shape}.")

    obs_all = _to_nchw_float(obs_raw, image_size=image_size, in_channels=in_channels)
    act_all = torch.from_numpy(np.asarray(act_raw, dtype=np.float32)).contiguous()
    if state_raw is not None:
        if state_raw.ndim != 2 or state_raw.shape[0] != total_len:
            raise ValueError(f"Flat states must have shape ({total_len}, S), got {state_raw.shape}.")
        st_all = _normalize_state_tensor(
            state_raw,
            dataset,
            goal_arr=goal_raw,
            match_pointmass_schema=match_pointmass_schema,
            target_state_dim=target_state_dim,
        )
    else:
        st_dim = target_state_dim or POINTMASS_STATE_DIM
        st_all = torch.zeros((total_len, st_dim), dtype=torch.float32)

    ep_ends = _pick_key(raw, _EPISODE_END_KEYS)
    terminals = _pick_key(raw, _TERMINAL_KEYS)
    timeouts = _pick_key(raw, _TIMEOUT_KEYS)

    if ep_ends is not None:
        ranges = _episode_ranges_from_ends(ep_ends, total_len)
    elif terminals is not None or timeouts is not None:
        ranges = _episode_ranges_from_flags(terminals, timeouts, total_len)
    else:
        ranges = [(0, total_len)]

    next_obs_all = (
        _to_nchw_float(next_obs_raw, image_size=image_size, in_channels=in_channels)
        if next_obs_raw is not None
        else None
    )

    episodes: list[dict[str, torch.Tensor]] = []
    for start, end in ranges:
        length = end - start
        if next_obs_all is not None:
            # Explicit (o_t, a_t, o_{t+1}) pairs: append terminal next_obs to form length+1 observations.
            ep_obs = torch.cat([obs_all[start:end], next_obs_all[end - 1 : end]], dim=0)
            ep_act = act_all[start:end]
            ep_st = torch.cat([st_all[start:end], st_all[end - 1 : end]], dim=0)
        else:
            if length < 2:
                continue
            # Within-episode transitions only: obs[start:end] has T+1 frames and T actions.
            ep_obs = obs_all[start:end]
            ep_act = act_all[start : end - 1]
            ep_st = st_all[start:end]
        episodes.append({"obs": ep_obs, "actions": ep_act, "states": ep_st})

    if not episodes:
        raise ValueError("No valid episodes with at least one transition could be extracted from shard.")
    return episodes


class TrajectoryReplayDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Offline trajectory replay dataset returning ``(obs, action, next_obs, state)`` tuples.

    Transitions are strictly indexed within each episode so batches never cross
    episode boundaries. Compatible with ``torch.utils.data.DataLoader`` and
    convertible to episode tensors matching ``MultiTimescalePointMassEnv``.
    """

    def __init__(
        self,
        episodes: list[dict[str, torch.Tensor]],
        *,
        dataset: DatasetName,
        source_format: str,
    ) -> None:
        if not episodes:
            raise ValueError("episodes must be non-empty.")
        self.episodes = episodes
        self.dataset: DatasetName = dataset
        self.source_format = source_format

        self._index: list[tuple[int, int]] = []
        for ep_idx, ep in enumerate(episodes):
            num_steps = ep["actions"].shape[0]
            if ep["obs"].shape[0] != num_steps + 1 or ep["states"].shape[0] != num_steps + 1:
                raise ValueError(
                    f"Episode {ep_idx} length mismatch: obs={ep['obs'].shape[0]}, "
                    f"states={ep['states'].shape[0]}, actions={num_steps}."
                )
            for t in range(num_steps):
                self._index.append((ep_idx, t))

        sample_obs = episodes[0]["obs"][0]
        sample_act = episodes[0]["actions"][0]
        sample_st = episodes[0]["states"][0]
        self.schema = ReplaySchema(
            dataset=dataset,
            source_format=source_format,
            num_episodes=len(episodes),
            num_transitions=len(self._index),
            obs_shape=(int(sample_obs.shape[0]), int(sample_obs.shape[1]), int(sample_obs.shape[2])),
            action_dim=int(sample_act.shape[0]),
            state_dim=int(sample_st.shape[0]),
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_idx, t = self._index[idx]
        ep = self.episodes[ep_idx]
        obs = ep["obs"][t]
        action = ep["actions"][t]
        next_obs = ep["obs"][t + 1]
        state = ep["states"][t]
        return obs, action, next_obs, state

    @property
    def transition_meta(self) -> list[tuple[int, int]]:
        """List of ``(episode_index, step_index)`` pairs corresponding to dataset indices."""
        return list(self._index)

    def as_episodes(self, horizon: int | None = None) -> dict[str, torch.Tensor]:
        """Return batched episode tensors matching ``MultiTimescalePointMassEnv.collect_trajectories``.

        Returns:
            Dict with keys ``obs`` ``(E, T+1, C, H, W)``, ``actions`` ``(E, T, A)``,
            and ``states`` ``(E, T+1, S)``.
        """
        if horizon is None:
            lengths = {ep["actions"].shape[0] for ep in self.episodes}
            if len(lengths) != 1:
                raise ValueError(
                    f"Episodes have mixed horizons {sorted(lengths)}; pass horizon=<int> to slice uniformly."
                )
            target_h = next(iter(lengths))
            selected = self.episodes
        else:
            if horizon < 1:
                raise ValueError(f"horizon must be >= 1, got {horizon}")
            target_h = horizon
            selected = [ep for ep in self.episodes if ep["actions"].shape[0] >= target_h]
            if not selected:
                raise ValueError(f"No episodes have length >= requested horizon={target_h}.")

        return {
            "obs": torch.stack([ep["obs"][: target_h + 1] for ep in selected], dim=0),
            "actions": torch.stack([ep["actions"][:target_h] for ep in selected], dim=0),
            "states": torch.stack([ep["states"][: target_h + 1] for ep in selected], dim=0),
        }


def load_replay_dataset(
    path: str | Path,
    dataset: DatasetName = "pusht",
    *,
    image_size: int | None = None,
    in_channels: int | None = POINTMASS_OBS_CHANNELS,
    match_pointmass_schema: bool = True,
    target_state_dim: int | None = None,
) -> TrajectoryReplayDataset:
    """Load an offline PushT or PointMaze shard (``.npz``, ``.h5``, ``.hdf5``, or ``.zarr``)."""
    if dataset not in DATASET_TYPES:
        raise ValueError(f"Unsupported dataset {dataset!r}. Expected one of {DATASET_TYPES}.")
    shard_path = Path(path)
    if not shard_path.exists():
        raise FileNotFoundError(f"Replay shard not found: {shard_path}")

    raw, source_format = _load_raw_mapping(shard_path)
    episodes = _extract_episodes(
        raw,
        dataset,
        image_size=image_size,
        in_channels=in_channels,
        match_pointmass_schema=match_pointmass_schema,
        target_state_dim=target_state_dim,
    )
    return TrajectoryReplayDataset(episodes, dataset=dataset, source_format=source_format)


def load_trajectories(
    path: str | Path,
    dataset: DatasetName = "pusht",
    *,
    horizon: int | None = None,
    image_size: int | None = None,
    in_channels: int | None = POINTMASS_OBS_CHANNELS,
    match_pointmass_schema: bool = True,
) -> dict[str, torch.Tensor]:
    """Load episode tensors ``{"obs", "actions", "states"}`` matching ``MultiTimescalePointMassEnv``."""
    ds = load_replay_dataset(
        path,
        dataset=dataset,
        image_size=image_size,
        in_channels=in_channels,
        match_pointmass_schema=match_pointmass_schema,
    )
    return ds.as_episodes(horizon=horizon)


def _render_pusht_frames(states: torch.Tensor, image_size: int) -> torch.Tensor:
    """Render PushT-like 2-channel frames: ch0 = T-block, ch1 = agent disk."""
    orig_shape = states.shape[:-1]
    flat = states.reshape(-1, 6)
    coords = torch.linspace(-1.0, 1.0, image_size, dtype=flat.dtype, device=flat.device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xx = xx.unsqueeze(0)
    yy = yy.unsqueeze(0)

    ax = flat[:, 0:1].unsqueeze(-1)
    ay = flat[:, 1:2].unsqueeze(-1)
    bx = flat[:, 2:3].unsqueeze(-1)
    by = flat[:, 3:4].unsqueeze(-1)
    ct = flat[:, 4:5].unsqueeze(-1)
    st = flat[:, 5:6].unsqueeze(-1)

    # Transform grid into the T-block local frame.
    dx = xx - bx
    dy = yy - by
    lx = ct * dx + st * dy
    ly = -st * dx + ct * dy

    # Soft T-shape composed of horizontal crossbar and vertical stem.
    bar = (torch.abs(lx) <= 0.34) & (torch.abs(ly - 0.14) <= 0.09)
    stem = (torch.abs(lx) <= 0.09) & (ly >= -0.28) & (ly <= 0.16)
    ch0 = (bar | stem).to(dtype=flat.dtype)
    # Slight smooth halo keeps gradients/convolutions well-behaved at 16x16.
    halo = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * 0.22**2)) * 0.25
    ch0 = torch.clamp(ch0 + halo, 0.0, 1.0)

    ch1 = torch.exp(-((xx - ax).pow(2) + (yy - ay).pow(2)) / (2.0 * 0.11**2))
    img = torch.stack([ch0, ch1], dim=1)
    return img.reshape(*orig_shape, 2, image_size, image_size)


def generate_pusht_trajectories(
    num_episodes: int = 16,
    horizon: int = 12,
    image_size: int = 16,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Generate deterministic synthetic PushT-like contact & rotation trajectories.

    State schema (6D): ``[agent_x, agent_y, block_x, block_y, cos(theta), sin(theta)]``.
    """
    gen = torch.Generator().manual_seed(seed)
    dt = 0.16
    contact_r = 0.34

    # Place block near arena center and agent nearby so contact events occur frequently.
    bx = (torch.rand((num_episodes,), generator=gen) * 0.5) - 0.25
    by = (torch.rand((num_episodes,), generator=gen) * 0.5) - 0.25
    theta = (torch.rand((num_episodes,), generator=gen) * 2.0 - 1.0) * math.pi
    angle_to_agent = torch.rand((num_episodes,), generator=gen) * (2.0 * math.pi)
    dist = 0.35 + 0.25 * torch.rand((num_episodes,), generator=gen)
    ax = torch.clamp(bx + dist * torch.cos(angle_to_agent), -0.85, 0.85)
    ay = torch.clamp(by + dist * torch.sin(angle_to_agent), -0.85, 0.85)

    bv_x = torch.zeros(num_episodes)
    bv_y = torch.zeros(num_episodes)
    omega = torch.zeros(num_episodes)

    states: list[torch.Tensor] = [
        torch.stack([ax, ay, bx, by, torch.cos(theta), torch.sin(theta)], dim=-1)
    ]
    actions: list[torch.Tensor] = []

    a = torch.randn((num_episodes, 2), generator=gen).clamp(-1.0, 1.0)
    for _ in range(horizon):
        # Bias exploration gently toward the block to induce realistic pushing contacts.
        to_block = torch.stack([bx - ax, by - ay], dim=-1)
        to_block = to_block / torch.clamp(torch.linalg.vector_norm(to_block, dim=-1, keepdim=True), min=1e-3)
        a = torch.clamp(
            0.55 * a + 0.35 * to_block + 0.35 * torch.randn((num_episodes, 2), generator=gen),
            -1.0,
            1.0,
        )
        actions.append(a)

        ax_new = torch.clamp(ax + dt * a[:, 0], -0.92, 0.92)
        ay_new = torch.clamp(ay + dt * a[:, 1], -0.92, 0.92)

        dx = bx - ax_new
        dy = by - ay_new
        d = torch.sqrt(dx * dx + dy * dy + 1e-8)
        in_contact = d < contact_r
        nx = dx / d
        ny = dy / d
        overlap = torch.clamp(contact_r - d, min=0.0)

        # Transfer push impulse and off-center torque to the T-block.
        push_mag = overlap * 2.2
        bv_x = 0.72 * bv_x + torch.where(in_contact, push_mag * nx + 0.25 * a[:, 0], torch.zeros_like(bv_x))
        bv_y = 0.72 * bv_y + torch.where(in_contact, push_mag * ny + 0.25 * a[:, 1], torch.zeros_like(bv_y))
        torque = (dx * a[:, 1] - dy * a[:, 0]) * 1.4
        omega = 0.70 * omega + torch.where(in_contact, torque, torch.zeros_like(omega))

        bx = torch.clamp(bx + dt * bv_x, -0.78, 0.78)
        by = torch.clamp(by + dt * bv_y, -0.78, 0.78)
        theta = theta + dt * omega
        ax, ay = ax_new, ay_new

        states.append(torch.stack([ax, ay, bx, by, torch.cos(theta), torch.sin(theta)], dim=-1))

    states_t = torch.stack(states, dim=1)
    actions_t = torch.stack(actions, dim=1)
    obs_t = _render_pusht_frames(states_t, image_size=image_size)
    return {"obs": obs_t, "actions": actions_t, "states": states_t}


def _pointmaze_wall_boxes() -> list[tuple[float, float, float, float]]:
    """Two interior axis-aligned maze walls (xmin, xmax, ymin, ymax) in [-1, 1]^2."""
    return [
        (-0.38, -0.18, -0.95, 0.22),
        (0.18, 0.38, -0.22, 0.95),
    ]


def _render_pointmaze_frames(states: torch.Tensor, image_size: int) -> torch.Tensor:
    """Render PointMaze-like 2-channel frames: ch0 = agent blob, ch1 = maze wall occupancy."""
    orig_shape = states.shape[:-1]
    flat = states.reshape(-1, 6)
    coords = torch.linspace(-1.0, 1.0, image_size, dtype=flat.dtype, device=flat.device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    wall_mask = torch.zeros((image_size, image_size), dtype=flat.dtype, device=flat.device)
    for x0, x1, y0, y1 in _pointmaze_wall_boxes():
        in_box = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        wall_mask = torch.maximum(wall_mask, in_box.to(dtype=flat.dtype))

    x = flat[:, 0:1].unsqueeze(-1)
    y = flat[:, 1:2].unsqueeze(-1)
    gx = flat[:, 4:5].unsqueeze(-1)
    gy = flat[:, 5:6].unsqueeze(-1)

    ch0 = torch.exp(-((xx.unsqueeze(0) - x).pow(2) + (yy.unsqueeze(0) - y).pow(2)) / (2.0 * 0.14**2))
    goal_blob = 0.35 * torch.exp(-((xx.unsqueeze(0) - gx).pow(2) + (yy.unsqueeze(0) - gy).pow(2)) / (2.0 * 0.12**2))
    ch1 = torch.clamp(wall_mask.unsqueeze(0).expand(flat.shape[0], -1, -1) + goal_blob, 0.0, 1.0)

    img = torch.stack([ch0, ch1], dim=1)
    return img.reshape(*orig_shape, 2, image_size, image_size)


def _resolve_wall_collision(
    pos: torch.Tensor,
    vel: torch.Tensor,
    prev_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push agents out of interior maze walls and damp colliding velocity components."""
    p = pos.clone()
    v = vel.clone()
    for x0, x1, y0, y1 in _pointmaze_wall_boxes():
        inside = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
        if not bool(inside.any().item()):
            continue
        hit_x = (prev_pos[:, 0] <= x0) | (prev_pos[:, 0] >= x1)
        p[inside, 0] = torch.where(
            hit_x[inside],
            torch.where(prev_pos[inside, 0] <= x0, torch.full_like(p[inside, 0], x0), torch.full_like(p[inside, 0], x1)),
            p[inside, 0],
        )
        v[inside, 0] = torch.where(hit_x[inside], -0.4 * v[inside, 0], v[inside, 0])
        hit_y = ~hit_x
        p[inside, 1] = torch.where(
            hit_y[inside],
            torch.where(prev_pos[inside, 1] <= y0, torch.full_like(p[inside, 1], y0), torch.full_like(p[inside, 1], y1)),
            p[inside, 1],
        )
        v[inside, 1] = torch.where(hit_y[inside], -0.4 * v[inside, 1], v[inside, 1])
    return p, v


def generate_pointmaze_trajectories(
    num_episodes: int = 16,
    horizon: int = 12,
    image_size: int = 16,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Generate deterministic synthetic PointMaze-like navigation trajectories.

    State schema (6D): ``[x, y, vx, vy, goal_x, goal_y]``.
    """
    gen = torch.Generator().manual_seed(seed)
    dt = 0.16
    damping = 0.85

    # Spawn in the left corridor and place goals in the right corridor.
    pos_x = -0.82 + 0.34 * torch.rand((num_episodes,), generator=gen)
    pos_y = -0.75 + 1.50 * torch.rand((num_episodes,), generator=gen)
    pos = torch.stack([pos_x, pos_y], dim=-1)
    vel = (torch.rand((num_episodes, 2), generator=gen) * 0.3) - 0.15
    goal = torch.stack(
        [
            0.48 + 0.36 * torch.rand((num_episodes,), generator=gen),
            -0.75 + 1.50 * torch.rand((num_episodes,), generator=gen),
        ],
        dim=-1,
    )

    states: list[torch.Tensor] = [torch.cat([pos, vel, goal], dim=-1)]
    actions: list[torch.Tensor] = []
    a = (torch.rand((num_episodes, 2), generator=gen) * 2.0) - 1.0

    for _ in range(horizon):
        a = torch.clamp(0.7 * a + 0.45 * torch.randn((num_episodes, 2), generator=gen), -1.0, 1.0)
        actions.append(a)
        prev_pos = pos
        vel = damping * vel + dt * a
        pos = pos + dt * vel
        pos, vel = _resolve_wall_collision(pos, vel, prev_pos)

        hit_hi = pos > 0.95
        hit_lo = pos < -0.95
        pos = torch.clamp(pos, -0.95, 0.95)
        vel = torch.where(hit_hi | hit_lo, -0.5 * vel, vel)
        states.append(torch.cat([pos, vel, goal], dim=-1))

    states_t = torch.stack(states, dim=1)
    actions_t = torch.stack(actions, dim=1)
    obs_t = _render_pointmaze_frames(states_t, image_size=image_size)
    return {"obs": obs_t, "actions": actions_t, "states": states_t}


def _save_shard_npz(
    output_path: Path,
    data: dict[str, torch.Tensor],
    dataset: DatasetName,
    layout: ShardLayout,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    obs_np = data["obs"].numpy()
    act_np = data["actions"].numpy()
    st_np = data["states"].numpy()

    if layout == "episodic":
        np.savez_compressed(output_path, obs=obs_np, actions=act_np, states=st_np)
        return output_path

    if layout == "flat":
        num_ep, t_plus_1, c, h, w = obs_np.shape
        # Convert to uint8 HWC to mimic on-disk PushT/PointMaze datasets.
        obs_hwc = np.clip(np.transpose(obs_np, (0, 1, 3, 4, 2)) * 255.0, 0, 255).astype(np.uint8)
        obs_flat = obs_hwc.reshape(num_ep * t_plus_1, h, w, c)

        # Pad one dummy action per episode end to match flat (N, A) storage.
        pad_act = np.zeros((num_ep, 1, act_np.shape[-1]), dtype=np.float32)
        act_flat = np.concatenate([act_np, pad_act], axis=1)
        act_flat = act_flat.reshape(num_ep * t_plus_1, act_np.shape[-1])

        st_flat = st_np.reshape(num_ep * t_plus_1, st_np.shape[-1])
        episode_ends = np.arange(1, num_ep + 1, dtype=np.int64) * t_plus_1

        if dataset == "pusht":
            # Store raw 5D PushT state [ax, ay, bx, by, theta] so loader conversion is exercised.
            angle = np.arctan2(st_flat[:, 5:6], st_flat[:, 4:5])
            raw_state = np.concatenate([st_flat[:, :4], angle], axis=-1).astype(np.float32)
            np.savez_compressed(
                output_path,
                img=obs_flat,
                action=act_flat,
                state=raw_state,
                episode_ends=episode_ends,
            )
        else:
            # Store raw 4D PointMaze state [x, y, vx, vy] + separate goal + terminals.
            terminals = np.zeros(num_ep * t_plus_1, dtype=bool)
            terminals[episode_ends - 1] = True
            np.savez_compressed(
                output_path,
                observations=obs_flat,
                actions=act_flat,
                states=st_flat[:, :4].astype(np.float32),
                desired_goal=st_flat[:, 4:6].astype(np.float32),
                terminals=terminals,
            )
        return output_path

    raise ValueError(f"Unsupported layout {layout!r}. Expected 'episodic' or 'flat'.")


def generate_pusht_shard(
    output_path: str | Path,
    num_episodes: int = 16,
    horizon: int = 12,
    image_size: int = 16,
    seed: int = 0,
    layout: ShardLayout = "episodic",
) -> Path:
    """Write a deterministic synthetic PushT-like ``.npz`` replay shard."""
    data = generate_pusht_trajectories(
        num_episodes=num_episodes,
        horizon=horizon,
        image_size=image_size,
        seed=seed,
    )
    return _save_shard_npz(Path(output_path), data, dataset="pusht", layout=layout)


def generate_pointmaze_shard(
    output_path: str | Path,
    num_episodes: int = 16,
    horizon: int = 12,
    image_size: int = 16,
    seed: int = 0,
    layout: ShardLayout = "episodic",
) -> Path:
    """Write a deterministic synthetic PointMaze-like ``.npz`` replay shard."""
    data = generate_pointmaze_trajectories(
        num_episodes=num_episodes,
        horizon=horizon,
        image_size=image_size,
        seed=seed,
    )
    return _save_shard_npz(Path(output_path), data, dataset="pointmaze", layout=layout)


def run_benchmark() -> str:
    """Run a CPU-only synthetic benchmark of shard generation, loading, and HJEPA step training."""
    from jepa_frontier.hjepa import HJEPA, train_hjepa

    torch.set_num_threads(1)
    lines: list[str] = [
        "### Proposal #2: Offline PushT & PointMaze Replay Loader (CPU Synthetic Run)",
        "",
        "Environment: CPU-only, 1 thread (`torch.set_num_threads(1)`), zero optional dependencies (`h5py`/`zarr` lazy-imported only).",
        "Note: Shards below are deterministic **synthetic** PushT-like and PointMaze-like `.npz` files, not external benchmark datasets.",
        "",
        "| Dataset | Layout | Episodes x Horizon | Transitions | Shard Size (KB) | Load Time (ms) | HJEPA L1 Loss (Start -> End) | Rank L1 / L2 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    with tempfile.TemporaryDirectory(prefix="jepa_data_bench_") as tmpdir:
        tmp = Path(tmpdir)
        specs: list[tuple[DatasetName, ShardLayout, int]] = [
            ("pusht", "episodic", 101),
            ("pusht", "flat", 102),
            ("pointmaze", "episodic", 201),
            ("pointmaze", "flat", 202),
        ]
        for ds_name, layout, seed in specs:
            shard_path = tmp / f"{ds_name}_{layout}.npz"
            gen_fn = generate_pusht_shard if ds_name == "pusht" else generate_pointmaze_shard
            gen_fn(shard_path, num_episodes=16, horizon=12, image_size=16, seed=seed, layout=layout)
            size_kb = shard_path.stat().st_size / 1024.0

            t0 = time.perf_counter()
            replay = load_replay_dataset(shard_path, dataset=ds_name)
            ep_data = replay.as_episodes()
            load_ms = (time.perf_counter() - t0) * 1000.0

            torch.manual_seed(seed)
            model = HJEPA(
                obs_mode="pixels",
                in_channels=replay.schema.obs_shape[0],
                image_size=replay.schema.obs_shape[1],
                action_dim=replay.schema.action_dim,
                strides=(1, 4),
                latent_dims=(12, 6),
                hidden_dim=32,
                sigreg_slices=32,
            )
            hist = train_hjepa(
                model,
                ep_data["obs"],
                ep_data["actions"],
                epochs=4,
                batch_size=16,
                lr=3e-3,
                seed=seed,
            )
            lines.append(
                f"| `{ds_name}` | `{layout}` | 16 x 12 | {replay.schema.num_transitions} | "
                f"{size_kb:.1f} | {load_ms:.2f} | "
                f"{hist['loss_l1'][0]:.4f} -> {hist['loss_l1'][-1]:.4f} | "
                f"{hist['effective_ranks'][0]:.2f} / {hist['effective_ranks'][1]:.2f} |"
            )

    lines.extend(
        [
            "",
            "### Adapter Status",
            "",
            "- `.npz`: native (NumPy, zero extra dependencies).",
            "- `.h5` / `.hdf5`: lazy-imported via `h5py` (raises actionable `ImportError` if absent).",
            "- `.zarr`: lazy-imported via `zarr` (raises actionable `ImportError` if absent).",
        ]
    )
    return "\n".join(lines)
