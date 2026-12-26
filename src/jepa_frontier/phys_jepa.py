"""Phys-JEPA: Physics-Informed JEPA with Latent Hamiltonian Conservation.

CPU synthetic research module exploring whether pairing SIGReg anti-collapse
regularization (reused directly from :mod:`jepa_frontier.sigreg`) with a
latent Hamiltonian energy-conservation regularizer:

    L_H = mean_k (H_hat(z_{t+k}) - H_hat(z_t))^2

improves representation quality, rollout stability, and physical energy
conservation on conservative dynamical systems (harmonic oscillator and
nonlinear pendulum, from noisy state and noisy pixel observations), compared
against an unconstrained JEPA baseline and a SIGReg-only ablation.

Note:
    To prevent the learned energy head ``H_hat`` from trivially collapsing to a
    constant (which would zero out ``L_H``), a small variance-floor hinge term
    ``relu(energy_min_std - std(H_hat(z_t)))^2`` is added when
    ``hamiltonian_weight > 0``. No ground-truth energy labels are used during
    training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg, effective_rank

SystemName = Literal["harmonic_oscillator", "pendulum"]
ObsMode = Literal["state", "pixel"]


def _configure_cpu_threads() -> None:
    torch.set_num_threads(1)


@dataclass(frozen=True)
class PhysicsDataset:
    """Synthetic trajectory dataset for a conservative 1-DOF Hamiltonian system."""

    obs: torch.Tensor  # (N, T, obs_dim)
    states: torch.Tensor  # (N, T, 2) -> (q, p) or (theta, omega)
    energy: torch.Tensor  # (N, T) -> true H(q, p)
    system: SystemName
    obs_mode: ObsMode
    dt: float


def render_phase_pixels(
    states: np.ndarray,
    img_size: int = 10,
    coord_scale: float = 2.6,
    sigma: float = 0.22,
    obs_noise: float = 0.03,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render 2D phase-space states ``(q, p)`` as noisy 2-channel Gaussian blobs.

    Channel 0 encodes position ``q`` along the horizontal axis (vertical center)
    and channel 1 encodes momentum ``p`` along the vertical axis (horizontal center),
    making the full phase state observable from a single frame.

    Args:
        states: Array of shape ``(N, T, 2)``.
        img_size: Spatial height/width of each frame.
        coord_scale: Mapping range ``[-coord_scale, coord_scale] -> [-1, 1]``.
        sigma: Gaussian blob width in normalized image coordinates.
        obs_noise: Additive pixel Gaussian noise standard deviation.
        rng: Optional NumPy random generator.

    Returns:
        Flattened observation array of shape ``(N, T, 2 * img_size * img_size)``.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid, indexing="xy")

    q_norm = np.clip(states[..., 0] / coord_scale, -0.95, 0.95)[..., None, None]
    p_norm = np.clip(states[..., 1] / coord_scale, -0.95, 0.95)[..., None, None]

    inv_two_sig2 = 1.0 / (2.0 * sigma * sigma)
    ch_q = np.exp(-((xx - q_norm) ** 2 + yy**2) * inv_two_sig2)
    ch_p = np.exp(-(xx**2 + (yy - p_norm) ** 2) * inv_two_sig2)

    frames = np.stack([ch_q, ch_p], axis=2).astype(np.float32)
    if obs_noise > 0.0:
        frames = frames + rng.normal(0.0, obs_noise, size=frames.shape).astype(np.float32)
    n_traj, n_steps = states.shape[:2]
    return frames.reshape(n_traj, n_steps, 2 * img_size * img_size)


def simulate_harmonic_oscillator(
    n_traj: int = 128,
    n_steps: int = 32,
    dt: float = 0.15,
    omega: float = 1.0,
    energy_range: tuple[float, float] = (0.15, 2.2),
    obs_noise: float = 0.05,
    obs_mode: ObsMode = "state",
    img_size: int = 10,
    seed: int = 0,
) -> PhysicsDataset:
    """Simulate noisy harmonic-oscillator trajectories with a symplectic leapfrog integrator."""
    rng = np.random.default_rng(seed)
    e_min, e_max = energy_range
    energies0 = rng.uniform(e_min, e_max, size=(n_traj,))
    phases0 = rng.uniform(0.0, 2.0 * math.pi, size=(n_traj,))
    amp = np.sqrt(2.0 * energies0)
    q = (amp / omega) * np.cos(phases0)
    p = amp * np.sin(phases0)

    states = np.empty((n_traj, n_steps, 2), dtype=np.float32)
    w2 = omega * omega
    for t in range(n_steps):
        states[:, t, 0] = q
        states[:, t, 1] = p
        p_half = p - 0.5 * dt * w2 * q
        q = q + dt * p_half
        p = p_half - 0.5 * dt * w2 * q

    energy = 0.5 * (states[..., 1] ** 2 + w2 * states[..., 0] ** 2)
    if obs_mode == "state":
        obs = states + rng.normal(0.0, obs_noise, size=states.shape).astype(np.float32)
    elif obs_mode == "pixel":
        obs = render_phase_pixels(
            states,
            img_size=img_size,
            coord_scale=2.5,
            obs_noise=obs_noise,
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported obs_mode: {obs_mode!r}")

    return PhysicsDataset(
        obs=torch.from_numpy(obs),
        states=torch.from_numpy(states),
        energy=torch.from_numpy(energy.astype(np.float32)),
        system="harmonic_oscillator",
        obs_mode=obs_mode,
        dt=dt,
    )


def simulate_pendulum(
    n_traj: int = 128,
    n_steps: int = 32,
    dt: float = 0.15,
    g_over_l: float = 1.0,
    energy_range: tuple[float, float] = (0.15, 1.75),
    obs_noise: float = 0.05,
    obs_mode: ObsMode = "state",
    img_size: int = 10,
    seed: int = 0,
) -> PhysicsDataset:
    """Simulate noisy nonlinear pendulum trajectories using symplectic leapfrog integration.

    Initial energies are sampled strictly below the separatrix ``2 * (g/l)`` so
    all trajectories remain bounded periodic oscillations in the nonlinear regime.
    """
    rng = np.random.default_rng(seed)
    e_min, e_max = energy_range
    if e_max >= 2.0 * g_over_l:
        raise ValueError(f"energy_range upper bound {e_max} must be < separatrix {2.0 * g_over_l}")

    # Sample angle theta0 uniformly up to max turning angle for each target energy,
    # then assign momentum omega0 consistent with the Hamiltonian.
    energies0 = rng.uniform(e_min, e_max, size=(n_traj,))
    theta_max = np.arccos(np.clip(1.0 - energies0 / g_over_l, -1.0, 1.0))
    theta = rng.uniform(-theta_max, theta_max)
    mag_omega = np.sqrt(np.maximum(2.0 * (energies0 - g_over_l * (1.0 - np.cos(theta))), 0.0))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_traj,))
    omega = signs * mag_omega

    states = np.empty((n_traj, n_steps, 2), dtype=np.float32)
    for t in range(n_steps):
        states[:, t, 0] = theta
        states[:, t, 1] = omega
        omega_half = omega - 0.5 * dt * g_over_l * np.sin(theta)
        theta = theta + dt * omega_half
        omega = omega_half - 0.5 * dt * g_over_l * np.sin(theta)

    energy = 0.5 * states[..., 1] ** 2 + g_over_l * (1.0 - np.cos(states[..., 0]))
    if obs_mode == "state":
        obs = states + rng.normal(0.0, obs_noise, size=states.shape).astype(np.float32)
    elif obs_mode == "pixel":
        obs = render_phase_pixels(
            states,
            img_size=img_size,
            coord_scale=2.8,
            obs_noise=obs_noise,
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported obs_mode: {obs_mode!r}")

    return PhysicsDataset(
        obs=torch.from_numpy(obs),
        states=torch.from_numpy(states),
        energy=torch.from_numpy(energy.astype(np.float32)),
        system="pendulum",
        obs_mode=obs_mode,
        dt=dt,
    )


def true_hamiltonian(states: np.ndarray, system: SystemName, param: float = 1.0) -> np.ndarray:
    """Evaluate the ground-truth Hamiltonian ``H(q, p)`` on state arrays ``(..., 2)``."""
    q = states[..., 0]
    p = states[..., 1]
    if system == "harmonic_oscillator":
        return 0.5 * (p**2 + (param**2) * q**2)
    if system == "pendulum":
        return 0.5 * p**2 + param * (1.0 - np.cos(q))
    raise ValueError(f"Unknown system: {system!r}")


@dataclass(frozen=True)
class PhysJEPAConfig:
    """Configuration for :class:`PhysJEPA`."""

    obs_dim: int
    latent_dim: int = 12
    hidden_dim: int = 64
    horizon: int = 5
    sigreg_weight: float = 0.05
    hamiltonian_weight: float = 0.4
    energy_var_weight: float = 0.5
    energy_min_std: float = 0.5
    num_slices: int = 64


class PhysJEPA(nn.Module):
    """Physics-informed JEPA with SIGReg anti-collapse and latent Hamiltonian conservation.

    Total objective over rolling trajectory windows of horizon ``K``:

        L = L_pred + sigreg_weight * L_sigreg
            + hamiltonian_weight * L_hamiltonian
            + energy_var_weight * L_energy_var

    where:
      - ``L_pred = mean_{k=1..K} ||z_hat_{t+k} - z_{t+k}||^2``
      - ``L_sigreg = mean_k SIGReg(z_{t+k})`` (reused from ``jepa_frontier.sigreg``)
      - ``L_hamiltonian = 0.5 * (mean_k (H_hat(z_hat_{t+k}) - H_hat(z_t))^2
                               + mean_k (H_hat(z_{t+k}) - H_hat(z_t))^2)``
      - ``L_energy_var = relu(energy_min_std - std(H_hat(z_t)))^2``
    """

    def __init__(self, config: PhysJEPAConfig) -> None:
        super().__init__()
        if config.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {config.horizon}")
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.obs_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        self.predictor_net = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        # Small initial residual step improves multi-step rollout stability.
        nn.init.zeros_(self.predictor_net[-1].weight)
        nn.init.zeros_(self.predictor_net[-1].bias)

        self.hamiltonian = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.sigreg = SIGReg(num_slices=config.num_slices)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations ``(..., obs_dim)`` into latents ``(..., latent_dim)``."""
        return self.encoder(obs)

    def step(self, z: torch.Tensor) -> torch.Tensor:
        """Advance latent state ``z_t`` by one step via residual predictor."""
        return z + self.predictor_net(z)

    def energy_hat(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate learned latent Hamiltonian scalar ``H_hat(z)``."""
        return self.hamiltonian(z).squeeze(-1)

    def rollout(self, z0: torch.Tensor, steps: int) -> torch.Tensor:
        """Roll out latents for ``steps`` autoregressive steps.

        Returns tensor of shape ``(B, steps + 1, latent_dim)`` including ``z0``.
        """
        states = [z0]
        cur = z0
        for _ in range(steps):
            cur = self.step(cur)
            states.append(cur)
        return torch.stack(states, dim=1)

    def compute_loss(
        self,
        obs_window: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Phys-JEPA loss on trajectory windows ``(B, K + 1, obs_dim)``."""
        if obs_window.ndim != 3:
            raise ValueError(f"Expected 3D obs_window (B, K+1, D), got {tuple(obs_window.shape)}")
        horizon = obs_window.shape[1] - 1
        if horizon < 1:
            raise ValueError(f"Window length must be >= 2, got {obs_window.shape[1]}")

        z_true = self.encode(obs_window)  # (B, K+1, L)
        z0 = z_true[:, 0, :]
        z_pred = self.rollout(z0, steps=horizon)  # (B, K+1, L)

        pred_loss = F.mse_loss(z_pred[:, 1:, :], z_true[:, 1:, :])

        if self.config.sigreg_weight > 0.0:
            # Pool across window steps for stable characteristic-function estimation.
            sigreg_loss = self.sigreg(z_true.reshape(-1, z_true.shape[-1]), generator=generator)
        else:
            sigreg_loss = z_true.new_zeros(())

        if self.config.hamiltonian_weight > 0.0:
            h_true_z = self.energy_hat(z_true)  # (B, K+1)
            h_pred_z = self.energy_hat(z_pred[:, 1:, :])  # (B, K)
            h0 = h_true_z[:, :1]  # (B, 1)
            ham_enc = (h_true_z[:, 1:] - h0).pow(2).mean()
            ham_pred = (h_pred_z - h0).pow(2).mean()
            ham_loss = 0.5 * (ham_enc + ham_pred)

            h_std = h_true_z[:, 0].std(unbiased=False)
            ham_var_loss = F.relu(self.config.energy_min_std - h_std).pow(2)
        else:
            ham_loss = z_true.new_zeros(())
            ham_var_loss = z_true.new_zeros(())

        total = (
            pred_loss
            + self.config.sigreg_weight * sigreg_loss
            + self.config.hamiltonian_weight * ham_loss
            + self.config.energy_var_weight * ham_var_loss
        )
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "ham_loss": ham_loss,
            "ham_var_loss": ham_var_loss,
        }


def _fit_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized ridge regression returning ``(w, b, x_mean, x_std)``."""
    x_mean = x_train.mean(axis=0)
    x_std = np.maximum(x_train.std(axis=0), 1e-6)
    xn = (x_train - x_mean) / x_std
    y_mean = y_train.mean(axis=0)
    yc = y_train - y_mean
    d = xn.shape[1]
    w = np.linalg.solve(xn.T @ xn + alpha * np.eye(d), xn.T @ yc)
    return w, y_mean, x_mean, x_std


def _predict_ridge(
    x: np.ndarray,
    model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    w, y_mean, x_mean, x_std = model
    return ((x - x_mean) / x_std) @ w + y_mean


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def train_phys_jepa(
    model: PhysJEPA,
    obs_train: torch.Tensor,
    steps: int = 240,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train a :class:`PhysJEPA` model on trajectory windows sampled from ``obs_train``."""
    _configure_cpu_threads()
    if obs_train.ndim != 3:
        raise ValueError(f"Expected 3D obs_train (N, T, D), got {tuple(obs_train.shape)}")
    n_traj, n_steps, _ = obs_train.shape
    win_len = model.config.horizon + 1
    if n_steps < win_len:
        raise ValueError(f"Trajectory length {n_steps} < window length {win_len}")

    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: dict[str, list[float]] = {
        "loss": [],
        "pred_loss": [],
        "sigreg_loss": [],
        "ham_loss": [],
        "ham_var_loss": [],
    }

    max_start = n_steps - win_len + 1
    model.train()
    for _ in range(steps):
        traj_idx = torch.randint(0, n_traj, (batch_size,), generator=gen)
        start_idx = torch.randint(0, max_start, (batch_size,), generator=gen)
        offsets = torch.arange(win_len).unsqueeze(0)
        batch_obs = obs_train[traj_idx.unsqueeze(1), start_idx.unsqueeze(1) + offsets]

        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(batch_obs, generator=gen)
        out["loss"].backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        for key in history:
            history[key].append(float(out[key].item()))

    return history


@dataclass(frozen=True)
class PhysEvalMetrics:
    """Evaluation summary for a trained :class:`PhysJEPA` model."""

    variant: str
    system: SystemName
    obs_mode: ObsMode
    energy_drift_phys: float
    energy_drift_latent: float
    rollout_state_rmse: float
    rollout_latent_nrmse: float
    effective_rank: float
    state_probe_r2: float
    energy_probe_r2: float
    ham_corr: float


@torch.no_grad()
def evaluate_phys_jepa(
    model: PhysJEPA,
    train_data: PhysicsDataset,
    test_data: PhysicsDataset,
    variant: str,
    rollout_steps: int = 12,
) -> PhysEvalMetrics:
    """Evaluate representation rank, linear probes, rollout error, and energy drift."""
    model.eval()
    max_steps = min(rollout_steps, test_data.obs.shape[1] - 1)

    z_train = model.encode(train_data.obs).reshape(-1, model.config.latent_dim).numpy()
    s_train = train_data.states.reshape(-1, 2).numpy()
    e_train = train_data.energy.reshape(-1, 1).numpy()

    z_test_seq = model.encode(test_data.obs[:, : max_steps + 1, :])
    z_test_flat = z_test_seq.reshape(-1, model.config.latent_dim)
    z_test_np = z_test_flat.numpy()
    s_test_np = test_data.states[:, : max_steps + 1, :].numpy()
    e_test_np = test_data.energy[:, : max_steps + 1].numpy()

    state_probe = _fit_ridge(z_train, s_train, alpha=1e-2)
    energy_probe = _fit_ridge(z_train, e_train, alpha=1e-2)
    state_probe_r2 = _r2_score(s_test_np.reshape(-1, 2), _predict_ridge(z_test_np, state_probe))
    energy_probe_r2 = _r2_score(e_test_np.reshape(-1, 1), _predict_ridge(z_test_np, energy_probe))

    eff_rank = effective_rank(z_test_flat)

    # Autoregressive rollout from encoded initial observation.
    z_roll = model.rollout(z_test_seq[:, 0, :], steps=max_steps)  # (N, K+1, L)
    z_scale = float(z_test_flat.std(dim=0).mean().item())
    if z_scale < 1e-4:
        rollout_latent_nrmse = float("inf")
    else:
        lat_rmse = float((z_roll[:, 1:, :] - z_test_seq[:, 1:, :]).pow(2).mean().sqrt().item())
        rollout_latent_nrmse = lat_rmse / z_scale

    # Probed physical-state rollout RMSE and physical Hamiltonian drift (collapse-proof).
    s_roll_hat = _predict_ridge(z_roll.reshape(-1, model.config.latent_dim).numpy(), state_probe)
    s_roll_hat = s_roll_hat.reshape(test_data.obs.shape[0], max_steps + 1, 2)
    rollout_state_rmse = float(np.sqrt(np.mean((s_roll_hat[:, 1:, :] - s_test_np[:, 1:, :]) ** 2)))

    h_roll_phys = true_hamiltonian(s_roll_hat, system=test_data.system)
    h0_phys = e_test_np[:, :1]
    energy_drift_phys = float(np.mean(np.abs(h_roll_phys[:, 1:] - h0_phys) / (np.abs(h0_phys) + 0.1)))

    # Normalized latent Hamiltonian drift along predicted rollouts.
    h_hat_seq = model.energy_hat(z_roll)  # (N, K+1)
    h_hat_all = model.energy_hat(z_test_flat)
    h_std = float(h_hat_all.std().item())
    if h_std < 1e-4:
        energy_drift_latent = float("inf")
        ham_corr = 0.0
    else:
        energy_drift_latent = float(
            (h_hat_seq[:, 1:] - h_hat_seq[:, :1]).abs().mean().item() / h_std
        )
        h_np = h_hat_all.numpy()
        e_flat = e_test_np.reshape(-1)
        if np.std(h_np) < 1e-8 or np.std(e_flat) < 1e-8:
            ham_corr = 0.0
        else:
            ham_corr = float(abs(np.corrcoef(h_np, e_flat)[0, 1]))

    return PhysEvalMetrics(
        variant=variant,
        system=test_data.system,
        obs_mode=test_data.obs_mode,
        energy_drift_phys=energy_drift_phys,
        energy_drift_latent=energy_drift_latent,
        rollout_state_rmse=rollout_state_rmse,
        rollout_latent_nrmse=rollout_latent_nrmse,
        effective_rank=eff_rank,
        state_probe_r2=state_probe_r2,
        energy_probe_r2=energy_probe_r2,
        ham_corr=ham_corr,
    )


def _run_suite(
    system: SystemName,
    obs_mode: ObsMode,
    n_train: int = 128,
    n_test: int = 64,
    n_steps: int = 28,
    train_steps: int = 240,
    seed: int = 0,
) -> list[PhysEvalMetrics]:
    sim_fn = simulate_harmonic_oscillator if system == "harmonic_oscillator" else simulate_pendulum
    obs_noise = 0.05 if obs_mode == "state" else 0.03
    train_data = sim_fn(
        n_traj=n_train, n_steps=n_steps, obs_noise=obs_noise, obs_mode=obs_mode, seed=seed
    )
    test_data = sim_fn(
        n_traj=n_test, n_steps=n_steps, obs_noise=obs_noise, obs_mode=obs_mode, seed=seed + 100
    )

    obs_dim = train_data.obs.shape[-1]
    variants = [
        ("unconstrained_jepa", 0.0, 0.0, 0.0),
        ("sigreg_jepa", 0.05, 0.0, 0.0),
        ("phys_jepa", 0.05, 0.5, 0.5),
    ]
    results: list[PhysEvalMetrics] = []
    for name, lam_sig, lam_ham, lam_var in variants:
        torch.manual_seed(seed + 7)
        cfg = PhysJEPAConfig(
            obs_dim=obs_dim,
            latent_dim=12,
            hidden_dim=64,
            horizon=5,
            sigreg_weight=lam_sig,
            hamiltonian_weight=lam_ham,
            energy_var_weight=lam_var,
            num_slices=32,
        )
        model = PhysJEPA(cfg)
        train_phys_jepa(model, train_data.obs, steps=train_steps, batch_size=64, lr=3e-3, seed=seed + 13)
        results.append(evaluate_phys_jepa(model, train_data, test_data, variant=name, rollout_steps=10))
    return results


def _fmt(val: float, digits: int = 3) -> str:
    if not math.isfinite(val):
        return "inf"
    return f"{val:.{digits}f}"


def run_benchmark() -> str:
    """Run CPU synthetic Phys-JEPA benchmark and return a markdown report (``### `` headings)."""
    _configure_cpu_threads()
    configs: list[tuple[SystemName, ObsMode, int, int]] = [
        ("harmonic_oscillator", "state", 380, 0),
        ("pendulum", "state", 380, 1),
        ("pendulum", "pixel", 260, 2),
    ]

    lines: list[str] = [
        "### Phys-JEPA Synthetic CPU Benchmark",
        "",
        "Honest CPU synthetic experiment (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) "
        "comparing `unconstrained_jepa` (no SIGReg, no Hamiltonian loss), `sigreg_jepa` "
        "(SIGReg only), and `phys_jepa` (SIGReg + latent Hamiltonian conservation "
        "`|H_hat(z_{t+k}) - H_hat(z_t)|^2` + variance floor). No ground-truth energy labels "
        "are used during training.",
        "",
    ]

    for system, obs_mode, steps, seed in configs:
        metrics = _run_suite(system, obs_mode, train_steps=steps, seed=seed)
        lines.append(f"### System: {system} ({obs_mode})")
        lines.append("")
        lines.append(
            "| Variant | Phys E-Drift | Lat H-Drift | Rollout State RMSE | Eff Rank | "
            "State R2 | Energy R2 | |corr(H_hat,H)| |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in metrics:
            lines.append(
                f"| {m.variant} | {_fmt(m.energy_drift_phys)} | {_fmt(m.energy_drift_latent)} "
                f"| {_fmt(m.rollout_state_rmse)} | {_fmt(m.effective_rank, 2)} "
                f"| {_fmt(m.state_probe_r2)} | {_fmt(m.energy_probe_r2)} | {_fmt(m.ham_corr)} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    print(run_benchmark(), end="")
