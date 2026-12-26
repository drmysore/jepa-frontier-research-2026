"""Tests for Phys-JEPA physics-informed JEPA world model."""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

from jepa_frontier.phys_jepa import (
    PhysJEPA,
    PhysJEPAConfig,
    evaluate_phys_jepa,
    run_benchmark,
    simulate_harmonic_oscillator,
    simulate_pendulum,
    train_phys_jepa,
    true_hamiltonian,
)
from jepa_frontier.sigreg import SIGReg


def test_leapfrog_conserves_energy_clean_trajectories() -> None:
    ho = simulate_harmonic_oscillator(n_traj=16, n_steps=40, dt=0.1, obs_noise=0.0, seed=1)
    ho_drift = (ho.energy - ho.energy[:, :1]).abs().max().item()
    assert ho_drift < 0.03

    pend = simulate_pendulum(n_traj=16, n_steps=40, dt=0.1, obs_noise=0.0, seed=2)
    pend_drift = (pend.energy - pend.energy[:, :1]).abs().max().item()
    assert pend_drift < 0.03

    recomputed = true_hamiltonian(pend.states.numpy(), system="pendulum")
    assert np.allclose(recomputed, pend.energy.numpy(), atol=1e-5)


def test_pixel_observations_shape_and_noise() -> None:
    ho_px = simulate_harmonic_oscillator(
        n_traj=8, n_steps=10, obs_mode="pixel", img_size=8, obs_noise=0.02, seed=3
    )
    assert ho_px.obs.shape == (8, 10, 2 * 8 * 8)
    assert torch.isfinite(ho_px.obs).all()

    pend_px = simulate_pendulum(
        n_traj=8, n_steps=10, obs_mode="pixel", img_size=8, obs_noise=0.02, seed=4
    )
    assert pend_px.obs.shape == (8, 10, 2 * 8 * 8)
    assert torch.isfinite(pend_px.obs).all()

    with pytest.raises(ValueError, match="separatrix"):
        simulate_pendulum(n_traj=4, n_steps=8, energy_range=(0.5, 2.5))


def test_phys_jepa_reuses_sigreg_and_ablation_switches() -> None:
    cfg_full = PhysJEPAConfig(obs_dim=2, latent_dim=8, hidden_dim=32, horizon=4, num_slices=32)
    model = PhysJEPA(cfg_full)
    assert isinstance(model.sigreg, SIGReg)

    ho = simulate_harmonic_oscillator(n_traj=12, n_steps=10, seed=5)
    out = model.compute_loss(ho.obs[:, :5, :], generator=torch.Generator().manual_seed(0))
    for key in ("loss", "pred_loss", "sigreg_loss", "ham_loss", "ham_var_loss"):
        assert key in out
        assert torch.isfinite(out[key])

    cfg_base = PhysJEPAConfig(
        obs_dim=2,
        latent_dim=8,
        hidden_dim=32,
        horizon=4,
        sigreg_weight=0.0,
        hamiltonian_weight=0.0,
        energy_var_weight=0.0,
    )
    base_model = PhysJEPA(cfg_base)
    out_base = base_model.compute_loss(ho.obs[:, :5, :])
    assert out_base["sigreg_loss"].item() == 0.0
    assert out_base["ham_loss"].item() == 0.0
    assert out_base["ham_var_loss"].item() == 0.0


def test_phys_jepa_beats_unconstrained_collapse_on_harmonic_oscillator() -> None:
    train_data = simulate_harmonic_oscillator(n_traj=96, n_steps=24, obs_noise=0.04, seed=10)
    test_data = simulate_harmonic_oscillator(n_traj=48, n_steps=24, obs_noise=0.04, seed=110)

    torch.manual_seed(7)
    base = PhysJEPA(
        PhysJEPAConfig(
            obs_dim=2,
            latent_dim=10,
            hidden_dim=48,
            horizon=4,
            sigreg_weight=0.0,
            hamiltonian_weight=0.0,
            energy_var_weight=0.0,
            num_slices=32,
        )
    )
    train_phys_jepa(base, train_data.obs, steps=320, batch_size=48, lr=3e-3, seed=13)
    m_base = evaluate_phys_jepa(base, train_data, test_data, variant="unconstrained", rollout_steps=5)

    torch.manual_seed(7)
    phys = PhysJEPA(
        PhysJEPAConfig(
            obs_dim=2,
            latent_dim=10,
            hidden_dim=48,
            horizon=4,
            sigreg_weight=0.05,
            hamiltonian_weight=0.4,
            energy_var_weight=0.5,
            num_slices=32,
        )
    )
    train_phys_jepa(phys, train_data.obs, steps=320, batch_size=48, lr=3e-3, seed=13)
    m_phys = evaluate_phys_jepa(phys, train_data, test_data, variant="phys_jepa", rollout_steps=5)

    assert m_phys.effective_rank > m_base.effective_rank
    assert m_phys.state_probe_r2 > 0.90
    assert m_phys.state_probe_r2 > m_base.state_probe_r2
    assert m_phys.rollout_state_rmse < m_base.rollout_state_rmse
    assert np.isfinite(m_phys.energy_drift_latent)
    assert m_phys.energy_drift_latent < 0.35


def test_run_benchmark_markdown_contract() -> None:
    report = run_benchmark()
    assert isinstance(report, str)
    assert "CPU synthetic" in report
    assert "harmonic_oscillator" in report
    assert "pendulum" in report
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    for h in headings:
        assert re.match(r"^### ", h), f"Expected only ### headings, got: {h!r}"
