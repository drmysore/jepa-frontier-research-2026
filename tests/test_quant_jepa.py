"""Tests for Quant-JEPA latent regime-representation module."""

from __future__ import annotations

import os
import re

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

from jepa_frontier.quant_jepa import (
    QuantJEPA,
    QuantJEPAConfig,
    REGIME_NAMES,
    evaluate_suite,
    macro_ovr_auroc,
    run_benchmark,
    simulate_random_walk_returns,
    simulate_regime_switching_returns,
)
from jepa_frontier.sigreg import SIGReg


def test_chronological_split_and_embargo_no_leakage() -> None:
    rs = simulate_regime_switching_returns(total_steps=1600, window_size=20, seed=0)
    assert not rs.is_random_walk
    assert rs.windows.shape[1] == 20
    assert rs.test_start - rs.train_end >= 20
    assert set(np.unique(rs.regimes)) == {0, 1, 2, 3}
    assert len(REGIME_NAMES) == 4

    rw = simulate_random_walk_returns(total_steps=1600, window_size=20, seed=7)
    assert rw.is_random_walk
    assert rw.test_start - rw.train_end >= 20
    assert np.all(rw.regimes == -1)


def test_quant_jepa_reuses_sigreg() -> None:
    model = QuantJEPA(QuantJEPAConfig(window_size=16, embed_dim=8, hidden_dim=32, num_slices=16))
    assert isinstance(model.sigreg, SIGReg)
    x = torch.randn(10, 16)
    out = model.compute_loss(x, x, generator=torch.Generator().manual_seed(0))
    for key in ("loss", "pred_loss", "sigreg_loss"):
        assert key in out
        assert torch.isfinite(out[key])


def test_macro_ovr_auroc_exact_cases() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    perfect = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.05, 0.9, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.1, 0.1, 0.8],
        ]
    )
    assert np.isclose(macro_ovr_auroc(y, perfect, 3), 1.0)
    tied = np.full((6, 3), 1.0 / 3.0)
    assert np.isclose(macro_ovr_auroc(y, tied, 3), 0.5)


def test_regime_switching_and_honest_random_walk_control() -> None:
    rs = simulate_regime_switching_returns(total_steps=4800, window_size=24, seed=0)
    rs_metrics = {m.method: m for m in evaluate_suite("rs", rs, train_steps=320, seed=0)}

    jepa = rs_metrics["quant_jepa"]
    raw_lin = rs_metrics["raw_linear"]
    uncon = rs_metrics["unconstrained_jepa"]

    assert jepa.effective_rank > uncon.effective_rank
    assert jepa.regime_auroc > 0.75
    assert jepa.regime_auroc > raw_lin.regime_auroc

    rw = simulate_random_walk_returns(total_steps=4800, window_size=24, seed=123)
    rw_metrics = {m.method: m for m in evaluate_suite("rw", rw, train_steps=320, seed=1)}
    rw_jepa = rw_metrics["quant_jepa"]
    assert np.isnan(rw_jepa.regime_acc)
    assert np.isnan(rw_jepa.regime_auroc)
    assert rw_jepa.return_r2 < 0.05
    assert 0.42 <= rw_jepa.return_dir_acc <= 0.58


def test_run_benchmark_markdown_and_disclaimer() -> None:
    report = run_benchmark()
    assert isinstance(report, str)
    assert "Not financial advice" in report
    assert "synthetic CPU" in report
    assert "pure_random_walk_control" in report
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    for h in headings:
        assert re.match(r"^### ", h), f"Expected only ### headings, got: {h!r}"
