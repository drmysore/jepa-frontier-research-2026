"""End-to-end verification tests for jepa_frontier.pipeline."""

from __future__ import annotations

import math
import time

import torch

from jepa_frontier.d_jepa import DJEPARescorer
from jepa_frontier.env import MultiTimescalePointMassEnv
from jepa_frontier.lewm import LeWorldModel
from jepa_frontier.pipeline import run_jepa_world_model_pipeline
from jepa_frontier.t2g_lrc import TimeToGoalMetric


def test_end_to_end_pipeline_metrics_and_alignment() -> None:
    t0 = time.perf_counter()
    result = run_jepa_world_model_pipeline()
    elapsed = time.perf_counter() - t0

    assert elapsed < 20.0, f"Pipeline exceeded 20s CPU budget: {elapsed:.2f}s"

    expected_keys = {
        "config",
        "env",
        "model",
        "t2g_metric",
        "rescorer",
        "lewm_history",
        "t2g_history",
        "djepa_history",
        "effective_rank",
        "probe_pos_r2",
        "probe_r2_by_name",
        "lrc_h1",
        "lrc_h5",
        "lrc_curve",
        "l2_temporal_acc",
        "t2g_temporal_acc",
        "native_gap",
        "aligned_gap",
        "planning",
    }
    assert expected_keys.issubset(result.keys())

    assert isinstance(result["env"], MultiTimescalePointMassEnv)
    assert isinstance(result["model"], LeWorldModel)
    assert isinstance(result["t2g_metric"], TimeToGoalMetric)
    assert isinstance(result["rescorer"], DJEPARescorer)

    for key in (
        "effective_rank",
        "probe_pos_r2",
        "lrc_h1",
        "lrc_h5",
        "l2_temporal_acc",
        "t2g_temporal_acc",
    ):
        val = result[key]
        assert math.isfinite(val), f"{key} is not finite: {val}"

    assert len(result["lrc_curve"]) == 5
    assert all(math.isfinite(v) for v in result["lrc_curve"])
    assert 0.0 <= result["l2_temporal_acc"] <= 1.0
    assert 0.0 <= result["t2g_temporal_acc"] <= 1.0

    # Non-collapse and linear physical-state recoverability
    assert result["effective_rank"] > 6.0
    assert result["probe_pos_r2"] > 0.85

    # Decision-local alignment metrics
    native_gap = result["native_gap"]
    aligned_gap = result["aligned_gap"]
    gap_keys = {
        "global_spearman",
        "top_k_spearman",
        "gap",
        "top_1_regret",
        "optimal_rate",
        "success_rate",
        "top_k_inversion_rate",
        "top_k",
    }
    assert gap_keys.issubset(native_gap.keys())
    assert gap_keys.issubset(aligned_gap.keys())
    for k in gap_keys:
        assert math.isfinite(float(native_gap[k]))
        assert math.isfinite(float(aligned_gap[k]))
    assert aligned_gap["top_1_regret"] <= native_gap["top_1_regret"]

    # Closed-loop planning comparison
    planning = result["planning"]
    plan_keys = {
        "initial_distance",
        "random_action_distance",
        "lewm_cem_distance",
        "djepa_cem_distance",
    }
    assert set(planning.keys()) == plan_keys
    for k, v in planning.items():
        assert math.isfinite(v) and v >= 0.0, f"Invalid planning metric {k}={v}"

    assert planning["lewm_cem_distance"] < planning["initial_distance"]
    assert planning["djepa_cem_distance"] < planning["initial_distance"]


def test_end_to_end_pipeline_determinism() -> None:
    r1 = run_jepa_world_model_pipeline(
        seed=3, train_episodes=16, eval_episodes=8, horizon=6, lewm_steps=6, t2g_steps=10, djepa_epochs=5
    )
    r2 = run_jepa_world_model_pipeline(
        seed=3, train_episodes=16, eval_episodes=8, horizon=6, lewm_steps=6, t2g_steps=10, djepa_epochs=5
    )
    assert math.isclose(r1["effective_rank"], r2["effective_rank"], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(r1["probe_pos_r2"], r2["probe_pos_r2"], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(r1["lrc_h1"], r2["lrc_h1"], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(
        r1["native_gap"]["top_1_regret"], r2["native_gap"]["top_1_regret"], rel_tol=0.0, abs_tol=1e-6
    )
    assert math.isclose(
        r1["aligned_gap"]["top_1_regret"], r2["aligned_gap"]["top_1_regret"], rel_tol=0.0, abs_tol=1e-6
    )
    assert r1["planning"] == r2["planning"]
    assert torch.allclose(
        r1["model"].encoder.head[-1].weight, r2["model"].encoder.head[-1].weight
    )
