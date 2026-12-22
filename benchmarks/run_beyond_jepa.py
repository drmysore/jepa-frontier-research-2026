"""Reproducible CPU benchmark suite for Wave 4 / Beyond-JEPA innovations.

Runs all four head-to-head ablations under deterministic seeds on CPU:
  1. Flow-JEPA (arXiv:2608.29029) vs. LeWorldModel under clean & OOD visual distractors
  2. S-JEPA (arXiv:2611.09302) & MoP-JEPA (arXiv:2607.05238) vs. Deterministic JEPA on
     multimodal branching (defeating The JEPA Paradox, arXiv:2607.23531)
  3. Semigroup-JEPA (arXiv:2609.10464) + Fork-JEPA + Causal-JEPA (arXiv:2602.11389) vs.
     Standard 1-Step JEPA on rollout drift, semigroup associativity, and action ranking
  4. OmniFlow-WM (Unified Beyond-JEPA) vs. Deterministic JEPA & single-mechanism ablations
     across all four axes simultaneously (multimodal, OOD, long-horizon planning, uncertainty)
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import time
import torch

from jepa_frontier.beyond_jepa import (
    benchmark_flow_jepa_vs_lewm,
    benchmark_multimodal_jepa_paradox,
    benchmark_semigroup_fork_vs_standard,
    run_omniflow_ablation_suite,
)


def _to_serializable(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return float(obj)


def run_all_beyond_jepa(seed: int = 42, save_json: Path | None = None) -> dict[str, object]:
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    print("[1/4] Running Flow-JEPA vs. LeWorldModel (Clean & OOD Distractors)...")
    t0 = time.perf_counter()
    flow_res = benchmark_flow_jepa_vs_lewm(seed=seed)
    flow_elapsed = time.perf_counter() - t0
    print(f"      Done in {flow_elapsed:.2f}s")

    print("[2/4] Running S-JEPA & MoP-JEPA vs. Deterministic JEPA (Multimodal JEPA Paradox)...")
    t0 = time.perf_counter()
    mop_res = benchmark_multimodal_jepa_paradox(seed=seed)
    mop_elapsed = time.perf_counter() - t0
    print(f"      Done in {mop_elapsed:.2f}s")

    print("[3/4] Running Semigroup-JEPA + Fork-JEPA + Causal-JEPA vs. 1-Step JEPA...")
    t0 = time.perf_counter()
    sg_res = benchmark_semigroup_fork_vs_standard(seed=seed)
    sg_elapsed = time.perf_counter() - t0
    print(f"      Done in {sg_elapsed:.2f}s")

    print("[4/4] Running OmniFlow-WM Unified 4-Axis Beyond-JEPA Ablation Suite...")
    t0 = time.perf_counter()
    omni_res = run_omniflow_ablation_suite(seed=seed)
    omni_elapsed = time.perf_counter() - t0
    print(f"      Done in {omni_elapsed:.2f}s")

    total_elapsed = time.perf_counter() - t_start
    payload = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "seed": seed,
            "total_elapsed_s": round(total_elapsed, 2),
        },
        "flow_jepa": _to_serializable(flow_res),
        "stochastic_mop_jepa": _to_serializable(mop_res),
        "semigroup_fork_jepa": _to_serializable(sg_res),
        "omniflow_wm": _to_serializable(omni_res),
        "timings_s": {
            "flow_jepa": round(flow_elapsed, 2),
            "stochastic_mop_jepa": round(mop_elapsed, 2),
            "semigroup_fork_jepa": round(sg_elapsed, 2),
            "omniflow_wm": round(omni_elapsed, 2),
            "total": round(total_elapsed, 2),
        },
    }

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved measured Beyond-JEPA results to {save_json} (total {total_elapsed:.2f}s)")

    return payload


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "beyond_jepa_results.json"
    run_all_beyond_jepa(seed=42, save_json=out_path)
