"""Quickstart: Train -> Diagnose -> Align -> Plan JEPA pipeline on CPU.

Run:
    PYTHONPATH=src python examples/quickstart.py
"""

from __future__ import annotations

import time

from jepa_frontier.pipeline import run_jepa_world_model_pipeline


def main() -> None:
    t0 = time.perf_counter()
    res = run_jepa_world_model_pipeline()
    elapsed = time.perf_counter() - t0

    ng = res["native_gap"]
    ag = res["aligned_gap"]
    plan = res["planning"]

    rows = [
        ("Runtime (s)", f"{elapsed:.2f}"),
        ("Effective rank", f"{res['effective_rank']:.2f}"),
        ("Position probe R^2", f"{res['probe_pos_r2']:.4f}"),
        ("LRC h=1 / h=5", f"{res['lrc_h1']:.4f} / {res['lrc_h5']:.4f}"),
        ("Temporal acc (L2)", f"{res['l2_temporal_acc']:.4f}"),
        ("Temporal acc (T2G)", f"{res['t2g_temporal_acc']:.4f}"),
        ("Top-k Spearman (native)", f"{ng['top_k_spearman']:.4f}"),
        ("Top-k Spearman (D-JEPA)", f"{ag['top_k_spearman']:.4f}"),
        ("Top-1 regret (native)", f"{ng['top_1_regret']:.4f}"),
        ("Top-1 regret (D-JEPA)", f"{ag['top_1_regret']:.4f}"),
        ("Closed-loop dist: initial", f"{plan['initial_distance']:.4f}"),
        ("Closed-loop dist: random", f"{plan['random_action_distance']:.4f}"),
        ("Closed-loop dist: LeWM CEM", f"{plan['lewm_cem_distance']:.4f}"),
        ("Closed-loop dist: D-JEPA CEM", f"{plan['djepa_cem_distance']:.4f}"),
    ]

    print("JEPA End-to-End Pipeline Summary")
    print("-" * 46)
    for label, value in rows:
        print(f"{label:<30} {value:>15}")


if __name__ == "__main__":
    main()
