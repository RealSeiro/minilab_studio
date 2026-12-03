"""Baseline & ablation comparison across multiple seeds."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_loop import load_config, run_experiment


def build_benchmark_configs(base_cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Construct the 6 experimental conditions (full system, ablations, and null control)."""
    # 1. Full Self-Evolving Lab
    c_full = copy.deepcopy(base_cfg)

    # 2. Fast Loop Only (No Structural Revision)
    c_fast_only = copy.deepcopy(base_cfg)
    c_fast_only["evolution"]["use_structural_revision"] = False

    # 3. No Falsification (Optimization Slots Only)
    c_no_fals = copy.deepcopy(base_cfg)
    c_no_fals["loop"]["n_opt_slots"] = int(base_cfg["loop"]["batch_size"])
    c_no_fals["loop"]["n_fals_slots"] = 0

    # 4. No Drift Filter
    c_no_drift = copy.deepcopy(base_cfg)
    c_no_drift["disable_drift_filter"] = True

    # 5. Naive Gaussian (No Defense: Gaussian GP, Gaussian evidence, no RepGate, no Drift Filter)
    c_naive = copy.deepcopy(base_cfg)
    c_naive["residual_model"]["kind"] = "gaussian_gp"
    c_naive["evolution"]["evidence_likelihood"] = "gaussian"
    c_naive["evolution"]["use_replication_gate"] = False
    c_naive["disable_drift_filter"] = True

    # 6. Null Control (True = M0 + realistic noise/outliers/drift)
    c_null = copy.deepcopy(base_cfg)
    c_null["oracle"]["scenario"] = "well_specified_null"

    return [
        ("Full Self-Evolving Lab", c_full),
        ("Fast Loop Only (No Revision)", c_fast_only),
        ("No Falsification (Opt Only)", c_no_fals),
        ("No Drift Filter", c_no_drift),
        ("Naive Gaussian (No Defense)", c_naive),
        ("Null Control (True=M0)", c_null),
    ]


def plot_baseline_comparison(
    all_runs: dict[str, list[dict[str, Any]]],
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 4-panel multi-seed baseline comparison chart."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
    colors = {
        "Full Self-Evolving Lab": "#1b9e77",
        "Fast Loop Only (No Revision)": "#386cb0",
        "No Falsification (Opt Only)": "#7570b3",
        "No Drift Filter": "#e6ab02",
        "Naive Gaussian (No Defense)": "#d95f02",
        "Null Control (True=M0)": "#666666",
    }

    misspec_names = [name for name in all_runs if name != "Null Control (True=M0)"]

    # Panel 1: Test RMSE trajectories
    ax = axes[0, 0]
    for name in misspec_names:
        runs = all_runs[name]
        sessions = [h["session_id"] for h in runs[0]["history"]]
        mat = np.asarray([[h["test_rmse"] for h in r["history"]] for r in runs], dtype=float)
        mean = np.mean(mat, axis=0)
        se = np.std(mat, axis=0) / np.sqrt(len(runs))
        c = colors[name]
        ax.plot(sessions, mean, label=name, color=c, linewidth=2.0)
        ax.fill_between(sessions, mean - se, mean + se, color=c, alpha=0.15)
    ax.set_title("Test RMSE Trajectory (Mean ± SE)")
    ax.set_xlabel("Session")
    ax.set_ylabel("Held-Out Test RMSE")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Simple Regret trajectories
    ax = axes[0, 1]
    for name in misspec_names:
        runs = all_runs[name]
        sessions = [h["session_id"] for h in runs[0]["history"]]
        mat = np.asarray([[h["simple_regret"] for h in r["history"]] for r in runs], dtype=float)
        mean = np.mean(mat, axis=0)
        se = np.std(mat, axis=0) / np.sqrt(len(runs))
        c = colors[name]
        ax.plot(sessions, mean, label=name, color=c, linewidth=2.0)
        ax.fill_between(sessions, mean - se, mean + se, color=c, alpha=0.15)
    ax.set_title("Simple Regret Trajectory (Mean ± SE)")
    ax.set_xlabel("Session")
    ax.set_ylabel("Simple Regret")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Final RMSE & Regret bars
    ax = axes[1, 0]
    sub = summary_df[summary_df["method"] != "Null Control (True=M0)"].reset_index(drop=True)
    x_pos = np.arange(len(sub))
    w = 0.36
    ax.bar(x_pos - w / 2, sub["final_rmse_mean"], width=w, yerr=sub["final_rmse_se"], capsize=3, color="#1b9e77", label="Final Test RMSE")
    ax.bar(x_pos + w / 2, sub["final_regret_mean"], width=w, yerr=sub["final_regret_se"], capsize=3, color="#e7298a", label="Final Simple Regret")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sub["method"], rotation=20, ha="right", fontsize=8)
    ax.set_title("Final Accuracy & Optimization Regret")
    ax.set_ylabel("Error / Regret")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Exact Recovery Rate vs Spurious Revision Rate (including Null Control)
    ax = axes[1, 1]
    x_all = np.arange(len(summary_df))
    ax.bar(
        x_all - w / 2,
        100.0 * summary_df["exact_recovery_rate"],
        width=w,
        color="#386cb0",
        label="Exact Mechanism Recovery (%)",
    )
    ax.bar(
        x_all + w / 2,
        100.0 * summary_df["spurious_revision_rate"],
        width=w,
        color="#d95f02",
        label="Spurious / Wrong Revision (%)",
    )
    ax.set_xticks(x_all)
    ax.set_xticklabels(summary_df["method"], rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_title("Structural Discovery & False-Revision Defense")
    ax.set_ylabel("Percentage of Seeds (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Self-Evolving Virtual Lab — Baseline & Ablation Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Self-Evolving Virtual Lab against baselines.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to base YAML config.",
    )
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds per method.")
    parser.add_argument("--base-seed", type=int, default=42, help="Starting random seed.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for CSV, JSON, and comparison plot.",
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    benchmarks = build_benchmark_configs(base_cfg)
    seed_list = [args.base_seed + i for i in range(args.seeds)]

    all_runs: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for name, method_cfg in benchmarks:
        print(f"Running [{name}] across {len(seed_list)} seeds: {seed_list} ...", flush=True)
        runs = [run_experiment(method_cfg, seed=s, verbose=False) for s in seed_list]
        all_runs[name] = runs

        rmses = np.asarray([r["summary"]["final_test_rmse"] for r in runs], dtype=float)
        regrets = np.asarray([r["summary"]["final_simple_regret"] for r in runs], dtype=float)
        drift_rmses = np.asarray([r["summary"]["drift_rmse"] for r in runs], dtype=float)
        exact_rec = np.asarray([1.0 if r["summary"]["exact_mechanism_recovery"] else 0.0 for r in runs], dtype=float)
        both_rec = np.asarray([1.0 if r["summary"]["both_true_discovered"] else 0.0 for r in runs], dtype=float)
        revs = np.asarray([r["summary"]["n_revisions"] for r in runs], dtype=float)
        dismissed = np.asarray([r["summary"]["n_dismissed"] for r in runs], dtype=float)

        spurious = []
        for r in runs:
            true_set = set(r["summary"]["true_edits"])
            final_set = set(r["summary"]["final_active_edits"])
            has_spurious = len(final_set - true_set) > 0
            spurious.append(1.0 if has_spurious else 0.0)
        spurious_arr = np.asarray(spurious, dtype=float)

        first_rev_sessions = [
            r["summary"]["first_revision_session"]
            for r in runs
            if r["summary"]["first_revision_session"] is not None
        ]
        both_sessions = [
            max(
                r["summary"]["discovery_session_hill"] or 0,
                r["summary"]["discovery_session_interaction"] or 0,
            )
            for r in runs
            if r["summary"]["both_true_discovered"]
        ]

        rows.append(
            {
                "method": name,
                "n_seeds": len(runs),
                "final_rmse_mean": float(np.mean(rmses)),
                "final_rmse_se": float(np.std(rmses) / np.sqrt(len(runs))),
                "final_regret_mean": float(np.mean(regrets)),
                "final_regret_se": float(np.std(regrets) / np.sqrt(len(runs))),
                "drift_rmse_mean": float(np.mean(drift_rmses)),
                "exact_recovery_rate": float(np.mean(exact_rec)),
                "both_true_rate": float(np.mean(both_rec)),
                "spurious_revision_rate": float(np.mean(spurious_arr)),
                "avg_revisions": float(np.mean(revs)),
                "avg_dismissed_outliers": float(np.mean(dismissed)),
                "mean_first_rev_session": float(np.mean(first_rev_sessions)) if first_rev_sessions else float("nan"),
                "mean_both_discovered_session": float(np.mean(both_sessions)) if both_sessions else float("nan"),
            }
        )

    summary_df = pd.DataFrame(rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "baseline_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    json_path = out_dir / "baseline_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": rows,
                "per_seed": {
                    name: [r["summary"] for r in runs]
                    for name, runs in all_runs.items()
                },
            },
            f,
            indent=2,
        )

    fig_path = out_dir / "baseline_comparison.png"
    plot_baseline_comparison(all_runs, summary_df, fig_path)

    print("\n=== Baseline & Ablation Summary ===")
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
