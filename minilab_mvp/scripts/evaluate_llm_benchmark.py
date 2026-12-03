"""Multi-seed quantitative benchmark comparing Deterministic BO, Local Scientist, Gemini 4, and Real Nature 2021 HTE data."""

from __future__ import annotations

import argparse
import copy
import json
import os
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

from env.multimodal import MultimodalAssayGenerator
from env.wetlab_oracle import create_oracle
from models.generative_world_model import MultimodalGenerativeWorldModel
from scripts.run_llm_loop import run_llm_experiment
from scripts.run_loop import _generate_test_grid, load_config, run_experiment


def _evaluate_multimodal_for_run(
    cfg: dict[str, Any],
    seed: int,
    n_train_probe: int = 36,
) -> dict[str, float]:
    """Measure CNN+1D-Conv Physics-Informed World Model RMSE and physics compliance."""
    bounds = np.asarray(cfg["domain"]["bounds"], dtype=float)
    oracle = create_oracle(scenario=cfg["oracle"]["scenario"], seed=seed)
    gen = MultimodalAssayGenerator(physics=oracle.physics, seed=seed)

    rng = np.random.default_rng(seed + 777)
    X_train = rng.uniform(0.0, 1.0, size=(n_train_probe, 3))
    y_train = oracle.evaluate_clean(X_train) + rng.normal(0.0, 0.06, size=n_train_probe)
    s_tr, p_tr, i_tr = gen.measure_batch_multimodal(X_train)

    X_test = _generate_test_grid(int(cfg["loop"]["n_test_points"]), bounds)
    s_te, p_te, i_te = gen.evaluate_clean_multimodal(X_test)

    gwm = MultimodalGenerativeWorldModel(z_dim=8, seed=seed)
    gwm.fit_online(X_train, s_tr, p_tr, y_train, images=i_tr, epochs=35)
    s_rmse, p_rmse, i_rmse = gwm.evaluate_multimodal_rmse(X_test, s_te, p_te, i_te)

    reh = gwm.rehearse(np.array([0.75, 0.25, 0.70]), n_samples=8)
    pm = reh["physics_metrics"]
    return {
        "spectrum_rmse": s_rmse,
        "process_rmse": p_rmse,
        "image_rmse": i_rmse,
        "t0_boundary_error": float(pm["t0_boundary_error"]),
        "non_negativity_violation": float(pm["non_negativity_violation"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 multi-seed LLM & Real-Dataset benchmark.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--sessions", type=int, default=15)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--gemini-model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    base_cfg["loop"]["n_sessions"] = int(args.sessions)
    seed_list = [args.base_seed + i for i in range(args.seeds)]
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")

    rows: list[dict[str, Any]] = []
    all_details: dict[str, Any] = {}

    # 1) Deterministic BO + Evolution (Synthetic)
    det_runs = []
    det_mm = []
    for s in seed_list:
        det_runs.append(run_experiment(copy.deepcopy(base_cfg), seed=s, verbose=False))
        det_mm.append(_evaluate_multimodal_for_run(base_cfg, seed=s))

    # 2) Local Scientist + Dynamic Hyp (Synthetic)
    loc_runs = []
    loc_mm = []
    for s in seed_list:
        loc_runs.append(
            run_llm_experiment(copy.deepcopy(base_cfg), seed=s, n_sessions=args.sessions, mode="local", verbose=False)
        )
        loc_mm.append(_evaluate_multimodal_for_run(base_cfg, seed=s))

    # 3) Local Scientist on Real Nature 2021 Direct Arylation
    real_cfg = copy.deepcopy(base_cfg)
    real_cfg["oracle"]["scenario"] = "real_direct_arylation"
    real_runs = []
    real_mm = []
    for s in seed_list:
        real_runs.append(
            run_llm_experiment(copy.deepcopy(real_cfg), seed=s, n_sessions=args.sessions, mode="local", verbose=False)
        )
        real_mm.append(_evaluate_multimodal_for_run(real_cfg, seed=s))

    groups: list[tuple[str, list[dict[str, Any]], list[dict[str, float]], str]] = [
        ("Deterministic BO (Synthetic)", det_runs, det_mm, "executed"),
        ("Local Scientist (Synthetic)", loc_runs, loc_mm, "executed"),
        ("Local Scientist (Real Nature 2021)", real_runs, real_mm, "executed"),
    ]

    # 4) Gemini 4 Scientist (only if API key is provided)
    if api_key:
        gem_runs = [
            run_llm_experiment(
                copy.deepcopy(base_cfg),
                seed=s,
                n_sessions=args.sessions,
                mode="gemini",
                model=args.gemini_model,
                api_key=api_key,
                verbose=False,
            )
            for s in seed_list
        ]
        gem_mm = [_evaluate_multimodal_for_run(base_cfg, seed=s) for s in seed_list]
        groups.append((f"Gemini 4 ({args.gemini_model})", gem_runs, gem_mm, "executed"))
    else:
        rows.append(
            {
                "method": f"Gemini 4 ({args.gemini_model})",
                "status": "SKIPPED (GEMINI_API_KEY not set)",
                "n_seeds": 0,
                "final_rmse_mean": float("nan"),
                "final_regret_mean": float("nan"),
                "drift_rmse_mean": float("nan"),
                "in_silico_rehearsals_mean": float("nan"),
                "spectrum_rmse_mean": float("nan"),
                "process_rmse_mean": float("nan"),
                "image_rmse_mean": float("nan"),
                "t0_boundary_error_mean": float("nan"),
            }
        )

    for name, runs, mm_list, status in groups:
        rmses = [r["summary"]["final_test_rmse"] for r in runs]
        regrets = [r["summary"]["final_simple_regret"] for r in runs]
        drifts = [r["summary"]["drift_rmse"] for r in runs]
        rehs = [r["summary"].get("total_in_silico_rehearsals", 0) for r in runs]

        rows.append(
            {
                "method": name,
                "status": status,
                "n_seeds": len(runs),
                "final_rmse_mean": float(np.mean(rmses)),
                "final_regret_mean": float(np.mean(regrets)),
                "drift_rmse_mean": float(np.mean(drifts)),
                "in_silico_rehearsals_mean": float(np.mean(rehs)),
                "spectrum_rmse_mean": float(np.mean([m["spectrum_rmse"] for m in mm_list])),
                "process_rmse_mean": float(np.mean([m["process_rmse"] for m in mm_list])),
                "image_rmse_mean": float(np.mean([m["image_rmse"] for m in mm_list])),
                "t0_boundary_error_mean": float(np.mean([m["t0_boundary_error"] for m in mm_list])),
            }
        )
        all_details[name] = {
            "summaries": [r["summary"] for r in runs],
            "multimodal": mm_list,
        }

    df = pd.DataFrame(rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "llm_benchmark_summary.csv"
    json_path = out_dir / "llm_benchmark_summary.json"
    fig_path = out_dir / "llm_benchmark_comparison.png"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": rows, "details": all_details}, f, indent=2, ensure_ascii=False)

    # 2-panel comparison figure
    exec_df = df[df["status"] == "executed"].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    x = np.arange(len(exec_df))
    w = 0.35

    axes[0].bar(x - w / 2, exec_df["final_rmse_mean"], width=w, color="#1b9e77", label="Final Test RMSE")
    axes[0].bar(x + w / 2, exec_df["final_regret_mean"], width=w, color="#e7298a", label="Simple Regret")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(exec_df["method"], rotation=15, ha="right", fontsize=8)
    axes[0].set_title("Closed-Loop Accuracy & Optimization (Synthetic vs Real Nature 2021)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    w3 = 0.25
    axes[1].bar(x - w3, exec_df["spectrum_rmse_mean"], width=w3, color="#386cb0", label="Spectrum RMSE")
    axes[1].bar(x, exec_df["process_rmse_mean"], width=w3, color="#7570b3", label="Process RMSE")
    axes[1].bar(x + w3, exec_df["image_rmse_mean"], width=w3, color="#d95f02", label="Image RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(exec_df["method"], rotation=15, ha="right", fontsize=8)
    axes[1].set_title("CNN+1D-Conv Physics-Informed Generative World Model")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Phase 4 Quantitative Benchmark Summary ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved: {csv_path}\nSaved: {json_path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
