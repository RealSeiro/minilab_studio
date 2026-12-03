"""Main RSI closed-loop execution script for Self-Evolving Virtual Laboratory."""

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
import yaml
from scipy.stats import qmc

# Ensure project root is on sys.path when invoked as `python scripts/run_loop.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.selector import DualPurposeSelector
from env.wetlab_oracle import create_oracle
from evolution.evidence import SequentialEvidenceTracker
from evolution.revision_gate import RevisionGate
from models.base_physics import BasePhysicsModel
from models.drift_filter import NoOpDriftFilter, SessionDriftFilter
from models.residual_gp import create_residual_model
from models.world_model import VirtualLabWorldModel


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _generate_init_design(
    n_points: int,
    bounds: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate Session 0 space-filling Latin Hypercube design in domain bounds."""
    sampler = qmc.LatinHypercube(d=bounds.shape[0], seed=seed + 5_003)
    unit_pts = sampler.random(n=n_points)
    return bounds[:, 0] + unit_pts * (bounds[:, 1] - bounds[:, 0])


def _generate_test_grid(n_points: int, bounds: np.ndarray) -> np.ndarray:
    """Generate fixed held-out evaluation grid shared across all runs."""
    rng = np.random.default_rng(99_991)
    unit_pts = rng.uniform(0.0, 1.0, size=(n_points, bounds.shape[0]))
    return bounds[:, 0] + unit_pts * (bounds[:, 1] - bounds[:, 0])


def run_experiment(
    cfg: dict[str, Any],
    seed: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one complete closed-loop RSI experiment and return full trace + summary."""
    cfg = copy.deepcopy(cfg)
    run_seed = int(cfg.get("seed", 42) if seed is None else seed)

    domain_cfg = cfg["domain"]
    oracle_cfg = cfg["oracle"]
    loop_cfg = cfg["loop"]
    res_cfg = cfg["residual_model"]
    sel_cfg = cfg["selector"]
    evo_cfg = cfg["evolution"]

    bounds = np.asarray(domain_cfg["bounds"], dtype=float)
    x_ref = np.asarray(domain_cfg["reference_point"], dtype=float)

    oracle = create_oracle(
        scenario=oracle_cfg["scenario"],
        reference_point=x_ref,
        obs_noise_std=float(oracle_cfg["obs_noise_std"]),
        outlier_prob=float(oracle_cfg["outlier_prob"]),
        outlier_magnitude_range=tuple(oracle_cfg["outlier_magnitude_range"]),
        ref_outlier_prob=float(oracle_cfg["ref_outlier_prob"]),
        ref_replicates_per_session=int(oracle_cfg["ref_replicates_per_session"]),
        drift_linear_rate=float(oracle_cfg["drift_linear_rate"]),
        drift_sin_amp=float(oracle_cfg["drift_sin_amp"]),
        drift_sin_freq=float(oracle_cfg["drift_sin_freq"]),
        drift_rw_std=float(oracle_cfg["drift_rw_std"]),
        seed=run_seed,
    )

    _, y_opt = oracle.physics.global_optimum()
    X_test = _generate_test_grid(int(loop_cfg["n_test_points"]), bounds)
    y_test_true = oracle.evaluate_clean(X_test)

    if cfg.get("disable_drift_filter", False):
        drift_filter: SessionDriftFilter | NoOpDriftFilter = NoOpDriftFilter(
            certified_ref_value=oracle.certified_reference_value
        )
    else:
        drift_filter = SessionDriftFilter(
            certified_ref_value=oracle.certified_reference_value,
            obs_noise_std=float(oracle_cfg["obs_noise_std"]),
        )

    like = str(evo_cfg.get("evidence_likelihood", "student_t"))
    base_model = BasePhysicsModel(
        active_edits=(),
        df=float(evo_cfg["evidence_df"]),
        scale=float(evo_cfg["evidence_scale"]),
    )
    residual_model = create_residual_model(
        kind=str(res_cfg["kind"]),
        df=float(res_cfg["df"]),
        noise_init=float(res_cfg["noise_init"]),
        prior_std=float(res_cfg["prior_std"]),
    )
    world_model = VirtualLabWorldModel(
        base_model=base_model,
        residual_model=residual_model,
        drift_filter=drift_filter,
        likelihood=like,
    )

    selector = DualPurposeSelector(
        bounds=bounds,
        n_candidates=int(loop_cfg["n_candidates"]),
        acquisition=str(sel_cfg["acquisition"]),
        ucb_beta=float(sel_cfg["ucb_beta"]),
        fals_disagreement_weight=float(sel_cfg["fals_disagreement_weight"]),
        fals_residual_weight=float(sel_cfg["fals_residual_weight"]),
        fals_epistemic_beta=float(sel_cfg["fals_epistemic_beta"]),
        seed=run_seed,
    )

    evidence_tracker = SequentialEvidenceTracker(
        alpha=float(evo_cfg["alpha"]),
        evidence_df=float(evo_cfg["evidence_df"]),
        evidence_scale=float(evo_cfg["evidence_scale"]),
        min_obs_before_alarm=int(evo_cfg["min_obs_before_alarm"]),
        likelihood=like,
    )
    revision_gate = RevisionGate(
        n_replicates=int(evo_cfg["n_replicates"]),
        replicate_residual_threshold=float(evo_cfg["replicate_residual_threshold"]),
        replicate_disagreement_sigma=float(evo_cfg["replicate_disagreement_sigma"]),
        obs_noise_std=float(oracle_cfg["obs_noise_std"]),
        bic_min_improvement=float(evo_cfg["bic_min_improvement"]),
        use_replication_gate=bool(evo_cfg["use_replication_gate"]),
        use_structural_revision=bool(evo_cfg["use_structural_revision"]),
    )

    # Session 0: Calibration
    ref_0 = oracle.measure_reference(0)
    est_drift_0 = world_model.start_session(0, ref_0)
    X_init = _generate_init_design(int(loop_cfg["n_init_points"]), bounds, run_seed)
    init_meas = oracle.measure_batch(X_init, session_id=0)
    world_model.calibrate_initial(init_meas)

    all_tested_X: list[np.ndarray] = [X_init]
    best_true_yield = float(np.max(oracle.evaluate_clean(X_init)))
    n_experiments = len(init_meas)

    history: list[dict[str, Any]] = []
    pred_0 = world_model.predict(X_test)
    history.append(
        {
            "session_id": 0,
            "n_experiments": n_experiments,
            "test_rmse": float(np.sqrt(np.mean((pred_0.mean - y_test_true) ** 2))),
            "base_rmse": float(np.sqrt(np.mean((pred_0.base_mean - y_test_true) ** 2))),
            "best_true_yield_observed": best_true_yield,
            "simple_regret": float(y_opt - best_true_yield),
            "true_drift": float(oracle.get_session_drift(0)),
            "est_drift": float(est_drift_0),
            "drift_error": float(abs(est_drift_0 - oracle.get_session_drift(0))),
            "e_value": 1.0,
            "log_e": 0.0,
            "threshold": float(evidence_tracker.threshold),
            "stage_j": 0,
            "active_edits": list(world_model.base_model.active_edits),
            "gate_state": revision_gate.state,
            "n_opt": 0,
            "n_fals": 0,
            "n_rep": 0,
        }
    )

    n_sessions = int(loop_cfg["n_sessions"])
    batch_size = int(loop_cfg["batch_size"])
    n_opt_slots = int(loop_cfg["n_opt_slots"])
    n_fals_slots = int(loop_cfg["n_fals_slots"])

    for session_id in range(1, n_sessions + 1):
        ref_meas = oracle.measure_reference(session_id)
        est_drift = world_model.start_session(session_id, ref_meas)
        true_drift = oracle.get_session_drift(session_id)

        pending_reps = revision_gate.pending_replicate_requests()
        selected = selector.select_batch(
            world_model=world_model,
            batch_size=batch_size,
            n_opt_slots=n_opt_slots,
            n_fals_slots=n_fals_slots,
            pending_replicates=pending_reps,
        )
        X_batch = np.vstack([s.x for s in selected])
        slot_types = [s.slot_type for s in selected]

        rep_pos = [i for i, st in enumerate(slot_types) if st == "replication"]
        norm_pos = [i for i, st in enumerate(slot_types) if st != "replication"]
        X_normal = X_batch[norm_pos] if norm_pos else np.empty((0, bounds.shape[0]), dtype=float)

        # CRITICAL: build predictable alternative q_t BEFORE y_batch is observed
        q_spec_normal = (
            evidence_tracker.prepare_predictable_alternative(world_model, X_normal)
            if len(X_normal) > 0
            else None
        )

        # Execute Wet-Lab batch
        measurements = oracle.measure_batch(X_batch, session_id=session_id)
        n_experiments += len(measurements)
        all_tested_X.append(X_batch)
        batch_true_y = oracle.evaluate_clean(X_batch)
        best_true_yield = max(best_true_yield, float(np.max(batch_true_y)))

        y_corr_all, gidx_all = world_model.add_observations(measurements, slot_types=slot_types)

        if revision_gate.state == "PENDING_REPLICATION":
            rep_y_corr = [float(y_corr_all[i]) for i in rep_pos]
            rep_gidx = [int(gidx_all[i]) for i in rep_pos]
            curr_snap = evidence_tracker.current_snapshot(world_model.base_model)
            revision_gate.process_round(
                session_id=session_id,
                world_model=world_model,
                evidence_tracker=evidence_tracker,
                snapshot=curr_snap,
                replicate_y_corr=rep_y_corr,
                replicate_global_indices=rep_gidx,
            )
            if norm_pos and q_spec_normal is not None:
                snapshot = evidence_tracker.update(
                    X_new=X_normal,
                    y_corr_new=y_corr_all[norm_pos],
                    global_indices=[gidx_all[i] for i in norm_pos],
                    current_base_model=world_model.base_model,
                    q_spec=q_spec_normal,
                )
            else:
                snapshot = evidence_tracker.current_snapshot(world_model.base_model)
        else:
            if norm_pos and q_spec_normal is not None:
                snapshot = evidence_tracker.update(
                    X_new=X_normal,
                    y_corr_new=y_corr_all[norm_pos],
                    global_indices=[gidx_all[i] for i in norm_pos],
                    current_base_model=world_model.base_model,
                    q_spec=q_spec_normal,
                )
            else:
                snapshot = evidence_tracker.current_snapshot(world_model.base_model)

            revision_gate.process_round(
                session_id=session_id,
                world_model=world_model,
                evidence_tracker=evidence_tracker,
                snapshot=snapshot,
            )

        # Fast Loop GP update
        world_model.fit_fast_loop()

        pred = world_model.predict(X_test)
        test_rmse = float(np.sqrt(np.mean((pred.mean - y_test_true) ** 2)))
        base_rmse = float(np.sqrt(np.mean((pred.base_mean - y_test_true) ** 2)))
        simple_regret = float(y_opt - best_true_yield)

        history.append(
            {
                "session_id": session_id,
                "n_experiments": n_experiments,
                "test_rmse": test_rmse,
                "base_rmse": base_rmse,
                "best_true_yield_observed": best_true_yield,
                "simple_regret": simple_regret,
                "true_drift": float(true_drift),
                "est_drift": float(est_drift),
                "drift_error": float(abs(est_drift - true_drift)),
                "e_value": float(snapshot.e_value),
                "log_e": float(snapshot.log_e),
                "threshold": float(snapshot.threshold),
                "stage_j": int(snapshot.stage_j),
                "active_edits": list(world_model.base_model.active_edits),
                "gate_state": revision_gate.state,
                "n_opt": sum(1 for st in slot_types if st == "optimization"),
                "n_fals": sum(1 for st in slot_types if st == "falsification"),
                "n_rep": len(rep_pos),
            }
        )

        if verbose:
            print(
                f"[Session {session_id:02d}] RMSE={test_rmse:.3f} (Base={base_rmse:.3f}) | "
                f"Regret={simple_regret:.3f} | E={snapshot.e_value:.1f}/{snapshot.threshold:.0f} | "
                f"Drift={est_drift:+.2f}/{true_drift:+.2f} | Edits={list(world_model.base_model.active_edits)}"
            )

    events_serialized = []
    for ev in revision_gate.events:
        events_serialized.append(
            {
                "session_id": ev.session_id,
                "event_type": ev.event_type,
                "stage_j": ev.stage_j,
                "suspect_x": ev.suspect_x.tolist() if ev.suspect_x is not None else None,
                "suspect_orig_residual": ev.suspect_orig_residual,
                "replicate_residuals": list(ev.replicate_residuals),
                "selected_edit": ev.selected_edit,
                "bic_improvement": ev.bic_improvement,
                "e_value": ev.e_value,
                "threshold": ev.threshold,
            }
        )

    true_edits = set(oracle.physics.true_edits)
    final_edits = set(world_model.base_model.active_edits)
    rev_events = [e for e in revision_gate.events if e.event_type == "STRUCTURAL_REVISION"]
    edit_session_map = {e.selected_edit: e.session_id for e in rev_events if e.selected_edit}

    drift_errors = [h["drift_error"] for h in history]
    summary = {
        "seed": run_seed,
        "scenario": oracle_cfg["scenario"],
        "y_opt": float(y_opt),
        "final_test_rmse": history[-1]["test_rmse"],
        "final_base_rmse": history[-1]["base_rmse"],
        "final_simple_regret": history[-1]["simple_regret"],
        "drift_rmse": float(np.sqrt(np.mean(np.square(drift_errors)))),
        "true_edits": list(oracle.physics.true_edits),
        "final_active_edits": list(world_model.base_model.active_edits),
        "exact_mechanism_recovery": final_edits == true_edits,
        "both_true_discovered": true_edits.issubset(final_edits),
        "n_revisions": len(rev_events),
        "n_alarms": sum(1 for e in revision_gate.events if e.event_type == "ALARM"),
        "n_confirmed": sum(1 for e in revision_gate.events if e.event_type == "REPLICATION_CONFIRMED"),
        "n_dismissed": sum(1 for e in revision_gate.events if e.event_type == "REPLICATION_DISMISSED"),
        "first_revision_session": rev_events[0].session_id if rev_events else None,
        "discovery_session_hill": edit_session_map.get("hill_x1"),
        "discovery_session_interaction": edit_session_map.get("interaction_x1_x2"),
        "total_experiments": n_experiments,
    }

    return {
        "summary": summary,
        "history": history,
        "events": events_serialized,
    }


def plot_single_run(result: dict[str, Any], out_path: Path) -> None:
    """Create 4-panel diagnostic figure for a single closed-loop run."""
    history = result["history"]
    events = result["events"]
    sessions = [h["session_id"] for h in history]
    test_rmse = [h["test_rmse"] for h in history]
    base_rmse = [h["base_rmse"] for h in history]
    regret = [h["simple_regret"] for h in history]
    best_yield = [h["best_true_yield_observed"] for h in history]
    y_opt = result["summary"]["y_opt"]
    true_drift = [h["true_drift"] for h in history]
    est_drift = [h["est_drift"] for h in history]
    log_e = [h["log_e"] for h in history]
    log_thresh = [np.log(max(h["threshold"], 1.0)) for h in history]

    rev_sessions = [e["session_id"] for e in events if e["event_type"] == "STRUCTURAL_REVISION"]
    rev_labels = [e["selected_edit"] for e in events if e["event_type"] == "STRUCTURAL_REVISION"]
    dismiss_sessions = [e["session_id"] for e in events if e["event_type"] == "REPLICATION_DISMISSED"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)

    # Panel 1: Test RMSE
    ax = axes[0, 0]
    ax.plot(sessions, base_rmse, "--o", ms=4, color="#d95f02", label="Base Model RMSE")
    ax.plot(sessions, test_rmse, "-s", ms=4, color="#1b9e77", label="World Model RMSE (Base + Fast Loop)")
    for rs, rl in zip(rev_sessions, rev_labels):
        ax.axvline(rs, color="#7570b3", linestyle=":", linewidth=1.6)
        ax.text(rs + 0.3, max(base_rmse) * 0.85, f"+{rl}", color="#7570b3", fontsize=8, rotation=90)
    ax.set_title("Surrogate Accuracy Over Sessions")
    ax.set_xlabel("Session")
    ax.set_ylabel("Held-Out Test RMSE")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Yield & Simple Regret
    ax = axes[0, 1]
    ax.plot(sessions, regret, "-o", ms=4, color="#e7298a", label="Simple Regret (y* - y_best)")
    ax.set_title("Optimization Progress")
    ax.set_xlabel("Session")
    ax.set_ylabel("Simple Regret", color="#e7298a")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(sessions, best_yield, "--^", ms=4, color="#386cb0", label="Best True Yield")
    ax2.axhline(y_opt, color="#386cb0", linestyle=":", alpha=0.6, label=f"Global Opt ({y_opt:.2f})")
    ax2.set_ylabel("True Yield", color="#386cb0")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")

    # Panel 3: Session Drift Tracking
    ax = axes[1, 0]
    ax.plot(sessions, true_drift, "-o", ms=4, color="#333333", label="True Oracle Drift b_t")
    ax.plot(sessions, est_drift, "--s", ms=4, color="#66a61e", label="Reference Assay Estimate b_hat_t")
    ax.set_title(f"Session Context Drift Filter (RMSE={result['summary']['drift_rmse']:.3f})")
    ax.set_xlabel("Session")
    ax.set_ylabel("Drift Bias")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Anytime-Valid Sequential Evidence
    ax = axes[1, 1]
    ax.plot(sessions, log_e, "-o", ms=4, color="#e6ab02", label="log E_{j,n}")
    ax.step(sessions, log_thresh, where="post", linestyle="--", color="#a6761d", label="log(1 / alpha_j)")
    for rs in rev_sessions:
        ax.axvline(rs, color="#7570b3", linestyle=":", linewidth=1.6, label="Structural Revision" if rs == rev_sessions[0] else "")
    for ds in dismiss_sessions:
        ax.axvline(ds, color="#999999", linestyle="-.", linewidth=1.3, label="Outlier Dismissed" if ds == dismiss_sessions[0] else "")
    ax.set_title("Anytime-Valid Sequential Evidence & Replication Gate")
    ax.set_xlabel("Session")
    ax.set_ylabel("Log Evidence")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Self-Evolving Virtual Lab (Seed={result['summary']['seed']}, "
        f"Discovered={result['summary']['final_active_edits']})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Self-Evolving Virtual Lab closed loop.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results"),
        help="Output directory for trace JSON and diagnostic plot.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-session console output.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = run_experiment(cfg, seed=args.seed, verbose=not args.quiet)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_path = out_dir / "single_run_trace.json"
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    fig_path = out_dir / "single_run_diagnostics.png"
    plot_single_run(result, fig_path)

    print("\n=== Single Run Summary ===")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
    print(f"Saved trace: {trace_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
