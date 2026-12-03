"""Full closed-loop runner: LLM Scientist -> Virtual Lab Rehearsal -> Wet-Lab -> Self-Evolving World Model."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_scientist import LLMScientistAgent
from agent.selector import DualPurposeSelector
from env.wetlab_oracle import create_oracle
from evolution.evidence import SequentialEvidenceTracker
from evolution.llm_hypothesis import LLMHypothesisGenerator
from evolution.revision_gate import RevisionGate
from models.base_physics import BasePhysicsModel
from models.drift_filter import SessionDriftFilter
from models.residual_gp import create_residual_model
from models.world_model import VirtualLabWorldModel
from scripts.run_loop import _generate_init_design, _generate_test_grid, load_config, plot_single_run


def run_llm_experiment(
    cfg: dict[str, Any],
    seed: int | None = None,
    n_sessions: int | None = None,
    mode: str = "auto",
    model: str = "gemini-4-hydrogen",
    api_key: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute closed-loop discovery driven by LLMScientistAgent and dynamic LLM hypotheses."""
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
    hyp_gen = LLMHypothesisGenerator(api_key=api_key, model=model, mode=mode)
    revision_gate = RevisionGate(
        n_replicates=int(evo_cfg["n_replicates"]),
        replicate_residual_threshold=float(evo_cfg["replicate_residual_threshold"]),
        replicate_disagreement_sigma=float(evo_cfg["replicate_disagreement_sigma"]),
        obs_noise_std=float(oracle_cfg["obs_noise_std"]),
        bic_min_improvement=float(evo_cfg["bic_min_improvement"]),
        use_replication_gate=bool(evo_cfg["use_replication_gate"]),
        use_structural_revision=bool(evo_cfg["use_structural_revision"]),
        hypothesis_generator=hyp_gen,
    )
    scientist = LLMScientistAgent(api_key=api_key, model=model, mode=mode, seed=run_seed)

    # Session 0 calibration
    ref_0 = oracle.measure_reference(0)
    est_drift_0 = world_model.start_session(0, ref_0)
    X_init = _generate_init_design(int(loop_cfg["n_init_points"]), bounds, run_seed)
    init_meas = oracle.measure_batch(X_init, session_id=0)
    world_model.calibrate_initial(init_meas)

    best_true_yield = float(np.max(oracle.evaluate_clean(X_init)))
    n_experiments = len(init_meas)
    total_rehearsals = 0

    pred_0 = world_model.predict(X_test)
    history: list[dict[str, Any]] = [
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
            "n_rehearsed": 0,
        }
    ]
    scientist_logs: list[dict[str, Any]] = []

    total_sessions = int(loop_cfg["n_sessions"] if n_sessions is None else n_sessions)
    batch_size = int(loop_cfg["batch_size"])
    n_opt_slots = int(loop_cfg["n_opt_slots"])
    n_fals_slots = int(loop_cfg["n_fals_slots"])

    for session_id in range(1, total_sessions + 1):
        ref_meas = oracle.measure_reference(session_id)
        est_drift = world_model.start_session(session_id, ref_meas)
        true_drift = oracle.get_session_drift(session_id)

        decision = scientist.plan_round(
            session_id=session_id,
            world_model=world_model,
            selector=selector,
            evidence_tracker=evidence_tracker,
            revision_gate=revision_gate,
            batch_size=batch_size,
            n_opt_slots=n_opt_slots,
            n_fals_slots=n_fals_slots,
        )
        total_rehearsals += decision.n_rehearsed

        X_batch = np.vstack([p.x for p in decision.selected])
        slot_types = [p.slot_type for p in decision.selected]
        rep_pos = [i for i, st in enumerate(slot_types) if st == "replication"]
        norm_pos = [i for i, st in enumerate(slot_types) if st != "replication"]
        X_normal = X_batch[norm_pos] if norm_pos else np.empty((0, bounds.shape[0]), dtype=float)

        q_spec_normal = (
            evidence_tracker.prepare_predictable_alternative(world_model, X_normal)
            if len(X_normal) > 0
            else None
        )

        measurements = oracle.measure_batch(X_batch, session_id=session_id)
        n_experiments += len(measurements)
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
                "n_rehearsed": decision.n_rehearsed,
            }
        )

        scientist_logs.append(
            {
                "session_id": session_id,
                "backend_used": decision.backend_used,
                "hypothesis": decision.hypothesis,
                "rehearsal_summary": decision.rehearsal_summary,
                "n_rehearsed": decision.n_rehearsed,
                "selected": [
                    {
                        "x": [round(float(v), 4) for v in p.x],
                        "slot_type": p.slot_type,
                        "rationale": p.rationale,
                        "pred_mean": round(float(p.pred_mean), 4),
                        "pred_std": round(float(p.pred_std), 4),
                        "y_corr": round(float(y_corr_all[i]), 4),
                    }
                    for i, p in enumerate(decision.selected)
                ],
            }
        )

        if verbose:
            print(
                f"[세션 {session_id:02d} | {decision.backend_used}] 가상리허설={decision.n_rehearsed}회 | "
                f"RMSE={test_rmse:.3f} (Base={base_rmse:.3f}) | Regret={simple_regret:.4f} | "
                f"E={snapshot.e_value:.1f}/{snapshot.threshold:.0f} | 구조={list(world_model.base_model.active_edits)}"
            )
            print(f"  가설: {decision.hypothesis}")

    events_serialized = [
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
            "proposed_hypotheses": list(ev.proposed_hypotheses),
            "edit_rationale": ev.edit_rationale,
        }
        for ev in revision_gate.events
    ]

    summary = {
        "seed": run_seed,
        "scenario": oracle_cfg["scenario"],
        "agent_mode": mode,
        "y_opt": float(y_opt),
        "final_test_rmse": history[-1]["test_rmse"],
        "final_base_rmse": history[-1]["base_rmse"],
        "final_simple_regret": history[-1]["simple_regret"],
        "drift_rmse": float(np.sqrt(np.mean([h["drift_error"] ** 2 for h in history]))),
        "true_edits": list(oracle.physics.true_edits),
        "final_active_edits": list(world_model.base_model.active_edits),
        "dynamic_edits_registered": list(world_model.base_model.dynamic_edits.keys()),
        "total_real_experiments": n_experiments,
        "total_in_silico_rehearsals": total_rehearsals,
        "n_revisions": sum(1 for e in revision_gate.events if e.event_type == "STRUCTURAL_REVISION"),
    }

    return {
        "summary": summary,
        "history": history,
        "events": events_serialized,
        "scientist_logs": scientist_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LabWorld LLM Scientist closed loop.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--sessions", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "gemini", "local"])
    parser.add_argument("--model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = run_llm_experiment(
        cfg=cfg,
        seed=args.seed,
        n_sessions=args.sessions,
        mode=args.mode,
        model=args.model,
        verbose=not args.quiet,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "llm_loop_trace.json"
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    fig_path = out_dir / "llm_loop_diagnostics.png"
    plot_single_run(result, fig_path)

    print("\n=== LLM Scientist 폐루프 요약 ===")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
    print(f"저장됨: {trace_path}")
    print(f"저장됨: {fig_path}")


if __name__ == "__main__":
    main()
