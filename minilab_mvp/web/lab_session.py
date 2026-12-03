"""Stateful interactive Virtual Laboratory session powering the LabWorld Web UI."""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from agent.llm_scientist import LLMScientistAgent, VirtualLabTools
from agent.selector import DualPurposeSelector
from env.multimodal import PROCESS_TIMES, WAVELENGTHS, MultimodalAssayGenerator
from env.wetlab_oracle import create_oracle
from evolution.evidence import SequentialEvidenceTracker
from evolution.llm_hypothesis import LLMHypothesisGenerator
from evolution.revision_gate import RevisionGate
from models.base_physics import BasePhysicsModel
from models.drift_filter import SessionDriftFilter
from models.generative_world_model import MultimodalGenerativeWorldModel
from models.residual_gp import create_residual_model
from models.world_model import VirtualLabWorldModel
from scripts.run_loop import _generate_init_design, _generate_test_grid, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InteractiveLabSession:
    """Thread-safe closed-loop Virtual Lab session supporting manual & LLM-driven workflows."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._config_path = Path(config_path) if config_path else (PROJECT_ROOT / "configs" / "default.yaml")
        self._base_cfg = load_config(self._config_path)
        self.reset()

    def reset(
        self,
        scenario: str = "hill_and_interaction",
        seed: int = 42,
        agent_mode: str = "auto",
        api_key: str | None = None,
        model: str = "gemini-4-hydrogen",
        use_llm_hypotheses: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            cfg = copy.deepcopy(self._base_cfg)
            cfg["oracle"]["scenario"] = scenario
            self.cfg = cfg
            self.scenario = scenario
            self.seed = int(seed)
            self.agent_mode = agent_mode
            self.api_key = api_key.strip() if api_key else None
            self.model = model
            self.use_llm_hypotheses = bool(use_llm_hypotheses)

            domain_cfg = cfg["domain"]
            oracle_cfg = cfg["oracle"]
            loop_cfg = cfg["loop"]
            res_cfg = cfg["residual_model"]
            sel_cfg = cfg["selector"]
            evo_cfg = cfg["evolution"]

            self.bounds = np.asarray(domain_cfg["bounds"], dtype=float)
            self.x_ref = np.asarray(domain_cfg["reference_point"], dtype=float)
            self.batch_size = int(loop_cfg["batch_size"])
            self.n_opt_slots = int(loop_cfg["n_opt_slots"])
            self.n_fals_slots = int(loop_cfg["n_fals_slots"])

            self.oracle = create_oracle(
                scenario=scenario,
                reference_point=self.x_ref,
                obs_noise_std=float(oracle_cfg["obs_noise_std"]),
                outlier_prob=float(oracle_cfg["outlier_prob"]),
                outlier_magnitude_range=tuple(oracle_cfg["outlier_magnitude_range"]),
                ref_outlier_prob=float(oracle_cfg["ref_outlier_prob"]),
                ref_replicates_per_session=int(oracle_cfg["ref_replicates_per_session"]),
                drift_linear_rate=float(oracle_cfg["drift_linear_rate"]),
                drift_sin_amp=float(oracle_cfg["drift_sin_amp"]),
                drift_sin_freq=float(oracle_cfg["drift_sin_freq"]),
                drift_rw_std=float(oracle_cfg["drift_rw_std"]),
                seed=self.seed,
            )

            _, self.y_opt = self.oracle.physics.global_optimum()
            self.X_test = _generate_test_grid(int(loop_cfg["n_test_points"]), self.bounds)
            self.y_test_true = self.oracle.evaluate_clean(self.X_test)

            drift_filter = SessionDriftFilter(
                certified_ref_value=self.oracle.certified_reference_value,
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
            self.world_model = VirtualLabWorldModel(
                base_model=base_model,
                residual_model=residual_model,
                drift_filter=drift_filter,
                likelihood=like,
            )

            self.selector = DualPurposeSelector(
                bounds=self.bounds,
                n_candidates=int(loop_cfg["n_candidates"]),
                acquisition=str(sel_cfg["acquisition"]),
                ucb_beta=float(sel_cfg["ucb_beta"]),
                fals_disagreement_weight=float(sel_cfg["fals_disagreement_weight"]),
                fals_residual_weight=float(sel_cfg["fals_residual_weight"]),
                fals_epistemic_beta=float(sel_cfg["fals_epistemic_beta"]),
                seed=self.seed,
            )
            self.evidence_tracker = SequentialEvidenceTracker(
                alpha=float(evo_cfg["alpha"]),
                evidence_df=float(evo_cfg["evidence_df"]),
                evidence_scale=float(evo_cfg["evidence_scale"]),
                min_obs_before_alarm=int(evo_cfg["min_obs_before_alarm"]),
                likelihood=like,
            )
            hyp_gen = (
                LLMHypothesisGenerator(api_key=self.api_key, model=self.model, mode=self.agent_mode)
                if self.use_llm_hypotheses
                else None
            )
            self.revision_gate = RevisionGate(
                n_replicates=int(evo_cfg["n_replicates"]),
                replicate_residual_threshold=float(evo_cfg["replicate_residual_threshold"]),
                replicate_disagreement_sigma=float(evo_cfg["replicate_disagreement_sigma"]),
                obs_noise_std=float(oracle_cfg["obs_noise_std"]),
                bic_min_improvement=float(evo_cfg["bic_min_improvement"]),
                use_replication_gate=bool(evo_cfg["use_replication_gate"]),
                use_structural_revision=bool(evo_cfg["use_structural_revision"]),
                hypothesis_generator=hyp_gen,
            )
            self.scientist = LLMScientistAgent(
                api_key=self.api_key,
                model=self.model,
                mode=self.agent_mode,
                seed=self.seed,
            )

            # Session 0 calibration
            ref_0 = self.oracle.measure_reference(0)
            est_drift_0 = self.world_model.start_session(0, ref_0)
            X_init = _generate_init_design(int(loop_cfg["n_init_points"]), self.bounds, self.seed)
            init_meas = self.oracle.measure_batch(X_init, session_id=0)
            init_y_corr = self.world_model.calibrate_initial(init_meas)

            self.multimodal_gen = MultimodalAssayGenerator(
                physics=self.oracle.physics,
                obs_noise_std=float(oracle_cfg["obs_noise_std"]),
                seed=self.seed,
            )
            self.true_spectra_test, self.true_proc_test, self.true_img_test = (
                self.multimodal_gen.evaluate_clean_multimodal(self.X_test)
            )
            self.gen_world_model = MultimodalGenerativeWorldModel(z_dim=8, seed=self.seed)
            init_outliers = [r.is_outlier for r in self.oracle.audit_log[-len(init_meas) :]]
            init_spec, init_proc, init_img = self.multimodal_gen.measure_batch_multimodal(
                X_init, drift=0.0, outlier_flags=init_outliers
            )
            self.gen_world_model.fit_online(
                X_init, init_spec, init_proc, init_y_corr, images=init_img, epochs=40
            )
            s_rmse0, p_rmse0, i_rmse0 = self.gen_world_model.evaluate_multimodal_rmse(
                self.X_test, self.true_spectra_test, self.true_proc_test, self.true_img_test
            )
            self.latest_real_multimodal: dict[str, Any] = {
                "x": [round(float(v), 3) for v in X_init[-1]],
                "wavelengths": [round(float(w), 1) for w in WAVELENGTHS],
                "spectrum": [round(float(v), 4) for v in init_spec[-1]],
                "process_times": [round(float(t), 1) for t in PROCESS_TIMES],
                "process_log": [round(float(v), 4) for v in init_proc[-1]],
                "image": np.round(init_img[-1], 4).tolist(),
            }

            self.session_id = 0
            self.n_experiments = len(init_meas)
            self.in_silico_count = 0
            self.best_true_yield = float(np.max(self.oracle.evaluate_clean(X_init)))
            self.scientist_logs: list[dict[str, Any]] = []

            pred_0 = self.world_model.predict(self.X_test)
            self.history: list[dict[str, Any]] = [
                {
                    "session_id": 0,
                    "n_experiments": self.n_experiments,
                    "test_rmse": float(np.sqrt(np.mean((pred_0.mean - self.y_test_true) ** 2))),
                    "base_rmse": float(np.sqrt(np.mean((pred_0.base_mean - self.y_test_true) ** 2))),
                    "spectrum_rmse": s_rmse0,
                    "process_rmse": p_rmse0,
                    "image_rmse": i_rmse0,
                    "best_true_yield_observed": self.best_true_yield,
                    "simple_regret": float(self.y_opt - self.best_true_yield),
                    "true_drift": float(self.oracle.get_session_drift(0)),
                    "est_drift": float(est_drift_0),
                    "drift_error": float(abs(est_drift_0 - self.oracle.get_session_drift(0))),
                    "e_value": 1.0,
                    "log_e": 0.0,
                    "threshold": float(self.evidence_tracker.threshold),
                    "stage_j": 0,
                    "active_edits": list(self.world_model.base_model.active_edits),
                    "gate_state": self.revision_gate.state,
                }
            ]
            return self._build_state_unlocked()

    def _build_state_unlocked(self) -> dict[str, Any]:
        latest = self.history[-1]
        events_out = [
            {
                "session_id": ev.session_id,
                "event_type": ev.event_type,
                "stage_j": ev.stage_j,
                "suspect_x": [round(float(v), 3) for v in ev.suspect_x] if ev.suspect_x is not None else None,
                "suspect_orig_residual": round(float(ev.suspect_orig_residual), 3) if ev.suspect_orig_residual is not None else None,
                "replicate_residuals": [round(float(v), 3) for v in ev.replicate_residuals],
                "selected_edit": ev.selected_edit,
                "bic_improvement": round(float(ev.bic_improvement), 2) if ev.bic_improvement is not None else None,
                "e_value": round(float(ev.e_value), 2) if ev.e_value is not None else None,
                "threshold": round(float(ev.threshold), 1) if ev.threshold is not None else None,
                "proposed_hypotheses": list(ev.proposed_hypotheses),
                "edit_rationale": ev.edit_rationale,
            }
            for ev in self.revision_gate.events
        ]

        X_act, y_act = self.world_model.active_data()
        obs_out = [
            {
                "x": [round(float(v), 3) for v in x_row],
                "y_corr": round(float(y_val), 3),
            }
            for x_row, y_val in zip(X_act[-40:], y_act[-40:])
        ]

        pending = [
            [round(float(v), 3) for v in p]
            for p in self.revision_gate.pending_replicate_requests()
        ]
        dyn_info = {
            k: spec.description
            for k, spec in self.world_model.base_model.dynamic_edits.items()
        }

        return {
            "session_id": self.session_id,
            "scenario": self.scenario,
            "seed": self.seed,
            "agent_mode": self.agent_mode,
            "model": self.model,
            "has_gemini_key": bool(self.api_key or os.environ.get("GEMINI_API_KEY")),
            "active_edits": list(self.world_model.base_model.active_edits),
            "true_edits": list(self.oracle.physics.true_edits),
            "dynamic_edits_info": dyn_info,
            "gate_state": self.revision_gate.state,
            "pending_replicates": pending,
            "in_silico_count": self.in_silico_count,
            "n_experiments": self.n_experiments,
            "y_opt": round(float(self.y_opt), 4),
            "summary": latest,
            "latest_spectrum_rmse": round(float(latest.get("spectrum_rmse", 0.0)), 4),
            "latest_process_rmse": round(float(latest.get("process_rmse", 0.0)), 4),
            "latest_image_rmse": round(float(latest.get("image_rmse", 0.0)), 4),
            "latest_real_multimodal": self.latest_real_multimodal,
            "history": self.history,
            "events": events_out,
            "scientist_logs": self.scientist_logs,
            "observations": obs_out,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._build_state_unlocked()

    def rehearse(self, x1: float, x2: float, x3: float) -> dict[str, Any]:
        with self._lock:
            x_arr = np.clip(np.array([[x1, x2, x3]], dtype=float), 0.0, 1.0)
            pred = self.world_model.predict(x_arr)
            tools = VirtualLabTools(
                world_model=self.world_model,
                selector=self.selector,
                evidence_tracker=self.evidence_tracker,
                revision_gate=self.revision_gate,
                session_id=self.session_id + 1,
                batch_size=self.batch_size,
                n_opt_slots=self.n_opt_slots,
                n_fals_slots=self.n_fals_slots,
            )
            dis = tools._compute_disagreement(x_arr)
            gen_mm = self.gen_world_model.rehearse(x_arr[0], n_samples=12)
            self.in_silico_count += 1
            return {
                "x": [round(float(v), 4) for v in x_arr[0]],
                "pred_mean": round(float(pred.mean[0]), 4),
                "pred_std": round(float(pred.std[0]), 4),
                "base_mean": round(float(pred.base_mean[0]), 4),
                "res_mean": round(float(pred.res_mean[0]), 4),
                "disagreement": round(float(dis[0]), 4),
                "in_silico_count": self.in_silico_count,
                **gen_mm,
            }

    def get_heatmap(self, x3: float = 0.75, grid_n: int = 25) -> dict[str, Any]:
        with self._lock:
            n = max(10, min(int(grid_n), 41))
            x3_val = float(np.clip(x3, 0.0, 1.0))
            xs = np.linspace(0.0, 1.0, n)
            g1, g2 = np.meshgrid(xs, xs, indexing="xy")  # row=x2, col=x1
            grid_X = np.column_stack([g1.ravel(), g2.ravel(), np.full(n * n, x3_val)])
            pred = self.world_model.predict(grid_X)

            X_act, y_act = self.world_model.active_data()
            pts = []
            if len(X_act) > 0:
                preds_act = self.world_model.predict(X_act).mean
                best_idx = int(np.argmax(preds_act))
                best_x = [round(float(v), 3) for v in X_act[best_idx]]
                for row, y_val in zip(X_act, y_act):
                    pts.append(
                        {
                            "x1": round(float(row[0]), 3),
                            "x2": round(float(row[1]), 3),
                            "x3": round(float(row[2]), 3),
                            "y_corr": round(float(y_val), 3),
                            "near_slice": bool(abs(row[2] - x3_val) <= 0.25),
                        }
                    )
            else:
                best_x = [0.5, 0.5, x3_val]

            return {
                "x3": round(x3_val, 3),
                "grid_n": n,
                "x_vals": [round(float(v), 4) for v in xs],
                "mean_grid": np.round(pred.mean.reshape(n, n), 4).tolist(),
                "std_grid": np.round(pred.std.reshape(n, n), 4).tolist(),
                "res_grid": np.round(pred.res_mean.reshape(n, n), 4).tolist(),
                "observed_points": pts,
                "best_observed_x": best_x,
            }

    def _execute_wetlab_batch_unlocked(
        self,
        X_batch: np.ndarray,
        slot_types: list[str],
    ) -> dict[str, Any]:
        """Run a physical Wet-Lab batch and execute Drift Filter -> Evidence -> Replication Gate -> Fast Loop."""
        self.session_id += 1
        sid = self.session_id

        ref_meas = self.oracle.measure_reference(sid)
        est_drift = self.world_model.start_session(sid, ref_meas)
        true_drift = self.oracle.get_session_drift(sid)

        rep_pos = [i for i, st in enumerate(slot_types) if st == "replication"]
        norm_pos = [i for i, st in enumerate(slot_types) if st != "replication"]
        X_normal = X_batch[norm_pos] if norm_pos else np.empty((0, 3), dtype=float)

        q_spec_normal = (
            self.evidence_tracker.prepare_predictable_alternative(self.world_model, X_normal)
            if len(X_normal) > 0
            else None
        )

        measurements = self.oracle.measure_batch(X_batch, session_id=sid)
        self.n_experiments += len(measurements)
        batch_true_y = self.oracle.evaluate_clean(X_batch)
        self.best_true_yield = max(self.best_true_yield, float(np.max(batch_true_y)))

        y_corr_all, gidx_all = self.world_model.add_observations(measurements, slot_types=slot_types)

        if self.revision_gate.state == "PENDING_REPLICATION":
            rep_y_corr = [float(y_corr_all[i]) for i in rep_pos]
            rep_gidx = [int(gidx_all[i]) for i in rep_pos]
            curr_snap = self.evidence_tracker.current_snapshot(self.world_model.base_model)
            self.revision_gate.process_round(
                session_id=sid,
                world_model=self.world_model,
                evidence_tracker=self.evidence_tracker,
                snapshot=curr_snap,
                replicate_y_corr=rep_y_corr,
                replicate_global_indices=rep_gidx,
            )
            if norm_pos and q_spec_normal is not None:
                snapshot = self.evidence_tracker.update(
                    X_new=X_normal,
                    y_corr_new=y_corr_all[norm_pos],
                    global_indices=[gidx_all[i] for i in norm_pos],
                    current_base_model=self.world_model.base_model,
                    q_spec=q_spec_normal,
                )
            else:
                snapshot = self.evidence_tracker.current_snapshot(self.world_model.base_model)
        else:
            if norm_pos and q_spec_normal is not None:
                snapshot = self.evidence_tracker.update(
                    X_new=X_normal,
                    y_corr_new=y_corr_all[norm_pos],
                    global_indices=[gidx_all[i] for i in norm_pos],
                    current_base_model=self.world_model.base_model,
                    q_spec=q_spec_normal,
                )
            else:
                snapshot = self.evidence_tracker.current_snapshot(self.world_model.base_model)

            self.revision_gate.process_round(
                session_id=sid,
                world_model=self.world_model,
                evidence_tracker=self.evidence_tracker,
                snapshot=snapshot,
            )

        self.world_model.fit_fast_loop()

        batch_outliers = [r.is_outlier for r in self.oracle.audit_log[-len(measurements) :]]
        spec_batch, proc_batch, img_batch = self.multimodal_gen.measure_batch_multimodal(
            X_batch, drift=true_drift, outlier_flags=batch_outliers
        )
        self.gen_world_model.fit_online(
            X_batch, spec_batch, proc_batch, y_corr_all, images=img_batch, epochs=30
        )
        s_rmse, p_rmse, i_rmse = self.gen_world_model.evaluate_multimodal_rmse(
            self.X_test, self.true_spectra_test, self.true_proc_test, self.true_img_test
        )
        self.latest_real_multimodal = {
            "x": [round(float(v), 3) for v in X_batch[-1]],
            "wavelengths": [round(float(w), 1) for w in WAVELENGTHS],
            "spectrum": [round(float(v), 4) for v in spec_batch[-1]],
            "process_times": [round(float(t), 1) for t in PROCESS_TIMES],
            "process_log": [round(float(v), 4) for v in proc_batch[-1]],
            "image": np.round(img_batch[-1], 4).tolist(),
        }

        pred = self.world_model.predict(self.X_test)
        test_rmse = float(np.sqrt(np.mean((pred.mean - self.y_test_true) ** 2)))
        base_rmse = float(np.sqrt(np.mean((pred.base_mean - self.y_test_true) ** 2)))
        simple_regret = float(self.y_opt - self.best_true_yield)

        round_rec = {
            "session_id": sid,
            "n_experiments": self.n_experiments,
            "test_rmse": test_rmse,
            "base_rmse": base_rmse,
            "spectrum_rmse": s_rmse,
            "process_rmse": p_rmse,
            "image_rmse": i_rmse,
            "best_true_yield_observed": self.best_true_yield,
            "simple_regret": simple_regret,
            "true_drift": float(true_drift),
            "est_drift": float(est_drift),
            "drift_error": float(abs(est_drift - true_drift)),
            "e_value": float(snapshot.e_value),
            "log_e": float(snapshot.log_e),
            "threshold": float(snapshot.threshold),
            "stage_j": int(snapshot.stage_j),
            "active_edits": list(self.world_model.base_model.active_edits),
            "gate_state": self.revision_gate.state,
        }
        self.history.append(round_rec)
        return {
            "session_id": sid,
            "y_raw": [round(float(m.y_raw), 4) for m in measurements],
            "y_corr": [round(float(v), 4) for v in y_corr_all],
            "round": round_rec,
        }

    def run_manual_wetlab(self, protocols: list[list[float]]) -> dict[str, Any]:
        if not protocols:
            raise ValueError("At least one protocol [x1, x2, x3] is required.")
        with self._lock:
            X_batch = np.clip(np.atleast_2d(np.asarray(protocols, dtype=float)), 0.0, 1.0)
            if X_batch.shape[1] != 3:
                raise ValueError("Protocols must have 3 dimensions [x1, x2, x3].")

            pending_reps = self.revision_gate.pending_replicate_requests()
            slot_types: list[str] = []
            for row in X_batch:
                is_rep = any(np.linalg.norm(row - p) < 1e-3 for p in pending_reps)
                slot_types.append("replication" if is_rep else "manual")

            batch_res = self._execute_wetlab_batch_unlocked(X_batch, slot_types)
            self.scientist_logs.append(
                {
                    "session_id": batch_res["session_id"],
                    "backend_used": "manual",
                    "hypothesis": "연구자 수동 Wet-Lab 실행",
                    "rehearsal_summary": f"수동 지정 프로토콜 {len(X_batch)}건 실행",
                    "n_rehearsed": 0,
                    "selected": [
                        {
                            "x": [round(float(v), 4) for v in X_batch[i]],
                            "slot_type": slot_types[i],
                            "rationale": "웹 UI 슬라이더/히트맵에서 연구자가 직접 실행",
                            "y_corr": batch_res["y_corr"][i],
                        }
                        for i in range(len(X_batch))
                    ],
                }
            )
            return {"batch_result": batch_res, "state": self._build_state_unlocked()}

    def run_agent_rounds(self, n_rounds: int = 1) -> dict[str, Any]:
        n = max(1, min(int(n_rounds), 10))
        with self._lock:
            round_results = []
            for _ in range(n):
                decision = self.scientist.plan_round(
                    session_id=self.session_id + 1,
                    world_model=self.world_model,
                    selector=self.selector,
                    evidence_tracker=self.evidence_tracker,
                    revision_gate=self.revision_gate,
                    batch_size=self.batch_size,
                    n_opt_slots=self.n_opt_slots,
                    n_fals_slots=self.n_fals_slots,
                )
                self.in_silico_count += decision.n_rehearsed
                X_batch = np.vstack([p.x for p in decision.selected])
                slot_types = [p.slot_type for p in decision.selected]

                batch_res = self._execute_wetlab_batch_unlocked(X_batch, slot_types)
                self.scientist_logs.append(
                    {
                        "session_id": batch_res["session_id"],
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
                                "y_corr": batch_res["y_corr"][i],
                            }
                            for i, p in enumerate(decision.selected)
                        ],
                    }
                )
                round_results.append(batch_res)

            return {"rounds_executed": round_results, "state": self._build_state_unlocked()}
