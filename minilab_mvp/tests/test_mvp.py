"""Comprehensive unit and integration tests for Self-Evolving Virtual Lab MVP."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.wetlab_oracle import GroundTruthPhysics, WetLabMeasurement, WetLabOracle
from evolution.evidence import SequentialEvidenceTracker
from evolution.revision_gate import RevisionGate
from models.base_physics import BasePhysicsModel
from models.drift_filter import SessionDriftFilter
from models.residual_gp import GaussianResidualGP, StudentTResidualGP
from models.world_model import VirtualLabWorldModel
from scripts.run_loop import load_config, run_experiment


class TestWetLabOracle(unittest.TestCase):
    def test_deterministic_seeding_and_no_leakage(self) -> None:
        o1 = WetLabOracle(seed=123)
        o2 = WetLabOracle(seed=123)
        X = np.array([[0.2, 0.4, 0.6], [0.8, 0.1, 0.5]])
        m1 = o1.measure_batch(X, session_id=3)
        m2 = o2.measure_batch(X, session_id=3)
        self.assertEqual([m.y_raw for m in m1], [m.y_raw for m in m2])
        self.assertEqual(o1.get_session_drift(3), o2.get_session_drift(3))
        self.assertFalse(hasattr(m1[0], "y_true"))
        self.assertFalse(hasattr(m1[0], "is_outlier"))
        self.assertFalse(hasattr(m1[0], "drift"))

    def test_outlier_rate_and_drift_progression(self) -> None:
        oracle = WetLabOracle(outlier_prob=0.10, seed=7)
        X = np.random.default_rng(7).uniform(0, 1, size=(400, 3))
        oracle.measure_batch(X, session_id=5)
        n_outliers = sum(1 for r in oracle.audit_log if r.is_outlier)
        self.assertGreater(n_outliers, 15)
        self.assertLess(n_outliers, 75)
        self.assertEqual(oracle.get_session_drift(0), 0.0)
        self.assertNotEqual(oracle.get_session_drift(10), 0.0)


class TestSessionDriftFilter(unittest.TestCase):
    def test_drift_recovery_and_reference_outlier_immunity(self) -> None:
        cert = 2.5
        filt = SessionDriftFilter(certified_ref_value=cert, obs_noise_std=0.08)
        true_drifts = [0.0, 0.12, 0.25, 0.36, 0.44]
        for s, b in enumerate(true_drifts):
            if s == 3:
                # Corrupt second replicate with +3.0 spike
                refs = [cert + b + 0.01, cert + b + 3.0]
            else:
                refs = [cert + b - 0.02, cert + b + 0.02]
            est = filt.update_session(s, refs)
            self.assertLess(abs(est - b), 0.08, msg=f"Session {s} drift error too large: {est} vs {b}")


class TestResidualGP(unittest.TestCase):
    def test_student_t_gp_beats_gaussian_under_outliers_and_handles_duplicates(self) -> None:
        rng = np.random.default_rng(11)
        X_train = rng.uniform(0.0, 1.0, size=(35, 3))
        # Duplicate the first point twice to verify Cholesky stability
        X_train = np.vstack([X_train, X_train[0], X_train[0]])
        y_clean = np.sin(3.0 * X_train[:, 0]) + 0.5 * X_train[:, 1]
        y_obs = y_clean + rng.normal(0.0, 0.04, size=len(X_train))
        # Inject two massive outliers
        y_obs[5] += 3.5
        y_obs[15] -= 3.5

        X_test = rng.uniform(0.0, 1.0, size=(120, 3))
        y_test = np.sin(3.0 * X_test[:, 0]) + 0.5 * X_test[:, 1]

        t_gp = StudentTResidualGP(df=3.0, noise_init=0.08, prior_std=0.5).fit(X_train, y_obs)
        g_gp = GaussianResidualGP(noise_init=0.08, prior_std=0.5).fit(X_train, y_obs)

        t_pred, t_std = t_gp.predict(X_test)
        g_pred, _ = g_gp.predict(X_test)

        t_rmse = float(np.sqrt(np.mean((t_pred - y_test) ** 2)))
        g_rmse = float(np.sqrt(np.mean((g_pred - y_test) ** 2)))
        self.assertTrue(np.all(np.isfinite(t_std)))
        self.assertLess(t_rmse, 0.4 * g_rmse)

        weights = t_gp.get_outlier_weights()
        self.assertLess(weights[5], 0.25)
        self.assertLess(weights[15], 0.25)


class TestBasePhysicsModel(unittest.TestCase):
    def test_recovers_hill_and_interaction_under_outliers_via_bic(self) -> None:
        rng = np.random.default_rng(99)
        physics = GroundTruthPhysics(scenario="hill_and_interaction")
        X = rng.uniform(0.0, 1.0, size=(45, 3))
        y = physics.evaluate(X) + rng.normal(0.0, 0.06, size=45)
        # Inject 3 heavy outliers
        y[3] += 2.8
        y[18] -= 2.5
        y[31] += 2.6

        m0 = BasePhysicsModel().fit(X, y)
        bics = {}
        for edit in m0.available_edits():
            cand = m0.clone_with_edit(edit).fit(X, y)
            bics[edit] = cand.bic(X, y)

        best_first = max(bics, key=bics.get)
        self.assertIn(best_first, ("hill_x1", "interaction_x1_x2"))

        m1 = m0.clone_with_edit(best_first).fit(X, y)
        bics2 = {
            edit: m1.clone_with_edit(edit).fit(X, y).bic(X, y)
            for edit in m1.available_edits()
        }
        best_second = max(bics2, key=bics2.get)
        self.assertEqual({best_first, best_second}, {"hill_x1", "interaction_x1_x2"})

        m2 = m1.clone_with_edit(best_second).fit(X, y)
        self.assertLess(abs(m2.hill_params["hill_x1"] - 0.55), 0.08)


class TestEvolutionAndGate(unittest.TestCase):
    def test_sequential_evidence_null_validity_and_misspecified_power(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        cfg["loop"]["n_sessions"] = 12

        # Null control across 8 seeds: verify no false revisions
        null_cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        null_cfg["oracle"]["scenario"] = "well_specified_null"
        null_cfg["loop"]["n_sessions"] = 12
        false_revisions = 0
        for s in range(8):
            res = run_experiment(null_cfg, seed=200 + s, verbose=False)
            false_revisions += res["summary"]["n_revisions"]
        self.assertEqual(false_revisions, 0)

        # Misspecified scenario: E_0_n reliably crosses threshold 1/alpha_0 = 40
        res_mis = run_experiment(cfg, seed=42, verbose=False)
        self.assertGreaterEqual(res_mis["summary"]["n_alarms"], 1)

    def test_replication_gate_dismisses_outlier_and_confirms_missing_mechanism(self) -> None:
        # 1) Outlier dismissal test
        physics_null = GroundTruthPhysics("well_specified_null")
        rng = np.random.default_rng(5)
        X_seed = rng.uniform(0, 1, size=(12, 3))
        y_seed = physics_null.evaluate(X_seed) + rng.normal(0, 0.05, size=12)

        wm = VirtualLabWorldModel(
            base_model=BasePhysicsModel(),
            residual_model=StudentTResidualGP(),
            drift_filter=SessionDriftFilter(certified_ref_value=2.0),
        )
        wm.start_session(0, [2.0, 2.0])
        wm.calibrate_initial([WetLabMeasurement(x, float(y), 0) for x, y in zip(X_seed, y_seed)])

        tracker = SequentialEvidenceTracker(alpha=0.05, min_obs_before_alarm=4)
        gate = RevisionGate(n_replicates=2, replicate_residual_threshold=0.25)

        x_suspect = np.array([0.85, 0.25, 0.50])
        q_spec = tracker.prepare_predictable_alternative(wm, np.vstack([X_seed, x_suspect]))
        # Inject an outlier at the end
        y_with_outlier = np.append(y_seed, float(physics_null.evaluate(x_suspect[None, :])[0]) + 2.8)
        meas = [WetLabMeasurement(x, float(y), 0) for x, y in zip(np.vstack([X_seed, x_suspect]), y_with_outlier)]
        y_c, gidx = wm.add_observations(meas)
        snap = tracker.update(np.vstack([X_seed, x_suspect]), y_c, gidx, wm.base_model, q_spec)

        # Force an alarm snapshot pointing to the outlier to test ReplicationGate directly
        from dataclasses import replace

        forced_snap = replace(snap, alarm_triggered=True, e_value=100.0)
        pending = gate.process_round(1, wm, tracker, forced_snap)
        self.assertEqual(len(pending), 2)
        self.assertEqual(gate.state, "PENDING_REPLICATION")

        # Replicates return clean null values at the requested point -> should dismiss
        x_check_null = pending[0]
        y_clean_rep = float(physics_null.evaluate(x_check_null[None, :])[0])
        rep_meas = [
            WetLabMeasurement(x_check_null, y_clean_rep + 0.02, 1),
            WetLabMeasurement(x_check_null, y_clean_rep - 0.01, 1),
        ]
        wm.start_session(1, [2.0, 2.0])
        rep_yc, rep_gidx = wm.add_observations(rep_meas, slot_types=["replication", "replication"])
        gate.process_round(1, wm, tracker, forced_snap, replicate_y_corr=rep_yc, replicate_global_indices=rep_gidx)
        self.assertEqual(gate.state, "MONITORING")
        self.assertEqual(wm.base_model.active_edits, ())
        self.assertEqual(gate.events[-1].event_type, "REPLICATION_DISMISSED")

        # 2) True missing mechanism confirmation test
        physics_mis = GroundTruthPhysics("hill_saturation")
        X_m = rng.uniform(0, 1, size=(18, 3))
        y_m = physics_mis.evaluate(X_m) + rng.normal(0, 0.04, size=18)
        wm2 = VirtualLabWorldModel(
            base_model=BasePhysicsModel(),
            residual_model=StudentTResidualGP(),
            drift_filter=SessionDriftFilter(certified_ref_value=2.0),
        )
        wm2.start_session(0, [2.0, 2.0])
        wm2.calibrate_initial([WetLabMeasurement(x, float(y), 0) for x, y in zip(X_m, y_m)])

        tracker2 = SequentialEvidenceTracker(alpha=0.05, min_obs_before_alarm=4)
        gate2 = RevisionGate(n_replicates=2, replicate_residual_threshold=0.25)
        x_miss = np.array([0.92, 0.45, 0.50])
        q_spec2 = tracker2.prepare_predictable_alternative(wm2, np.vstack([X_m, x_miss]))
        y_m_all = np.append(y_m, float(physics_mis.evaluate(x_miss[None, :])[0]))
        X_m_all = np.vstack([X_m, x_miss])
        yc2, gidx2 = wm2.add_observations([WetLabMeasurement(x, float(y), 0) for x, y in zip(X_m_all, y_m_all)])
        snap2 = tracker2.update(X_m_all, yc2, gidx2, wm2.base_model, q_spec2)
        forced_snap2 = replace(snap2, alarm_triggered=True, e_value=100.0)

        pending2 = gate2.process_round(1, wm2, tracker2, forced_snap2)
        self.assertEqual(len(pending2), 2)
        x_check = pending2[0]
        y_true_check = float(physics_mis.evaluate(x_check[None, :])[0])
        wm2.start_session(1, [2.0, 2.0])
        rep_yc2, rep_gidx2 = wm2.add_observations(
            [WetLabMeasurement(x_check, y_true_check + 0.01, 1), WetLabMeasurement(x_check, y_true_check - 0.02, 1)],
            slot_types=["replication", "replication"],
        )
        gate2.process_round(1, wm2, tracker2, forced_snap2, replicate_y_corr=rep_yc2, replicate_global_indices=rep_gidx2)
        self.assertEqual(gate2.state, "MONITORING")
        self.assertIn("hill_x1", wm2.base_model.active_edits)


class TestClosedLoopSmoke(unittest.TestCase):
    def test_full_closed_loop_recovers_both_mechanisms(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
        res = run_experiment(cfg, seed=42, verbose=False)
        summary = res["summary"]
        self.assertTrue(summary["both_true_discovered"], msg=f"Got edits: {summary['final_active_edits']}")
        self.assertLess(summary["final_test_rmse"], 0.15)
        self.assertLess(summary["final_simple_regret"], 0.15)
        self.assertLess(summary["drift_rmse"], 0.10)


if __name__ == "__main__":
    unittest.main()
