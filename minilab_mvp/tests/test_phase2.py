"""Unit and integration tests for Phase 2: LLM Scientist, Dynamic Hypotheses, and Web UI."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_scientist import LLMScientistAgent
from agent.selector import DualPurposeSelector
from env.wetlab_oracle import GroundTruthPhysics, WetLabMeasurement
from evolution.evidence import SequentialEvidenceTracker
from evolution.llm_hypothesis import LLMHypothesisGenerator
from evolution.revision_gate import RevisionGate
from models.base_physics import BasePhysicsModel, safe_compile_expression
from models.drift_filter import SessionDriftFilter
from models.residual_gp import StudentTResidualGP
from models.world_model import VirtualLabWorldModel
from web.server import (
    AgentStepRequest,
    RehearseRequest,
    ResetRequest,
    WetLabRunRequest,
    app,
    get_heatmap,
    get_state,
    rehearse_protocol,
    reset_session,
    run_agent_step,
    run_wetlab,
    serve_index,
)


class TestSafeSymbolicAndDynamicHypotheses(unittest.TestCase):
    def test_safe_compile_expression_valid_and_unsafe_rejection(self) -> None:
        fn = safe_compile_expression("1 / (1 + exp(-10 * (x1 - 0.5))) + 0.5 * x2 * x3")
        X = np.array([[0.5, 0.4, 0.6], [0.9, 0.2, 0.8]])
        out = fn(X)
        self.assertEqual(out.shape, (2,))
        self.assertAlmostEqual(float(out[0]), 0.5 + 0.5 * 0.4 * 0.6, places=5)

        for unsafe in (
            "__import__('os').system('echo hi')",
            "x1.__class__.__mro__",
            "open('secret.txt').read()",
            "z1 + x2",
            "lambda x: x1",
        ):
            with self.assertRaises(ValueError):
                safe_compile_expression(unsafe)

    def test_llm_hypothesis_generator_integrates_with_revision_gate(self) -> None:
        rng = np.random.default_rng(77)
        X = rng.uniform(0.0, 1.0, size=(30, 3))
        # Custom hidden sigmoid + interaction outside built-in hill n=8
        phys = GroundTruthPhysics("well_specified_null")
        y = phys.evaluate(X) + 2.2 / (1.0 + np.exp(-12.0 * (X[:, 0] - 0.55))) + rng.normal(0.0, 0.05, size=30)

        wm = VirtualLabWorldModel(
            base_model=BasePhysicsModel(),
            residual_model=StudentTResidualGP(),
            drift_filter=SessionDriftFilter(certified_ref_value=2.0),
        )
        wm.start_session(0, [2.0, 2.0])
        wm.calibrate_initial([WetLabMeasurement(row, float(val), 0) for row, val in zip(X, y)])

        hyp_gen = LLMHypothesisGenerator(mode="local")
        props = hyp_gen.propose_candidates(X, y, wm.base_model, max_candidates=3)
        self.assertGreaterEqual(len(props), 1)
        self.assertTrue(any(p.name == "sigmoid_x1" for p in props))

        # Test dynamic edit clone + RevisionGate acceptance
        m_test = wm.base_model.clone()
        m_test.register_dynamic_edit("sigmoid_x1", "1 / (1 + exp(-12 * (x1 - 0.55)))")
        m_test_up = m_test.clone_with_edit("sigmoid_x1").fit(X, y)
        self.assertGreater(m_test_up.bic(X, y), wm.base_model.bic(X, y) + 10.0)


class TestLLMScientistAgent(unittest.TestCase):
    def _make_world(self) -> tuple[VirtualLabWorldModel, DualPurposeSelector, SequentialEvidenceTracker, RevisionGate]:
        rng = np.random.default_rng(12)
        phys = GroundTruthPhysics("hill_and_interaction")
        X = rng.uniform(0.0, 1.0, size=(14, 3))
        y = phys.evaluate(X) + rng.normal(0.0, 0.05, size=14)
        wm = VirtualLabWorldModel(
            base_model=BasePhysicsModel(),
            residual_model=StudentTResidualGP(),
            drift_filter=SessionDriftFilter(certified_ref_value=2.0),
        )
        wm.start_session(0, [2.0, 2.0])
        wm.calibrate_initial([WetLabMeasurement(r, float(v), 0) for r, v in zip(X, y)])
        selector = DualPurposeSelector(n_candidates=300, seed=12)
        tracker = SequentialEvidenceTracker(alpha=0.05, min_obs_before_alarm=4)
        gate = RevisionGate(n_replicates=2)
        return wm, selector, tracker, gate

    def test_local_scientist_rehearses_and_honors_replication_gate(self) -> None:
        wm, selector, tracker, gate = self._make_world()
        agent = LLMScientistAgent(mode="local", seed=12)

        dec = agent.plan_round(
            session_id=1,
            world_model=wm,
            selector=selector,
            evidence_tracker=tracker,
            revision_gate=gate,
            batch_size=4,
            n_opt_slots=2,
            n_fals_slots=2,
        )
        self.assertEqual(dec.backend_used, "local")
        self.assertGreaterEqual(dec.n_rehearsed, 48)
        self.assertEqual(len(dec.selected), 4)
        self.assertTrue(len(dec.hypothesis) > 5)
        self.assertTrue(all(len(p.rationale) > 5 for p in dec.selected))

        # Force pending replication state and confirm mandatory override
        X_act, y_act = wm.active_data()
        q_spec = tracker.prepare_predictable_alternative(wm, X_act)
        snap = tracker.update(X_act, y_act, list(range(len(y_act))), wm.base_model, q_spec)
        forced_snap = replace(snap, alarm_triggered=True, e_value=100.0)
        pending = gate.process_round(1, wm, tracker, forced_snap)
        self.assertEqual(len(pending), 2)

        dec_rep = agent.plan_round(
            session_id=2,
            world_model=wm,
            selector=selector,
            evidence_tracker=tracker,
            revision_gate=gate,
            batch_size=4,
            n_opt_slots=2,
            n_fals_slots=2,
        )
        rep_count = sum(1 for p in dec_rep.selected if p.slot_type == "replication")
        self.assertEqual(rep_count, 2)

    def test_gemini_function_calling_loop_with_mock_client(self) -> None:
        wm, selector, tracker, gate = self._make_world()

        class _FakeInteractions:
            def __init__(self) -> None:
                self.calls: list[dict] = []
                self.turn = 0

            def create(self, **kwargs):
                self.calls.append(kwargs)
                self.turn += 1
                if self.turn == 1:
                    return SimpleNamespace(
                        id="int_1",
                        steps=[SimpleNamespace(type="function_call", id="c1", name="inspect_world_model", arguments={})],
                        output_text=None,
                    )
                if self.turn == 2:
                    return SimpleNamespace(
                        id="int_2",
                        steps=[
                            SimpleNamespace(
                                type="function_call",
                                id="c2",
                                name="rehearse_in_silico",
                                arguments={"protocols": [[0.8, 0.2, 0.7], [0.2, 0.8, 0.5]]},
                            )
                        ],
                        output_text=None,
                    )
                if self.turn == 3:
                    return SimpleNamespace(
                        id="int_3",
                        steps=[
                            SimpleNamespace(
                                type="function_call",
                                id="c3",
                                name="submit_real_experiments",
                                arguments={
                                    "hypothesis": "고농도 x1 및 저온 x2 구간 탐색",
                                    "rehearsal_summary": "2개 프로토콜 가상 리허설 완료",
                                    "experiments": [
                                        {"x": [0.8, 0.2, 0.7], "slot_type": "optimization", "rationale": "최고 수율 기대"},
                                        {"x": [0.2, 0.8, 0.5], "slot_type": "falsification", "rationale": "교호작용 반증 검증"},
                                    ],
                                },
                            )
                        ],
                        output_text=None,
                    )
                return SimpleNamespace(id="int_4", steps=[], output_text="완료")

        fake_interactions = _FakeInteractions()
        fake_client = SimpleNamespace(interactions=fake_interactions)

        agent = LLMScientistAgent(
            api_key="dummy-key",
            mode="gemini",
            client_factory=lambda _k: fake_client,
        )
        dec = agent.plan_round(
            session_id=1,
            world_model=wm,
            selector=selector,
            evidence_tracker=tracker,
            revision_gate=gate,
            batch_size=4,
            n_opt_slots=2,
            n_fals_slots=2,
        )
        self.assertEqual(dec.backend_used, "gemini")
        self.assertEqual(dec.n_rehearsed, 2)
        self.assertEqual(len(dec.selected), 4)
        self.assertEqual(fake_interactions.calls[1]["previous_interaction_id"], "int_1")
        self.assertEqual(fake_interactions.calls[2]["previous_interaction_id"], "int_2")


class TestWebServerAPI(unittest.TestCase):
    def test_fastapi_endpoints_end_to_end(self) -> None:
        registered = {getattr(route, "path", "") for route in app.routes}
        for path in ("/", "/api/state", "/api/reset", "/api/rehearse", "/api/heatmap", "/api/wetlab/run", "/api/agent/step"):
            self.assertIn(path, registered)

        resp = serve_index()
        self.assertTrue(Path(resp.path).exists())
        self.assertIn("LabWorld", Path(resp.path).read_text(encoding="utf-8"))

        st_reset = reset_session(
            ResetRequest(scenario="hill_and_interaction", seed=42, agent_mode="local")
        )
        self.assertEqual(st_reset["session_id"], 0)

        st = get_state()
        self.assertEqual(st["n_experiments"], 12)

        reh = rehearse_protocol(RehearseRequest(x1=0.75, x2=0.25, x3=0.70))
        self.assertIn("pred_mean", reh)
        self.assertEqual(reh["in_silico_count"], 1)

        hm = get_heatmap(x3=0.75, grid_n=15)
        self.assertEqual(len(hm["mean_grid"]), 15)

        wet = run_wetlab(WetLabRunRequest(protocols=[[0.75, 0.25, 0.70]]))
        self.assertEqual(wet["state"]["session_id"], 1)

        step = run_agent_step(AgentStepRequest(n_rounds=1))
        st_after = step["state"]
        self.assertEqual(st_after["session_id"], 2)
        self.assertGreater(st_after["in_silico_count"], 10)
        self.assertEqual(len(st_after["scientist_logs"]), 2)


if __name__ == "__main__":
    unittest.main()
