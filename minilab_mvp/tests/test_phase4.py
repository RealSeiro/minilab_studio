"""Tests for Phase 4: Real Nature 2021 Dataset Oracle, CNN/Physics-Informed CVAE, and Web integration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.multimodal import IMAGE_SIZE, MultimodalAssayGenerator
from env.real_dataset_oracle import RealDatasetOracle
from env.wetlab_oracle import GroundTruthPhysics, create_oracle
from models.generative_world_model import MultimodalGenerativeWorldModel
from web.server import AgentStepRequest, RehearseRequest, ResetRequest, rehearse_protocol, reset_session, run_agent_step


class TestRealDatasetOracle(unittest.TestCase):
    def test_real_direct_arylation_oracle_loads_and_measures(self) -> None:
        oracle = create_oracle("real_direct_arylation", seed=42)
        self.assertIsInstance(oracle, RealDatasetOracle)
        self.assertGreater(oracle.physics.n_real_reactions, 1500)

        x_opt, y_opt = oracle.physics.global_optimum()
        self.assertEqual(x_opt.shape, (3,))
        self.assertGreater(y_opt, 4.0)
        self.assertLessEqual(y_opt, 6.0)

        refs = oracle.measure_reference(1)
        self.assertEqual(len(refs), 2)
        batch = oracle.measure_batch(np.array([[0.2, 0.3, 0.4], [0.8, 0.7, 0.9]]), session_id=1)
        self.assertEqual(len(batch), 2)
        self.assertFalse(hasattr(batch[0], "y_true"))


class TestMultimodalCNNAndPhysics(unittest.TestCase):
    def test_multimodal_cnn_and_physics_informed_losses(self) -> None:
        rng = np.random.default_rng(7)
        phys = GroundTruthPhysics("hill_and_interaction")
        gen = MultimodalAssayGenerator(phys, seed=7)

        X_train = rng.uniform(0.0, 1.0, size=(36, 3))
        y_train = phys.evaluate(X_train) + rng.normal(0.0, 0.05, size=36)
        s_tr, p_tr, i_tr = gen.measure_batch_multimodal(X_train)
        self.assertEqual(i_tr.shape, (36, IMAGE_SIZE, IMAGE_SIZE))

        X_test = rng.uniform(0.0, 1.0, size=(40, 3))
        s_te, p_te, i_te = gen.evaluate_clean_multimodal(X_test)

        gwm = MultimodalGenerativeWorldModel(seed=7)
        s0, p0, i0 = gwm.evaluate_multimodal_rmse(X_test, s_te, p_te, i_te)
        gwm.fit_online(X_train, s_tr, p_tr, y_train, images=i_tr, epochs=45)
        s1, p1, i1 = gwm.evaluate_multimodal_rmse(X_test, s_te, p_te, i_te)

        self.assertLess(s1, s0 * 0.5)
        self.assertLess(p1, p0 * 0.5)
        self.assertLess(i1, i0 * 0.65)

        reh = gwm.rehearse(np.array([0.85, 0.85, 0.60]), n_samples=10)
        self.assertEqual(len(reh["image_mean"]), IMAGE_SIZE)
        self.assertEqual(len(reh["image_mean"][0]), IMAGE_SIZE)
        pm = reh["physics_metrics"]
        self.assertLess(pm["non_negativity_violation"], 0.02)
        self.assertLess(pm["t0_boundary_error"], 0.08)


class TestWebPhase4Integration(unittest.TestCase):
    def test_web_session_real_dataset_and_image_rehearse(self) -> None:
        st_reset = reset_session(
            ResetRequest(scenario="real_direct_arylation", seed=42, agent_mode="local")
        )
        self.assertEqual(st_reset["scenario"], "real_direct_arylation")
        self.assertIn("latest_image_rmse", st_reset)

        reh = rehearse_protocol(RehearseRequest(x1=0.60, x2=0.70, x3=0.85))
        self.assertEqual(len(reh["image_mean"]), IMAGE_SIZE)
        self.assertIn("physics_metrics", reh)

        step = run_agent_step(AgentStepRequest(n_rounds=1))
        self.assertEqual(step["state"]["session_id"], 1)
        self.assertEqual(step["state"]["scenario"], "real_direct_arylation")


if __name__ == "__main__":
    unittest.main()
