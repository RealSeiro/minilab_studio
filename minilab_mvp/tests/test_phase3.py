"""Tests for Phase 3: complexity calibration, multimodal generator, PyTorch CVAE, and Web integration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.multimodal import MultimodalAssayGenerator, WAVELENGTHS
from env.wetlab_oracle import GroundTruthPhysics
from models.base_physics import BasePhysicsModel
from models.generative_world_model import MultimodalGenerativeWorldModel
from web.server import RehearseRequest, ResetRequest, get_state, rehearse_protocol, reset_session


class TestComplexityCalibration(unittest.TestCase):
    def test_dynamic_edit_complexity_calibration(self) -> None:
        rng = np.random.default_rng(123)
        X = rng.uniform(0.0, 1.0, size=(55, 3))

        # 1) On true hill_and_interaction data, hill_x1 beats hardcoded tanh_x1
        phys_hill = GroundTruthPhysics("hill_and_interaction")
        y_hill = phys_hill.evaluate(X) + rng.normal(0.0, 0.06, size=55)

        m_base = BasePhysicsModel(active_edits=("interaction_x1_x2",)).fit(X, y_hill)
        m_hill = m_base.clone_with_edit("hill_x1").fit(X, y_hill)
        m_dyn = m_base.clone()
        m_dyn.register_dynamic_edit("tanh_x1", "tanh(6 * (x1 - 0.55))")
        self.assertEqual(m_dyn.dynamic_edits["tanh_x1"].extra_params, 2)
        m_tanh = m_dyn.clone_with_edit("tanh_x1").fit(X, y_hill)
        self.assertGreaterEqual(m_tanh.param_count, m_hill.param_count)
        self.assertGreater(m_hill.bic(X, y_hill), m_tanh.bic(X, y_hill))

        # 2) On genuine sigmoid data, sigmoid_x1 still decisively beats M0
        phys_null = GroundTruthPhysics("well_specified_null")
        y_sig = phys_null.evaluate(X) + 2.4 / (1.0 + np.exp(-12.0 * (X[:, 0] - 0.55))) + rng.normal(0.0, 0.05, size=55)
        m0 = BasePhysicsModel().fit(X, y_sig)
        m_sig_base = m0.clone()
        m_sig_base.register_dynamic_edit("sigmoid_x1", "1 / (1 + exp(-12 * (x1 - 0.55)))")
        m_sig = m_sig_base.clone_with_edit("sigmoid_x1").fit(X, y_sig)
        self.assertGreater(m_sig.bic(X, y_sig), m0.bic(X, y_sig) + 20.0)


class TestMultimodalGenerativeWorldModel(unittest.TestCase):
    def test_multimodal_assay_generator_physics(self) -> None:
        phys = GroundTruthPhysics("hill_and_interaction")
        gen = MultimodalAssayGenerator(phys, seed=7)
        X = np.array(
            [
                [0.15, 0.15, 0.50],  # low x1, low x2
                [0.90, 0.15, 0.50],  # high x1 -> 615nm Hill peak jumps
                [0.90, 0.90, 0.50],  # high x1 & high x2 -> 445nm thermal peak jumps
            ],
            dtype=float,
        )
        spectra, proc = gen.evaluate_clean(X)
        self.assertEqual(spectra.shape, (3, 40))
        self.assertEqual(proc.shape, (3, 20))

        idx_615 = int(np.argmin(np.abs(WAVELENGTHS - 615.0)))
        idx_445 = int(np.argmin(np.abs(WAVELENGTHS - 445.0)))
        self.assertGreater(spectra[1, idx_615], spectra[0, idx_615] + 0.5)
        self.assertGreater(spectra[2, idx_445], spectra[1, idx_445] + 0.4)

    def test_generative_world_model_online_learning(self) -> None:
        rng = np.random.default_rng(42)
        phys = GroundTruthPhysics("hill_and_interaction")
        gen = MultimodalAssayGenerator(phys, seed=42)

        X_train = rng.uniform(0.0, 1.0, size=(32, 3))
        y_train = phys.evaluate(X_train) + rng.normal(0.0, 0.05, size=32)
        spec_train, proc_train = gen.measure_batch(X_train)

        X_test = rng.uniform(0.0, 1.0, size=(40, 3))
        spec_test, proc_test = gen.evaluate_clean(X_test)

        gwm = MultimodalGenerativeWorldModel(seed=42)
        s0, p0 = gwm.evaluate_rmse(X_test, spec_test, proc_test)
        loss = gwm.fit_online(X_train, spec_train, proc_train, y_train, epochs=45)
        self.assertTrue(np.isfinite(loss))
        s1, p1 = gwm.evaluate_rmse(X_test, spec_test, proc_test)

        self.assertLess(s1, s0 * 0.5)
        self.assertLess(p1, p0 * 0.5)

        reh = gwm.rehearse(np.array([0.85, 0.25, 0.70]), n_samples=12)
        self.assertEqual(len(reh["spectrum_mean"]), 40)
        self.assertEqual(len(reh["process_mean"]), 20)
        self.assertEqual(len(reh["latent_z"]), 8)
        self.assertGreater(float(np.mean(reh["spectrum_std"])), 0.0)
        self.assertEqual(len(reh["nearest_experiments"]), 3)


class TestWebMultimodalIntegration(unittest.TestCase):
    def test_web_session_multimodal_rehearse(self) -> None:
        st_reset = reset_session(
            ResetRequest(scenario="hill_and_interaction", seed=42, agent_mode="local")
        )
        self.assertIn("latest_spectrum_rmse", st_reset)
        self.assertIn("latest_process_rmse", st_reset)

        reh = rehearse_protocol(RehearseRequest(x1=0.80, x2=0.25, x3=0.70))
        self.assertEqual(len(reh["spectrum_mean"]), 40)
        self.assertEqual(len(reh["spectrum_std"]), 40)
        self.assertEqual(len(reh["process_mean"]), 20)
        self.assertEqual(len(reh["process_std"]), 20)
        self.assertIn("spectral_features", reh)
        self.assertGreaterEqual(len(reh["nearest_experiments"]), 1)

        st = get_state()
        self.assertIn("latest_real_multimodal", st)


if __name__ == "__main__":
    unittest.main()
