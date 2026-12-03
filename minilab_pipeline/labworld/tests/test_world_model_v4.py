"""Phase 2 Tests: MixedInputEncoder, PFN v3, LabWorldV4 multi-objective, Conformal CI90, Acquisition."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
import torch

from labworld.domain.spec import ConstraintSpec, DomainSpecV2, ObjectiveSpec, VariableSpecV2
from labworld.world_model.acquisition import MultiObjectiveAcquisition
from labworld.world_model.core import LabWorldV4
from labworld.world_model.encoder import MixedEncodedBatch, MixedInputEncoder
from labworld.world_model.pfn_prior import ExpandedScientificPriorSampler
from labworld.world_model.pfn_v3 import (
    InContextLabPFNv3,
    PretrainedLabPFNv3,
    heteroscedastic_nll_loss,
    save_pfn_v3_checkpoint,
)


class TestWorldModelV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pfn = PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=120, seed=42)

    def test_pfn_v3_mixed_forward_and_missing_mask(self) -> None:
        sampler = ExpandedScientificPriorSampler(seed=11)
        b = sampler.sample_batch(batch_size=4, n_ctx=12, n_qry=6)
        model = InContextLabPFNv3()
        t = {k: torch.from_numpy(v) for k, v in b.items()}
        mean, std = model(
            t["x_ctx_cont"], t["ctx_cont_mask"], t["x_ctx_cat"], t["ctx_cat_mask"], t["y_ctx"],
            t["x_qry_cont"], t["qry_cont_mask"], t["x_qry_cat"], t["qry_cat_mask"],
        )
        self.assertEqual(tuple(mean.shape), (4, 6))
        self.assertEqual(tuple(std.shape), (4, 6))
        self.assertTrue(torch.all(std > 0))
        loss = heteroscedastic_nll_loss(mean, std, t["y_qry"])
        self.assertTrue(torch.isfinite(loss))

        # Verify config-bundled checkpoint roundtrip with larger d_model=192, d_cat_emb=16 (no overwrite!)
        with tempfile.TemporaryDirectory() as tmp:
            big_ckpt = Path(tmp) / "pfn_192.pt"
            big_model = InContextLabPFNv3(d_model=192, d_cat_emb=16)
            save_pfn_v3_checkpoint(big_model, big_ckpt)
            loaded = PretrainedLabPFNv3(checkpoint_path=big_ckpt, auto_pretrain=False)
            self.assertEqual(loaded.model.d_model, 192)
            self.assertEqual(loaded.model.d_cat_emb, 16)

            # Verify per-context z-score keeps skewed low y_ctx near [0.08..0.12] instead of pulling to 0.5
            xc = np.random.default_rng(1).uniform(0, 1, size=(8, 16)).astype(np.float32)
            cm = np.ones((8, 16), dtype=np.float32)
            xk = np.zeros((8, 6), dtype=np.int64)
            km = np.zeros((8, 6), dtype=np.float32)
            ctx_b = MixedEncodedBatch(xc, cm, xk, km)
            y_low = np.linspace(0.08, 0.12, 8, dtype=np.float32)
            m_low, _ = self.pfn.predict(ctx_b, y_low, ctx_b)
            self.assertLess(float(np.mean(m_low)), 0.22)

    def test_labworld_v4_multiobj_constraints_conformal_and_latency(self) -> None:
        spec = DomainSpecV2(
            domain_id="wm_test_10d",
            name="10-Var Mixed Domain",
            description="Test high-dim mixed variables + multi-objective + conformal CI90",
            variables=[
                VariableSpecV2("x1", "continuous", 0.0, 10.0),
                VariableSpecV2("x2", "continuous", 0.0, 10.0),
                VariableSpecV2("x3", "continuous", 0.0, 10.0),
                VariableSpecV2("x4", "integer", 1, 5),
                VariableSpecV2("cat1", "categorical", choices=["A", "B", "C"]),
                VariableSpecV2("lig", "smiles", choices=["c1ccccc1P", "CC(C)P(C)C", "CCO"]),
            ],
            objectives=[
                ObjectiveSpec("Yield", "maximize", unit="%", range_low=0.0, range_high=100.0, weight=0.7),
                ObjectiveSpec("Cost", "minimize", unit="$", range_low=0.0, range_high=50.0, weight=0.3),
            ],
            constraints=[
                ConstraintSpec("sum_cap", "linear_inequality", {"x1": 1.0, "x2": 1.0}, rhs=15.0),
            ],
        )
        enc = MixedInputEncoder(spec)
        # Missing fields must not raise TypeError
        mixed = enc.encode_mixed([{"x1": 2.0, "cat1": None}, {"x2": 5.0, "lig": "CCO"}])
        self.assertEqual(mixed.x_cont.shape, (2, 16))
        self.assertEqual(mixed.cont_mask[0, 1], 0.0)

        wm = LabWorldV4(spec, pfn=self.pfn)
        rng = np.random.default_rng(7)
        for rec in spec.sample_random(30, rng=rng, respect_constraints=False):
            y1 = 40.0 + 3.5 * rec["x1"] - 0.5 * (rec["x2"] - 5.0) ** 2 + (12.0 if rec["cat1"] == "B" else 0.0) + rng.normal(0.0, 3.0)
            y2 = 15.0 + 1.8 * rec["x1"] + 1.0 * rec["x4"] + rng.normal(0.0, 1.5)
            wm.observe(rec, {"Yield": float(np.clip(y1, 0, 100)), "Cost": float(np.clip(y2, 0, 50))})

        # Latency check (< 200ms single rehearsal)
        t0 = time.perf_counter()
        pred = wm.predict({"x1": 8.5, "x2": 8.0, "x3": 3.0, "x4": 3, "cat1": "B", "lig": "c1ccccc1P"})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 200.0)

        # Constraint violation detected (8.5 + 8.0 = 16.5 > 15.0)
        self.assertGreater(pred.constraint_violation_prob, 0.5)
        self.assertEqual(pred.verdict, "CONSTRAINT_VIOLATION")

        honesty = wm.get_honesty_metrics()
        cov = honesty["objectives"]["Yield"]["ci90_coverage"]
        self.assertIsNotNone(cov)
        self.assertGreaterEqual(cov, 0.65)

        acq = MultiObjectiveAcquisition()
        props = acq.propose(wm, n=3, strategy="balanced")
        self.assertEqual(len(props), 3)
        # Ensure proposed batch is diverse (not 3 identical conditions)
        self.assertGreater(len({str(p["conditions"]) for p in props}), 1)


if __name__ == "__main__":
    unittest.main()
