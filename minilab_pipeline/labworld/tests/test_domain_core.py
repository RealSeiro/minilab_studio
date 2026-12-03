"""Phase 1 Tests: DomainSpecV2, Registry, SQLite DatasetStore, CSV import, NL builder, UniversalLabSession."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from labworld.domain.dataset import DatasetStore
from labworld.domain.nl_builder import NLDomainBuilder
from labworld.domain.registry import DomainRegistry
from labworld.domain.session import UniversalLabSession
from labworld.domain.spec import ConstraintSpec, DomainSpecV2, ObjectiveSpec, SafetyLimit, VariableSpecV2


class TestDomainCore(unittest.TestCase):
    def test_spec_validation_json_roundtrip_and_constraints(self) -> None:
        spec = DomainSpecV2(
            domain_id="catalyst_test",
            name="Catalyst Screen",
            description="Test mixed domain",
            variables=[
                VariableSpecV2("Temp", "continuous", 40.0, 160.0, unit="C"),
                VariableSpecV2("Cycles", "integer", 1, 10, unit="x"),
                VariableSpecV2("Solvent", "categorical", choices=["DMF", "DMSO", "THF"]),
                VariableSpecV2("Ligand", "smiles", choices=["c1ccccc1P", "CC(C)P"]),
            ],
            objectives=[
                ObjectiveSpec("Yield", "maximize", unit="%", range_low=0.0, range_high=100.0, weight=0.7),
                ObjectiveSpec("Impurity", "minimize", unit="%", range_low=0.0, range_high=20.0, weight=0.3),
            ],
            constraints=[
                ConstraintSpec("cap", "linear_inequality", {"Temp": 1.0, "Cycles": 10.0}, rhs=220.0),
                ConstraintSpec("ban_thf", "forbidden_combo", forbidden={"Solvent": "THF", "Ligand": "CC(C)P"}),
            ],
            safety_limits=[SafetyLimit("Temp", max_safe=155.0, severity="block", message="Over-temp")],
        )
        restored = DomainSpecV2.from_json(spec.to_json())
        self.assertEqual(restored.domain_id, spec.domain_id)
        self.assertEqual(restored.dim, 4)

        # Safe missing/None coercion (no TypeError!)
        clean, errs = restored.validate_record({"Temp": None, "Solvent": "dmf"}, coerce=True, strict_keys=False)
        self.assertEqual(errs, [])
        self.assertEqual(clean["Solvent"], "DMF")

        # Strict key check rejects stale domain payload cleanly
        _, strict_errs = restored.validate_record({"Anneal_Temp": 120.0}, strict_keys=True)
        self.assertTrue(len(strict_errs) > 0)

        ok, viols, _ = restored.check_constraints({"Temp": 150.0, "Cycles": 8, "Solvent": "THF", "Ligand": "CC(C)P"})
        self.assertFalse(ok)
        self.assertEqual(len(viols), 2)

        safe_ok, _, blocks = restored.check_safety({"Temp": 159.0})
        self.assertFalse(safe_ok)
        self.assertEqual(len(blocks), 1)

    def test_registry_sqlite_csv_and_manual_session_without_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sess = UniversalLabSession(
                initial_domain="perovskite_multimodal",
                registry_dir=tdir / "domains",
                db_path=tdir / "lab.db",
            )
            try:
                self.assertGreaterEqual(len(sess.registry.list_ids()), 3)

                # Create custom domain via NL without code edits or oracle
                nl = NLDomainBuilder()
                custom_spec, _ = nl.build_draft(
                    "반응온도 50~180도, 용매 DMF/DMSO/MeCN, 농도 0.1~1.0M 으로 수율 최대화",
                    domain_id_hint="custom_nl_chem",
                )
                sess.create_domain(custom_spec, switch_to=True)
                self.assertEqual(sess.domain.domain_id, "custom_nl_chem")

                # CSV import 20 rows
                csv_lines = ["Temperature,Solvent,Concentration,Yield"]
                for i in range(20):
                    t = 60 + i * 5
                    sol = ["DMF", "DMSO", "MeCN"][i % 3]
                    c = 0.2 + 0.03 * i
                    y = 40.0 + 0.25 * (t - 60) + (8.0 if sol == "DMSO" else 0.0)
                    csv_lines.append(f"{t},{sol},{c:.2f},{y:.2f}")
                csv_text = "\n".join(csv_lines)

                preview = sess.suggest_csv_mapping(csv_text)
                self.assertEqual(preview["row_count"], 20)
                imp = sess.import_csv(csv_text)
                self.assertEqual(imp["imported"], 20)
                self.assertEqual(sess.world_model.n_obs, 20)

                # Rehearse & propose without any oracle!
                reh = sess.rehearse(sess.domain.default_record(), strict_keys=False)
                self.assertIn("ci90", reh["primary"])
                props = sess.propose_experiments(n=2, strategy="balanced")
                self.assertEqual(len(props["proposals"]), 2)

                # Execute on human backend -> pending -> record_result updates world model
                ex = sess.execute_experiment(props["proposals"][0]["conditions"], backend_name="human")
                self.assertEqual(ex["status"], "pending")
                rec_res = sess.record_result(ex["run_id"], {sess.domain.primary_objective.name: 88.5})
                self.assertEqual(rec_res["n_obs"], 21)

                # Export project & markdown report
                proj = sess.store.export_project(sess.domain)
                self.assertEqual(len(proj["runs"]), 21)
                md = sess.generate_markdown_report()
                self.assertIn("LabWorld v4 Experiment Notebook", md)
            finally:
                sess.store.close()


if __name__ == "__main__":
    unittest.main()
