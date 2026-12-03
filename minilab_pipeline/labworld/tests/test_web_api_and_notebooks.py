"""Web API Route Handler Tests (Sandbox-Safe) + 4 Colab Notebook JSON/Syntax Verification."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest
from fastapi import HTTPException

from labworld.domain.session import UniversalLabSession
from labworld.web.server import (
    ChatReq,
    CreateDomainReq,
    CsvImportReq,
    RecordResultReq,
    RehearseReq,
    SwitchDomainReq,
    create_app,
)
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3


def _get_endpoint(app, path: str, method: str = "GET"):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise KeyError(f"Route {method} {path} not found")


class TestWebAPIAndNotebooks(unittest.TestCase):
    def test_fastapi_full_workflow_and_validation(self) -> None:
        pfn = PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=120, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sess = UniversalLabSession(
                initial_domain="perovskite_multimodal",
                registry_dir=tdir / "domains",
                db_path=tdir / "lab.db",
                pfn=pfn,
            )
            try:
                sess.seed_example_observations(n=5)
                app = create_app(session=sess)

                st = _get_endpoint(app, "/api/state", "GET")()
                self.assertEqual(st["domain"]["domain_id"], "perovskite_multimodal")

                # Stale domain keys with strict_keys=True must raise HTTP 400 (never 500)
                reh_ep = _get_endpoint(app, "/api/rehearse", "POST")
                with self.assertRaises(HTTPException) as ctx:
                    reh_ep(RehearseReq(record={"Salt_Conc": 1.2}, strict_keys=True))
                self.assertEqual(ctx.exception.status_code, 400)

                # Switch domain
                sw_ep = _get_endpoint(app, "/api/switch_domain", "POST")
                sw = sw_ep(SwitchDomainReq(domain_id="battery_electrolyte"))
                self.assertEqual(sw["domain"]["domain_id"], "battery_electrolyte")

                # Create new domain via NL API
                cr_ep = _get_endpoint(app, "/api/domains", "POST")
                cr = cr_ep(CreateDomainReq(nl_prompt="온도 40~140도, 촉매 A/B/C 로 수율 최대화", domain_id_hint="api_cat", commit=True))
                self.assertEqual(cr["state"]["domain"]["domain_id"], "api_cat")

                # CSV import preview & commit
                csv_txt = "Temperature,Catalyst,Yield\n60,A,52.0\n90,B,74.0\n120,C,81.0\n"
                prev = _get_endpoint(app, "/api/import_csv/preview", "POST")(CsvImportReq(csv_text=csv_txt))
                self.assertEqual(prev["row_count"], 3)
                comm = _get_endpoint(app, "/api/import_csv/commit", "POST")(CsvImportReq(csv_text=csv_txt))
                self.assertEqual(comm["imported"], 3)

                # Chat requesting physical run -> approval card without executing
                ch = _get_endpoint(app, "/api/chat", "POST")(ChatReq(message="수동 SOP로 Temperature=95 Catalyst=B 실험 실행해줘"))
                appr = ch["pending_approval"]
                self.assertIsNotNone(appr)

                # Approve -> executes -> pending run -> record_result -> report
                ap = _get_endpoint(app, "/api/approve/{approval_id}", "POST")(appr["approval_id"])
                run_id = ap["execution"]["run_id"]
                self.assertEqual(ap["execution"]["status"], "pending")

                rr = _get_endpoint(app, "/api/record_result", "POST")(
                    RecordResultReq(run_id=run_id, outcomes={"Yield": 85.4})
                )
                self.assertEqual(rr["n_obs"], 4)

                rep = _get_endpoint(app, "/api/report", "GET")()
                self.assertIn("api_cat", rep.body.decode("utf-8"))
            finally:
                sess.store.close()

    def test_colab_notebooks_valid_json_and_python_syntax(self) -> None:
        nb_dir = Path(__file__).resolve().parents[2] / "notebooks"
        expected = [
            "01_pfn_v3_pretrain.ipynb",
            "02_brain_sft_chat_tools.ipynb",
            "03_brain_lm2lm_dapo.ipynb",
            "04_serve_vllm_multilora.ipynb",
        ]
        for fname in expected:
            p = nb_dir / fname
            self.assertTrue(p.exists(), f"Missing notebook {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("cells", data)
            for cell in data["cells"]:
                if cell.get("cell_type") == "code":
                    src_lines = [l for l in cell["source"] if not l.lstrip().startswith(("!", "%"))]
                    src = "".join(src_lines).strip()
                    if src:
                        ast.parse(src)


if __name__ == "__main__":
    unittest.main()
