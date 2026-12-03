"""FastAPI Server for LabWorld v4 Universal Autonomous Laboratory OS (REST + WebSocket Chat)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from labworld.brain.orchestrator import CopilotOrchestrator
from labworld.domain.nl_builder import NLDomainBuilder
from labworld.domain.session import UniversalLabSession
from labworld.domain.spec import DomainSpecV2
from labworld.execution.plr_session import get_plr_session


class SwitchDomainReq(BaseModel):
    domain_id: str


class RehearseReq(BaseModel):
    record: Dict[str, Any]
    strict_keys: bool = True


class ProposeReq(BaseModel):
    n: int = 3
    strategy: str = "balanced"


class CompareReq(BaseModel):
    condition_a: Dict[str, Any]
    condition_b: Dict[str, Any]


class ChatReq(BaseModel):
    message: str


class CreateDomainReq(BaseModel):
    nl_prompt: Optional[str] = None
    spec: Optional[Dict[str, Any]] = None
    domain_id_hint: Optional[str] = None
    commit: bool = True


class CsvImportReq(BaseModel):
    csv_text: str
    mapping: Optional[Dict[str, Any]] = None
    source: str = "import"


class RecordResultReq(BaseModel):
    run_id: Optional[str] = None
    outcomes: Dict[str, float]
    conditions: Optional[Dict[str, Any]] = None
    source: str = "human"
    notes: str = ""


class ExecuteReq(BaseModel):
    conditions: Dict[str, Any]
    backend: str = "human"
    launch_simulator: bool = False
    use_sim_oracle: bool = False


class SeedDemoReq(BaseModel):
    n: int = 8


def create_app(
    session: Optional[UniversalLabSession] = None,
) -> FastAPI:
    app = FastAPI(title="LabWorld v4 Autonomous Laboratory OS", version="4.0")
    lab_session = session or UniversalLabSession(initial_domain="perovskite_multimodal")
    if lab_session.world_model.n_obs == 0 and lab_session.sim_source.supports(lab_session.domain.domain_id):
        lab_session.seed_example_observations(n=8)
    copilot = CopilotOrchestrator(session=lab_session)
    nl_builder = NLDomainBuilder(copilot.brain)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = Path(__file__).resolve().parent / "static" / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def api_state() -> Dict[str, Any]:
        st = lab_session.get_state()
        st["brain_status"] = copilot.brain.get_status()
        st["pending_approvals"] = copilot.list_pending_approvals()
        st["plr"] = get_plr_session().get_status()
        return st

    @app.get("/api/domains")
    def api_domains() -> List[Dict[str, Any]]:
        return [s.to_dict() for s in lab_session.registry.list_domains()]

    @app.post("/api/domains")
    def api_create_domain(req: CreateDomainReq) -> Dict[str, Any]:
        try:
            if req.spec is not None:
                spec = DomainSpecV2.from_dict(req.spec)
                msg = "Validated DomainSpecV2 JSON."
            elif req.nl_prompt:
                spec, msg = nl_builder.build_draft(req.nl_prompt, domain_id_hint=req.domain_id_hint)
            else:
                raise ValueError("Provide either 'spec' or 'nl_prompt'.")
            if not req.commit:
                return {"draft": spec.to_dict(), "message": msg}
            st = lab_session.create_domain(spec, switch_to=True)
            st["brain_status"] = copilot.brain.get_status()
            return {"created": True, "message": msg, "state": st}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/switch_domain")
    def api_switch_domain(req: SwitchDomainReq) -> Dict[str, Any]:
        try:
            st = lab_session.switch_domain(req.domain_id)
            if lab_session.world_model.n_obs == 0 and lab_session.sim_source.supports(req.domain_id):
                lab_session.seed_example_observations(n=8)
                st = lab_session.get_state()
            get_plr_session().reset_deck()
            st["brain_status"] = copilot.brain.get_status()
            st["pending_approvals"] = copilot.list_pending_approvals()
            st["plr"] = get_plr_session().get_status()
            return st
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/seed_demo")
    def api_seed_demo(req: SeedDemoReq) -> Dict[str, Any]:
        added = lab_session.seed_example_observations(n=req.n)
        return {"added": added, "state": lab_session.get_state()}

    @app.post("/api/rehearse")
    def api_rehearse(req: RehearseReq) -> Dict[str, Any]:
        try:
            return lab_session.rehearse(req.record, strict_keys=req.strict_keys)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/propose")
    def api_propose(req: ProposeReq) -> Dict[str, Any]:
        return lab_session.propose_experiments(n=req.n, strategy=req.strategy)

    @app.post("/api/explain")
    def api_explain(req: RehearseReq) -> Dict[str, Any]:
        try:
            return lab_session.explain(req.record)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/compare")
    def api_compare(req: CompareReq) -> Dict[str, Any]:
        try:
            return lab_session.compare(req.condition_a, req.condition_b)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/chat")
    def api_chat(req: ChatReq) -> Dict[str, Any]:
        return copilot.handle_user_message(req.message)

    @app.websocket("/ws/chat")
    async def ws_chat(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                msg = str(data.get("message", "")).strip()
                if not msg:
                    continue
                await websocket.send_json({"type": "status", "text": "Thinking & querying World Model..."})
                out = copilot.handle_user_message(msg)
                await websocket.send_json({"type": "reply", **out})
        except WebSocketDisconnect:
            return

    @app.post("/api/approve/{approval_id}")
    def api_approve(approval_id: str) -> Dict[str, Any]:
        try:
            res = copilot.approve_action(approval_id)
            res["plr"] = get_plr_session().get_status()
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/reject/{approval_id}")
    def api_reject(approval_id: str) -> Dict[str, Any]:
        try:
            return copilot.reject_action(approval_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/execute_direct")
    def api_execute_direct(req: ExecuteReq) -> Dict[str, Any]:
        """Direct human-clicked physical execution from UI (explicit user click IS approval)."""
        try:
            res = lab_session.execute_experiment(
                record=req.conditions,
                backend_name=req.backend,
                launch_simulator=req.launch_simulator or (req.backend == "pylabrobot"),
                use_sim_oracle=req.use_sim_oracle,
                approved_by="ui_direct_click",
            )
            res["state"] = lab_session.get_state()
            res["plr"] = get_plr_session().get_status()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/record_result")
    def api_record_result(req: RecordResultReq) -> Dict[str, Any]:
        try:
            res = lab_session.record_result(
                run_id=req.run_id,
                outcomes=req.outcomes,
                conditions=req.conditions,
                source=req.source,
                notes=req.notes,
            )
            res["state"] = lab_session.get_state()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/import_csv/preview")
    def api_import_preview(req: CsvImportReq) -> Dict[str, Any]:
        try:
            return lab_session.suggest_csv_mapping(req.csv_text)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/import_csv/commit")
    def api_import_commit(req: CsvImportReq) -> Dict[str, Any]:
        try:
            res = lab_session.import_csv(req.csv_text, mapping=req.mapping, source=req.source)
            res["state"] = lab_session.get_state()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/report")
    def api_report() -> PlainTextResponse:
        return PlainTextResponse(lab_session.generate_markdown_report(), media_type="text/markdown")

    @app.get("/api/audit")
    def api_audit(limit: int = 50) -> List[Dict[str, Any]]:
        return lab_session.store.list_audit_logs(lab_session.domain.domain_id, limit=limit)

    @app.get("/api/projects/export")
    def api_export_project() -> Dict[str, Any]:
        return lab_session.store.export_project(lab_session.domain)

    @app.post("/api/projects/import")
    def api_import_project(payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            dom, cnt = lab_session.store.import_project(payload)
            st = lab_session.create_domain(dom, switch_to=True)
            return {"restored_runs": cnt, "state": st}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/plr/status")
    def api_plr_status() -> Dict[str, Any]:
        return get_plr_session().get_status()

    @app.post("/api/plr/start")
    def api_plr_start() -> Dict[str, Any]:
        return get_plr_session().ensure_started(enable_visualizer=True)

    @app.post("/api/plr/reset")
    def api_plr_reset() -> Dict[str, Any]:
        return get_plr_session().reset_deck()

    return app


app = create_app()
