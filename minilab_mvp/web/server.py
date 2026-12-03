"""FastAPI server exposing the interactive LabWorld Virtual Laboratory."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.lab_session import InteractiveLabSession

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="LabWorld Interactive Virtual Laboratory",
    description="LLM -> World Model Rehearsal -> Selective Real Wet-Lab -> Self-Evolving World Model",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSION = InteractiveLabSession()


class ResetRequest(BaseModel):
    scenario: str = "hill_and_interaction"
    seed: int = 42
    agent_mode: str = "auto"
    api_key: str | None = None
    model: str = "gemini-4-hydrogen"
    use_llm_hypotheses: bool = True


class RehearseRequest(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    x3: float = Field(ge=0.0, le=1.0)


class WetLabRunRequest(BaseModel):
    protocols: list[list[float]]


class AgentStepRequest(BaseModel):
    n_rounds: int = Field(default=1, ge=1, le=10)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def get_state() -> dict:
    return SESSION.get_state()


@app.post("/api/reset")
def reset_session(req: ResetRequest) -> dict:
    try:
        return SESSION.reset(
            scenario=req.scenario,
            seed=req.seed,
            agent_mode=req.agent_mode,
            api_key=req.api_key,
            model=req.model,
            use_llm_hypotheses=req.use_llm_hypotheses,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/rehearse")
def rehearse_protocol(req: RehearseRequest) -> dict:
    return SESSION.rehearse(req.x1, req.x2, req.x3)


@app.get("/api/heatmap")
def get_heatmap(x3: float = 0.75, grid_n: int = 25) -> dict:
    return SESSION.get_heatmap(x3=x3, grid_n=grid_n)


@app.post("/api/wetlab/run")
def run_wetlab(req: WetLabRunRequest) -> dict:
    try:
        return SESSION.run_manual_wetlab(req.protocols)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agent/step")
def run_agent_step(req: AgentStepRequest) -> dict:
    return SESSION.run_agent_rounds(n_rounds=req.n_rounds)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web.server:app", host="127.0.0.1", port=8000, reload=False)
