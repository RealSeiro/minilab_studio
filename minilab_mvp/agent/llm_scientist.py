"""LLM Scientist Agent orchestrating Virtual Lab rehearsal -> real experiment selection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from agent.selector import DualPurposeSelector
from evolution.evidence import EvidenceSnapshot, SequentialEvidenceTracker
from evolution.revision_gate import RevisionGate
from models.world_model import VirtualLabWorldModel


@dataclass(frozen=True)
class RehearsalRecord:
    """Single in-silico rehearsal outcome predicted by the Virtual Laboratory."""

    x: list[float]
    pred_mean: float
    pred_std: float
    base_mean: float
    res_mean: float
    disagreement: float


@dataclass(frozen=True)
class SelectedProtocol:
    """Single real Wet-Lab protocol approved by the LLM Scientist."""

    x: np.ndarray
    slot_type: str  # "optimization" | "falsification" | "replication"
    rationale: str
    pred_mean: float
    pred_std: float


@dataclass
class ScientistDecision:
    """Full decision record for one closed-loop session."""

    session_id: int
    backend_used: str  # "gemini" | "local"
    hypothesis: str
    rehearsal_summary: str
    n_rehearsed: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    selected: list[SelectedProtocol] = field(default_factory=list)


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "inspect_world_model",
        "description": "현재 가상 실험실(월드모델)의 물리 구조, 누적 관측치 수, 최고 수율 조건, 순차 증거 E_{j,n}, Replication Gate 대기 상태를 조회합니다.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "type": "function",
        "name": "rehearse_in_silico",
        "description": "가상 실험실(월드모델)에서 최대 50개의 실험 프로토콜 [x1, x2, x3]을 비용 없이 시뮬레이션하여 예측 수율(pred_mean), 불확실성(pred_std), 잔차 보정량(res_mean), 후보 구조 충돌도(disagreement)를 반환합니다.",
        "parameters": {
            "type": "object",
            "properties": {
                "protocols": {
                    "type": "array",
                    "description": "각 원소가 [x1, x2, x3] (0~1 범위)인 2차원 배열",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                    },
                }
            },
            "required": ["protocols"],
        },
    },
    {
        "type": "function",
        "name": "get_bo_suggestions",
        "description": "가상 실험실 내부 베이지안 최적화(qNEI) 및 반증(Falsification) 후보 추천을 받아 정량적 기준점으로 활용합니다.",
        "parameters": {
            "type": "object",
            "properties": {
                "n_opt": {"type": "integer", "description": "최적화 후보 수 (기본 3)"},
                "n_fals": {"type": "integer", "description": "반증 후보 수 (기본 3)"},
            },
        },
    },
    {
        "type": "function",
        "name": "submit_real_experiments",
        "description": "가상 리허설 결과를 바탕으로 실제 Wet-Lab에서 실행할 최종 소수 실험 프로토콜과 가설·선택 근거를 제출합니다.",
        "parameters": {
            "type": "object",
            "properties": {
                "experiments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "x": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "[x1, x2, x3] 좌표 (각 0.0~1.0)",
                            },
                            "slot_type": {
                                "type": "string",
                                "enum": ["optimization", "falsification", "replication"],
                            },
                            "rationale": {
                                "type": "string",
                                "description": "한국어로 작성한 해당 실험 선택 근거",
                            },
                        },
                        "required": ["x", "slot_type", "rationale"],
                    },
                },
                "hypothesis": {
                    "type": "string",
                    "description": "현재 라운드의 핵심 과학적 가설 (한국어)",
                },
                "rehearsal_summary": {
                    "type": "string",
                    "description": "가상 리허설 결과를 요약한 한국어 분석",
                },
            },
            "required": ["experiments", "hypothesis", "rehearsal_summary"],
        },
    },
]


class VirtualLabTools:
    """Stateful toolset exposing the Virtual Laboratory to the LLM Scientist."""

    def __init__(
        self,
        world_model: VirtualLabWorldModel,
        selector: DualPurposeSelector,
        evidence_tracker: SequentialEvidenceTracker,
        revision_gate: RevisionGate,
        session_id: int,
        batch_size: int = 4,
        n_opt_slots: int = 2,
        n_fals_slots: int = 2,
    ) -> None:
        self.world_model = world_model
        self.selector = selector
        self.evidence_tracker = evidence_tracker
        self.revision_gate = revision_gate
        self.session_id = int(session_id)
        self.batch_size = int(batch_size)
        self.n_opt_slots = int(n_opt_slots)
        self.n_fals_slots = int(n_fals_slots)

        self.rehearsed: list[RehearsalRecord] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.submitted_decision: ScientistDecision | None = None
        self._pending_reps = [
            np.asarray(p, dtype=float).ravel()
            for p in revision_gate.pending_replicate_requests()
        ]

    def _compute_disagreement(self, X: np.ndarray) -> np.ndarray:
        """Estimate structural disagreement across unused edits on X."""
        X_act, y_act = self.world_model.active_data()
        avail = self.world_model.base_model.available_edits()
        if len(X_act) < 6 or not avail:
            return np.zeros(X.shape[0], dtype=float)

        m_curr = self.world_model.base_model.clone()
        m_curr.fit(X_act, y_act, likelihood=self.world_model.likelihood)
        curr_pred = m_curr.predict(X)
        curr_bic = m_curr.bic(X_act, y_act, likelihood=self.world_model.likelihood)

        diffs: list[np.ndarray] = []
        dbics: list[float] = []
        for edit_name in avail:
            m_alt = m_curr.clone_with_edit(edit_name)
            m_alt.fit(X_act, y_act, likelihood=self.world_model.likelihood)
            diffs.append(np.abs(m_alt.predict(X) - curr_pred))
            dbics.append(m_alt.bic(X_act, y_act, likelihood=self.world_model.likelihood) - curr_bic)

        arr = np.asarray(dbics, dtype=float)
        scaled = np.clip(arr, -15.0, 30.0) / 4.0
        scaled -= np.max(scaled)
        weights = np.exp(scaled)
        weights /= np.sum(weights)
        dis = np.zeros(X.shape[0], dtype=float)
        for w, d in zip(weights, diffs):
            dis += float(w) * d
        return dis

    def inspect_world_model(self) -> dict[str, Any]:
        X_act, y_act = self.world_model.active_data()
        best_x = [0.5, 0.5, 0.5]
        best_pred = 0.0
        if len(X_act) > 0:
            preds = self.world_model.predict(X_act).mean
            idx = int(np.argmax(preds))
            best_x = [round(float(v), 3) for v in X_act[idx]]
            best_pred = round(float(preds[idx]), 3)

        snap: EvidenceSnapshot = self.evidence_tracker.current_snapshot(self.world_model.base_model)
        out = {
            "session_id": self.session_id,
            "n_active_observations": self.world_model.n_active,
            "active_edits": list(self.world_model.base_model.active_edits),
            "available_edits": self.world_model.base_model.available_edits(),
            "best_observed_x": best_x,
            "best_predicted_yield": best_pred,
            "evidence_stage_j": snap.stage_j,
            "evidence_e_value": round(float(snap.e_value), 3),
            "evidence_threshold": round(float(snap.threshold), 1),
            "gate_state": self.revision_gate.state,
            "pending_replicates": [[round(float(v), 3) for v in p] for p in self._pending_reps],
            "batch_budget": self.batch_size,
            "target_opt_slots": self.n_opt_slots,
            "target_fals_slots": self.n_fals_slots,
        }
        self.tool_calls.append({"tool": "inspect_world_model", "summary": f"obs={out['n_active_observations']}, E={out['evidence_e_value']}/{out['evidence_threshold']}"})
        return out

    def rehearse_in_silico(self, protocols: list[list[float]]) -> dict[str, Any]:
        if not protocols:
            return {"error": "protocols list is empty", "results": []}
        arr = np.clip(np.atleast_2d(np.asarray(protocols[:50], dtype=float)), 0.0, 1.0)
        if arr.shape[1] != 3:
            raise ValueError("Each protocol must have 3 coordinates [x1, x2, x3].")

        pred = self.world_model.predict(arr)
        dis = self._compute_disagreement(arr)
        results: list[dict[str, Any]] = []
        for i in range(arr.shape[0]):
            rec = RehearsalRecord(
                x=[round(float(v), 4) for v in arr[i]],
                pred_mean=round(float(pred.mean[i]), 4),
                pred_std=round(float(pred.std[i]), 4),
                base_mean=round(float(pred.base_mean[i]), 4),
                res_mean=round(float(pred.res_mean[i]), 4),
                disagreement=round(float(dis[i]), 4),
            )
            self.rehearsed.append(rec)
            results.append(
                {
                    "x": rec.x,
                    "pred_mean": rec.pred_mean,
                    "pred_std": rec.pred_std,
                    "base_mean": rec.base_mean,
                    "res_mean": rec.res_mean,
                    "disagreement": rec.disagreement,
                }
            )

        best_i = int(np.argmax(pred.mean))
        max_dis_i = int(np.argmax(dis))
        self.tool_calls.append(
            {
                "tool": "rehearse_in_silico",
                "n_protocols": len(results),
                "top_yield": results[best_i]["pred_mean"],
                "max_disagreement": results[max_dis_i]["disagreement"],
            }
        )
        return {
            "n_simulated": len(results),
            "best_simulated": results[best_i],
            "highest_disagreement": results[max_dis_i],
            "results": results,
        }

    def get_bo_suggestions(self, n_opt: int = 3, n_fals: int = 3) -> dict[str, Any]:
        n_o = max(0, min(int(n_opt), 6))
        n_f = max(0, min(int(n_fals), 6))
        picks = self.selector.select_batch(
            world_model=self.world_model,
            batch_size=n_o + n_f,
            n_opt_slots=n_o,
            n_fals_slots=n_f,
            pending_replicates=None,
        )
        X_picks = np.vstack([p.x for p in picks]) if picks else np.empty((0, 3))
        pred = self.world_model.predict(X_picks) if len(X_picks) > 0 else None
        out_list = []
        for idx, p in enumerate(picks):
            out_list.append(
                {
                    "x": [round(float(v), 4) for v in p.x],
                    "slot_type": p.slot_type,
                    "acq_score": round(float(p.score), 4),
                    "pred_mean": round(float(pred.mean[idx]), 4) if pred is not None else 0.0,
                    "pred_std": round(float(pred.std[idx]), 4) if pred is not None else 0.0,
                }
            )
        self.tool_calls.append({"tool": "get_bo_suggestions", "n_suggestions": len(out_list)})
        return {"suggestions": out_list}

    def submit_real_experiments(
        self,
        experiments: list[dict[str, Any]],
        hypothesis: str,
        rehearsal_summary: str,
        backend_used: str = "gemini",
    ) -> dict[str, Any]:
        final_protocols: list[SelectedProtocol] = []

        # Mandatory Replication Gate overrides go first
        for rep_x in self._pending_reps[: self.batch_size]:
            pred = self.world_model.predict(rep_x[None, :])
            final_protocols.append(
                SelectedProtocol(
                    x=rep_x.copy(),
                    slot_type="replication",
                    rationale="Replication Gate 알람에 따른 재현성 검증 반복 실험 (이상치 vs 물리적 결함 판별)",
                    pred_mean=float(pred.mean[0]),
                    pred_std=float(pred.std[0]),
                )
            )

        # Add scientist-chosen experiments up to batch_size
        for item in experiments:
            if len(final_protocols) >= self.batch_size:
                break
            x_raw = item.get("x", [0.5, 0.5, 0.5])
            x_vec = np.clip(np.asarray(x_raw, dtype=float).ravel()[:3], 0.0, 1.0)
            if len(x_vec) < 3:
                continue
            slot = str(item.get("slot_type", "optimization"))
            if slot not in ("optimization", "falsification"):
                slot = "optimization"
            rat = str(item.get("rationale", "가상 리허설 기반 선택"))
            pred = self.world_model.predict(x_vec[None, :])
            final_protocols.append(
                SelectedProtocol(
                    x=x_vec,
                    slot_type=slot,
                    rationale=rat,
                    pred_mean=float(pred.mean[0]),
                    pred_std=float(pred.std[0]),
                )
            )

        # Backfill with BO/Falsification if fewer than batch_size
        if len(final_protocols) < self.batch_size:
            rem = self.batch_size - len(final_protocols)
            fallback = self.selector.select_batch(
                world_model=self.world_model,
                batch_size=rem,
                n_opt_slots=min(self.n_opt_slots, rem),
                n_fals_slots=max(0, rem - min(self.n_opt_slots, rem)),
                pending_replicates=None,
            )
            for fb in fallback:
                pred = self.world_model.predict(fb.x[None, :])
                final_protocols.append(
                    SelectedProtocol(
                        x=fb.x.copy(),
                        slot_type=fb.slot_type,
                        rationale=f"예산 보충 자동 슬롯({fb.slot_type}): 가상 리허설 보완",
                        pred_mean=float(pred.mean[0]),
                        pred_std=float(pred.std[0]),
                    )
                )

        self.submitted_decision = ScientistDecision(
            session_id=self.session_id,
            backend_used=backend_used,
            hypothesis=str(hypothesis),
            rehearsal_summary=str(rehearsal_summary),
            n_rehearsed=len(self.rehearsed),
            tool_calls=list(self.tool_calls),
            selected=final_protocols,
        )
        self.tool_calls.append(
            {"tool": "submit_real_experiments", "n_submitted": len(final_protocols)}
        )
        return {
            "status": "accepted",
            "n_submitted": len(final_protocols),
            "n_rehearsed": len(self.rehearsed),
        }


class LLMScientistAgent:
    """AI Scientist that rehearses hypotheses in the Virtual Lab before committing real Wet-Lab runs."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-4-hydrogen",
        mode: str = "auto",
        seed: int = 42,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.mode = mode  # "auto" | "gemini" | "local"
        self.rng = np.random.default_rng(seed + 30_013)
        self._client_factory = client_factory

    def _resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        return os.environ.get("GEMINI_API_KEY")

    def _dispatch_tool(
        self,
        tools: VirtualLabTools,
        name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        if name == "inspect_world_model":
            return tools.inspect_world_model()
        if name == "rehearse_in_silico":
            return tools.rehearse_in_silico(args.get("protocols", []))
        if name == "get_bo_suggestions":
            return tools.get_bo_suggestions(
                n_opt=args.get("n_opt", 3),
                n_fals=args.get("n_fals", 3),
            )
        if name == "submit_real_experiments":
            return tools.submit_real_experiments(
                experiments=args.get("experiments", []),
                hypothesis=args.get("hypothesis", "가상 리허설 기반 실험 계획"),
                rehearsal_summary=args.get("rehearsal_summary", "가상 실험실 리허설 완료"),
                backend_used="gemini",
            )
        return {"error": f"Unknown tool {name}"}

    def _plan_gemini(
        self,
        tools: VirtualLabTools,
        api_key: str,
    ) -> ScientistDecision | None:
        from google import genai

        client = self._client_factory(api_key) if self._client_factory else genai.Client(api_key=api_key)
        system_instruction = (
            "당신은 자율 실험실(LabWorld)의 수석 AI 과학자입니다. "
            "실제 Wet-Lab 실험 비용은 매우 높고, 가상 실험실(World Model) 시뮬레이션은 무료입니다. "
            "반드시 다음 순서로 도구를 사용하세요:\n"
            "1) `inspect_world_model`로 현재 모델 상태와 대기 중인 재현성 검증 요청을 확인\n"
            "2) `rehearse_in_silico`로 다양한 후보 프로토콜(최소 20개 이상)을 가상 리허설\n"
            "3) `get_bo_suggestions`로 정량적 최적화/반증 후보 참고\n"
            "4) `submit_real_experiments`로 정확히 batch_budget개의 실제 실험과 한국어 가설·근거를 제출"
        )
        prompt = (
            f"현재 세션 {tools.session_id}입니다. 가상 실험실에서 충분히 리허설한 뒤, "
            f"실제 실험 예산 {tools.batch_size}개(최적화 {tools.n_opt_slots}, 반증 {tools.n_fals_slots}, "
            "단 Replication Gate 대기 중이면 재현 검증 우선)를 최종 제출해 주세요."
        )

        interaction = client.interactions.create(
            model=self.model,
            system_instruction=system_instruction,
            input=prompt,
            tools=TOOL_DECLARATIONS,
        )

        for _ in range(6):
            steps = getattr(interaction, "steps", None) or []
            fn_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
            if not fn_calls:
                break

            fn_results: list[dict[str, Any]] = []
            for call in fn_calls:
                raw_args = getattr(call, "arguments", {}) or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {}
                out = self._dispatch_tool(tools, call.name, raw_args)
                fn_results.append(
                    {
                        "type": "function_result",
                        "name": call.name,
                        "call_id": call.id,
                        "result": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    }
                )

            if tools.submitted_decision is not None:
                return tools.submitted_decision

            interaction = client.interactions.create(
                model=self.model,
                previous_interaction_id=interaction.id,
                system_instruction=system_instruction,
                tools=TOOL_DECLARATIONS,
                input=fn_results,
            )

        return tools.submitted_decision

    def _plan_local(self, tools: VirtualLabTools) -> ScientistDecision:
        state = tools.inspect_world_model()
        best_x = np.asarray(state["best_observed_x"], dtype=float)

        # Generate 48 diverse + local refinement protocols for in-silico rehearsal
        global_grid = self.rng.uniform(0.0, 1.0, size=(32, 3))
        local_grid = np.clip(
            best_x[None, :] + self.rng.normal(0.0, 0.12, size=(16, 3)),
            0.0,
            1.0,
        )
        rehearsal_pool = np.vstack([global_grid, local_grid]).tolist()
        reh = tools.rehearse_in_silico(rehearsal_pool)
        bo = tools.get_bo_suggestions(
            n_opt=max(2, tools.n_opt_slots),
            n_fals=max(2, tools.n_fals_slots),
        )

        suggestions = bo["suggestions"]
        opt_cands = [s for s in suggestions if s["slot_type"] == "optimization"]
        fals_cands = [s for s in suggestions if s["slot_type"] == "falsification"]

        # Re-rehearse BO suggestions in-silico so scientist can compare directly
        if suggestions:
            tools.rehearse_in_silico([s["x"] for s in suggestions])

        n_rep = len(state["pending_replicates"])
        rem = max(0, tools.batch_size - n_rep)
        if n_rep > 0 and tools.n_fals_slots == 0:
            n_opt = rem
            n_fals = 0
        elif n_rep > 0:
            n_opt = min(tools.n_opt_slots, rem)
            n_fals = max(0, rem - n_opt)
        else:
            n_opt = min(tools.n_opt_slots, rem)
            n_fals = min(tools.n_fals_slots, max(0, rem - n_opt))

        chosen_exps: list[dict[str, Any]] = []
        for s in opt_cands[:n_opt]:
            chosen_exps.append(
                {
                    "x": s["x"],
                    "slot_type": "optimization",
                    "rationale": (
                        f"가상 리허설 최고 기대 수율 영역(예측 μ={s['pred_mean']:.2f}±{s['pred_std']:.2f})에서 "
                        "최적 조건을 정밀 탐색"
                    ),
                }
            )
        for s in fals_cands[:n_fals]:
            chosen_exps.append(
                {
                    "x": s["x"],
                    "slot_type": "falsification",
                    "rationale": (
                        f"후보 물리 구조 간 예측 충돌 및 잔차 불확실성(σ={s['pred_std']:.2f})이 큰 "
                        "미탐색 사각지대를 타격해 현재 이론 반증 검증"
                    ),
                }
            )

        active_edits = state["active_edits"]
        best_sim = reh["best_simulated"]
        max_dis = reh["highest_disagreement"]
        if n_rep > 0:
            hypothesis = (
                f"세션 {tools.session_id}: 순차 증거 임계치 초과(E={state['evidence_e_value']:.1f})에 따라 "
                f"의심 지점 재현 검증을 우선 수행해 이상치와 물리 결함을 구분"
            )
        elif not active_edits:
            hypothesis = (
                f"세션 {tools.session_id}: 초기 2차 모델(M0)에 누락된 비선형 포화/교호작용 메커니즘을 탐색하며 "
                f"예측 수율 {best_sim['pred_mean']:.2f} 극대화"
            )
        else:
            hypothesis = (
                f"세션 {tools.session_id}: 채택된 메커니즘 {active_edits}을 반영한 상태에서 "
                f"잔여 미설명 구조(충돌도 {max_dis['disagreement']:.2f}) 점검 및 수율 최적화"
            )

        rehearsal_summary = (
            f"총 {len(tools.rehearsed)}개 프로토콜 가상 리허설 완료 — "
            f"최고 예측 수율 {best_sim['pred_mean']:.2f} @ {best_sim['x']}, "
            f"최대 구조 충돌도 {max_dis['disagreement']:.2f} @ {max_dis['x']} "
            f"(순차 증거 E={state['evidence_e_value']:.1f}/{state['evidence_threshold']:.0f})"
        )

        tools.submit_real_experiments(
            experiments=chosen_exps,
            hypothesis=hypothesis,
            rehearsal_summary=rehearsal_summary,
            backend_used="local",
        )
        assert tools.submitted_decision is not None
        return tools.submitted_decision

    def plan_round(
        self,
        session_id: int,
        world_model: VirtualLabWorldModel,
        selector: DualPurposeSelector,
        evidence_tracker: SequentialEvidenceTracker,
        revision_gate: RevisionGate,
        batch_size: int = 4,
        n_opt_slots: int = 2,
        n_fals_slots: int = 2,
    ) -> ScientistDecision:
        """Run one Scientist planning cycle: inspect -> in-silico rehearse -> approve real runs."""
        tools = VirtualLabTools(
            world_model=world_model,
            selector=selector,
            evidence_tracker=evidence_tracker,
            revision_gate=revision_gate,
            session_id=session_id,
            batch_size=batch_size,
            n_opt_slots=n_opt_slots,
            n_fals_slots=n_fals_slots,
        )

        if self.mode != "local":
            api_key = self._resolve_api_key()
            if api_key and self.mode in ("auto", "gemini"):
                try:
                    decision = self._plan_gemini(tools, api_key=api_key)
                    if decision is not None:
                        return decision
                except Exception:
                    pass

        return self._plan_local(tools)
