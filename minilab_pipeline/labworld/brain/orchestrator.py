"""CopilotOrchestrator: Stateful Multi-Step Tool Loop, Approval Gate, and Evidence-Grounded Responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import uuid
from typing import Any, Dict, List, Optional

from labworld.domain.nl_builder import NLDomainBuilder
from labworld.domain.session import UniversalLabSession
from labworld.domain.spec import ConstraintSpec, DomainSpecV2
from labworld.rl.prompt_schema import build_proposer_messages, parse_proposal_response
from .client import BrainClient
from .fallback_intent import FallbackIntentParser
from .tools import TOOL_SCHEMAS, validate_tool_args


@dataclass
class PendingApproval:
    """Explicit human approval item required before physical execution, domain creation, or CSV commit."""

    approval_id: str
    kind: str  # "run_experiment" | "create_domain" | "import_data"
    title: str
    summary: str
    payload: Dict[str, Any]
    status: str = "pending"  # "pending" | "approved" | "rejected"


class CopilotOrchestrator:
    """Research Copilot uniting Qwen3-4B Multi-LoRA (or local fallback) with UniversalLabSession."""

    SYSTEM_PROMPT = (
        "You are LabWorld Copilot, a rigorous autonomous laboratory AI collaborator. "
        "Decide one tool call at a time using the provided JSON schema. "
        "NEVER fabricate experimental numbers; always cite predicted mean +- 90% CI and verdict from tools. "
        "For physical or robotic execution, call run_experiment — the system will automatically present an approval card to the human researcher."
    )

    def __init__(
        self,
        session: UniversalLabSession,
        brain_client: Optional[BrainClient] = None,
        max_steps: int = 6,
    ) -> None:
        self.session = session
        self.brain = brain_client or BrainClient()
        self.nl_builder = NLDomainBuilder(self.brain)
        self.fallback = FallbackIntentParser()
        self.max_steps = max_steps
        self.history: List[Dict[str, Any]] = []
        self.approvals: Dict[str, PendingApproval] = {}

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        return [asdict(a) for a in self.approvals.values() if a.status == "pending"]

    def handle_user_message(self, user_text: str) -> Dict[str, Any]:
        """Process one user natural-language message through tool-calling + approval gate."""
        self.history.append({"role": "user", "content": user_text})
        trace: List[Dict[str, Any]] = []
        pending_approval: Optional[PendingApproval] = None
        reply_text = ""

        if self.brain.is_llm_available():
            reply_text, trace, pending_approval = self._run_llm_tool_loop(user_text)

        if not trace and not reply_text:
            # Automatic fallback path (also runs if LLM endpoint unreachable)
            tool_name, args = self.fallback.parse(
                user_text,
                self.session.domain,
                self.session.store.list_runs(self.session.domain.domain_id, status="pending"),
            )
            ok, err = validate_tool_args(tool_name, args)
            if not ok:
                reply_text = f"요청 인자 검증 오류: {err}"
            else:
                result, pending_approval = self._execute_tool(tool_name, args)
                trace.append({"tool": tool_name, "args": args, "result": result})
                reply_text = self._format_grounded_reply(tool_name, result, pending_approval)

        self.history.append({"role": "assistant", "content": reply_text, "trace": trace})
        return {
            "reply": reply_text,
            "trace": trace,
            "pending_approval": asdict(pending_approval) if pending_approval else None,
            "pending_approvals": self.list_pending_approvals(),
            "brain_status": self.brain.get_status(),
            "state": self.session.get_state(),
        }

    def _run_llm_tool_loop(self, user_text: str):
        state_summary = (
            f"Active domain: {self.session.domain.domain_id} ({self.session.domain.name}), "
            f"variables={self.session.domain.variable_names}, objectives={self.session.domain.objective_names}, "
            f"n_obs={self.session.world_model.n_obs}"
        )
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT + "\n" + state_summary},
            {"role": "user", "content": user_text},
        ]
        trace: List[Dict[str, Any]] = []
        pending: Optional[PendingApproval] = None

        for _ in range(self.max_steps):
            msg = self.brain.chat_completion(msgs, adapter="chat_tools", tools=TOOL_SCHEMAS)
            if msg is None:
                return "", [], None

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return str(msg.get("content") or ""), trace, pending

            tc = tool_calls[0]
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")

            # Validate & retry up to 2 times
            parsed_args: Any = None
            valid = False
            err_msg = ""
            for attempt in range(3):
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    valid, err_msg = validate_tool_args(tool_name, parsed_args)
                    if valid:
                        break
                except Exception as exc:
                    err_msg = f"Invalid JSON arguments: {exc}"
                if attempt < 2:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", "tc0"), "content": f"ERROR: {err_msg}. Fix arguments and retry."})
                    retry_msg = self.brain.chat_completion(msgs, adapter="chat_tools", tools=TOOL_SCHEMAS)
                    if retry_msg and retry_msg.get("tool_calls"):
                        tc = retry_msg["tool_calls"][0]
                        fn = tc.get("function") or {}
                        tool_name = str(fn.get("name", tool_name))
                        raw_args = fn.get("arguments", "{}")
                    else:
                        break

            if not valid:
                return "", [], None

            result, maybe_pending = self._execute_tool(tool_name, parsed_args)
            trace.append({"tool": tool_name, "args": parsed_args, "result": result})
            if maybe_pending is not None:
                pending = maybe_pending
                reply = self._format_grounded_reply(tool_name, result, pending)
                return reply, trace, pending

            msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", "tc0"), "content": json.dumps(result, ensure_ascii=False)[:2500]})

        if trace:
            return self._format_grounded_reply(trace[-1]["tool"], trace[-1]["result"], pending), trace, pending
        return "", [], None

    def _execute_tool(
        self, tool_name: str, args: Dict[str, Any]
    ) -> tuple[Dict[str, Any], Optional[PendingApproval]]:
        if tool_name == "describe_state":
            st = self.session.get_state()
            return {
                "domain_id": self.session.domain.domain_id,
                "name": self.session.domain.name,
                "n_runs": st["n_runs"],
                "n_obs": st["n_obs"],
                "pending_count": len(st["pending_runs"]),
                "honesty": st["honesty"],
                "default_rehearsal": st["default_rehearsal"],
            }, None

        if tool_name == "rehearse":
            res = self.session.rehearse(args["conditions"], strict_keys=False)
            return res, None

        if tool_name == "propose_experiments":
            n = int(args.get("n", 3))
            strategy = str(args.get("strategy", "balanced"))
            # Try LoRA[proposer_rl] if online, then merge & score with World Model v4
            rl_cands: List[Dict[str, Any]] = []
            if self.brain.is_llm_available():
                try:
                    runs = self.session.store.list_runs(self.session.domain.domain_id, status="completed")
                    msgs = build_proposer_messages(self.session.domain, runs, n_proposals=n)
                    raw_resp = self.brain.propose_with_adapter(msgs)
                    if raw_resp:
                        rl_cands = parse_proposal_response(raw_resp, self.session.domain)
                except Exception:
                    rl_cands = []
            if rl_cands:
                props = self.session.acquisition.propose(
                    self.session.world_model, n=n, strategy=strategy, candidate_pool=rl_cands
                )
                return {"domain_id": self.session.domain.domain_id, "strategy": strategy, "source": "proposer_rl+world_model", "proposals": props}, None
            res = self.session.propose_experiments(n=n, strategy=strategy)
            res["source"] = "world_model_acquisition"
            return res, None

        if tool_name == "explain":
            return self.session.explain(args.get("conditions")), None

        if tool_name == "compare":
            return self.session.compare(args["condition_a"], args["condition_b"]), None

        if tool_name == "report":
            md = self.session.generate_markdown_report()
            return {"markdown": md}, None

        if tool_name == "record_result":
            res = self.session.record_result(
                run_id=args.get("run_id"),
                outcomes=args["outcomes"],
                conditions=args.get("conditions"),
                notes=str(args.get("notes", "")),
            )
            return res, None

        if tool_name == "create_domain":
            raw = args["description_or_spec"]
            if isinstance(raw, dict):
                spec = DomainSpecV2.from_dict(raw)
                msg = "JSON 스펙으로 새 도메인 초안을 검증했습니다."
            else:
                spec, msg = self.nl_builder.build_draft(str(raw), domain_id_hint=args.get("domain_id_hint"))
            if args.get("confirmed") is True:
                st = self.session.create_domain(spec, switch_to=True)
                return {"created": True, "domain": spec.to_dict(), "state": st}, None
            aid = f"appr_{uuid.uuid4().hex[:8]}"
            appr = PendingApproval(
                approval_id=aid,
                kind="create_domain",
                title=f"새 도메인 생성 승인: {spec.name}",
                summary=f"{msg} (변수 {spec.dim}개: {', '.join(spec.variable_names)}, 목표: {', '.join(spec.objective_names)})",
                payload={"spec": spec.to_dict()},
            )
            self.approvals[aid] = appr
            return {"requires_approval": True, "draft_spec": spec.to_dict()}, appr

        if tool_name == "import_data":
            csv_src = str(args["csv_text_or_path"]).strip()
            if not csv_src:
                return {"requires_ui_upload": True, "message": "CSV 파일 또는 내용을 제공해주세요."}, None
            if args.get("confirmed") is True:
                res = self.session.import_csv(csv_src, mapping=args.get("mapping"))
                return res, None
            preview = self.session.suggest_csv_mapping(csv_src)
            aid = f"appr_{uuid.uuid4().hex[:8]}"
            appr = PendingApproval(
                approval_id=aid,
                kind="import_data",
                title=f"CSV 데이터 매핑 승인 ({preview['row_count']}행)",
                summary=f"감지된 열 매핑: 변수={preview['variables']}, 목표={preview['objectives']}",
                payload={"csv_text_or_path": csv_src, "mapping": {"variables": preview["variables"], "objectives": preview["objectives"]}},
            )
            self.approvals[aid] = appr
            return {"requires_approval": True, "preview": preview}, appr

        if tool_name == "run_experiment":
            # HARD HUMAN-IN-THE-LOOP APPROVAL GATE
            clean_cond, errs = self.session.domain.validate_record(args["conditions"], coerce=True, strict_keys=False)
            if errs:
                return {"error": "; ".join(errs)}, None
            rehearsal = self.session.rehearse(clean_cond, strict_keys=False)
            backend = str(args.get("backend", "human"))
            aid = f"appr_{uuid.uuid4().hex[:8]}"
            p = rehearsal["primary"]
            appr = PendingApproval(
                approval_id=aid,
                kind="run_experiment",
                title=f"물리/로봇 실험 실행 승인 ({backend})",
                summary=(
                    f"조건={clean_cond} | 예측 {p['name']}={p['mean']:.3g} {p['unit']} "
                    f"(90% CI [{p['ci90'][0]:.3g}, {p['ci90'][1]:.3g}], 판정: {rehearsal['verdict']})"
                ),
                payload={
                    "conditions": clean_cond,
                    "backend": backend,
                    "use_sim_oracle": bool(args.get("use_sim_oracle", False)),
                    "launch_simulator": backend == "pylabrobot",
                },
            )
            self.approvals[aid] = appr
            self.session.store.log_audit(
                self.session.domain.domain_id,
                "copilot",
                "request_execution_approval",
                {"approval_id": aid, "backend": backend, "conditions": clean_cond},
            )
            return {"requires_approval": True, "rehearsal": rehearsal, "approval_id": aid}, appr

        return {"error": f"Unhandled tool '{tool_name}'"}, None

    def approve_action(self, approval_id: str) -> Dict[str, Any]:
        if approval_id not in self.approvals:
            raise KeyError(f"Approval '{approval_id}' not found.")
        appr = self.approvals[approval_id]
        if appr.status != "pending":
            return {"approval": asdict(appr), "already_processed": True}

        appr.status = "approved"
        if appr.kind == "run_experiment":
            pl = appr.payload
            exec_res = self.session.execute_experiment(
                record=pl["conditions"],
                backend_name=pl["backend"],
                launch_simulator=pl.get("launch_simulator", False),
                use_sim_oracle=pl.get("use_sim_oracle", False),
                approved_by="human_approval_card",
            )
            return {"approval": asdict(appr), "execution": exec_res, "state": self.session.get_state()}

        if appr.kind == "create_domain":
            spec = DomainSpecV2.from_dict(appr.payload["spec"])
            st = self.session.create_domain(spec, switch_to=True)
            return {"approval": asdict(appr), "state": st}

        if appr.kind == "import_data":
            res = self.session.import_csv(appr.payload["csv_text_or_path"], mapping=appr.payload.get("mapping"))
            return {"approval": asdict(appr), "import_result": res, "state": self.session.get_state()}

        return {"approval": asdict(appr)}

    def reject_action(self, approval_id: str) -> Dict[str, Any]:
        if approval_id not in self.approvals:
            raise KeyError(f"Approval '{approval_id}' not found.")
        appr = self.approvals[approval_id]
        appr.status = "rejected"
        self.session.store.log_audit(
            self.session.domain.domain_id,
            "human",
            "reject_approval",
            {"approval_id": approval_id, "kind": appr.kind},
        )
        return {"approval": asdict(appr)}

    @staticmethod
    def _format_grounded_reply(
        tool_name: str, result: Dict[str, Any], pending: Optional[PendingApproval]
    ) -> str:
        if pending is not None:
            return (
                f"**[승인 요청: {pending.title}]**\n"
                f"{pending.summary}\n"
                f"실제 실행 또는 반영 전 아래 승인 카드에서 **Approve**를 눌러주세요. (`approval_id={pending.approval_id}`)"
            )
        if tool_name == "rehearse":
            p = result["primary"]
            return (
                f"**가상 리허설 결과** (`{result['domain_id']}`)\n"
                f"- **{p['name']}**: **{p['mean']:.3g} {p['unit']}** "
                f"(90% CI: [{p['ci90'][0]:.3g}, {p['ci90'][1]:.3g}], 표준편차 {p['std']:.3g})\n"
                f"- **판정**: `{result['verdict']}` — {result['verdict_reason']}\n"
                f"- **제약 위반 확률**: {result['constraint_violation_prob']:.1%} | Prior Gate: {p['local_prior_gate']:.2f}"
            )
        if tool_name == "propose_experiments":
            lines = [f"**다음 실험 제안 {len(result['proposals'])}건** (전략: `{result['strategy']}`)"]
            for pr in result["proposals"]:
                ci = pr["predicted_primary_ci90"]
                cond_s = ", ".join(f"{k}={v}" for k, v in pr["conditions"].items())
                lines.append(
                    f"{pr['rank']}. `{cond_s}` → 예측 **{pr['predicted_primary_mean']:.3g}** "
                    f"(90% CI [{ci[0]:.3g}, {ci[1]:.3g}], 제약위반 {pr['constraint_violation_prob']:.0%})"
                )
            return "\n".join(lines)
        if tool_name == "explain":
            p = result["primary"]
            attrs = ", ".join(f"{a['variable']}({a['delta']:+.3g})" for a in result["top_attributions"][:4])
            return (
                f"**월드모델 근거 설명** (`{result['domain_id']}`)\n"
                f"- 예측: **{p['mean']:.3g} {p['unit']}** (90% CI [{p['ci90'][0]:.3g}, {p['ci90'][1]:.3g}]), 판정 `{result['verdict']}`\n"
                f"- 주요 변수 기여도: {attrs or '초기 상태'}\n"
                f"- 결정화 메커니즘: {result['active_mechanisms'] or '아직 충분한 패턴 미결정화'}"
            )
        if tool_name == "compare":
            pa = result["condition_a"]["primary"]
            pb = result["condition_b"]["primary"]
            return (
                f"**조건 비교 결과** (우세: **조건 {result['recommended']}**, 차이 Δ={result['primary_delta_a_minus_b']:+.3g})\n"
                f"- 조건 A: **{pa['mean']:.3g} {pa['unit']}** (90% CI [{pa['ci90'][0]:.3g}, {pa['ci90'][1]:.3g}])\n"
                f"- 조건 B: **{pb['mean']:.3g} {pb['unit']}** (90% CI [{pb['ci90'][0]:.3g}, {pb['ci90'][1]:.3g}])"
            )
        if tool_name == "record_result":
            r = result["run"]
            return (
                f"**실측 결과 기록 완료** (`{r['run_id']}` · source=`{r['source']}`)\n"
                f"- 측정값: `{r['outcomes']}` | 누적 완료 관측: **{result['n_obs']}건**"
            )
        if tool_name == "describe_state":
            p = result["default_rehearsal"]["primary"]
            return (
                f"**현재 실험실 상태**: `{result['name']}` (`{result['domain_id']}`)\n"
                f"- 총 실행 **{result['n_runs']}건** (완료 학습 데이터 **{result['n_obs']}건**, 결과 대기 **{result['pending_count']}건**)\n"
                f"- 기본 조건 예측: **{p['mean']:.3g} {p['unit']}** (90% CI [{p['ci90'][0]:.3g}, {p['ci90'][1]:.3g}])"
            )
        if tool_name == "report":
            return f"**실험 노트(Markdown) 생성 완료** ({len(result['markdown'])}자)\n\n" + result["markdown"][:800]
        return json.dumps(result, ensure_ascii=False)[:800]
