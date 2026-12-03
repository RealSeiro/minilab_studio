"""Structured-CoT Proposer SFT & Bilingual Chat-Tools SFT Data Generators ($0 external API)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from scipy.stats import spearmanr

from labworld.brain.tools import TOOL_SCHEMAS
from labworld.domain.spec import DomainSpecV2
from labworld.world_model.acquisition import MultiObjectiveAcquisition
from labworld.world_model.core import LabWorldV4
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3
from .domain_generator import ProceduralDomainGenerator
from .prompt_schema import build_proposer_messages


def _scalar_desirability(domain: DomainSpecV2, outcomes: Dict[str, Any]) -> float:
    tot_w = max(sum(o.weight for o in domain.objectives), 1e-8)
    return float(
        sum(o.weight * o.desirability(float(outcomes.get(o.name, 0.5 * (o.range_low + o.range_high)))) for o in domain.objectives)
        / tot_w
    )


def build_analytical_think(
    domain: DomainSpecV2,
    history: List[Dict[str, Any]],
    proposals: List[Dict[str, Any]],
    wm: Optional[LabWorldV4] = None,
) -> str:
    """Compute exact Python statistical analysis for Structured-CoT <think> blocks."""
    prim = domain.primary_objective
    if not history:
        return (
            f"0 observations on {domain.name}. Using variable cues and constraints to place {len(proposals)} "
            f"space-filling initial candidates respecting {len(domain.constraints)} constraints."
        )

    scores = [_scalar_desirability(domain, r["outcomes"]) for r in history]
    best_i = int(np.argmax(scores))
    worst_i = int(np.argmin(scores))
    best_r = history[best_i]
    worst_r = history[worst_i]
    best_val = best_r["outcomes"].get(prim.name, 0.0)
    worst_val = worst_r["outcomes"].get(prim.name, 0.0)

    # Numeric correlations (Spearman) + categorical means
    corr_notes = []
    cat_notes = []
    y_vec = np.array(scores, dtype=float)
    for v in domain.variables:
        if v.kind in ("continuous", "integer"):
            vals = np.array([float(r["conditions"].get(v.name, v.resolved_default())) for r in history], dtype=float)
            if np.std(vals) > 1e-9 and np.std(y_vec) > 1e-9:
                rho, _ = spearmanr(vals, y_vec)
                rho = 0.0 if np.isnan(rho) else float(rho)
                tag = "strong+" if rho > 0.35 else ("strong-" if rho < -0.35 else "weak/nonmonotone")
                corr_notes.append(f"{v.name}({rho:+.2f}, {tag})")
        else:
            by_lvl: Dict[str, List[float]] = {}
            for r, sc in zip(history, scores):
                lvl = str(r["conditions"].get(v.name, ""))
                by_lvl.setdefault(lvl, []).append(float(r["outcomes"].get(prim.name, sc)))
            tested_str = ", ".join(f"{k}={np.mean(vs):.3g}(n={len(vs)})" for k, vs in list(by_lvl.items())[:4])
            untested = [c for c in v.choices if c not in by_lvl]
            u_note = f"; untested={untested[:2]}" if untested else ""
            cat_notes.append(f"{v.name}[{tested_str}{u_note}]")

    # Role assignment + constraint verification
    role_labels = ["Exploit near best", "Interaction/boundary check", "High-uncertainty explore"]
    role_notes = []
    for idx, p in enumerate(proposals):
        ok, _, _ = domain.check_constraints(p)
        role = role_labels[idx] if idx < len(role_labels) else f"Diverse candidate #{idx+1}"
        if wm is not None:
            pr = wm.predict(p, include_attributions=False).primary
            role_notes.append(f"#{idx+1}({role}, pred={pr.mean_raw:.3g}±{pr.std_raw:.2g}, valid={ok})")
        else:
            role_notes.append(f"#{idx+1}({role}, valid={ok})")

    parts = [
        f"Data(n={len(history)}): Best {prim.name}={best_val:.3g} at {best_r['conditions']}; Worst={worst_val:.3g}.",
    ]
    if corr_notes:
        parts.append("Numeric Spearman correlations: " + ", ".join(corr_notes[:5]) + ".")
    if cat_notes:
        parts.append("Categorical summary: " + "; ".join(cat_notes[:3]) + ".")
    parts.append("Batch strategy: " + "; ".join(role_notes) + ".")
    return " ".join(parts)


def generate_chat_tools_sft(
    n_examples: int = 300,
    out_path: Path | None = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate bilingual (KR/EN) Qwen3 native tool-calling SFT dialogues covering all 10 tools."""
    rng = np.random.default_rng(seed)
    gen = ProceduralDomainGenerator(seed=seed)
    acq_domains = [gen.sample_domain(idx=i).spec for i in range(max(12, min(40, n_examples // 8)))]

    templates = [
        ("describe_state", "현재 도메인의 실험 진행 상태와 관측 개수를 알려줘.", {}),
        ("describe_state", "Summarize the active lab domain and number of completed runs.", {}),
        ("propose_experiments", "다음 실험 후보 3개를 balanced 전략으로 추천해줘.", {"n": 3, "strategy": "balanced"}),
        ("propose_experiments", "Suggest 4 exploratory experiments to reduce uncertainty.", {"n": 4, "strategy": "explore"}),
        ("rehearse", "조건 {cond} 로 가상 리허설 돌려줘.", {"conditions": "{COND}"}),
        ("rehearse", "Rehearse {cond} and report predicted mean and 90% CI.", {"conditions": "{COND}"}),
        ("explain", "조건 {cond} 의 예측 근거와 변수 기여도를 설명해줘.", {"conditions": "{COND}"}),
        ("run_experiment", "PyLabRobot 로봇으로 {cond} 실행해줘 (승인 요청).", {"conditions": "{COND}", "backend": "pylabrobot"}),
        ("run_experiment", "Execute {cond} using human bench SOP.", {"conditions": "{COND}", "backend": "human"}),
        ("record_result", "방금 실행한 run_demo01 결과 {obj}={val} 기록해줘.", {"run_id": "run_demo01", "outcomes": "{OUT}"}),
        ("compare", "조건 A({cond})와 조건 B({cond2})를 비교해줘.", {"condition_a": "{COND}", "condition_b": "{COND2}"}),
        ("report", "지금까지의 실험 결과를 마크다운 랩노트 리포트로 만들어줘.", {}),
        ("create_domain", "온도 50~200도, 용매 DMF/DMSO로 수율 최대화하는 새 도메인 만들어줘.", {"description_or_spec": "온도 50~200도, 용매 DMF/DMSO로 수율 최대화", "confirmed": False}),
        ("import_data", "experiments.csv 파일 데이터를 불러와서 열 매핑 미리보기 보여줘.", {"csv_text_or_path": "experiments.csv", "confirmed": False}),
    ]

    rows: List[Dict[str, Any]] = []
    for i in range(n_examples):
        dom = acq_domains[i % len(acq_domains)]
        c1, c2 = dom.sample_random(2, rng=rng, respect_constraints=True)
        tool_name, u_tpl, arg_tpl = templates[i % len(templates)]

        args = {}
        for k, v in arg_tpl.items():
            if v == "{COND}":
                args[k] = c1
            elif v == "{COND2}":
                args[k] = c2
            elif v == "{OUT}":
                o = dom.primary_objective
                args[k] = {o.name: round(0.6 * o.range_high + 0.4 * o.range_low, 2)}
            else:
                args[k] = v

        u_text = u_tpl.format(
            cond=json.dumps(c1, ensure_ascii=False),
            cond2=json.dumps(c2, ensure_ascii=False),
            obj=dom.primary_objective.name,
            val=round(0.6 * dom.primary_objective.range_high, 1),
        )
        sys_msg = (
            f"You are LabWorld Copilot. Active domain: {dom.name} ({dom.domain_id}), "
            f"variables={dom.variable_names}, objectives={dom.objective_names}."
        )
        rows.append({
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": u_text},
            ],
            "tools": TOOL_SCHEMAS,
            "target_tool_call": {"name": tool_name, "arguments": args},
        })

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def generate_proposer_sft(
    n_examples: int = 120,
    out_path: Path | None = None,
    pfn: PretrainedLabPFNv3 | None = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate Structured-CoT <think>+<proposal> SFT trajectories across 50:50 procedural curriculum."""
    rng = np.random.default_rng(seed)
    gen = ProceduralDomainGenerator(seed=seed + 3)
    pfn_model = pfn or PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=160, seed=seed)
    acq = MultiObjectiveAcquisition()

    rows: List[Dict[str, Any]] = []
    n_doms = max(6, min(40, n_examples // 3))
    doms = [gen.sample_domain(idx=d_i, curriculum_mode="auto") for d_i in range(n_doms)]

    for i in range(n_examples):
        pdom = doms[i % len(doms)]
        wm = LabWorldV4(pdom.spec, pfn=pfn_model)
        n_obs = int(rng.integers(4, 18))
        init_cands = pdom.spec.sample_random(n_obs, rng=rng, respect_constraints=True)
        history = []
        for step_idx, c in enumerate(init_cands, start=1):
            out = pdom.oracle_fn(c, True)
            wm.observe(c, out)
            history.append({"step": step_idx, "conditions": c, "outcomes": out})

        n_prop = int(rng.choice([2, 3]))
        props_exp = acq.propose(wm, n=1, strategy="exploit", n_pool=80, seed=seed + i)
        props_bal = acq.propose(wm, n=max(1, n_prop - 1), strategy="balanced", n_pool=80, seed=seed + i + 17)
        # Ensure distinct candidates
        cand_dicts = [props_exp[0]["conditions"]]
        for pb in props_bal:
            if pb["conditions"] not in cand_dicts and len(cand_dicts) < n_prop:
                cand_dicts.append(pb["conditions"])
        while len(cand_dicts) < n_prop:
            cand_dicts.append(pdom.spec.sample_random(1, rng=rng, respect_constraints=True)[0])

        msgs = build_proposer_messages(pdom.spec, history, n_proposals=n_prop)
        think_txt = build_analytical_think(pdom.spec, history, cand_dicts, wm=wm)
        target_str = f"<think>{think_txt}</think>\n<proposal>{json.dumps(cand_dicts, ensure_ascii=False)}</proposal>"
        rows.append({
            "messages": msgs,
            "target": target_str,
            "domain_id": pdom.spec.domain_id,
            "curriculum_mode": pdom.curriculum_mode,
        })

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows
