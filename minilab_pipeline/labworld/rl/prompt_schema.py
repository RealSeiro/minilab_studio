"""4B-Optimized Prompt Schema: Ranked Top-K + Recent Runs + Normalized [0..1] Coordinates."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from labworld.domain.spec import DomainSpecV2


def _run_desirability(domain: DomainSpecV2, outcomes: Dict[str, Any]) -> float:
    total_w = max(sum(o.weight for o in domain.objectives), 1e-8)
    val = 0.0
    for o in domain.objectives:
        if o.name in outcomes and outcomes[o.name] is not None:
            val += o.weight * o.desirability(float(outcomes[o.name]))
        else:
            val += o.weight * 0.5
    return float(val / total_w)


def _format_run_line(tag: str, step: Any, cond: Dict[str, Any], out: Dict[str, Any], domain: DomainSpecV2) -> str:
    c_parts = []
    for v in domain.variables:
        if v.name not in cond:
            continue
        val = cond[v.name]
        if v.kind in ("continuous", "integer"):
            span = max(v.high - v.low, 1e-12)
            u = max(0.0, min(1.0, (float(val) - v.low) / span))
            c_parts.append(f"{v.name}={float(val):.3g}[{u:.2f}]")
        else:
            c_parts.append(f"{v.name}={val}")
    o_parts = [f"{o.name}={float(out[o.name]):.3g}" for o in domain.objectives if o.name in out]
    return f"  {tag} step={step}: ({', '.join(c_parts)}) -> {', '.join(o_parts)}"


def build_proposer_messages(
    domain: DomainSpecV2,
    history_runs: List[Dict[str, Any]],
    n_proposals: int = 3,
    strategy_hint: str = "balanced",
    world_model_hints: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Format DomainSpecV2 + Ranked Top-5 + Recent-5 runs for Qwen3-4B proposer."""
    var_lines = []
    for v in domain.variables:
        if v.kind in ("continuous", "integer"):
            var_lines.append(f"- {v.name} ({v.kind}): [{v.low}, {v.high}] {v.unit} | cue={v.expected_direction}")
        else:
            ch = ", ".join(v.choices[:8]) if v.choices else "open string"
            var_lines.append(f"- {v.name} ({v.kind}): choices=[{ch}]")

    obj_lines = [
        f"- {o.name}: {o.direction} ({o.unit}, range [{o.range_low}, {o.range_high}], weight={o.weight})"
        for o in domain.objectives
    ]
    con_lines = [f"- {c.description or c.name}" for c in domain.constraints] or ["- None"]

    ranked_block = "  (No observations yet — rely cautiously on cues and diversify)"
    recent_block = "  (None)"
    if history_runs:
        scored = []
        for idx, r in enumerate(history_runs):
            out = r.get("outcomes", {})
            d_score = _run_desirability(domain, out)
            scored.append((d_score, idx, r))
        scored.sort(key=lambda x: x[0], reverse=True)

        top_lines = []
        for rank_i, (_, _, r) in enumerate(scored[:5], start=1):
            tag = "[#1 BEST]" if rank_i == 1 else f"[#{rank_i}]"
            top_lines.append(_format_run_line(tag, r.get("step", "?"), r.get("conditions", r), r.get("outcomes", {}), domain))
        if len(scored) > 5:
            _, _, worst_r = scored[-1]
            top_lines.append(_format_run_line("[WORST]", worst_r.get("step", "?"), worst_r.get("conditions", worst_r), worst_r.get("outcomes", {}), domain))
        ranked_block = "\n".join(top_lines)

        rec_lines = [
            _format_run_line("[RECENT]", r.get("step", "?"), r.get("conditions", r), r.get("outcomes", {}), domain)
            for r in history_runs[-5:]
        ]
        recent_block = "\n".join(rec_lines)

    schema_example = json.dumps([domain.default_record()], ensure_ascii=False)
    sys_msg = (
        "You are an autonomous laboratory scientist proposer. "
        "Analyze best/worst runs, variable sensitivities, untested categories, and constraints inside <think>...</think> (concisely <= 250 tokens), "
        f"then output a JSON array of exactly {n_proposals} diverse, constraint-satisfying candidate experiments inside <proposal>...</proposal>."
    )
    hints_block = f"\nWorld Model Guidance:\n{world_model_hints}\n" if world_model_hints else ""
    user_msg = (
        f"Domain: {domain.name} ({domain.domain_id})\n"
        f"Description: {domain.description}\n"
        f"Strategy: {strategy_hint}\n\n"
        f"Variables (values include [0..1] normalized position in brackets in history):\n" + "\n".join(var_lines) + "\n\n"
        f"Objectives:\n" + "\n".join(obj_lines) + "\n\n"
        f"Constraints:\n" + "\n".join(con_lines) + "\n"
        f"{hints_block}\n"
        f"Ranked Observations (Top-5 & Worst out of {len(history_runs)} total):\n{ranked_block}\n\n"
        f"Most Recent Observations:\n{recent_block}\n\n"
        f"Output format:\n<think>concise scientific reasoning...</think>\n<proposal>{schema_example}</proposal>"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def parse_proposal_response(text: str, domain: DomainSpecV2) -> List[Dict[str, Any]]:
    """Extract and strictly validate proposal candidates from <proposal>...</proposal> or JSON block."""
    if not text:
        return []
    m = re.search(r"<proposal>\s*(.*?)\s*</proposal>", text, flags=re.DOTALL | re.IGNORECASE)
    raw_block = m.group(1).strip() if m else text.strip()
    arr_start = raw_block.find("[")
    arr_end = raw_block.rfind("]")
    obj_start = raw_block.find("{")
    obj_end = raw_block.rfind("}")

    parsed: Any = None
    try:
        if arr_start >= 0 and arr_end > arr_start:
            parsed = json.loads(raw_block[arr_start : arr_end + 1])
        elif obj_start >= 0 and obj_end > obj_start:
            parsed = [json.loads(raw_block[obj_start : obj_end + 1])]
    except Exception:
        return []

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    valid_list: List[Dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        clean, errs = domain.validate_record(item, coerce=True, strict_keys=False)
        if not errs:
            valid_list.append(clean)
    return valid_list
