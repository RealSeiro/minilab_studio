"""Natural-language to DomainSpecV2 builder (uses BrainClient when online, rule parser fallback offline)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .spec import ConstraintSpec, DomainSpecV2, ObjectiveSpec, SafetyLimit, VariableSpecV2


def _slugify(text: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    if len(ascii_part) >= 3:
        return ascii_part[:40]
    return f"custom_lab_{abs(hash(text)) % 100000}"


class NLDomainBuilder:
    """Builds a validated DomainSpecV2 draft from Korean or English natural language."""

    def __init__(self, brain_client: Optional[Any] = None) -> None:
        self.brain_client = brain_client

    def build_draft(self, prompt: str, domain_id_hint: Optional[str] = None) -> Tuple[DomainSpecV2, str]:
        """Parse NL specification into a DomainSpecV2 draft + human-readable explanation."""
        # Try connected LLM Brain first if available
        if self.brain_client is not None and getattr(self.brain_client, "is_llm_available", lambda: False)():
            try:
                spec = self._build_via_llm(prompt, domain_id_hint)
                if spec is not None:
                    return spec, "LLM 두뇌가 자연어 명세를 구조화했습니다. 변수 범위와 목표를 확인 후 확정해주세요."
            except Exception:
                pass
        spec = self._build_rule_based(prompt, domain_id_hint)
        return spec, "규칙 기반 파서가 도메인 초안을 생성했습니다. 변수·범위·목표를 확인하고 승인해주세요."

    def _build_via_llm(self, prompt: str, domain_id_hint: Optional[str]) -> Optional[DomainSpecV2]:
        sys_msg = (
            "Extract a valid JSON DomainSpecV2 object from the user's experimental domain description. "
            "Required keys: domain_id, name, description, variables (list of {name, kind[continuous|integer|categorical|smiles], "
            "low, high, choices, unit}), objectives (list of {name, direction[maximize|minimize|target], unit, range_low, range_high, weight}). "
            "Respond with JSON only."
        )
        raw = self.brain_client.simple_json_completion(sys_msg, prompt)
        if not isinstance(raw, dict):
            return None
        if domain_id_hint:
            raw["domain_id"] = domain_id_hint
        return DomainSpecV2.from_dict(raw)

    def _build_rule_based(self, prompt: str, domain_id_hint: Optional[str]) -> DomainSpecV2:
        text = prompt.strip()
        variables: List[VariableSpecV2] = []
        seen_names = set()

        # Pattern 1: categorical choices e.g. "용매 DMF/DMSO/THF" or "catalyst: A, B, C" or "solvent [DMF, DMSO]"
        cat_patterns = [
            r"([A-Za-z0-9_가-힣]+)\s*(?:는|은|:|\(|선택지)?\s*([A-Za-z0-9_+-]+(?:\s*/\s*[A-Za-z0-9_+-]+){1,10})",
            r"([A-Za-z0-9_가-힣]+)\s*(?:in|choices|:)\s*\[([^\]]+)\]",
        ]
        for pat in cat_patterns:
            for m in re.finditer(pat, text):
                raw_name = m.group(1).strip()
                raw_choices = m.group(2)
                sep = "/" if "/" in raw_choices else ","
                choices = [c.strip() for c in raw_choices.split(sep) if c.strip()]
                if len(choices) >= 2 and not all(re.fullmatch(r"[\d.]+", c) for c in choices):
                    name = self._normalize_var_name(raw_name)
                    if name not in seen_names:
                        seen_names.add(name)
                        kind = "smiles" if "smiles" in name.lower() else "categorical"
                        variables.append(
                            VariableSpecV2(
                                name=name,
                                kind=kind,
                                choices=choices,
                                description=f"Categorical choice from '{raw_name}'",
                                default=choices[0],
                            )
                        )

        # Pattern 2: numeric range e.g. "온도 60~180도", "Temp 60-180 C", "pH 4.0 to 9.0", "농도 0.1~1.0M"
        num_pat = re.compile(
            r"([A-Za-z가-힣][A-Za-z0-9_가-힣]*)\s*(?:은|는|:|=|\s)\s*(-?\d+(?:\.\d+)?)\s*(?:~|-|to)\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z%/°℃도]*)"
        )
        for m in num_pat.finditer(text):
            raw_name, lo_s, hi_s, unit = m.group(1).strip(), m.group(2), m.group(3), m.group(4).strip()
            lo, hi = float(lo_s), float(hi_s)
            if hi <= lo:
                continue
            name = self._normalize_var_name(raw_name)
            if name in seen_names:
                continue
            seen_names.add(name)
            is_int = ("int" in raw_name.lower() or "횟수" in raw_name or "cycle" in raw_name.lower())
            variables.append(
                VariableSpecV2(
                    name=name,
                    kind="integer" if is_int else "continuous",
                    low=lo,
                    high=hi,
                    unit=unit.replace("도", "C"),
                    description=f"Parsed from '{raw_name}'",
                )
            )

        if not variables:
            variables = [
                VariableSpecV2("Temperature", "continuous", 25.0, 150.0, unit="C", description="Reaction temperature"),
                VariableSpecV2("Concentration", "continuous", 0.05, 1.0, unit="M", description="Reactant concentration"),
            ]

        # Objectives parsing
        objectives: List[ObjectiveSpec] = []
        if "최소" in text or "minimize" in text.lower() or "낮" in text:
            direction = "minimize"
        elif "목표값" in text or "target" in text.lower():
            direction = "target"
        else:
            direction = "maximize"

        obj_match = re.search(
            r"(수율|전환율|효율|순도|강도|전도도|수명|비용|오차|yield|purity|efficiency|selectivity|conductivity|loss|error)\s*(?:을|를)?\s*(최대화|최소화|maximize|minimize)?",
            text,
            flags=re.IGNORECASE,
        )
        obj_name = "Response"
        if obj_match:
            obj_name = self._normalize_obj_name(obj_match.group(1))
        objectives.append(
            ObjectiveSpec(
                name=obj_name,
                direction=direction,
                unit="%" if obj_name in ("Yield", "Purity", "Efficiency") else "",
                range_low=0.0,
                range_high=100.0,
                weight=1.0,
            )
        )

        # Constraints (simple "A + B <= C")
        constraints: List[ConstraintSpec] = []
        con_m = re.search(r"([A-Za-z0-9_]+)\s*\+\s*([A-Za-z0-9_]+)\s*<=\s*(\d+(?:\.\d+)?)", text)
        if con_m:
            v1, v2, rhs = con_m.group(1), con_m.group(2), float(con_m.group(3))
            constraints.append(
                ConstraintSpec(
                    name=f"{v1}_{v2}_cap",
                    kind="linear_inequality",
                    coefficients={v1: 1.0, v2: 1.0},
                    rhs=rhs,
                    description=f"{v1} + {v2} <= {rhs}",
                )
            )

        did = domain_id_hint or _slugify(text[:48])
        spec = DomainSpecV2(
            domain_id=did,
            name=text[:48].strip(),
            description=text,
            variables=variables,
            objectives=objectives,
            constraints=constraints,
            safety_limits=[],
            metadata={"created_from": "nl_builder"},
        )
        return spec

    @staticmethod
    def _normalize_var_name(raw: str) -> str:
        mapping = {
            "온도": "Temperature",
            "반응온도": "Temperature",
            "어닐링온도": "Anneal_Temp",
            "농도": "Concentration",
            "압력": "Pressure",
            "시간": "Time",
            "반응시간": "Reaction_Time",
            "용매": "Solvent",
            "촉매": "Catalyst",
            "리간드": "Ligand",
            "염기": "Base",
            "첨가제": "Additive",
            "유량": "Flow_Rate",
            "전압": "Voltage",
            "속도": "Speed",
        }
        if raw in mapping:
            return mapping[raw]
        clean = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
        return clean if clean else f"Var_{abs(hash(raw)) % 1000}"

    @staticmethod
    def _normalize_obj_name(raw: str) -> str:
        mapping = {
            "수율": "Yield",
            "전환율": "Conversion",
            "효율": "Efficiency",
            "순도": "Purity",
            "강도": "Strength",
            "전도도": "Conductivity",
            "수명": "Lifetime",
            "비용": "Cost",
            "오차": "Error",
        }
        low = raw.lower()
        for k, v in mapping.items():
            if k in raw:
                return v
        return raw.capitalize() if low.isascii() else "Response"
