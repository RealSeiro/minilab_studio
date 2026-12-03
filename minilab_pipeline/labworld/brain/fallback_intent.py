"""Bilingual (Korean/English) deterministic intent parser when vLLM/llama.cpp is unavailable."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from labworld.domain.spec import DomainSpecV2


class FallbackIntentParser:
    """Classifies researcher NL requests into one of the 10 LabWorld tools + extracted arguments."""

    def parse(self, user_text: str, domain: DomainSpecV2, pending_runs: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        text = user_text.strip()
        low = text.lower()

        # 1. record_result
        if self._has_any(low, ["결과 기록", "결과 입력", "측정값", "실측", "기록해", "입력해", "record_result", "record result", "log result", "measured"]):
            return "record_result", self._extract_record_result(text, domain, pending_runs)

        # 2. create_domain
        if self._has_any(low, ["도메인 만들", "도메인 생성", "새 도메인", "새 실험 정의", "create domain", "new domain", "define domain"]):
            return "create_domain", {"description_or_spec": text, "confirmed": False}

        # 3. import_data
        if self._has_any(low, ["csv", "임포트", "데이터 불러", "데이터 올", "import data", "upload data", "load data"]):
            return "import_data", {"csv_text_or_path": self._extract_csv_or_path(text), "confirmed": False}

        # 4. report
        if self._has_any(low, ["리포트", "보고서", "실험 노트", "랩노트", "정리해서 내보", "markdown", "report", "lab notebook", "export summary"]):
            return "report", {}

        # 5. compare
        if self._has_any(low, ["비교", "vs", "차이", "어느 게 나", "어느쪽", "compare", "versus"]):
            cond_a, cond_b = self._extract_two_conditions(text, domain)
            return "compare", {"condition_a": cond_a, "condition_b": cond_b}

        # 6. run_experiment (physical/robotic execution — always gated by approval!)
        if self._has_any(low, ["실행해", "실행 진행", "실험 진행", "돌려", "로봇", "파이랩로봇", "디스펜스", "합성 시작", "수동 sop", "run experiment", "execute", "pylabrobot", "sila2", "matterix", "run on robot", "dispense"]):
            cond = self._extract_conditions(text, domain)
            backend = "pylabrobot" if self._has_any(low, ["로봇", "robot", "pylabrobot", "액체", "dispense"]) else (
                "sila2" if "sila2" in low else ("matterix" if "matterix" in low else "human")
            )
            return "run_experiment", {"conditions": cond, "backend": backend}

        # 7. explain
        if self._has_any(low, ["설명", "왜", "원인", "기여도", "메커니즘", "충돌", "신뢰할", "explain", "why", "attribution", "mechanism"]):
            cond = self._extract_conditions(text, domain)
            return "explain", {"conditions": cond}

        # 8. propose_experiments
        if self._has_any(low, ["추천", "제안", "다음 실험", "후보", "탐색", "최적화", "뽑아", "propose", "suggest", "recommend", "next experiment", "explore", "exploit"]):
            n = 3
            m_n = re.search(r"(\d+)\s*(?:개|건|가지|experiments|candidates|runs)?", text)
            if m_n:
                cand_n = int(m_n.group(1))
                if 1 <= cand_n <= 10:
                    n = cand_n
            strategy = "balanced"
            if self._has_any(low, ["탐색", "explore", "불확실", "uncertainty"]):
                strategy = "explore"
            elif self._has_any(low, ["활용", "exploit", "보수", "안전", "lcb"]):
                strategy = "exploit"
            elif self._has_any(low, ["ei", "expected improvement"]):
                strategy = "ei"
            return "propose_experiments", {"n": n, "strategy": strategy}

        # 9. rehearse
        if self._has_any(low, ["리허설", "예측", "시뮬", "얼마나 나올", "테스트해", "어떨까", "rehearse", "predict", "what if", "estimate"]):
            cond = self._extract_conditions(text, domain)
            return "rehearse", {"conditions": cond}

        # 10. describe_state (default fallback for status / overview questions)
        if self._has_any(low, ["상태", "현황", "요약", "몇 개", "현재", "도메인 알려", "status", "state", "summary", "overview", "describe"]):
            return "describe_state", {}

        # If numeric variable assignments appear, assume rehearse; otherwise describe_state
        cond = self._extract_conditions(text, domain, only_explicit=True)
        if cond:
            full_cond = domain.default_record()
            full_cond.update(cond)
            return "rehearse", {"conditions": full_cond}
        return "describe_state", {}

    @staticmethod
    def _has_any(text: str, keywords: List[str]) -> bool:
        return any(k in text for k in keywords)

    def _extract_conditions(
        self, text: str, domain: DomainSpecV2, only_explicit: bool = False
    ) -> Dict[str, Any]:
        cond: Dict[str, Any] = {} if only_explicit else domain.default_record()
        for v in domain.variables:
            # Match key=val or key: val or Korean alias
            patterns = [
                rf"{re.escape(v.name)}\s*(?:=|:|은|는)?\s*(-?\d+(?:\.\d+)?)" if v.kind in ("continuous", "integer") else rf"{re.escape(v.name)}\s*(?:=|:|은|는)?\s*([A-Za-z0-9_.\[\]()+=#-]+)",
            ]
            for pat in patterns:
                m = re.search(pat, text, flags=re.IGNORECASE)
                if m:
                    coerced, err = v.coerce_value(m.group(1), allow_default=False)
                    if not err:
                        cond[v.name] = coerced
                        break
            # Also match explicit categorical choice mention anywhere in text
            if v.kind == "categorical" and v.choices and v.name not in cond:
                for ch in v.choices:
                    if re.search(rf"\b{re.escape(ch)}\b", text, flags=re.IGNORECASE):
                        cond[v.name] = ch
                        break
        # Alias support for common Korean terms (온도 -> *Temp*, 농도 -> *Conc*)
        m_temp = re.search(r"온도\s*(-?\d+(?:\.\d+)?)", text)
        if m_temp:
            for v in domain.variables:
                if "temp" in v.name.lower():
                    val, err = v.coerce_value(m_temp.group(1), allow_default=False)
                    if not err:
                        cond[v.name] = val
                        break
        m_conc = re.search(r"농도\s*(-?\d+(?:\.\d+)?)", text)
        if m_conc:
            for v in domain.variables:
                if "conc" in v.name.lower():
                    val, err = v.coerce_value(m_conc.group(1), allow_default=False)
                    if not err:
                        cond[v.name] = val
                        break
        return cond

    def _extract_two_conditions(self, text: str, domain: DomainSpecV2) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        parts = re.split(r"\bvs\b|와|과|대비|compare", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            return self._extract_conditions(parts[0], domain), self._extract_conditions(parts[1], domain)
        base = domain.default_record()
        alt = domain.default_record()
        # Pick second categorical choice or slightly higher primary numeric var
        for v in domain.variables:
            if v.kind == "categorical" and len(v.choices) >= 2:
                alt[v.name] = v.choices[1]
                break
            elif v.kind in ("continuous", "integer"):
                alt[v.name] = round(0.75 * v.high + 0.25 * v.low, 3) if v.kind == "continuous" else int(round(0.75 * v.high + 0.25 * v.low))
                break
        return base, alt

    def _extract_record_result(
        self, text: str, domain: DomainSpecV2, pending_runs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        run_id = None
        m_rid = re.search(r"(run_[a-zA-Z0-9]+)", text)
        if m_rid:
            run_id = m_rid.group(1)
        elif pending_runs:
            run_id = pending_runs[-1]["run_id"]

        outcomes: Dict[str, float] = {}
        for o in domain.objectives:
            m_o = re.search(rf"{re.escape(o.name)}\s*(?:=|:|은|는|가)?\s*(-?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
            if m_o:
                outcomes[o.name] = float(m_o.group(1))
        if not outcomes:
            # Fallback to first float number after outcome keywords
            nums = re.findall(r"(-?\d+(?:\.\d+)?)", re.sub(r"run_[a-zA-Z0-9]+", "", text))
            if nums:
                outcomes[domain.primary_objective.name] = float(nums[-1])
            else:
                outcomes[domain.primary_objective.name] = round(0.5 * (domain.primary_objective.range_low + domain.primary_objective.range_high), 2)

        cond = self._extract_conditions(text, domain, only_explicit=True)
        out: Dict[str, Any] = {"outcomes": outcomes, "notes": text}
        if run_id:
            out["run_id"] = run_id
        elif cond:
            full = domain.default_record()
            full.update(cond)
            out["conditions"] = full
        else:
            out["conditions"] = domain.default_record()
        return out

    @staticmethod
    def _extract_csv_or_path(text: str) -> str:
        if "\n" in text and "," in text:
            return text
        m = re.search(r"([A-Za-z0-9_./\\:-]+\.csv)", text)
        if m:
            return m.group(1)
        return ""
