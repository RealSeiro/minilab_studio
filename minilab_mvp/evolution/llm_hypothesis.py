"""Dynamic LLM Hypothesis Generator proposing safe symbolic physics edits."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from models.base_physics import EDIT_GRAMMAR, BasePhysicsModel, safe_compile_expression

_LOCAL_SYMBOLIC_LIBRARY: tuple[dict[str, str], ...] = (
    {
        "name": "sigmoid_x1",
        "expr": "1 / (1 + exp(-12 * (x1 - 0.55)))",
        "description": "Sharp sigmoidal activation along x1 around 0.55",
        "regime": "고농도 x1 구간에서 급격히 전이되는 시그모이드 포화 항",
    },
    {
        "name": "thresh_x1_x2",
        "expr": "maximum(x1 - 0.4, 0) * x2",
        "description": "Thresholded x1-x2 inhibition/synergy above x1=0.4",
        "regime": "x1 > 0.4 조건에서 x2와 결합해 비선형 편차를 만드는 임계 교호작용 항",
    },
    {
        "name": "quad_interaction_x1_x2",
        "expr": "(x1 ** 2) * x2",
        "description": "Quadratic-linear interaction x1^2 * x2",
        "regime": "x1 고농도와 x2 고온이 겹칠 때 증폭되는 2차 교호작용 항",
    },
    {
        "name": "sat_x1_x3",
        "expr": "(x1 ** 4) / (x1 ** 4 + 0.5 ** 4) * x3",
        "description": "Catalyst-modulated Hill saturation along x1 * x3",
        "regime": "촉매(x3)와 x1 포화 거동이 결합된 촉매 변조 포화 항",
    },
    {
        "name": "tanh_x1",
        "expr": "tanh(6 * (x1 - 0.55))",
        "description": "Symmetric tanh transition along x1",
        "regime": "중간 농도(x1≈0.55) 전후로 반응 경향이 반전되는 쌍곡탄젠트 전이 항",
    },
    {
        "name": "exp_decay_x1_x2",
        "expr": "exp(-3 * x1) * x2",
        "description": "Exponentially damped x2 sensitivity along x1",
        "regime": "저농도 x1 영역에서 x2 민감도가 지수적으로 변하는 감쇠 결합 항",
    },
)


@dataclass(frozen=True)
class ProposedHypothesis:
    """A candidate symbolic physical term proposed by LLM or local residual analysis."""

    name: str
    expr: str
    description: str
    rationale: str
    source: str  # "gemini" | "local"


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """Extract first JSON array from model text output."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        bracket = re.search(r"(\[.*\])", cleaned, re.DOTALL)
        if bracket:
            cleaned = bracket.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON list of hypotheses.")
    return [item for item in parsed if isinstance(item, dict)]


class LLMHypothesisGenerator:
    """Proposes new symbolic physical edits when Replication Gate confirms a model defect."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-4-hydrogen",
        mode: str = "auto",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.mode = mode  # "auto" | "gemini" | "local"

    def _resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        return os.environ.get("GEMINI_API_KEY")

    def summarize_residuals(
        self,
        X: np.ndarray,
        y_corr: np.ndarray,
        base_model: BasePhysicsModel,
    ) -> dict[str, Any]:
        """Compute regime-level residual statistics and top outlier-robust residual points."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y_corr, dtype=float).ravel()
        res = y_arr - base_model.predict(X_arr)

        def _regime_mean(mask: np.ndarray) -> float | None:
            if not np.any(mask):
                return None
            return round(float(np.median(res[mask])), 4)

        x1 = X_arr[:, 0]
        x2 = X_arr[:, 1]
        x3 = X_arr[:, 2]
        regimes = {
            "x1_low (<0.4)": _regime_mean(x1 < 0.4),
            "x1_mid (0.4~0.7)": _regime_mean((x1 >= 0.4) & (x1 < 0.7)),
            "x1_high (>=0.7)": _regime_mean(x1 >= 0.7),
            "x1_high_x2_high (>=0.6, >=0.6)": _regime_mean((x1 >= 0.6) & (x2 >= 0.6)),
            "x2_high (>=0.6)": _regime_mean(x2 >= 0.6),
            "x3_high (>=0.6)": _regime_mean(x3 >= 0.6),
        }
        top_idx = np.argsort(np.abs(res))[-8:][::-1]
        top_points = [
            {
                "x1": round(float(X_arr[i, 0]), 3),
                "x2": round(float(X_arr[i, 1]), 3),
                "x3": round(float(X_arr[i, 2]), 3),
                "residual": round(float(res[i]), 3),
            }
            for i in top_idx
        ]
        return {
            "active_edits": list(base_model.active_edits),
            "n_obs": len(y_arr),
            "median_abs_residual": round(float(np.median(np.abs(res))), 4),
            "regimes": regimes,
            "top_residual_points": top_points,
        }

    def _propose_local(
        self,
        X: np.ndarray,
        y_corr: np.ndarray,
        base_model: BasePhysicsModel,
        max_candidates: int = 3,
    ) -> list[ProposedHypothesis]:
        """Synthesize data-grounded symbolic edits locally from residual correlations."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y_corr, dtype=float).ravel()
        res = y_arr - base_model.predict(X_arr)
        # Clip extreme outlier residuals before correlation scoring
        res_clipped = np.clip(res, -1.8, 1.8)
        res_centered = res_clipped - np.mean(res_clipped)
        res_norm = float(np.linalg.norm(res_centered))

        summary = self.summarize_residuals(X_arr, y_arr, base_model)
        existing_names = set(base_model.all_edit_specs().keys())

        scored: list[tuple[float, dict[str, str]]] = []
        for item in _LOCAL_SYMBOLIC_LIBRARY:
            name = item["name"]
            if name in existing_names:
                continue
            try:
                fn = safe_compile_expression(item["expr"])
                feat = fn(X_arr)
                feat_c = feat - np.mean(feat)
                feat_norm = float(np.linalg.norm(feat_c))
                corr = abs(float(np.dot(res_centered, feat_c)) / max(res_norm * feat_norm, 1e-8))
                scored.append((corr, item))
            except ValueError:
                continue

        scored.sort(key=lambda t: t[0], reverse=True)
        proposals: list[ProposedHypothesis] = []
        reg = summary["regimes"]
        for corr, item in scored[:max_candidates]:
            rationale = (
                f"잔차 상관도 {corr:.2f}: {item['regime']} 제안 "
                f"(x1_high 중앙잔차={reg.get('x1_high (>=0.7)')}, "
                f"x1·x2 고구간={reg.get('x1_high_x2_high (>=0.6, >=0.6)')})"
            )
            proposals.append(
                ProposedHypothesis(
                    name=item["name"],
                    expr=item["expr"],
                    description=item["description"],
                    rationale=rationale,
                    source="local",
                )
            )
        return proposals

    def _propose_gemini(
        self,
        X: np.ndarray,
        y_corr: np.ndarray,
        base_model: BasePhysicsModel,
        api_key: str,
        max_candidates: int = 3,
    ) -> list[ProposedHypothesis]:
        """Ask Gemini Interactions API to propose novel safe symbolic physical mechanism terms."""
        from google import genai

        summary = self.summarize_residuals(X, y_corr, base_model)
        existing_names = list(base_model.all_edit_specs().keys())

        system_instruction = (
            "당신은 자율 실험실(Self-Driving Lab)의 물리·화학 수식 발견 과학자입니다. "
            "현재 베이스 물리 모델이 설명하지 못하는 잔차 패턴을 보고, x1, x2, x3만을 사용한 새로운 대수적 기저 항 후보를 제안하세요. "
            "허용 변수: x1, x2, x3. 허용 함수: exp, log, sqrt, sin, cos, tanh, abs, clip, maximum, minimum. "
            "반드시 JSON 배열만 출력하세요. 각 원소는 name(영문 snake_case), expr(수식 문자열), description(영문 한 줄), rationale(한국어 과학적 근거)를 포함해야 합니다."
        )
        prompt = (
            f"이미 문법에 존재하는 항 목록(중복 금지): {existing_names}\n"
            f"현재 모델 잔차 요약:\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n\n"
            f"최대 {max_candidates}개의 새로운 물리 메커니즘 항 후보를 JSON 배열로 제안하세요."
        )

        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=self.model,
            system_instruction=system_instruction,
            input=prompt,
            store=False,
        )
        text = getattr(interaction, "output_text", None) or ""
        items = _extract_json_array(text)

        existing_set = set(existing_names)
        proposals: list[ProposedHypothesis] = []
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        for raw in items:
            name = re.sub(r"[^a-zA-Z0-9_]", "_", str(raw.get("name", "")).strip()).lower()
            expr = str(raw.get("expr", "")).strip()
            if not name or name in existing_set or name in EDIT_GRAMMAR or not expr:
                continue
            try:
                fn = safe_compile_expression(expr)
                vals = fn(X_arr)
                if not np.all(np.isfinite(vals)) or float(np.std(vals)) <= 1e-6:
                    continue
            except ValueError:
                continue

            existing_set.add(name)
            proposals.append(
                ProposedHypothesis(
                    name=name,
                    expr=expr,
                    description=str(raw.get("description", expr))[:120],
                    rationale=str(raw.get("rationale", "Gemini 잔차 분석 기반 신규 가설"))[:240],
                    source="gemini",
                )
            )
            if len(proposals) >= max_candidates:
                break
        return proposals

    def propose_candidates(
        self,
        X: np.ndarray,
        y_corr: np.ndarray,
        base_model: BasePhysicsModel,
        max_candidates: int = 3,
    ) -> list[ProposedHypothesis]:
        """Propose validated symbolic mechanism candidates via Gemini (if available) or local fallback."""
        if self.mode == "local":
            return self._propose_local(X, y_corr, base_model, max_candidates=max_candidates)

        api_key = self._resolve_api_key()
        if api_key and self.mode in ("auto", "gemini"):
            try:
                gemini_props = self._propose_gemini(
                    X, y_corr, base_model, api_key=api_key, max_candidates=max_candidates
                )
                if gemini_props:
                    return gemini_props
            except Exception:
                pass

        return self._propose_local(X, y_corr, base_model, max_candidates=max_candidates)
