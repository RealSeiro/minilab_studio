"""Pluggable ResultSource abstractions (zero mandatory hardcoded oracle)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple
import numpy as np

from .spec import DomainSpecV2


class ResultSource(Protocol):
    """Protocol for obtaining experimental outcomes after physical/virtual execution."""

    source_tag: str

    def measure(
        self, domain: DomainSpecV2, conditions: Dict[str, Any]
    ) -> Tuple[str, Optional[Dict[str, float]], str]:
        """Return (status['pending'|'completed'], outcomes_or_None, note)."""
        ...


class ManualHumanSource:
    """Default real-lab mode: registers a pending run until a human/instrument calls record_result."""

    source_tag: str = "human"

    def measure(
        self, domain: DomainSpecV2, conditions: Dict[str, Any]
    ) -> Tuple[str, Optional[Dict[str, float]], str]:
        return (
            "pending",
            None,
            "Awaiting physical lab measurement. Use record_result(run_id, values) once assayed.",
        )


class DatasetLookupSource:
    """Pool-based replay source matching the nearest real experiment from a loaded dataset."""

    source_tag: str = "import"

    def __init__(
        self,
        records: List[Dict[str, Any]],
        targets: List[Dict[str, float]],
        domain: DomainSpecV2,
    ) -> None:
        self.records = records
        self.targets = targets
        self.domain = domain

    def _dist(self, a: Dict[str, Any], b: Dict[str, Any]) -> float:
        d = 0.0
        for v in self.domain.variables:
            if v.kind in ("continuous", "integer"):
                span = max(v.high - v.low, 1e-12)
                da = float(a.get(v.name, v.resolved_default()))
                db = float(b.get(v.name, v.resolved_default()))
                d += ((da - db) / span) ** 2
            else:
                if str(a.get(v.name, "")).strip() != str(b.get(v.name, "")).strip():
                    d += 1.0
        return float(d)

    def measure(
        self, domain: DomainSpecV2, conditions: Dict[str, Any]
    ) -> Tuple[str, Optional[Dict[str, float]], str]:
        if not self.records:
            return "pending", None, "Empty lookup dataset."
        best_i = min(range(len(self.records)), key=lambda i: self._dist(conditions, self.records[i]))
        return "completed", dict(self.targets[best_i]), f"Matched offline record #{best_i}"


class SimulatorSource:
    """Optional physics-grounded simulator source for the 3 example domains (never required)."""

    source_tag: str = "sim"

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def supports(domain_id: str) -> bool:
        return domain_id in (
            "perovskite_multimodal",
            "nature2021_organic_smiles",
            "battery_electrolyte",
        )

    def measure(
        self, domain: DomainSpecV2, conditions: Dict[str, Any]
    ) -> Tuple[str, Optional[Dict[str, float]], str]:
        did = domain.domain_id
        if did == "perovskite_multimodal":
            t_n = (float(conditions["Anneal_Temp"]) - 80.0) / 120.0
            cs_n = float(conditions["Cs_Ratio"]) / 0.4
            conc_n = (float(conditions["Precursor_Conc"]) - 0.8) / 0.8
            add_bonus = {"MACl": 0.10, "PEAI": 0.07, "BABr": 0.03, "None": -0.04}.get(
                str(conditions.get("Additive", "None")), 0.0
            )
            collapse = 0.50 / (1.0 + np.exp(-np.clip((t_n - 0.72) / 0.07, -15, 15)))
            synergy = 0.28 * (cs_n - 0.5) * (conc_n - 0.5) * 2.0
            pce_n = float(np.clip(0.48 + 0.24 * t_n - collapse + synergy + 0.12 * conc_n + add_bonus + self.rng.normal(0.0, 0.02), 0.01, 0.99))
            stab_n = float(np.clip(0.32 + 0.36 * cs_n - 0.45 * collapse + 0.15 * conc_n + 0.8 * add_bonus + self.rng.normal(0.0, 0.025), 0.01, 0.99))
            return (
                "completed",
                {"PCE": round(pce_n * 25.0, 3), "Stability": round(stab_n * 1000.0, 1)},
                "Simulated perovskite thin-film assay (source=sim)",
            )

        if did == "battery_electrolyte":
            salt_n = (float(conditions["Salt_Conc"]) - 0.3) / 2.2
            add_n = float(conditions["Additive_Wt"]) / 10.0
            ec_n = (float(conditions["EC_Fraction"]) - 0.1) / 0.6
            hill = (max(add_n, 1e-4) ** 5) / (max(add_n, 1e-4) ** 5 + 0.52 ** 5)
            yn = float(np.clip(0.30 + 0.42 * hill - 0.55 * (salt_n - 0.48) ** 2 + 0.18 * ec_n + self.rng.normal(0.0, 0.02), 0.01, 0.99))
            return (
                "completed",
                {"Ionic_Conductivity": round(yn * 15.0, 3)},
                "Simulated battery EIS conductivity measurement (source=sim)",
            )

        if did == "nature2021_organic_smiles":
            conc_n = (float(conditions["Concentration"]) - 0.05) / 0.15
            temp_n = (float(conditions["Temp_C"]) - 90.0) / 40.0
            lig = str(conditions.get("Ligand_SMILES", ""))
            lig_bonus = 0.22 if "P(C2CCCCC2)" in lig else (0.14 if "C(C)(C)C" in lig else 0.06)
            base = str(conditions.get("Base_SMILES", ""))
            base_bonus = 0.15 if "Cs+" in base else 0.05
            yn = float(np.clip(0.28 + 0.25 * temp_n + 0.16 * conc_n + lig_bonus + base_bonus + self.rng.normal(0.0, 0.03), 0.01, 0.98))
            return (
                "completed",
                {"Yield": round(yn * 100.0, 2)},
                "Simulated HTE direct arylation surrogate assay (source=sim)",
            )

        return "pending", None, "No built-in simulator for custom domain; awaiting human measurement."
