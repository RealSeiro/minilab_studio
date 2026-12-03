"""JSON-persisted DomainRegistry with versioning and 3 migrated example domains."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Dict, List, Optional

from .spec import (
    ConstraintSpec,
    DomainSpecV2,
    ObjectiveSpec,
    SafetyLimit,
    VariableSpecV2,
)

DEFAULT_DOMAINS_DIR = Path(__file__).resolve().parents[1] / "data" / "domains"


def build_example_specs() -> List[DomainSpecV2]:
    """Build the 3 migrated example domain specs (multi-objective, SMILES, constrained)."""
    perovskite = DomainSpecV2(
        domain_id="perovskite_multimodal",
        name="Halide Perovskite Thin-Film Lab",
        version=1,
        description="Mixed continuous + additive passivation formulation for perovskite solar cell efficiency and stability.",
        variables=[
            VariableSpecV2("Anneal_Temp", "continuous", 80.0, 200.0, unit="C", description="Annealing temperature (thermal degradation above 165 C)", expected_direction="optimum", default=130.0),
            VariableSpecV2("Cs_Ratio", "continuous", 0.0, 0.4, unit="mol", description="Cesium A-site cation fraction", expected_direction="saturation", default=0.15),
            VariableSpecV2("Precursor_Conc", "continuous", 0.8, 1.6, unit="M", description="Precursor solution molarity", expected_direction="positive", default=1.2),
            VariableSpecV2("Additive", "categorical", choices=["MACl", "PEAI", "BABr", "None"], description="Passivation additive", default="MACl"),
        ],
        objectives=[
            ObjectiveSpec("PCE", direction="maximize", unit="%", range_low=0.0, range_high=25.0, weight=0.75),
            ObjectiveSpec("Stability", direction="maximize", unit="h", range_low=0.0, range_high=1000.0, weight=0.25),
        ],
        constraints=[
            ConstraintSpec(
                name="high_conc_cs_solubility",
                kind="linear_inequality",
                coefficients={"Cs_Ratio": 1.0, "Precursor_Conc": 0.4},
                rhs=0.98,
                description="High Cs ratio with very high molarity causes precursor precipitation (Cs_Ratio + 0.4*Precursor_Conc <= 0.98).",
            )
        ],
        safety_limits=[
            SafetyLimit("Anneal_Temp", min_safe=60.0, max_safe=195.0, message="Thermal film decomposition risk above 195 C", severity="warn"),
        ],
        metadata={"is_example": True, "has_simulator": True, "modalities": ["scalar", "uv_vis", "process_log", "microscopy"]},
    )

    nature2021 = DomainSpecV2(
        domain_id="nature2021_organic_smiles",
        name="Direct Arylation SMILES HTE (Shields et al. 2021)",
        version=1,
        description="Pd-catalyzed C-H direct arylation optimization over base, phosphine ligand, solvent SMILES, concentration, and temperature.",
        variables=[
            VariableSpecV2(
                "Base_SMILES",
                "smiles",
                choices=["O=C([O-])C.[K+]", "O=C([O-])C(C)(C)C.[K+]", "O=C([O-])[O-].[Cs+].[Cs+]", "O=C([O-])C.[Cs+]"],
                description="Base SMILES structure",
                default="O=C([O-])C.[K+]",
            ),
            VariableSpecV2(
                "Ligand_SMILES",
                "smiles",
                choices=["CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1", "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "CC(C)(C)P(C(C)(C)C)c1ccc(N(C)C)cc1", "CN(C)c1ccccc1P(C1CCCCC1)C1CCCCC1"],
                description="Phosphine ligand SMILES",
                default="CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1",
            ),
            VariableSpecV2(
                "Solvent_SMILES",
                "smiles",
                choices=["CC(=O)N(C)C", "CC(=O)N(C)C", "Cc1ccccc1", "O=CN(C)C"],
                description="Reaction solvent SMILES",
                default="CC(=O)N(C)C",
            ),
            VariableSpecV2("Concentration", "continuous", 0.05, 0.20, unit="M", description="Substrate concentration", expected_direction="saturation", default=0.12),
            VariableSpecV2("Temp_C", "continuous", 90.0, 130.0, unit="C", description="Reaction temperature", expected_direction="positive", default=110.0),
        ],
        objectives=[
            ObjectiveSpec("Yield", direction="maximize", unit="%", range_low=0.0, range_high=100.0, weight=1.0),
        ],
        safety_limits=[
            SafetyLimit("Temp_C", min_safe=20.0, max_safe=150.0, message="Solvent boiling/overpressure threshold > 150 C", severity="warn"),
        ],
        metadata={"is_example": True, "has_simulator": True},
    )

    battery = DomainSpecV2(
        domain_id="battery_electrolyte",
        name="Li-Ion Battery Electrolyte Formulation",
        version=1,
        description="High-conductivity LiPF6 / EC / EMC electrolyte optimization with SEI additive.",
        variables=[
            VariableSpecV2("Salt_Conc", "continuous", 0.3, 2.5, unit="M", description="LiPF6 salt molarity (viscosity penalty at high conc)", expected_direction="optimum", default=1.2),
            VariableSpecV2("Additive_Wt", "continuous", 0.0, 10.0, unit="wt%", description="FEC/VC cooperative SEI additive", expected_direction="saturation", default=3.0),
            VariableSpecV2("EC_Fraction", "continuous", 0.1, 0.7, unit="vol", description="Ethylene carbonate volume fraction", expected_direction="positive", default=0.35),
        ],
        objectives=[
            ObjectiveSpec("Ionic_Conductivity", direction="maximize", unit="mS/cm", range_low=0.0, range_high=15.0, weight=1.0),
        ],
        constraints=[
            ConstraintSpec(
                name="salt_ec_viscosity_cap",
                kind="linear_inequality",
                coefficients={"Salt_Conc": 0.5, "EC_Fraction": 1.0},
                rhs=1.75,
                description="Avoid excessive viscosity (0.5*Salt_Conc + EC_Fraction <= 1.75).",
            )
        ],
        safety_limits=[
            SafetyLimit("Salt_Conc", min_safe=0.1, max_safe=2.8, message="High LiPF6 concentration HF risk", severity="warn"),
        ],
        metadata={"is_example": True, "has_simulator": True},
    )
    return [perovskite, nature2021, battery]


class DomainRegistry:
    """Thread-safe JSON-backed domain registry."""

    def __init__(self, storage_dir: Optional[Path] = None, seed_examples: bool = True) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir else DEFAULT_DOMAINS_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if seed_examples:
            for spec in build_example_specs():
                if not self.exists(spec.domain_id):
                    self.save(spec, bump_version=False)

    def _path(self, domain_id: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in domain_id)
        return self.storage_dir / f"{safe}.json"

    def exists(self, domain_id: str) -> bool:
        return self._path(domain_id).exists()

    def list_domains(self) -> List[DomainSpecV2]:
        with self._lock:
            specs: List[DomainSpecV2] = []
            for p in sorted(self.storage_dir.glob("*.json")):
                try:
                    specs.append(DomainSpecV2.from_json(p.read_text(encoding="utf-8")))
                except Exception:
                    continue
            return specs

    def list_ids(self) -> List[str]:
        return [s.domain_id for s in self.list_domains()]

    def get(self, domain_id: str) -> DomainSpecV2:
        with self._lock:
            p = self._path(domain_id)
            if not p.exists():
                raise KeyError(f"Domain '{domain_id}' not found in registry.")
            return DomainSpecV2.from_json(p.read_text(encoding="utf-8"))

    def save(self, spec: DomainSpecV2, bump_version: bool = True) -> DomainSpecV2:
        with self._lock:
            spec.validate()
            p = self._path(spec.domain_id)
            if bump_version and p.exists():
                try:
                    prev = DomainSpecV2.from_json(p.read_text(encoding="utf-8"))
                    spec.version = prev.version + 1
                except Exception:
                    pass
            p.write_text(spec.to_json(), encoding="utf-8")
            return spec

    def delete(self, domain_id: str) -> bool:
        with self._lock:
            p = self._path(domain_id)
            if p.exists():
                p.unlink()
                return True
            return False
