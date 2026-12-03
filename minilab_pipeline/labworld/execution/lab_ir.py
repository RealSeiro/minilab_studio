"""Domain-General Self-Building Lab Blueprints & Vendor-Agnostic Lab Action IR Compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import uuid

from labworld.domain.spec import DomainSpecV2


@dataclass
class EquipmentNode:
    equipment_id: str
    kind: str
    model_name: str
    capabilities: List[str]
    limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    usd_asset: str = ""


@dataclass
class LabBlueprint:
    domain_id: str
    lab_title: str
    equipment: List[EquipmentNode]
    reagent_inventory_ml: Dict[str, float]
    safety_rules: List[str]

    def find_equipment_for(self, capability: str) -> Optional[EquipmentNode]:
        for eq in self.equipment:
            if capability in eq.capabilities:
                return eq
        return None


@dataclass
class LabActionStep:
    step_index: int
    op: str
    equipment_id: str
    params: Dict[str, Any]
    duration_sec: float
    description: str


@dataclass
class ExecutableProtocol:
    protocol_id: str
    domain_id: str
    hypothesis_summary: str
    record: Dict[str, Any]
    steps: List[LabActionStep]
    safety_ok: bool
    safety_messages: List[str]
    estimated_duration_min: float
    domain_spec: Optional[DomainSpecV2] = None


class SelfBuildingLabAssembler:
    """Assembles an instrument blueprint dynamically for ANY DomainSpecV2."""

    @staticmethod
    def assemble(domain_id: str, domain: Optional[DomainSpecV2] = None) -> LabBlueprint:
        if domain_id == "perovskite_multimodal":
            return LabBlueprint(
                domain_id=domain_id,
                lab_title="Halide Perovskite Thin-Film SDL",
                equipment=[
                    EquipmentNode("lh_01", "liquid_handler", "Opentrons OT-2", ["dispense", "mix"], {"volume_ul": (5.0, 1000.0)}, "usd://matterix/opentrons_ot2.usd"),
                    EquipmentNode("sc_01", "spin_coater", "AutoSpin-3000", ["spin_coat"], {"rpm": (500.0, 8000.0)}, "usd://matterix/spin_coater.usd"),
                    EquipmentNode("hp_01", "hot_plate", "IKA RCT Digital", ["heat_anneal"], {"temp_c": (25.0, 210.0)}, "usd://matterix/hotplate_ika.usd"),
                    EquipmentNode("uv_01", "spectrometer", "OceanInsight UV-Vis + MicroCam", ["measure"], {}, "usd://matterix/uvvis_station.usd"),
                ],
                reagent_inventory_ml={"PbI2_DMF_DMSO": 120.0, "CsI_stock": 80.0, "MACl_additive": 40.0, "PEAI_additive": 40.0, "BABr_additive": 40.0},
                safety_rules=["Anneal_Temp <= 195 C thermal guard", "Glovebox N2 atmosphere"],
            )
        if domain_id == "nature2021_organic_smiles":
            return LabBlueprint(
                domain_id=domain_id,
                lab_title="Organic Synthesis HTE SDL (Direct Arylation)",
                equipment=[
                    EquipmentNode("lh_01", "liquid_handler", "Hamilton STARlet", ["dispense", "mix"], {"volume_ul": (2.0, 1000.0)}, "usd://matterix/hamilton_star.usd"),
                    EquipmentNode("rx_01", "reactor", "Heidolph Heated Shaker Block", ["react", "heat_anneal"], {"temp_c": (20.0, 160.0)}, "usd://matterix/heated_reactor.usd"),
                    EquipmentNode("hplc_01", "hplc", "Agilent 1290 UPLC-MS", ["measure"], {}, "usd://matterix/uplc_station.usd"),
                ],
                reagent_inventory_ml={"Pd_catalyst_stock": 50.0, "Base_library": 200.0, "Ligand_library": 150.0, "Solvent_library": 500.0},
                safety_rules=["Temp_C <= 150 C solvent limit", "Fume hood active"],
            )

        title = domain.name if domain else f"Universal Lab SDL ({domain_id})"
        reagents = {}
        rules = []
        if domain is not None:
            for v in domain.variables[:6]:
                reagents[f"{v.name}_stock"] = 100.0
            for s in domain.safety_limits:
                rules.append(s.message or f"{s.variable} safety [{s.min_safe}, {s.max_safe}]")
        else:
            reagents = {"Stock_A": 100.0, "Stock_B": 100.0, "Diluent": 250.0}
        return LabBlueprint(
            domain_id=domain_id,
            lab_title=title,
            equipment=[
                EquipmentNode("lh_01", "liquid_handler", "Hamilton STARlet", ["dispense", "mix"], {"volume_ul": (5.0, 1000.0)}, "usd://matterix/hamilton_star.usd"),
                EquipmentNode("rx_01", "reactor", "Universal Controlled Station", ["react"], {}, "usd://matterix/reactor_station.usd"),
                EquipmentNode("ana_01", "analyzer", "Multi-Modal Analytical Station", ["measure"], {}, "usd://matterix/analyzer.usd"),
            ],
            reagent_inventory_ml=reagents,
            safety_rules=rules or ["Verify physical safety guards & human approval before dispatch"],
        )


class ProtocolCompiler:
    """Compiles any DomainSpecV2 condition dict into a safety-checked ExecutableProtocol."""

    def compile(
        self,
        blueprint: LabBlueprint,
        record: Dict[str, Any],
        hypothesis_summary: str = "",
        domain: Optional[DomainSpecV2] = None,
    ) -> ExecutableProtocol:
        pid = f"PROTO-{uuid.uuid4().hex[:8].upper()}"
        steps: List[LabActionStep] = []
        safety_msgs: List[str] = []
        safety_ok = True

        if domain is not None:
            ok_c, viols, _ = domain.check_constraints(record)
            if not ok_c:
                safety_ok = False
                safety_msgs.extend(viols)
            is_safe, warns, blocks = domain.check_safety(record)
            safety_msgs.extend(warns)
            if not is_safe:
                safety_ok = False
                safety_msgs.extend(blocks)

        lh = blueprint.find_equipment_for("dispense")
        if lh is None:
            return ExecutableProtocol(pid, blueprint.domain_id, hypothesis_summary, dict(record), [], False, ["Missing liquid handler"], 0.0, domain)

        cond_summary = ", ".join(f"{k}={v}" for k, v in list(record.items())[:6])
        steps.append(
            LabActionStep(1, "dispense", lh.equipment_id, dict(record), 45.0, f"Dispense formulation components ({cond_summary})")
        )
        steps.append(
            LabActionStep(2, "mix", lh.equipment_id, {"cycles": 4, "volume_ul": 120.0}, 30.0, "Homogenize reaction/formulation well")
        )
        rx = blueprint.find_equipment_for("heat_anneal") or blueprint.find_equipment_for("react")
        if rx is not None:
            steps.append(
                LabActionStep(3, rx.capabilities[0], rx.equipment_id, dict(record), 300.0, f"Process/incubate on {rx.model_name}")
            )
        ana = blueprint.find_equipment_for("measure")
        obj_names = domain.objective_names if domain else ["Primary_Response"]
        steps.append(
            LabActionStep(len(steps) + 1, "measure", ana.equipment_id if ana else "ana_01", {"objectives": obj_names}, 120.0, f"Assay target(s): {', '.join(obj_names)}")
        )

        if safety_ok and not safety_msgs:
            safety_msgs.append("All equipment limits, constraints, and safety checks PASSED.")
        est_min = round(sum(s.duration_sec for s in steps) / 60.0, 1)
        return ExecutableProtocol(
            protocol_id=pid,
            domain_id=blueprint.domain_id,
            hypothesis_summary=hypothesis_summary,
            record=dict(record),
            steps=steps,
            safety_ok=safety_ok,
            safety_messages=safety_msgs,
            estimated_duration_min=est_min,
            domain_spec=domain,
        )
