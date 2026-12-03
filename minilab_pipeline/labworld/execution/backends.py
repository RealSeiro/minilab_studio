"""Execution Backends: Human Manual SOP, PyLabRobot Live, SiLA 2, and MATTERIX."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

from .lab_ir import ExecutableProtocol, LabBlueprint
from .plr_session import compute_stoichiometric_transfers, get_plr_session


@dataclass
class ExecutionReceipt:
    backend_name: str
    protocol_id: str
    status: str  # "COMPLETED" | "PENDING_RESULT" | "BLOCKED_SAFETY"
    timestamp_utc: str
    generated_artifact_title: str
    generated_artifact_code: str
    step_logs: List[str]
    source_tag: str = "human"
    simulator_launched: Optional[str] = None
    simulator_url: Optional[str] = None
    plr_details: Optional[Dict[str, Any]] = None


class BaseExecutionBackend:
    name: str = "base"
    source_tag: str = "robot"

    def translate(self, protocol: ExecutableProtocol, blueprint: LabBlueprint) -> tuple[str, str]:
        raise NotImplementedError

    def run_hardware(
        self,
        protocol: ExecutableProtocol,
        blueprint: LabBlueprint,
        launch_simulator: bool = False,
    ) -> ExecutionReceipt:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        title, artifact = self.translate(protocol, blueprint)
        if not protocol.safety_ok:
            return ExecutionReceipt(
                backend_name=self.name,
                protocol_id=protocol.protocol_id,
                status="BLOCKED_SAFETY",
                timestamp_utc=ts,
                generated_artifact_title=title,
                generated_artifact_code=artifact,
                step_logs=[f"[BLOCKED] {m}" for m in protocol.safety_messages],
                source_tag=self.source_tag,
            )
        logs = [f"[{self.name}] Compiled {protocol.protocol_id} for '{blueprint.lab_title}'"]
        for s in protocol.steps:
            logs.append(f"  Step {s.step_index}/{len(protocol.steps)} [{s.equipment_id}:{s.op}] {s.description} ({s.duration_sec:.0f}s)")
        return ExecutionReceipt(
            backend_name=self.name,
            protocol_id=protocol.protocol_id,
            status="COMPLETED",
            timestamp_utc=ts,
            generated_artifact_title=title,
            generated_artifact_code=artifact,
            step_logs=logs,
            source_tag=self.source_tag,
        )


class HumanManualBackend(BaseExecutionBackend):
    """Generates a human-readable Wet-Lab SOP Checklist & waits for manual record_result."""

    name = "human"
    source_tag = "human"

    def translate(self, protocol: ExecutableProtocol, blueprint: LabBlueprint) -> tuple[str, str]:
        lines = [
            f"# Human Experiment SOP ({protocol.protocol_id})",
            f"Lab: {blueprint.lab_title}",
            f"Estimated Duration: {protocol.estimated_duration_min} min",
            "",
            "## Target Conditions:",
        ]
        for k, v in protocol.record.items():
            lines.append(f"- **{k}**: `{v}`")
        lines.extend(["", "## Procedure Checklist:"])
        for s in protocol.steps:
            lines.append(f"{s.step_index}. [{s.op.upper()}] {s.description} (~{s.duration_sec:.0f}s)")
        lines.extend(["", "## Safety Notes:"] + [f"- {m}" for m in protocol.safety_messages])
        return "Human Lab Bench SOP Checklist", "\n".join(lines)

    def run_hardware(
        self,
        protocol: ExecutableProtocol,
        blueprint: LabBlueprint,
        launch_simulator: bool = False,
    ) -> ExecutionReceipt:
        rec = super().run_hardware(protocol, blueprint, launch_simulator=False)
        if rec.status != "BLOCKED_SAFETY":
            rec.status = "PENDING_RESULT"
            rec.step_logs.append("[human] SOP issued to researcher. Awaiting manual outcome via record_result().")
        return rec


class PyLabRobotSimBackend(BaseExecutionBackend):
    name = "pylabrobot"
    source_tag = "robot"

    def translate(self, protocol: ExecutableProtocol, blueprint: LabBlueprint) -> tuple[str, str]:
        transfers = compute_stoichiometric_transfers(
            protocol.domain_id, protocol.record, domain=protocol.domain_spec
        )
        lines = [
            f"# Auto-compiled Stoichiometric PyLabRobot Script ({protocol.protocol_id})",
            "from pylabrobot.liquid_handling import LiquidHandler",
            "from pylabrobot.liquid_handling.backends import LiquidHandlerChatterboxBackend",
            "",
            "async def run_protocol(lh, tip_rack, source_plate, reaction_plate, well='A1'):",
            "    await lh.pick_up_tips(tip_rack[well])",
        ]
        for sw, rname, vol in transfers:
            lines.append(f"    await lh.aspirate(source_plate['{sw}'], vols=[{vol}])  # {rname}")
            lines.append(f"    await lh.dispense(reaction_plate[well], vols=[{vol}])")
        lines.append("    await lh.drop_tips(tip_rack[well])")
        return "PyLabRobot Stoichiometric Executable Code", "\n".join(lines)

    def run_hardware(
        self,
        protocol: ExecutableProtocol,
        blueprint: LabBlueprint,
        launch_simulator: bool = False,
    ) -> ExecutionReceipt:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        title, artifact = self.translate(protocol, blueprint)
        if not protocol.safety_ok:
            return ExecutionReceipt(
                backend_name=self.name,
                protocol_id=protocol.protocol_id,
                status="BLOCKED_SAFETY",
                timestamp_utc=ts,
                generated_artifact_title=title,
                generated_artifact_code=artifact,
                step_logs=[f"[BLOCKED] {m}" for m in protocol.safety_messages],
                source_tag=self.source_tag,
            )

        logs = [f"[PyLabRobot] Compiling {protocol.protocol_id} for '{blueprint.lab_title}'"]
        plr_res = None
        sim_url = None
        sim_msg = None
        if launch_simulator:
            plr_res = get_plr_session().execute_protocol(protocol, step_delay=0.30, enable_visualizer=True)
            artifact = plr_res["python_code"]
            sim_url = plr_res["visualizer_url"]
            sim_msg = f"Well {plr_res['dest_well']} · Tracked {plr_res['tracked_dest_volume_ul']} uL (Run #{plr_res['run_count']}/96)"
            logs.append(f"[PyLabRobot Live] {sim_msg}")
            for tr in plr_res["transfers"]:
                logs.append(f"  Dispense {tr['volume_ul']} uL of {tr['reagent']} ({tr['source_well']} -> {plr_res['dest_well']})")

        for s in protocol.steps:
            if s.op != "dispense":
                logs.append(f"  Step {s.step_index}/{len(protocol.steps)} [{s.equipment_id}:{s.op}] {s.description} -> OK")

        return ExecutionReceipt(
            backend_name=self.name,
            protocol_id=protocol.protocol_id,
            status="COMPLETED",
            timestamp_utc=ts,
            generated_artifact_title="PyLabRobot Live Executed Code" if plr_res else title,
            generated_artifact_code=artifact,
            step_logs=logs,
            source_tag=self.source_tag,
            simulator_launched=sim_msg,
            simulator_url=sim_url,
            plr_details=plr_res,
        )


class SiLA2RestBackend(BaseExecutionBackend):
    name = "sila2"
    source_tag = "robot"

    def translate(self, protocol: ExecutableProtocol, blueprint: LabBlueprint) -> tuple[str, str]:
        payload = {
            "standard": "SiLA 2 (v1.1) Orchestration Batch",
            "protocol_id": protocol.protocol_id,
            "lab": blueprint.lab_title,
            "commands": [
                {
                    "step": s.step_index,
                    "server_uuid": f"sila2://{s.equipment_id}.labworld.local:50051",
                    "feature": f"org.silastandard/lab/{s.op.title()}Controller/v1",
                    "parameters": s.params,
                    "timeout_sec": s.duration_sec + 30.0,
                }
                for s in protocol.steps
            ],
        }
        return "SiLA 2 Standard Command Payload (JSON)", json.dumps(payload, indent=2, ensure_ascii=False)


class MatterixExportBackend(BaseExecutionBackend):
    name = "matterix"
    source_tag = "robot"

    def translate(self, protocol: ExecutableProtocol, blueprint: LabBlueprint) -> tuple[str, str]:
        eq_map = {e.equipment_id: e for e in blueprint.equipment}
        workflow = {
            "framework": "MATTERIX (NVIDIA Isaac Sim / Isaac Lab Digital Twin)",
            "protocol_id": protocol.protocol_id,
            "scene_assets": [{"id": e.equipment_id, "model": e.model_name, "usd": e.usd_asset} for e in blueprint.equipment],
            "skill_graph": [
                {
                    "step": s.step_index,
                    "skill": s.op,
                    "target_asset": eq_map[s.equipment_id].usd_asset if s.equipment_id in eq_map else "",
                    "params": s.params,
                    "sim_duration_sec": s.duration_sec,
                }
                for s in protocol.steps
            ],
        }
        return "MATTERIX 3D Digital Twin Workflow (USD/JSON)", json.dumps(workflow, indent=2, ensure_ascii=False)


def get_backend(backend_name: str) -> BaseExecutionBackend:
    name = (backend_name or "human").lower().strip()
    if name == "pylabrobot":
        return PyLabRobotSimBackend()
    if name == "sila2":
        return SiLA2RestBackend()
    if name == "matterix":
        return MatterixExportBackend()
    return HumanManualBackend()
