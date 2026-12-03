"""UniversalLabSession: Thread-safe orchestrator of DomainRegistry, DatasetStore, LabWorldV4, and Execution."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from labworld.execution.backends import get_backend
from labworld.execution.lab_ir import ProtocolCompiler, SelfBuildingLabAssembler
from labworld.world_model.acquisition import MultiObjectiveAcquisition
from labworld.world_model.core import LabWorldV4
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3
from .dataset import DatasetStore
from .registry import DomainRegistry
from .result_sources import ManualHumanSource, ResultSource, SimulatorSource
from .spec import ConstraintSpec, DomainSpecV2


class UniversalLabSession:
    """Zero-oracle-dependency central session supporting arbitrary domains, CSV, manual results, & robots."""

    def __init__(
        self,
        initial_domain: str = "perovskite_multimodal",
        registry_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        pfn: Optional[PretrainedLabPFNv3] = None,
        seed: int = 42,
    ) -> None:
        self._lock = threading.RLock()
        self.registry = DomainRegistry(storage_dir=registry_dir, seed_examples=True)
        self.store = DatasetStore(db_path=db_path)
        self.pfn = pfn or PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=160, seed=seed)
        self.acquisition = MultiObjectiveAcquisition()
        self.compiler = ProtocolCompiler()
        self.sim_source = SimulatorSource(seed=seed)
        self.human_source = ManualHumanSource()
        self.custom_sources: Dict[str, ResultSource] = {}

        self.domain: DomainSpecV2
        self.world_model: LabWorldV4
        self._seed = seed

        avail = self.registry.list_ids()
        target_id = initial_domain if initial_domain in avail else (avail[0] if avail else "")
        if not target_id:
            raise RuntimeError("No domains available in DomainRegistry.")
        self.switch_domain(target_id)

    def register_result_source(self, domain_id: str, source: ResultSource) -> None:
        with self._lock:
            self.custom_sources[domain_id] = source

    def _rebuild_world_model(self) -> None:
        self.world_model = LabWorldV4(domain=self.domain, pfn=self.pfn)
        X_list, Y_list = self.store.get_completed_xy(self.domain.domain_id)
        if X_list:
            self.world_model.observe_batch(X_list, Y_list)

    def switch_domain(self, domain_id: str) -> Dict[str, Any]:
        with self._lock:
            self.domain = self.registry.get(domain_id)
            self._rebuild_world_model()
            self.store.log_audit(domain_id, "system", "switch_domain", {"version": self.domain.version})
            return self.get_state()

    def create_domain(self, spec: DomainSpecV2, switch_to: bool = True) -> Dict[str, Any]:
        with self._lock:
            saved = self.registry.save(spec, bump_version=True)
            self.store.log_audit(saved.domain_id, "user", "create_domain", {"name": saved.name, "dim": saved.dim})
            if switch_to:
                return self.switch_domain(saved.domain_id)
            return saved.to_dict()

    def seed_example_observations(self, n: int = 8) -> int:
        """Optionally seed n initial simulator runs for example domains ONLY if empty."""
        with self._lock:
            existing = self.store.list_runs(self.domain.domain_id)
            if existing:
                return 0
            if not self.sim_source.supports(self.domain.domain_id):
                return 0
            rng = np.random.default_rng(self._seed)
            samples = self.domain.sample_random(n, rng=rng, respect_constraints=True)
            added = 0
            for cond in samples:
                status, out, note = self.sim_source.measure(self.domain, cond)
                if status == "completed" and out is not None:
                    self.store.add_run(self.domain.domain_id, cond, outcomes=out, status="completed", source="sim", notes=note)
                    added += 1
            self._rebuild_world_model()
            self.store.log_audit(self.domain.domain_id, "system", "seed_demo_data", {"count": added})
            return added

    def suggest_csv_mapping(self, csv_text_or_path: str) -> Dict[str, Any]:
        with self._lock:
            return self.store.suggest_csv_mapping(csv_text_or_path, self.domain)

    def import_csv(
        self,
        csv_text_or_path: str,
        mapping: Optional[Dict[str, Any]] = None,
        source: str = "import",
    ) -> Dict[str, Any]:
        with self._lock:
            res = self.store.import_csv(csv_text_or_path, self.domain, mapping=mapping, source=source)
            self._rebuild_world_model()
            res["n_obs_total"] = self.world_model.n_obs
            return res

    def rehearse(self, record: Dict[str, Any], strict_keys: bool = True) -> Dict[str, Any]:
        with self._lock:
            clean, errs = self.domain.validate_record(record, coerce=True, strict_keys=strict_keys)
            if errs:
                raise ValueError("; ".join(errs))
            pred = self.world_model.predict(clean, include_attributions=True)
            return {
                "domain_id": self.domain.domain_id,
                "conditions": clean,
                "verdict": pred.verdict,
                "verdict_reason": pred.verdict_reason,
                "constraint_violation_prob": round(pred.constraint_violation_prob, 4),
                "violated_constraints": pred.violated_constraints,
                "safety_warnings": pred.safety_warnings,
                "attributions": pred.attributions,
                "warnings": pred.warnings,
                "primary": {
                    "name": pred.primary.name,
                    "unit": pred.primary.unit,
                    "mean": round(pred.primary.mean_raw, 4),
                    "std": round(pred.primary.std_raw, 4),
                    "ci90": [round(pred.primary.ci90_raw[0], 4), round(pred.primary.ci90_raw[1], 4)],
                    "local_prior_gate": round(pred.primary.local_prior_gate, 3),
                    "prior_mean": round(pred.primary.prior_mean_raw, 4),
                    "data_mean": round(pred.primary.data_mean_raw, 4),
                    "world_weights": {k: round(v, 3) for k, v in pred.primary.world_weights.items()},
                    "active_mechanisms": pred.primary.active_mechanisms,
                },
                "objectives": {
                    k: {
                        "name": v.name,
                        "unit": v.unit,
                        "mean": round(v.mean_raw, 4),
                        "std": round(v.std_raw, 4),
                        "ci90": [round(v.ci90_raw[0], 4), round(v.ci90_raw[1], 4)],
                        "conformal_z": round(v.calib_quantile_z, 3),
                    }
                    for k, v in pred.objectives.items()
                },
            }

    def propose_experiments(
        self,
        n: int = 3,
        strategy: str = "balanced",
        extra_constraints: Optional[List[ConstraintSpec]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            props = self.acquisition.propose(
                self.world_model, n=n, strategy=strategy, extra_constraints=extra_constraints
            )
            self.store.log_audit(
                self.domain.domain_id,
                "copilot",
                "propose_experiments",
                {"n": len(props), "strategy": strategy},
            )
            return {"domain_id": self.domain.domain_id, "strategy": strategy, "proposals": props}

    def explain(self, record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            target = record if record is not None else self.domain.default_record()
            reh = self.rehearse(target, strict_keys=False)
            sorted_attr = sorted(reh["attributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)
            return {
                "domain_id": self.domain.domain_id,
                "conditions": reh["conditions"],
                "primary": reh["primary"],
                "verdict": reh["verdict"],
                "verdict_reason": reh["verdict_reason"],
                "top_attributions": [{"variable": k, "delta": v} for k, v in sorted_attr],
                "active_mechanisms": reh["primary"]["active_mechanisms"],
                "semantic_rules": [
                    r.description for r in self.world_model.surrogates[self.domain.primary_objective.name].memory.semantic_rules
                ],
                "honesty": self.world_model.get_honesty_metrics(),
            }

    def execute_experiment(
        self,
        record: Dict[str, Any],
        backend_name: str = "human",
        launch_simulator: bool = False,
        use_sim_oracle: bool = False,
        approved_by: str = "human_user",
        hypothesis_summary: str = "",
    ) -> Dict[str, Any]:
        """Compile & execute an experiment AFTER approval. Never requires an oracle."""
        with self._lock:
            clean, errs = self.domain.validate_record(record, coerce=True, strict_keys=False)
            if errs:
                raise ValueError("; ".join(errs))

            pred = self.world_model.predict(clean, include_attributions=False)
            bp = SelfBuildingLabAssembler.assemble(self.domain.domain_id, domain=self.domain)
            protocol = self.compiler.compile(bp, clean, hypothesis_summary=hypothesis_summary, domain=self.domain)
            backend = get_backend(backend_name)
            receipt = backend.run_hardware(protocol, bp, launch_simulator=launch_simulator)

            if receipt.status == "BLOCKED_SAFETY":
                self.store.log_audit(
                    self.domain.domain_id,
                    approved_by,
                    "execution_blocked_safety",
                    {"protocol_id": protocol.protocol_id, "reasons": protocol.safety_messages},
                )
                return {
                    "status": "BLOCKED_SAFETY",
                    "protocol": asdict(protocol),
                    "receipt": asdict(receipt),
                }

            # Determine result source: custom lookup/instrument -> optional simulator -> human pending
            outcomes: Optional[Dict[str, float]] = None
            run_status = "pending"
            note = "Awaiting measurement via record_result()."
            source_tag = receipt.source_tag

            if self.domain.domain_id in self.custom_sources:
                run_status, outcomes, note = self.custom_sources[self.domain.domain_id].measure(self.domain, clean)
                source_tag = self.custom_sources[self.domain.domain_id].source_tag
            elif use_sim_oracle and self.sim_source.supports(self.domain.domain_id):
                run_status, outcomes, note = self.sim_source.measure(self.domain, clean)
                source_tag = "sim"

            pred_snapshot = {
                o_name: {
                    "mean": round(op.mean_raw, 4),
                    "ci90": [round(op.ci90_raw[0], 4), round(op.ci90_raw[1], 4)],
                }
                for o_name, op in pred.objectives.items()
            }
            run_id = self.store.add_run(
                domain_id=self.domain.domain_id,
                conditions=clean,
                outcomes=outcomes,
                status=run_status,
                source=source_tag,
                predicted=pred_snapshot,
                notes=f"[{backend.name}] {note}",
            )
            if run_status == "completed" and outcomes is not None:
                self.world_model.observe(clean, outcomes)

            self.store.log_audit(
                self.domain.domain_id,
                approved_by,
                "execute_experiment",
                {"run_id": run_id, "backend": backend.name, "status": run_status, "source": source_tag},
            )
            return {
                "status": run_status,
                "run_id": run_id,
                "conditions": clean,
                "outcomes": outcomes,
                "predicted": pred_snapshot,
                "receipt": {
                    "backend_name": receipt.backend_name,
                    "protocol_id": receipt.protocol_id,
                    "status": receipt.status,
                    "generated_artifact_title": receipt.generated_artifact_title,
                    "generated_artifact_code": receipt.generated_artifact_code,
                    "step_logs": receipt.step_logs,
                    "simulator_launched": receipt.simulator_launched,
                    "simulator_url": receipt.simulator_url,
                    "plr_details": receipt.plr_details,
                },
                "n_obs": self.world_model.n_obs,
            }

    def record_result(
        self,
        run_id: Optional[str],
        outcomes: Dict[str, float],
        conditions: Optional[Dict[str, Any]] = None,
        source: str = "human",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Record real physical measurement for an existing pending run OR a new ad-hoc run."""
        with self._lock:
            if run_id:
                updated = self.store.record_result(run_id, outcomes, source=source, notes=notes or None)
                cond = updated["conditions"]
            else:
                if conditions is None:
                    raise ValueError("Either run_id or conditions must be provided.")
                cond, errs = self.domain.validate_record(conditions, coerce=True, strict_keys=False)
                if errs:
                    raise ValueError("; ".join(errs))
                run_id = self.store.add_run(
                    domain_id=self.domain.domain_id,
                    conditions=cond,
                    outcomes=outcomes,
                    status="completed",
                    source=source,
                    notes=notes or "Direct manual result entry",
                )
                updated = self.store.get_run(run_id)

            self.world_model.observe(cond, updated["outcomes"])
            self.store.log_audit(
                self.domain.domain_id,
                "human",
                "record_result",
                {"run_id": run_id, "outcomes": updated["outcomes"], "source": updated["source"]},
            )
            return {
                "run": updated,
                "n_obs": self.world_model.n_obs,
                "honesty": self.world_model.get_honesty_metrics(),
            }

    def compare(self, rec_a: Dict[str, Any], rec_b: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            pa = self.rehearse(rec_a, strict_keys=False)
            pb = self.rehearse(rec_b, strict_keys=False)
            delta = round(pa["primary"]["mean"] - pb["primary"]["mean"], 4)
            return {
                "domain_id": self.domain.domain_id,
                "condition_a": pa,
                "condition_b": pb,
                "primary_delta_a_minus_b": delta,
                "recommended": "A" if (
                    (delta >= 0 and self.domain.primary_objective.direction == "maximize")
                    or (delta <= 0 and self.domain.primary_objective.direction == "minimize")
                ) else "B",
            }

    def generate_markdown_report(self) -> str:
        with self._lock:
            runs = self.store.list_runs(self.domain.domain_id)
            honesty = self.world_model.get_honesty_metrics()
            lines = [
                f"# LabWorld v4 Experiment Notebook — {self.domain.name}",
                f"- **Domain ID**: `{self.domain.domain_id}` (v{self.domain.version})",
                f"- **Description**: {self.domain.description}",
                f"- **Objectives**: {', '.join(f'{o.name} ({o.direction}, {o.unit})' for o in self.domain.objectives)}",
                f"- **Total Runs**: {len(runs)} (Completed observations in World Model: {self.world_model.n_obs})",
                "",
                "## World Model Honesty & Calibration",
            ]
            for oname, om in honesty["objectives"].items():
                lines.append(
                    f"- **{oname}**: RMSE={om['rmse_raw']}, CI90 Coverage={om['ci90_coverage']}, "
                    f"Conformal z={om['conformal_z']}, Crystallized Mechanisms={om['mechanisms']}"
                )
            lines.extend(["", "## Experiment Runs", "| Step | Run ID | Status | Source | Conditions | Outcomes |", "|---:|---|---|---|---|---|"])
            for r in runs[-50:]:
                c_str = ", ".join(f"{k}={v}" for k, v in r["conditions"].items())
                o_str = ", ".join(f"{k}={v}" for k, v in r["outcomes"].items()) if r["outcomes"] else "*(pending)*"
                lines.append(f"| {r['step']} | `{r['run_id']}` | {r['status']} | `{r['source']}` | {c_str} | {o_str} |")
            return "\n".join(lines)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            runs = self.store.list_runs(self.domain.domain_id)
            domains = [
                {"domain_id": s.domain_id, "name": s.name, "dim": s.dim, "objectives": s.objective_names}
                for s in self.registry.list_domains()
            ]
            default_rec = self.domain.default_record()
            default_pred = self.rehearse(default_rec, strict_keys=False)
            return {
                "domain": self.domain.to_dict(),
                "available_domains": domains,
                "n_runs": len(runs),
                "n_obs": self.world_model.n_obs,
                "runs": runs[-80:],
                "pending_runs": [r for r in runs if r["status"] == "pending"],
                "honesty": self.world_model.get_honesty_metrics(),
                "default_rehearsal": default_pred,
                "audit_logs": self.store.list_audit_logs(self.domain.domain_id, limit=25),
            }
