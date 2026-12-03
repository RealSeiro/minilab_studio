"""DomainSpec v2 schemas with strict validation, constraints, safety limits, and JSON serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

VarKind = Literal["continuous", "integer", "categorical", "smiles"]
ExpectedDirection = Literal["positive", "negative", "optimum", "saturation", "unknown"]
ObjectiveDirection = Literal["maximize", "minimize", "target"]
ConstraintKind = Literal["linear_inequality", "forbidden_combo", "range_guard"]
SafetySeverity = Literal["warn", "block"]


@dataclass
class VariableSpecV2:
    """Universal experimental input variable definition."""

    name: str
    kind: str = "continuous"  # continuous | integer | categorical | smiles
    low: float = 0.0
    high: float = 1.0
    choices: List[str] = field(default_factory=list)
    unit: str = ""
    description: str = ""
    expected_direction: str = "unknown"
    default: Optional[Any] = None

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Variable name cannot be empty.")
        if self.kind not in ("continuous", "integer", "categorical", "smiles"):
            raise ValueError(f"Unsupported variable kind '{self.kind}' for '{self.name}'.")
        if self.kind in ("continuous", "integer"):
            if self.high <= self.low:
                raise ValueError(f"Variable '{self.name}' requires high > low (got {self.low}..{self.high}).")
        elif self.kind in ("categorical", "smiles"):
            # Choices may be empty initially for open SMILES domains until CSV import populates them
            self.choices = [str(c) for c in self.choices]

    def resolved_default(self) -> Any:
        if self.default is not None:
            return self.default
        if self.kind == "continuous":
            return round(0.5 * (self.low + self.high), 4)
        if self.kind == "integer":
            return int(round(0.5 * (self.low + self.high)))
        if self.choices:
            return self.choices[0]
        if self.kind == "smiles":
            return "CCO"
        return ""

    def coerce_value(self, raw_val: Any, allow_default: bool = True) -> Tuple[Any, Optional[str]]:
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            if allow_default:
                return self.resolved_default(), None
            return None, f"Missing required value for '{self.name}'."
        if self.kind == "continuous":
            try:
                v = float(raw_val)
            except (TypeError, ValueError):
                return None, f"Variable '{self.name}' expects a float, got {raw_val!r}."
            if not np.isfinite(v):
                return None, f"Variable '{self.name}' received non-finite value."
            return float(np.clip(v, self.low, self.high)), None
        if self.kind == "integer":
            try:
                v = int(round(float(raw_val)))
            except (TypeError, ValueError):
                return None, f"Variable '{self.name}' expects an integer, got {raw_val!r}."
            return int(np.clip(v, int(round(self.low)), int(round(self.high)))), None
        s = str(raw_val).strip()
        if self.kind == "categorical" and self.choices and s not in self.choices:
            # Case-insensitive match helper
            lower_map = {c.lower(): c for c in self.choices}
            if s.lower() in lower_map:
                return lower_map[s.lower()], None
            return None, f"Variable '{self.name}' value '{s}' not in allowed choices {self.choices}."
        return s, None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VariableSpecV2":
        return cls(
            name=str(data["name"]),
            kind=str(data.get("kind", "continuous")),
            low=float(data.get("low", 0.0)),
            high=float(data.get("high", 1.0)),
            choices=[str(c) for c in data.get("choices", [])],
            unit=str(data.get("unit", "")),
            description=str(data.get("description", "")),
            expected_direction=str(data.get("expected_direction", "unknown")),
            default=data.get("default"),
        )


@dataclass
class ObjectiveSpec:
    """Target metric definition supporting maximize, minimize, or target value."""

    name: str
    direction: str = "maximize"  # maximize | minimize | target
    target_value: Optional[float] = None
    unit: str = ""
    range_low: float = 0.0
    range_high: float = 100.0
    weight: float = 1.0

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Objective name cannot be empty.")
        if self.direction not in ("maximize", "minimize", "target"):
            raise ValueError(f"Unsupported objective direction '{self.direction}'.")
        if self.direction == "target" and self.target_value is None:
            self.target_value = 0.5 * (self.range_low + self.range_high)
        if self.range_high <= self.range_low:
            raise ValueError(f"Objective '{self.name}' requires range_high > range_low.")
        if self.weight < 0.0:
            raise ValueError(f"Objective '{self.name}' weight must be >= 0.")

    def normalize(self, val: float) -> float:
        span = max(self.range_high - self.range_low, 1e-12)
        return float((float(val) - self.range_low) / span)

    def denormalize(self, norm_val: float) -> float:
        span = max(self.range_high - self.range_low, 1e-12)
        return float(self.range_low + float(norm_val) * span)

    def desirability(self, val: float) -> float:
        """Map raw objective value into higher-is-better normalized desirability roughly in [0, 1]."""
        yn = self.normalize(val)
        if self.direction == "maximize":
            return yn
        if self.direction == "minimize":
            return 1.0 - yn
        # target
        t_norm = self.normalize(float(self.target_value if self.target_value is not None else 0.5 * (self.range_low + self.range_high)))
        return 1.0 - abs(yn - t_norm)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectiveSpec":
        return cls(
            name=str(data["name"]),
            direction=str(data.get("direction", "maximize")),
            target_value=float(data["target_value"]) if data.get("target_value") is not None else None,
            unit=str(data.get("unit", "")),
            range_low=float(data.get("range_low", 0.0)),
            range_high=float(data.get("range_high", 100.0)),
            weight=float(data.get("weight", 1.0)),
        )


@dataclass
class ConstraintSpec:
    """Domain constraint supporting linear inequalities, forbidden combos, and range guards."""

    name: str
    kind: str = "linear_inequality"  # linear_inequality | forbidden_combo | range_guard
    coefficients: Dict[str, float] = field(default_factory=dict)  # sum(coef * x) <= rhs
    rhs: float = 0.0
    forbidden: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def validate(self) -> None:
        if self.kind not in ("linear_inequality", "forbidden_combo", "range_guard"):
            raise ValueError(f"Unsupported constraint kind '{self.kind}'.")

    def is_satisfied(self, record: Dict[str, Any]) -> Tuple[bool, str]:
        if self.kind in ("linear_inequality", "range_guard"):
            total = 0.0
            for var_name, coef in self.coefficients.items():
                val = record.get(var_name)
                if val is None:
                    continue
                try:
                    total += float(coef) * float(val)
                except (TypeError, ValueError):
                    return True, ""
            if total > self.rhs + 1e-9:
                msg = self.description or f"Constraint '{self.name}' violated ({total:.3f} > {self.rhs:.3f})"
                return False, msg
            return True, ""

        if self.kind == "forbidden_combo" and self.forbidden:
            matched = all(str(record.get(k, "")).strip() == str(v).strip() for k, v in self.forbidden.items())
            if matched:
                msg = self.description or f"Forbidden combination '{self.name}': {self.forbidden}"
                return False, msg
        return True, ""

    def violation_margin(self, record: Dict[str, Any]) -> float:
        """Normalized positive violation margin (0.0 if satisfied)."""
        if self.kind in ("linear_inequality", "range_guard"):
            total = 0.0
            scale = 0.0
            for var_name, coef in self.coefficients.items():
                val = record.get(var_name)
                if val is None:
                    continue
                try:
                    fval = float(val)
                    total += float(coef) * fval
                    scale += abs(float(coef)) * max(abs(fval), 1.0)
                except (TypeError, ValueError):
                    return 0.0
            diff = total - self.rhs
            if diff <= 1e-9:
                return 0.0
            return float(min(1.0, diff / max(abs(self.rhs), scale, 1.0)))
        if self.kind == "forbidden_combo" and self.forbidden:
            matched = all(str(record.get(k, "")).strip() == str(v).strip() for k, v in self.forbidden.items())
            return 1.0 if matched else 0.0
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintSpec":
        return cls(
            name=str(data["name"]),
            kind=str(data.get("kind", "linear_inequality")),
            coefficients={str(k): float(v) for k, v in (data.get("coefficients") or {}).items()},
            rhs=float(data.get("rhs", 0.0)),
            forbidden=dict(data.get("forbidden") or {}),
            description=str(data.get("description", "")),
        )


@dataclass
class SafetyLimit:
    """Operational safety limit for a single experimental variable."""

    variable: str
    min_safe: Optional[float] = None
    max_safe: Optional[float] = None
    message: str = ""
    severity: str = "warn"  # warn | block

    def validate(self) -> None:
        if self.severity not in ("warn", "block"):
            raise ValueError(f"Invalid safety severity '{self.severity}'.")

    def check(self, record: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        val = record.get(self.variable)
        if val is None:
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        if self.min_safe is not None and fval < self.min_safe:
            msg = self.message or f"{self.variable}={fval} < min_safe {self.min_safe}"
            return (self.severity, msg)
        if self.max_safe is not None and fval > self.max_safe:
            msg = self.message or f"{self.variable}={fval} > max_safe {self.max_safe}"
            return (self.severity, msg)
        return None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SafetyLimit":
        return cls(
            variable=str(data["variable"]),
            min_safe=float(data["min_safe"]) if data.get("min_safe") is not None else None,
            max_safe=float(data["max_safe"]) if data.get("max_safe") is not None else None,
            message=str(data.get("message", "")),
            severity=str(data.get("severity", "warn")),
        )


@dataclass
class DomainSpecV2:
    """Universal JSON-serializable specification for any autonomous laboratory domain."""

    domain_id: str
    name: str
    description: str
    variables: List[VariableSpecV2]
    objectives: List[ObjectiveSpec]
    constraints: List[ConstraintSpec] = field(default_factory=list)
    safety_limits: List[SafetyLimit] = field(default_factory=list)
    version: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.domain_id or not self.domain_id.strip():
            raise ValueError("domain_id cannot be empty.")
        if not self.variables:
            raise ValueError("DomainSpecV2 must define at least one variable.")
        if not self.objectives:
            raise ValueError("DomainSpecV2 must define at least one objective.")
        seen_vars = set()
        for v in self.variables:
            v.validate()
            if v.name in seen_vars:
                raise ValueError(f"Duplicate variable name '{v.name}'.")
            seen_vars.add(v.name)
        seen_obj = set()
        for o in self.objectives:
            o.validate()
            if o.name in seen_obj:
                raise ValueError(f"Duplicate objective name '{o.name}'.")
            seen_obj.add(o.name)
        for c in self.constraints:
            c.validate()
        for s in self.safety_limits:
            s.validate()

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def variable_names(self) -> List[str]:
        return [v.name for v in self.variables]

    @property
    def objective_names(self) -> List[str]:
        return [o.name for o in self.objectives]

    @property
    def primary_objective(self) -> ObjectiveSpec:
        return self.objectives[0]

    def default_record(self) -> Dict[str, Any]:
        return {v.name: v.resolved_default() for v in self.variables}

    def validate_record(
        self, record: Dict[str, Any], coerce: bool = True, strict_keys: bool = False
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Validate and safely coerce a condition dict against this domain.

        Prevents stale-domain or NoneType crashes by checking types and filling missing
        fields when coerce=True, or returning clean validation errors when strict_keys=True.
        """
        if not isinstance(record, dict):
            return {}, ["Condition record must be a JSON object."]
        errors: List[str] = []
        if strict_keys:
            unknown = [k for k in record.keys() if k not in self.variable_names]
            if unknown and not any(k in self.variable_names for k in record.keys()):
                errors.append(
                    f"Record keys {list(record.keys())} do not match domain '{self.domain_id}' variables {self.variable_names}."
                )
        cleaned: Dict[str, Any] = {}
        for v in self.variables:
            raw_val = record.get(v.name)
            if raw_val is None and strict_keys and v.name not in record:
                errors.append(f"Missing variable '{v.name}' for domain '{self.domain_id}'.")
                continue
            val, err = v.coerce_value(raw_val, allow_default=coerce and not strict_keys)
            if err:
                errors.append(err)
            else:
                cleaned[v.name] = val
        return cleaned, errors

    def check_constraints(self, record: Dict[str, Any]) -> Tuple[bool, List[str], float]:
        """Return (all_satisfied, violated_messages, combined_margin)."""
        violated: List[str] = []
        margins: List[float] = []
        for c in self.constraints:
            ok, msg = c.is_satisfied(record)
            if not ok:
                violated.append(msg)
            margins.append(c.violation_margin(record))
        max_margin = float(max(margins)) if margins else 0.0
        return len(violated) == 0, violated, max_margin

    def check_safety(self, record: Dict[str, Any]) -> Tuple[bool, List[str], List[str]]:
        """Return (is_safe_to_run, warnings, blocking_errors)."""
        warns: List[str] = []
        blocks: List[str] = []
        for s in self.safety_limits:
            res = s.check(record)
            if res is not None:
                sev, msg = res
                if sev == "block":
                    blocks.append(msg)
                else:
                    warns.append(msg)
        return len(blocks) == 0, warns, blocks

    def sample_random(
        self, n: int, rng: Optional[np.random.Generator] = None, respect_constraints: bool = True
    ) -> List[Dict[str, Any]]:
        """Sample valid random candidate conditions across mixed variable types."""
        gen = rng if rng is not None else np.random.default_rng(42)
        out: List[Dict[str, Any]] = []
        attempts = 0
        max_attempts = max(n * 12, 40)
        while len(out) < n and attempts < max_attempts:
            attempts += 1
            rec: Dict[str, Any] = {}
            for v in self.variables:
                if v.kind == "continuous":
                    rec[v.name] = round(float(gen.uniform(v.low, v.high)), 4)
                elif v.kind == "integer":
                    rec[v.name] = int(gen.integers(int(round(v.low)), int(round(v.high)) + 1))
                else:
                    if v.choices:
                        rec[v.name] = str(gen.choice(v.choices))
                    else:
                        rec[v.name] = str(v.resolved_default())
            if respect_constraints and self.constraints:
                ok, _, _ = self.check_constraints(rec)
                if not ok:
                    continue
            out.append(rec)
        # Fill remaining if constraints are very tight
        while len(out) < n:
            rec = self.default_record()
            out.append(rec)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "variables": [v.to_dict() for v in self.variables],
            "objectives": [o.to_dict() for o in self.objectives],
            "constraints": [c.to_dict() for c in self.constraints],
            "safety_limits": [s.to_dict() for s in self.safety_limits],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DomainSpecV2":
        return cls(
            domain_id=str(data["domain_id"]),
            name=str(data.get("name", data["domain_id"])),
            version=int(data.get("version", 1)),
            description=str(data.get("description", "")),
            variables=[VariableSpecV2.from_dict(v) for v in data.get("variables", [])],
            objectives=[ObjectiveSpec.from_dict(o) for o in data.get("objectives", [])],
            constraints=[ConstraintSpec.from_dict(c) for c in data.get("constraints", [])],
            safety_limits=[SafetyLimit.from_dict(s) for s in data.get("safety_limits", [])],
            metadata=dict(data.get("metadata") or {}),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw_json: str) -> "DomainSpecV2":
        return cls.from_dict(json.loads(raw_json))
