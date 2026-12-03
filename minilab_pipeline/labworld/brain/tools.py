"""10-Tool Schema definitions & strict JSON-Schema argument validation for the Research Copilot."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_domain",
            "description": "Create a new experimental domain from a natural language description or DomainSpecV2 JSON.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description_or_spec": {"type": ["string", "object"]},
                    "domain_id_hint": {"type": "string"},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["description_or_spec"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "import_data",
            "description": "Preview CSV mapping or import experimental observations from CSV text or path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_text_or_path": {"type": "string"},
                    "mapping": {"type": "object"},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["csv_text_or_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_state",
            "description": "Summarize active domain, run count, pending runs, world-model calibration, and recent best outcomes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rehearse",
            "description": "Run fast virtual rehearsal on the World Model for given experimental conditions and get mean +- CI90 and verdict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "conditions": {"type": "object"},
                },
                "required": ["conditions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_experiments",
            "description": "Generate N next candidate experimental conditions using the RL Brain + World Model acquisition.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 1, "maximum": 10},
                    "strategy": {"type": "string", "enum": ["balanced", "exploit", "explore", "ei"]},
                    "constraints_note": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain",
            "description": "Explain variable attributions, crystallized mechanistic rules, and prior-vs-data gate for conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "conditions": {"type": "object"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_experiment",
            "description": "Prepare a physical or robotic experiment execution request (always gated by human approval).",
            "parameters": {
                "type": "object",
                "properties": {
                    "conditions": {"type": "object"},
                    "backend": {"type": "string", "enum": ["human", "pylabrobot", "sila2", "matterix"]},
                    "use_sim_oracle": {"type": "boolean"},
                },
                "required": ["conditions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_result",
            "description": "Record real measured laboratory outcome(s) for a pending run_id or explicit conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "outcomes": {"type": "object"},
                    "conditions": {"type": "object"},
                    "notes": {"type": "string"},
                },
                "required": ["outcomes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": "Compare two experimental condition sets side-by-side via virtual rehearsal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "condition_a": {"type": "object"},
                    "condition_b": {"type": "object"},
                },
                "required": ["condition_a", "condition_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report",
            "description": "Generate a Markdown lab notebook report summarizing runs, calibration, and honesty metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_SCHEMA_MAP: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SCHEMAS
}


def validate_tool_args(tool_name: str, args: Any) -> Tuple[bool, str]:
    """Validate tool name and arguments against JSON Schema subset."""
    if tool_name not in _SCHEMA_MAP:
        return False, f"Unknown tool '{tool_name}'. Allowed: {list(_SCHEMA_MAP.keys())}"
    if not isinstance(args, dict):
        return False, f"Tool '{tool_name}' arguments must be a JSON object."

    schema = _SCHEMA_MAP[tool_name]
    required = schema.get("required", [])
    props = schema.get("properties", {})

    for req_k in required:
        if req_k not in args or args[req_k] is None:
            return False, f"Tool '{tool_name}' missing required argument '{req_k}'."

    for k, v in args.items():
        if k not in props:
            continue
        p = props[k]
        expected_type = p.get("type")
        if expected_type == "integer":
            if not isinstance(v, int) or isinstance(v, bool):
                return False, f"Argument '{k}' must be an integer."
            if "minimum" in p and v < p["minimum"]:
                return False, f"Argument '{k}' must be >= {p['minimum']}."
            if "maximum" in p and v > p["maximum"]:
                return False, f"Argument '{k}' must be <= {p['maximum']}."
        elif expected_type == "string":
            if not isinstance(v, str):
                return False, f"Argument '{k}' must be a string."
            if "enum" in p and v not in p["enum"]:
                return False, f"Argument '{k}'='{v}' must be one of {p['enum']}."
        elif expected_type == "object" and not isinstance(v, dict):
            return False, f"Argument '{k}' must be an object."
        elif expected_type == "boolean" and not isinstance(v, bool):
            return False, f"Argument '{k}' must be a boolean."

    if tool_name == "record_result" and not args.get("outcomes"):
        return False, "record_result requires non-empty 'outcomes' dict."
    return True, ""
