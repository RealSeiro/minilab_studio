"""On-Policy Top-Rated Calibration between DAPO segments using procedural ground truth."""

from __future__ import annotations

from typing import Any, Callable, Dict, List
from labworld.world_model.core import LabWorldV4


def run_on_policy_calibration(
    world_model: LabWorldV4,
    gt_oracle: Callable[[Dict[str, Any], bool], Dict[str, float]],
    top_candidates: List[Dict[str, Any]],
    top_k: int = 2,
) -> Dict[str, Any]:
    """Evaluate top-rated policy proposals on the free procedural oracle and observe into World Model."""
    n_before = world_model.n_obs
    observed = 0
    for rec in top_candidates[:top_k]:
        outcomes = gt_oracle(rec, True)
        world_model.observe(rec, outcomes)
        observed += 1
    return {
        "n_before": n_before,
        "n_after": world_model.n_obs,
        "calibrated_count": observed,
        "honesty": world_model.get_honesty_metrics(),
    }
