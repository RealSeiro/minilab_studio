"""Leak-Free Held-Out Real-Dataset Sequential Regret Evaluator with Nearest-Neighbor Pool Matching & Local Refinement."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import numpy as np

from labworld.domain.spec import DomainSpecV2
from labworld.world_model.acquisition import MultiObjectiveAcquisition
from labworld.world_model.core import LabWorldV4
from labworld.world_model.encoder import MixedInputEncoder
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3


def _scalar_desirability(domain: DomainSpecV2, targets: Dict[str, float]) -> float:
    tot_w = max(sum(o.weight for o in domain.objectives), 1e-8)
    return float(
        sum(o.weight * o.desirability(float(targets[o.name])) for o in domain.objectives) / tot_w
    )


def nearest_pool_position(
    encoder: MixedInputEncoder,
    avail_flat: np.ndarray,
    target_cond: Dict[str, Any],
) -> int:
    """Find the closest experiment in the available pool in normalized mixed feature space."""
    q_flat = encoder.to_flat_numeric([target_cond])[0]
    dists = np.linalg.norm(avail_flat - q_flat[None, :], axis=1)
    return int(np.argmin(dists))


def evaluate_heldout_sequential(
    domain: DomainSpecV2,
    records: List[Dict[str, Any]],
    targets: List[Dict[str, float]],
    n_init: int = 5,
    budget: int = 20,
    seeds: int = 5,
    pfn: Optional[PretrainedLabPFNv3] = None,
    custom_policy_fn: Optional[Callable[[DomainSpecV2, List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]] = None,
    candidate_generator_fn: Optional[Callable[[DomainSpecV2, List[Dict[str, Any]], List[Dict[str, Any]], int], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Evaluate Random, LabWorld v4 Planner, Brain Policy, and Hybrid (Brain Trust-Region -> LabWorld v4 Refine)."""
    pfn_m = pfn or PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=180)
    acq = MultiObjectiveAcquisition()
    enc = MixedInputEncoder(domain)
    all_flat = enc.to_flat_numeric(records)

    all_des = np.array([_scalar_desirability(domain, t) for t in targets], dtype=float)
    oracle_best = float(np.max(all_des))
    top1_thresh = float(np.percentile(all_des, 99.0))

    methods = ["Random", "LabWorld_v4_Planner"]
    if custom_policy_fn is not None:
        methods.append("Brain_Policy")
    if candidate_generator_fn is not None:
        methods.append("Hybrid_Brain_WM")

    results: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        final_regrets: List[float] = []
        steps_to_top1: List[int] = []
        for s in range(seeds):
            rng = np.random.default_rng(100 + s)
            perm = rng.permutation(len(records))
            init_idx = list(perm[:n_init])
            pool_idx = list(perm[n_init : min(len(records), n_init + 300)])

            wm = LabWorldV4(domain, pfn=pfn_m)
            history = []
            best_so_far = -1e9
            reached_step = budget

            for step_i, idx in enumerate(init_idx, start=1):
                wm.observe(records[idx], targets[idx])
                d = float(all_des[idx])
                best_so_far = max(best_so_far, d)
                history.append({"step": step_i, "conditions": records[idx], "outcomes": targets[idx]})

            avail = list(pool_idx)
            for t in range(1, budget + 1):
                if not avail:
                    break
                cand_recs = [records[idx] for idx in avail]
                avail_flat = all_flat[avail]

                if method == "Random":
                    chosen_idx = avail.pop(int(rng.integers(0, len(avail))))
                elif method == "LabWorld_v4_Planner":
                    props = acq.propose(wm, n=1, strategy="balanced", candidate_pool=cand_recs, seed=42 + s + t)
                    chosen_pos = nearest_pool_position(enc, avail_flat, props[0]["conditions"])
                    chosen_idx = avail.pop(chosen_pos)
                elif method == "Hybrid_Brain_WM":
                    assert candidate_generator_fn is not None
                    llm_seeds = candidate_generator_fn(domain, history, cand_recs, 8)
                    props = acq.refine_around_seeds(
                        wm, seeds=llm_seeds, n_out=1, candidate_pool=cand_recs, seed=42 + s + t
                    )
                    chosen_pos = nearest_pool_position(enc, avail_flat, props[0]["conditions"])
                    chosen_idx = avail.pop(chosen_pos)
                else:
                    assert custom_policy_fn is not None
                    chosen_cond = custom_policy_fn(domain, history, cand_recs)
                    chosen_pos = nearest_pool_position(enc, avail_flat, chosen_cond)
                    chosen_idx = avail.pop(chosen_pos)

                wm.observe(records[chosen_idx], targets[chosen_idx])
                history.append({"step": n_init + t, "conditions": records[chosen_idx], "outcomes": targets[chosen_idx]})
                d = float(all_des[chosen_idx])
                best_so_far = max(best_so_far, d)
                if d >= top1_thresh and reached_step == budget:
                    reached_step = t

            final_regrets.append(max(0.0, oracle_best - best_so_far))
            steps_to_top1.append(reached_step)

        arr = np.asarray(final_regrets, dtype=float)
        results[method] = {
            "mean_simple_regret": round(float(np.mean(arr)), 4),
            "ci95_regret": round(float(1.96 * np.std(arr) / np.sqrt(max(len(arr), 1))), 4),
            "mean_steps_to_top1pct": round(float(np.mean(steps_to_top1)), 2),
        }

    return {"domain_id": domain.domain_id, "n_init": n_init, "budget": budget, "seeds": seeds, "results": results}
