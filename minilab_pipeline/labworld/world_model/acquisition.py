"""Multi-objective constraint-aware diverse batch acquisition for LabWorldV4."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from labworld.domain.spec import ConstraintSpec, DomainSpecV2
from .core import LabWorldV4


class MultiObjectiveAcquisition:
    """Proposes diverse, constraint-satisfying candidate experiments using LabWorldV4."""

    @staticmethod
    def _scalarize(
        domain: DomainSpecV2,
        per_obj: Dict[str, Dict[str, np.ndarray]],
        strategy: str,
        world_model: LabWorldV4,
    ) -> np.ndarray:
        n_cand = len(next(iter(per_obj.values()))["mean_norm"])
        total_score = np.zeros(n_cand, dtype=float)
        total_w = max(sum(o.weight for o in domain.objectives), 1e-8)

        for obj in domain.objectives:
            w = obj.weight / total_w
            res = per_obj[obj.name]
            m_norm = res["mean_norm"]
            s_norm = res["std_norm"]
            dis = res["disagreement"]

            if obj.direction == "maximize":
                des = m_norm
            elif obj.direction == "minimize":
                des = 1.0 - m_norm
            else:
                t_val = obj.target_value if obj.target_value is not None else 0.5 * (obj.range_low + obj.range_high)
                t_norm = obj.normalize(t_val)
                des = 1.0 - np.abs(m_norm - t_norm)

            if strategy == "exploit":
                # LCB conservative exploitation
                score_o = des - 0.35 * s_norm
            elif strategy == "explore":
                score_o = 1.6 * s_norm + 0.8 * dis + 0.25 * des
            elif strategy == "ei":
                surr = world_model.surrogates[obj.name]
                if surr.memory.n_obs > 0:
                    y_arr = surr.memory.get_arrays()[1]
                    if obj.direction == "maximize":
                        best = float(np.max(y_arr))
                        imp = np.maximum(m_norm - best, 0.0)
                    elif obj.direction == "minimize":
                        best = float(np.min(y_arr))
                        imp = np.maximum(best - m_norm, 0.0)
                    else:
                        imp = np.maximum(des - 0.5, 0.0)
                    score_o = imp + 0.65 * s_norm
                else:
                    score_o = des + 0.8 * s_norm
            else:  # balanced (UCB + information balance)
                score_o = des + 0.85 * s_norm + 0.35 * dis

            total_score += w * score_o
        return total_score

    def propose(
        self,
        world_model: LabWorldV4,
        n: int = 3,
        strategy: str = "balanced",
        n_pool: int = 180,
        extra_constraints: Optional[List[ConstraintSpec]] = None,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        domain = world_model.domain
        rng = np.random.default_rng(seed + world_model.n_obs)

        if candidate_pool is not None and len(candidate_pool) > 0:
            cands = list(candidate_pool)
        else:
            cands = domain.sample_random(n_pool, rng=rng, respect_constraints=True)

        batch = world_model.predict_batch(cands)
        cands = batch["records"]
        X_flat = batch["X_flat"]
        per_obj = batch["per_objective"]
        c_probs = batch["constraint_violation_prob"]

        # Extra ad-hoc constraints from copilot prompt
        extra_pen = np.zeros(len(cands), dtype=float)
        if extra_constraints:
            for i, rec in enumerate(cands):
                for c in extra_constraints:
                    ok, _ = c.is_satisfied(rec)
                    if not ok:
                        extra_pen[i] += 2.0

        raw_scores = self._scalarize(domain, per_obj, strategy, world_model)
        penalized_scores = raw_scores - 2.5 * c_probs - extra_pen

        # Novelty penalty relative to already observed points so we don't repeat exact runs
        primary_surr = world_model.surrogates[domain.primary_objective.name]
        X_obs_flat, _, _ = primary_surr.memory.get_arrays()
        if len(X_obs_flat) > 0:
            d_obs = np.linalg.norm(X_flat[:, None, :] - X_obs_flat[None, :, :], axis=-1)
            min_obs_dist = np.min(d_obs, axis=1)
            rep_penalty = np.where(min_obs_dist < 0.04, 1.5, 0.0)
            penalized_scores = penalized_scores - rep_penalty

        # Greedy diverse batch selection
        chosen_idx: List[int] = []
        avail = np.ones(len(cands), dtype=bool)
        for _ in range(min(n, len(cands))):
            if chosen_idx:
                d_sel = np.linalg.norm(X_flat[:, None, :] - X_flat[chosen_idx][None, :, :], axis=-1)
                div_bonus = 0.25 * np.min(d_sel, axis=1)
            else:
                div_bonus = np.zeros(len(cands), dtype=float)

            cur = np.where(avail, penalized_scores + div_bonus, -1e9)
            best_i = int(np.argmax(cur))
            avail[best_i] = False
            chosen_idx.append(best_i)

        proposals: List[Dict[str, Any]] = []
        p_name = domain.primary_objective.name
        p_res = per_obj[p_name]
        for rank, idx in enumerate(chosen_idx, start=1):
            pred_summary = {}
            for oname, odict in per_obj.items():
                pred_summary[oname] = {
                    "mean": round(float(odict["mean_raw"][idx]), 4),
                    "std": round(float(odict["std_raw"][idx]), 4),
                    "ci90": [
                        round(float(odict["mean_raw"][idx] - odict["ci_half_raw"][idx]), 4),
                        round(float(odict["mean_raw"][idx] + odict["ci_half_raw"][idx]), 4),
                    ],
                }
            proposals.append(
                {
                    "rank": rank,
                    "conditions": cands[idx],
                    "acquisition_score": round(float(penalized_scores[idx]), 4),
                    "strategy": strategy,
                    "predicted_primary_mean": round(float(p_res["mean_raw"][idx]), 4),
                    "predicted_primary_ci90": pred_summary[p_name]["ci90"],
                    "predictions": pred_summary,
                    "constraint_violation_prob": round(float(c_probs[idx]), 4),
                }
            )
        return proposals

    def refine_around_seeds(
        self,
        world_model: LabWorldV4,
        seeds: List[Dict[str, Any]],
        n_out: int = 3,
        n_local_per_seed: int = 12,
        radius_frac: float = 0.12,
        strategy: str = "balanced",
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """Local Trust-Region Refinement: let LLM choose macro regions/categories and WorldModel refine continuous coords."""
        if not seeds:
            return self.propose(world_model, n=n_out, strategy=strategy, candidate_pool=candidate_pool, seed=seed)

        domain = world_model.domain
        rng = np.random.default_rng(seed + world_model.n_obs)

        if candidate_pool is not None and len(candidate_pool) > 0:
            # Select top-K nearest pool neighbors around each LLM seed, then re-rank with World Model
            seed_flat = world_model.encoder.to_flat_numeric(seeds)
            pool_flat = world_model.encoder.to_flat_numeric(candidate_pool)
            dists = np.linalg.norm(pool_flat[:, None, :] - seed_flat[None, :, :], axis=-1)
            min_d = np.min(dists, axis=1)
            k_keep = min(len(candidate_pool), max(n_out * 6, len(seeds) * n_local_per_seed))
            keep_idx = np.argsort(min_d)[:k_keep]
            local_pool = [candidate_pool[int(i)] for i in keep_idx]
            return self.propose(world_model, n=n_out, strategy=strategy, candidate_pool=local_pool, seed=seed)

        # Continuous local perturbations around each LLM seed
        expanded: List[Dict[str, Any]] = []
        for s_rec in seeds:
            clean_s, errs = domain.validate_record(s_rec, coerce=True, strict_keys=False)
            if not errs:
                expanded.append(clean_s)
            for _ in range(n_local_per_seed):
                pert = dict(clean_s)
                for v in domain.variables:
                    if v.kind == "continuous":
                        span = v.high - v.low
                        delta = float(rng.normal(0.0, radius_frac * span))
                        pert[v.name] = round(float(np.clip(float(pert[v.name]) + delta, v.low, v.high)), 4)
                    elif v.kind == "integer":
                        step = int(rng.choice([-1, 0, 1]))
                        pert[v.name] = int(np.clip(int(pert[v.name]) + step, int(round(v.low)), int(round(v.high))))
                ok_c, _, _ = domain.check_constraints(pert)
                if ok_c:
                    expanded.append(pert)

        return self.propose(world_model, n=n_out, strategy=strategy, candidate_pool=expanded, seed=seed)
