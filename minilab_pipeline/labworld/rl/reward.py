"""Stage A Verifiable Multi-Turn Discounted Returns + Information Gain + Stage B LM2LM RWM Rewards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from labworld.domain.spec import DomainSpecV2
from labworld.world_model.core import LabWorldV4
from .prompt_schema import parse_proposal_response


def overlong_penalty(text: str, soft_limit: int = 900, hard_limit: int = 1600) -> float:
    """Smooth DAPO overlong reward shaping preventing truncated <proposal> blocks."""
    n = len(text or "")
    if n <= soft_limit:
        return 0.0
    if n >= hard_limit:
        return 0.6
    return float(0.6 * (n - soft_limit) / max(hard_limit - soft_limit, 1))


def is_informative_group(rewards: List[float], valid_flags: List[bool], min_std: float = 0.02) -> bool:
    """DAPO Dynamic Sampling criterion: skip zero-variance or all-invalid groups."""
    if not any(valid_flags):
        return False
    return float(np.std(np.asarray(rewards, dtype=float))) >= min_std


def compute_discounted_turn_returns(
    immediate_rewards: List[float],
    terminal_bonus: float = 0.0,
    gamma: float = 0.85,
) -> List[float]:
    """Propagate terminal episode breakthrough back to early exploratory turns: R_t = r_t + gamma * R_{t+1}."""
    if not immediate_rewards:
        return []
    out = [0.0] * len(immediate_rewards)
    running = float(terminal_bonus)
    for t in range(len(immediate_rewards) - 1, -1, -1):
        running = float(immediate_rewards[t]) + gamma * running
        out[t] = running
    return out


@dataclass
class GroupRewardResult:
    rewards: List[float]
    advantages: List[float]
    valid_flags: List[bool]
    parsed_batches: List[List[Dict[str, Any]]]
    lcb_scores: List[float]
    gt_scores: List[float]
    diversity_bonuses: List[float]
    informative_group: bool = True


def _scalar_desirability(domain: DomainSpecV2, values: Dict[str, float]) -> float:
    total_w = max(sum(o.weight for o in domain.objectives), 1e-8)
    return float(
        sum(o.weight * o.desirability(values.get(o.name, 0.5 * (o.range_low + o.range_high))) for o in domain.objectives)
        / total_w
    )


class VerifiableMultiTurnRewardEngine:
    """Stage A Verifiable Procedural Reward with Epistemic Information Gain + Zero Surrogate Hacking."""

    def __init__(
        self,
        diversity_lambda: float = 0.20,
        info_gain_weight: float = 0.30,
        invalid_penalty: float = -1.5,
        repeat_dist: float = 0.04,
    ) -> None:
        self.diversity_lambda = diversity_lambda
        self.info_gain_weight = info_gain_weight
        self.invalid_penalty = invalid_penalty
        self.repeat_dist = repeat_dist

    @staticmethod
    def _norm_vec(domain: DomainSpecV2, rec: Dict[str, Any]) -> np.ndarray:
        vals = []
        for v in domain.variables:
            if v.kind in ("continuous", "integer"):
                span = max(v.high - v.low, 1e-12)
                vals.append((float(rec.get(v.name, v.resolved_default())) - v.low) / span)
            elif v.choices:
                s = str(rec.get(v.name, ""))
                vals.append(v.choices.index(s) / max(len(v.choices) - 1, 1) if s in v.choices else 0.0)
            else:
                vals.append(0.0)
        return np.array(vals, dtype=float)

    def score_group(
        self,
        responses: List[str],
        domain: DomainSpecV2,
        gt_oracle: Callable[[Dict[str, Any], bool], Dict[str, float]],
        observed_records: List[Dict[str, Any]],
        best_so_far_desirability: float,
        optimum_desirability: float = 1.0,
        world_model: Optional[LabWorldV4] = None,
        explore_weight_decay: float = 1.0,
    ) -> GroupRewardResult:
        """Score G proposals combining verifiable improvement + epistemic info gain (so early exploration is rewarded!)."""
        g_size = len(responses)
        parsed_batches: List[List[Dict[str, Any]]] = []
        valid_flags: List[bool] = []
        base_rewards = np.zeros(g_size, dtype=float)
        gt_scores = np.zeros(g_size, dtype=float)
        batch_vecs: List[Optional[np.ndarray]] = []

        obs_vecs = np.vstack([self._norm_vec(domain, r) for r in observed_records]) if observed_records else np.zeros((0, domain.dim))
        gap = max(optimum_desirability - best_so_far_desirability, 0.08)

        for i, resp in enumerate(responses):
            cands = parse_proposal_response(resp, domain)
            parsed_batches.append(cands)
            if not cands:
                valid_flags.append(False)
                base_rewards[i] = self.invalid_penalty
                batch_vecs.append(None)
                continue

            valid_flags.append(True)
            cand_vecs = np.vstack([self._norm_vec(domain, c) for c in cands])
            batch_vecs.append(np.mean(cand_vecs, axis=0))

            # Epistemic Information Gain bonus (early turns get rewarded for probing uncertain valid regions!)
            info_bonus = 0.0
            if world_model is not None:
                pb = world_model.predict_batch(cands)
                p_obj = pb["per_objective"][domain.primary_objective.name]
                # Normalized epistemic std + world disagreement on feasible points
                feas = 1.0 - pb["constraint_violation_prob"]
                info_sig = float(np.mean((p_obj["std_norm"] + 0.5 * p_obj["disagreement"]) * feas))
                info_bonus = self.info_gain_weight * explore_weight_decay * min(info_sig * 2.5, 0.6)
            elif len(obs_vecs) > 0:
                # Distance-based space-filling proxy if no world_model passed
                min_dists = [float(np.min(np.linalg.norm(obs_vecs - cv[None, :], axis=1))) for cv in cand_vecs]
                info_bonus = self.info_gain_weight * explore_weight_decay * min(float(np.mean(min_dists)), 0.45)

            cand_des = []
            con_pen = 0.0
            rep_pen = 0.0
            for j, rec in enumerate(cands):
                ok_c, _, margin = domain.check_constraints(rec)
                if not ok_c:
                    con_pen += 0.6 + margin
                out = gt_oracle(rec, False)
                cand_des.append(_scalar_desirability(domain, out))
                if len(obs_vecs) > 0:
                    d_min = float(np.min(np.linalg.norm(obs_vecs - cand_vecs[j][None, :], axis=1)))
                    if d_min < self.repeat_dist:
                        rep_pen += 0.30

            best_batch_des = float(np.max(cand_des))
            mean_batch_des = float(np.mean(cand_des))
            improvement = max(0.0, (best_batch_des - best_so_far_desirability) / gap)

            intra_div = 0.0
            if len(cands) >= 2:
                pair_d = [
                    float(np.linalg.norm(cand_vecs[a] - cand_vecs[b]))
                    for a in range(len(cands))
                    for b in range(a + 1, len(cands))
                ]
                intra_div = min(0.25, 0.15 * float(np.mean(pair_d)))

            ol_pen = overlong_penalty(resp)
            gt_scores[i] = best_batch_des
            base_rewards[i] = float(
                np.clip(improvement, 0.0, 1.5)
                + 0.35 * mean_batch_des
                + info_bonus
                + intra_div
                - con_pen
                - rep_pen
                - ol_pen
            )

        div_bonuses = np.zeros(g_size, dtype=float)
        valid_idx = [i for i, ok in enumerate(valid_flags) if ok and batch_vecs[i] is not None]
        if len(valid_idx) >= 2:
            sigma_g = float(np.std(base_rewards[valid_idx]))
            raw_d = [
                float(np.mean([np.linalg.norm(batch_vecs[i] - batch_vecs[j]) for j in valid_idx if j != i]))
                for i in valid_idx
            ]
            max_d = max(max(raw_d), 1e-6)
            for pos, i in enumerate(valid_idx):
                div_bonuses[i] = self.diversity_lambda * sigma_g * (raw_d[pos] / max_d)

        total_r = (base_rewards + div_bonuses).tolist()
        mean_r = float(np.mean(total_r))
        advs = [float(r - mean_r) for r in total_r]
        return GroupRewardResult(
            rewards=total_r,
            advantages=advs,
            valid_flags=valid_flags,
            parsed_batches=parsed_batches,
            lcb_scores=[0.0] * g_size,
            gt_scores=gt_scores.tolist(),
            diversity_bonuses=div_bonuses.tolist(),
            informative_group=is_informative_group(total_r, valid_flags),
        )


class UniversalRWMRewardEngine:
    """Stage B Lab-Specific LM2LM RWM Reward (LabWorldV4 LCB + Diversity + Optional GT Mix)."""

    def __init__(
        self,
        beta_lcb: float = 0.85,
        diversity_lambda: float = 0.25,
        repeat_margin: float = 0.04,
        invalid_penalty: float = -1.5,
        gt_mix_ratio: float = 0.20,
    ) -> None:
        self.beta_lcb = beta_lcb
        self.diversity_lambda = diversity_lambda
        self.repeat_margin = repeat_margin
        self.invalid_penalty = invalid_penalty
        self.gt_mix_ratio = float(np.clip(gt_mix_ratio, 0.0, 1.0))

    def score_group(
        self,
        responses: List[str],
        domain: DomainSpecV2,
        world_model: LabWorldV4,
        ref_desirability: float = 0.5,
        tau_scale: float = 0.12,
        gt_oracle: Optional[Callable[[Dict[str, Any], bool], Dict[str, float]]] = None,
    ) -> GroupRewardResult:
        g_size = len(responses)
        parsed_batches: List[List[Dict[str, Any]]] = []
        valid_flags: List[bool] = []
        base_rewards = np.zeros(g_size, dtype=float)
        lcb_scores = np.zeros(g_size, dtype=float)
        gt_scores = np.zeros(g_size, dtype=float)
        batch_vecs: List[Optional[np.ndarray]] = []

        primary_surr = world_model.surrogates[domain.primary_objective.name]
        X_obs_flat, _, _ = primary_surr.memory.get_arrays()

        for i, resp in enumerate(responses):
            cands = parse_proposal_response(resp, domain)
            parsed_batches.append(cands)
            if not cands:
                valid_flags.append(False)
                base_rewards[i] = self.invalid_penalty
                batch_vecs.append(None)
                continue

            valid_flags.append(True)
            batch_pred = world_model.predict_batch(cands)
            X_flat = batch_pred["X_flat"]
            per_obj = batch_pred["per_objective"]
            c_probs = batch_pred["constraint_violation_prob"]
            batch_vecs.append(np.mean(X_flat, axis=0))

            cand_lcb_vals = []
            cand_gt_vals = []
            rep_pen = 0.0
            for j, rec in enumerate(cands):
                lcb_d = 0.0
                total_w = max(sum(o.weight for o in domain.objectives), 1e-8)
                for o in domain.objectives:
                    od = per_obj[o.name]
                    m_raw = float(od["mean_raw"][j])
                    s_raw = float(od["std_raw"][j])
                    lcb_raw = m_raw - self.beta_lcb * s_raw if o.direction == "maximize" else m_raw + self.beta_lcb * s_raw
                    lcb_d += (o.weight / total_w) * o.desirability(lcb_raw)
                cand_lcb_vals.append(lcb_d - 1.5 * float(c_probs[j]))

                if gt_oracle is not None:
                    gt_out = gt_oracle(rec, False)
                    cand_gt_vals.append(_scalar_desirability(domain, gt_out) - 1.5 * float(c_probs[j]))

                if len(X_obs_flat) > 0:
                    d_min = float(np.min(np.linalg.norm(X_obs_flat - X_flat[j][None, :], axis=1)))
                    if d_min < self.repeat_margin:
                        rep_pen += 0.35

            intra_div = 0.0
            if len(cands) >= 2:
                dists = [float(np.linalg.norm(X_flat[a] - X_flat[b_idx])) for a in range(len(cands)) for b_idx in range(a + 1, len(cands))]
                intra_div = min(0.25, 0.15 * float(np.mean(dists)))

            wm_lcb = (float(np.max(cand_lcb_vals)) - ref_desirability) / max(tau_scale, 1e-4)
            lcb_scores[i] = wm_lcb
            if gt_oracle is not None and cand_gt_vals:
                gt_norm = (float(np.max(cand_gt_vals)) - ref_desirability) / max(tau_scale, 1e-4)
                gt_scores[i] = gt_norm
                mixed = (1.0 - self.gt_mix_ratio) * wm_lcb + self.gt_mix_ratio * gt_norm
            else:
                mixed = wm_lcb
            base_rewards[i] = float(np.tanh(mixed / 2.5) + intra_div - rep_pen - overlong_penalty(resp))

        div_bonuses = np.zeros(g_size, dtype=float)
        valid_indices = [i for i, ok in enumerate(valid_flags) if ok and batch_vecs[i] is not None]
        if len(valid_indices) >= 2:
            sigma_g = float(np.std(base_rewards[valid_indices]))
            raw_dists = [
                float(np.mean([np.linalg.norm(batch_vecs[i] - batch_vecs[j]) for j in valid_indices if j != i]))
                for i in valid_indices
            ]
            max_d = max(max(raw_dists), 1e-6)
            for pos, i in enumerate(valid_indices):
                div_bonuses[i] = self.diversity_lambda * sigma_g * (raw_dists[pos] / max_d)

        total_rewards = (base_rewards + div_bonuses).tolist()
        mean_r = float(np.mean(total_rewards))
        advantages = [float(r - mean_r) for r in total_rewards]
        return GroupRewardResult(
            rewards=total_rewards,
            advantages=advantages,
            valid_flags=valid_flags,
            parsed_batches=parsed_batches,
            lcb_scores=lcb_scores.tolist(),
            gt_scores=gt_scores.tolist(),
            diversity_bonuses=div_bonuses.tolist(),
            informative_group=is_informative_group(total_rewards, valid_flags),
        )
