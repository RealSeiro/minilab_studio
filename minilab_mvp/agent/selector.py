"""Dual-Purpose Experiment Selector: Optimization (qNEI/UCB) + Falsification + Replication override."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import erf
from scipy.stats import qmc

from models.world_model import VirtualLabWorldModel


@dataclass(frozen=True)
class SelectedExperiment:
    """Single selected experiment point with its assigned slot role and score."""

    x: np.ndarray
    slot_type: str  # "optimization" | "falsification" | "replication"
    score: float


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def _expected_improvement(mean: np.ndarray, std: np.ndarray, best_f: float) -> np.ndarray:
    std_safe = np.maximum(std, 1e-9)
    imp = mean - best_f
    z = imp / std_safe
    ei = imp * _normal_cdf(z) + std_safe * _normal_pdf(z)
    return np.where(std <= 1e-9, np.maximum(imp, 0.0), ei)


class DualPurposeSelector:
    """Selects batches splitting budget between Optimization and Falsification slots."""

    def __init__(
        self,
        bounds: Sequence[Sequence[float]] = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        n_candidates: int = 1000,
        acquisition: str = "qnei",
        ucb_beta: float = 2.0,
        fals_disagreement_weight: float = 0.65,
        fals_residual_weight: float = 0.35,
        fals_epistemic_beta: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.bounds = np.asarray(bounds, dtype=float)
        self.dim = self.bounds.shape[0]
        self.n_candidates = int(n_candidates)
        self.acquisition = acquisition
        self.ucb_beta = float(ucb_beta)
        self.fals_disagreement_weight = float(fals_disagreement_weight)
        self.fals_residual_weight = float(fals_residual_weight)
        self.fals_epistemic_beta = float(fals_epistemic_beta)
        self.rng = np.random.default_rng(seed + 20_011)
        self._sobol_counter = 0

    def _generate_candidates(self, world_model: VirtualLabWorldModel) -> np.ndarray:
        """Generate candidate pool mixing quasi-random global coverage and local perturbations."""
        X_act, _ = world_model.active_data()
        n_local = min(150, self.n_candidates // 6) if len(X_act) > 0 else 0
        n_global = self.n_candidates - n_local

        sampler = qmc.Sobol(
            d=self.dim,
            scramble=True,
            seed=int(self.rng.integers(0, 2**31 - 1)),
        )
        m_pow = int(np.ceil(np.log2(max(n_global, 2))))
        sobol_pts = sampler.random_base2(m=m_pow)[:n_global]
        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        global_cands = lo + sobol_pts * (hi - lo)

        if n_local == 0:
            return global_cands

        pred_act = world_model.predict(X_act).mean
        top_k = min(5, len(X_act))
        top_idx = np.argsort(pred_act)[-top_k:]
        anchors = X_act[top_idx]
        chosen_anchors = anchors[self.rng.integers(0, top_k, size=n_local)]
        local_cands = chosen_anchors + self.rng.normal(0.0, 0.08, size=(n_local, self.dim))
        local_cands = np.clip(local_cands, lo, hi)
        return np.vstack([global_cands, local_cands])

    def _min_distance_mask(
        self,
        candidates: np.ndarray,
        already_selected: list[np.ndarray],
        min_dist: float = 0.03,
    ) -> np.ndarray:
        if not already_selected:
            return np.ones(candidates.shape[0], dtype=bool)
        sel = np.vstack(already_selected)
        dists = np.linalg.norm(candidates[:, None, :] - sel[None, :, :], axis=-1)
        return np.min(dists, axis=1) >= min_dist

    def _select_optimization_slots(
        self,
        candidates: np.ndarray,
        world_model: VirtualLabWorldModel,
        n_slots: int,
        already_selected: list[np.ndarray],
    ) -> list[SelectedExperiment]:
        if n_slots <= 0:
            return []

        pred = world_model.predict(candidates)
        mean = pred.mean.copy()
        std = pred.std.copy()

        X_act, _ = world_model.active_data()
        if len(X_act) > 0:
            best_f = float(np.max(world_model.predict(X_act).mean))
        else:
            best_f = float(np.max(mean))

        # Effective lengthscale for Kriging Believer batch fantasy variance reduction
        ells = getattr(world_model.residual_model, "_lengthscales", None)
        if ells is None:
            ells = np.full(self.dim, 0.25, dtype=float)
        noise_std = getattr(world_model.residual_model, "_noise_std", 0.08)

        chosen: list[SelectedExperiment] = []
        working_std = std.copy()
        local_selected = list(already_selected)

        for _ in range(n_slots):
            if self.acquisition == "ucb":
                scores = mean + self.ucb_beta * working_std
            else:
                scores = _expected_improvement(mean, working_std, best_f)

            mask = self._min_distance_mask(candidates, local_selected, min_dist=0.035)
            if not np.any(mask):
                mask = np.ones(len(candidates), dtype=bool)
            masked_scores = np.where(mask, scores, -np.inf)
            best_idx = int(np.argmax(masked_scores))
            x_pick = candidates[best_idx].copy()
            score_pick = float(masked_scores[best_idx])

            chosen.append(
                SelectedExperiment(x=x_pick, slot_type="optimization", score=score_pick)
            )
            local_selected.append(x_pick)

            # Fantasy variance reduction (Kriging Believer proxy) for batch diversity
            diff = (candidates - x_pick[None, :]) / ells[None, :]
            r2 = np.sum(diff * diff, axis=1)
            r = np.sqrt(np.maximum(r2, 1e-18))
            s5 = np.sqrt(5.0) * r
            corr = (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)
            pick_var = max(float(working_std[best_idx] ** 2), 1e-6)
            reduction = (corr ** 2) * (pick_var / (pick_var + noise_std ** 2))
            working_std = working_std * np.sqrt(np.maximum(1.0 - reduction, 0.05))

        return chosen

    def _select_falsification_slots(
        self,
        candidates: np.ndarray,
        world_model: VirtualLabWorldModel,
        n_slots: int,
        already_selected: list[np.ndarray],
    ) -> list[SelectedExperiment]:
        if n_slots <= 0:
            return []

        X_act, y_act = world_model.active_data()
        pred = world_model.predict(candidates)
        res_stress = np.abs(pred.res_mean) + self.fals_epistemic_beta * pred.res_std

        avail_edits = world_model.base_model.available_edits()
        disagreement = np.zeros(candidates.shape[0], dtype=float)

        if len(X_act) >= 4 and avail_edits:
            m_curr = world_model.base_model.clone()
            m_curr.fit(X_act, y_act, likelihood=world_model.likelihood)
            curr_pred = m_curr.predict(candidates)
            curr_bic = m_curr.bic(X_act, y_act, likelihood=world_model.likelihood)

            delta_bics: list[float] = []
            diffs: list[np.ndarray] = []
            for edit_name in avail_edits:
                m_alt = m_curr.clone_with_edit(edit_name)
                m_alt.fit(X_act, y_act, likelihood=world_model.likelihood)
                alt_pred = m_alt.predict(candidates)
                alt_bic = m_alt.bic(X_act, y_act, likelihood=world_model.likelihood)
                delta_bics.append(alt_bic - curr_bic)
                diffs.append(np.abs(alt_pred - curr_pred))

            db_arr = np.asarray(delta_bics, dtype=float)
            # Softmax over clipped BIC gains with temperature 4.0 so all plausible edits contribute
            scaled = np.clip(db_arr, -15.0, 30.0) / 4.0
            scaled -= np.max(scaled)
            weights = np.exp(scaled)
            weights /= np.sum(weights)

            for w_e, diff_e in zip(weights, diffs):
                disagreement += float(w_e) * diff_e

        max_dis = max(float(np.max(disagreement)), 1e-8)
        max_res = max(float(np.max(res_stress)), 1e-8)
        base_score = (
            self.fals_disagreement_weight * (disagreement / max_dis)
            + self.fals_residual_weight * (res_stress / max_res)
        )
        if len(X_act) > 0:
            min_d_hist = np.min(
                np.linalg.norm(candidates[:, None, :] - X_act[None, :, :], axis=-1),
                axis=1,
            )
            hist_novelty = 1.0 - 0.85 * np.exp(-((min_d_hist / 0.16) ** 2))
            base_score = base_score * hist_novelty

        chosen: list[SelectedExperiment] = []
        local_selected = list(already_selected)
        for _ in range(n_slots):
            # Penalize proximity to already-selected points in this batch
            if local_selected:
                sel = np.vstack(local_selected)
                min_d = np.min(
                    np.linalg.norm(candidates[:, None, :] - sel[None, :, :], axis=-1),
                    axis=1,
                )
                diversity = 1.0 - np.exp(-((min_d / 0.18) ** 2))
                scores = base_score * (0.2 + 0.8 * diversity)
            else:
                scores = base_score

            mask = self._min_distance_mask(candidates, local_selected, min_dist=0.05)
            if not np.any(mask):
                mask = np.ones(len(candidates), dtype=bool)
            masked_scores = np.where(mask, scores, -np.inf)
            best_idx = int(np.argmax(masked_scores))
            x_pick = candidates[best_idx].copy()
            chosen.append(
                SelectedExperiment(
                    x=x_pick,
                    slot_type="falsification",
                    score=float(masked_scores[best_idx]),
                )
            )
            local_selected.append(x_pick)

        return chosen

    def select_batch(
        self,
        world_model: VirtualLabWorldModel,
        batch_size: int = 4,
        n_opt_slots: int = 2,
        n_fals_slots: int = 2,
        pending_replicates: Sequence[np.ndarray] | None = None,
    ) -> list[SelectedExperiment]:
        """Select a batch of experiments honoring any forced Replication Gate requests."""
        selected: list[SelectedExperiment] = []
        rep_points = list(pending_replicates) if pending_replicates else []

        for rep_x in rep_points[:batch_size]:
            selected.append(
                SelectedExperiment(
                    x=np.asarray(rep_x, dtype=float).ravel(),
                    slot_type="replication",
                    score=1.0,
                )
            )

        remaining = batch_size - len(selected)
        if remaining <= 0:
            return selected

        if rep_points:
            # Fill remaining slots after replication override
            if n_fals_slots == 0:
                opt_slots = remaining
                fals_slots = 0
            else:
                opt_slots = min(n_opt_slots, remaining)
                fals_slots = max(0, remaining - opt_slots)
        else:
            opt_slots = min(n_opt_slots, remaining)
            fals_slots = min(n_fals_slots, max(0, remaining - opt_slots))

        candidates = self._generate_candidates(world_model)
        already_selected = [s.x for s in selected]

        opt_picks = self._select_optimization_slots(
            candidates, world_model, opt_slots, already_selected
        )
        selected.extend(opt_picks)
        already_selected.extend(s.x for s in opt_picks)

        fals_picks = self._select_falsification_slots(
            candidates, world_model, fals_slots, already_selected
        )
        selected.extend(fals_picks)
        return selected
