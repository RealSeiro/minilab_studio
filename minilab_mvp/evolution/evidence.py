"""Anytime-Valid Sequential Evidence (E_{j,n}) for Model-Class Falsification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

from models.base_physics import BasePhysicsModel
from models.world_model import VirtualLabWorldModel


def student_t_logpdf(
    y: np.ndarray | float,
    mu: np.ndarray | float,
    scale: np.ndarray | float,
    df: float,
) -> np.ndarray:
    """Vectorized Student-t log density log p(y | mu, scale, df)."""
    y_arr = np.asarray(y, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    s_arr = np.maximum(np.asarray(scale, dtype=float), 1e-8)
    c = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(s_arr)
    )
    z2 = ((y_arr - mu_arr) / s_arr) ** 2
    return c - 0.5 * (df + 1.0) * np.log1p(z2 / df)


def gaussian_logpdf(
    y: np.ndarray | float,
    mu: np.ndarray | float,
    scale: np.ndarray | float,
) -> np.ndarray:
    """Vectorized Gaussian log density log N(y | mu, scale^2)."""
    y_arr = np.asarray(y, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    s_arr = np.maximum(np.asarray(scale, dtype=float), 1e-8)
    return -0.5 * np.log(2.0 * np.pi) - np.log(s_arr) - 0.5 * (((y_arr - mu_arr) / s_arr) ** 2)


@dataclass(frozen=True)
class EvidenceSnapshot:
    """Current sequential evidence state for model class M_j."""

    stage_j: int
    n_window: int
    log_e: float
    e_value: float
    threshold: float
    alarm_triggered: bool
    point_residuals: np.ndarray
    point_log_ratios: np.ndarray
    active_win_indices: np.ndarray
    active_global_indices: np.ndarray


class SequentialEvidenceTracker:
    """Computes anytime-valid e-process E_{j,n} = Q_n(D_win) / sup_{theta in M_j} L(theta; D_win)."""

    def __init__(
        self,
        alpha: float = 0.05,
        evidence_df: float = 3.0,
        evidence_scale: float = 0.12,
        min_obs_before_alarm: int = 4,
        likelihood: str = "student_t",
    ) -> None:
        self.alpha = float(alpha)
        self.evidence_df = float(evidence_df)
        self.evidence_scale = float(evidence_scale)
        self.min_obs_before_alarm = int(min_obs_before_alarm)
        self.likelihood = likelihood

        self.stage_j: int = 0
        self._X_win: list[np.ndarray] = []
        self._y_win: list[float] = []
        self._log_q_points: list[float] = []
        self._global_indices: list[int] = []
        self._active_mask: list[bool] = []
        self._round_starts: list[int] = []
        self._last_snapshot: EvidenceSnapshot | None = None

    @property
    def alpha_j(self) -> float:
        """Alpha-spending budget for current model stage j: alpha * 2^{-(j+1)}."""
        return self.alpha * (2.0 ** (-(self.stage_j + 1)))

    @property
    def threshold(self) -> float:
        return 1.0 / self.alpha_j

    @property
    def n_active_window(self) -> int:
        return int(sum(self._active_mask))

    def _eval_density(self, y: np.ndarray, mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
        if self.likelihood == "gaussian":
            return gaussian_logpdf(y, mu, scale)
        return student_t_logpdf(y, mu, scale, self.evidence_df)

    def prepare_predictable_alternative(
        self,
        world_model: VirtualLabWorldModel,
        X_new: np.ndarray,
    ) -> dict[str, object]:
        """Build strictly predictable alternative q_t(. | x) BEFORE y_new is observed."""
        X_arr = np.atleast_2d(np.asarray(X_new, dtype=float))
        n_new = X_arr.shape[0]
        pred_wm = world_model.predict(X_arr)
        wm_mean = pred_wm.mean

        X_act, y_act = world_model.active_data()
        avail_edits = world_model.base_model.available_edits()

        m_curr = world_model.base_model.clone()
        if len(X_act) >= m_curr.param_count:
            m_curr.fit(X_act, y_act, likelihood=self.likelihood)
        null_mean = m_curr.predict(X_arr)

        if len(X_act) >= m_curr.param_count + 3 and avail_edits:
            comp_means: list[np.ndarray] = [wm_mean, null_mean]
            comp_weights: list[float] = [0.35, 0.15]

            curr_bic = m_curr.bic(
                X_act,
                y_act,
                df=self.evidence_df,
                scale=self.evidence_scale,
                likelihood=self.likelihood,
            )

            edit_preds: list[np.ndarray] = []
            delta_bics: list[float] = []
            for edit_name in avail_edits:
                m_alt = m_curr.clone_with_edit(edit_name)
                m_alt.fit(X_act, y_act, likelihood=self.likelihood)
                alt_bic = m_alt.bic(
                    X_act,
                    y_act,
                    df=self.evidence_df,
                    scale=self.evidence_scale,
                    likelihood=self.likelihood,
                )
                edit_preds.append(m_alt.predict(X_arr))
                delta_bics.append(alt_bic - curr_bic)

            db_arr = np.asarray(delta_bics, dtype=float)
            scaled = np.clip(db_arr, -15.0, 40.0) / 3.0
            scaled -= np.max(scaled)
            w_edits = np.exp(scaled)
            w_edits = 0.50 * (w_edits / np.sum(w_edits))

            for w_e, mu_e in zip(w_edits, edit_preds):
                comp_means.append(mu_e)
                comp_weights.append(float(w_e))
        else:
            comp_means = [wm_mean, null_mean]
            comp_weights = [0.50, 0.50]

        means_mat = np.vstack(comp_means)  # (K, n_new)
        weights_arr = np.asarray(comp_weights, dtype=float)
        weights_arr /= np.sum(weights_arr)
        scales_mat = np.full_like(means_mat, self.evidence_scale)

        return {
            "X_new": X_arr.copy(),
            "means_mat": means_mat,
            "scales_mat": scales_mat,
            "log_weights": np.log(np.maximum(weights_arr, 1e-12)),
            "n_new": n_new,
        }

    def _compute_log_q(self, y_new: np.ndarray, q_spec: dict[str, object]) -> np.ndarray:
        means_mat = q_spec["means_mat"]
        scales_mat = q_spec["scales_mat"]
        log_weights = q_spec["log_weights"]
        assert isinstance(means_mat, np.ndarray)
        assert isinstance(scales_mat, np.ndarray)
        assert isinstance(log_weights, np.ndarray)

        # (K, n_new)
        log_comp = self._eval_density(y_new[None, :], means_mat, scales_mat)
        return logsumexp(log_comp + log_weights[:, None], axis=0)

    def _evaluate_window(self, current_base_model: BasePhysicsModel) -> EvidenceSnapshot:
        """Evaluate Mixture-of-Start-Times universal e-process E_bar_{j,n}."""
        active_win_idx = np.asarray(
            [i for i, keep in enumerate(self._active_mask) if keep],
            dtype=int,
        )
        thresh = self.threshold
        m_min = max(self.min_obs_before_alarm, current_base_model.param_count)

        log_weighted_list: list[float] = []
        best_log_w = -float("inf")
        best_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        for r, start_idx in enumerate(self._round_starts):
            suf_win_idx = active_win_idx[active_win_idx >= start_idx]
            if len(suf_win_idx) < m_min:
                continue

            X_suf = np.vstack([self._X_win[i] for i in suf_win_idx])
            y_suf = np.asarray([self._y_win[i] for i in suf_win_idx], dtype=float)
            log_q_suf = np.asarray([self._log_q_points[i] for i in suf_win_idx], dtype=float)
            global_idx_suf = np.asarray(
                [self._global_indices[i] for i in suf_win_idx], dtype=int
            )

            # Profile supremum over the entire current model class M_j (unregularized MLE)
            null_mle = current_base_model.clone(ridge=0.0)
            null_mle.df = self.evidence_df
            null_mle.scale = self.evidence_scale
            null_mle.fit(X_suf, y_suf, likelihood=self.likelihood)

            mu_null = null_mle.predict(X_suf)
            point_residuals_r = y_suf - mu_null
            log_p_null_r = null_mle.point_log_likelihood(
                X_suf,
                y_suf,
                df=self.evidence_df,
                scale=self.evidence_scale,
                likelihood=self.likelihood,
            )
            point_log_ratios_r = log_q_suf - log_p_null_r
            log_e_r = float(np.sum(point_log_ratios_r))
            log_pi_r = -float(np.log((r + 1.0) * (r + 2.0)))
            log_w_r = log_pi_r + log_e_r

            log_weighted_list.append(log_w_r)
            if log_w_r > best_log_w:
                best_log_w = log_w_r
                best_data = (
                    point_residuals_r,
                    point_log_ratios_r,
                    suf_win_idx,
                    global_idx_suf,
                )

        if not log_weighted_list or best_data is None:
            snap = EvidenceSnapshot(
                stage_j=self.stage_j,
                n_window=len(active_win_idx),
                log_e=0.0,
                e_value=1.0,
                threshold=thresh,
                alarm_triggered=False,
                point_residuals=np.empty(0, dtype=float),
                point_log_ratios=np.empty(0, dtype=float),
                active_win_indices=np.empty(0, dtype=int),
                active_global_indices=np.empty(0, dtype=int),
            )
            self._last_snapshot = snap
            return snap

        log_e = float(logsumexp(np.asarray(log_weighted_list, dtype=float)))
        e_val = float(np.exp(np.clip(log_e, -50.0, 500.0)))
        point_residuals, point_log_ratios, win_idx_best, gidx_best = best_data
        alarm = bool(e_val >= thresh)

        snap = EvidenceSnapshot(
            stage_j=self.stage_j,
            n_window=len(active_win_idx),
            log_e=log_e,
            e_value=e_val,
            threshold=thresh,
            alarm_triggered=alarm,
            point_residuals=point_residuals,
            point_log_ratios=point_log_ratios,
            active_win_indices=win_idx_best,
            active_global_indices=gidx_best,
        )
        self._last_snapshot = snap
        return snap

    def update(
        self,
        X_new: np.ndarray,
        y_corr_new: np.ndarray,
        global_indices: Sequence[int],
        current_base_model: BasePhysicsModel,
        q_spec: dict[str, object],
    ) -> EvidenceSnapshot:
        """Append newly observed non-replicate points and update sequential evidence E_{j,n}."""
        X_arr = np.atleast_2d(np.asarray(X_new, dtype=float))
        y_arr = np.asarray(y_corr_new, dtype=float).ravel()

        if len(y_arr) > 0:
            self._round_starts.append(len(self._y_win))
            log_q_new = self._compute_log_q(y_arr, q_spec)
            for row, y_val, lq, gidx in zip(X_arr, y_arr, log_q_new, global_indices):
                self._X_win.append(np.asarray(row, dtype=float).ravel())
                self._y_win.append(float(y_val))
                self._log_q_points.append(float(lq))
                self._global_indices.append(int(gidx))
                self._active_mask.append(True)

        return self._evaluate_window(current_base_model)

    def current_snapshot(self, current_base_model: BasePhysicsModel) -> EvidenceSnapshot:
        """Recompute current snapshot without adding new observations."""
        return self._evaluate_window(current_base_model)

    def dismiss_window_point(
        self,
        win_idx: int,
        current_base_model: BasePhysicsModel,
    ) -> EvidenceSnapshot:
        """Exclude a Replication-Gate-dismissed outlier from the window and recompute E_{j,n}."""
        if 0 <= win_idx < len(self._active_mask):
            self._active_mask[win_idx] = False
        return self._evaluate_window(current_base_model)

    def advance_stage(self) -> None:
        """Advance to model stage j+1 and reset the evidence window to E_{j+1, 0} = 1."""
        self.stage_j += 1
        self.reset_window()

    def reset_window(self) -> None:
        """Clear window observations without incrementing stage_j."""
        self._X_win.clear()
        self._y_win.clear()
        self._log_q_points.clear()
        self._global_indices.clear()
        self._active_mask.clear()
        self._round_starts.clear()
        self._last_snapshot = None
