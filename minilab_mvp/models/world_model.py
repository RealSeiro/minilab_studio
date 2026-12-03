"""Integrated Virtual Laboratory World Model (Base Physics + Drift Filter + Fast Loop GP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from env.wetlab_oracle import WetLabMeasurement
from .base_physics import BasePhysicsModel
from .drift_filter import NoOpDriftFilter, SessionDriftFilter
from .residual_gp import BaseResidualModel


@dataclass(frozen=True)
class WorldModelPrediction:
    """Decomposed world-model prediction across base physics and Fast Loop residual GP."""

    mean: np.ndarray
    std: np.ndarray
    base_mean: np.ndarray
    res_mean: np.ndarray
    res_std: np.ndarray


class VirtualLabWorldModel:
    """Two-speed Virtual Laboratory combining structural physics and a Fast Loop residual GP."""

    def __init__(
        self,
        base_model: BasePhysicsModel,
        residual_model: BaseResidualModel,
        drift_filter: SessionDriftFilter | NoOpDriftFilter,
        likelihood: str = "student_t",
    ) -> None:
        self.base_model = base_model
        self.residual_model = residual_model
        self.drift_filter = drift_filter
        self.likelihood = likelihood

        self._X_list: list[np.ndarray] = []
        self._y_raw: list[float] = []
        self._y_corr: list[float] = []
        self._session_ids: list[int] = []
        self._slot_types: list[str] = []
        self._active_mask: list[bool] = []

    @property
    def n_total(self) -> int:
        return len(self._y_corr)

    @property
    def n_active(self) -> int:
        return int(sum(self._active_mask))

    def active_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X_active, y_corr_active) excluding dismissed outliers."""
        if not self._X_list:
            return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)
        mask = np.asarray(self._active_mask, dtype=bool)
        X_all = np.vstack(self._X_list)
        y_all = np.asarray(self._y_corr, dtype=float)
        return X_all[mask], y_all[mask]

    def start_session(
        self,
        session_id: int,
        ref_measurements: Sequence[WetLabMeasurement | float],
    ) -> float:
        """Update session drift estimate from reference measurements."""
        return self.drift_filter.update_session(session_id, ref_measurements)

    def add_observations(
        self,
        measurements: Sequence[WetLabMeasurement],
        slot_types: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[int]]:
        """Drift-correct and store new Wet-Lab observations; return (y_corr_arr, global_indices)."""
        if slot_types is None:
            slots = ["observation"] * len(measurements)
        else:
            slots = list(slot_types)

        y_corr_list: list[float] = []
        global_indices: list[int] = []
        for meas, slot in zip(measurements, slots):
            y_c = float(self.drift_filter.correct(meas.y_raw, meas.session_id))
            idx = len(self._y_corr)
            self._X_list.append(np.asarray(meas.x, dtype=float).ravel())
            self._y_raw.append(float(meas.y_raw))
            self._y_corr.append(y_c)
            self._session_ids.append(int(meas.session_id))
            self._slot_types.append(slot)
            self._active_mask.append(True)
            y_corr_list.append(y_c)
            global_indices.append(idx)

        return np.asarray(y_corr_list, dtype=float), global_indices

    def calibrate_initial(
        self,
        measurements: Sequence[WetLabMeasurement],
    ) -> np.ndarray:
        """Ingest Session 0 seed measurements, fit BasePhysicsModel, and fit Fast Loop."""
        y_corr, _ = self.add_observations(
            measurements, slot_types=["init"] * len(measurements)
        )
        X_act, y_act = self.active_data()
        self.base_model.fit(X_act, y_act, likelihood=self.likelihood)
        self.fit_fast_loop()
        return y_corr

    def fit_fast_loop(self) -> None:
        """Freeze BasePhysicsModel weights and train Residual GP on active residuals."""
        X_act, y_act = self.active_data()
        if len(y_act) == 0:
            self.residual_model.reset()
            return
        y_base = self.base_model.predict(X_act)
        residuals = y_act - y_base
        self.residual_model.fit(X_act, residuals)

    def predict(self, X: np.ndarray) -> WorldModelPrediction:
        """Predict total mean and epistemic uncertainty at X."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        base_mean = self.base_model.predict(X_arr)
        res_mean, res_std = self.residual_model.predict(X_arr)
        return WorldModelPrediction(
            mean=base_mean + res_mean,
            std=res_std,
            base_mean=base_mean,
            res_mean=res_mean,
            res_std=res_std,
        )

    def predict_with_cov(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict total mean and residual GP covariance matrix at X."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        base_mean = self.base_model.predict(X_arr)
        res_mean, cov = self.residual_model.predict_with_cov(X_arr)
        return base_mean + res_mean, cov

    def revise_structure(self, new_edit: str) -> BasePhysicsModel:
        """Upgrade BasePhysicsModel with `new_edit`, refit it, and reset Fast Loop GP."""
        X_act, y_act = self.active_data()
        upgraded = self.base_model.clone_with_edit(new_edit)
        upgraded.fit(X_act, y_act, likelihood=self.likelihood)
        self.base_model = upgraded
        self.residual_model.reset()
        self.fit_fast_loop()
        return self.base_model

    def mark_dismissed_outlier(self, global_idx: int) -> None:
        """Deactivate a confirmed one-time outlier dismissed by the Replication Gate."""
        if 0 <= global_idx < len(self._active_mask):
            self._active_mask[global_idx] = False
