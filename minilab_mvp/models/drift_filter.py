"""Session Context Drift Filter using Standard Reference Assay measurements."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from env.wetlab_oracle import WetLabMeasurement


class SessionDriftFilter:
    """Estimates and removes per-session bias from standard reference measurements."""

    def __init__(
        self,
        certified_ref_value: float,
        obs_noise_std: float = 0.08,
        outlier_sigma: float = 4.0,
    ) -> None:
        self.certified_ref_value = float(certified_ref_value)
        self.obs_noise_std = float(obs_noise_std)
        self.outlier_sigma = float(outlier_sigma)
        self.drift_by_session: dict[int, float] = {}
        self._session_order: list[int] = []

    def _predict_next_drift(self, session_id: int) -> float:
        """Extrapolate expected drift at `session_id` from past sessions."""
        past = [sid for sid in self._session_order if sid < session_id]
        if not past:
            return 0.0
        if len(past) == 1:
            return self.drift_by_session[past[-1]]
        recent = past[-5:]
        ts = np.asarray(recent, dtype=float)
        bs = np.asarray([self.drift_by_session[s] for s in recent], dtype=float)
        slope, intercept = np.polyfit(ts, bs, deg=1)
        return float(slope * session_id + intercept)

    def update_session(
        self,
        session_id: int,
        ref_measurements: Sequence[WetLabMeasurement | float],
    ) -> float:
        """Estimate session drift b_hat_t from reference replicates."""
        pred = self._predict_next_drift(session_id)
        if not ref_measurements:
            est = pred
        else:
            raw_vals = np.asarray(
                [
                    m.y_raw if isinstance(m, WetLabMeasurement) else float(m)
                    for m in ref_measurements
                ],
                dtype=float,
            )
            diffs = raw_vals - self.certified_ref_value
            m = len(diffs)
            if m >= 3:
                est = float(np.median(diffs))
            elif m == 2:
                gap = abs(float(diffs[0] - diffs[1]))
                thresh = self.outlier_sigma * np.sqrt(2.0) * self.obs_noise_std
                if gap > thresh:
                    # One reference measurement is corrupted: pick closer to trend prediction
                    est = float(diffs[0] if abs(diffs[0] - pred) <= abs(diffs[1] - pred) else diffs[1])
                else:
                    est = float(0.5 * (diffs[0] + diffs[1]))
            else:
                d0 = float(diffs[0])
                innovation = d0 - pred
                if abs(innovation) > 1.0:
                    est = float(pred + np.sign(innovation) * 1.0)
                else:
                    est = d0

        self.drift_by_session[session_id] = est
        if session_id not in self._session_order:
            self._session_order.append(session_id)
            self._session_order.sort()
        return est

    def correct(
        self,
        y_raw: float | np.ndarray,
        session_id: int,
    ) -> float | np.ndarray:
        """Subtract estimated session drift from raw measurements."""
        b_hat = self.drift_by_session.get(session_id, 0.0)
        if np.isscalar(y_raw):
            return float(y_raw) - b_hat
        return np.asarray(y_raw, dtype=float) - b_hat


class NoOpDriftFilter:
    """Ablation drift filter that performs no drift correction."""

    def __init__(self, certified_ref_value: float = 0.0, **_: object) -> None:
        self.certified_ref_value = float(certified_ref_value)
        self.drift_by_session: dict[int, float] = {}

    def update_session(
        self,
        session_id: int,
        ref_measurements: Sequence[WetLabMeasurement | float],
    ) -> float:
        self.drift_by_session[session_id] = 0.0
        return 0.0

    def correct(
        self,
        y_raw: float | np.ndarray,
        session_id: int,
    ) -> float | np.ndarray:
        if np.isscalar(y_raw):
            return float(y_raw)
        return np.asarray(y_raw, dtype=float)
