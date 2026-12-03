"""Simulated real Wet-Lab oracle with hidden mechanisms, session drift, and heavy-tailed outliers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class WetLabMeasurement:
    """Agent-visible measurement returned by the Wet-Lab oracle.

    Intentionally excludes hidden oracle state (true yield, drift, outlier status).
    """

    x: np.ndarray
    y_raw: float
    session_id: int
    is_reference: bool = False


@dataclass(frozen=True)
class OracleAuditRecord:
    """Internal oracle audit entry for offline evaluation only."""

    x: np.ndarray
    y_true: float
    y_raw: float
    drift: float
    base_noise: float
    outlier_delta: float
    is_outlier: bool
    session_id: int
    is_reference: bool


class GroundTruthPhysics:
    """Ground-truth physical response surface with configurable hidden mechanisms."""

    VALID_SCENARIOS = ("hill_and_interaction", "hill_saturation", "well_specified_null")

    def __init__(self, scenario: str = "hill_and_interaction") -> None:
        if scenario not in self.VALID_SCENARIOS:
            raise ValueError(
                f"Unknown scenario {scenario!r}; expected one of {self.VALID_SCENARIOS}."
            )
        self.scenario = scenario
        self._optimum_cache: tuple[np.ndarray, float] | None = None

    @property
    def true_edits(self) -> tuple[str, ...]:
        """Return the canonical hidden mechanism edit names for this scenario."""
        if self.scenario == "hill_and_interaction":
            return ("hill_x1", "interaction_x1_x2")
        if self.scenario == "hill_saturation":
            return ("hill_x1",)
        return ()

    def evaluate_base(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the base additive quadratic physics shared with initial theory M_0."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        x1 = X_arr[:, 0]
        x2 = X_arr[:, 1]
        x3 = X_arr[:, 2]
        return 1.0 + 2.2 * x1 + 1.8 * x2 + 1.2 * x3 - 1.4 * (x2 ** 2) - 0.8 * (x3 ** 2)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate noiseless, drift-free ground-truth yield at points X in [0, 1]^3."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y = self.evaluate_base(X_arr)
        x1 = X_arr[:, 0]
        x2 = X_arr[:, 1]

        if self.scenario in ("hill_and_interaction", "hill_saturation"):
            hill = 2.8 * ((x1 ** 8) / (x1 ** 8 + 0.55 ** 8))
            y = y + hill

        if self.scenario == "hill_and_interaction":
            y = y - 2.6 * x1 * x2

        return y

    def global_optimum(self) -> tuple[np.ndarray, float]:
        """Compute global maximum (x_opt, y_opt) on [0, 1]^3 via grid + L-BFGS-B polish."""
        if self._optimum_cache is not None:
            return self._optimum_cache

        grid_1d = np.linspace(0.0, 1.0, 21)
        g1, g2, g3 = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        grid = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
        vals = self.evaluate(grid)
        top_idx = np.argsort(vals)[-12:]

        best_x = grid[top_idx[-1]].copy()
        best_y = float(vals[top_idx[-1]])

        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
        for idx in top_idx:
            res = minimize(
                lambda x: -float(self.evaluate(x[None, :])[0]),
                x0=grid[idx],
                method="L-BFGS-B",
                bounds=bounds,
            )
            val = -float(res.fun)
            if val > best_y:
                best_y = val
                best_x = np.clip(res.x, 0.0, 1.0)

        self._optimum_cache = (best_x, best_y)
        return self._optimum_cache


@dataclass
class WetLabOracle:
    """High-precision simulated Wet-Lab with drift, Gaussian noise, and outliers."""

    scenario: str = "hill_and_interaction"
    reference_point: Sequence[float] = (0.30, 0.30, 0.30)
    obs_noise_std: float = 0.08
    outlier_prob: float = 0.08
    outlier_magnitude_range: tuple[float, float] = (1.8, 3.2)
    ref_outlier_prob: float = 0.03
    ref_replicates_per_session: int = 2
    drift_linear_rate: float = 0.05
    drift_sin_amp: float = 0.25
    drift_sin_freq: float = 0.45
    drift_rw_std: float = 0.03
    seed: int = 42

    physics: GroundTruthPhysics = field(init=False)
    rng: np.random.Generator = field(init=False)
    audit_log: list[OracleAuditRecord] = field(default_factory=list, init=False)
    _session_drifts: dict[int, float] = field(default_factory=dict, init=False)
    _rw_state: float = field(default=0.0, init=False)
    _max_generated_session: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.physics = GroundTruthPhysics(scenario=self.scenario)
        self.rng = np.random.default_rng(self.seed + 10_007)
        self.reference_point = tuple(float(v) for v in self.reference_point)
        self.outlier_magnitude_range = (
            float(self.outlier_magnitude_range[0]),
            float(self.outlier_magnitude_range[1]),
        )
        self._session_drifts = {0: 0.0}
        self._rw_state = 0.0
        self._max_generated_session = 0

    @property
    def certified_reference_value(self) -> float:
        """Clean, drift-free certified yield of the standard reference material."""
        x_ref = np.asarray(self.reference_point, dtype=float)[None, :]
        return float(self.physics.evaluate(x_ref)[0])

    def get_session_drift(self, session_id: int) -> float:
        """Return hidden session drift b_t for evaluation/auditing; generates monotonically."""
        if session_id < 0:
            raise ValueError("session_id must be non-negative.")
        while self._max_generated_session < session_id:
            t = self._max_generated_session + 1
            self._rw_state += float(self.rng.normal(0.0, self.drift_rw_std))
            drift_t = (
                self.drift_linear_rate * t
                + self.drift_sin_amp * float(np.sin(self.drift_sin_freq * t))
                + self._rw_state
            )
            self._session_drifts[t] = drift_t
            self._max_generated_session = t
        return self._session_drifts[session_id]

    def _sample_single(
        self,
        x: np.ndarray,
        session_id: int,
        is_reference: bool,
        outlier_prob: float,
    ) -> WetLabMeasurement:
        x_vec = np.clip(np.asarray(x, dtype=float).ravel(), 0.0, 1.0)
        drift = self.get_session_drift(session_id)
        y_true = float(self.physics.evaluate(x_vec[None, :])[0])
        base_noise = float(self.rng.normal(0.0, self.obs_noise_std))

        is_outlier = bool(self.rng.random() < outlier_prob)
        outlier_delta = 0.0
        if is_outlier:
            sign = -1.0 if self.rng.random() < 0.5 else 1.0
            mag = float(
                self.rng.uniform(
                    self.outlier_magnitude_range[0],
                    self.outlier_magnitude_range[1],
                )
            )
            outlier_delta = sign * mag

        y_raw = y_true + drift + base_noise + outlier_delta
        self.audit_log.append(
            OracleAuditRecord(
                x=x_vec.copy(),
                y_true=y_true,
                y_raw=y_raw,
                drift=drift,
                base_noise=base_noise,
                outlier_delta=outlier_delta,
                is_outlier=is_outlier,
                session_id=session_id,
                is_reference=is_reference,
            )
        )
        return WetLabMeasurement(
            x=x_vec.copy(),
            y_raw=y_raw,
            session_id=session_id,
            is_reference=is_reference,
        )

    def measure_reference(
        self,
        session_id: int,
        n_replicates: int | None = None,
    ) -> list[WetLabMeasurement]:
        """Measure the standard reference sample x_ref at the start of a session."""
        reps = self.ref_replicates_per_session if n_replicates is None else int(n_replicates)
        x_ref = np.asarray(self.reference_point, dtype=float)
        return [
            self._sample_single(
                x=x_ref,
                session_id=session_id,
                is_reference=True,
                outlier_prob=self.ref_outlier_prob,
            )
            for _ in range(reps)
        ]

    def measure_batch(self, X: np.ndarray, session_id: int) -> list[WetLabMeasurement]:
        """Execute a batch of Wet-Lab experiments in the given session."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        return [
            self._sample_single(
                x=row,
                session_id=session_id,
                is_reference=False,
                outlier_prob=self.outlier_prob,
            )
            for row in X_arr
        ]

    def evaluate_clean(self, X: np.ndarray) -> np.ndarray:
        """Return noiseless, drift-free ground truth for evaluation/regret computation."""
        return self.physics.evaluate(X)


def create_oracle(scenario: str = "hill_and_interaction", **kwargs: object) -> WetLabOracle:
    """Factory returning RealDatasetOracle for real HTE data or synthetic WetLabOracle."""
    if scenario == "real_direct_arylation":
        from env.real_dataset_oracle import RealDatasetOracle

        return RealDatasetOracle(scenario=scenario, **kwargs)  # type: ignore[arg-type]
    return WetLabOracle(scenario=scenario, **kwargs)  # type: ignore[arg-type]
