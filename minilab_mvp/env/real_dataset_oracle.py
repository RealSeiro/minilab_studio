"""Real Wet-Lab HTE dataset oracle (Shields et al., Nature 2021 Direct Arylation)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from data.download_dataset import DEFAULT_OUT, ensure_dataset
from env.wetlab_oracle import WetLabOracle


class RealDirectArylationPhysics:
    """Empirical 3D response surface fitted to 1,728 real Direct Arylation HTE reactions."""

    scenario = "real_direct_arylation"
    dataset_source = "Shields et al., Nature 2021 (Direct Arylation HTE, 1,728 reactions)"

    def __init__(self, csv_path: str | Path | None = None) -> None:
        path = Path(csv_path) if csv_path else ensure_dataset(DEFAULT_OUT)
        df = pd.read_csv(path)
        self.n_real_reactions = int(len(df))

        # Encode (Ligand, Base, Solvent) catalyst system along empirical activity axis x3 in [0, 1]
        df["cat_key"] = (
            df["Ligand_SMILES"].astype(str)
            + "|"
            + df["Base_SMILES"].astype(str)
            + "|"
            + df["Solvent_SMILES"].astype(str)
        )
        cat_means = df.groupby("cat_key")["yield"].mean().sort_values()
        if len(cat_means) > 1:
            ranks = {k: i / (len(cat_means) - 1) for i, k in enumerate(cat_means.index)}
        else:
            ranks = {k: 0.5 for k in cat_means.index}

        def _minmax(vals: np.ndarray) -> np.ndarray:
            lo, hi = float(np.min(vals)), float(np.max(vals))
            if hi - lo < 1e-9:
                return np.full_like(vals, 0.5, dtype=float)
            return (vals - lo) / (hi - lo)

        x1 = _minmax(df["Concentration"].to_numpy(dtype=float))
        x2 = _minmax(df["Temp_C"].to_numpy(dtype=float))
        x3 = df["cat_key"].map(ranks).to_numpy(dtype=float)
        y_scaled = np.clip(df["yield"].to_numpy(dtype=float) * 0.06, 0.0, 6.0)

        work = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y_scaled})
        grouped = work.groupby(["x1", "x2", "x3"], as_index=False)["y"].mean()
        self._X_data = grouped[["x1", "x2", "x3"]].to_numpy(dtype=float)
        self._y_data = grouped["y"].to_numpy(dtype=float)

        self._knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
        self._knn.fit(self._X_data, self._y_data)

        # Smooth quadratic baseline M_0 proxy for process-curve decomposition
        Phi = np.column_stack(
            [
                np.ones(len(self._X_data)),
                self._X_data[:, 0],
                self._X_data[:, 1],
                self._X_data[:, 2],
                self._X_data[:, 0] ** 2,
                self._X_data[:, 1] ** 2,
                self._X_data[:, 2] ** 2,
            ]
        )
        self._base_coef, _, _, _ = np.linalg.lstsq(Phi, self._y_data, rcond=None)
        self._optimum_cache: tuple[np.ndarray, float] | None = None

    @property
    def true_edits(self) -> tuple[str, ...]:
        """Real experimental data has no single closed-form ground truth edit."""
        return ()

    def evaluate_base(self, X: np.ndarray) -> np.ndarray:
        """Evaluate global quadratic approximation of the real reaction surface."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        Phi = np.column_stack(
            [
                np.ones(X_arr.shape[0]),
                X_arr[:, 0],
                X_arr[:, 1],
                X_arr[:, 2],
                X_arr[:, 0] ** 2,
                X_arr[:, 1] ** 2,
                X_arr[:, 2] ** 2,
            ]
        )
        return Phi @ self._base_coef

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate distance-weighted real Wet-Lab yield scaled to [0, 6.0]."""
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=float)), 0.0, 1.0)
        return self._knn.predict(X_arr)

    def global_optimum(self) -> tuple[np.ndarray, float]:
        """Return the best reaction coordinate and scaled yield observed in the dataset."""
        if self._optimum_cache is not None:
            return self._optimum_cache
        idx = int(np.argmax(self._y_data))
        self._optimum_cache = (self._X_data[idx].copy(), float(self._y_data[idx]))
        return self._optimum_cache


@dataclass
class RealDatasetOracle(WetLabOracle):
    """Simulated autonomous Wet-Lab wrapping real Nature 2021 Direct Arylation yields + drift/outliers."""

    csv_path: str | Path | None = None

    def __post_init__(self) -> None:
        self.scenario = "real_direct_arylation"
        self.physics = RealDirectArylationPhysics(csv_path=self.csv_path)  # type: ignore[assignment]
        self.rng = np.random.default_rng(self.seed + 10_007)
        self.reference_point = tuple(float(v) for v in self.reference_point)
        self.outlier_magnitude_range = (
            float(self.outlier_magnitude_range[0]),
            float(self.outlier_magnitude_range[1]),
        )
        self._session_drifts = {0: 0.0}
        self._rw_state = 0.0
        self._max_generated_session = 0
