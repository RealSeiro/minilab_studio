"""Multimodal Wet-Lab assay generator producing UV-Vis spectra, process logs, and 2D microscopy images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

WAVELENGTHS = np.linspace(400.0, 700.0, 40)
PROCESS_TIMES = np.linspace(0.0, 60.0, 20)
IMAGE_SIZE = 16


@dataclass(frozen=True)
class MultimodalObservation:
    """Simulated multimodal analytical measurements for a batch of experiments."""

    spectrum: np.ndarray
    process_log: np.ndarray
    image: np.ndarray | None = None


class MultimodalAssayGenerator:
    """Generates physically grounded UV-Vis spectra (40D), process logs (20D), and 16x16 morphology images."""

    def __init__(
        self,
        physics: Any,
        obs_noise_std: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.physics = physics
        self.obs_noise_std = float(obs_noise_std)
        self.rng = np.random.default_rng(seed + 40_009)

        u = np.linspace(0.0, 1.0, IMAGE_SIZE)
        self._uu, self._vv = np.meshgrid(u, u, indexing="ij")

    def evaluate_clean(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return noiseless (spectra [N, 40], process_logs [N, 20]) aligned with physics."""
        spectra, proc, _ = self.evaluate_clean_multimodal(X)
        return spectra, proc

    def evaluate_clean_multimodal(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return noiseless (spectra [N, 40], process_logs [N, 20], images [N, 16, 16])."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        n = X_arr.shape[0]
        x1 = X_arr[:, 0]
        x2 = X_arr[:, 1]
        x3 = X_arr[:, 2]
        scenario = str(getattr(self.physics, "scenario", ""))

        y_true = self.physics.evaluate(X_arr)
        wl = WAVELENGTHS[None, :]  # (1, 40)

        # Main product emission/absorption peak centered near 520 + 18 * x1 nm
        main_center = (520.0 + 18.0 * x1)[:, None]
        main_amp = (0.25 * np.maximum(y_true, 0.1))[:, None]
        spec = main_amp * np.exp(-0.5 * ((wl - main_center) / 24.0) ** 2)

        # Cooperative Hill aggregation peak around 615 nm
        if scenario in ("hill_and_interaction", "hill_saturation"):
            hill_amp = (0.85 * ((x1 ** 8) / (x1 ** 8 + 0.55 ** 8)))[:, None]
            spec = spec + hill_amp * np.exp(-0.5 * ((wl - 615.0) / 18.0) ** 2)

        # Thermal degradation byproduct peak around 445 nm
        if scenario == "hill_and_interaction":
            deg_amp = (0.75 * x1 * x2)[:, None]
            spec = spec + deg_amp * np.exp(-0.5 * ((wl - 445.0) / 20.0) ** 2)

        baseline = (0.06 + 0.03 * x3)[:, None]
        spectra = spec + baseline

        # Reaction conversion process time-series (0..60 min)
        t = PROCESS_TIMES[None, :]  # (1, 20)
        k_rate = (0.035 + 0.06 * x2 + 0.05 * x3)[:, None]
        y_base_prod = np.maximum(self.physics.evaluate_base(X_arr), 0.2)[:, None]
        norm_scale = y_base_prod / 4.2
        if scenario in ("hill_and_interaction", "hill_saturation"):
            hill_boost = (0.35 * ((x1 ** 8) / (x1 ** 8 + 0.55 ** 8)))[:, None]
            norm_scale = norm_scale + hill_boost
        elif scenario == "real_direct_arylation":
            norm_scale = np.maximum(y_true, 0.15)[:, None] / 4.0

        proc = norm_scale * (1.0 - np.exp(-k_rate * t))
        if scenario == "hill_and_interaction":
            late_decay = (0.35 * x1 * x2)[:, None] * np.maximum((t - 25.0) / 35.0, 0.0)
            proc = np.maximum(proc - late_decay, 0.0)

        # 16x16 thin-film / crystal morphology microscopy image in [0, 1]
        uu = self._uu[None, :, :]  # (1, 16, 16)
        vv = self._vv[None, :, :]
        y_norm = np.clip(y_true / 6.5, 0.05, 1.0)[:, None, None]
        freq = (2.5 + 3.0 * x3)[:, None, None]
        grain = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * uu) * np.cos(2.0 * np.pi * freq * vv)
        img = (0.28 + 0.55 * y_norm) * (0.65 + 0.35 * grain)

        if scenario in ("hill_and_interaction", "hill_saturation"):
            hill_switch = ((x1 ** 8) / (x1 ** 8 + 0.55 ** 8))[:, None, None]
            domain_cluster = 0.22 * hill_switch * np.exp(
                -(((uu - 0.5) ** 2 + (vv - 0.5) ** 2) / 0.14)
            )
            img = img + domain_cluster

        if scenario == "hill_and_interaction":
            pinhole = (0.55 * x1 * x2)[:, None, None] * (
                np.exp(-(((uu - 0.30) ** 2 + (vv - 0.72) ** 2) / 0.035))
                + np.exp(-(((uu - 0.72) ** 2 + (vv - 0.30) ** 2) / 0.035))
            )
            img = img - pinhole

        images = np.clip(img, 0.0, 1.0)
        assert spectra.shape == (n, 40)
        assert proc.shape == (n, 20)
        assert images.shape == (n, IMAGE_SIZE, IMAGE_SIZE)
        return spectra, proc, images

    def measure_batch(
        self,
        X: np.ndarray,
        drift: float = 0.0,
        outlier_flags: Sequence[bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate noisy, drifted, outlier-injected (spectra, process_logs) measurements."""
        spectra_meas, proc_meas, _ = self.measure_batch_multimodal(
            X, drift=drift, outlier_flags=outlier_flags
        )
        return spectra_meas, proc_meas

    def measure_batch_multimodal(
        self,
        X: np.ndarray,
        drift: float = 0.0,
        outlier_flags: Sequence[bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate noisy, drifted, outlier-injected (spectra, process_logs, images)."""
        spectra, proc, images = self.evaluate_clean_multimodal(X)
        n = spectra.shape[0]

        spectra_meas = spectra + 0.08 * float(drift) + self.rng.normal(0.0, 0.02, size=spectra.shape)
        proc_meas = proc + self.rng.normal(0.0, 0.025, size=proc.shape)
        img_meas = np.clip(images + self.rng.normal(0.0, 0.03, size=images.shape), 0.0, 1.0)

        if outlier_flags is not None:
            for i, is_out in enumerate(outlier_flags[:n]):
                if is_out:
                    spectra_meas[i] += self.rng.uniform(0.35, 0.75)
                    proc_meas[i] += self.rng.normal(0.0, 0.25, size=proc.shape[1])
                    img_meas[i] = np.clip(
                        img_meas[i] + self.rng.normal(0.0, 0.28, size=img_meas[i].shape),
                        0.0,
                        1.0,
                    )

        return spectra_meas, np.maximum(proc_meas, 0.0), img_meas
