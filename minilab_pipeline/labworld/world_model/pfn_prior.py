"""Expanded synthetic scientific task prior for PFN v3 pretraining & procedural RL domains."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np


class ExpandedScientificPriorSampler:
    """Generates diverse mixed continuous+categorical scientific response surfaces.

    Covers:
      - Linear trends, Hill saturation, sharp thresholds, interior peaks, interactions, inhibition
      - Categorical level offsets and categorical x continuous interactions
      - Piecewise step discontinuities
      - Heteroscedastic input-dependent measurement noise
      - Irrelevant / sparse variables (30-50% inactive dims)
    """

    def __init__(
        self,
        max_cont: int = 16,
        max_cat: int = 6,
        max_cat_vocab: int = 16,
        seed: int = 42,
    ) -> None:
        self.max_cont = max_cont
        self.max_cat = max_cat
        self.max_cat_vocab = max_cat_vocab
        self.rng = np.random.default_rng(seed)

    def sample_batch(
        self, batch_size: int, n_ctx: int, n_qry: int
    ) -> Dict[str, np.ndarray]:
        n_total = n_ctx + n_qry
        x_ctx_cont = np.zeros((batch_size, n_ctx, self.max_cont), dtype=np.float32)
        ctx_cont_mask = np.zeros((batch_size, n_ctx, self.max_cont), dtype=np.float32)
        x_ctx_cat = np.zeros((batch_size, n_ctx, self.max_cat), dtype=np.int64)
        ctx_cat_mask = np.zeros((batch_size, n_ctx, self.max_cat), dtype=np.float32)
        y_ctx = np.zeros((batch_size, n_ctx), dtype=np.float32)

        x_qry_cont = np.zeros((batch_size, n_qry, self.max_cont), dtype=np.float32)
        qry_cont_mask = np.zeros((batch_size, n_qry, self.max_cont), dtype=np.float32)
        x_qry_cat = np.zeros((batch_size, n_qry, self.max_cat), dtype=np.int64)
        qry_cat_mask = np.zeros((batch_size, n_qry, self.max_cat), dtype=np.float32)
        y_qry = np.zeros((batch_size, n_qry), dtype=np.float32)

        for b in range(batch_size):
            d_cont = int(self.rng.integers(1, min(12, self.max_cont) + 1))
            d_cat = int(self.rng.integers(0, min(4, self.max_cat) + 1))
            cat_cards = [int(self.rng.integers(2, min(8, self.max_cat_vocab) + 1)) for _ in range(d_cat)]

            X_c = self.rng.uniform(0.0, 1.0, size=(n_total, d_cont)).astype(np.float32)
            X_cat = np.zeros((n_total, d_cat), dtype=np.int64)
            for k, card in enumerate(cat_cards):
                X_cat[:, k] = self.rng.integers(1, card + 1, size=n_total)

            fn = self.sample_function(d_cont, cat_cards)
            y_clean, noise_sigma = fn(X_c, X_cat)

            y_min, y_max = float(np.min(y_clean)), float(np.max(y_clean))
            span = max(y_max - y_min, 1e-6)
            y_norm = 0.1 + 0.8 * (y_clean - y_min) / span
            y_noisy = y_norm + self.rng.normal(0.0, 1.0, size=n_total) * noise_sigma

            # Occasional random missingness in optional dimensions (teaches missing-mask handling)
            c_mask = np.ones((n_total, d_cont), dtype=np.float32)
            if d_cont >= 3 and self.rng.random() < 0.2:
                drop_mask = self.rng.random(size=(n_total, d_cont)) < 0.08
                c_mask[drop_mask] = 0.0
                X_c[drop_mask] = 0.0

            x_ctx_cont[b, :, :d_cont] = X_c[:n_ctx]
            ctx_cont_mask[b, :, :d_cont] = c_mask[:n_ctx]
            x_qry_cont[b, :, :d_cont] = X_c[n_ctx:]
            qry_cont_mask[b, :, :d_cont] = c_mask[n_ctx:]

            if d_cat > 0:
                x_ctx_cat[b, :, :d_cat] = X_cat[:n_ctx]
                ctx_cat_mask[b, :, :d_cat] = 1.0
                x_qry_cat[b, :, :d_cat] = X_cat[n_ctx:]
                qry_cat_mask[b, :, :d_cat] = 1.0

            y_ctx[b, :] = y_noisy[:n_ctx].astype(np.float32)
            y_qry[b, :] = y_norm[n_ctx:].astype(np.float32)

        return {
            "x_ctx_cont": x_ctx_cont,
            "ctx_cont_mask": ctx_cont_mask,
            "x_ctx_cat": x_ctx_cat,
            "ctx_cat_mask": ctx_cat_mask,
            "y_ctx": y_ctx,
            "x_qry_cont": x_qry_cont,
            "qry_cont_mask": qry_cont_mask,
            "x_qry_cat": x_qry_cat,
            "qry_cat_mask": qry_cat_mask,
            "y_qry": y_qry,
        }

    def sample_function(self, d_cont: int, cat_cards: List[int]):
        """Return a callable fn(X_cont [N, d_cont], X_cat [N, d_cat]) -> (y_raw, noise_sigma)."""
        # Sparsity: 30-50% of dims may be irrelevant when d_cont >= 4
        active_mask = np.ones(d_cont, dtype=float)
        if d_cont >= 4:
            n_inactive = int(self.rng.integers(1, max(2, d_cont // 2)))
            inactive_idx = self.rng.choice(d_cont, size=n_inactive, replace=False)
            active_mask[inactive_idx] = 0.0
            if np.sum(active_mask) < 1.0:
                active_mask[0] = 1.0

        active_dims = [i for i in range(d_cont) if active_mask[i] > 0.5]
        w_lin = self.rng.normal(0.0, 0.75, size=d_cont) * active_mask

        n_mech = int(self.rng.integers(1, 5))
        mechs = []
        for _ in range(n_mech):
            kind = int(self.rng.integers(0, 7))
            idx = int(self.rng.choice(active_dims))
            idx2 = int(self.rng.choice(active_dims)) if len(active_dims) >= 2 else idx
            amp = float(self.rng.uniform(0.4, 1.6)) * float(self.rng.choice([-1.0, 1.0]))
            p1 = float(self.rng.uniform(0.25, 0.80))
            p2 = float(self.rng.choice([3.0, 5.0, 7.0]))
            w = float(self.rng.uniform(0.03, 0.12))
            mechs.append((kind, idx, idx2, amp, p1, p2, w))

        # Categorical offsets + optional cat x cont interaction
        cat_tables = []
        cat_slopes = []
        for card in cat_cards:
            tbl = self.rng.normal(0.0, 0.55, size=card + 1)
            tbl[0] = 0.0
            cat_tables.append(tbl)
            slope_idx = int(self.rng.choice(active_dims))
            slopes = self.rng.normal(0.0, 0.45, size=card + 1)
            slopes[0] = 0.0
            cat_slopes.append((slope_idx, slopes))

        base_noise = float(self.rng.uniform(0.012, 0.045))
        het_dim = int(self.rng.choice(active_dims))
        het_coef = float(self.rng.uniform(0.0, 0.04))

        def _eval(X_c: np.ndarray, X_cat: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
            n = X_c.shape[0]
            y = X_c @ w_lin
            for kind, idx, idx2, amp, p1, p2, w in mechs:
                x = X_c[:, idx]
                if kind == 0:  # Hill saturation
                    y += amp * (np.power(np.maximum(x, 1e-4), p2) / (np.power(np.maximum(x, 1e-4), p2) + p1 ** p2))
                elif kind == 1:  # Thermal/threshold collapse
                    y -= abs(amp) / (1.0 + np.exp(-np.clip((x - p1) / w, -15, 15)))
                elif kind == 2:  # Interior quadratic optimum
                    y -= abs(amp) * np.square(x - p1) * 2.4
                elif kind == 3 and idx != idx2:  # Pairwise synergy
                    y += amp * (X_c[:, idx] - 0.5) * (X_c[:, idx2] - 0.5) * 2.5
                elif kind == 4:  # Substrate inhibition
                    y += abs(amp) * (x / (1.0 + x + 4.5 * x * x)) * 2.8
                elif kind == 5:  # Sharp step discontinuity
                    y += amp * 0.7 * (x > p1).astype(float)
                else:  # Smooth oscillatory / cosine modulation
                    y += amp * 0.45 * np.cos(np.pi * (x - p1) * 2.0)

            if X_cat is not None and len(cat_tables) > 0:
                for k, tbl in enumerate(cat_tables):
                    if k < X_cat.shape[1]:
                        ids = np.clip(X_cat[:, k], 0, len(tbl) - 1)
                        y += tbl[ids]
                        s_idx, slopes = cat_slopes[k]
                        y += slopes[ids] * (X_c[:, s_idx] - 0.5)

            sigma = base_noise + het_coef * np.square(X_c[:, het_dim] - 0.5) * 2.0
            return y, sigma

        return _eval
