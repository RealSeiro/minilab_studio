"""Fast Loop residual models: Student-t Variational EM GP, Gaussian GP, and Zero baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def matern52_ard_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    lengthscales: np.ndarray,
    signal_var: float,
) -> np.ndarray:
    """Compute anisotropic Matérn-5/2 covariance matrix K(X1, X2)."""
    X1_scaled = X1 / lengthscales[None, :]
    X2_scaled = X2 / lengthscales[None, :]
    diff = X1_scaled[:, None, :] - X2_scaled[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-18))
    s5 = np.sqrt(5.0) * r
    return signal_var * (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)


def _safe_cholesky(A: np.ndarray) -> tuple[np.ndarray, bool]:
    """Compute lower Cholesky factor with adaptive diagonal jitter."""
    n = A.shape[0]
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            A_j = A + jitter * np.eye(n)
            return cho_factor(A_j, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue
    # Final eigendecomposition clip fallback
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-3)
    A_pd = (vecs * vals) @ vecs.T
    return cho_factor(A_pd, lower=True, check_finite=False)


class BaseResidualModel(ABC):
    """Modular interface for Fast Loop residual predictors."""

    @abstractmethod
    def fit(self, X: np.ndarray, r: np.ndarray) -> BaseResidualModel:
        """Fit residual model to inputs X and drift-corrected residuals r."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) predictions at X."""

    @abstractmethod
    def predict_with_cov(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, full_covariance) predictions at X."""

    @abstractmethod
    def reset(self) -> None:
        """Reset fitted state (called after structural revision)."""

    @abstractmethod
    def get_outlier_weights(self) -> np.ndarray:
        """Return per-observation precision weights lambda_i."""


class _BaseMaternGP(BaseResidualModel):
    """Shared Matérn-5/2 ARD GP machinery with optional Student-t variational EM."""

    def __init__(
        self,
        df: float = 3.0,
        noise_init: float = 0.10,
        prior_std: float = 0.30,
        use_student_t: bool = True,
    ) -> None:
        self.df = float(df)
        self.noise_init = float(noise_init)
        self.prior_std = float(prior_std)
        self.use_student_t = bool(use_student_t)

        self._X_train: np.ndarray | None = None
        self._r_train: np.ndarray | None = None
        self._lengthscales: np.ndarray | None = None
        self._signal_var: float = prior_std ** 2
        self._noise_std: float = noise_init
        self._lambdas: np.ndarray = np.empty(0, dtype=float)
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None

    def reset(self) -> None:
        self._X_train = None
        self._r_train = None
        self._lambdas = np.empty(0, dtype=float)
        self._cho = None
        self._alpha = None
        self._signal_var = self.prior_std ** 2
        self._noise_std = self.noise_init
        self._lengthscales = None

    def get_outlier_weights(self) -> np.ndarray:
        return self._lambdas.copy()

    def _run_variational_em(
        self,
        K: np.ndarray,
        r: np.ndarray,
        noise_var: float,
        n_iter: int = 8,
        init_lambdas: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, bool], np.ndarray]:
        """Run Scale-Mixture-of-Normals Variational EM given fixed kernel matrix K."""
        n = len(r)
        if init_lambdas is None:
            lambdas = np.ones(n, dtype=float)
        else:
            lambdas = np.asarray(init_lambdas, dtype=float).copy()
        k_diag = np.diag(K)

        if not self.use_student_t:
            Ky = K + np.diag(np.full(n, noise_var))
            cho = _safe_cholesky(Ky)
            alpha = cho_solve(cho, r, check_finite=False)
            return lambdas, cho, alpha

        nu = self.df
        cho = None
        alpha = None
        for _ in range(n_iter):
            eff_noise = noise_var / np.maximum(lambdas, 1e-4)
            Ky = K + np.diag(eff_noise)
            cho = _safe_cholesky(Ky)
            alpha = cho_solve(cho, r, check_finite=False)
            mu = K @ alpha
            K_inv_K = cho_solve(cho, K, check_finite=False)
            var = np.maximum(k_diag - np.sum(K * K_inv_K, axis=0), 1e-9)
            sq_err = (r - mu) ** 2 + var
            new_lambdas = (nu + 1.0) / (nu + sq_err / max(noise_var, 1e-8))
            if np.max(np.abs(new_lambdas - lambdas)) < 1e-4:
                lambdas = new_lambdas
                break
            lambdas = new_lambdas

        assert cho is not None and alpha is not None
        return lambdas, cho, alpha

    def _nlml_fixed_lambdas(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        r: np.ndarray,
        lambdas: np.ndarray,
    ) -> float:
        """Negative log marginal likelihood + weak priors holding precision weights fixed."""
        d = X.shape[1]
        log_sf = theta[0]
        log_ells = theta[1 : 1 + d]
        log_sn = theta[1 + d]

        sf2 = float(np.exp(2.0 * log_sf))
        ells = np.exp(log_ells)
        sn2 = float(np.exp(2.0 * log_sn))

        K = matern52_ard_kernel(X, X, ells, sf2)
        eff_noise = sn2 / np.maximum(lambdas, 1e-4)
        Ky = K + np.diag(eff_noise)
        cho = _safe_cholesky(Ky)
        alpha = cho_solve(cho, r, check_finite=False)

        L = cho[0]
        log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
        n = len(r)
        quad = float(r @ alpha)
        nll = 0.5 * quad + 0.5 * log_det + 0.5 * n * np.log(2.0 * np.pi)

        prior_pen = (
            0.5 * ((log_sf - np.log(max(self.prior_std, 0.25))) / 1.0) ** 2
            + 0.5 * float(np.sum(((log_ells - np.log(0.45)) / 0.8) ** 2))
            + 0.5 * ((log_sn - np.log(self.noise_init)) / 0.7) ** 2
        )
        return nll + prior_pen

    def fit(self, X: np.ndarray, r: np.ndarray) -> _BaseMaternGP:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        r_arr = np.asarray(r, dtype=float).ravel()
        if len(r_arr) == 0:
            self.reset()
            return self

        d = X_arr.shape[1]
        self._X_train = X_arr.copy()
        self._r_train = r_arr.copy()

        med = float(np.median(r_arr))
        mad_scale = max(1.4826 * float(np.median(np.abs(r_arr - med))), 0.15)
        sf_init = float(np.clip(mad_scale, 0.15, 2.0))
        noise_ub = 0.35 if self.use_student_t else 1.5
        bounds = (
            [(np.log(0.05), np.log(3.0))]
            + [(np.log(0.10), np.log(2.5))] * d
            + [(np.log(0.04), np.log(noise_ub))]
        )
        theta_opt = np.concatenate(
            [
                [np.log(sf_init)],
                np.full(d, np.log(0.45)),
                [np.log(self.noise_init)],
            ]
        )

        if self.use_student_t:
            lambdas = (self.df + 1.0) / (
                self.df + ((r_arr - med) / max(mad_scale, 0.25)) ** 2
            )
            if len(r_arr) >= 4:
                cho = None
                alpha = None
                for _ in range(3):
                    res = minimize(
                        self._nlml_fixed_lambdas,
                        x0=theta_opt,
                        args=(X_arr, r_arr, lambdas),
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": 20},
                    )
                    theta_opt = res.x
                    sf2 = float(np.exp(2.0 * theta_opt[0]))
                    ells = np.exp(theta_opt[1 : 1 + d])
                    sn2 = float(np.exp(2.0 * theta_opt[1 + d]))
                    K = matern52_ard_kernel(X_arr, X_arr, ells, sf2)
                    lambdas, cho, alpha = self._run_variational_em(
                        K, r_arr, sn2, n_iter=6, init_lambdas=lambdas
                    )
                assert cho is not None and alpha is not None
                self._signal_var = float(np.exp(2.0 * theta_opt[0]))
                self._lengthscales = np.exp(theta_opt[1 : 1 + d])
                self._noise_std = float(np.exp(theta_opt[1 + d]))
                self._lambdas = lambdas
                self._cho = cho
                self._alpha = alpha
                return self

            self._signal_var = float(np.exp(2.0 * theta_opt[0]))
            self._lengthscales = np.exp(theta_opt[1 : 1 + d])
            self._noise_std = float(np.exp(theta_opt[1 + d]))
            K = matern52_ard_kernel(X_arr, X_arr, self._lengthscales, self._signal_var)
            self._lambdas, self._cho, self._alpha = self._run_variational_em(
                K, r_arr, self._noise_std ** 2, n_iter=6, init_lambdas=lambdas
            )
            return self

        # Standard Gaussian GP
        lambdas = np.ones(len(r_arr), dtype=float)
        if len(r_arr) >= 4:
            res = minimize(
                self._nlml_fixed_lambdas,
                x0=theta_opt,
                args=(X_arr, r_arr, lambdas),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 25},
            )
            theta_opt = res.x

        self._signal_var = float(np.exp(2.0 * theta_opt[0]))
        self._lengthscales = np.exp(theta_opt[1 : 1 + d])
        self._noise_std = float(np.exp(theta_opt[1 + d]))
        K = matern52_ard_kernel(X_arr, X_arr, self._lengthscales, self._signal_var)
        self._lambdas, self._cho, self._alpha = self._run_variational_em(
            K, r_arr, self._noise_std ** 2, n_iter=1, init_lambdas=lambdas
        )
        return self

    def predict_with_cov(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_star = np.atleast_2d(np.asarray(X, dtype=float))
        m = X_star.shape[0]
        if self._X_train is None or self._cho is None or self._alpha is None or self._lengthscales is None:
            ells = np.full(X_star.shape[1], 0.45, dtype=float)
            cov = matern52_ard_kernel(X_star, X_star, ells, self.prior_std ** 2)
            return np.zeros(m, dtype=float), cov

        K_star = matern52_ard_kernel(X_star, self._X_train, self._lengthscales, self._signal_var)
        K_ss = matern52_ard_kernel(X_star, X_star, self._lengthscales, self._signal_var)
        mean = K_star @ self._alpha
        v = cho_solve(self._cho, K_star.T, check_finite=False)
        cov = K_ss - K_star @ v
        cov = 0.5 * (cov + cov.T)
        # Ensure positive diagonal
        diag_idx = np.diag_indices(m)
        cov[diag_idx] = np.maximum(cov[diag_idx], 1e-9)
        return mean, cov

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_star = np.atleast_2d(np.asarray(X, dtype=float))
        m = X_star.shape[0]
        if self._X_train is None or self._cho is None or self._alpha is None or self._lengthscales is None:
            return np.zeros(m, dtype=float), np.full(m, self.prior_std, dtype=float)

        K_star = matern52_ard_kernel(X_star, self._X_train, self._lengthscales, self._signal_var)
        mean = K_star @ self._alpha
        v = cho_solve(self._cho, K_star.T, check_finite=False)
        var = np.maximum(self._signal_var - np.sum(K_star.T * v, axis=0), 1e-9)
        return mean, np.sqrt(var)


class StudentTResidualGP(_BaseMaternGP):
    """Outlier-robust Fast Loop residual GP with Student-t likelihood via Variational EM."""

    def __init__(
        self,
        df: float = 3.0,
        noise_init: float = 0.10,
        prior_std: float = 0.30,
    ) -> None:
        super().__init__(df=df, noise_init=noise_init, prior_std=prior_std, use_student_t=True)


class GaussianResidualGP(_BaseMaternGP):
    """Standard Gaussian-likelihood Fast Loop residual GP (for ablation)."""

    def __init__(
        self,
        noise_init: float = 0.10,
        prior_std: float = 0.30,
        **_: object,
    ) -> None:
        super().__init__(df=3.0, noise_init=noise_init, prior_std=prior_std, use_student_t=False)


class ZeroResidualModel(BaseResidualModel):
    """No-op residual model returning zero mean and zero variance (for ablation)."""

    def fit(self, X: np.ndarray, r: np.ndarray) -> ZeroResidualModel:
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        m = X_arr.shape[0]
        return np.zeros(m, dtype=float), np.zeros(m, dtype=float)

    def predict_with_cov(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        m = X_arr.shape[0]
        return np.zeros(m, dtype=float), np.zeros((m, m), dtype=float)

    def reset(self) -> None:
        pass

    def get_outlier_weights(self) -> np.ndarray:
        return np.empty(0, dtype=float)


def create_residual_model(kind: str, **kwargs: object) -> BaseResidualModel:
    """Factory creating the configured Fast Loop residual model."""
    if kind == "student_t_gp":
        return StudentTResidualGP(
            df=float(kwargs.get("df", 3.0)),
            noise_init=float(kwargs.get("noise_init", 0.10)),
            prior_std=float(kwargs.get("prior_std", 0.30)),
        )
    if kind == "gaussian_gp":
        return GaussianResidualGP(
            noise_init=float(kwargs.get("noise_init", 0.10)),
            prior_std=float(kwargs.get("prior_std", 0.30)),
        )
    if kind == "zero":
        return ZeroResidualModel()
    raise ValueError(f"Unknown residual model kind {kind!r}.")
