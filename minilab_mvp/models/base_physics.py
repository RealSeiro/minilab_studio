"""Editable Base Physics Model and structural Edit Grammar."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln


@dataclass(frozen=True)
class EditSpec:
    """Specification of a candidate structural mechanism edit."""

    name: str
    kind: str  # "linear" or "hill"
    description: str
    hill_dim: int | None = None
    linear_fn: Callable[[np.ndarray], np.ndarray] | None = None
    extra_params: int = 0


EDIT_GRAMMAR: dict[str, EditSpec] = {
    "hill_x1": EditSpec(
        name="hill_x1",
        kind="hill",
        description="Hill saturation along x1: x1^8 / (x1^8 + K^8)",
        hill_dim=0,
    ),
    "hill_x2": EditSpec(
        name="hill_x2",
        kind="hill",
        description="Hill saturation along x2: x2^8 / (x2^8 + K^8)",
        hill_dim=1,
    ),
    "hill_x3": EditSpec(
        name="hill_x3",
        kind="hill",
        description="Hill saturation along x3: x3^8 / (x3^8 + K^8)",
        hill_dim=2,
    ),
    "interaction_x1_x2": EditSpec(
        name="interaction_x1_x2",
        kind="linear",
        description="Bilinear interaction x1 * x2",
        linear_fn=lambda X: X[:, 0] * X[:, 1],
    ),
    "interaction_x1_x3": EditSpec(
        name="interaction_x1_x3",
        kind="linear",
        description="Bilinear interaction x1 * x3",
        linear_fn=lambda X: X[:, 0] * X[:, 2],
    ),
    "interaction_x2_x3": EditSpec(
        name="interaction_x2_x3",
        kind="linear",
        description="Bilinear interaction x2 * x3",
        linear_fn=lambda X: X[:, 1] * X[:, 2],
    ),
    "cubic_x1": EditSpec(
        name="cubic_x1",
        kind="linear",
        description="Cubic term x1^3",
        linear_fn=lambda X: X[:, 0] ** 3,
    ),
    "exp_decay_x2": EditSpec(
        name="exp_decay_x2",
        kind="linear",
        description="Exponential decay exp(-3 * x2)",
        linear_fn=lambda X: np.exp(-3.0 * X[:, 1]),
    ),
}

HILL_K_BOUNDS = (0.25, 0.85)
HILL_K_GRID = (0.30, 0.40, 0.48, 0.55, 0.62, 0.70, 0.80)

_SAFE_MATH_FUNCS: dict[str, Callable[..., np.ndarray]] = {
    "exp": lambda a: np.exp(np.clip(a, -20.0, 20.0)),
    "log": lambda a: np.log(np.maximum(a, 1e-6)),
    "sqrt": lambda a: np.sqrt(np.maximum(a, 0.0)),
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "abs": np.abs,
    "clip": np.clip,
    "maximum": np.maximum,
    "minimum": np.minimum,
}


def _count_nontrivial_constants(expr: str) -> int:
    """Count nontrivial numeric constants in symbolic expression (capped at 2) for fair BIC penalty."""
    tree = ast.parse(str(expr).strip(), mode="eval")
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not any(np.isclose(val, trivial, atol=1e-9) for trivial in (0.0, 1.0, 2.0, -1.0)):
                count += 1
    return min(count, 2)


def safe_compile_expression(expr: str) -> Callable[[np.ndarray], np.ndarray]:
    """Safely compile an algebraic expression over x1, x2, x3 into a vectorized callable."""
    expr_clean = str(expr).strip()
    if not expr_clean or len(expr_clean) > 240:
        raise ValueError("Expression must be non-empty and at most 240 characters.")

    try:
        tree = ast.parse(expr_clean, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc

    def _eval_node(node: ast.AST, env: dict[str, np.ndarray]) -> np.ndarray | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, env)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError(f"Unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown identifier {node.id!r}; allowed: x1, x2, x3")
        if isinstance(node, ast.UnaryOp):
            val = _eval_node(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError(f"Unsupported unary operator {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, env)
            right = _eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                r_arr = np.asarray(right, dtype=float)
                r_safe = np.where(np.abs(r_arr) < 1e-6, np.where(r_arr >= 0.0, 1e-6, -1e-6), r_arr)
                return left / r_safe
            if isinstance(node.op, ast.Pow):
                l_arr = np.asarray(left, dtype=float)
                r_arr = np.asarray(right, dtype=float)
                if np.any(np.abs(r_arr) > 12.0):
                    raise ValueError("Exponent magnitude must be <= 12.")
                # Guard negative base with fractional power
                if not np.all(np.isclose(r_arr, np.round(r_arr))):
                    l_arr = np.maximum(l_arr, 0.0)
                out = np.power(l_arr, r_arr)
                return np.clip(out, -1e6, 1e6)
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
                raise ValueError("Only safe math functions (exp, log, sqrt, sin, cos, tanh, abs, clip, maximum, minimum) are allowed.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in symbolic expressions.")
            fn = _SAFE_MATH_FUNCS[node.func.id]
            args = [_eval_node(arg, env) for arg in node.args]
            return fn(*args)
        raise ValueError(f"Disallowed AST node {type(node).__name__}")

    def _validate(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _validate(node.body)
        elif isinstance(node, ast.Constant):
            if not (isinstance(node.value, (int, float)) and not isinstance(node.value, bool)):
                raise ValueError(f"Unsupported constant {node.value!r}")
        elif isinstance(node, ast.Name):
            if node.id not in ("x1", "x2", "x3"):
                raise ValueError(f"Unknown variable {node.id!r}")
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError(f"Unsupported unary operator {type(node.op).__name__}")
            _validate(node.operand)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise ValueError(f"Unsupported binary operator {type(node.op).__name__}")
            _validate(node.left)
            _validate(node.right)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS or node.keywords:
                raise ValueError("Invalid function call in expression.")
            for arg in node.args:
                _validate(arg)
        else:
            raise ValueError(f"Disallowed AST node {type(node).__name__}")

    _validate(tree)

    def compiled(X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        env = {"x1": X_arr[:, 0], "x2": X_arr[:, 1], "x3": X_arr[:, 2]}
        res = _eval_node(tree, env)
        arr = np.broadcast_to(np.asarray(res, dtype=float), (X_arr.shape[0],)).copy()
        return arr

    # Smoke-test on random domain probe to ensure finite and non-degenerate output
    probe = np.array(
        [
            [0.15, 0.25, 0.35],
            [0.45, 0.55, 0.65],
            [0.85, 0.20, 0.80],
            [0.75, 0.85, 0.25],
        ],
        dtype=float,
    )
    out = compiled(probe)
    if not np.all(np.isfinite(out)):
        raise ValueError("Expression produced NaN or Inf on [0, 1]^3 probe.")
    if float(np.std(out)) <= 1e-6:
        raise ValueError("Expression is constant on [0, 1]^3.")
    return compiled


def _student_t_logpdf(residuals: np.ndarray, scale: float, df: float) -> np.ndarray:
    c = (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
    )
    z2 = (residuals / scale) ** 2
    return c - 0.5 * (df + 1.0) * np.log1p(z2 / df)


def _gaussian_logpdf(residuals: np.ndarray, scale: float) -> np.ndarray:
    return -0.5 * np.log(2.0 * np.pi) - np.log(scale) - 0.5 * ((residuals / scale) ** 2)


class BasePhysicsModel:
    """Parametric base physics model with an extensible structural edit grammar."""

    BASE_DIM = 7  # [1, x1, x2, x3, x1^2, x2^2, x3^2]

    def __init__(
        self,
        active_edits: Iterable[str] = (),
        df: float = 3.0,
        scale: float = 0.12,
        ridge: float = 1e-4,
        dynamic_edits: dict[str, EditSpec] | None = None,
    ) -> None:
        self.dynamic_edits: dict[str, EditSpec] = dict(dynamic_edits) if dynamic_edits else {}
        specs = self.all_edit_specs()

        edits_tuple = tuple(active_edits)
        for name in edits_tuple:
            if name not in specs:
                raise ValueError(f"Unknown edit {name!r}; expected one of {list(specs)}")
        if len(set(edits_tuple)) != len(edits_tuple):
            raise ValueError(f"Duplicate edits in {edits_tuple!r}")

        self.active_edits: tuple[str, ...] = edits_tuple
        self.df = float(df)
        self.scale = float(scale)
        self.ridge = float(ridge)

        n_linear = self.BASE_DIM + len(self.active_edits)
        self.weights: np.ndarray = np.zeros(n_linear, dtype=float)
        self.hill_params: dict[str, float] = {
            e: 0.55 for e in self.active_edits if specs[e].kind == "hill"
        }
        self._is_fitted: bool = False

    def all_edit_specs(self) -> dict[str, EditSpec]:
        """Return merged catalog of built-in EDIT_GRAMMAR and instance dynamic edits."""
        merged = dict(EDIT_GRAMMAR)
        merged.update(self.dynamic_edits)
        return merged

    def register_dynamic_edit(
        self,
        name: str,
        expr: str,
        description: str = "",
    ) -> EditSpec:
        """Safely compile and register a dynamic symbolic edit on this model instance."""
        if name in EDIT_GRAMMAR:
            return EDIT_GRAMMAR[name]
        fn = safe_compile_expression(expr)
        extra_p = _count_nontrivial_constants(expr)
        spec = EditSpec(
            name=name,
            kind="linear",
            description=description or f"Dynamic symbolic edit: {expr}",
            linear_fn=fn,
            extra_params=extra_p,
        )
        self.dynamic_edits[name] = spec
        return spec

    @property
    def hill_edits(self) -> tuple[str, ...]:
        """Return active Hill edit names in deterministic order."""
        specs = self.all_edit_specs()
        return tuple(e for e in self.active_edits if specs[e].kind == "hill")

    @property
    def param_count(self) -> int:
        """Total effective parameter count (base linear + edit linear + Hill K + dynamic constants)."""
        specs = self.all_edit_specs()
        extra = sum(specs[e].extra_params for e in self.active_edits)
        return self.BASE_DIM + len(self.active_edits) + len(self.hill_edits) + extra

    def available_edits(self) -> list[str]:
        """Return candidate edits from grammar + dynamic edits not yet active in this model."""
        active = set(self.active_edits)
        return [name for name in self.all_edit_specs() if name not in active]

    def clone(self, ridge: float | None = None) -> BasePhysicsModel:
        """Create a copy of this model with identical edits and current parameter values."""
        copy = BasePhysicsModel(
            active_edits=self.active_edits,
            df=self.df,
            scale=self.scale,
            ridge=self.ridge if ridge is None else float(ridge),
            dynamic_edits=self.dynamic_edits,
        )
        copy.weights = self.weights.copy()
        copy.hill_params = dict(self.hill_params)
        copy._is_fitted = self._is_fitted
        return copy

    def clone_with_edit(self, edit_name: str, ridge: float | None = None) -> BasePhysicsModel:
        """Return a new BasePhysicsModel with `edit_name` appended to active_edits."""
        specs = self.all_edit_specs()
        if edit_name not in specs:
            raise ValueError(f"Unknown edit {edit_name!r}.")
        if edit_name in self.active_edits:
            raise ValueError(f"Edit {edit_name!r} is already active.")
        new_model = BasePhysicsModel(
            active_edits=self.active_edits + (edit_name,),
            df=self.df,
            scale=self.scale,
            ridge=self.ridge if ridge is None else float(ridge),
            dynamic_edits=self.dynamic_edits,
        )
        if self._is_fitted:
            new_model.weights[: len(self.weights)] = self.weights
            for k, v in self.hill_params.items():
                new_model.hill_params[k] = v
        return new_model

    def design_matrix(
        self,
        X: np.ndarray,
        hill_params: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Build the design matrix Phi(X) for base quadratic terms plus active edits."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        x1 = X_arr[:, 0]
        x2 = X_arr[:, 1]
        x3 = X_arr[:, 2]
        cols = [
            np.ones(X_arr.shape[0], dtype=float),
            x1,
            x2,
            x3,
            x1 ** 2,
            x2 ** 2,
            x3 ** 2,
        ]
        k_map = self.hill_params if hill_params is None else hill_params
        specs = self.all_edit_specs()
        for edit_name in self.active_edits:
            spec = specs[edit_name]
            if spec.kind == "linear":
                assert spec.linear_fn is not None
                cols.append(spec.linear_fn(X_arr))
            else:
                assert spec.hill_dim is not None
                xd = X_arr[:, spec.hill_dim]
                k_val = float(k_map.get(edit_name, 0.55))
                xd8 = xd ** 8
                cols.append(xd8 / (xd8 + k_val ** 8))
        return np.column_stack(cols)

    def _solve_weighted_ls(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        ridge: float,
    ) -> np.ndarray:
        """Solve (Phi^T W Phi + ridge * I_pen) theta = Phi^T W y."""
        p = Phi.shape[1]
        sqrt_w = np.sqrt(np.maximum(w, 1e-12))
        Phi_w = Phi * sqrt_w[:, None]
        y_w = y * sqrt_w

        if ridge <= 0.0:
            theta, _, _, _ = np.linalg.lstsq(Phi_w, y_w, rcond=1e-10)
            return theta

        reg = np.full(p, ridge, dtype=float)
        reg[0] = 0.0  # Do not shrink intercept
        A = Phi_w.T @ Phi_w + np.diag(reg)
        b = Phi_w.T @ y_w
        try:
            return np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(A, b, rcond=1e-10)
            return theta

    def _fit_linear_on_phi(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        base_weights: np.ndarray,
        likelihood: str,
        ridge: float,
    ) -> tuple[np.ndarray, float]:
        """Fit linear weights given precomputed design matrix Phi and return (weights, NLL)."""
        if likelihood == "gaussian":
            theta = self._solve_weighted_ls(Phi, y, base_weights, ridge=ridge)
            res = y - Phi @ theta
            nll = -float(np.sum(base_weights * _gaussian_logpdf(res, self.scale)))
            if ridge > 0.0:
                nll += 0.5 * ridge * float(np.sum(theta[1:] ** 2))
            return theta, nll

        # Student-t IRLS
        theta = self._solve_weighted_ls(Phi, y, base_weights, ridge=max(ridge, 1e-6))
        scale2 = self.scale ** 2
        for _ in range(15):
            res = y - Phi @ theta
            irls_w = (self.df + 1.0) / (self.df + (res ** 2) / scale2)
            total_w = base_weights * irls_w
            new_theta = self._solve_weighted_ls(Phi, y, total_w, ridge=ridge)
            if np.max(np.abs(new_theta - theta)) < 1e-5:
                theta = new_theta
                break
            theta = new_theta

        res = y - Phi @ theta
        nll = -float(np.sum(base_weights * _student_t_logpdf(res, self.scale, self.df)))
        if ridge > 0.0:
            nll += 0.5 * ridge * float(np.sum(theta[1:] ** 2))
        return theta, nll

    def _fit_linear_given_k(
        self,
        X: np.ndarray,
        y: np.ndarray,
        hill_params: dict[str, float],
        base_weights: np.ndarray,
        likelihood: str,
        ridge: float,
    ) -> tuple[np.ndarray, float]:
        """Fit linear weights for fixed Hill K values and return (weights, NLL)."""
        Phi = self.design_matrix(X, hill_params=hill_params)
        return self._fit_linear_on_phi(Phi, y, base_weights, likelihood, ridge)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
        likelihood: str = "student_t",
    ) -> BasePhysicsModel:
        """Fit parameters to (X, y) under Student-t or Gaussian likelihood via variable projection."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).ravel()
        n = len(y_arr)
        if n == 0:
            raise ValueError("Cannot fit BasePhysicsModel on empty dataset.")

        if sample_weights is None:
            base_w = np.ones(n, dtype=float)
        else:
            base_w = np.asarray(sample_weights, dtype=float).ravel()

        hill_names = self.hill_edits
        if not hill_names:
            theta, _ = self._fit_linear_given_k(
                X_arr,
                y_arr,
                hill_params={},
                base_weights=base_w,
                likelihood=likelihood,
                ridge=self.ridge,
            )
            self.weights = theta
            self._is_fitted = True
            return self

        # Variable projection over Hill K parameter(s) with precomputed non-Hill Phi columns
        best_k = {h: float(self.hill_params.get(h, 0.55)) for h in hill_names}
        Phi_buf = self.design_matrix(X_arr, hill_params=best_k)
        hill_col_and_xd8: dict[str, tuple[int, np.ndarray]] = {}
        specs = self.all_edit_specs()
        for idx, edit_name in enumerate(self.active_edits):
            spec = specs[edit_name]
            if spec.kind == "hill":
                assert spec.hill_dim is not None
                hill_col_and_xd8[edit_name] = (
                    self.BASE_DIM + idx,
                    X_arr[:, spec.hill_dim] ** 8,
                )

        def _eval_k_map(k_map: dict[str, float]) -> tuple[np.ndarray, float]:
            for h_name, (col_idx, xd8) in hill_col_and_xd8.items():
                k_val = float(k_map[h_name])
                Phi_buf[:, col_idx] = xd8 / (xd8 + k_val ** 8)
            return self._fit_linear_on_phi(
                Phi_buf, y_arr, base_w, likelihood=likelihood, ridge=self.ridge
            )

        best_theta, best_nll = _eval_k_map(best_k)
        for h_name in hill_names:
            for k_cand in HILL_K_GRID:
                trial_k = dict(best_k)
                trial_k[h_name] = k_cand
                theta, nll = _eval_k_map(trial_k)
                if nll < best_nll:
                    best_nll = nll
                    best_k = trial_k
                    best_theta = theta

        # Local bounded 1D scalar polish for each Hill K around its best grid value
        for h_name in hill_names:
            k_center = best_k[h_name]
            k_lo = max(HILL_K_BOUNDS[0], k_center - 0.10)
            k_hi = min(HILL_K_BOUNDS[1], k_center + 0.10)

            def _obj_1d(k_scalar: float, h: str = h_name) -> float:
                trial_k = dict(best_k)
                trial_k[h] = float(k_scalar)
                _, nll_val = _eval_k_map(trial_k)
                return nll_val

            res_1d = minimize_scalar(
                _obj_1d,
                bounds=(k_lo, k_hi),
                method="bounded",
                options={"maxiter": 10, "xatol": 1e-3},
            )
            if float(res_1d.fun) < best_nll:
                best_k[h_name] = float(res_1d.x)
                best_theta, best_nll = _eval_k_map(best_k)

        self.weights = best_theta.copy()
        self.hill_params = best_k
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict response y_hat(X) using the current fitted parameters."""
        Phi = self.design_matrix(X)
        return Phi @ self.weights

    def point_log_likelihood(
        self,
        X: np.ndarray,
        y: np.ndarray,
        df: float | None = None,
        scale: float | None = None,
        likelihood: str = "student_t",
    ) -> np.ndarray:
        """Return per-observation log-likelihood vector."""
        y_arr = np.asarray(y, dtype=float).ravel()
        mu = self.predict(X)
        res = y_arr - mu
        s = self.scale if scale is None else float(scale)
        nu = self.df if df is None else float(df)
        if likelihood == "gaussian":
            return _gaussian_logpdf(res, s)
        return _student_t_logpdf(res, s, nu)

    def log_likelihood(
        self,
        X: np.ndarray,
        y: np.ndarray,
        df: float | None = None,
        scale: float | None = None,
        likelihood: str = "student_t",
    ) -> float:
        """Return total log-likelihood over (X, y)."""
        return float(
            np.sum(
                self.point_log_likelihood(
                    X, y, df=df, scale=scale, likelihood=likelihood
                )
            )
        )

    def bic(
        self,
        X: np.ndarray,
        y: np.ndarray,
        df: float | None = None,
        scale: float | None = None,
        likelihood: str = "student_t",
    ) -> float:
        """Return Schwarz/BIC score (higher is better): logL - 0.5 * k * log(n)."""
        y_arr = np.asarray(y, dtype=float).ravel()
        n = max(len(y_arr), 1)
        ll = self.log_likelihood(X, y_arr, df=df, scale=scale, likelihood=likelihood)
        return ll - 0.5 * self.param_count * float(np.log(n))
