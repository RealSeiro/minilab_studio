"""4-Loop Mechanistic Evolution, Prior Engine, Conflict Gate, and Episodic Memory for LabWorld v4."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from labworld.domain.spec import DomainSpecV2, ObjectiveSpec
from .encoder import MixedInputEncoder


class LocalPriorConflictGate:
    """Computes local gate g(x) in [0, 0.85] balancing domain prior vs observed data."""

    def __init__(self, lengthscale: float = 0.38, prior_scale: float = 0.16) -> None:
        self.lengthscale = lengthscale
        self.prior_scale = prior_scale

    def compute_gate(
        self,
        X_qry: np.ndarray,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        prior_obs_mean: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        X_qry_2d = np.atleast_2d(np.asarray(X_qry, dtype=float))
        nq = X_qry_2d.shape[0]
        n_obs = len(y_obs)
        if n_obs == 0:
            return np.full(nq, 0.85, dtype=float), np.zeros(nq, dtype=float), 0.0

        X_obs_2d = np.atleast_2d(np.asarray(X_obs, dtype=float))
        err_sq = np.square(y_obs - prior_obs_mean)
        std_err_sq = err_sq / (self.prior_scale ** 2)
        global_conflict = float(np.mean(std_err_sq))
        global_trust = float(np.exp(-0.35 * max(0.0, global_conflict - 1.2) * min(1.0, n_obs / 6.0)))

        ell = self.lengthscale * np.sqrt(max(X_qry_2d.shape[1], 1) / 3.0)
        sq_dists = np.sum((X_qry_2d[:, None, :] - X_obs_2d[None, :, :]) ** 2, axis=-1)
        weights = np.exp(-0.5 * sq_dists / (ell ** 2))
        n_eff = np.sum(weights, axis=1)
        local_conflict = np.sum(weights * std_err_sq[None, :], axis=1) / (n_eff + 1e-6)

        data_decay = 1.0 / (1.0 + 0.65 * n_eff)
        conflict_suppression = np.exp(-0.9 * np.maximum(0.0, local_conflict - 1.1) * np.minimum(1.0, n_eff / 1.5))
        gate = np.clip(0.85 * global_trust * data_decay * conflict_suppression, 0.0, 0.85)
        return gate, local_conflict, global_conflict


@dataclass
class VariablePriorV4:
    name: str
    direction: str
    strength: float = 0.22
    optimum_norm: float = 0.5
    hazard_high_norm: Optional[float] = None


@dataclass
class DomainPriorV4:
    """Zero-shot prior over flat mixed features."""

    domain_id: str
    objective_name: str
    baseline_norm: float
    variable_priors: List[VariablePriorV4]

    def predict(self, X_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.atleast_2d(np.asarray(X_flat, dtype=float))
        n = X.shape[0]
        pred = np.full(n, self.baseline_norm, dtype=float)
        std = np.full(n, 0.18, dtype=float)
        for j, vp in enumerate(self.variable_priors):
            if j >= X.shape[1]:
                break
            xj = X[:, j]
            if vp.direction == "positive":
                pred += vp.strength * (xj - 0.5)
            elif vp.direction == "negative":
                pred -= vp.strength * (xj - 0.5)
            elif vp.direction == "optimum":
                pred += vp.strength * (0.25 - np.square(xj - vp.optimum_norm)) * 2.0
            elif vp.direction == "saturation":
                xn = np.power(np.clip(xj, 1e-4, 1.5), 3.0)
                pred += vp.strength * (xn / (xn + 0.45 ** 3) - 0.5)
            if vp.hazard_high_norm is not None:
                z = np.clip((xj - vp.hazard_high_norm) / 0.08, -15.0, 15.0)
                drop = 1.0 / (1.0 + np.exp(-z))
                pred -= 0.25 * drop
                std += 0.05 * drop
        return np.clip(pred, -0.2, 1.2), std

    def hazard_warnings(self, x_flat: np.ndarray) -> List[str]:
        warnings = []
        for j, vp in enumerate(self.variable_priors):
            if j < len(x_flat) and vp.hazard_high_norm is not None and x_flat[j] >= vp.hazard_high_norm - 0.05:
                warnings.append(f"[Prior] {vp.name} approaching upper hazard limit (norm={x_flat[j]:.2f}).")
        return warnings


class HeuristicPriorEngine:
    """Synthesizes DomainPriorV4 directly from VariableSpecV2 metadata (offline, zero API cost)."""

    @staticmethod
    def build_prior(domain: DomainSpecV2, objective: ObjectiveSpec, flat_names: List[str]) -> DomainPriorV4:
        var_map = {v.name: v for v in domain.variables}
        priors: List[VariablePriorV4] = []
        flip = -1.0 if objective.direction == "minimize" else 1.0
        for fname in flat_names:
            v = var_map.get(fname)
            if v is not None:
                d = v.expected_direction
                if d == "positive":
                    priors.append(VariablePriorV4(v.name, "positive" if flip > 0 else "negative", strength=0.20))
                elif d == "negative":
                    priors.append(VariablePriorV4(v.name, "negative" if flip > 0 else "positive", strength=0.20))
                elif d == "optimum":
                    priors.append(VariablePriorV4(v.name, "optimum", strength=0.22, optimum_norm=0.55))
                elif d == "saturation":
                    priors.append(VariablePriorV4(v.name, "saturation", strength=0.22))
                else:
                    priors.append(VariablePriorV4(v.name, "unknown", strength=0.0))
            else:
                priors.append(VariablePriorV4(fname, "unknown", strength=0.0))
        return DomainPriorV4(domain.domain_id, objective.name, baseline_norm=0.5, variable_priors=priors)


@dataclass
class SemanticRuleV4:
    rule_id: str
    description: str
    center_flat: np.ndarray
    radius: float
    mean_error: float
    support_count: int
    severity: float


class LabMemoryV4:
    """Episodic + Semantic Memory per objective over mixed flat features."""

    def __init__(self, flat_dim: int, flat_names: List[str], surprise_threshold: float = 1.65) -> None:
        self.flat_dim = flat_dim
        self.flat_names = flat_names
        self.surprise_threshold = surprise_threshold
        self.records: List[Dict[str, Any]] = []
        self.X_flat: List[np.ndarray] = []
        self.y_norm: List[float] = []
        self.semantic_rules: List[SemanticRuleV4] = []
        self._rule_counter = 0

    @property
    def n_obs(self) -> int:
        return len(self.y_norm)

    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.y_norm:
            return np.zeros((0, self.flat_dim), dtype=float), np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)
        return np.vstack(self.X_flat), np.array(self.y_norm, dtype=float), np.arange(1, len(self.y_norm) + 1, dtype=float)

    def add_episode(
        self,
        record: Dict[str, Any],
        x_flat: np.ndarray,
        y_norm_val: float,
        pred_mean_norm: Optional[float] = None,
        pred_std_norm: Optional[float] = None,
    ) -> Optional[SemanticRuleV4]:
        self.records.append(dict(record))
        self.X_flat.append(np.asarray(x_flat, dtype=float).reshape(-1))
        self.y_norm.append(float(y_norm_val))

        if pred_mean_norm is not None and pred_std_norm is not None:
            z = float((y_norm_val - pred_mean_norm) / max(pred_std_norm, 0.05))
            if abs(z) >= self.surprise_threshold:
                return self._update_rules(x_flat, y_norm_val - pred_mean_norm, abs(z))
        return None

    def _update_rules(self, x_flat: np.ndarray, err: float, sev: float) -> SemanticRuleV4:
        for rule in self.semantic_rules:
            dist = float(np.linalg.norm(x_flat - rule.center_flat))
            if dist <= rule.radius * 1.25 and (err * rule.mean_error > 0):
                n = rule.support_count + 1
                rule.center_flat = (rule.center_flat * rule.support_count + x_flat) / n
                rule.mean_error = (rule.mean_error * rule.support_count + err) / n
                rule.support_count = n
                rule.severity = max(rule.severity, sev)
                rule.radius = min(0.55, max(rule.radius, dist + 0.08))
                return rule

        self._rule_counter += 1
        top_dim = int(np.argmax(np.abs(x_flat - 0.5))) if len(x_flat) > 0 else 0
        fname = self.flat_names[top_dim] if top_dim < len(self.flat_names) else f"dim{top_dim}"
        kind = "below expectation" if err < 0 else "unexpected synergy"
        rule = SemanticRuleV4(
            rule_id=f"R{self._rule_counter:02d}",
            description=f"[R{self._rule_counter:02d}] Near {fname}={x_flat[top_dim]:.2f}: {kind} (err={err:+.2f})",
            center_flat=x_flat.copy(),
            radius=0.30,
            mean_error=float(err),
            support_count=1,
            severity=float(sev),
        )
        self.semantic_rules.append(rule)
        return rule

    def query_warnings(self, x_flat: np.ndarray) -> Tuple[List[str], float, float]:
        warnings: List[str] = []
        risk_boost = 0.0
        mean_shift = 0.0
        w_sum = 0.0
        for rule in self.semantic_rules:
            dist = float(np.linalg.norm(x_flat - rule.center_flat))
            if dist <= rule.radius:
                prox = 1.0 - dist / max(rule.radius, 1e-6)
                warnings.append(rule.description)
                risk_boost = max(risk_boost, 0.05 * prox / np.sqrt(rule.support_count))
                w = prox * min(1.0, rule.support_count / 2.0)
                mean_shift += w * 0.25 * rule.mean_error
                w_sum += w
        if w_sum > 1.0:
            mean_shift /= w_sum
        return warnings, float(risk_boost), float(mean_shift)


@dataclass
class MechanismTemplateV4:
    name: str
    family: str
    arity: int
    param_count: int
    prior_weight: float = 1.0
    discovered_domains: List[str] = field(default_factory=list)


@dataclass
class InstantiatedMechanismV4:
    template_name: str
    family: str
    var_indices: Tuple[int, ...]
    var_names: Tuple[str, ...]
    params: Dict[str, float]

    @property
    def label(self) -> str:
        vars_str = ",".join(self.var_names) if self.var_names else "step"
        return f"{self.template_name}({vars_str})"

    def evaluate(self, X_flat: np.ndarray, steps: Optional[np.ndarray] = None) -> np.ndarray:
        X = np.atleast_2d(X_flat)
        n = X.shape[0]
        if self.template_name == "cooperative_hill":
            x = np.clip(X[:, self.var_indices[0]], 0.0, 1.5)
            k = self.params.get("k", 0.5)
            hn = self.params.get("n", 4.0)
            xn = np.power(np.maximum(x, 1e-6), hn)
            return xn / (xn + np.power(max(k, 1e-3), hn))
        if self.template_name == "threshold_collapse":
            x = X[:, self.var_indices[0]]
            c = self.params.get("center", 0.72)
            w = max(self.params.get("width", 0.08), 0.02)
            return -1.0 / (1.0 + np.exp(-np.clip((x - c) / w, -20.0, 20.0)))
        if self.template_name == "quadratic_optimum":
            return -np.square(X[:, self.var_indices[0]] - self.params.get("center", 0.5))
        if self.template_name == "substrate_inhibition":
            x = np.clip(X[:, self.var_indices[0]], 0.0, 1.5)
            return x / (1.0 + x + self.params.get("b", 4.0) * np.square(x))
        if self.template_name == "pairwise_synergy":
            return (X[:, self.var_indices[0]] - 0.5) * (X[:, self.var_indices[1]] - 0.5)
        if self.template_name == "categorical_effect":
            # Binary indicator column representing a categorical level or interaction
            return X[:, self.var_indices[0]]
        if self.template_name == "temporal_drift":
            if steps is None:
                return np.zeros(n, dtype=float)
            return np.asarray(steps, dtype=float) / 50.0
        return np.zeros(n, dtype=float)


class MechanismBankV4:
    """Cross-domain mechanism bank including categorical effects."""

    DEFAULT_TEMPLATES = [
        MechanismTemplateV4("cooperative_hill", "saturation", 1, 2),
        MechanismTemplateV4("threshold_collapse", "collapse", 1, 2),
        MechanismTemplateV4("quadratic_optimum", "peak", 1, 1),
        MechanismTemplateV4("substrate_inhibition", "inhibition", 1, 1),
        MechanismTemplateV4("pairwise_synergy", "interaction", 2, 1),
        MechanismTemplateV4("categorical_effect", "categorical", 1, 1),
        MechanismTemplateV4("temporal_drift", "drift", 0, 1, 0.8),
    ]

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = Path(storage_path) if storage_path else None
        self.templates: Dict[str, MechanismTemplateV4] = {
            t.name: MechanismTemplateV4(t.name, t.family, t.arity, t.param_count, t.prior_weight, list(t.discovered_domains))
            for t in self.DEFAULT_TEMPLATES
        }
        if self.storage_path and self.storage_path.exists():
            try:
                data = json.loads(self.storage_path.read_text(encoding="utf-8"))
                for name, meta in data.items():
                    if name in self.templates:
                        self.templates[name].prior_weight = float(meta.get("prior_weight", 1.0))
                        self.templates[name].discovered_domains = list(meta.get("discovered_domains", []))
            except Exception:
                pass

    def record_discovery(self, template_name: str, domain_id: str) -> None:
        tpl = self.templates.get(template_name)
        if tpl is None:
            return
        if domain_id not in tpl.discovered_domains:
            tpl.discovered_domains.append(domain_id)
        tpl.prior_weight = min(2.8, 1.0 + 0.45 * len(tpl.discovered_domains))
        if self.storage_path:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            out = {
                k: {"prior_weight": v.prior_weight, "discovered_domains": v.discovered_domains}
                for k, v in self.templates.items()
            }
            self.storage_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    def get_prior_bonus(self, template_name: str) -> float:
        tpl = self.templates.get(template_name)
        return max(0.0, tpl.prior_weight - 1.0) if tpl else 0.0


class CrystallizedMechanisticWorldV4:
    """Linear + Crystallized Mechanistic Templates (continuous & categorical) + Matern Residual GP."""

    def __init__(self, domain_id: str, flat_names: List[str], bank: MechanismBankV4) -> None:
        self.domain_id = domain_id
        self.flat_names = flat_names
        self.bank = bank
        self.mechanisms: List[InstantiatedMechanismV4] = []
        self.coef_: Optional[np.ndarray] = None
        self.noise_std_: float = 0.08
        self.residual_gp: Optional[GaussianProcessRegressor] = None
        self.is_fitted: bool = False

    def _design_matrix(
        self,
        X_flat: np.ndarray,
        steps: Optional[np.ndarray] = None,
        extra_mech: Optional[InstantiatedMechanismV4] = None,
    ) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X_flat, dtype=float))
        n = X.shape[0]
        cols = [np.ones((n, 1), dtype=float), X]
        for m in self.mechanisms:
            cols.append(m.evaluate(X, steps)[:, None])
        if extra_mech is not None:
            cols.append(extra_mech.evaluate(X, steps)[:, None])
        return np.hstack(cols)

    @staticmethod
    def _adaptive_alpha(n: int, p: int, base_alpha: float = 2e-2) -> float:
        return float(max(base_alpha, 0.45 * (p / max(n, 1)) ** 2))

    @staticmethod
    def _fit_ridge(Phi: np.ndarray, y: np.ndarray, alpha: float = 2e-2) -> Tuple[np.ndarray, float]:
        n, p = Phi.shape
        reg = CrystallizedMechanisticWorldV4._adaptive_alpha(n, p, alpha) * np.eye(p)
        reg[0, 0] = 1e-6
        coef = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
        mse = float(np.mean((y - Phi @ coef) ** 2))
        return coef, mse

    @staticmethod
    def _loo_cv_mse(Phi: np.ndarray, y: np.ndarray, alpha: float = 2e-2) -> float:
        n, p = Phi.shape
        reg = CrystallizedMechanisticWorldV4._adaptive_alpha(n, p, alpha) * np.eye(p)
        reg[0, 0] = 1e-6
        inv = np.linalg.inv(Phi.T @ Phi + reg)
        H = Phi @ inv @ Phi.T
        pred = H @ y
        h_diag = np.clip(np.diag(H), 0.0, 0.98)
        return float(np.mean(((y - pred) / (1.0 - h_diag)) ** 2))

    def fit(self, X_flat: np.ndarray, y_norm: np.ndarray, steps: np.ndarray) -> None:
        if len(y_norm) < 4:
            self.is_fitted = False
            return
        Phi = self._design_matrix(X_flat, steps)
        self.coef_, mse = self._fit_ridge(Phi, y_norm)
        self.noise_std_ = float(np.clip(np.sqrt(mse), 0.025, 0.35))
        residuals = y_norm - Phi @ self.coef_
        if len(y_norm) >= 6:
            import warnings
            from sklearn.exceptions import ConvergenceWarning
            kernel = ConstantKernel(0.2, (1e-3, 5.0)) * Matern(
                length_scale=0.5, length_scale_bounds=(0.1, 3.0), nu=2.5
            ) + WhiteKernel(noise_level=max(mse * 0.5, 1e-4), noise_level_bounds=(1e-5, 0.2))
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=0, random_state=42)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    gp.fit(X_flat, residuals)
                self.residual_gp = gp
            except Exception:
                self.residual_gp = None
        else:
            self.residual_gp = None
        self.is_fitted = True

    def predict(self, X_flat: np.ndarray, steps: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        X = np.atleast_2d(np.asarray(X_flat, dtype=float))
        n = X.shape[0]
        if not self.is_fitted or self.coef_ is None:
            return np.full(n, 0.5, dtype=float), np.full(n, 0.28, dtype=float)
        Phi = self._design_matrix(X, steps)
        mean = Phi @ self.coef_
        std = np.full(n, self.noise_std_, dtype=float)
        if self.residual_gp is not None:
            rm, rs = self.residual_gp.predict(X, return_std=True)
            mean = mean + rm
            std = np.sqrt(np.maximum(rs ** 2, self.noise_std_ ** 2 * 0.25))
        return mean, np.clip(std, 0.03, 0.65)

    def try_crystallize(
        self, X_flat: np.ndarray, y_norm: np.ndarray, steps: np.ndarray, min_samples: int = 12, max_mechanisms: int = 3
    ) -> Optional[InstantiatedMechanismV4]:
        n = len(y_norm)
        if n < min_samples or len(self.mechanisms) >= max_mechanisms:
            return None
        Phi_base = self._design_matrix(X_flat, steps)
        base_loo = self._loo_cv_mse(Phi_base, y_norm)
        if base_loo < 1e-4:
            return None
        base_bic = n * np.log(max(base_loo, 1e-8)) + Phi_base.shape[1] * np.log(n)
        existing = {m.label for m in self.mechanisms}
        d = X_flat.shape[1]

        best_mech: Optional[InstantiatedMechanismV4] = None
        best_score = 0.0
        for tpl in self.bank.templates.values():
            bonus = self.bank.get_prior_bonus(tpl.name)
            cands = self._generate_candidates(tpl.name, d, X_flat, y_norm, steps)
            for cand in cands:
                if cand.label in existing:
                    continue
                Phi_cand = self._design_matrix(X_flat, steps, extra_mech=cand)
                cand_loo = self._loo_cv_mse(Phi_cand, y_norm)
                if (base_loo - cand_loo) / max(base_loo, 1e-8) < 0.12:
                    continue
                cand_bic = n * np.log(max(cand_loo, 1e-8)) + (Phi_cand.shape[1] + tpl.param_count * 0.5) * np.log(n)
                score = (base_bic - cand_bic) + 1.8 * bonus
                if score > 2.0 and score > best_score:
                    best_score = score
                    best_mech = cand

        if best_mech is not None:
            self.mechanisms.append(best_mech)
            self.fit(X_flat, y_norm, steps)
            self.bank.record_discovery(best_mech.template_name, self.domain_id)
        return best_mech

    def _generate_candidates(
        self, tpl_name: str, d: int, X_flat: np.ndarray, y_norm: np.ndarray, steps: np.ndarray
    ) -> List[InstantiatedMechanismV4]:
        out: List[InstantiatedMechanismV4] = []
        vnames = self.flat_names
        if tpl_name == "temporal_drift":
            return [InstantiatedMechanismV4("temporal_drift", "drift", (), (), {})]
        if tpl_name == "pairwise_synergy":
            cap = min(d, 8)
            for i in range(cap):
                for j in range(i + 1, cap):
                    out.append(InstantiatedMechanismV4("pairwise_synergy", "interaction", (i, j), (vnames[i], vnames[j]), {}))
            return out
        if tpl_name == "categorical_effect":
            for j, fn in enumerate(vnames):
                if "=" in fn:
                    out.append(InstantiatedMechanismV4("categorical_effect", "categorical", (j,), (fn,), {}))
            return out
        for j in range(min(d, 10)):
            if "=" in vnames[j]:
                continue
            if tpl_name == "quadratic_optimum":
                best_c = 0.5
                def _obj(c: float, idx: int = j) -> float:
                    m = InstantiatedMechanismV4("quadratic_optimum", "peak", (idx,), (vnames[idx],), {"center": c})
                    return self._loo_cv_mse(self._design_matrix(X_flat, steps, m), y_norm)
                res = minimize_scalar(_obj, bounds=(0.15, 0.85), method="bounded", options={"maxiter": 8})
                best_c = float(res.x)
                out.append(InstantiatedMechanismV4("quadratic_optimum", "peak", (j,), (vnames[j],), {"center": round(best_c, 3)}))
            elif tpl_name == "threshold_collapse":
                for c in (0.60, 0.72, 0.84):
                    out.append(InstantiatedMechanismV4("threshold_collapse", "collapse", (j,), (vnames[j],), {"center": c, "width": 0.08}))
            elif tpl_name == "cooperative_hill":
                out.append(InstantiatedMechanismV4("cooperative_hill", "saturation", (j,), (vnames[j],), {"k": 0.50, "n": 4.0}))
            elif tpl_name == "substrate_inhibition":
                out.append(InstantiatedMechanismV4("substrate_inhibition", "inhibition", (j,), (vnames[j],), {"b": 4.0}))
        return out
