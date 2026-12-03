"""LabWorldV4: 5-World Adaptive Scientific Ensemble (Prior + PFN v3 + ARD-GP + ExtraTrees + Mechanistic) + Conformal CI90."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np
from scipy.special import erf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from labworld.domain.spec import DomainSpecV2, ObjectiveSpec
from .encoder import MixedEncodedBatch, MixedInputEncoder
from .mechanisms import (
    CrystallizedMechanisticWorldV4,
    DomainPriorV4,
    HeuristicPriorEngine,
    LabMemoryV4,
    LocalPriorConflictGate,
    MechanismBankV4,
)
from .pfn_v3 import PretrainedLabPFNv3


def _norm_cdf(z: float) -> float:
    return float(0.5 * (1.0 + erf(z / np.sqrt(2.0))))


@dataclass
class ObjectivePrediction:
    name: str
    unit: str
    mean_raw: float
    std_raw: float
    mean_norm: float
    std_norm: float
    epistemic_std_norm: float
    aleatoric_std_norm: float
    ci90_raw: Tuple[float, float]
    local_prior_gate: float
    prior_mean_raw: float
    data_mean_raw: float
    world_disagreement_norm: float
    calib_quantile_z: float
    world_weights: Dict[str, float] = field(default_factory=dict)
    active_mechanisms: List[str] = field(default_factory=list)


@dataclass
class WorldPredictionV4:
    """Unified multi-objective + constraint + honesty prediction from LabWorldV4."""

    objectives: Dict[str, ObjectivePrediction]
    primary: ObjectivePrediction
    verdict: str
    verdict_reason: str
    constraint_violation_prob: float
    violated_constraints: List[str] = field(default_factory=list)
    safety_warnings: List[str] = field(default_factory=list)
    attributions: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class _SingleObjectiveSurrogate:
    """Adaptive 5-World Surrogate (Prior, PFN v3, ARD-GP, ExtraTrees, Mechanistic) + Conformal CI90."""

    WORLD_NAMES = ("prior_guided", "in_context_pfn", "ard_gp", "forest", "mechanistic")

    def __init__(
        self,
        domain: DomainSpecV2,
        objective: ObjectiveSpec,
        encoder: MixedInputEncoder,
        pfn: PretrainedLabPFNv3,
        bank: MechanismBankV4,
    ) -> None:
        self.domain = domain
        self.objective = objective
        self.encoder = encoder
        self.pfn = pfn
        self.bank = bank
        self.prior: DomainPriorV4 = HeuristicPriorEngine.build_prior(domain, objective, encoder.flat_names)
        self.memory = LabMemoryV4(encoder.flat_dim, encoder.flat_names)
        self.conflict_gate = LocalPriorConflictGate()
        self.mechanistic = CrystallizedMechanisticWorldV4(domain.domain_id, encoder.flat_names, bank)

        self._ard_gp: Optional[GaussianProcessRegressor] = None
        self._forest: Optional[ExtraTreesRegressor] = None

        self._world_ll_sum: Dict[str, float] = {k: 0.0 for k in self.WORLD_NAMES}
        self._world_ll_cnt: Dict[str, float] = {k: 0.0 for k in self.WORLD_NAMES}
        self._nonconformity_z: List[float] = []
        self._covered_flags: List[float] = []
        self._sq_errors_raw: List[float] = []
        self._abs_errors_raw: List[float] = []
        self._last_global_conflict: float = 0.0
        self._obs_mixed_cache: Optional[MixedEncodedBatch] = None

    def _fit_nonparametric_experts(self, X_flat: np.ndarray, y_norm: np.ndarray) -> None:
        n, d = X_flat.shape
        if n < 5:
            self._ard_gp = None
            self._forest = None
            return

        # Expert 3: Per-dimension ARD Matern-5/2 GP (excels on smooth continuous surfaces)
        ls_init = np.ones(d, dtype=float) * 0.6
        kernel = ConstantKernel(1.0, (1e-3, 10.0)) * Matern(
            length_scale=ls_init, length_scale_bounds=(0.05, 10.0), nu=2.5
        ) + WhiteKernel(noise_level=0.02, noise_level_bounds=(1e-5, 0.5))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=42)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(X_flat, y_norm)
            self._ard_gp = gp
        except Exception:
            self._ard_gp = None

        # Expert 4: ExtraTrees Ensemble (excels on discrete categorical / SMILES / step-threshold landscapes)
        if n >= 6:
            et = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=2, random_state=42)
            try:
                et.fit(X_flat, y_norm)
                self._forest = et
            except Exception:
                self._forest = None

    def _get_weights(self, n_obs: int) -> Dict[str, float]:
        if n_obs < 4:
            return {
                "prior_guided": 0.45,
                "in_context_pfn": 0.55,
                "ard_gp": 0.0,
                "forest": 0.0,
                "mechanistic": 0.0,
            }
        scores: Dict[str, float] = {}
        for k in self.WORLD_NAMES:
            if self._world_ll_cnt[k] > 0.2:
                # Mean predictive log-likelihood per evaluated step (fair across worlds entering at different N!)
                scores[k] = self._world_ll_sum[k] / self._world_ll_cnt[k]
            else:
                scores[k] = -0.5

        scores["prior_guided"] -= 0.12 * min(n_obs, 25)
        if self._ard_gp is None:
            scores["ard_gp"] = -1e9
        if self._forest is None:
            scores["forest"] = -1e9
        if not self.mechanistic.is_fitted:
            scores["mechanistic"] = -1e9
        elif len(self.mechanistic.mechanisms) > 0:
            scores["mechanistic"] += 0.25

        vals = np.array([scores[k] for k in self.WORLD_NAMES], dtype=float)
        # Sharp posterior over mean log-likelihoods (temp=0.25 in mean-LL units)
        probs = np.exp(np.clip((vals - np.max(vals)) / 0.25, -30.0, 0.0))
        probs /= np.sum(probs)
        return {k: float(p) for k, p in zip(self.WORLD_NAMES, probs)}

    @property
    def conformal_z(self) -> float:
        """Finite-sample conformal quantile targeting 88-93% prediction interval coverage."""
        scores = self._nonconformity_z[-45:]
        n = len(scores)
        if n < 5:
            return 1.55
        sorted_s = np.sort(np.asarray(scores, dtype=float))
        # Exact 90th percentile index with gentle finite-sample correction
        q_level = min(0.95, (n + 0.5) * 0.90 / n)
        q_idx = min(n - 1, max(0, int(np.ceil(q_level * n)) - 1))
        q_emp = float(sorted_s[q_idx])
        w_emp = min(1.0, (n - 3) / 10.0)
        return float(np.clip(w_emp * q_emp + (1.0 - w_emp) * 1.55, 0.65, 2.90))

    def _predict_components_batch(
        self, X_flat: np.ndarray, enc_qry: MixedEncodedBatch
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        nq = X_flat.shape[0]
        X_obs_flat, y_obs, _ = self.memory.get_arrays()
        p_mean, p_std = self.prior.predict(X_flat)

        if len(y_obs) > 0 and self._obs_mixed_cache is not None:
            pfn_mean, pfn_std = self.pfn.predict(self._obs_mixed_cache, y_obs, enc_qry)
            prior_obs_mean, _ = self.prior.predict(X_obs_flat)
            gate, local_conflict, global_conflict = self.conflict_gate.compute_gate(
                X_flat, X_obs_flat, y_obs, prior_obs_mean
            )
            self._last_global_conflict = global_conflict
            res_obs = y_obs - prior_obs_mean
            res_mean, res_std = self.pfn.predict(self._obs_mixed_cache, res_obs, enc_qry)
            pg_mean = gate * p_mean + (1.0 - gate) * (p_mean + res_mean)
            pg_mean = np.where(gate < 0.15, pfn_mean, pg_mean)
            pg_std = np.sqrt((gate * p_std) ** 2 + ((1.0 - gate) * res_std) ** 2 + 1e-4)
        else:
            pfn_mean, pfn_std = self.pfn.predict(enc_qry, y_obs, enc_qry)
            gate = np.full(nq, 0.85, dtype=float)
            local_conflict = np.zeros(nq, dtype=float)
            pg_mean, pg_std = p_mean, p_std

        if self._ard_gp is not None:
            gp_mean, gp_std = self._ard_gp.predict(X_flat, return_std=True)
            gp_std = np.clip(gp_std, 0.015, 0.65)
        else:
            gp_mean, gp_std = pfn_mean, pfn_std

        if self._forest is not None:
            X_f32 = np.ascontiguousarray(X_flat, dtype=np.float32)
            tree_preds = np.vstack([t.tree_.predict(X_f32).reshape(-1) for t in self._forest.estimators_])
            rf_mean = np.mean(tree_preds, axis=0)
            rf_std = np.clip(np.std(tree_preds, axis=0) + 0.02, 0.02, 0.65)
        else:
            rf_mean, rf_std = pfn_mean, pfn_std

        q_steps = np.full(nq, float(self.memory.n_obs + 1), dtype=float)
        mech_mean, mech_std = self.mechanistic.predict(X_flat, steps=q_steps)

        return {
            "prior_raw": (p_mean, p_std),
            "prior_guided": (pg_mean, pg_std),
            "in_context_pfn": (pfn_mean, pfn_std),
            "ard_gp": (gp_mean, gp_std),
            "forest": (rf_mean, rf_std),
            "mechanistic": (mech_mean, mech_std),
            "gate": (gate, local_conflict),
        }

    def predict_batch(
        self, X_flat: np.ndarray, enc_qry: MixedEncodedBatch
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        comps = self._predict_components_batch(X_flat, enc_qry)
        weights = self._get_weights(self.memory.n_obs)
        w_arr = np.array([weights[k] for k in self.WORLD_NAMES], dtype=float)
        means = np.vstack([comps[k][0] for k in self.WORLD_NAMES])
        stds = np.vstack([comps[k][1] for k in self.WORLD_NAMES])

        ens_mean_norm = np.sum(w_arr[:, None] * means, axis=0)
        within_var = np.sum(w_arr[:, None] * (stds ** 2), axis=0)
        between_var = np.sum(w_arr[:, None] * ((means - ens_mean_norm[None, :]) ** 2), axis=0)
        ens_std_norm = np.maximum(0.015, np.sqrt(within_var + 0.65 * between_var))

        span = max(self.objective.range_high - self.objective.range_low, 1e-12)
        mean_raw = self.objective.range_low + ens_mean_norm * span
        std_raw = ens_std_norm * span
        ci_half_raw = self.conformal_z * std_raw

        extras = {
            "gate": comps["gate"][0],
            "local_conflict": comps["gate"][1],
            "disagreement": np.sqrt(between_var),
            "prior_mean_raw": self.objective.range_low + comps["prior_raw"][0] * span,
            "data_mean_raw": self.objective.range_low + comps["in_context_pfn"][0] * span,
            "within_std": np.sqrt(within_var),
        }
        return mean_raw, std_raw, ens_mean_norm, ens_std_norm, ci_half_raw, extras

    def predict_single(self, x_flat: np.ndarray, enc_qry: MixedEncodedBatch) -> Tuple[ObjectivePrediction, float, List[str]]:
        mean_raw, std_raw, mean_norm, std_norm, _, ex = self.predict_batch(x_flat[None, :], enc_qry)
        mem_warnings, mem_boost, mem_shift = self.memory.query_warnings(x_flat)
        prior_warnings = self.prior.hazard_warnings(x_flat)

        span = max(self.objective.range_high - self.objective.range_low, 1e-12)
        m_norm = float(mean_norm[0] + mem_shift)
        s_norm = float(max(0.015, np.sqrt(std_norm[0] ** 2 + mem_boost ** 2)))
        m_raw = self.objective.range_low + m_norm * span
        s_raw = s_norm * span
        z_c = self.conformal_z
        half_raw = z_c * s_raw

        aleatoric_norm = float(min(s_norm * 0.65, self.mechanistic.noise_std_ if self.mechanistic.is_fitted else 0.035))
        epistemic_norm = float(np.sqrt(max(s_norm ** 2 - aleatoric_norm ** 2, 0.0)))

        opred = ObjectivePrediction(
            name=self.objective.name,
            unit=self.objective.unit,
            mean_raw=float(m_raw),
            std_raw=float(s_raw),
            mean_norm=m_norm,
            std_norm=s_norm,
            epistemic_std_norm=epistemic_norm,
            aleatoric_std_norm=aleatoric_norm,
            ci90_raw=(float(m_raw - half_raw), float(m_raw + half_raw)),
            local_prior_gate=float(ex["gate"][0]),
            prior_mean_raw=float(ex["prior_mean_raw"][0]),
            data_mean_raw=float(ex["data_mean_raw"][0]),
            world_disagreement_norm=float(ex["disagreement"][0]),
            calib_quantile_z=z_c,
            world_weights=self._get_weights(self.memory.n_obs),
            active_mechanisms=[m.label for m in self.mechanistic.mechanisms],
        )
        return opred, float(ex["local_conflict"][0]), (mem_warnings + prior_warnings)

    def observe(
        self,
        record: Dict[str, Any],
        x_flat: np.ndarray,
        enc_single: MixedEncodedBatch,
        y_raw: float,
    ) -> None:
        y_norm = self.objective.normalize(y_raw)
        pred_before: Optional[ObjectivePrediction] = None
        if self.memory.n_obs >= 2:
            pred_before, _, _ = self.predict_single(x_flat, enc_single)
            err_raw = float(y_raw) - pred_before.mean_raw
            self._sq_errors_raw.append(err_raw * err_raw)
            self._abs_errors_raw.append(abs(err_raw))
            lo, hi = pred_before.ci90_raw
            self._covered_flags.append(1.0 if (lo <= float(y_raw) <= hi) else 0.0)
            z_nonconf = abs(y_norm - pred_before.mean_norm) / max(pred_before.std_norm, 0.015)
            self._nonconformity_z.append(float(min(z_nonconf, 5.0)))

            comps = self._predict_components_batch(x_flat[None, :], enc_single)
            for k in self.WORLD_NAMES:
                if k == "ard_gp" and self._ard_gp is None:
                    continue
                if k == "forest" and self._forest is None:
                    continue
                if k == "mechanistic" and not self.mechanistic.is_fitted:
                    continue
                m = float(comps[k][0][0])
                s = max(float(comps[k][1][0]), 0.025)
                # Proper CRPS / Gaussian log-score without count-bias across worlds
                ll = -0.5 * np.log(2.0 * np.pi * s * s) - 0.5 * min(((y_norm - m) / s) ** 2, 16.0)
                self._world_ll_sum[k] = 0.90 * self._world_ll_sum[k] + float(ll)
                self._world_ll_cnt[k] = 0.90 * self._world_ll_cnt[k] + 1.0

        self.memory.add_episode(
            record,
            x_flat,
            y_norm,
            pred_before.mean_norm if pred_before else None,
            pred_before.std_norm if pred_before else None,
        )
        self._obs_mixed_cache = self.encoder.encode_mixed(self.memory.records)

        X_arr, y_arr, t_arr = self.memory.get_arrays()
        self._fit_nonparametric_experts(X_arr, y_arr)
        self.mechanistic.fit(X_arr, y_arr, t_arr)
        if self.memory.n_obs >= 12 and (self.memory.n_obs % 6 == 0 or self.memory.n_obs == 12):
            self.mechanistic.try_crystallize(X_arr, y_arr, t_arr)

    def honesty_metrics(self) -> Dict[str, Any]:
        n = len(self._covered_flags)
        return {
            "n_eval": n,
            "ci90_coverage": round(float(np.mean(self._covered_flags)), 3) if n > 0 else None,
            "rmse_raw": round(float(np.sqrt(np.mean(self._sq_errors_raw))), 4) if n > 0 else None,
            "mae_raw": round(float(np.mean(self._abs_errors_raw)), 4) if n > 0 else None,
            "conformal_z": round(self.conformal_z, 3),
            "world_weights": {k: round(v, 3) for k, v in self._get_weights(self.memory.n_obs).items()},
            "mechanisms": [m.label for m in self.mechanistic.mechanisms],
        }


class LabWorldV4:
    """Universal Multi-Objective Mixed-Type World Model v4."""

    def __init__(
        self,
        domain: DomainSpecV2,
        pfn: Optional[PretrainedLabPFNv3] = None,
        bank: Optional[MechanismBankV4] = None,
    ) -> None:
        self.domain = domain
        self.encoder = MixedInputEncoder(domain)
        self.pfn = pfn or PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=180)
        self.bank = bank or MechanismBankV4()
        self.surrogates: Dict[str, _SingleObjectiveSurrogate] = {
            obj.name: _SingleObjectiveSurrogate(domain, obj, self.encoder, self.pfn, self.bank)
            for obj in domain.objectives
        }

    @property
    def n_obs(self) -> int:
        primary = self.domain.primary_objective.name
        return self.surrogates[primary].memory.n_obs

    def observe(self, record: Dict[str, Any], outcomes: Dict[str, float]) -> None:
        clean_rec, errs = self.domain.validate_record(record, coerce=True, strict_keys=False)
        if errs:
            return
        x_flat = self.encoder.to_flat_numeric([clean_rec])[0]
        enc = self.encoder.encode_mixed([clean_rec])
        for obj_name, surr in self.surrogates.items():
            if obj_name in outcomes and outcomes[obj_name] is not None:
                try:
                    surr.observe(clean_rec, x_flat, enc, float(outcomes[obj_name]))
                except (TypeError, ValueError):
                    continue

    def observe_batch(self, records: Sequence[Dict[str, Any]], outcomes_list: Sequence[Dict[str, float]]) -> None:
        """Fast K-fold calibrated batch ingestion (for CSV imports & initial training splits)."""
        n = len(records)
        if n == 0:
            return
        if n < 8:
            for r, o in zip(records, outcomes_list):
                self.observe(r, o)
            return

        cleaned = [self.domain.validate_record(r, coerce=True, strict_keys=False)[0] for r in records]
        X_flat = self.encoder.to_flat_numeric(cleaned)
        k_folds = min(5, n // 2)
        indices = np.arange(n)

        for obj in self.domain.objectives:
            surr = self.surrogates[obj.name]
            valid_mask = [i for i, o in enumerate(outcomes_list) if obj.name in o and o[obj.name] is not None]
            if len(valid_mask) < 8:
                for i in valid_mask:
                    surr.observe(cleaned[i], X_flat[i], self.encoder.encode_mixed([cleaned[i]]), float(outcomes_list[i][obj.name]))
                continue

            sub_recs = [cleaned[i] for i in valid_mask]
            sub_X = X_flat[valid_mask]
            sub_y_raw = np.array([float(outcomes_list[i][obj.name]) for i in valid_mask], dtype=float)
            sub_y_norm = np.array([obj.normalize(v) for v in sub_y_raw], dtype=float)

            # First pass: K-fold out-of-sample evaluation to score all 5 worlds fairly
            fold_ids = np.arange(len(sub_recs)) % k_folds
            for f in range(k_folds):
                tr_m = fold_ids != f
                va_m = fold_ids == f
                if not np.any(va_m) or np.sum(tr_m) < 5:
                    continue
                tmp = _SingleObjectiveSurrogate(self.domain, obj, self.encoder, self.pfn, self.bank)
                for r_i, xf_i, yn_i in zip([sub_recs[j] for j in np.where(tr_m)[0]], sub_X[tr_m], sub_y_norm[tr_m]):
                    tmp.memory.add_episode(r_i, xf_i, float(yn_i))
                tmp._obs_mixed_cache = self.encoder.encode_mixed(tmp.memory.records)
                X_tr, y_tr, t_tr = tmp.memory.get_arrays()
                tmp._fit_nonparametric_experts(X_tr, y_tr)
                tmp.mechanistic.fit(X_tr, y_tr, t_tr)

                va_recs = [sub_recs[j] for j in np.where(va_m)[0]]
                va_enc = self.encoder.encode_mixed(va_recs)
                comps = tmp._predict_components_batch(sub_X[va_m], va_enc)
                y_va = sub_y_norm[va_m]
                for k in tmp.WORLD_NAMES:
                    if k == "ard_gp" and tmp._ard_gp is None:
                        continue
                    if k == "forest" and tmp._forest is None:
                        continue
                    if k == "mechanistic" and not tmp.mechanistic.is_fitted:
                        continue
                    m_arr = comps[k][0]
                    s_arr = np.maximum(comps[k][1], 0.025)
                    lls = -0.5 * np.log(2.0 * np.pi * s_arr * s_arr) - 0.5 * np.minimum(((y_va - m_arr) / s_arr) ** 2, 16.0)
                    surr._world_ll_sum[k] += float(np.sum(lls))
                    surr._world_ll_cnt[k] += float(len(lls))

            # Second pass: using learned ensemble weights, compute exact out-of-fold conformal nonconformity scores!
            for f in range(k_folds):
                tr_m = fold_ids != f
                va_m = fold_ids == f
                if not np.any(va_m) or np.sum(tr_m) < 5:
                    continue
                tmp = _SingleObjectiveSurrogate(self.domain, obj, self.encoder, self.pfn, self.bank)
                tmp._world_ll_sum = dict(surr._world_ll_sum)
                tmp._world_ll_cnt = dict(surr._world_ll_cnt)
                for r_i, xf_i, yn_i in zip([sub_recs[j] for j in np.where(tr_m)[0]], sub_X[tr_m], sub_y_norm[tr_m]):
                    tmp.memory.add_episode(r_i, xf_i, float(yn_i))
                tmp._obs_mixed_cache = self.encoder.encode_mixed(tmp.memory.records)
                X_tr, y_tr, t_tr = tmp.memory.get_arrays()
                tmp._fit_nonparametric_experts(X_tr, y_tr)
                tmp.mechanistic.fit(X_tr, y_tr, t_tr)

                va_recs = [sub_recs[j] for j in np.where(va_m)[0]]
                va_enc = self.encoder.encode_mixed(va_recs)
                _, _, m_n, s_n, _, _ = tmp.predict_batch(sub_X[va_m], va_enc)
                z_nc = np.minimum(np.abs(sub_y_norm[va_m] - m_n) / np.maximum(s_n, 0.015), 5.0)
                surr._nonconformity_z.extend(z_nc.tolist())

            # Finally populate full memory & fit all experts ONCE on full dataset
            for r_i, xf_i, yn_i in zip(sub_recs, sub_X, sub_y_norm):
                surr.memory.add_episode(r_i, xf_i, float(yn_i))
            surr._obs_mixed_cache = self.encoder.encode_mixed(surr.memory.records)
            X_all, y_all, t_all = surr.memory.get_arrays()
            surr._fit_nonparametric_experts(X_all, y_all)
            surr.mechanistic.fit(X_all, y_all, t_all)
            if len(sub_recs) >= 12:
                surr.mechanistic.try_crystallize(X_all, y_all, t_all)

    def _constraint_violation_prob(self, record: Dict[str, Any]) -> Tuple[float, List[str]]:
        if not self.domain.constraints:
            return 0.0, []
        violated: List[str] = []
        probs: List[float] = []
        for c in self.domain.constraints:
            ok, msg = c.is_satisfied(record)
            if not ok:
                violated.append(msg)
            if c.kind == "forbidden_combo":
                probs.append(0.0 if ok else 1.0)
            elif c.kind in ("linear_inequality", "range_guard"):
                total = 0.0
                scale = 0.0
                for vn, coef in c.coefficients.items():
                    try:
                        total += float(coef) * float(record.get(vn, 0.0))
                        scale += abs(float(coef))
                    except (TypeError, ValueError):
                        pass
                tol = max(abs(c.rhs) * 0.03, scale * 0.02, 1e-4)
                probs.append(_norm_cdf((total - c.rhs) / tol))
        combined = float(1.0 - np.prod([1.0 - p for p in probs])) if probs else 0.0
        return float(np.clip(combined, 0.0, 1.0)), violated

    def predict(self, record: Dict[str, Any], include_attributions: bool = True) -> WorldPredictionV4:
        clean_rec, _ = self.domain.validate_record(record, coerce=True, strict_keys=False)
        x_flat = self.encoder.to_flat_numeric([clean_rec])[0]
        enc = self.encoder.encode_mixed([clean_rec])

        obj_preds: Dict[str, ObjectivePrediction] = {}
        max_conflict = 0.0
        all_warnings: List[str] = []
        for obj in self.domain.objectives:
            opred, lconf, warns = self.surrogates[obj.name].predict_single(x_flat, enc)
            obj_preds[obj.name] = opred
            max_conflict = max(max_conflict, lconf)
            all_warnings.extend(warns)

        primary = obj_preds[self.domain.primary_objective.name]
        c_prob, violated = self._constraint_violation_prob(clean_rec)
        is_safe, safety_warns, safety_blocks = self.domain.check_safety(clean_rec)
        safety_msgs = list(safety_warns) + [f"[BLOCK] {b}" for b in safety_blocks]

        if not is_safe or c_prob > 0.5 or violated:
            verdict = "CONSTRAINT_VIOLATION"
            verdict_reason = "; ".join(violated + safety_blocks) or f"Constraint violation risk {c_prob:.0%}."
        elif max_conflict > 2.2:
            verdict = "PRIOR_CONFLICT"
            verdict_reason = f"Local prior conflicts with lab data (conflict={max_conflict:.2f}); prioritizing observed data."
        elif primary.std_norm > 0.17 or primary.world_disagreement_norm > 0.09 or len(all_warnings) > 0:
            verdict = "VERIFY_IN_LAB"
            verdict_reason = (
                f"Uncertainty std_norm={primary.std_norm:.3f} (disagreement={primary.world_disagreement_norm:.3f}); "
                f"verify physically."
            )
        else:
            verdict = "TRUST_VIRTUAL"
            verdict_reason = f"High-confidence calibrated virtual prediction (CI90 half-width={(primary.ci90_raw[1]-primary.ci90_raw[0])/2:.3g})."

        attributions: Dict[str, float] = {}
        if include_attributions:
            attributions = self._compute_attributions(clean_rec, primary.mean_raw)

        return WorldPredictionV4(
            objectives=obj_preds,
            primary=primary,
            verdict=verdict,
            verdict_reason=verdict_reason,
            constraint_violation_prob=c_prob,
            violated_constraints=violated,
            safety_warnings=safety_msgs,
            attributions=attributions,
            warnings=list(dict.fromkeys(all_warnings)),
        )

    def _compute_attributions(self, record: Dict[str, Any], pred_mean_raw: float) -> Dict[str, float]:
        base_rec = self.domain.default_record()
        perturbs: List[Dict[str, Any]] = []
        vnames: List[str] = []
        for v in self.domain.variables:
            r = dict(record)
            r[v.name] = base_rec[v.name]
            perturbs.append(r)
            vnames.append(v.name)
        if not perturbs:
            return {}
        X_flat = self.encoder.to_flat_numeric(perturbs)
        enc = self.encoder.encode_mixed(perturbs)
        primary_surr = self.surrogates[self.domain.primary_objective.name]
        base_means, _, _, _, _, _ = primary_surr.predict_batch(X_flat, enc)
        return {vn: round(float(pred_mean_raw - bm), 4) for vn, bm in zip(vnames, base_means)}

    def predict_batch(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        cleaned = [self.domain.validate_record(r, coerce=True, strict_keys=False)[0] for r in records]
        X_flat = self.encoder.to_flat_numeric(cleaned)
        enc = self.encoder.encode_mixed(cleaned)

        per_obj: Dict[str, Dict[str, np.ndarray]] = {}
        for obj in self.domain.objectives:
            m_raw, s_raw, m_norm, s_norm, ci_half, ex = self.surrogates[obj.name].predict_batch(X_flat, enc)
            per_obj[obj.name] = {
                "mean_raw": m_raw,
                "std_raw": s_raw,
                "mean_norm": m_norm,
                "std_norm": s_norm,
                "ci_half_raw": ci_half,
                "disagreement": ex["disagreement"],
                "gate": ex["gate"],
            }
        c_probs = np.array([self._constraint_violation_prob(r)[0] for r in cleaned], dtype=float)
        return {
            "records": cleaned,
            "X_flat": X_flat,
            "per_objective": per_obj,
            "constraint_violation_prob": c_probs,
        }

    def get_honesty_metrics(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain.domain_id,
            "n_obs": self.n_obs,
            "objectives": {name: s.honesty_metrics() for name, s in self.surrogates.items()},
        }
