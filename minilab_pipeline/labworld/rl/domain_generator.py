"""Procedural Scientific Domain Generator with 50:50 Semantic-Aligned / Counter-Intuitive Curriculum."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple
import numpy as np

from labworld.domain.spec import ConstraintSpec, DomainSpecV2, ObjectiveSpec, VariableSpecV2
from labworld.world_model.pfn_prior import ExpandedScientificPriorSampler

_DISCIPLINES = [
    {
        "tag": "catalysis",
        "title_prefixes": ["Pd-Catalyzed Cross-Coupling", "Photocatalytic Hydrogenation", "Electrochemical CO2 Reduction", "Asymmetric Hydroformylation"],
        "cont_vars": [
            ("React_Temp", 30.0, 180.0, "C", "optimum"),
            ("Catalyst_MolPct", 0.1, 5.0, "mol%", "saturation"),
            ("Substrate_Conc", 0.05, 1.2, "M", "saturation"),
            ("Ligand_Equiv", 0.5, 4.0, "eq", "optimum"),
            ("Residence_Time", 5.0, 120.0, "min", "positive"),
            ("Water_Content", 0.0, 15.0, "vol%", "negative"),
        ],
        "cat_vars": [
            ("Solvent", ["DMF", "DMSO", "THF", "Toluene", "MeCN", "Dioxane"]),
            ("Base", ["K2CO3", "Cs2CO3", "Et3N", "KOtBu", "K3PO4"]),
            ("Ligand_Class", ["XPhos", "SPhos", "BINAP", "dppf", "PPh3"]),
        ],
        "objectives": [("Yield", "maximize", "%", 0.0, 100.0), ("Selectivity", "maximize", "%", 0.0, 100.0), ("Byproduct", "minimize", "%", 0.0, 40.0)],
    },
    {
        "tag": "materials",
        "title_prefixes": ["Solid-State Electrolyte Sintering", "Thin-Film Polymer Annealing", "Quantum Dot Synthesis", "MOF Solvothermal Growth"],
        "cont_vars": [
            ("Sinter_Temp", 100.0, 950.0, "C", "optimum"),
            ("Precursor_Ratio", 0.2, 2.5, "mol", "optimum"),
            ("Ramp_Rate", 1.0, 20.0, "C/min", "negative"),
            ("Doping_Fraction", 0.0, 0.35, "frac", "optimum"),
            ("Film_Thickness", 50.0, 600.0, "nm", "saturation"),
            ("Humidity_RH", 5.0, 65.0, "%", "negative"),
        ],
        "cat_vars": [
            ("Atmosphere", ["Ar", "N2", "Air", "O2"]),
            ("Precursor_Salt", ["Nitrate", "Acetate", "Chloride", "Alkoxide"]),
            ("Binder_Type", ["PVDF", "PTFE", "CMC", "PAA"]),
        ],
        "objectives": [("Conductivity", "maximize", "mS/cm", 0.0, 20.0), ("Defect_Density", "minimize", "a.u.", 0.0, 10.0)],
    },
    {
        "tag": "bioprocess",
        "title_prefixes": ["Recombinant Enzyme Fermentation", "Lipid Nanoparticle Formulation", "Cell-Free Protein Expression", "Biopolymer Hydrogel Crosslinking"],
        "cont_vars": [
            ("Culture_pH", 4.5, 8.5, "pH", "optimum"),
            ("Incubation_Temp", 20.0, 45.0, "C", "optimum"),
            ("Inducer_Conc", 0.05, 2.0, "mM", "saturation"),
            ("Feed_Rate", 0.5, 12.0, "mL/h", "saturation"),
            ("Dissolved_O2", 10.0, 80.0, "%", "positive"),
            ("Ionic_Strength", 10.0, 300.0, "mM", "optimum"),
        ],
        "cat_vars": [
            ("Buffer_System", ["PBS", "Tris", "HEPES", "MES", "Citrate"]),
            ("Cryoprotectant", ["Sucrose", "Trehalose", "Glycerol", "None"]),
            ("Surfactant", ["Tween20", "Poloxamer188", "TritonX", "None"]),
        ],
        "objectives": [("Titer", "maximize", "g/L", 0.0, 15.0), ("Aggregation", "minimize", "%", 0.0, 50.0)],
    },
    {
        "tag": "process",
        "title_prefixes": ["Continuous Microreactor Nitration", "Supercritical Extraction", "Membrane Separation", "Catalytic Pyrolysis"],
        "cont_vars": [
            ("Pressure_Bar", 1.0, 80.0, "bar", "positive"),
            ("Flow_Rate", 0.5, 25.0, "mL/min", "optimum"),
            ("Zone_Temp", 60.0, 350.0, "C", "optimum"),
            ("Feed_Ratio", 0.5, 5.0, "ratio", "optimum"),
            ("Recycle_Ratio", 0.0, 0.8, "frac", "saturation"),
            ("Catalyst_Bed_cm", 2.0, 20.0, "cm", "saturation"),
        ],
        "cat_vars": [
            ("Packing", ["GlassBeads", "Alumina", "Zeolite", "SiC"]),
            ("Carrier_Gas", ["N2", "He", "CO2", "H2"]),
        ],
        "objectives": [("Conversion", "maximize", "%", 0.0, 100.0), ("Energy_Cost", "minimize", "kJ/mol", 0.0, 200.0)],
    },
]


@dataclass
class ProceduralDomain:
    """One self-contained procedurally sampled experimental domain with ground-truth physics."""

    spec: DomainSpecV2
    oracle_fn: Callable[[Dict[str, Any], bool], Dict[str, float]]
    ground_truth_optimum_desirability: float
    curriculum_mode: str = "semantic_aligned"


class ProceduralDomainGenerator:
    """Generates infinite mixed domains balancing semantic intuition and counter-intuitive overrides."""

    def __init__(self, seed: int = 100) -> None:
        self.rng = np.random.default_rng(seed)
        self.prior_sampler = ExpandedScientificPriorSampler(seed=seed + 7)

    def _build_semantic_physics(
        self,
        directions: List[str],
        cat_cards: List[int],
    ) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Synthesize physics aligned with stated physical/chemical expected_direction cues."""
        d_cont = len(directions)
        inactive = set()
        if d_cont >= 4:
            n_sp = int(self.rng.integers(1, max(2, d_cont // 3)))
            inactive = set(int(i) for i in self.rng.choice(d_cont, size=n_sp, replace=False))

        centers = self.rng.uniform(0.40, 0.72, size=d_cont)
        amps = self.rng.uniform(0.35, 0.85, size=d_cont)
        cat_tables = [self.rng.normal(0.0, 0.45, size=c + 1) for c in cat_cards]
        for tbl in cat_tables:
            tbl[0] = 0.0
        base_noise = float(self.rng.uniform(0.015, 0.035))

        def _eval(X_c: np.ndarray, X_cat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            n = X_c.shape[0]
            y = np.zeros(n, dtype=float)
            for j, d_tag in enumerate(directions):
                if j in inactive:
                    continue
                x = X_c[:, j]
                a = amps[j]
                c = centers[j]
                if d_tag == "positive":
                    y += a * (x - 0.5)
                elif d_tag == "negative":
                    y -= a * (x - 0.5)
                elif d_tag == "optimum":
                    # Interior peak + high-value thermal/stress collapse if near upper edge
                    y += a * (0.25 - np.square(x - c)) * 2.5
                    if c > 0.55:
                        y -= 0.45 * a / (1.0 + np.exp(-np.clip((x - (c + 0.18)) / 0.06, -15, 15)))
                else:  # saturation (Hill curve)
                    xn = np.power(np.maximum(x, 1e-4), 4.0)
                    y += a * (xn / (xn + (0.45 ** 4)))
            if d_cont >= 2 and 0 not in inactive and 1 not in inactive:
                y += 0.35 * (X_c[:, 0] - 0.5) * (X_c[:, 1] - 0.5)
            for k, tbl in enumerate(cat_tables):
                if k < X_cat.shape[1]:
                    ids = np.clip(X_cat[:, k], 0, len(tbl) - 1)
                    y += tbl[ids]
            return y, np.full(n, base_noise, dtype=float)

        return _eval

    def sample_domain(self, idx: int = 0, curriculum_mode: str = "auto") -> ProceduralDomain:
        if curriculum_mode == "auto":
            mode = "semantic_aligned" if (idx % 2 == 0) else "counter_intuitive"
        elif curriculum_mode in ("semantic_aligned", "counter_intuitive"):
            mode = curriculum_mode
        else:
            raise ValueError(f"Unsupported curriculum_mode '{curriculum_mode}'.")

        disc = _DISCIPLINES[int(self.rng.integers(0, len(_DISCIPLINES)))]
        n_cont = int(self.rng.integers(2, min(7, len(disc["cont_vars"])) + 1))
        n_cat = int(self.rng.integers(0, min(3, len(disc["cat_vars"])) + 1))
        n_int = 1 if (n_cont + n_cat < 8 and self.rng.random() < 0.35) else 0

        cont_chosen_idx = self.rng.choice(len(disc["cont_vars"]), size=n_cont, replace=False)
        cat_chosen_idx = self.rng.choice(len(disc["cat_vars"]), size=n_cat, replace=False) if n_cat > 0 else []

        variables: List[VariableSpecV2] = []
        cat_maps: List[Tuple[str, Dict[str, int]]] = []
        cont_names: List[str] = []
        cont_dirs: List[str] = []

        for ci in cont_chosen_idx:
            name, lo, hi, unit, sem_dir = disc["cont_vars"][int(ci)]
            if mode == "semantic_aligned":
                direction = sem_dir
            else:
                # Counter-intuitive / agnostic cues so LLM must verify against observed data
                direction = str(self.rng.choice(["unknown", "positive", "negative", "optimum"]))
            variables.append(VariableSpecV2(name, "continuous", lo, hi, unit=unit, expected_direction=direction))
            cont_names.append(name)
            cont_dirs.append(sem_dir if mode == "semantic_aligned" else direction)

        if n_int == 1:
            variables.append(VariableSpecV2("Mix_Cycles", "integer", 1, 12, unit="cycles", expected_direction="saturation"))
            cont_names.append("Mix_Cycles")
            cont_dirs.append("saturation")

        for ki in cat_chosen_idx:
            cname, all_ch = disc["cat_vars"][int(ki)]
            k_sub = int(self.rng.integers(2, min(5, len(all_ch)) + 1))
            ch_sub = list(self.rng.choice(all_ch, size=k_sub, replace=False))
            variables.append(VariableSpecV2(cname, "categorical", choices=ch_sub, default=ch_sub[0]))
            cat_maps.append((cname, {val: i + 1 for i, val in enumerate(ch_sub)}))

        n_obj = 2 if (len(disc["objectives"]) >= 2 and self.rng.random() < 0.35) else 1
        obj_indices = self.rng.choice(len(disc["objectives"]), size=n_obj, replace=False)
        objectives: List[ObjectiveSpec] = []
        weights = [0.7, 0.3] if n_obj == 2 else [1.0]
        for w_i, oi in enumerate(obj_indices):
            oname, odir, ounit, olo, ohi = disc["objectives"][int(oi)]
            objectives.append(ObjectiveSpec(oname, odir, unit=ounit, range_low=olo, range_high=ohi, weight=weights[w_i]))

        constraints: List[ConstraintSpec] = []
        if len(cont_names) >= 2 and self.rng.random() < 0.55:
            v1 = next(v for v in variables if v.name == cont_names[0])
            v2 = next(v for v in variables if v.name == cont_names[1])
            c1 = 0.6 / max(v1.high - v1.low, 1e-6)
            c2 = 0.6 / max(v2.high - v2.low, 1e-6)
            rhs = 0.95 + c1 * v1.low + c2 * v2.low
            constraints.append(
                ConstraintSpec(
                    name="proc_budget_cap",
                    kind="linear_inequality",
                    coefficients={v1.name: round(c1, 5), v2.name: round(c2, 5)},
                    rhs=round(rhs, 5),
                    description=f"Combined {v1.name} and {v2.name} operational limit",
                )
            )

        title = str(self.rng.choice(disc["title_prefixes"]))
        did = f"proc_{disc['tag']}_{idx}_{int(self.rng.integers(1000, 9999))}"
        spec = DomainSpecV2(
            domain_id=did,
            name=f"{title} (#{idx})",
            description=f"Procedurally generated {disc['tag']} task ({mode}, {len(variables)} vars).",
            variables=variables,
            objectives=objectives,
            constraints=constraints,
            metadata={"procedural": True, "discipline": disc["tag"], "curriculum_mode": mode},
        )

        d_c = len(cont_names)
        cat_cards = [len(m) for _, m in cat_maps]
        if mode == "semantic_aligned":
            fn1 = self._build_semantic_physics(cont_dirs, cat_cards)
            if objectives[0].direction == "minimize":
                _raw_fn1 = fn1
                fn1 = lambda xc, xk: (-_raw_fn1(xc, xk)[0], _raw_fn1(xc, xk)[1])
        else:
            fn1 = self.prior_sampler.sample_function(d_c, cat_cards)
        fn2 = self.prior_sampler.sample_function(d_c, cat_cards) if n_obj == 2 else None

        probe = spec.sample_random(128, rng=self.rng, respect_constraints=False)
        Xc_p, Xk_p = _records_to_arrays(probe, variables, cont_names, cat_maps)
        y1_p, _ = fn1(Xc_p, Xk_p)
        y1_min, y1_span = float(np.min(y1_p)), max(float(np.max(y1_p) - np.min(y1_p)), 1e-4)
        y2_min, y2_span = 0.0, 1.0
        if fn2 is not None:
            y2_p, _ = fn2(Xc_p, Xk_p)
            y2_min, y2_span = float(np.min(y2_p)), max(float(np.max(y2_p) - np.min(y2_p)), 1e-4)

        oracle_rng = np.random.default_rng(int(self.rng.integers(1, 100000)))

        def _oracle(record: Dict[str, Any], noisy: bool = True) -> Dict[str, float]:
            Xc, Xk = _records_to_arrays([record], variables, cont_names, cat_maps)
            raw1, sig1 = fn1(Xc, Xk)
            n1 = (float(raw1[0]) - y1_min) / y1_span
            if noisy:
                n1 += float(oracle_rng.normal(0.0, sig1[0]))
            n1 = float(np.clip(n1, 0.02, 0.98))
            o1 = objectives[0]
            out = {o1.name: round(o1.denormalize(n1), 4)}

            if fn2 is not None and len(objectives) > 1:
                raw2, sig2 = fn2(Xc, Xk)
                n2 = 0.65 * ((float(raw2[0]) - y2_min) / y2_span) + 0.35 * (1.0 - n1)
                if noisy:
                    n2 += float(oracle_rng.normal(0.0, sig2[0]))
                n2 = float(np.clip(n2, 0.02, 0.98))
                o2 = objectives[1]
                out[o2.name] = round(o2.denormalize(n2), 4)
            return out

        valid_probe = spec.sample_random(200, rng=self.rng, respect_constraints=True)
        best_des = max(
            sum(o.weight * o.desirability(_oracle(r, noisy=False)[o.name]) for o in objectives)
            / max(sum(o.weight for o in objectives), 1e-6)
            for r in valid_probe
        )
        return ProceduralDomain(
            spec=spec,
            oracle_fn=_oracle,
            ground_truth_optimum_desirability=float(best_des),
            curriculum_mode=mode,
        )


def _records_to_arrays(
    records: List[Dict[str, Any]],
    variables: List[VariableSpecV2],
    cont_names: List[str],
    cat_maps: List[Tuple[str, Dict[str, int]]],
) -> Tuple[np.ndarray, np.ndarray]:
    var_map = {v.name: v for v in variables}
    Xc = np.zeros((len(records), len(cont_names)), dtype=np.float32)
    Xk = np.zeros((len(records), max(len(cat_maps), 1)), dtype=np.int64)
    for i, r in enumerate(records):
        for j, cn in enumerate(cont_names):
            v = var_map[cn]
            span = max(v.high - v.low, 1e-12)
            Xc[i, j] = float(np.clip((float(r.get(cn, v.resolved_default())) - v.low) / span, 0.0, 1.0))
        for k, (kname, cmap) in enumerate(cat_maps):
            Xk[i, k] = cmap.get(str(r.get(kname, "")), 1)
    return Xc, Xk
