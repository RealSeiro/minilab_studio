"""Unified BenchmarkDataset Loaders for Real Public Scientific & Autonomous Lab Datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from labworld.domain.spec import DomainSpecV2, ObjectiveSpec, VariableSpecV2
from .download_public_datasets import BENCH_DATA_DIR, PUBLIC_SOURCES


@dataclass
class BenchmarkDataset:
    dataset_id: str
    spec: DomainSpecV2
    records: List[Dict[str, Any]]
    targets: List[Dict[str, float]]
    source_citation: str
    license_info: str
    is_real: bool = True


def _dataframe_to_benchmark(
    dataset_id: str,
    name: str,
    description: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    smiles_cols: set[str],
    citation: str,
    license_info: str,
    max_rows: int = 800,
    seed: int = 42,
) -> BenchmarkDataset:
    df_clean = df.dropna(subset=feature_cols + [target_col]).copy()
    if len(df_clean) > max_rows:
        df_clean = df_clean.sample(n=max_rows, random_state=seed)

    variables: List[VariableSpecV2] = []
    for col in feature_cols:
        if col in smiles_cols:
            choices = sorted(df_clean[col].astype(str).unique().tolist())
            variables.append(VariableSpecV2(col, "smiles", choices=choices, default=choices[0]))
        elif pd.api.types.is_numeric_dtype(df_clean[col]):
            vals = df_clean[col].astype(float)
            lo, hi = float(vals.min()), float(vals.max())
            if hi <= lo:
                hi = lo + 1.0
            variables.append(VariableSpecV2(col, "continuous", lo, hi, default=float(vals.median())))
        else:
            choices = sorted(df_clean[col].astype(str).unique().tolist())
            variables.append(VariableSpecV2(col, "categorical", choices=choices, default=choices[0]))

    y_vals = df_clean[target_col].astype(float).to_numpy()
    y_lo, y_hi = float(np.min(y_vals)), float(np.max(y_vals))
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0
    obj = ObjectiveSpec(target_col, "maximize", range_low=y_lo, range_high=y_hi)

    spec = DomainSpecV2(
        domain_id=dataset_id,
        name=name,
        description=description,
        variables=variables,
        objectives=[obj],
        metadata={"is_real_benchmark": True},
    )
    records = [{col: row[col] for col in feature_cols} for _, row in df_clean.iterrows()]
    targets = [{target_col: float(val)} for val in y_vals]
    return BenchmarkDataset(dataset_id, spec, records, targets, citation, license_info, is_real=True)


def _try_load_olympus_csv(path: Path, dataset_id: str, meta: Dict[str, str]) -> BenchmarkDataset | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.shape[1] < 2 or len(df) < 30:
            return None
        # Olympus CSVs sometimes have headers or headerless float columns
        if all(str(c).replace(".", "", 1).replace("-", "", 1).isdigit() for c in df.columns):
            df = pd.read_csv(path, header=None)
            cols = [f"x{i}" for i in range(df.shape[1] - 1)] + ["target"]
            df.columns = cols
        feat_cols = list(df.columns[:-1])
        target_col = str(df.columns[-1])
        return _dataframe_to_benchmark(
            dataset_id=dataset_id,
            name=f"Real Public ({dataset_id})",
            description=meta["citation"],
            df=df,
            feature_cols=feat_cols,
            target_col=target_col,
            smiles_cols=set(),
            citation=meta["citation"],
            license_info=meta["license"],
        )
    except Exception:
        return None


def load_all_real_benchmark_datasets(root_dir: Path | None = None) -> List[BenchmarkDataset]:
    """Load all locally available real public scientific datasets (target >= 8)."""
    ws_root = root_dir or Path(__file__).resolve().parents[3]
    out: List[BenchmarkDataset] = []

    # 1. Owned real HTE dataset: Shields et al. Nature 2021 Direct Arylation
    da_path = ws_root / "labworld-mvp" / "data" / "direct_arylation_nature2021.csv"
    if da_path.exists():
        df_da = pd.read_csv(da_path)
        out.append(
            _dataframe_to_benchmark(
                dataset_id="direct_arylation_nature2021",
                name="Shields et al. 2021 Direct Arylation (Real HTE)",
                description="Pd-catalyzed direct arylation HTE (Nature 2021, 1,728 real reactions).",
                df=df_da,
                feature_cols=["Base_SMILES", "Ligand_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"],
                target_col="yield",
                smiles_cols={"Base_SMILES", "Ligand_SMILES", "Solvent_SMILES"},
                citation="Shields et al., Nature 2021",
                license_info="MIT",
            )
        )

    # 2..10 Downloaded public HTE & Olympus datasets
    for fname, meta in PUBLIC_SOURCES.items():
        p = BENCH_DATA_DIR / fname
        if not p.exists():
            continue
        did = fname.replace(".csv", "")
        if fname == "buchwald_hartwig_hte.csv":
            df = pd.read_csv(p)
            target = "yield" if "yield" in df.columns else str(df.columns[-1])
            feats = [c for c in df.columns if c != target][:6]
            out.append(_dataframe_to_benchmark(did, "Ahneman 2018 Buchwald-Hartwig", meta["citation"], df, feats, target, set(), meta["citation"], meta["license"]))
        elif fname == "suzuki_miyaura_perera.csv":
            df = pd.read_csv(p)
            target = "yield" if "yield" in df.columns else str(df.columns[-1])
            feats = [c for c in df.columns if c != target][:6]
            out.append(_dataframe_to_benchmark(did, "Perera 2018 Suzuki-Miyaura", meta["citation"], df, feats, target, set(), meta["citation"], meta["license"]))
        else:
            ds = _try_load_olympus_csv(p, did, meta)
            if ds is not None:
                out.append(ds)

    return out
