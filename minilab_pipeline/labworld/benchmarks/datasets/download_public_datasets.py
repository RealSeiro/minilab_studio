"""Download verified public real HTE / materials / Olympus datasets into labworld/data/benchmarks/."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import urllib.request

BENCH_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks"

# Publicly hosted open-license chemistry & materials datasets (MIT / BSD / CC0 / Academic Open Data)
PUBLIC_SOURCES: Dict[str, Dict[str, str]] = {
    "olympus_benzylation.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_benzylation/data.csv",
        "citation": "Hase et al. Olympus Benchmark (MIT): Benzylation",
        "license": "MIT",
    },
    "olympus_fullerenes.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_fullerenes/data.csv",
        "citation": "Hase et al. Olympus Benchmark (MIT): Fullerenes OPV",
        "license": "MIT",
    },
    "olympus_alkox.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_alkox/data.csv",
        "citation": "Hase et al. Olympus Benchmark (MIT): Alkoxylation",
        "license": "MIT",
    },
    "olympus_hplc.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_hplc/data.csv",
        "citation": "Hase et al. Olympus Benchmark (MIT): HPLC",
        "license": "MIT",
    },
    "olympus_snar.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_snar/data.csv",
        "citation": "Hase et al. Olympus Benchmark (MIT): SnAr",
        "license": "MIT",
    },
    "olympus_crossed_barrel.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_crossed_barrel/data.csv",
        "citation": "Gongora et al. 2020 / Olympus (MIT): Crossed-Barrel 3D Print",
        "license": "MIT",
    },
    "olympus_perovskites.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_perovskites/data.csv",
        "citation": "Olympus Benchmark (MIT): Halide Perovskites",
        "license": "MIT",
    },
    "olympus_photo_pce10.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_photo_pce10/data.csv",
        "citation": "Olympus Benchmark (MIT): OPV PCE10",
        "license": "MIT",
    },
    "olympus_p3ht.csv": {
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/olympus/main/src/olympus/datasets/dataset_p3ht/data.csv",
        "citation": "Bash et al. 2021 / Olympus (MIT): P3HT/CNT",
        "license": "MIT",
    },
}


def download_all(out_dir: Path = BENCH_DATA_DIR, timeout_sec: float = 15.0) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    status: Dict[str, str] = {}
    for fname, meta in PUBLIC_SOURCES.items():
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 200:
            status[fname] = f"cached ({dest.stat().st_size} B)"
            continue
        try:
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "LabWorld-v4-Benchmark"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = resp.read()
            if len(data) < 100 or b"<html" in data[:200].lower():
                status[fname] = "skipped (invalid payload)"
                continue
            dest.write_bytes(data)
            status[fname] = f"downloaded ({len(data)} B)"
        except Exception as exc:
            status[fname] = f"failed ({type(exc).__name__}: {exc})"
    return status


if __name__ == "__main__":
    import json
    print(json.dumps(download_all(), indent=2))
