"""Download real Wet-Lab HTE dataset (Shields et al., Nature 2021 Direct Arylation)."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/b-shields/edbo/master/experiments/data/"
    "direct_arylation/experiment_index.csv"
)
DEFAULT_OUT = Path(__file__).resolve().parent / "direct_arylation_nature2021.csv"


def ensure_dataset(out_path: Path = DEFAULT_OUT, force: bool = False) -> Path:
    """Download the Direct Arylation CSV if not already present."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force and out_path.stat().st_size > 1024:
        return out_path
    urllib.request.urlretrieve(DATASET_URL, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Direct Arylation Nature 2021 CSV.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = ensure_dataset(Path(args.out), force=args.force)
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"Downloaded: {path} ({len(lines) - 1} rows)")
    print(f"Header: {lines[0].strip()}")
    if len(lines) > 1:
        print(f"Sample row 1: {lines[1].strip()}")


if __name__ == "__main__":
    main()
