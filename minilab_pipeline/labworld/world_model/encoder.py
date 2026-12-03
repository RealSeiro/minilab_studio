"""Mixed-type Input Encoder supporting continuous, integer, categorical, SMILES, and missing masks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from labworld.domain.spec import DomainSpecV2


def extract_smiles_descriptors(smiles: str) -> np.ndarray:
    """Zero-dependency 8D physicochemical & topological SMILES descriptors."""
    s = str(smiles or "").strip()
    if not s:
        return np.zeros(8, dtype=np.float32)

    heavy = sum(1 for ch in s if ch.isalpha() and ch not in ("H", "h"))
    heavy = max(heavy, 1)

    aromatic = sum(1 for ch in s if ch in ("c", "n", "o", "s", "p"))
    eneg = sum(1 for ch in s if ch in ("N", "O", "F", "n", "o"))
    coord = sum(1 for ch in s if ch in ("P", "S", "p", "s")) + s.count("Cl") + s.count("Br") + s.count("I")
    rings = sum(1 for ch in s if ch.isdigit()) / 2.0
    branches = s.count("(")
    unsat = s.count("=") + 2.0 * s.count("#")
    charges = s.count("+") + s.count("-") + 0.3 * s.count("[")

    return np.array(
        [
            np.log1p(heavy) / 4.0,
            aromatic / heavy,
            eneg / heavy,
            coord / heavy,
            min(rings / 5.0, 1.5),
            branches / heavy,
            unsat / heavy,
            min(charges / 4.0, 1.5),
        ],
        dtype=np.float32,
    )


@dataclass
class MixedEncodedBatch:
    """Fixed-width padded mixed representation for PFN v3."""

    x_cont: np.ndarray        # [N, max_cont] float32
    cont_mask: np.ndarray     # [N, max_cont] float32 (1.0 valid, 0.0 padded/missing)
    x_cat: np.ndarray         # [N, max_cat] int64 (1..vocab, 0 = padded/unknown)
    cat_mask: np.ndarray      # [N, max_cat] float32


class MixedInputEncoder:
    """Encodes arbitrary DomainSpecV2 records into (a) PFN v3 mixed tensors and (b) flat numeric vectors."""

    def __init__(
        self,
        domain: DomainSpecV2,
        max_cont: int = 16,
        max_cat: int = 6,
        max_cat_vocab: int = 32,
    ) -> None:
        self.domain = domain
        self.max_cont = max_cont
        self.max_cat = max_cat
        self.max_cat_vocab = max_cat_vocab

        self.cont_vars = [v for v in domain.variables if v.kind in ("continuous", "integer")]
        self.smiles_vars = [v for v in domain.variables if v.kind == "smiles"]
        self.cat_vars = [v for v in domain.variables if v.kind == "categorical"]

        # Build stable categorical choice -> 1-based token ID mapping
        self._cat_vocabs: Dict[str, Dict[str, int]] = {}
        for v in self.cat_vars:
            vocab = {c: min(i + 1, max_cat_vocab) for i, c in enumerate(v.choices)}
            self._cat_vocabs[v.name] = vocab

        # Flat feature names (continuous/int + SMILES descriptors compressed/expanded + one-hot cat)
        self.flat_names: List[str] = []
        for v in self.cont_vars:
            self.flat_names.append(v.name)
        for v in self.smiles_vars:
            for j in range(4):
                self.flat_names.append(f"{v.name}_sm{j}")
        for v in self.cat_vars:
            if v.choices:
                for c in v.choices[:12]:
                    self.flat_names.append(f"{v.name}={c}")
            else:
                self.flat_names.append(f"{v.name}_hash")

        self.flat_dim: int = max(len(self.flat_names), 1)

    @staticmethod
    def _compress_smiles_4d(smiles: str) -> np.ndarray:
        desc8 = extract_smiles_descriptors(smiles)
        # Compact 4D physical summary preserving size, electronics/aromaticity, coordination, steric/unsat
        return np.array(
            [
                float(np.clip(desc8[0], 0.0, 1.5)),
                float(np.clip(0.6 * desc8[1] + 0.4 * desc8[2], 0.0, 1.5)),
                float(np.clip(0.6 * desc8[3] + 0.4 * desc8[4], 0.0, 1.5)),
                float(np.clip(0.5 * desc8[5] + 0.5 * desc8[6], 0.0, 1.5)),
            ],
            dtype=np.float32,
        )

    def _cat_token(self, var_name: str, raw_val: Any) -> int:
        if raw_val is None:
            return 0
        s = str(raw_val).strip()
        if not s:
            return 0
        vocab = self._cat_vocabs.get(var_name, {})
        if s in vocab:
            return vocab[s]
        # Deterministic fallback hash into [1..max_cat_vocab]
        h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
        return (h % self.max_cat_vocab) + 1

    def encode_mixed(self, records: Sequence[Dict[str, Any]]) -> MixedEncodedBatch:
        n = len(records)
        x_cont = np.zeros((n, self.max_cont), dtype=np.float32)
        cont_mask = np.zeros((n, self.max_cont), dtype=np.float32)
        x_cat = np.zeros((n, self.max_cat), dtype=np.int64)
        cat_mask = np.zeros((n, self.max_cat), dtype=np.float32)

        for i, rec in enumerate(records):
            c_ptr = 0
            for v in self.cont_vars:
                if c_ptr >= self.max_cont:
                    break
                val = rec.get(v.name)
                if val is not None and str(val).strip() != "":
                    try:
                        fval = float(val)
                        span = max(v.high - v.low, 1e-12)
                        x_cont[i, c_ptr] = float(np.clip((fval - v.low) / span, -0.5, 1.5))
                        cont_mask[i, c_ptr] = 1.0
                    except (TypeError, ValueError):
                        pass
                c_ptr += 1

            for v in self.smiles_vars:
                if c_ptr >= self.max_cont:
                    break
                val = rec.get(v.name)
                if val is not None and str(val).strip() != "":
                    sm4 = self._compress_smiles_4d(str(val))
                    take = min(4, self.max_cont - c_ptr)
                    x_cont[i, c_ptr : c_ptr + take] = sm4[:take]
                    cont_mask[i, c_ptr : c_ptr + take] = 1.0
                    c_ptr += take

            for k_idx, v in enumerate(self.cat_vars[: self.max_cat]):
                tok = self._cat_token(v.name, rec.get(v.name))
                if tok > 0:
                    x_cat[i, k_idx] = tok
                    cat_mask[i, k_idx] = 1.0

        return MixedEncodedBatch(x_cont=x_cont, cont_mask=cont_mask, x_cat=x_cat, cat_mask=cat_mask)

    def to_flat_numeric(self, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        """Encode records into clean [N, flat_dim] float64 vectors for GP/RF/Mechanisms."""
        n = len(records)
        if n == 0:
            return np.zeros((0, self.flat_dim), dtype=float)
        out = np.zeros((n, self.flat_dim), dtype=float)
        for i, rec in enumerate(records):
            ptr = 0
            for v in self.cont_vars:
                val = rec.get(v.name)
                if val is None or str(val).strip() == "":
                    out[i, ptr] = 0.5
                else:
                    try:
                        fval = float(val)
                        span = max(v.high - v.low, 1e-12)
                        out[i, ptr] = float(np.clip((fval - v.low) / span, -0.5, 1.5))
                    except (TypeError, ValueError):
                        out[i, ptr] = 0.5
                ptr += 1

            for v in self.smiles_vars:
                val = rec.get(v.name)
                sm4 = self._compress_smiles_4d(str(val or ""))
                out[i, ptr : ptr + 4] = sm4
                ptr += 4

            for v in self.cat_vars:
                val = str(rec.get(v.name, "")).strip()
                if v.choices:
                    choices = v.choices[:12]
                    for j, c in enumerate(choices):
                        if val == c:
                            out[i, ptr + j] = 1.0
                    ptr += len(choices)
                else:
                    out[i, ptr] = (self._cat_token(v.name, val) % 16) / 16.0
                    ptr += 1
        return out
