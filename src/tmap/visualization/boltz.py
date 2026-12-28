"""Read existing Boltz prediction folders for the interactive viewer."""

from __future__ import annotations

import gzip
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Preserve the units in the confidence JSON. The coordinate file independently
# stores per-atom pLDDT on a 0 to 100 scale in its B-factor field.
SCORES = {
    "confidence_score": "Confidence",
    "ptm": "pTM",
    "iptm": "ipTM",
    "complex_plddt": "Complex pLDDT",
    "complex_iplddt": "Interface pLDDT",
    "protein_iptm": "Protein ipTM",
    "ligand_iptm": "Ligand ipTM",
    "complex_pde": "PDE (Å)",
    "complex_ipde": "Interface PDE (Å)",
}
_MODEL = re.compile(r"(.+)_model_(\d+)\.(?:mmcif|cif|pdb)(?:\.gz)?$", re.IGNORECASE)


@dataclass(frozen=True)
class BoltzPrediction:
    """One model, identified by its relative input path and numeric model index."""

    name: str
    index: int
    structure: Path
    confidence: dict[str, Any]
    pae: Path | None

    @property
    def label(self) -> str:
        return f"{self.name} · model {self.index}"

    def score(self, key: str) -> float:
        value = self.confidence.get(key)
        if isinstance(value, (float, int)) and math.isfinite(value):
            return float(value)
        return math.nan

    def write_pae(self, dest: Path) -> None:
        """Convert the optional token matrix to a gzip-compressed float32 sidecar."""
        if self.pae is None:
            return
        with np.load(self.pae, allow_pickle=False) as data:
            matrix = data["pae"]
            if matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"Expected a square PAE matrix in {self.pae}")
            with gzip.open(dest, "wb", compresslevel=3) as stream:
                stream.write(np.ascontiguousarray(matrix, dtype="<f4").tobytes())


def read_boltz_predictions(directory: str | Path) -> list[BoltzPrediction]:
    """Read a Boltz run, predictions directory, or individual input directory.

    Models are sorted by relative input path and numeric model index. Missing
    confidence and PAE files are optional. A confidence file is matched only
    to a structure of exactly the same stem in the same directory.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if (root / "predictions").is_dir():
        root = root / "predictions"

    rows = []
    seen = set()
    for path in sorted(root.rglob("*")):
        match = _MODEL.fullmatch(path.name)
        if not match or not path.is_file():
            continue
        name, index = match.groups()
        prefix = path.parent.relative_to(root)
        if prefix.name == name:
            prefix = prefix.parent
        label = (prefix / name).as_posix()
        key = (label, int(index))
        if key in seen:
            raise ValueError(f"Ambiguous Boltz model {label} / {index} in {root}")
        seen.add(key)
        stem = f"{name}_model_{index}"
        summary = path.with_name(f"confidence_{stem}.json")
        pae = path.with_name(f"pae_{stem}.npz")
        confidence = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
        if not isinstance(confidence, dict):
            raise ValueError(f"Expected a JSON object in {summary}")
        rows.append(
            BoltzPrediction(label, int(index), path, confidence, pae if pae.is_file() else None)
        )
    if not rows:
        raise ValueError(f"No Boltz *_model_N.cif or PDB files found in {root}")
    return sorted(rows, key=lambda row: (row.name, row.index))
