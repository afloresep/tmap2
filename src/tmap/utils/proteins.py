"""Protein sequence utilities, file readers, and UniProt/AlphaFold data fetching.

File readers:

- ``read_fasta`` — parse FASTA files into (ids, sequences)
- ``read_protein_csv`` — read a CSV/TSV with ID and sequence columns
- ``read_id_list`` — read a plain-text file of UniProt accessions
- ``read_pdb`` — extract sequence, B-factors, and properties from a PDB file
- ``read_pdb_dir`` — batch-read PDB files from a directory

Alignment parsers:

- ``parse_alignment`` — parse MMseqs2/Foldseek/BLAST m8 output into KNNGraph

Sequence analysis:

- ``sequence_properties`` — physicochemical properties (custom + ProtParam-backed)

API fetchers:

- ``fetch_uniprot`` — batch-fetch annotations from UniProt REST API
- ``fetch_alphafold`` — batch-fetch structural metadata from AlphaFold DB
"""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import multiprocessing
import os
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _require_biopython(feature: str) -> None:
    """Raise a clear ImportError if biopython is missing."""
    if importlib.util.find_spec("Bio") is None:
        raise ImportError(
            f'{feature} requires biopython. Install with `pip install "tmap2[proteins]"` '
            f"or `pip install biopython`."
        )


# ---------------------------------------------------------------------------
# Amino acid lookup tables
# ---------------------------------------------------------------------------

# Standard 20 amino acids
_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

AVAILABLE_SEQUENCE_PROPERTIES: list[str] = [
    "length",
    "molecular_weight",
    "isoelectric_point",
    "gravy",
    "charge_at_ph7",
    "aromaticity",
    "aliphatic_index",
    "frac_charged",
    "frac_hydrophobic",
    "frac_polar",
    "frac_acidic",
    "frac_basic",
    "n_cysteines",
]

_PROTPARAM_SEQUENCE_PROPERTIES = frozenset(
    {
        "molecular_weight",
        "isoelectric_point",
        "gravy",
        "charge_at_ph7",
        "aromaticity",
    }
)

# Three-letter to one-letter amino acid code mapping (for PDB parsing)
_AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLU": "E",
    "GLN": "Q",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


# ---------------------------------------------------------------------------
# UniProt constants
# ---------------------------------------------------------------------------

_UNIPROT_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")

_UNIPROT_BASE_URL = "https://rest.uniprot.org/uniprotkb/search"

DEFAULT_FIELDS: tuple[str, ...] = (
    "accession",
    "protein_name",
    "organism_name",
    "annotation_score",
    "length",
    "ec",
    "cc_subcellular_location",
    "go_f",
    "go_p",
)

_NUMERIC_FIELDS: frozenset[str] = frozenset({"annotation_score", "length"})


# ---------------------------------------------------------------------------
# Internal helpers — sequence properties
# ---------------------------------------------------------------------------


_VALID_SEQUENCE = re.compile("[" + "".join(sorted(_STANDARD_AA)) + "]+")


def _is_valid_sequence(seq: str) -> bool:
    """Check if a sequence contains only standard amino acid characters."""
    return len(seq) > 0 and _VALID_SEQUENCE.fullmatch(seq) is not None


_HYDROPHOBIC_AA = frozenset("AVILMFW")
_CHARGED_AA = frozenset("DEKR")
_ACIDIC_AA = frozenset("DE")
_BASIC_AA = frozenset("KRH")
_POLAR_AA = frozenset("STNQYC")


def _frac_of(seq: str, residue_set: frozenset[str]) -> float:
    return sum(seq.count(aa) for aa in residue_set) / len(seq)


def _aliphatic_index(seq: str) -> float:
    """Ikai (1980) aliphatic index."""
    n = len(seq)
    xa = seq.count("A") / n
    xv = seq.count("V") / n
    xi = seq.count("I") / n
    xl = seq.count("L") / n
    return 100.0 * (xa + 2.9 * xv + 3.9 * (xi + xl))


def _compute_prop(name: str, seq: str, analysis=None) -> float:  # noqa: ANN001
    """Compute a single named property for a valid sequence.

    ``analysis`` is a ``Bio.SeqUtils.ProtParam.ProteinAnalysis`` instance,
    cached per-sequence by the caller when ProtParam-backed properties are
    requested.
    """
    if name == "length":
        return float(len(seq))
    if name == "molecular_weight":
        if analysis is None:
            raise RuntimeError("molecular_weight requires ProteinAnalysis")
        return float(analysis.molecular_weight())
    if name == "isoelectric_point":
        if analysis is None:
            raise RuntimeError("isoelectric_point requires ProteinAnalysis")
        return float(analysis.isoelectric_point())
    if name == "gravy":
        if analysis is None:
            raise RuntimeError("gravy requires ProteinAnalysis")
        return float(analysis.gravy())
    if name == "charge_at_ph7":
        if analysis is None:
            raise RuntimeError("charge_at_ph7 requires ProteinAnalysis")
        return float(analysis.charge_at_pH(7.0))
    if name == "aromaticity":
        if analysis is None:
            raise RuntimeError("aromaticity requires ProteinAnalysis")
        return float(analysis.aromaticity())
    if name == "aliphatic_index":
        return _aliphatic_index(seq)
    if name == "frac_charged":
        return _frac_of(seq, _CHARGED_AA)
    if name == "frac_hydrophobic":
        return _frac_of(seq, _HYDROPHOBIC_AA)
    if name == "frac_polar":
        return _frac_of(seq, _POLAR_AA)
    if name == "frac_acidic":
        return _frac_of(seq, _ACIDIC_AA)
    if name == "frac_basic":
        return _frac_of(seq, _BASIC_AA)
    if name == "n_cysteines":
        return float(seq.count("C"))
    raise ValueError(f"Unknown property: {name!r}")


def _fetch_uniprot_chunk(
    ids: list[str],
    fields: tuple[str, ...],
) -> list[dict[str, str]]:
    """Fetch a single chunk of UniProt IDs. Returns list of row dicts."""
    query = " OR ".join(f"accession:{uid}" for uid in ids)
    fields_str = ",".join(fields)
    params = urllib.parse.urlencode(
        {
            "query": query,
            "fields": fields_str,
            "format": "tsv",
            "size": str(len(ids)),
        }
    )
    url = f"{_UNIPROT_BASE_URL}?{params}"

    req = urllib.request.Request(url, headers={"User-Agent": "tmap2/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")

    lines = text.strip().split("\n")
    if len(lines) < 2:
        return []

    headers = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        values = line.split("\t")
        row = dict(zip(headers, values))
        rows.append(row)
    return rows


def read_fasta(
    path: str | Path,
    max_seqs: int | None = None,
) -> tuple[list[str], list[str]]:
    """Parse a FASTA file into IDs and sequences.

    Parameters
    ----------
    path : str or Path
        Path to a ``.fa`` / ``.fasta`` file.
    max_seqs : int or None
        Stop after this many sequences. ``None`` reads all.

    Returns
    -------
    ids : list[str]
        First whitespace-delimited token after ``>`` for each record.
    sequences : list[str]
        Protein sequences (uppercased).
    """
    ids: list[str] = []
    sequences: list[str] = []
    current_id: str | None = None
    current_seq: list[str] = []

    with open(path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    ids.append(current_id)
                    sequences.append("".join(current_seq).upper())
                    if max_seqs is not None and len(ids) >= max_seqs:
                        break
                header = line[1:].strip()
                current_id = header.split()[0] if header else ""
                current_seq = []
            elif current_id is not None:
                current_seq.append(line)

        if current_id is not None and (max_seqs is None or len(ids) < max_seqs):
            ids.append(current_id)
            sequences.append("".join(current_seq).upper())

    return ids, sequences


def read_protein_csv(
    path: str | Path,
    id_col: str = "id",
    seq_col: str = "sequence",
) -> tuple[list[str], list[str]]:
    """Read protein IDs and sequences from a CSV or TSV file.

    Auto-detects delimiter (comma vs. tab).

    Parameters
    ----------
    path : str or Path
        Path to a ``.csv`` or ``.tsv`` file with a header row.
    id_col : str
        Column name for protein IDs.
    seq_col : str
        Column name for amino acid sequences.

    Returns
    -------
    ids : list[str]
        Protein identifiers.
    sequences : list[str]
        Protein sequences (uppercased).
    """
    path = Path(path)
    with open(path, newline="") as f:
        sample = f.read(4096)
    dialect = csv.Sniffer().sniff(sample, delimiters=",\t")

    ids: list[str] = []
    sequences: list[str] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        if id_col not in (reader.fieldnames or []):
            raise ValueError(f"Column {id_col!r} not found. Available: {reader.fieldnames}")
        if seq_col not in (reader.fieldnames or []):
            raise ValueError(f"Column {seq_col!r} not found. Available: {reader.fieldnames}")
        for row in reader:
            ids.append(row[id_col])
            sequences.append(row[seq_col].upper())

    return ids, sequences


def read_id_list(
    path: str | Path,
) -> list[str]:
    """Read UniProt accession IDs from a plain-text file (one per line).

    Blank lines and lines starting with ``#`` are skipped.
    IDs that don't match UniProt accession format are logged as warnings
    but still included.

    Parameters
    ----------
    path : str or Path
        Path to a text file with one accession per line.

    Returns
    -------
    list[str]
        UniProt accession IDs.
    """
    ids: list[str] = []
    n_invalid = 0
    with open(path) as f:
        for line in f:
            token = line.strip()
            if not token or token.startswith("#"):
                continue
            # Take first whitespace-delimited token (handles trailing comments)
            uid = token.split()[0]
            if not _UNIPROT_RE.match(uid):
                n_invalid += 1
                logger.warning("read_id_list: %r doesn't match UniProt format", uid)
            ids.append(uid)

    if n_invalid:
        logger.warning("read_id_list: %d/%d IDs don't match UniProt format", n_invalid, len(ids))
    return ids


def read_pdb(path: str | Path, chain: str | None = None) -> dict:
    """Read a PDB file, preserving the original metadata keys."""
    record = read_structure(path, chain)
    del record["chains"], record["has_ligand"]
    return record


def read_structure(
    path: str | Path,
    chain: str | None = None,
) -> dict:
    """Extract sequence and structural properties from a PDB or mmCIF file.

    Includes chain IDs and whether any non-water HETATM was found.

    Parses ``ATOM`` records for CA (alpha-carbon) atoms to extract per-residue
    information. B-factor values correspond to pLDDT in AlphaFold structures.

    Parameters
    ----------
    path : str or Path
        Path to a ``.pdb`` or ``.ent`` file.
    chain : str or None
        If given, only parse this chain ID (e.g. ``"A"``). If ``None``,
        use all chains.

    Returns
    -------
    dict with keys:
        - ``id`` — PDB ID from HEADER record, or filename stem
        - ``sequence`` — one-letter amino acid sequence from CA atoms
        - ``length`` — number of residues (int)
        - ``mean_bfactor`` — mean B-factor across CA atoms (float)
        - ``frac_bfactor_high`` — fraction of residues with B-factor > 90
        - ``frac_bfactor_low`` — fraction of residues with B-factor < 50
    """
    _require_biopython("read_structure")
    from Bio.PDB import MMCIFParser
    from Bio.PDB.PDBParser import PDBParser

    path = Path(path)
    parser = (MMCIFParser if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser)(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))

    header_id = (structure.header.get("idcode") or "").strip().upper()
    pdb_id = header_id or path.stem

    residues: list[str] = []
    bfactors: list[float] = []

    # Use first model only (NMR ensembles have many; X-ray has one)
    chains = []
    has_ligand = False
    model = next(iter(structure), None)
    if model is not None:
        for chain_obj in model:
            if chain is not None and chain_obj.id != chain:
                continue
            chains.append(chain_obj.id)
            for residue in chain_obj:
                # Skip HETATM (residue.id[0] is " " for ATOM, "H_..." or "W" otherwise)
                if residue.id[0] != " ":
                    has_ligand |= residue.id[0].startswith("H_")
                    continue
                aa = _AA3_TO_1.get(residue.get_resname())
                if aa is None:
                    continue  # skip non-standard residues
                if "CA" not in residue:
                    continue
                residues.append(aa)
                bfactors.append(float(residue["CA"].get_bfactor()))

    sequence = "".join(residues)
    length = len(residues)

    bf = np.array(bfactors, dtype=np.float64)
    valid = ~np.isnan(bf)
    n_valid = int(valid.sum())

    return {
        "id": pdb_id,
        "chains": chains,
        "has_ligand": has_ligand,
        "sequence": sequence,
        "length": length,
        "mean_bfactor": float(np.nanmean(bf)) if n_valid else float("nan"),
        "frac_bfactor_high": float(np.sum(bf[valid] > 90) / n_valid) if n_valid else float("nan"),
        "frac_bfactor_low": float(np.sum(bf[valid] < 50) / n_valid) if n_valid else float("nan"),
    }


def read_pdb_dir(
    directory: str | Path,
    pattern: str = "*.pdb",
    chain: str | None = None,
) -> tuple[list[str], list[str], dict[str, NDArray[np.float64]]]:
    """Batch-read PDB files from a directory.

    Parameters
    ----------
    directory : str or Path
        Directory containing PDB files.
    pattern : str
        Glob pattern for PDB files. Default ``"*.pdb"``.
    chain : str or None
        Chain filter passed to :func:`read_pdb`.

    Returns
    -------
    ids : list[str]
        PDB IDs (one per file).
    sequences : list[str]
        Amino acid sequences.
    properties : dict[str, NDArray[np.float64]]
        Arrays for ``mean_bfactor``, ``frac_bfactor_high``,
        ``frac_bfactor_low``, ``length``. Compatible with
        :meth:`~tmap.visualization.TmapViz.add_metadata`.
    """
    return _read_files(sorted(Path(directory).glob(pattern)), chain, False)


def _structure_files(directory):
    return sorted(
        p
        for p in Path(directory).iterdir()
        if p.is_file() and p.suffix.lower() in {".pdb", ".cif", ".mmcif"}
    )


def read_structure_dir(directory: str | Path, chain: str | None = None):
    """Return IDs, sequences and metadata in sorted filename order (first model)."""
    return _read_files(_structure_files(directory), chain, True)


def _read_files(files, chain, include_metadata):
    rows = [read_structure(path, chain) for path in files]
    props = {
        key: np.asarray([row[key] for row in rows], dtype=np.float64)
        for key in ("length", "mean_bfactor", "frac_bfactor_high", "frac_bfactor_low")
    }
    if include_metadata:
        props["chains"] = np.asarray([",".join(row["chains"]) for row in rows], dtype=str)
        props["has_ligand"] = np.asarray([row["has_ligand"] for row in rows], dtype=bool)
    return [r["id"] for r in rows], [r["sequence"] for r in rows], props


def parse_alignment(
    path: str | Path,
    k: int = 20,
    score_col: str = "bitscore",
    as_distance: bool = True,
) -> tuple:
    """Parse BLAST/MMseqs2/Foldseek tabular output into a KNNGraph.

    Reads standard BLAST6 / m8 format (12 tab-separated columns, no header):
    ``qseqid sseqid pident length mismatch gapopen qstart qend sstart send
    evalue bitscore``.

    Parameters
    ----------
    path : str or Path
        Path to a tab-separated m8 file.
    k : int
        Number of nearest neighbors to retain per query.
    score_col : str
        Column to use for ranking: ``"bitscore"`` (default), ``"pident"``,
        or ``"evalue"``.
    as_distance : bool
        If True, convert similarity to distance. For bitscore/pident:
        ``1 / (1 + score)``. For evalue: ``-log10(evalue + 1e-300)``.

    Returns
    -------
    knn : KNNGraph
        k-nearest neighbor graph suitable for ``TMAP().fit(knn_graph=knn)``.
    id_order : list[str]
        Protein IDs in the order they appear as row indices in the KNNGraph.

    Examples
    --------
    >>> knn, ids = parse_alignment("mmseqs_results.m8", k=20)
    >>> model = TMAP().fit(knn_graph=knn)
    """
    from tmap.index.types import KNNGraph

    _COL_MAP = {"pident": 2, "evalue": 10, "bitscore": 11}
    if score_col not in _COL_MAP:
        raise ValueError(f"score_col must be one of {list(_COL_MAP)}, got {score_col!r}")
    col_idx = _COL_MAP[score_col]

    # Parse: collect best hit per (query, subject) pair
    hits: dict[str, dict[str, float]] = {}  # query -> {subject -> best_score}
    id_set: dict[str, int] = {}  # id -> integer index (insertion order)

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 12:
                continue

            qid, sid = cols[0], cols[1]
            if qid == sid:  # skip self-hits
                continue

            try:
                score = float(cols[col_idx])
            except ValueError:
                continue

            # Register IDs in first-seen order
            if qid not in id_set:
                id_set[qid] = len(id_set)
            if sid not in id_set:
                id_set[sid] = len(id_set)

            # Keep best score per (query, subject) pair
            q_hits = hits.setdefault(qid, {})
            if score_col == "evalue":
                # Lower evalue = better hit
                if sid not in q_hits or score < q_hits[sid]:
                    q_hits[sid] = score
            else:
                # Higher bitscore/pident = better hit
                if sid not in q_hits or score > q_hits[sid]:
                    q_hits[sid] = score

    n = len(id_set)
    if n == 0:
        raise ValueError("No valid hits found in alignment file")

    id_order = list(id_set.keys())

    # Build kNN arrays
    indices = np.full((n, k), -1, dtype=np.int32)
    distances = np.full((n, k), np.inf, dtype=np.float32)

    for qid, q_hits in hits.items():
        qi = id_set[qid]
        # Sort by score
        if score_col == "evalue":
            sorted_hits = sorted(q_hits.items(), key=lambda x: x[1])  # ascending
        else:
            sorted_hits = sorted(q_hits.items(), key=lambda x: -x[1])  # descending

        for j, (sid, score) in enumerate(sorted_hits[:k]):
            si = id_set[sid]
            if as_distance:
                if score_col == "evalue":
                    dist = -np.log10(score + 1e-300)
                else:
                    dist = 1.0 / (1.0 + score)
            else:
                dist = score
            indices[qi, j] = si
            distances[qi, j] = np.float32(dist)

    knn = KNNGraph.from_arrays(indices, distances)
    return knn, id_order


# Public API for sequence analysis


def sequence_properties(
    sequences: Sequence[str],
    properties: list[str] | None = None,
    *,
    n_workers: int | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Compute physicochemical properties from amino acid sequences.

    Parameters
    ----------
    sequences : list[str]
        Amino acid sequences using standard single-letter codes.
    n_workers : int or None
        Use 1 for serial execution. Large ProtParam batches use up to 8 processes.
    properties : list[str] or None
        Which properties to compute. Defaults to all in
        ``AVAILABLE_SEQUENCE_PROPERTIES``. Options: ``'length'``,
        ``'molecular_weight'``, ``'isoelectric_point'``, ``'gravy'``,
        ``'charge_at_ph7'``, ``'aromaticity'``, ``'aliphatic_index'``,
        ``'frac_charged'``, ``'frac_hydrophobic'``, ``'frac_polar'``,
        ``'frac_acidic'``, ``'frac_basic'``, ``'n_cysteines'``.

    Returns
    -------
    dict[str, ndarray]
        Each key is a property name, each value is an ndarray of
        length ``len(sequences)``. Invalid sequences (non-standard
        characters or empty) produce ``NaN``.
    """
    if properties is None:
        properties = list(AVAILABLE_SEQUENCE_PROPERTIES)
    else:
        bad = [p for p in properties if p not in AVAILABLE_SEQUENCE_PROPERTIES]
        if bad:
            raise ValueError(
                f"Unknown properties: {bad}. Available: {AVAILABLE_SEQUENCE_PROPERTIES}"
            )

    n = len(sequences)
    if n == 0:
        return {k: np.empty(0, dtype=np.float64) for k in properties}

    needs_protparam = any(p in _PROTPARAM_SEQUENCE_PROPERTIES for p in properties)
    if n_workers is None:
        main = getattr(sys.modules["__main__"], "__file__", "")
        parallel = (
            needs_protparam
            and n >= 5000
            and main
            and Path(main).is_file()
            and not multiprocessing.current_process().daemon
            and multiprocessing.current_process().name == "MainProcess"
        )
        n_workers = min(os.cpu_count() or 1, 8) if parallel else 1
    if n_workers > 1:
        from functools import partial

        worker = partial(sequence_properties, properties=properties, n_workers=1)
        size = (n + n_workers - 1) // n_workers
        chunks = [sequences[i : i + size] for i in range(0, n, size)]
        with multiprocessing.get_context("spawn").Pool(len(chunks)) as pool:
            parts = pool.map(worker, chunks)
        return {key: np.concatenate([part[key] for part in parts]) for key in properties}

    ProteinAnalysis = None
    if needs_protparam:
        _require_biopython("sequence_properties")
        from Bio.SeqUtils.ProtParam import ProteinAnalysis

    n_props = len(properties)
    out = np.full((n, n_props), np.nan, dtype=np.float64)
    n_invalid = 0

    for i, seq in enumerate(sequences):
        if seq is None:
            n_invalid += 1
            continue
        seq_upper = seq.upper()
        if _is_valid_sequence(seq_upper):
            analysis = ProteinAnalysis(seq_upper) if ProteinAnalysis is not None else None
            for j, name in enumerate(properties):
                out[i, j] = _compute_prop(name, seq_upper, analysis)
        else:
            n_invalid += 1

    if n_invalid > 0:
        logger.warning(
            "sequence_properties: %d/%d sequences invalid (non-standard AAs or empty)", n_invalid, n
        )

    return {k: out[:, j] for j, k in enumerate(properties)}


def fetch_uniprot(
    uniprot_ids: Sequence[str],
    fields: tuple[str, ...] = DEFAULT_FIELDS,
    chunk_size: int = 50,
    max_workers: int = 4,
) -> dict[str, NDArray]:
    """Batch-fetch annotations from the UniProt REST API.

    Parameters
    ----------
    uniprot_ids : list[str]
        UniProt accession IDs (e.g. ``["P12345", "Q9NZC2"]``).
    fields : tuple[str, ...]
        UniProt return fields. See https://www.uniprot.org/help/return_fields .
    chunk_size : int
        Number of IDs per API request. Default 50 to stay within URL length
        limits for GET requests.
    max_workers : int
        Number of concurrent HTTP requests.

    Returns
    -------
    dict mapping field names to arrays
        Numeric fields (``annotation_score``, ``length``) → ``float64`` (NaN
        for missing). Text fields → ``object`` array of strings (empty string
        for missing). Arrays are ordered to match the input *uniprot_ids*.
    """
    n = len(uniprot_ids)
    if n == 0:
        return {
            f: np.empty(0, dtype=np.float64 if f in _NUMERIC_FIELDS else object) for f in fields
        }

    # Validate IDs
    valid_ids: list[str] = []
    valid_mask = np.zeros(n, dtype=bool)
    for i, uid in enumerate(uniprot_ids):
        if _UNIPROT_RE.match(uid):
            valid_ids.append(uid)
            valid_mask[i] = True
        else:
            logger.warning("fetch_uniprot: skipping invalid ID %r", uid)

    if not valid_ids:
        logger.warning("fetch_uniprot: no valid UniProt IDs provided")
        return {
            f: np.empty(0, dtype=np.float64 if f in _NUMERIC_FIELDS else object) for f in fields
        }

    # Chunk the valid IDs
    chunks = [valid_ids[i : i + chunk_size] for i in range(0, len(valid_ids), chunk_size)]
    n_chunks = len(chunks)

    # Fetch in parallel
    all_rows: list[dict[str, str]] = []
    n_failed = 0
    with ThreadPoolExecutor(max_workers=min(max_workers, n_chunks)) as executor:
        futures = {
            executor.submit(_fetch_uniprot_chunk, chunk, fields): i
            for i, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            chunk_idx = futures[future]
            try:
                rows = future.result()
                all_rows.extend(rows)
            except Exception as exc:
                n_failed += 1
                logger.warning(
                    "fetch_uniprot: chunk %d/%d failed: %s",
                    chunk_idx + 1,
                    n_chunks,
                    exc,
                )

    if n_failed:
        logger.warning("fetch_uniprot: %d/%d chunks failed", n_failed, n_chunks)

    n_fetched = len(all_rows)
    n_total = len(valid_ids)
    print(f"  [UniProt] fetched {n_fetched:,}/{n_total:,} entries ({n_failed} chunk failures)")

    # Build accession → row lookup from TSV headers
    # UniProt TSV uses human-readable column names; map them back
    acc_to_row: dict[str, dict[str, str]] = {}
    for row in all_rows:
        # The accession column appears as "Entry" in TSV output
        acc = row.get("Entry", row.get("accession", ""))
        if acc:
            acc_to_row[acc] = row

    # Map UniProt field names to TSV column names
    _FIELD_TO_COL: dict[str, str] = {
        "accession": "Entry",
        "protein_name": "Protein names",
        "organism_name": "Organism",
        "annotation_score": "Annotation",
        "length": "Length",
        "sequence": "Sequence",
        "ec": "EC number",
        "cc_subcellular_location": "Subcellular location [CC]",
        "go_f": "Gene Ontology (molecular function)",
        "go_p": "Gene Ontology (biological process)",
    }

    # Build output arrays matching original input order
    result: dict[str, NDArray] = {}
    for field in fields:
        col_name = _FIELD_TO_COL.get(field, field)
        if field in _NUMERIC_FIELDS:
            arr = np.full(n, np.nan, dtype=np.float64)
            valid_j = 0
            for i in range(n):
                if valid_mask[i]:
                    uid = uniprot_ids[i]
                    row = acc_to_row.get(uid, {})
                    val_str = row.get(col_name, "")
                    if val_str:
                        try:
                            arr[i] = float(val_str)
                        except ValueError:
                            pass
                    valid_j += 1
            result[field] = arr
        else:
            arr = np.empty(n, dtype=object)
            arr[:] = ""
            valid_j = 0
            for i in range(n):
                if valid_mask[i]:
                    uid = uniprot_ids[i]
                    row = acc_to_row.get(uid, {})
                    arr[i] = row.get(col_name, "")
                    valid_j += 1
            result[field] = arr

    return result


# AlphaFold DB helpers
_ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction"


def _fetch_one_alphafold(uniprot_id: str) -> tuple[str, dict[str, float] | None]:
    """Fetch structural metadata for a single protein from AlphaFold DB."""
    url = f"{_ALPHAFOLD_API_URL}/{uniprot_id}"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            entry = data[0] if isinstance(data, list) else data
            return uniprot_id, {
                "length": float(entry.get("sequenceEnd", 0)),
                "plddt": float(entry.get("globalMetricValue", 0)) or float("nan"),
                "frac_disordered": float(entry.get("fractionPlddtVeryLow", 0)),
                "frac_confident": float(entry.get("fractionPlddtVeryHigh", 0)),
            }
    except Exception:
        return uniprot_id, None


def fetch_alphafold(
    uniprot_ids: Sequence[str],
    max_workers: int = 20,
) -> dict[str, NDArray[np.float32]]:
    """Batch-fetch structural metadata from the AlphaFold DB REST API.

    Parameters
    ----------
    uniprot_ids : list[str]
        UniProt accession IDs (e.g. ``["P12345", "Q9NZC2"]``).
    max_workers : int
        Number of concurrent HTTP requests. Default 20 (I/O-bound).

    Returns
    -------
    dict with keys ``'length'``, ``'plddt'``, ``'frac_disordered'``,
    ``'frac_confident'``
        Each value is a ``float32`` ndarray of length ``len(uniprot_ids)``.
        Missing entries (404 / network error) produce ``NaN``.
    """
    keys = ("length", "plddt", "frac_disordered", "frac_confident")
    n = len(uniprot_ids)
    if n == 0:
        return {k: np.empty(0, dtype=np.float32) for k in keys}

    out = np.full((n, 4), np.nan, dtype=np.float32)
    id_to_idx = {uid: i for i, uid in enumerate(uniprot_ids)}

    n_ok = 0
    with ThreadPoolExecutor(max_workers=min(max_workers, n)) as executor:
        futures = {executor.submit(_fetch_one_alphafold, uid): uid for uid in uniprot_ids}
        for future in as_completed(futures):
            uid, result = future.result()
            if result is not None:
                i = id_to_idx[uid]
                out[i] = [result[k] for k in keys]
                n_ok += 1
            if (n_ok + 1) % 1000 == 0 or n_ok == n:
                print(f"  [AlphaFold] fetched {n_ok:,}/{n:,}")

    n_missing = n - n_ok
    if n_missing:
        logger.info("fetch_alphafold: %d/%d proteins had no AlphaFold entry", n_missing, n)
    print(f"  [AlphaFold] done — {n_ok:,}/{n:,} entries fetched")

    return {k: out[:, j] for j, k in enumerate(keys)}
