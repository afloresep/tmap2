"""Build interactive protein maps directly from local files."""

from __future__ import annotations

import gzip
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike

from tmap.estimator import TMAP
from tmap.index.types import KNNGraph
from tmap.utils.proteins import read_fasta
from tmap.visualization._foldseek_binary import foldseek_binary
from tmap.visualization.boltz import read_boltz_predictions
from tmap.visualization.tmapviz import TmapViz

_ESM = "facebook/esm2_t6_8M_UR50D"
_STRUCTURES = (".pdb", ".cif", ".mmcif")


def _structure_name(path: Path) -> Path:
    return path.with_suffix("") if path.suffix.lower() == ".gz" else path


def _first_model(path: Path):
    try:
        from Bio.PDB import MMCIFParser, PDBParser
    except ImportError as exc:
        raise ImportError("Install coordinate parsing with pip install 'tmap2[proteins]'.") from exc
    parser = PDBParser if _structure_name(path).suffix.lower() == ".pdb" else MMCIFParser
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt") as stream:
        return next(iter(parser(QUIET=True).get_structure(path.stem, stream)))


def _observed_sequence(path: Path) -> str:
    model = _first_model(path)
    from Bio.SeqUtils import seq1

    chains = [
        "".join(seq1(r.resname) for r in chain if r.id[0] == " " and "CA" in r) for chain in model
    ]
    sequences = [seq for seq in chains if seq]
    if len(sequences) != 1:
        raise ValueError(f"Expected a single protein chain in {path.name}.")
    return sequences[0]


def _foldseek_hits(scores: Path, n: int, k: int) -> KNNGraph:
    # The search returns directed local alignments, including self hits. Rank
    # after normalizing by both self scores to reduce the bias toward long hits.
    def point(name):
        if not name.startswith("p") or not name[1:].isdigit():
            raise ValueError(
                f"Unexpected Foldseek chain {name!r}. Use one protein chain per file "
                "or supply embeddings or distances for whole complexes."
            )
        return int(name[1:])

    try:
        hits = np.loadtxt(
            scores, dtype=np.int32, converters={0: point, 1: point}, encoding="utf-8", ndmin=2
        )
    except ValueError as exc:
        # NumPy replaces converter errors with a generic dtype error.
        if isinstance(exc.__cause__, ValueError):
            raise exc.__cause__ from None
        raise
    if not hits.size:
        raise ValueError("Foldseek returned no alignments.")
    query, target, bits = hits.T
    same = query == target
    diagonal = np.zeros(n)
    diagonal[query[same]] = bits[same]
    if np.any(diagonal <= 0):
        bad = np.flatnonzero(diagonal <= 0)[0]
        raise ValueError(f"Missing Foldseek self score for structure {bad}. Check its coordinates.")
    d = 1 - np.minimum(1, bits / np.sqrt(diagonal[query] * diagonal[target]))
    order = np.lexsort((d, query))
    order = order[~same[order]]
    counts = np.bincount(query[order], minlength=n)
    if not counts.any():
        raise ValueError("Foldseek found no matches between distinct structures.")
    starts = np.cumsum(counts) - counts
    rank = np.arange(len(order)) - np.repeat(starts, counts)
    keep = rank < k
    rows = order[keep]
    idx = np.full((n, k), -1, dtype=np.int32)
    dist = np.full((n, k), np.inf, dtype=np.float32)
    idx[query[rows], rank[keep]] = target[rows]
    dist[query[rows], rank[keep]] = d[rows]
    return KNNGraph.from_arrays(idx, dist)


def _foldseek(paths: list[Path], k: int, threads: int | None) -> KNNGraph:
    binary = foldseek_binary()
    with TemporaryDirectory(prefix="tmap_foldseek_") as directory:
        root = Path(directory)
        inputs = root / "inputs"
        inputs.mkdir()
        # Stable synthetic names preserve row order and avoid duplicate basenames.
        for i, path in enumerate(paths):
            ext = ".pdb" if _structure_name(path).suffix.lower() == ".pdb" else ".cif"
            dest = inputs / (f"p{i}{ext}" + (".gz" if path.suffix.lower() == ".gz" else ""))
            try:
                dest.symlink_to(path.absolute())
            except OSError:
                shutil.copyfile(path, dest)
        scores = root / "hits.tsv"
        # Request a shortlist, not a dense distance matrix. The permissive
        # cutoff is for ranking neighbours, not for inferring homology.
        command = [
            binary,
            "easy-search",
            str(inputs),
            str(inputs),
            str(scores),
            str(root / "work"),
            "--alignment-type",
            "2",
            "--sort-by-structure-bits",
            "0",
            "--max-seqs",
            str(max(100, k + 1)),
            "-e",
            "1000000",
            "--format-output",
            "query,target,bits",
            "-v",
            "1",
        ]
        if len(paths) <= 10000:
            command += ["--prefilter-mode", "1"]
        if threads is not None:
            command += ["--threads", str(threads)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Foldseek failed: {result.stderr or result.stdout}")
        return _foldseek_hits(scores, len(paths), k)


def _esm2(sequences: list[str], model: str, device: str) -> np.ndarray:
    if any(not 1 <= len(seq) <= 1022 for seq in sequences):
        raise ValueError(
            "ESM-2 expects 1–1022 residues per record. Supply embeddings for longer sequences."
        )
    try:
        import torch
        from transformers import AutoTokenizer, EsmModel
    except ImportError as exc:
        raise ImportError("Install ESM-2 support with pip install 'tmap2[esm]'.") from exc
    tokenizer = AutoTokenizer.from_pretrained(model)
    encoder = EsmModel.from_pretrained(model, add_pooling_layer=False).to(device).eval()
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    vectors = np.empty((len(order), encoder.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            batch = order[start : start + 16]
            inputs = tokenizer(
                [sequences[i] for i in batch],
                padding=True,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            mask = inputs.pop("special_tokens_mask").eq(0).to(device)
            hidden = encoder(**inputs.to(device)).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors[batch] = pooled.cpu().numpy()
    return vectors


def _map(
    n: int,
    n_neighbors: int,
    seed: int,
    embeddings: ArrayLike | None,
    distances: ArrayLike | None,
    graph: KNNGraph | None = None,
) -> TmapViz:
    if embeddings is not None and distances is not None:
        raise ValueError("Pass only one of embeddings and distances.")
    data = None
    if embeddings is not None:
        data = np.asarray(embeddings, dtype=np.float32)
        if data.ndim != 2 or data.shape[0] != n or not data.shape[1]:
            raise ValueError(f"Expected one embedding per input ({n} rows).")
    if distances is not None:
        data = np.asarray(distances, dtype=np.float32)
        if (
            data.shape != (n, n)
            or np.any(data < 0)
            or not np.allclose(data, data.T)
            or not np.allclose(data.diagonal(), 0)
        ):
            raise ValueError(f"Expected a symmetric {n} × {n} distance matrix with zero diagonal.")
    if n == 1:
        viz = TmapViz()
        viz.set_points([0.0], [0.0])
        return viz
    estimator = TMAP(
        n_neighbors=min(n_neighbors, n - 1),
        seed=seed,
        reproducible=True,
        metric="precomputed" if distances is not None else "cosine",
        connect_components=graph is None,
    )
    return estimator.fit(data, knn_graph=graph).to_tmapviz()


def proteins(
    source: str | Path | Sequence[str | Path],
    *,
    representation: str = "auto",
    embeddings: ArrayLike | None = None,
    distances: ArrayLike | None = None,
    n_neighbors: int = 20,
    seed: int = 42,
    threads: int | None = None,
    model: str = _ESM,
    device: str = "cpu",
) -> TmapViz:
    """Map a structure directory, ordered paths or a FASTA file.

    Auto uses Foldseek 3Di+AA for single-chain PDB/mmCIF files (also .gz),
    or mean ESM-2 residue embeddings for FASTA. If foldseek is missing
    from PATH, TMAP downloads and verifies a CPU build on first use.
    Set TMAP_FOLDSEEK_OFFLINE=1 to require PATH or a verified cache.
    With structures, representation="esm2" embeds the observed residues
    using Biopython and keeps the coordinates for the viewer.
    ESM-2 downloads weights on first use unless model is a local directory.
    Supply embeddings (cosine) or distances to bypass both. Rows follow
    FASTA order, the supplied list, or sorted paths within a directory.
    Only inputs with coordinates enable the 3D viewer. Use threads for
    Foldseek and device for ESM-2. A single record skips inference.
    """
    paths = []
    sequences = []
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            paths = sorted(
                p
                for p in path.iterdir()
                if p.is_file() and _structure_name(p).suffix.lower() in _STRUCTURES
            )
        elif path.suffix.lower() in (".fa", ".faa", ".fasta", ".fas"):
            names, sequences = read_fasta(path)
        else:
            paths = [path]
    else:
        paths = [Path(p) for p in source]
    if not paths and not sequences:
        raise ValueError("No PDB, mmCIF or FASTA records found.")
    if paths:
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(p)
            if _structure_name(p).suffix.lower() not in _STRUCTURES:
                raise ValueError(f"Unsupported structure: {p}. Use PDB, mmCIF or FASTA.")
        names = [_structure_name(p).stem for p in paths]
    n = len(names)
    method = representation
    if method == "auto":
        method = "foldseek" if paths else "esm2"
    if method not in ("foldseek", "esm2") or (method == "foldseek" and not paths):
        raise ValueError("Use 'esm2' for FASTA or 'foldseek' or 'esm2' for structures.")
    if n_neighbors < 1 or (threads is not None and threads < 1):
        raise ValueError("n_neighbors and threads must be positive.")
    graph = None
    if embeddings is not None or distances is not None:
        if representation != "auto":
            raise ValueError("Omit representation when supplying embeddings or distances.")
    elif n > 1:
        if method == "foldseek":
            graph = _foldseek(paths, min(n_neighbors, n - 1), threads)
        else:
            if paths:
                sequences = [_observed_sequence(p) for p in paths]
            embeddings = _esm2(sequences, model, device)
    viz = _map(n, n_neighbors, seed, embeddings, distances, graph)
    viz.title = "Protein structures" if paths else "Protein sequences"
    viz.add_label("Protein", names)
    viz.searchable = ["Protein"]
    if paths:
        viz.add_3d_structure_files(paths)
    else:
        viz.add_color_layout("Length", [len(seq) for seq in sequences])
        viz.add_label("Sequence", sequences)
        viz.searchable = ["Protein", "Sequence"]
    viz.configure_card(title_column="Protein", fields=[] if paths else ["Length", "Sequence"])
    return viz


def _pose_distances(paths: list[Path], anchor_chain: str | None) -> np.ndarray:
    """RMS displacement in a common frame, for models with matching atom IDs."""
    from scipy.spatial.distance import pdist, squareform

    poses = []
    for path in paths:
        model = _first_model(path)
        atoms = {}
        for chain in model:
            for residue in chain:
                group = residue.id[0]
                if group == "W":
                    continue
                for atom in residue:
                    if group == " ":
                        if atom.name != "CA":
                            continue
                        if anchor_chain is None:
                            anchor_chain = chain.id
                    elif atom.element in {"H", "D"}:
                        continue
                    key = (chain.id, residue.id, residue.resname, atom.name)
                    atoms[key] = atom.coord
        if not poses:
            from Bio.SVDSuperimposer import SVDSuperimposer

            fit = SVDSuperimposer()
            keys = list(atoms)
            anchor = np.array(
                [c == anchor_chain and r[0] == " " for c, r, _, _ in keys], dtype=bool
            )
            if anchor.sum() < 3:
                raise ValueError("Choose an anchor_chain with at least three protein Cα atoms.")
            moving = ~anchor if not anchor.all() else anchor
            reference = np.array([atoms[key] for key in keys], dtype=float)
        elif atoms.keys() != set(keys):
            raise ValueError(f"Unmatched atoms in {path.name}. Supply embeddings or distances.")
        coords = np.array([atoms[key] for key in keys], dtype=float)
        fit.set(reference[anchor], coords[anchor])
        fit.run()
        rotation, shift = fit.get_rotran()
        poses.append((coords[moving] @ rotation + shift).ravel())
    return squareform(pdist(poses)) / np.sqrt(moving.sum())


def boltz(
    directory: str | Path,
    *,
    anchor_chain: str | None = None,
    embeddings: ArrayLike | None = None,
    distances: ArrayLike | None = None,
    include_pae: bool = True,
    n_neighbors: int = 20,
    seed: int = 42,
) -> TmapViz:
    """Map existing Boltz predictions, with confidence and optional PAE.

    For poses of one input, fit each model to the first on the anchor
    chain's Cα atoms (first protein chain by default). Distances are RMS
    displacements in Å of the remaining Cα and non-water hetero heavy atoms,
    or the fitted Cα for a monomer. Atom IDs must match across models.
    For multiple inputs supply embeddings or distances in the order returned
    by read_boltz_predictions (relative name, then numeric model index).
    """
    rows = read_boltz_predictions(directory)
    if embeddings is None and distances is None:
        if len({row.name for row in rows}) > 1:
            raise ValueError("For multiple Boltz inputs supply embeddings or distances.")
        if len(rows) > 1:
            distances = _pose_distances([row.structure for row in rows], anchor_chain)
    elif anchor_chain is not None:
        raise ValueError("anchor_chain only applies to coordinate-based maps.")
    viz = _map(len(rows), n_neighbors, seed, embeddings, distances)
    viz.title = "Boltz predictions"
    viz.add_boltz_predictions(rows, include_pae=include_pae)
    viz.searchable = ["Boltz model"]
    return viz
