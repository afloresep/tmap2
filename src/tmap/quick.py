"""Build an interactive TMAP from common input formats."""

from pathlib import Path

import numpy as np
import pandas as pd

from tmap.estimator import TMAP
from tmap.utils.chemistry import (
    AVAILABLE_PROPERTIES,
    fingerprints_from_smiles,
    molecular_properties,
)
from tmap.utils.proteins import _read_files, _structure_files, parse_alignment


def _matrix(data):
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix.lower() == ".parquet":
            data = pd.read_parquet(path)
            if data.shape[1] == 1 and not data.empty and pd.api.types.is_list_like(data.iat[0, 0]):
                data = np.stack(data.iloc[:, 0])
        else:
            data = np.load(path, allow_pickle=False)
    matrix = np.asarray(data, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 2D embedding matrix")
    return matrix


def _fit(data, metric, options):
    if len(data) < 2:
        raise ValueError("At least two valid rows are required")
    options.setdefault("n_neighbors", min(20, len(data) - 1))
    return TMAP(metric=metric, **options).fit(data)


def _finish(model, viz, frame, color, output):
    if len(frame) != len(model.embedding_):
        raise ValueError("Metadata and embedding row counts must match")
    for name in frame if color is None else color:
        if name not in frame:
            raise ValueError(f"Unknown color column {name!r}")
        col = frame[name]
        numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        values = col.to_numpy(dtype=np.float32, na_value=np.nan) if numeric else col.tolist()
        viz.add_color_layout(str(name), values, categorical=not numeric)
    if output is not None:
        return viz.write_html(output)
    return model, viz


def from_embeddings(data, *, metadata=None, color=None, output=None, metric="cosine", **options):
    """Map dense vectors, .npy or Parquet. Metadata rows follow the vector order.

    Return (model, viz), or the HTML path when output is given.
    """
    matrix = _matrix(data)
    model = _fit(matrix, metric, options)
    frame = (
        pd.DataFrame(metadata) if metadata is not None else pd.DataFrame(index=range(len(matrix)))
    )
    return _finish(model, model.to_tmapviz(), frame, color, output)


def from_smiles(
    data, *, smiles="smiles", color=None, properties=None, output=None, n_workers=None, **options
):
    """Map a sequence, DataFrame or CSV using Morgan fingerprints and Jaccard.

    Invalid rows are dropped together with their metadata. Missing color columns
    matching descriptor names (case-insensitive) are computed on valid rows.
    """
    if isinstance(data, (str, Path)):
        data = pd.read_csv(data, keep_default_na=False)
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame({smiles: data})
    if smiles not in frame:
        raise ValueError(f"Missing SMILES column {smiles!r}")
    strings = frame.pop(smiles).fillna("").tolist()
    fps, valid = fingerprints_from_smiles(strings, return_valid=True, n_workers=n_workers)
    frame = frame.iloc[valid].copy()
    strings = [v for v, keep in zip(strings, valid, strict=True) if keep]
    names = list(properties or []) + list(color or [])
    missing = {key: key.lower() for key in names if key not in frame}
    for key, prop in missing.items():
        if prop not in AVAILABLE_PROPERTIES:
            raise ValueError(f"Unknown column or property {key!r}")
    if missing:
        props = molecular_properties(
            strings, list(dict.fromkeys(missing.values())), n_workers=n_workers
        )
        for key, prop in missing.items():
            frame[key] = props[prop]
    model = _fit(fps, "jaccard", options)
    viz = model.to_tmapviz()
    viz.add_smiles(strings)
    return _finish(model, viz, frame, color, output)


def _cif_text(path):
    if path.suffix.lower() != ".pdb":
        return path.read_text()
    from io import StringIO

    from Bio.PDB import MMCIFIO, PDBParser

    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("model", path))
    stream = StringIO()
    writer.save(stream)
    return stream.getvalue()


def from_structures(
    directory,
    *,
    embeddings=None,
    alignment=None,
    color=None,
    output=None,
    metric="cosine",
    **options,
):
    """Map PDB/mmCIF files using embeddings in filename order or an m8 alignment.

    Alignment IDs must match the structure IDs or filenames without extensions.
    """
    if (embeddings is None) == (alignment is None):
        raise ValueError("Supply exactly one of embeddings or alignment")
    files = _structure_files(directory)
    if len(files) < 2:
        raise ValueError("At least two structure files are required")
    ids, _, props = _read_files(files, None, True)
    frame = pd.DataFrame(props)
    if alignment is not None:
        graph, order = parse_alignment(alignment, k=options.get("n_neighbors", 20))
        for keys in (ids, [p.stem for p in files]):
            if len(set(keys)) == len(files) and set(keys) == set(order):
                break
        else:
            raise ValueError("Alignment IDs must match all structure IDs or file stems uniquely")
        lookup = {key: i for i, key in enumerate(keys)}
        index = [lookup[key] for key in order]
        files = [files[i] for i in index]
        frame = frame.iloc[index]
        ids = order
        model = TMAP(**options).fit(knn_graph=graph)
    else:
        matrix = _matrix(embeddings)
        if len(matrix) != len(files):
            raise ValueError("Expected one embedding per structure in sorted filename order")
        model = _fit(matrix, metric, options)
    viz = model.to_tmapviz()
    viz.add_label("ID", ids)
    formats = {"pdb" if f.suffix.lower() == ".pdb" else "cif" for f in files}
    if len(formats) == 1:
        viz.add_3d_structure_files(files, fmt=formats.pop())
    else:
        # The viewer accepts a single format per map.
        viz.add_3d_structures([_cif_text(f) for f in files], source="text", fmt="cif")
    return _finish(model, viz, frame, color, output)
