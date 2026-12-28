"""
OGDF integration layer.
"""

from __future__ import annotations

import importlib.util
import sys
import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from tmap.index.lsh_forest import LSHForest
    from tmap.index.types import KNNGraph

# =============================================================================
# Load C++ extension
# =============================================================================

_AVAILABLE = False
_IMPORT_ERROR: ImportError | None = None

# These will be set by _load_extension()
LayoutConfig: Any = None
LayoutResult: Any = None
Merger: Any = None
Placer: Any = None
ScalingType: Any = None
UntangleMode: Any = None
_cpp_layout_from_edge_list: Any = None
_cpp_layout_from_knn_arrays: Any = None


def _load_extension() -> bool:
    """
    Load the _tmap_ogdf C++ extension.

    In editable installs, Python code comes from src/ but the compiled
    extension lives in site-packages. We handle this by:
    1. Trying normal import first
    2. Falling back to direct file loading from site-packages
    """
    global _AVAILABLE, _IMPORT_ERROR
    global LayoutConfig, LayoutResult, Merger, Placer, ScalingType, UntangleMode
    global _cpp_layout_from_edge_list, _cpp_layout_from_knn_arrays

    # Try normal import first
    try:
        from tmap.layout import _tmap_ogdf as _mod  # type: ignore

        LayoutConfig = _mod.LayoutConfig
        LayoutResult = _mod.LayoutResult
        Merger = _mod.Merger
        Placer = _mod.Placer
        ScalingType = _mod.ScalingType
        UntangleMode = _mod.UntangleMode
        _cpp_layout_from_edge_list = _mod.layout_from_edge_list
        _cpp_layout_from_knn_arrays = getattr(_mod, "layout_from_knn_arrays", None)
        _AVAILABLE = True
        return True
    except ImportError as e:
        _IMPORT_ERROR = e

    # Fallback: find and load the .so file directly from site-packages
    platlib = Path(sysconfig.get_paths()["platlib"])
    ext_dir = platlib / "tmap" / "layout"

    if not ext_dir.exists():
        return False

    # Find the extension file (name varies by platform)
    ext_files = (
        list(ext_dir.glob("_tmap_ogdf.cpython-*.so"))  # Linux/macOS
        + list(ext_dir.glob("_tmap_ogdf.*.pyd"))  # Windows
        + list(ext_dir.glob("_tmap_ogdf*.dylib"))  # macOS alternative
    )

    if not ext_files:
        return False

    try:
        # Load the extension directly by file path
        spec = importlib.util.spec_from_file_location("_tmap_ogdf", ext_files[0])
        if spec is None or spec.loader is None:
            return False

        module = importlib.util.module_from_spec(spec)
        sys.modules["_tmap_ogdf"] = module  # Cache it
        spec.loader.exec_module(module)

        # Extract the symbols we need
        LayoutConfig = module.LayoutConfig
        LayoutResult = module.LayoutResult
        Merger = module.Merger
        Placer = module.Placer
        ScalingType = module.ScalingType
        UntangleMode = module.UntangleMode
        _cpp_layout_from_edge_list = module.layout_from_edge_list
        _cpp_layout_from_knn_arrays = getattr(module, "layout_from_knn_arrays", None)

        _AVAILABLE = True
        _IMPORT_ERROR = None
        return True

    except Exception as e:
        _IMPORT_ERROR = ImportError(f"Failed to load extension: {e}")
        return False


# Load on module import
_load_extension()


def require_ogdf() -> None:
    """Raise ImportError if OGDF extension is not available."""
    if not _AVAILABLE:
        raise ImportError(
            "OGDF layout extension not available. "
            "Reinstall with bundled OGDF: pip install -e . "
            "If a core-only install was intended, use "
            "pip install -e . --config-settings=cmake.define.TMAP_BUILD_LAYOUT=OFF"
        ) from _IMPORT_ERROR


def layout_from_edge_list(
    vertex_count: int,
    edges: list[tuple[int, int, float]],
    config: Any | None = None,
    create_mst: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]]:
    """
    Compute 2D layout from edge list.

    Parameters
    ----------
    vertex_count : int
        Number of vertices
    edges : list of (source, target, weight)
        Edge list. Weights should be positive.
    config : LayoutConfig, optional
        Layout configuration. If None, uses defaults.
    create_mst : bool, default True
        If True, compute MST first.

    Returns
    -------
    x, y, s, t : ndarrays
        Coordinates and edge topology
    """
    require_ogdf()

    if config is None:
        if LayoutConfig is None:
            raise RuntimeError("LayoutConfig is unavailable")
        config = LayoutConfig()
    if _cpp_layout_from_edge_list is None:
        raise RuntimeError("OGDF layout function is unavailable")

    result = _cpp_layout_from_edge_list(vertex_count, edges, config, create_mst)

    return (
        np.asarray(result.x, dtype=np.float32),
        np.asarray(result.y, dtype=np.float32),
        np.asarray(result.s, dtype=np.uint32),
        np.asarray(result.t, dtype=np.uint32),
    )


def _layout_from_knn_graph_with_weights(
    knn: KNNGraph,
    config: Any | None = None,
    create_mst: bool = True,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.float32],
]:
    """Compute 2D layout and original edge weights directly from KNNGraph arrays."""
    require_ogdf()

    if config is None:
        if LayoutConfig is None:
            raise RuntimeError("LayoutConfig is unavailable")
        config = LayoutConfig()

    if _cpp_layout_from_knn_arrays is None:
        raise RuntimeError("Rebuild the OGDF extension to enable NumPy k-NN input")
    return _cpp_layout_from_knn_arrays(knn.indices, knn.distances, config, create_mst)


def layout_from_lsh_forest(
    lsh_forest: LSHForest,
    config: Any | None = None,
    create_mst: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]]:
    """
    Compute 2D layout directly from LSHForest.

    Parameters
    ----------
    lsh_forest : LSHForest
        Indexed LSHForest with signatures
    config : LayoutConfig, optional
        Layout configuration. Uses config.k and config.kc for k-NN construction.
    create_mst : bool, default True
        If True, compute MST before layout (recommended for tree visualization)

    Returns
    -------
    x, y, s, t : ndarrays
        x, y: Node coordinates (float32)
        s, t: Edge source/target indices (uint32) - edges in the final layout

    Example
    -------
    >>> from tmap import MinHash, LSHForest
    >>> from tmap.layout import layout_from_lsh_forest, LayoutConfig
    >>>
    >>> # Build LSHForest
    >>> mh = MinHash(num_perm=128)
    >>> sigs = mh.batch_from_binary_array(fingerprints)
    >>> lsh = LSHForest(d=128)
    >>> lsh.batch_add(sigs)
    >>> lsh.index()
    >>>
    >>> # Compute layout with custom config
    >>> cfg = LayoutConfig()
    >>> cfg.k = 20
    >>> cfg.kc = 50
    >>> cfg.node_size = 1/30
    >>> cfg.mmm_repeats = 2
    >>> x, y, s, t = layout_from_lsh_forest(lsh, cfg)
    """
    require_ogdf()

    if config is None:
        if LayoutConfig is None:
            raise RuntimeError("LayoutConfig is unavailable")
        config = LayoutConfig()
    if _cpp_layout_from_edge_list is None:
        raise RuntimeError("OGDF layout function is unavailable")

    # Build k-NN graph using config parameters
    knn = lsh_forest.get_knn_graph(k=config.k, kc=config.kc)

    x, y, s, t, _ = _layout_from_knn_graph_with_weights(knn, config=config, create_mst=create_mst)
    return x, y, s, t


def layout_from_knn_graph(
    knn: KNNGraph,
    config: Any | None = None,
    create_mst: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]]:
    """
    Compute 2D layout from a k-NN graph.

    This is useful when you've already computed the k-NN graph separately
    but want OGDF to compute the MST (recommended for better connectivity).

    Parameters
    ----------
    knn : KNNGraph
        k-NN graph from LSHForest, USearch, or another source.
    config : LayoutConfig, optional
        Layout configuration
    create_mst : bool, default True
        If True, compute MST before layout

    Returns
    -------
    x, y, s, t : ndarrays
        Coordinates and edge topology
    """
    require_ogdf()

    if config is None:
        if LayoutConfig is None:
            raise RuntimeError("LayoutConfig is unavailable")
        config = LayoutConfig()
    if _cpp_layout_from_edge_list is None:
        raise RuntimeError("OGDF layout function is unavailable")

    x, y, s, t, _ = _layout_from_knn_graph_with_weights(knn, config=config, create_mst=create_mst)
    return x, y, s, t


__all__ = [
    "_AVAILABLE",
    "require_ogdf",
    "LayoutConfig",
    "Placer",
    "Merger",
    "ScalingType",
    "layout_from_edge_list",
    "layout_from_lsh_forest",
    "layout_from_knn_graph",
]
