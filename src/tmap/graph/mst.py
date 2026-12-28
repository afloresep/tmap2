"""Tree extraction from k-NN graphs."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmap.graph.types import Tree
from tmap.index.types import KNNGraph


def _lookup_edge_weights_from_knn(
    knn: KNNGraph,
    s: NDArray[np.int32] | NDArray[np.uint32],
    t: NDArray[np.int32] | NDArray[np.uint32],
) -> NDArray[np.float32]:
    """Vectorized O(m * k) lookup of minimum undirected k-NN weights for MST edges."""
    m = len(s)
    weights = np.ones(m, dtype=np.float32)
    if m == 0 or knn.k == 0:
        return weights

    indices = knn.indices
    distances = knn.distances
    # Process in chunks to keep temporary memory bounded (< 16 MB even for large k)
    chunk_size = 65_536
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        s_chunk = s[start:end].astype(np.intp, copy=False)
        t_chunk = t[start:end].astype(np.intp, copy=False)

        d_st = np.where(indices[s_chunk] == t_chunk[:, None], distances[s_chunk], np.inf)
        d_ts = np.where(indices[t_chunk] == s_chunk[:, None], distances[t_chunk], np.inf)
        w_min = np.minimum(np.min(d_st, axis=1), np.min(d_ts, axis=1))
        finite = np.isfinite(w_min)
        weights[start:end] = np.where(finite, w_min, 1.0).astype(np.float32, copy=False)

    return weights


def _tree_from_ogdf_edges(
    knn: KNNGraph,
    s: NDArray[np.uint32],
    t: NDArray[np.uint32],
    weights: NDArray[np.float32] | None = None,
) -> Tree:
    """Build a Tree from the selected edges and their original k-NN weights."""
    if len(s) == 0:
        return Tree(
            n_nodes=knn.n_nodes,
            edges=np.empty((0, 2), dtype=np.int32),
            weights=np.empty(0, dtype=np.float32),
            root=0,
        )

    s_i32 = s.astype(np.int32, copy=False)
    t_i32 = t.astype(np.int32, copy=False)
    edges = np.column_stack([s_i32, t_i32])

    if weights is not None and len(weights) == len(edges):
        edge_weights = np.asarray(weights, dtype=np.float32)
    else:
        edge_weights = _lookup_edge_weights_from_knn(knn, s_i32, t_i32)

    degree = np.bincount(s_i32, minlength=knn.n_nodes) + np.bincount(t_i32, minlength=knn.n_nodes)

    return Tree(
        n_nodes=knn.n_nodes,
        edges=edges,
        weights=edge_weights,
        root=int(np.argmax(degree)),
    )


def tree_from_knn_graph(knn: KNNGraph, config: Any | None = None) -> Tree:
    """Extract a weighted tree with the native layout backend."""
    from tmap.layout._ogdf import LayoutConfig, _layout_from_knn_graph_with_weights

    if config is None and LayoutConfig is not None:
        config = LayoutConfig()
        config.fme_iterations = 1
        config.deterministic = True
        config.seed = 0
        # This path only needs the MST topology (s, t), not coordinates, so skip
        # the (now default-on) adaptive layout work and crossing-reduction pass.
        config.adaptive = False
        config.untangle = False

    _, _, s, t, w = _layout_from_knn_graph_with_weights(knn, config=config, create_mst=True)
    return _tree_from_ogdf_edges(knn, s, t, weights=w)
