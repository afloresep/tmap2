"""Tree analysis utilities for TMAP.

Functions for analyzing properties of a fitted TMAP tree: boundary
detection, confusion matrices, edge gradients, subtree purity, and
path extraction.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import breadth_first_order

from tmap.graph.types import Tree


def boundary_edges(tree: Tree, labels: NDArray) -> NDArray[np.intp]:
    """Return indices of edges connecting nodes with different labels.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    labels : array-like of shape (n_nodes,)
        Per-node labels (categorical strings or integers).

    Returns
    -------
    NDArray[np.intp]
        Edge indices where labels differ across the edge.
    """
    labels = np.asarray(labels)
    if len(labels) < tree.n_nodes:
        raise ValueError(f"labels has {len(labels)} elements but tree has {tree.n_nodes} nodes.")
    mask = labels[tree.edges[:, 0]] != labels[tree.edges[:, 1]]
    return np.where(mask)[0]


def confusion_matrix_from_tree(
    tree: Tree,
    labels: NDArray,
) -> tuple[NDArray[np.int64], list]:
    """Build a confusion matrix from tree edge topology.

    Counts how many tree edges connect each pair of label values.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    labels : array-like of shape (n_nodes,)
        Per-node labels.

    Returns
    -------
    cmat : NDArray[np.int64]
        Symmetric matrix of shape (n_classes, n_classes).
    classes : list
        Sorted unique label values (index into cmat rows/columns).
    """
    labels_arr = np.asarray(labels)
    try:
        unique_vals, inv = np.unique(labels_arr, return_inverse=True)
        classes = unique_vals.tolist()
    except TypeError:
        raw = labels_arr.tolist()
        classes = sorted(set(raw))
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        inv = np.fromiter((cls_to_idx[v] for v in raw), dtype=np.intp, count=len(raw))

    n = len(classes)
    if n == 0 or len(tree.edges) == 0:
        return np.zeros((n, n), dtype=np.int64), classes

    src_cls = inv[tree.edges[:, 0]]
    tgt_cls = inv[tree.edges[:, 1]]
    total_bins = n * n
    flat_counts = np.bincount(src_cls * n + tgt_cls, minlength=total_bins) + np.bincount(
        tgt_cls * n + src_cls, minlength=total_bins
    )
    cmat = flat_counts.reshape(n, n).astype(np.int64, copy=False)
    return cmat, classes


def edge_delta(tree: Tree, values: NDArray) -> NDArray[np.float64]:
    """Compute absolute value change across each tree edge.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    values : array-like of shape (n_nodes,)
        Per-node continuous values.

    Returns
    -------
    NDArray[np.float64]
        Absolute deltas, shape (n_edges,).
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) < tree.n_nodes:
        raise ValueError(f"values has {len(values)} elements but tree has {tree.n_nodes} nodes.")
    return np.abs(values[tree.edges[:, 0]] - values[tree.edges[:, 1]])


def path_properties(
    tree: Tree,
    from_idx: int,
    to_idx: int,
    values: NDArray,
) -> NDArray:
    """Extract node values along the tree path between two points.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    from_idx : int
        Source node.
    to_idx : int
        Target node.
    values : array-like of shape (n_nodes,)
        Per-node values.

    Returns
    -------
    NDArray
        Ordered values along the path (inclusive of endpoints).
    """
    values = np.asarray(values)
    node_path = tree.path(from_idx, to_idx)
    return values[node_path]


def node_diversity(
    tree: Tree,
    method: str = "mean",
) -> NDArray[np.float64]:
    """Per-node diversity from MST edge weights.

    Nodes connected to distant neighbors (high edge weight) are diverse:
    they sit at transitions between clusters. Nodes in tight clusters
    have low diversity.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    method : str, default ``"mean"``
        Aggregation over incident edge weights: ``"mean"``, ``"max"``,
        or ``"median"``.

    Returns
    -------
    NDArray[np.float64]
        Diversity score per node, shape ``(n_nodes,)``.
    """
    valid = {"mean", "max", "median"}
    if method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)}, got {method!r}")

    n = tree.n_nodes
    diversity = np.zeros(n, dtype=np.float64)
    if n == 0 or len(tree.edges) == 0:
        return diversity

    if method == "mean":
        src = tree.edges[:, 0]
        tgt = tree.edges[:, 1]
        w = tree.weights.astype(np.float64, copy=False)
        deg = np.bincount(src, minlength=n) + np.bincount(tgt, minlength=n)
        w_sum = np.bincount(src, weights=w, minlength=n) + np.bincount(tgt, weights=w, minlength=n)
        nz = deg > 0
        diversity[nz] = w_sum[nz] / deg[nz]
        return diversity

    if method == "max":
        src = tree.edges[:, 0]
        tgt = tree.edges[:, 1]
        w = tree.weights.astype(np.float64, copy=False)
        deg = np.bincount(src, minlength=n) + np.bincount(tgt, minlength=n)
        out = np.full(n, -np.inf, dtype=np.float64)
        np.maximum.at(out, src, w)
        np.maximum.at(out, tgt, w)
        out[deg == 0] = 0.0
        return out

    # method == "median": vectorized fast paths for degrees 1, 2, 3 (majority of tree nodes)
    indptr = tree._indptr
    w_csr = tree._weights.astype(np.float64, copy=False)
    deg = np.diff(indptr)

    m1 = deg == 1
    if np.any(m1):
        diversity[m1] = w_csr[indptr[:-1][m1]]

    m2 = deg == 2
    if np.any(m2):
        p2 = indptr[:-1][m2]
        diversity[m2] = 0.5 * (w_csr[p2] + w_csr[p2 + 1])

    m3 = deg == 3
    if np.any(m3):
        p3 = indptr[:-1][m3]
        a = w_csr[p3]
        b = w_csr[p3 + 1]
        c = w_csr[p3 + 2]
        diversity[m3] = (
            (a + b + c) - np.minimum(np.minimum(a, b), c) - np.maximum(np.maximum(a, b), c)
        )

    high_nodes = np.flatnonzero(deg >= 4)
    if high_nodes.size > 0:
        indptr_mv = memoryview(indptr)
        for i in high_nodes.tolist():
            s = indptr_mv[i]
            e = indptr_mv[i + 1]
            arr = np.sort(w_csr[s:e])
            k = e - s
            mid = k >> 1
            diversity[i] = float(arr[mid]) if (k & 1) else 0.5 * float(arr[mid - 1] + arr[mid])

    return diversity


def subtree_purity(
    tree: Tree,
    labels: NDArray,
    min_size: int = 10,
) -> NDArray[np.float64]:
    """Compute label purity for each node's subtree using small-to-large merging.

    Purity = (count of most common label) / (subtree size).
    Subtrees smaller than *min_size* get NaN.

    Runs in O(N log N) worst-case time even on deep chains by always merging
    smaller label-count maps into larger ones and freeing child maps immediately.

    Parameters
    ----------
    tree : Tree
        Fitted tree.
    labels : array-like of shape (n_nodes,)
        Per-node labels.
    min_size : int, default 10
        Minimum subtree size to compute purity.

    Returns
    -------
    NDArray[np.float64]
        Purity per node, shape (n_nodes,). NaN for small subtrees.
    """
    labels_arr = np.asarray(labels)
    n = tree.n_nodes
    purity = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return purity

    try:
        _, codes = np.unique(labels_arr, return_inverse=True)
        codes_list = codes.tolist()
    except TypeError:
        raw = labels_arr.tolist()
        code_map: dict = {}
        codes_list = []
        for v in raw:
            cid = code_map.get(v)
            if cid is None:
                cid = len(code_map)
                code_map[v] = cid
            codes_list.append(cid)

    if len(tree.edges) == 0:
        if 1 >= min_size:
            purity[tree.root] = 1.0
        return purity

    order, predecessors = breadth_first_order(
        tree._to_csr_matrix(weighted=False),
        i_start=tree.root,
        directed=False,
        return_predecessors=True,
    )
    order_list = order.tolist()
    pred_list = predecessors.tolist()

    counts: list[dict[int, int] | None] = [None] * n
    max_cnt = [0] * n
    sub_size = [1] * n

    # Post-order bottom-up accumulation with small-to-large merging
    for node in reversed(order_list):
        c = codes_list[node]
        d = counts[node]
        if d is None:
            d = {c: 1}
            cur_max = 1
        else:
            nv = d.get(c, 0) + 1
            d[c] = nv
            cur_max = max_cnt[node]
            if nv > cur_max:
                cur_max = nv

        sz = sub_size[node]
        if sz >= min_size:
            purity[node] = cur_max / sz

        parent = pred_list[node]
        if parent >= 0:
            sub_size[parent] += sz
            pd = counts[parent]
            if pd is None:
                counts[parent] = d
                max_cnt[parent] = cur_max
            else:
                if len(d) > len(pd):
                    pd, d = d, pd
                    counts[parent] = pd
                    p_max = cur_max
                else:
                    p_max = max_cnt[parent]
                for k, v in d.items():
                    nv = pd.get(k, 0) + v
                    pd[k] = nv
                    if nv > p_max:
                        p_max = nv
                max_cnt[parent] = p_max

        # Release child dict immediately to keep peak memory small
        counts[node] = None

    return purity
