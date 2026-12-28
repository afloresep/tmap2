"""
Type definitions for the graph module.
A tree with N nodes has at most N-1 edges.
We store it as edge list + compact CSR NumPy arrays for fast, low-memory traversal.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra


class _CSRAdjacencyView(Mapping[int, list[tuple[int, float]]]):
    """Read-only dict-like view over a Tree's CSR adjacency arrays.

    Preserves backward compatibility with code or tests inspecting ``tree._adjacency``
    without materializing a Python dict of lists in memory or pickle files.
    """

    __slots__ = ("_tree",)

    def __init__(self, tree: Tree) -> None:
        self._tree = tree

    def __getitem__(self, node: int) -> list[tuple[int, float]]:
        if not (0 <= node < self._tree.n_nodes):
            raise KeyError(node)
        return self._tree.neighbors(node)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self._tree.n_nodes))

    def __len__(self) -> int:
        return self._tree.n_nodes

    def __contains__(self, key: object) -> bool:
        return isinstance(key, (int, np.integer)) and 0 <= int(key) < self._tree.n_nodes


@dataclass(slots=True)
class Tree:
    """
    Tree structure (MST result).

    Attributes:
        n_nodes: Number of nodes
        edges: Array of (source, target) pairs, shape (n_edges, 2)
        weights: Edge weights, shape (n_edges,)
        root: Root node index (usually 0 or node with highest degree)

    Adjacency is stored in compact CSR format (``_indptr``, ``_neighbors``,
    ``_weights``) rather than Python dicts/lists, reducing memory ~10x and
    keeping pickling fast and compact.
    """

    n_nodes: int
    edges: NDArray[np.int32]  # Shape: (n_edges, 2)
    weights: NDArray[np.float32]  # Shape: (n_edges,)
    root: int = 0

    _indptr: NDArray[np.int32] = field(init=False, repr=False, compare=False)
    _neighbors: NDArray[np.int32] = field(init=False, repr=False, compare=False)
    _weights: NDArray[np.float32] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Build compact CSR adjacency arrays for traversal."""
        self._build_adjacency()

    def _build_adjacency(self) -> None:
        """Build undirected CSR adjacency arrays from ``edges`` and ``weights``."""
        n = int(self.n_nodes)
        m = len(self.edges)
        if m == 0:
            self._indptr = np.zeros(n + 1, dtype=np.int32)
            self._neighbors = np.empty(0, dtype=np.int32)
            self._weights = np.empty(0, dtype=np.float32)
            return

        # Interleave both directions to preserve input order within each row.
        u = self.edges.astype(np.int32, copy=False).ravel()
        v = self.edges[:, ::-1].ravel()
        ew = np.repeat(self.weights, 2)

        order = np.argsort(u, kind="stable")
        u_sorted = u[order]
        self._neighbors = np.ascontiguousarray(v[order], dtype=np.int32)
        self._weights = np.ascontiguousarray(ew[order], dtype=np.float32)

        counts = np.bincount(u_sorted, minlength=n)
        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        self._indptr = indptr

    def __getstate__(self) -> tuple[int, NDArray[np.int32], NDArray[np.float32], int]:
        """Serialize only minimal tree arrays; CSR arrays are rebuilt on load."""
        return (self.n_nodes, self.edges, self.weights, self.root)

    def __setstate__(self, state: Any) -> None:
        """Restore tree from compact tuple or legacy pickled dict/slots state."""
        if isinstance(state, tuple) and len(state) == 4:
            self.n_nodes, self.edges, self.weights, self.root = state
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            slot_state = state[1]
            self.n_nodes = slot_state["n_nodes"]
            self.edges = slot_state["edges"]
            self.weights = slot_state["weights"]
            self.root = slot_state.get("root", 0)
        elif isinstance(state, dict):
            self.n_nodes = state["n_nodes"]
            self.edges = state["edges"]
            self.weights = state["weights"]
            self.root = state.get("root", 0)
        else:
            raise ValueError(f"Unsupported Tree pickle state: {type(state)!r}")
        self._build_adjacency()

    @property
    def _adjacency(self) -> _CSRAdjacencyView:
        """Lazy dict-like adjacency view for backward compatibility."""
        return _CSRAdjacencyView(self)

    def _to_csr_matrix(self, *, weighted: bool = True) -> csr_matrix:
        """Return a zero-copy scipy CSR view over the tree's adjacency arrays."""
        data = (
            self._weights.astype(np.float64, copy=False)
            if weighted
            else np.ones(len(self._neighbors), dtype=np.int8)
        )
        return csr_matrix(
            (data, self._neighbors, self._indptr),
            shape=(self.n_nodes, self.n_nodes),
            copy=False,
        )

    def neighbors(self, node: int) -> list[tuple[int, float]]:
        """Get neighbors of a node with their edge weights."""
        start = int(self._indptr[node])
        end = int(self._indptr[node + 1])
        nbrs = self._neighbors[start:end].tolist()
        wts = self._weights[start:end].tolist()
        return list(zip(nbrs, wts))

    def children(self, node: int, parent: int | None = None) -> list[int]:
        """
        Get children of a node (neighbors excluding parent).

        For tree traversal from root downward.
        """
        start = int(self._indptr[node])
        end = int(self._indptr[node + 1])
        nbrs = self._neighbors[start:end].tolist()
        if parent is None:
            return nbrs
        return [neighbor for neighbor in nbrs if neighbor != parent]

    def bfs(self, start: int | None = None) -> Iterator[tuple[int, int | None, int]]:
        """
        Breadth-first traversal from start (default: root).

        Yields: (node, parent, depth)
        """
        start_node = int(start if start is not None else self.root)
        indptr = memoryview(self._indptr)
        neighbors = memoryview(self._neighbors)

        visited = bytearray(self.n_nodes)
        visited[start_node] = 1
        queue: deque[tuple[int, int | None, int]] = deque([(start_node, None, 0)])

        while queue:
            node, parent, depth = queue.popleft()
            yield node, parent, depth

            next_depth = depth + 1
            for neighbor in neighbors[indptr[node] : indptr[node + 1]]:
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    queue.append((neighbor, node, next_depth))

    def dfs(self, start: int | None = None) -> Iterator[tuple[int, int | None, int]]:
        """
        Depth-first traversal from start (default: root).

        Yields: (node, parent, depth)
        """
        start_node = int(start if start is not None else self.root)
        indptr = memoryview(self._indptr)
        neighbors = memoryview(self._neighbors)

        visited = bytearray(self.n_nodes)
        visited[start_node] = 1
        stack: list[tuple[int, int | None, int]] = [(start_node, None, 0)]

        while stack:
            node, parent, depth = stack.pop()
            yield node, parent, depth

            next_depth = depth + 1
            for k in range(indptr[node + 1] - 1, indptr[node] - 1, -1):
                neighbor = neighbors[k]
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    stack.append((neighbor, node, next_depth))

    def subtree_sizes(self) -> NDArray[np.int32]:
        """
        Compute size of subtree rooted at each node.

        Returns array where result[i] = number of nodes in subtree rooted at i.
        """
        sizes: NDArray[np.int32] = np.ones(self.n_nodes, dtype=np.int32)
        if self.n_nodes <= 1 or len(self.edges) == 0:
            return sizes

        order, predecessors = breadth_first_order(
            self._to_csr_matrix(weighted=False),
            i_start=self.root,
            directed=True,
            return_predecessors=True,
        )
        order_mv = memoryview(order)
        pred_mv = memoryview(predecessors)
        sizes_mv = memoryview(sizes)

        for idx in range(len(order_mv) - 1, 0, -1):
            node = order_mv[idx]
            parent = pred_mv[node]
            if parent >= 0:
                sizes_mv[parent] += sizes_mv[node]

        return sizes

    def path(self, from_idx: int, to_idx: int) -> list[int]:
        """Find the unique path between two nodes in the tree.

        Parameters
        ----------
        from_idx : int
            Source node index.
        to_idx : int
            Target node index.

        Returns
        -------
        list[int]
            Ordered node indices from source to target (inclusive).

        Raises
        ------
        ValueError
            If either index is out of range.
        IndexError
            If no path exists (disconnected forest).
        """
        if not (0 <= from_idx < self.n_nodes):
            raise ValueError(f"from_idx={from_idx} out of range [0, {self.n_nodes})")
        if not (0 <= to_idx < self.n_nodes):
            raise ValueError(f"to_idx={to_idx} out of range [0, {self.n_nodes})")
        if from_idx == to_idx:
            return [int(from_idx)]

        _, parents = breadth_first_order(
            self._to_csr_matrix(weighted=False), i_start=from_idx, directed=True
        )
        if parents[to_idx] < 0:
            raise IndexError(f"No path from {from_idx} to {to_idx} (disconnected forest).")
        result = [int(to_idx)]
        while result[-1] != from_idx:
            result.append(int(parents[result[-1]]))
        result.reverse()
        return result

    def distance(self, from_idx: int, to_idx: int) -> float:
        """Sum of edge weights along the unique tree path between two nodes."""
        node_path = self.path(from_idx, to_idx)
        indptr = memoryview(self._indptr)
        neighbors = memoryview(self._neighbors)
        weights = memoryview(self._weights)

        total = 0.0
        for i in range(len(node_path) - 1):
            a, b = node_path[i], node_path[i + 1]
            for k in range(indptr[a], indptr[a + 1]):
                if neighbors[k] == b:
                    total += weights[k]
                    break
        return total

    def hops(self, from_idx: int, to_idx: int) -> int:
        """Number of edges on the unique tree path between two nodes."""
        return len(self.path(from_idx, to_idx)) - 1

    def hops_from(self, source: int) -> NDArray[np.int32]:
        """Hop count from *source* to every other node.

        Unreachable nodes (disconnected forest) receive ``-1``.
        """
        if not (0 <= source < self.n_nodes):
            raise ValueError(f"source={source} out of range [0, {self.n_nodes})")

        hops: NDArray[np.int32] = np.full(self.n_nodes, -1, dtype=np.int32)
        hops[source] = 0
        if len(self.edges) == 0:
            return hops

        order, predecessors = breadth_first_order(
            self._to_csr_matrix(weighted=False),
            i_start=source,
            directed=True,
            return_predecessors=True,
        )
        order_mv = memoryview(order)
        pred_mv = memoryview(predecessors)
        hops_mv = memoryview(hops)

        for idx in range(1, len(order_mv)):
            node = order_mv[idx]
            hops_mv[node] = hops_mv[pred_mv[node]] + 1

        return hops

    def subtree(self, node_idx: int, depth: int | None = None) -> list[int]:
        """Return nodes reachable from *node_idx* within *depth* hops."""
        if not (0 <= node_idx < self.n_nodes):
            raise ValueError(f"node_idx={node_idx} out of range [0, {self.n_nodes})")

        indptr = memoryview(self._indptr)
        neighbors = memoryview(self._neighbors)

        result: list[int] = [int(node_idx)]
        visited = bytearray(self.n_nodes)
        visited[node_idx] = 1
        queue: deque[tuple[int, int]] = deque([(int(node_idx), 0)])

        while queue:
            node, d = queue.popleft()
            if depth is not None and d >= depth:
                continue
            nd = d + 1
            for neighbor in neighbors[indptr[node] : indptr[node + 1]]:
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    result.append(neighbor)
                    queue.append((neighbor, nd))

        return result

    def distances_from(self, source: int) -> NDArray[np.float32]:
        """Tree distance from *source* to every other node.

        Unreachable nodes (disconnected forest) receive ``np.inf``.
        """
        if not (0 <= source < self.n_nodes):
            raise ValueError(f"source={source} out of range [0, {self.n_nodes})")

        if len(self.edges) == 0:
            dist = np.full(self.n_nodes, np.inf, dtype=np.float32)
            dist[source] = 0.0
            return dist

        dist64 = dijkstra(
            self._to_csr_matrix(weighted=True),
            directed=True,
            indices=source,
        )
        return np.asarray(dist64, dtype=np.float32)
