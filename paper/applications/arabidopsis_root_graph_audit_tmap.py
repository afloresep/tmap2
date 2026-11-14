"""Ad hoc graph-audit example for the Shahan et al. Arabidopsis root atlas.

This script intentionally keeps the proposed graph utilities local. The goal is
to test whether these summaries are useful for single-cell biology before
promoting anything into ``tmap.graph.analysis``.

Data source:
    Shahan et al. 2022, Developmental Cell, GEO GSE152766.

Input:
    examples/data/shahan_root/ground_tissue.h5ad

Outputs:
    paper/images/arabidopsis_root_graph_audit_tmap.png
    paper/images/arabidopsis_root_graph_audit_tmap.html
    examples/arabidopsis_root_graph_audit_report.txt
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from numpy.typing import NDArray
from scipy.stats import spearmanr

from tmap import TMAP

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "shahan_root" / "ground_tissue.h5ad"
IMG_DIR = HERE.parent / "images"
REPORT_PATH = HERE / "arabidopsis_root_graph_audit_report.txt"

CELL_TYPE_COLORS = {
    "Cortex": "#1f77b4",
    "Endodermis": "#ff7f0e",
    "Quiescent Center": "#2ca02c",
}
ROLE_COLORS = {
    "other": "#b8b8b8",
    "leaf": "#377eb8",
    "branch_point": "#e41a1c",
    "qc_to_endodermis_path": "#222222",
}
DEFAULT_MARKERS = ("SCR", "MYB36", "CASP1")


@dataclass(slots=True)
class ShahanAtlas:
    """Minimal typed view into the converted h5ad."""

    X_pca: NDArray[np.float32]
    X_umap: NDArray[np.float32]
    obs: pd.DataFrame
    var_names: NDArray[np.str_]
    expression: NDArray[np.float32]


@dataclass(slots=True)
class RootedTree:
    """Parent/depth arrays for descendant-style summaries."""

    parent: NDArray[np.int32]
    depth: NDArray[np.int32]
    order: NDArray[np.int32]


@dataclass(slots=True)
class BranchSubtreeSummary:
    """One child branch leaving a graph branch point."""

    branch_node: int
    child_node: int
    size: int
    dominant_label: str
    purity: float
    log_odds: float


def load_shahan_atlas(path: Path) -> ShahanAtlas:
    """Load the compact h5ad generated from the Shahan ground-tissue atlas."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run examples/data/shahan_root/prepare.R first."
        )

    adata = ad.read_h5ad(path)
    if "X_pca" not in adata.obsm:
        raise KeyError(f"X_pca is missing from {path}; available: {list(adata.obsm)}")
    if "X_umap" not in adata.obsm:
        raise KeyError(f"X_umap is missing from {path}; available: {list(adata.obsm)}")

    expression = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    return ShahanAtlas(
        X_pca=np.asarray(adata.obsm["X_pca"], dtype=np.float32),
        X_umap=np.asarray(adata.obsm["X_umap"], dtype=np.float32),
        obs=adata.obs.copy(),
        var_names=np.asarray(adata.var_names, dtype=str),
        expression=np.asarray(expression, dtype=np.float32),
    )


def label_array(obs: pd.DataFrame, column: str) -> NDArray[np.str_]:
    """Return a string label array from an obs column."""
    if column not in obs:
        raise KeyError(f"Column {column!r} is missing. Available columns: {list(obs.columns)}")
    return obs[column].astype(str).to_numpy()


def numeric_obs(obs: pd.DataFrame, column: str) -> NDArray[np.float32]:
    """Return a numeric obs column, coercing non-numeric values to NaN."""
    if column not in obs:
        raise KeyError(f"Column {column!r} is missing. Available columns: {list(obs.columns)}")
    return pd.to_numeric(obs[column], errors="coerce").to_numpy(dtype=np.float32)


def pick_centroid_cell(X: NDArray, labels: NDArray, label: str) -> int:
    """Pick the cell nearest the PCA centroid for a given biological label."""
    mask = labels == label
    if not mask.any():
        raise ValueError(f"No cells with label={label!r}. Available: {sorted(set(labels))}")
    pool = np.flatnonzero(mask)
    centroid = X[pool].mean(axis=0)
    return int(pool[np.argmin(np.linalg.norm(X[pool] - centroid, axis=1))])


def pick_terminal_cell(values: NDArray, labels: NDArray, label: str) -> int:
    """Pick the highest-valued cell for a label, used here as mature endpoint."""
    mask = labels == label
    finite = np.isfinite(values)
    pool = np.flatnonzero(mask & finite)
    if pool.size == 0:
        raise ValueError(f"No finite cells with label={label!r}.")
    return int(pool[np.argmax(values[pool])])


def node_degrees(tree) -> NDArray[np.int32]:
    """Degree of each node in the TMAP tree."""
    return np.bincount(tree.edges.ravel(), minlength=tree.n_nodes).astype(np.int32)


def leaf_nodes(tree) -> NDArray[np.int32]:
    """Terminal nodes in the tree, a proxy for terminal cell states."""
    degrees = node_degrees(tree)
    if tree.n_nodes == 1:
        return np.asarray([0], dtype=np.int32)
    return np.flatnonzero(degrees == 1).astype(np.int32)


def branch_points(tree, min_degree: int = 3) -> NDArray[np.int32]:
    """Nodes where three or more tree arms meet."""
    return np.flatnonzero(node_degrees(tree) >= min_degree).astype(np.int32)


def descendant_sizes(tree, rooted: RootedTree) -> NDArray[np.int32]:
    """Number of descendant nodes when the tree is oriented from the root."""
    sizes = np.ones(tree.n_nodes, dtype=np.int32)
    for node in rooted.order[::-1]:
        node_parent = rooted.parent[node]
        if node_parent >= 0:
            sizes[node_parent] += sizes[node]
    return sizes


def major_branch_points(
    tree,
    rooted: RootedTree,
    *,
    min_child_subtree_size: int = 80,
    min_child_arms: int = 2,
) -> NDArray[np.int32]:
    """Branch points with at least two sizeable outgoing rooted arms."""
    sizes = descendant_sizes(tree, rooted)
    raw_branches = set(int(x) for x in branch_points(tree))
    arm_counts = np.zeros(tree.n_nodes, dtype=np.int32)
    for child, parent in enumerate(rooted.parent):
        if parent >= 0 and int(parent) in raw_branches and sizes[child] >= min_child_subtree_size:
            arm_counts[parent] += 1
    return np.flatnonzero(arm_counts >= min_child_arms).astype(np.int32)


def rooted_tree(tree, root: int) -> RootedTree:
    """Orient the undirected tree away from a biological root cell."""
    parent = np.full(tree.n_nodes, -1, dtype=np.int32)
    depth = np.full(tree.n_nodes, -1, dtype=np.int32)
    order: list[int] = []
    for node, parent_node, node_depth in tree.bfs(root):
        parent[node] = -1 if parent_node is None else int(parent_node)
        depth[node] = int(node_depth)
        order.append(int(node))
    return RootedTree(parent=parent, depth=depth, order=np.asarray(order, dtype=np.int32))


def edge_label_boundary(tree, labels: NDArray) -> NDArray[np.bool_]:
    """Boolean edge mask for edges joining different labels."""
    edges = tree.edges
    return labels[edges[:, 0]] != labels[edges[:, 1]]


def edge_delta(tree, values: NDArray) -> NDArray[np.float32]:
    """Absolute continuous-value jump along every tree edge."""
    edges = tree.edges
    return np.abs(values[edges[:, 0]] - values[edges[:, 1]]).astype(np.float32)


def incident_mean(tree, edge_values: NDArray) -> NDArray[np.float32]:
    """Mean incident edge value per node."""
    total = np.zeros(tree.n_nodes, dtype=np.float32)
    counts = np.zeros(tree.n_nodes, dtype=np.float32)
    for edge_idx, (src, dst) in enumerate(tree.edges):
        value = float(edge_values[edge_idx])
        total[src] += value
        total[dst] += value
        counts[src] += 1.0
        counts[dst] += 1.0
    return np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)


def neighbor_label_boundary_fraction(tree, labels: NDArray) -> NDArray[np.float32]:
    """Fraction of a node's neighbors that carry a different label."""
    boundary_edges = edge_label_boundary(tree, labels).astype(np.float32)
    return incident_mean(tree, boundary_edges)


def branch_subtree_summaries(
    tree,
    labels: NDArray,
    rooted: RootedTree,
    branches: NDArray,
    *,
    min_size: int = 80,
    top_k: int = 10,
    per_label: int = 4,
) -> list[BranchSubtreeSummary]:
    """Summarize each child subtree leaving a graph branch point.

    A row answers: if we stand at this branch point and follow one outgoing
    child arm away from the QC root, how label-pure is the descendant subtree?
    """
    unique, label_codes = np.unique(labels, return_inverse=True)
    n_labels = len(unique)
    counts = np.zeros((tree.n_nodes, n_labels), dtype=np.int32)
    counts[np.arange(tree.n_nodes), label_codes] = 1
    sizes = np.ones(tree.n_nodes, dtype=np.int32)

    for node in rooted.order[::-1]:
        node_parent = rooted.parent[node]
        if node_parent >= 0:
            counts[node_parent] += counts[node]
            sizes[node_parent] += sizes[node]

    total_counts = counts[rooted.order[0]].astype(np.float64)
    total_size = float(sizes[rooted.order[0]])
    branch_set = set(int(x) for x in branches)
    candidates: list[BranchSubtreeSummary] = []

    for child in range(tree.n_nodes):
        parent = int(rooted.parent[child])
        if parent not in branch_set or sizes[child] < min_size:
            continue
        inside = counts[child].astype(np.float64)
        outside = total_counts - inside
        dominant_idx = int(np.argmax(inside))
        dominant = str(unique[dominant_idx])
        size = int(sizes[child])
        purity = float(inside[dominant_idx] / size)

        a = inside[dominant_idx] + 0.5
        b = (size - inside[dominant_idx]) + 0.5
        c = outside[dominant_idx] + 0.5
        d = (total_size - size - outside[dominant_idx]) + 0.5
        candidates.append(
            BranchSubtreeSummary(
                branch_node=parent,
                child_node=int(child),
                size=size,
                dominant_label=dominant,
                purity=purity,
                log_odds=float(np.log2((a / b) / (c / d))),
            )
        )

    candidates.sort(key=lambda r: (r.purity, r.size), reverse=True)

    def is_ancestor(ancestor: int, node: int) -> bool:
        while node >= 0 and rooted.depth[node] >= rooted.depth[ancestor]:
            if node == ancestor:
                return True
            node = int(rooted.parent[node])
        return False

    selected: list[BranchSubtreeSummary] = []
    selected_by_label: dict[str, int] = {}
    for row in candidates:
        if selected_by_label.get(row.dominant_label, 0) >= per_label:
            continue
        overlaps = any(
            is_ancestor(row.child_node, prev.child_node)
            or is_ancestor(prev.child_node, row.child_node)
            for prev in selected
        )
        if overlaps:
            continue
        selected.append(row)
        selected_by_label[row.dominant_label] = selected_by_label.get(row.dominant_label, 0) + 1
        if len(selected) == top_k:
            break

    return selected


def marker_expression(
    expression: NDArray,
    var_names: NDArray,
    markers: tuple[str, ...],
) -> dict[str, NDArray[np.float32]]:
    """Extract marker columns by name."""
    name_to_col = {str(name): i for i, name in enumerate(var_names)}
    out: dict[str, NDArray[np.float32]] = {}
    for marker in markers:
        if marker in name_to_col:
            out[marker] = expression[:, name_to_col[marker]].astype(np.float32, copy=False)
    return out


def rolling_mean(values: NDArray, window: int = 31) -> NDArray[np.float32]:
    """Centered rolling mean with edge padding via pandas."""
    if len(values) == 0:
        return np.asarray([], dtype=np.float32)
    window = max(3, min(window, len(values)))
    if window % 2 == 0:
        window -= 1
    return (
        pd.Series(np.asarray(values, dtype=np.float32))
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )


def path_marker_trends(
    expression: NDArray,
    var_names: NDArray,
    markers: tuple[str, ...],
    path: NDArray,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, float]]:
    """Marker expression and smoothed Spearman trend along a tree path."""
    all_markers = marker_expression(expression, var_names, markers)
    path_values: dict[str, NDArray[np.float32]] = {}
    trends: dict[str, float] = {}
    hops = np.arange(len(path), dtype=np.float32)
    for name, values in all_markers.items():
        raw = values[path]
        smooth = rolling_mean(raw)
        path_values[name] = smooth
        if len(smooth) < 3 or np.nanmax(smooth) == np.nanmin(smooth):
            trends[name] = 0.0
        else:
            trends[name] = float(spearmanr(hops, smooth, nan_policy="omit").statistic)
    return path_values, trends


def graph_role_labels(
    n_nodes: int,
    leaves: NDArray,
    branches: NDArray,
    path: NDArray,
) -> NDArray[np.str_]:
    """Categorical node role layer for the interactive HTML."""
    roles = np.full(n_nodes, "other", dtype=object)
    roles[leaves] = "leaf"
    roles[branches] = "branch_point"
    roles[path] = "qc_to_endodermis_path"
    return roles.astype(str)


def tmap_path_hop(n_nodes: int, path: NDArray) -> NDArray[np.float32]:
    """Continuous path-hop layer; non-path cells are -1."""
    hops = np.full(n_nodes, -1.0, dtype=np.float32)
    hops[path] = np.arange(len(path), dtype=np.float32)
    return hops


def draw_edges(ax, coords: NDArray, edges: NDArray, *, alpha: float = 0.12) -> None:
    """Draw tree edges efficiently as one LineCollection."""
    segments = coords[edges]
    ax.add_collection(LineCollection(segments, colors="#333333", linewidths=0.25, alpha=alpha))


def scatter_labels(ax, coords: NDArray, labels: NDArray, *, s: float = 2.0) -> None:
    """Scatter points using the fixed cell-type palette."""
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        color = CELL_TYPE_COLORS.get(str(label), "#888888")
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=s,
            c=color,
            linewidths=0,
            alpha=0.75,
            label=str(label),
        )


def finish_map_axis(ax, title: str) -> None:
    """Shared axis formatting for map panels."""
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")


def scatter_continuous(
    fig,
    ax,
    coords: NDArray,
    values: NDArray,
    *,
    title: str,
    colorbar_label: str,
    cmap: str = "viridis",
) -> None:
    """Scatter a continuous biological variable with a colorbar."""
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    ax.scatter(coords[~finite, 0], coords[~finite, 1], c="#d0d0d0", s=1.5, linewidths=0)
    points = ax.scatter(
        coords[finite, 0],
        coords[finite, 1],
        c=values[finite],
        cmap=cmap,
        s=2.0,
        linewidths=0,
        alpha=0.85,
    )
    fig.colorbar(points, ax=ax, fraction=0.04, pad=0.01, label=colorbar_label)
    finish_map_axis(ax, title)


def plot_audit_panel(
    *,
    X_umap: NDArray,
    model: TMAP,
    labels: NDArray,
    consensus_time: NDArray,
    rooted_depth: NDArray,
    markers: dict[str, NDArray[np.float32]],
    out_path: Path,
) -> None:
    """Static PNG with only biology-facing layers."""
    layout = model.embedding_
    tree = model.tree_
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), dpi=160)

    ax = axes[0, 0]
    scatter_labels(ax, X_umap, labels)
    finish_map_axis(ax, "Published UMAP, cell type")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)

    ax = axes[0, 1]
    draw_edges(ax, layout, tree.edges)
    scatter_labels(ax, layout, labels)
    finish_map_axis(ax, "TMAP, same labels")

    scatter_continuous(
        fig,
        axes[0, 2],
        layout,
        consensus_time,
        title="TMAP, paper consensus pseudotime",
        colorbar_label="Paper pseudotime",
    )
    scatter_continuous(
        fig,
        axes[1, 0],
        layout,
        rooted_depth,
        title="TMAP, tree depth from QC",
        colorbar_label="Tree hops from QC",
        cmap="magma",
    )

    marker_panels = [name for name in ("MYB36", "CASP1") if name in markers]
    marker_axes = [axes[1, 1], axes[1, 2]]
    for ax, marker in zip(marker_axes, marker_panels, strict=False):
        scatter_continuous(
            fig,
            ax,
            layout,
            markers[marker],
            title=f"TMAP, {marker} expression",
            colorbar_label="Expression",
            cmap="plasma",
        )
    for ax in marker_axes[len(marker_panels):]:
        ax.set_axis_off()

    fig.suptitle("Biology-facing TMAP views of the Shahan root ground-tissue atlas", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_interactive_html(
    *,
    model: TMAP,
    cell_ids: list[str],
    labels: NDArray,
    consensus_time: NDArray,
    rooted_depth: NDArray,
    markers: dict[str, NDArray[np.float32]],
    out_path: Path,
) -> Path:
    """Write an interactive HTML with biology-facing color layers."""
    viz = model.to_tmapviz()
    viz.title = "Arabidopsis root biology-facing TMAP2"
    viz.point_size = 3.0
    viz.edge_opacity = 0.18
    viz.edge_width = 0.45
    viz.add_color_layout("cell_type", labels.tolist(), categorical=True, color=CELL_TYPE_COLORS)
    viz.add_color_layout("paper_consensus_pseudotime", consensus_time.astype(np.float32))
    viz.add_color_layout("tree_depth_from_QC", rooted_depth.astype(np.float32))
    for marker, values in markers.items():
        viz.add_color_layout(f"{marker}_expression", values.astype(np.float32))
    viz.add_label("cell_id", cell_ids)
    viz.filterable = ["cell_type"]
    return viz.write_html(out_path)


def write_report(
    *,
    path: Path,
    n_cells: int,
    labels: NDArray,
    root_label: str,
    target_label: str,
    root: int,
    target: int,
    rho: float,
    depth_rho: float,
    leaves: NDArray,
    branches: NDArray,
    major_branches: NDArray,
    boundary_edges: NDArray,
    edge_time_delta: NDArray,
    path_nodes: NDArray,
    marker_trends: dict[str, float],
    subtree_rows: list[BranchSubtreeSummary],
    png_path: Path,
    html_path: Path,
) -> None:
    """Write a compact text report for the biological interpretation."""
    counts = pd.Series(labels).value_counts()
    boundary_count = int(boundary_edges.sum())
    lines = [
        "Arabidopsis root ground-tissue graph audit with local TMAP utilities",
        "Source: Shahan et al. 2022, GEO GSE152766, ground-tissue sub-atlas",
        "",
        "Data manipulation:",
        "  - Used the existing compact h5ad exported from the Seurat object.",
        "  - Fit TMAP on published PCA coordinates only; no marker expression was used for layout.",
        "  - n_neighbors=30 to match the paper's UMAP neighborhood setting.",
        "  - Graph summaries below are local ad hoc functions, not tmap.graph.analysis API.",
        "",
        f"Cells: {n_cells:,}",
        "Cell type counts:",
    ]
    for label, count in counts.items():
        lines.append(f"  {label}: {int(count):,}")

    lines.extend(
        [
            "",
            "Utility outputs:",
            f"  leaf_nodes: {len(leaves):,} terminal tips in the tree.",
            f"  branch_points(min_degree=3): {len(branches):,} candidate branch/decision nodes.",
            (
                "  major_branch_points: "
                f"{len(major_branches):,} branch points with at least two sizeable child arms."
            ),
            (
                "  edge_label_boundary: "
                f"{boundary_count:,}/{len(boundary_edges):,} edges cross cell-type labels "
                f"({boundary_count / len(boundary_edges):.1%})."
            ),
            (
                "  edge_delta(consensus_time): "
                f"mean={float(np.nanmean(edge_time_delta)):.4f}, "
                f"median={float(np.nanmedian(edge_time_delta)):.4f}, "
                f"p95={float(np.nanpercentile(edge_time_delta, 95)):.4f}."
            ),
            (
                "  edge_delta on boundary edges: "
                f"mean={float(np.nanmean(edge_time_delta[boundary_edges])):.4f}; "
                f"same-label mean={float(np.nanmean(edge_time_delta[~boundary_edges])):.4f}."
            ),
            (
                "  tree pseudotime: "
                f"Spearman(TMAP distance from {root_label}, consensus_time)={rho:.3f}."
            ),
            (
                "  rooted tree depth: "
                f"Spearman(hops from {root_label}, consensus_time)={depth_rho:.3f}."
            ),
            (
                "  path_marker_trends: "
                f"{root_label} node {root} to terminal {target_label} node {target}, "
                f"{len(path_nodes):,} hops."
            ),
        ]
    )
    for marker, trend in marker_trends.items():
        lines.append(f"    {marker}: Spearman(smoothed expression, path hop)={trend:+.3f}")

    lines.extend(["", "Top branch-defined subtrees by dominant-label purity:"])
    if subtree_rows:
        for row in subtree_rows:
            lines.append(
                "  "
                f"branch={row.branch_node} child={row.child_node} "
                f"size={row.size:,} dominant={row.dominant_label} "
                f"purity={row.purity:.3f} log2_odds={row.log_odds:+.2f}"
            )
    else:
        lines.append("  No branch subtrees passed the min_size threshold.")

    lines.extend(
        [
            "",
            f"PNG panel: {png_path}",
            f"Interactive HTML: {html_path}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=DATA_PATH)
    p.add_argument("--n-neighbors", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--root-label", type=str, default="Quiescent Center")
    p.add_argument("--target-label", type=str, default="Endodermis")
    p.add_argument("--cell-type-column", type=str, default="celltype.anno")
    p.add_argument("--time-column", type=str, default="consensus_time")
    p.add_argument("--min-branch-subtree-size", type=int, default=80)
    p.add_argument("--png", type=Path, default=IMG_DIR / "arabidopsis_root_graph_audit_tmap.png")
    p.add_argument("--html", type=Path, default=IMG_DIR / "arabidopsis_root_graph_audit_tmap.html")
    p.add_argument("--report", type=Path, default=REPORT_PATH)
    return p


def main() -> None:
    args = build_parser().parse_args()
    atlas = load_shahan_atlas(args.path)
    cell_types = label_array(atlas.obs, args.cell_type_column)
    consensus_time = numeric_obs(atlas.obs, args.time_column)

    print(f"Loaded {atlas.X_pca.shape[0]:,} cells from {args.path}")
    print("Fitting TMAP on published PCA coordinates...")
    model = TMAP(
        metric="cosine",
        n_neighbors=args.n_neighbors,
        seed=args.seed,
        store_index=True,
    ).fit(atlas.X_pca)

    tree = model.tree_
    root = pick_centroid_cell(atlas.X_pca, cell_types, args.root_label)
    rooted = rooted_tree(tree, root)
    tmap_pseudotime = np.asarray(tree.distances_from(root), dtype=np.float32)
    finite = np.isfinite(consensus_time) & np.isfinite(tmap_pseudotime)
    rho = float(spearmanr(tmap_pseudotime[finite], consensus_time[finite]).statistic)
    finite_depth = np.isfinite(consensus_time) & (rooted.depth >= 0)
    depth_rho = float(spearmanr(rooted.depth[finite_depth], consensus_time[finite_depth]).statistic)

    target = pick_terminal_cell(consensus_time, cell_types, args.target_label)
    path_nodes = np.asarray(tree.path(root, target), dtype=np.int32)
    leaves = leaf_nodes(tree)
    branches = branch_points(tree)
    major_branches = major_branch_points(
        tree,
        rooted,
        min_child_subtree_size=args.min_branch_subtree_size,
    )
    boundary_edges = edge_label_boundary(tree, cell_types)
    edge_time_delta = edge_delta(tree, consensus_time)
    markers = marker_expression(atlas.expression, atlas.var_names, DEFAULT_MARKERS)
    _, marker_trends = path_marker_trends(
        atlas.expression, atlas.var_names, DEFAULT_MARKERS, path_nodes
    )
    subtree_rows = branch_subtree_summaries(
        tree,
        cell_types,
        rooted,
        branches,
        min_size=args.min_branch_subtree_size,
    )

    print("Writing biology-facing PNG panel...")
    plot_audit_panel(
        X_umap=atlas.X_umap,
        model=model,
        labels=cell_types,
        consensus_time=consensus_time,
        rooted_depth=rooted.depth.astype(np.float32),
        markers=markers,
        out_path=args.png,
    )

    print("Writing interactive HTML with biology-facing layers...")
    html_path = write_interactive_html(
        model=model,
        cell_ids=atlas.obs.index.astype(str).tolist(),
        labels=cell_types,
        consensus_time=consensus_time,
        rooted_depth=rooted.depth.astype(np.float32),
        markers=markers,
        out_path=args.html,
    )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        path=args.report,
        n_cells=atlas.X_pca.shape[0],
        labels=cell_types,
        root_label=args.root_label,
        target_label=args.target_label,
        root=root,
        target=target,
        rho=rho,
        depth_rho=depth_rho,
        leaves=leaves,
        branches=branches,
        major_branches=major_branches,
        boundary_edges=boundary_edges,
        edge_time_delta=edge_time_delta,
        path_nodes=path_nodes,
        marker_trends=marker_trends,
        subtree_rows=subtree_rows,
        png_path=args.png,
        html_path=html_path,
    )

    print(f"PNG: {args.png}")
    print(f"HTML: {html_path}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
