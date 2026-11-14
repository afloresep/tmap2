"""TMAP as a pseudotime proxy on the scVelo pancreas dataset.

This reproduces the useful part of the Arabidopsis graph audit on a second
published single-cell trajectory example. The reference pseudotime is scVelo
latent time from Bergen et al. 2020, computed on pancreatic endocrinogenesis.

Data:
    - Processed ``scvelo-pancreas.h5ad`` from Figshare article 16547649.
    - Original paper: Bergen et al. 2020, Nature Biotechnology.

Outputs:
    paper/images/pancreas_scvelo_pseudotime_tmap.png
    paper/images/pancreas_scvelo_pseudotime_tmap.html
    examples/pancreas_scvelo_pseudotime_report.txt
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

HERE = Path(__file__).parent
DATA_DIR = HERE / "data" / "pancreas_scvelo"
DATA_PATH = DATA_DIR / "scvelo-pancreas.h5ad"
DATA_URL = "https://ndownloader.figshare.com/files/30595479"
IMG_PATH = HERE.parent / "images" / "pancreas_scvelo_pseudotime_tmap.png"
HTML_PATH = HERE.parent / "images" / "pancreas_scvelo_pseudotime_tmap.html"
ZOOM_PATH = HERE.parent / "images" / "pancreas_scvelo_zoom_path.png"
ZOOM_CELL = "GCGCAGTGTCATACTG"
REPORT_PATH = HERE / "pancreas_scvelo_pseudotime_report.txt"

# Cell-cycle phase palette for the zoom panel (Q2, row 2 panel E).
PHASE_COLORS = {"G1": "#4C72B0", "S": "#DD8452", "G2M": "#C44E52"}


@dataclass(slots=True)
class AuditMetrics:
    root_idx: int
    root_cluster: str
    root_score: float
    root_latent_time: float
    depth_rho: float
    weighted_distance_rho: float
    velocity_pseudotime_depth_rho: float
    edge_latent_delta_mean: float
    random_latent_delta_mean: float
    latent_delta_p_le: float
    edge_cluster_same_fraction: float


@dataclass(slots=True)
class RootSweep:
    """Distribution of Spearman ρ across the top-K candidate roots.

    Each entry of ``per_root`` is (cell_index, scVelo_root_probability, rho)
    for one candidate root cell. The summary stats describe how much the ρ
    moves when you pick a different "reasonable" root rather than the single
    argmax cell.
    """

    top_k: int
    per_root: list[tuple[int, float, float]]
    rho_mean: float
    rho_std: float
    rho_min: float
    rho_max: float


def download_if_missing(url: str = DATA_URL, dest: Path = DATA_PATH) -> Path:
    """Download the processed pancreas AnnData object if it is not cached."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tmap2/0.1"})
    with urllib.request.urlopen(req, timeout=300) as response, dest.open("wb") as out:
        out.write(response.read())
    return dest


def load_pancreas(path: Path) -> ad.AnnData:
    """Load and validate the processed scVelo pancreas object."""
    adata = ad.read_h5ad(path)
    required_obs = {"clusters", "clusters_coarse", "latent_time", "root_cells"}
    required_obsm = {"X_pca", "X_umap"}
    missing_obs = required_obs.difference(adata.obs.columns)
    missing_obsm = required_obsm.difference(adata.obsm.keys())
    if missing_obs or missing_obsm:
        raise KeyError(
            f"Missing required fields: obs={sorted(missing_obs)}, obsm={sorted(missing_obsm)}"
        )
    return adata


def root_from_scvelo(adata: ad.AnnData) -> int:
    """Use the highest-probability scVelo root cell as TMAP root."""
    return int(np.nanargmax(adata.obs["root_cells"].to_numpy(dtype=np.float32)))


def rooted_depth(tree, root: int) -> NDArray[np.float32]:
    """Integer tree hops from a root node."""
    depth = np.full(tree.n_nodes, np.nan, dtype=np.float32)
    for node, _, d in tree.bfs(root):
        depth[node] = np.float32(d)
    return depth


def random_delta_means(
    values: NDArray[np.float32],
    *,
    n_pairs: int,
    n_trials: int,
    seed: int,
) -> NDArray[np.float32]:
    """Mean absolute value deltas for random node pairs."""
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(np.isfinite(values))
    means = np.empty(n_trials, dtype=np.float32)
    for i in range(n_trials):
        pairs = rng.choice(valid, size=(n_pairs, 2), replace=True)
        means[i] = np.mean(np.abs(values[pairs[:, 0]] - values[pairs[:, 1]]))
    return means


def root_sensitivity_sweep(
    *,
    tree,
    adata: ad.AnnData,
    top_k: int,
) -> RootSweep:
    """Re-score the same TMAP tree under the top-K scVelo root candidates.

    The TMAP layout is independent of the root, so we fit once and only
    recompute tree depth for each candidate. ``top_k`` candidates are taken
    as the cells with the largest ``adata.obs['root_cells']`` probability.
    """
    root_scores = adata.obs["root_cells"].to_numpy(dtype=np.float32)
    latent = adata.obs["latent_time"].to_numpy(dtype=np.float32)
    finite = np.isfinite(root_scores)
    masked = np.where(finite, root_scores, -np.inf)
    top_indices = np.argsort(masked)[::-1][:top_k]

    per_root: list[tuple[int, float, float]] = []
    for root in top_indices:
        depth = rooted_depth(tree, int(root))
        valid = np.isfinite(depth) & np.isfinite(latent)
        rho = float(spearmanr(depth[valid], latent[valid]).statistic)
        per_root.append((int(root), float(root_scores[root]), rho))

    rhos = np.asarray([r[2] for r in per_root], dtype=np.float32)
    return RootSweep(
        top_k=top_k,
        per_root=per_root,
        rho_mean=float(np.mean(rhos)),
        rho_std=float(np.std(rhos)),
        rho_min=float(np.min(rhos)),
        rho_max=float(np.max(rhos)),
    )


def score_tmap(
    *,
    tree,
    adata: ad.AnnData,
    depth: NDArray[np.float32],
    weighted_distance: NDArray[np.float32],
    root_idx: int,
    seed: int,
) -> AuditMetrics:
    """Score TMAP tree pseudotime against scVelo latent time."""
    latent = adata.obs["latent_time"].to_numpy(dtype=np.float32)
    velocity_pt = adata.obs["velocity_pseudotime"].to_numpy(dtype=np.float32)
    finite_depth = np.isfinite(depth) & np.isfinite(latent)
    finite_weighted = np.isfinite(weighted_distance) & np.isfinite(latent)
    finite_velocity = np.isfinite(depth) & np.isfinite(velocity_pt)

    edges = tree.edges
    edge_delta = np.abs(latent[edges[:, 0]] - latent[edges[:, 1]])
    random_delta = random_delta_means(
        latent,
        n_pairs=len(edges),
        n_trials=1000,
        seed=seed,
    )
    clusters = adata.obs["clusters"].astype(str).to_numpy()
    same_cluster = clusters[edges[:, 0]] == clusters[edges[:, 1]]

    return AuditMetrics(
        root_idx=root_idx,
        root_cluster=str(adata.obs["clusters"].iloc[root_idx]),
        root_score=float(adata.obs["root_cells"].iloc[root_idx]),
        root_latent_time=float(latent[root_idx]),
        depth_rho=float(spearmanr(depth[finite_depth], latent[finite_depth]).statistic),
        weighted_distance_rho=float(
            spearmanr(weighted_distance[finite_weighted], latent[finite_weighted]).statistic
        ),
        velocity_pseudotime_depth_rho=float(
            spearmanr(depth[finite_velocity], velocity_pt[finite_velocity]).statistic
        ),
        edge_latent_delta_mean=float(np.mean(edge_delta)),
        random_latent_delta_mean=float(np.mean(random_delta)),
        latent_delta_p_le=float(np.mean(random_delta <= np.mean(edge_delta))),
        edge_cluster_same_fraction=float(np.mean(same_cluster)),
    )


JCIM_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "grid.linewidth": 0.3,
    "lines.linewidth": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.pad_inches": 0.05,
}


def _embedding_axis(ax) -> None:
    """Strip frame and ticks from an embedding panel while keeping its title."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")


def _panel_label(ax, letter: str) -> None:
    """Put a bold "A)" style label at the top-left of a panel."""
    ax.text(
        -0.12, 1.06, f"{letter})",
        transform=ax.transAxes,
        fontsize=11, fontweight="bold",
        va="bottom", ha="left",
    )


def scatter_continuous(
    fig,
    ax,
    coords: NDArray,
    values: NDArray,
    title: str,
    label: str,
    *,
    cmap: str = "viridis",
) -> None:
    points = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=5, cmap=cmap, linewidths=0)
    cbar = fig.colorbar(points, ax=ax, fraction=0.04, pad=0.01, label=label)
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(width=0.6, labelsize=8.5)
    ax.set_title(title)
    _embedding_axis(ax)


def plot_pancreas_audit(
    *,
    adata: ad.AnnData,
    tmap_coords: NDArray,
    depth: NDArray[np.float32],
    metrics: AuditMetrics,
    out_path: Path,
) -> None:
    """Write the static four-panel audit figure (PDF, PNG, SVG)."""
    umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    latent = adata.obs["latent_time"].to_numpy(dtype=np.float32)

    with plt.rc_context(JCIM_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2), dpi=300)
        scatter_continuous(
            fig,
            axes[0, 0],
            umap,
            latent,
            "Published UMAP, scVelo latent time",
            "latent time",
            cmap="gnuplot",
        )
        scatter_continuous(
            fig,
            axes[0, 1],
            tmap_coords,
            latent,
            "TMAP, scVelo latent time",
            "latent time",
            cmap="gnuplot",
        )
        scatter_continuous(
            fig,
            axes[1, 0],
            tmap_coords,
            depth,
            "TMAP tree hops from scVelo root",
            "tree hops",
            cmap="magma",
        )

        ax_scatter = axes[1, 1]
        finite = np.isfinite(depth) & np.isfinite(latent)
        ax_scatter.scatter(
            depth[finite], latent[finite],
            s=7, c="#333333", alpha=0.65, linewidths=0,
        )
        ax_scatter.set_title(
            f"Latent time vs tree hops (Spearman = {metrics.depth_rho:.3f})"
        )
        ax_scatter.set_xlabel("TMAP tree hops from scVelo root")
        ax_scatter.set_ylabel("scVelo latent time")
        ax_scatter.tick_params(width=0.6)

        for ax, letter in zip(axes.flat, ("A", "B", "C", "D"), strict=True):
            _panel_label(ax, letter)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.08, wspace=0.45, hspace=0.30)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)


def resolve_cell_index(adata: ad.AnnData, barcode: str) -> int:
    """Map a cell barcode (exact or prefix) to its row index."""
    names = adata.obs_names.astype(str)
    exact = np.flatnonzero(names == barcode)
    if exact.size:
        return int(exact[0])
    prefix = [i for i, n in enumerate(names) if n.startswith(barcode)]
    if not prefix:
        raise KeyError(f"Cell {barcode!r} not found in obs_names.")
    return int(prefix[0])


def plot_zoom_panel(
    *,
    model,
    adata: ad.AnnData,
    root_idx: int,
    cell_barcode: str,
    out_path: Path,
) -> dict:
    """Row-2 panel E: the true tree path that UMAP hides.

    Draws the TMAP layout cropped to the path between ``cell_barcode`` and the
    scVelo root, with path nodes coloured by cell-cycle phase. The point is
    that this is a *real* edge sequence TMAP preserves and UMAP discards: a
    proliferating corridor that links developmentally distant cells. Returns
    the annotation stats so the caller can log/QC them.
    """
    coords = np.asarray(model.embedding_, dtype=np.float32)
    tree = model.tree_
    cell_idx = resolve_cell_index(adata, cell_barcode)
    barcode = str(adata.obs_names[cell_idx])

    path = list(tree.path(cell_idx, root_idx))
    path_xy = coords[path]
    phase = adata.obs["phase"].astype(str).to_numpy()
    latent = adata.obs["latent_time"].to_numpy(dtype=np.float32)
    clusters = adata.obs["clusters"].astype(str).to_numpy()

    cycling_frac = float(np.mean([phase[n] in ("S", "G2M") for n in path]))
    lt_cell = float(latent[cell_idx])
    lt_root = float(latent[root_idx])

    # Crop to the path's bounding box, padded, so it reads as a zoom while
    # still showing the whole corridor (root and cell are far apart).
    lo = path_xy.min(axis=0)
    hi = path_xy.max(axis=0)
    pad = 0.12 * (hi - lo + 1e-6)
    xlim = (lo[0] - pad[0], hi[0] + pad[0])
    ylim = (lo[1] - pad[1], hi[1] + pad[1])
    in_view = (
        (coords[:, 0] >= xlim[0]) & (coords[:, 0] <= xlim[1])
        & (coords[:, 1] >= ylim[0]) & (coords[:, 1] <= ylim[1])
    )

    # Match the figure box to the (wide, short) path bbox so the panel does
    # not waste a tall band of whitespace above the corridor.
    span = hi - lo + 2 * pad
    aspect = float(span[0] / max(span[1], 1e-6))
    fig_w = 5.4
    fig_h = float(np.clip(fig_w / aspect, 2.4, 4.4))

    with plt.rc_context(JCIM_RC):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

        # Faint context: every cell that falls inside the crop.
        ax.scatter(
            coords[in_view, 0], coords[in_view, 1],
            s=4, c="#d9d9d9", linewidths=0, zorder=1,
        )
        # The true tree path as a polyline (the edges UMAP cannot represent).
        ax.plot(
            path_xy[:, 0], path_xy[:, 1],
            color="#222222", linewidth=0.9, alpha=0.7, zorder=2,
        )
        # Path nodes coloured by cell-cycle phase.
        for ph, color in PHASE_COLORS.items():
            sel = [k for k, n in enumerate(path) if phase[n] == ph]
            if sel:
                ax.scatter(
                    path_xy[sel, 0], path_xy[sel, 1],
                    s=20, c=color, linewidths=0, zorder=3, label=ph,
                )
        # Query cell (ring) and scVelo root (star).
        ax.scatter(
            *coords[cell_idx], s=150, facecolors="none",
            edgecolors="#000000", linewidths=1.4, zorder=5,
            label=f"query ({clusters[cell_idx]})",
        )
        ax.scatter(
            *coords[root_idx], s=170, marker="*", c="#000000",
            linewidths=0, zorder=5, label=f"scVelo root ({clusters[root_idx]})",
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title("TMAP preserves a cycling corridor UMAP hides")
        _embedding_axis(ax)
        ax.legend(
            loc="upper right", frameon=False, fontsize=7,
            handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3,
        )
        ax.text(
            0.015, 0.985,
            f"{len(path)} hops, {cycling_frac:.0%} cycling (S/G2M)\n"
            f"scVelo latent_time {lt_root:.2f} (root) -> {lt_cell:.2f} (query)\n"
            "published UMAP places this cell inside the Ngn3-high blob",
            transform=ax.transAxes, fontsize=7, va="top", ha="left",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": "#bbbbbb", "linewidth": 0.5},
            zorder=6,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)

    return {
        "barcode": barcode,
        "cell_idx": cell_idx,
        "path_hops": len(path),
        "cycling_frac": cycling_frac,
        "latent_root": lt_root,
        "latent_cell": lt_cell,
    }


def write_html(
    *,
    model,
    adata: ad.AnnData,
    depth: NDArray[np.float32],
    weighted_distance: NDArray[np.float32],
    out_path: Path,
) -> Path:
    """Write interactive TMAP layers for inspection."""
    viz = model.to_tmapviz(include_edges=True)
    viz.title = "Pancreas scVelo pseudotime TMAP"
    viz.point_size = 3
    viz.set_edge_style(color="#9a9a9a", width=1.0, opacity=0.28)
    viz.add_label("cell_id", adata.obs_names.astype(str).tolist())
    viz.add_color_layout("clusters", adata.obs["clusters"].astype(str).tolist(), categorical=True)
    viz.add_color_layout(
        "clusters_coarse",
        adata.obs["clusters_coarse"].astype(str).tolist(),
        categorical=True,
    )
    viz.add_color_layout(
        "scVelo latent_time",
        adata.obs["latent_time"].to_numpy(dtype=np.float32),
        color="gnuplot",
    )
    viz.add_color_layout(
        "scVelo velocity_pseudotime",
        adata.obs["velocity_pseudotime"].to_numpy(dtype=np.float32),
        color="viridis",
    )
    viz.add_color_layout("TMAP tree hops from root", depth, color="magma")
    viz.add_color_layout("TMAP weighted distance from root", weighted_distance, color="magma")
    viz.add_color_layout(
        "scVelo root probability",
        adata.obs["root_cells"].to_numpy(dtype=np.float32),
        color="plasma",
    )
    viz.add_color_layout(
        "scVelo endpoint probability",
        adata.obs["end_points"].to_numpy(dtype=np.float32),
        color="plasma",
    )
    viz.add_color_layout(
        "cell-cycle phase",
        adata.obs["phase"].astype(str).tolist(),
        categorical=True,
    )
    viz.searchable = ["cell_id", "clusters", "clusters_coarse"]
    viz.configure_card(
        title_column="cell_id",
        fields=[
            "clusters",
            "clusters_coarse",
            "scVelo latent_time",
            "TMAP tree hops from root",
            "TMAP weighted distance from root",
            "scVelo root probability",
            "scVelo endpoint probability",
            "cell-cycle phase",
        ],
    )
    return viz.write_html(out_path)


def write_report(
    *,
    path: Path,
    adata: ad.AnnData,
    metric: str,
    n_neighbors: int,
    metrics: AuditMetrics,
    sensitivity: AuditMetrics | None,
    root_sweep: RootSweep | None,
    png_path: Path,
    html_path: Path,
) -> None:
    """Write a concise reproducibility report."""
    lines = [
        "Pancreas scVelo pseudotime TMAP audit",
        "Paper: Bergen et al. 2020, Nature Biotechnology.",
        "Dataset: Figshare 16547649, scvelo-pancreas.h5ad.",
        "",
        "Data manipulation:",
        "  - Used the processed AnnData object created from the scVelo pancreas tutorials.",
        "  - Did not recompute RNA velocity or latent time locally.",
        "  - Used X_pca[:, :30] as the TMAP input representation.",
        f"  - Fit TMAP with metric={metric!r}, n_neighbors={n_neighbors}.",
        "  - Used the cell with maximum scVelo root_cells probability as the TMAP root.",
        "  - Compared TMAP tree hops and weighted tree distance to scVelo latent_time.",
        "",
        f"Cells: {adata.n_obs:,}",
        f"Genes in processed object: {adata.n_vars:,}",
        "Reference fields: obs['latent_time'], obs['velocity_pseudotime'], obs['root_cells']",
        "Published embedding field: obsm['X_umap']",
        "",
        "Root cell:",
        f"  index={metrics.root_idx}",
        f"  cluster={metrics.root_cluster}",
        f"  scVelo root probability={metrics.root_score:.3f}",
        f"  scVelo latent_time={metrics.root_latent_time:.3f}",
        "",
        "Headline pseudotime proxy result:",
        f"  Spearman(TMAP tree hops from root, scVelo latent_time) = {metrics.depth_rho:.3f}",
        "  Spearman(TMAP weighted tree distance from root, scVelo latent_time) = "
        f"{metrics.weighted_distance_rho:.3f}",
        "  Spearman(TMAP tree hops from root, scVelo velocity_pseudotime) = "
        f"{metrics.velocity_pseudotime_depth_rho:.3f}",
        "",
        "Graph-local audit:",
        f"  Mean latent-time delta across TMAP edges = {metrics.edge_latent_delta_mean:.4f}",
        f"  Mean latent-time delta across random pairs = {metrics.random_latent_delta_mean:.4f}",
        f"  Random-pair p(random <= observed) = {metrics.latent_delta_p_le:.3f}",
        f"  Same-cluster fraction across TMAP edges = {metrics.edge_cluster_same_fraction:.3f}",
    ]
    if sensitivity is not None:
        lines.extend([
            "",
            "Metric sensitivity:",
            "  Secondary metric Spearman(tree hops, scVelo latent_time) = "
            f"{sensitivity.depth_rho:.3f}",
            "  Secondary metric Spearman(weighted distance, scVelo latent_time) = "
            f"{sensitivity.weighted_distance_rho:.3f}",
        ])
    if root_sweep is not None:
        lines.extend([
            "",
            f"Root sensitivity sweep (top-{root_sweep.top_k} candidates by scVelo root_cells):",
            f"  Spearman(tree hops, latent_time) mean = {root_sweep.rho_mean:.3f}",
            f"  Spearman(tree hops, latent_time) std  = {root_sweep.rho_std:.3f}",
            f"  Spearman(tree hops, latent_time) min  = {root_sweep.rho_min:.3f}",
            f"  Spearman(tree hops, latent_time) max  = {root_sweep.rho_max:.3f}",
            "  Per-root rows: cell_index, scVelo_root_probability, rho",
        ])
        for cell_index, score, rho in root_sweep.per_root:
            lines.append(f"    {cell_index:>6d}  {score:.3f}  {rho:.3f}")
    lines.extend([
        "",
        f"PNG panel: {png_path}",
        f"HTML panel: {html_path}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=DATA_PATH)
    p.add_argument("--fetch", action="store_true", help="Download the h5ad if missing.")
    p.add_argument("--metric", choices=("cosine", "euclidean"), default="cosine")
    p.add_argument("--n-neighbors", type=int, default=20)
    p.add_argument("--n-pcs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--png", type=Path, default=IMG_PATH)
    p.add_argument("--html", type=Path, default=HTML_PATH)
    p.add_argument("--zoom", type=Path, default=ZOOM_PATH)
    p.add_argument("--zoom-cell", type=str, default=ZOOM_CELL)
    p.add_argument("--skip-zoom", action="store_true")
    p.add_argument("--report", type=Path, default=REPORT_PATH)
    p.add_argument("--skip-sensitivity", action="store_true")
    p.add_argument(
        "--root-sweep-k",
        type=int,
        default=20,
        help="Re-score the same TMAP tree under this many top scVelo root candidates. "
        "Set to 0 or 1 to skip the sweep.",
    )
    return p


def fit_and_score(adata: ad.AnnData, *, metric: str, n_neighbors: int, n_pcs: int, seed: int):
    """Fit TMAP and compute the pseudotime audit outputs."""
    from tmap import TMAP

    X = np.asarray(adata.obsm["X_pca"][:, :n_pcs], dtype=np.float32)
    root_idx = root_from_scvelo(adata)
    model = TMAP(metric=metric, n_neighbors=n_neighbors, seed=seed).fit(X)
    depth = rooted_depth(model.tree_, root_idx)
    weighted_distance = model.tree_.distances_from(root_idx)
    metrics = score_tmap(
        tree=model.tree_,
        adata=adata,
        depth=depth,
        weighted_distance=weighted_distance,
        root_idx=root_idx,
        seed=seed,
    )
    return model, depth, weighted_distance, metrics


def main() -> None:
    args = build_parser().parse_args()
    if args.fetch:
        download_if_missing(dest=args.path)
    if not args.path.exists():
        raise FileNotFoundError(f"{args.path} is missing. Re-run with --fetch.")

    print("Loading processed scVelo pancreas AnnData ...")
    t0 = time.perf_counter()
    adata = load_pancreas(args.path)
    print(
        f"  Loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    print(f"Fitting primary TMAP metric={args.metric!r} ...")
    t0 = time.perf_counter()
    model, depth, weighted_distance, metrics = fit_and_score(
        adata,
        metric=args.metric,
        n_neighbors=args.n_neighbors,
        n_pcs=args.n_pcs,
        seed=args.seed,
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s")

    sensitivity = None
    if not args.skip_sensitivity:
        other_metric = "euclidean" if args.metric == "cosine" else "cosine"
        print(f"Fitting sensitivity TMAP metric={other_metric!r} ...")
        _, _, _, sensitivity = fit_and_score(
            adata,
            metric=other_metric,
            n_neighbors=args.n_neighbors,
            n_pcs=args.n_pcs,
            seed=args.seed,
        )

    root_sweep = None
    if args.root_sweep_k and args.root_sweep_k > 1:
        print(f"Running root sensitivity sweep over top-{args.root_sweep_k} candidates ...")
        root_sweep = root_sensitivity_sweep(
            tree=model.tree_, adata=adata, top_k=args.root_sweep_k,
        )
        print(
            f"  Spearman(tree hops, latent_time) over {root_sweep.top_k} roots: "
            f"mean={root_sweep.rho_mean:.3f} std={root_sweep.rho_std:.3f} "
            f"min={root_sweep.rho_min:.3f} max={root_sweep.rho_max:.3f}"
        )

    plot_pancreas_audit(
        adata=adata,
        tmap_coords=model.embedding_,
        depth=depth,
        metrics=metrics,
        out_path=args.png,
    )
    if not args.skip_zoom:
        print(f"Rendering Q2 zoom panel for cell {args.zoom_cell!r} ...")
        zoom_stats = plot_zoom_panel(
            model=model,
            adata=adata,
            root_idx=root_from_scvelo(adata),
            cell_barcode=args.zoom_cell,
            out_path=args.zoom,
        )
        print(
            f"  {zoom_stats['barcode']}: {zoom_stats['path_hops']} hops, "
            f"{zoom_stats['cycling_frac']:.0%} cycling, latent_time "
            f"{zoom_stats['latent_root']:.2f} -> {zoom_stats['latent_cell']:.2f}"
        )
        print(f"  Zoom PNG: {args.zoom}")

    html_path = write_html(
        model=model,
        adata=adata,
        depth=depth,
        weighted_distance=weighted_distance,
        out_path=args.html,
    )
    write_report(
        path=args.report,
        adata=adata,
        metric=args.metric,
        n_neighbors=args.n_neighbors,
        metrics=metrics,
        sensitivity=sensitivity,
        root_sweep=root_sweep,
        png_path=args.png,
        html_path=html_path,
    )

    print(
        "Spearman(TMAP tree hops, scVelo latent_time) = "
        f"{metrics.depth_rho:.3f}"
    )
    print(
        "Mean latent-time delta on TMAP edges vs random pairs = "
        f"{metrics.edge_latent_delta_mean:.4f} vs {metrics.random_latent_delta_mean:.4f}"
    )
    print(f"PNG: {args.png}")
    print(f"HTML: {html_path}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
