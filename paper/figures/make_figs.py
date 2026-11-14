"""Redraw Fig. 2, Fig. 3b-e and Fig. 5 of the TMAP2 manuscript as vector PDFs.

The maps are read from the interactive HTML files written by the scripts in
paper/applications, so no map is refitted here. The correlations printed while
drawing are recomputed from those files.

Usage:
    python make_figs.py --maps ../images --ranks RANK_CSV_DIR --out out [--no-letters]

--ranks is the folder with ranked_distance_{gdb20,mnist,cifar10,caltech256,words}.csv
(written by the nearest-neighbour rank benchmark); Fig. 2 is skipped without it.
"""
import argparse, os
from collections import deque
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
import tmaphtml

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--maps", type=Path, default=HERE.parent / "images")
ap.add_argument("--ranks", type=Path, default=None)
ap.add_argument("--h5ad", type=Path, default=HERE.parent / "applications" / "data" / "pancreas_scvelo" / "scvelo-pancreas.h5ad")
ap.add_argument("--out", type=Path, default=HERE / "out")
ap.add_argument("--no-letters", action="store_true")
args = ap.parse_args()
OUT = str(args.out); LETTERS = not args.no_letters
os.makedirs(OUT, exist_ok=True)
IMG = str(args.maps) + "/"
RES = (str(args.ranks) + "/") if args.ranks else None
H5AD = str(args.h5ad)

FS = 7
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})
C_TREE, C_T2D, C_UMAP = "#0072B2", "#56B4E9", "#D55E00"   # Okabe-Ito, colour-blind safe
TOL10 = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499", "#BBBBBB"]

def letter(ax, s, dx=-0.02, dy=1.02):
    if LETTERS:
        ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")

def draw_map(ax, d, c=None, cmap=None, colors=None, s=1.0, lw=0.25, vmin=None, vmax=None, raster=True, edge_alpha=0.6, order=None):
    xy = d["xy"]
    seg = np.stack([xy[d["s"]], xy[d["t"]]], axis=1)
    ax.add_collection(LineCollection(seg, colors="#9a9a9a", linewidths=lw, alpha=edge_alpha, rasterized=raster, zorder=1))
    idx = np.arange(len(xy)) if order is None else order
    kw = dict(s=s, linewidths=0, rasterized=raster, zorder=2)
    if colors is not None:
        sc = ax.scatter(xy[idx, 0], xy[idx, 1], c=np.asarray(colors)[idx], **kw)
    else:
        sc = ax.scatter(xy[idx, 0], xy[idx, 1], c=np.asarray(c)[idx], cmap=cmap, vmin=vmin, vmax=vmax, **kw)
    ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.axis("off")
    return sc

def cbar(fig, sc, ax, label, ticks=None, fmt=None):
    cax = ax.inset_axes([1.01, 0.18, 0.035, 0.64])
    cb = fig.colorbar(sc, cax=cax, ticks=ticks, format=fmt)
    cb.set_label(label); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.4, length=2)
    cb.solids.set_rasterized(True)
    return cb

# ------------------------------------------------------------------ Fig. 2
def fig_rank():
    import csv
    def rows(name):
        with open(RES + f"ranked_distance_{name}.csv") as f:
            return list(csv.DictReader(f))
    def med(rs, n=None):
        out = {}
        for r in rs:
            if n is None or int(r["n"]) == n: out[r["method"]] = int(float(r["median_rank"]))
        return [out["tmap_topological"], out["tmap_2d"], out["umap_2d"]]
    g = rows("gdb20")
    gd = [("20k", med(g, 20000)), ("100k", med(g, 100000)), ("500k", med(g, 500000)), ("1M", med(g, 1000000))]
    het = [("MNIST\n(20k)", med(rows("mnist"))), ("CIFAR-10\n(50k)", med(rows("cifar10"))),
           ("Caltech-256\n(30.6k)", med(rows("caltech256"))), ("Words\n(20k)", med(rows("words"))),
           ("ChEMBL\n(20k)", [0, 0, 12]),      # Supplementary Table 7
           ("Pancreas\n(3.7k)", [0, 0, 9]),    # Supplementary Table 7
           ("GH43\n(48.1k)", [0, 1, 5])]       # Supplementary Table 7
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[3.3, 7.7], wspace=0.14))
    for ax, data, title, L in [(axes[0], gd, "GDB-20, by data set size", "a"), (axes[1], het, "Heterogeneous data sets", "b")]:
        x = np.arange(len(data)); w = 0.26
        for j, (col, lab) in enumerate([(C_TREE, "TMAP tree (hops)"), (C_T2D, "TMAP 2D layout"), (C_UMAP, "UMAP 2D layout")]):
            v = [d[1][j] for d in data]
            ax.bar(x + (j - 1) * w, v, w, color=col, label=lab, linewidth=0)
            for xi, vi in zip(x, v):
                ax.text(xi + (j - 1) * w, vi * 1.12 if vi > 0 else 0.04, str(vi), ha="center", va="bottom", fontsize=6.5, color="black")
        ax.set_yscale("symlog", linthresh=1, linscale=0.35)
        ax.set_ylim(0, 2500); ax.set_yticks([0, 1, 10, 100, 1000]); ax.set_yticklabels(["0", "1", "10", "100", "1,000"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(x); ax.set_xticklabels([d[0] for d in data], fontsize=6.2); ax.tick_params(axis="x", length=0)
        ax.set_title(title, pad=4); letter(ax, L, dx=-0.06 if L == "a" else -0.03)
    axes[0].set_ylabel("Median rank of true nearest neighbour")
    axes[1].legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.2, columnspacing=1.2, borderaxespad=0)
    fig.savefig(f"{OUT}/fig_rank.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ------------------------------------------------------------------ Fig. 3b-e
def fig_pancreas():
    import anndata as ad
    d = tmaphtml.load(IMG + "pancreas_scvelo_pseudotime_tmap.html"); c = d["cols"]
    a = ad.read_h5ad(H5AD)
    assert list(a.obs_names) == list(c["cell_id"])
    um = np.asarray(a.obsm["X_umap"]); lt = c["scVelo latent_time"]; hops = c["TMAP tree hops from root"]
    rho = spearmanr(hops, lt).statistic; print(f"pancreas: Spearman(hops, latent time) = {rho:.3f}")
    root = int(np.argmin(hops))
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.1), gridspec_kw=dict(wspace=0.8, hspace=0.22))
    ax = axes[0, 0]
    sc = ax.scatter(um[:, 0], um[:, 1], c=lt, cmap="viridis", s=1.5, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim"); ax.set_box_aspect(1); ax.axis("off"); ax.set_title("Published UMAP", pad=2); cbar(fig, sc, ax, "scVelo latent time"); letter(ax, "b", dx=0.04, dy=0.97)
    ax = axes[0, 1]
    sc = draw_map(ax, d, c=lt, cmap="viridis", s=1.5); ax.set_title("TMAP", pad=2); cbar(fig, sc, ax, "scVelo latent time"); letter(ax, "c", dx=0.04, dy=0.97)
    ax = axes[1, 0]
    sc = draw_map(ax, d, c=hops, cmap="viridis", s=1.5)
    ax.scatter(*d["xy"][root], marker="*", s=45, c="#D55E00", edgecolors="white", linewidths=0.4, zorder=5)
    ax.set_title("TMAP", pad=2); cbar(fig, sc, ax, "Hops from root"); letter(ax, "d", dx=0.04, dy=0.97)
    ax = axes[1, 1]
    ax.scatter(hops, lt, s=1.5, c="#333333", alpha=0.5, linewidths=0, rasterized=True)
    ax.set_xlabel("Hops from root"); ax.set_ylabel("scVelo latent time")
    ax.text(0.04, 0.96, f"Spearman $\\rho$ = {rho:.3f}", transform=ax.transAxes, va="top")
    ax.set_box_aspect(1); letter(ax, "e", dx=-0.2, dy=0.97)
    fig.savefig(f"{OUT}/fig_pancreas.pdf", bbox_inches="tight", pad_inches=0.02, dpi=600); plt.close(fig)

# ------------------------------------------------------------------ Fig. 5
def fig_evo():
    S = tmaphtml.load(IMG + "sars_cov2_spike_tmap_25000.html"); sc_ = S["cols"]
    date = sc_["Collection num_date"]; hops = sc_["Tree hops from Wuhan-Hu-1"]
    rho = spearmanr(hops, date).statistic; print(f"SARS-CoV-2: Spearman(hops, date) = {rho:.3f}, max hops {int(hops.max())}")
    vmeta = S["meta"]["columns"]["Major variant"]; names = vmeta["dictionary"]
    pal = S["meta"]["colormaps"][vmeta["colormap"]]
    vcol = np.array([pal[i % len(pal)] for i in sc_["Major variant"]])
    fig = plt.figure(figsize=(7.1, 8.3))
    gs = fig.add_gridspec(3, 24, height_ratios=[1, 1, 1.05], hspace=0.12, wspace=0.0)
    # a: variants + legend
    ax = fig.add_subplot(gs[0, 0:9]); draw_map(ax, S, colors=vcol, s=0.6, lw=0.12); letter(ax, "a", dx=0.03, dy=0.96)
    lax = fig.add_subplot(gs[0, 9:13]); lax.axis("off")
    order = ["Pre-VOC", "Alpha", "Beta", "Gamma", "Delta", "Kappa", "Epsilon", "Eta", "Theta", "Iota", "Lambda", "Mu",
             "Omicron BA.1", "Omicron BA.2", "Omicron BA.4/5", "Omicron BA.2.12", "Omicron BA.2.75", "Omicron BQ.1",
             "Omicron XBB", "Omicron XBB-era", "Omicron JN.1-era", "Other"]
    assert set(order) == set(names), set(names) ^ set(order)
    present = [names.index(o) for o in order if np.any(sc_["Major variant"] == names.index(o))]
    lax.legend([Line2D([], [], marker="o", ls="", ms=3.2, mfc=pal[i % len(pal)], mec="none") for i in present],
               [names[i] for i in present], loc="center left", frameon=False, fontsize=6, labelspacing=0.28,
               handletextpad=0.2, borderaxespad=0, title="Major variant", title_fontsize=FS, alignment="left")
    # b: date
    ax = fig.add_subplot(gs[0, 13:22]); m = draw_map(ax, S, c=date, cmap="viridis", s=0.6, lw=0.12)
    cbar(fig, m, ax, "Collection date", ticks=range(2020, 2027), fmt="%d"); letter(ax, "b", dx=0.03, dy=0.96)
    # c: hops
    ax = fig.add_subplot(gs[1, 0:9]); m = draw_map(ax, S, c=hops, cmap="viridis", s=0.6, lw=0.12)
    ax.scatter(*S["xy"][0], marker="*", s=60, c="#D55E00", edgecolors="white", linewidths=0.5, zorder=5)
    cbar(fig, m, ax, "Hops from Wuhan-Hu-1"); letter(ax, "c", dx=0.03, dy=0.96)
    # d: scatter
    ax = fig.add_subplot(gs[1, 14:23])
    ax.scatter(hops, date, s=1.2, c="#333333", alpha=0.35, linewidths=0, rasterized=True)
    ax.set_xlabel("Hops from Wuhan-Hu-1"); ax.set_ylabel("Collection date"); ax.set_yticks(range(2020, 2027))
    ax.text(0.97, 0.04, f"Spearman $\\rho$ = {rho:.3f}", transform=ax.transAxes, va="bottom", ha="right")
    ax.set_box_aspect(0.86); letter(ax, "d", dx=-0.17, dy=0.96)
    # e: influenza
    Fd = tmaphtml.load(IMG + "flu_h3n2_ha_tmap.html"); yr = Fd["cols"]["collection_year"]; n = len(yr)
    adj = [[] for _ in range(n)]
    for u, v in zip(Fd["s"], Fd["t"]): adj[u].append(v); adj[v].append(u)
    r = int(np.argmin(yr)); h = np.full(n, -1); h[r] = 0; q = deque([r])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if h[v] < 0: h[v] = h[u] + 1; q.append(v)
    print(f"H3N2: Spearman(hops, date) = {spearmanr(h, yr).statistic:.3f}")
    ax = fig.add_subplot(gs[2, 0:10]); m = draw_map(ax, Fd, c=yr, cmap="viridis", s=3.5, lw=0.35, raster=False, edge_alpha=0.9)
    ax.scatter(*Fd["xy"][r], marker="*", s=60, c="#D55E00", edgecolors="white", linewidths=0.5, zorder=5)
    cbar(fig, m, ax, "Collection date", ticks=range(2008, 2025, 4), fmt="%d"); letter(ax, "e", dx=0.03, dy=0.96)
    # f: languages
    Ld = tmaphtml.load(IMG + "ie_languages_tmap.html"); fam = Ld["cols"]["Top-level family"]
    names = Ld["meta"]["columns"]["Top-level family"]["dictionary"]
    fn = sorted(names); fam = np.array([fn.index(names[i]) for i in fam])
    print(f"languages: {int(np.sum(fam[Ld['s']] == fam[Ld['t']]))} of {len(Ld['s'])} edges within a subfamily")
    ax = fig.add_subplot(gs[2, 12:21])
    draw_map(ax, Ld, colors=np.array(TOL10)[fam], s=14, lw=0.5, raster=False, edge_alpha=1.0)
    ax.collections[-1].set_edgecolor("#333333"); ax.collections[-1].set_linewidth(0.3)
    ax.legend([Line2D([], [], marker="o", ls="", ms=3.8, mfc=TOL10[i], mec="#333333", mew=0.3) for i in range(len(fn))], fn,
              loc="upper left", bbox_to_anchor=(1.0, 0.95), frameon=False, fontsize=6.5, labelspacing=0.3, handletextpad=0.2, borderaxespad=0)
    letter(ax, "f", dx=0.03, dy=0.96)
    fig.savefig(f"{OUT}/fig_evo.pdf", bbox_inches="tight", pad_inches=0.02, dpi=600); plt.close(fig)

if RES: fig_rank()
fig_pancreas(); fig_evo(); print("written to", OUT)
