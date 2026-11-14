"""Per-level adaptive node sizing: sweep the coefficient kappa on ChEMBL.

Reproduces the layout-sweep figure from the TMAP2 paper (section on per-level
adaptive node sizing). The multilevel layout sets each level's node size to
``ns_coef / n^ns_exp`` (capped at ``ns_cap``), where ``n`` is that level's node
count. Sweeping ``ns_coef`` (kappa) at fixed ``ns_exp`` and no cap takes the same
tree from an open, branch-like drawing to a dense, space-filling one, without
changing its topology. Each panel reports its fill fraction (share of the plane
the layout occupies).

Data: examples/chembl_200k.csv (200k ChEMBL canonical SMILES; a subset is used).

Usage:
    python examples/layout_nodesize_sweep.py
    python examples/layout_nodesize_sweep.py --n 50000 --out /tmp/sweep.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from tmap.graph.connect import connect_knn_components
from tmap.index.usearch_index import USearchIndex
from tmap.layout import LayoutConfig, layout_from_knn_graph

DATA = Path(__file__).with_name("chembl_200k.csv")

KAPPAS = [0.25, 1.0, 2.0, 3.0, 4.0]  # ns_coef, ascending: open -> space-filling
NS_EXP = 0.40                        # alpha (decay), fixed
NS_CAP = math.inf                    # gamma (ceiling), disabled
LETTERS = "abcde"


def fill_fraction(x, y, bins=100):
    h, _, _ = np.histogram2d(x, y, bins=bins)
    return (h > 0).sum() / h.size


def build_knn(n, seed):
    """Morgan fingerprints -> binary-Jaccard HNSW kNN, bridged to one component."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    smiles = pd.read_csv(DATA, nrows=n)["smiles"].tolist()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, mw = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        fps.append(gen.GetFingerprintAsNumPy(mol))
        mw.append(Descriptors.MolWt(mol))
    binary = np.asarray(fps, dtype=np.uint8)

    index = USearchIndex(seed=seed, expansion_search=512, threads=1)  # reproducible kNN
    index.build_from_binary(binary)
    knn = index.query_knn(k=20)
    knn, _, _ = connect_knn_components(knn, requery=lambda kk: index.query_knn(k=kk))
    return knn, np.asarray(mw, dtype=float)


def layout(knn, coef, seed):
    cfg = LayoutConfig()
    cfg.adaptive = True
    cfg.untangle = False  # isolate the sizing effect
    cfg.deterministic = True
    cfg.seed = seed
    cfg.ns_cap, cfg.ns_coef, cfg.ns_exp = NS_CAP, coef, NS_EXP
    x, y, s, t = layout_from_knn_graph(knn, config=cfg, create_mst=True)
    x = np.nan_to_num(np.asarray(x, dtype=float))
    y = np.nan_to_num(np.asarray(y, dtype=float))
    return x, y, np.asarray(s), np.asarray(t)


def main():
    ap = argparse.ArgumentParser(description="kappa sweep for per-level adaptive node sizing.")
    ap.add_argument("--n", type=int, default=100_000, help="number of molecules")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("layout_nodesize_sweep.png")
    )
    args = ap.parse_args()

    knn, mw = build_knn(args.n, args.seed)
    logmw = np.log10(np.clip(mw, 1, None))
    vmin, vmax = np.percentile(logmw, [1, 99])

    fig, axes = plt.subplots(1, len(KAPPAS), figsize=(3.4 * len(KAPPAS), 4.0))
    sc = None
    for i, (ax, c) in enumerate(zip(axes, KAPPAS)):
        x, y, s, t = layout(knn, c, args.seed)
        ff = fill_fraction(x, y)
        seg = np.column_stack([x, y])[np.column_stack([s, t])].reshape(-1, 2, 2)
        ax.add_collection(LineCollection(seg, colors="#b0b0b0", linewidths=0.08, alpha=0.25))
        sc = ax.scatter(
            x, y, c=logmw, cmap="viridis", vmin=vmin, vmax=vmax,
            s=0.6, alpha=0.75, linewidths=0, rasterized=True,
        )
        ax.set_title(
            rf"({LETTERS[i]})  $\kappa = {c:g}$" + "\n" + rf"fill fraction $= {ff:.2f}$",
            fontsize=14,
        )
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_aspect("equal", adjustable="datalim")
        print(f"kappa={c:g}  fill={ff:.3f}", flush=True)

    fig.subplots_adjust(left=0.01, right=0.92, top=0.83, bottom=0.02, wspace=0.04)
    fig.text(0.46, 0.95, r"increasing $\kappa$  $\longrightarrow$", ha="center", fontsize=13)
    cax = fig.add_axes([0.935, 0.15, 0.012, 0.6])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(r"$\log_{10}$ molecular weight", fontsize=13)
    cb.ax.tick_params(labelsize=11)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
