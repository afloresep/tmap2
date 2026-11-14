#!/usr/bin/env python
"""Stitch the CSV dumps from prepare.R into ground_tissue.h5ad.

The example script (examples/arabidopsis_root_ground_tissue_tmap.py) reads:
  - adata.obsm["X_pca"], adata.obsm["X_umap"]
  - adata.obs["celltype.anno"], adata.obs["consensus_time"], adata.obs["sample"]
  - adata.X + adata.var_names  (only used to look up marker genes along a path)

We only export the marker-gene columns as `.X`, since that is all the example
consumes — there is no need to round-trip the full ~20k-gene SCT matrix.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "ground_tissue.h5ad"


def _read(name: str, **kw) -> pd.DataFrame:
    path = HERE / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `Rscript {HERE / 'prepare.R'}` first."
        )
    return pd.read_csv(path, **kw)


def main() -> None:
    pca = _read("pca.csv").to_numpy(dtype=np.float32)
    umap = _read("umap.csv").to_numpy(dtype=np.float32)
    meta = _read("meta.csv", index_col=0)
    markers = _read("markers.csv")

    # Rename to match what the example expects.
    meta = meta.rename(columns={"consensus.time": "consensus_time"})
    if "sample" not in meta.columns and "orig.ident" in meta.columns:
        meta["sample"] = meta["orig.ident"].astype(str)

    n = len(meta)
    if not (pca.shape[0] == umap.shape[0] == markers.shape[0] == n):
        raise ValueError(
            f"Row-count mismatch: pca={pca.shape[0]}, umap={umap.shape[0]}, "
            f"markers={markers.shape[0]}, meta={n}"
        )

    adata = ad.AnnData(
        X=markers.to_numpy(dtype=np.float32),
        obs=meta,
        var=pd.DataFrame(index=list(markers.columns)),
        obsm={"X_pca": pca, "X_umap": umap},
    )
    adata.write_h5ad(OUT)
    print(f"Wrote {OUT}")
    print(f"  shape: {adata.shape}   markers: {list(markers.columns)}")
    print(f"  obs cols (first 10): {list(meta.columns)[:10]}")


if __name__ == "__main__":
    main()
