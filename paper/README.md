# Reproducing the TMAP2 paper

This branch holds the scripts behind the applications and figures of the TMAP2
manuscript, next to the version of the package they were run with (v0.3.1).
The package itself is developed on `master`; this branch is a frozen record.

## Setup

```bash
pip install -e ".[all]"          # from the repository root
pip install scanpy scikit-learn  # extra dependencies of some scripts
```

Scripts read their data from `paper/applications/data/`
and write their figure, report and interactive map into `paper/images/`.

## Data

Most scripts fetch their data themselves. Three need a manual step:

- **SARS-CoV-2:** download `metadata.tsv.zst` and `aligned.fasta.zst` of the
  Nextstrain open build (https://data.nextstrain.org/files/ncov/open/) into
  `applications/data/sars_cov2_spike/`. The build is updated continuously, so a
  later download gives a different subsample; the manuscript used the files
  downloaded on 12 May 2026.
- **Arabidopsis root:** `data_prep/shahan_root/prepare.R` and `build_h5ad.py`
  convert the GEO GSE152766 ground-tissue atlas into
  `applications/data/shahan_root/ground_tissue.h5ad`.
- **Node-size sweep:** needs `chembl_200k.csv` (ChEMBL canonical SMILES) next to
  the script.

The file and folder names in the script headers still refer to the layout of
the development checkout (`examples/`, `paper/images/`); on this branch the
scripts live in `paper/applications/` and write to `paper/images/`.

## Applications

| Display item | Script | Result checked with v0.3.1 |
|---|---|---|
| Fig. 3a, cat-to-dog path | `applications/plot_pets_path.py` (tiles from `examples/images/pet_breed_audit.py`) | |
| Fig. 3b-e, pancreas | `applications/pancreas_scvelo_pseudotime_tmap.py` | Spearman 0.897 |
| *Arabidopsis* root (text) | `applications/arabidopsis_root_graph_audit_tmap.py` | Spearman 0.877 |
| Fig. 5a-d, SARS-CoV-2 spike | `applications/sars_cov2_spike_tmap.py --n 25000` | Spearman 0.834 |
| Fig. 5e, influenza H3N2 | `applications/flu_h3n2_ha_tmap.py` | Spearman 0.889 |
| Extended Data Fig. 4 | `applications/flu_h3n2_ha_phylogeny_compare.py` | |
| Fig. 5f, Indo-European languages | `applications/ie_languages_tmap.py` | 150 of 159 edges within a subfamily |
| Extended Data Fig. 6, node-size sweep | `applications/layout_nodesize_sweep.py` | |

The H3N2 map of the manuscript was built with an earlier version of the
MinHash index and has a Spearman correlation of 0.890; v0.3.1 gives a
different tree with 0.889.

## Figures

`figures/make_figs.py` redraws Fig. 2, Fig. 3b-e and Fig. 5 as vector PDFs.
It reads the interactive maps written by the application scripts
(`paper/images/*.html`) and the nearest-neighbour rank tables, so no map is
refitted when a figure is redrawn.

```bash
python paper/figures/make_figs.py --maps paper/images --ranks path/to/rank_csvs --out paper/figures/out
```

## Not on this branch yet

- The indexing, pipeline, nearest-neighbour rank and incremental-insertion
  benchmarks (Extended Data Figs. 1-2, Supplementary Tables 1-9).
- The single-cell time-course benchmark (Fig. 4).
- The CAZyme and GH43 analyses (Fig. 6); the 3.6-million-sequence comparison
  is archived separately on Zenodo.
