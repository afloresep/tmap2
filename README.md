[![Tests](https://github.com/afloresep/tmap2/actions/workflows/tests.yml/badge.svg)](https://github.com/afloresep/tmap2/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/tmap2)](https://pypi.org/project/tmap2/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](#installation)

# TMAP2

TMAP2 maps chemical space and protein embeddings as trees. Follow a branch to compare similar molecules or proteins, or pick two points to see every step between them.

[Chemical space](https://tmap2.gdb.tools/demos/enamine-cluster.html) · [Protein structures](https://tmap2.gdb.tools/demos/protein-function-3d.html) · [Installation](#installation) · [Documentation](https://tmap2.gdb.tools/docs/overview/) · [API reference](https://tmap2.gdb.tools/api-reference/) · [Notebooks](#notebooks)

[![The same 64,098 molecules colored by molecular weight, LogP, ring count and QED. The selected molecule stays in view.](docs/images/chemical-space.gif)](https://tmap2.gdb.tools/demos/enamine-cluster.html)

Each point is one of 64,098 molecules in [Enamine cluster 65053](https://tmap2.gdb.tools/demos/enamine-cluster.html). Click a point to see its structure. Switch **Color by** from molecular weight to LogP and follow the same branch. You can compare both properties without moving the points.

## Installation

Install `tmap2` and import `tmap`. The chemistry extra includes RDKit for the example below.

```bash
pip install "tmap2[chemistry]"
pip install "tmap2[proteins]"    # Protein structures and Boltz predictions
```

For embeddings or precomputed distances, `pip install tmap2` is enough. PyPI has wheels for Linux x86_64, Apple Silicon and Windows x86_64 on Python 3.11 to 3.13. Building from source requires CMake and a C++17 compiler.

## Make your first map

This script reads the first 3,000 molecules from the [table behind the map](examples/cluster_65053.csv). Morgan fingerprints determine which molecules are neighbors. Molecular weight and LogP set the colors.

```python
import pandas as pd
from tmap import TMAP
from tmap.utils import fingerprints_from_smiles, molecular_properties

if __name__ == "__main__":
    url = "https://raw.githubusercontent.com/afloresep/tmap2/master/examples/cluster_65053.csv"
    smiles = pd.read_csv(url, nrows=3000)["smiles"]
    fps, valid = fingerprints_from_smiles(smiles.tolist(), return_valid=True)
    smiles = smiles[valid].tolist()
    props = molecular_properties(smiles, properties=["mw", "logp"])

    model = TMAP(metric="jaccard", seed=42).fit(fps)
    viz = model.to_tmapviz()
    viz.add_smiles(smiles)
    viz.add_color_layout("MW", props["mw"].tolist(), color="viridis")
    viz.add_color_layout("LogP", props["logp"].tolist(), color="plasma")
    viz.write_html("molecules.html")
```

Save this as `map_molecules.py`, run `python map_molecules.py` and open `molecules.html` in a browser. The file includes your data and loads some JavaScript libraries over the internet.

To use your own CSV, replace `url` with its path. The `valid` mask keeps the structures and properties in the same order as the fingerprints if RDKit skips a row. The [molecule tutorial](docs/molecule_tutorial.md) also shows how to add scaffolds and ring counts.

## Protein structures, sequences and Boltz models

Point TMAP at a directory of single-chain PDB or mmCIF files. Gzip compression
is supported. No labels or precomputed features are required.

```python
import tmap

tmap.proteins("structures/").serve()
```

TMAP uses `foldseek` on your `PATH` when available. Otherwise the first structure
search downloads the official [Foldseek 11 CPU build](https://github.com/steineggerlab/foldseek/releases/tag/11-b853a93)
for Linux (x86-64 with AVX2 or SSE4.1, ARM64) or macOS (Intel, Apple Silicon).
TMAP verifies the archive and executable with SHA-256 and caches the executable
under `~/.cache/tmap2/foldseek/` (or `$XDG_CACHE_HOME/tmap2/foldseek/`).
Subsequent searches reuse the verified binary offline. Set `TMAP_FOLDSEEK_OFFLINE=1`
to prevent a download. For other platforms, install Foldseek on `PATH` or
provide embeddings or distances. Structure files stay local during the search.

Each file becomes a point. Click a point, choose **Compare with…**, then click
another point to compare structures. The map uses Foldseek 3Di+AA hits ranked
by bit score divided by the geometric mean of the two self scores. Edges use
one minus this similarity, floored at zero. Disconnected groups stay separate.

Other inputs use the same interactive viewer. Run one example at a time.

```python
tmap.proteins("domains.fasta").serve()                  # sequence map
tmap.proteins("structures/", representation="esm2").serve()
tmap.boltz("boltz_results/", anchor_chain="A").serve()
```

FASTA uses the mean of [ESM-2 8M](https://huggingface.co/facebook/esm2_t6_8M_UR50D)
residue vectors and cosine distance. Install `tmap2[esm]` and allow the first
run to download weights, or pass a local `model=` directory. The limit is
1,022 residues per sequence. FASTA alone has no coordinates for 3D comparison.
With `tmap2[proteins,esm]`, ESM-2 can use observed residues from structures.

For poses of a single Boltz input, install `tmap2[proteins]`. Use **PAE & scores** to inspect the predicted aligned error for a pair of tokens when the Boltz PAE file is present. TMAP fits each
model to the first using the selected chain's Cα atoms (default first protein
chain). Distances measure RMS displacement in Å of the remaining Cα and
non-water hetero heavy atoms, or the fitted Cα for a monomer. Atom IDs must match.

Both functions return a `TmapViz` you can customize or save with `.write_static("map/")`.
Pass `embeddings=X` (cosine) or `distances=D` (square matrix) to reuse existing
data, including for mixed complexes or multiple Boltz inputs. Rows follow sorted
filenames, an explicit list of paths, FASTA records, or the order returned by
`tmap.visualization.read_boltz_predictions`.

## Explore protein embeddings

[Open the protein map](https://tmap2.gdb.tools/demos/protein-function-3d.html) to explore 35,000 proteins. The tree groups proteins by embedding similarity. Colors show enzyme classes. Click a point and drag the 3D structure to rotate it. Switch to **Phylum** to compare the groups of organisms along each branch.

[![A transferase selected on the protein map. Its AlphaFold structure rotates next to the tree, which is colored by enzyme class.](docs/images/protein-structure.gif)](https://tmap2.gdb.tools/demos/protein-function-3d.html)

For your own map, supply one row per protein in `embeddings`. Keep the enzyme classes and UniProt accessions in the same order as the rows.

```python
from tmap import TMAP

proteins = TMAP(metric="cosine", n_neighbors=15, seed=42).fit(embeddings)
protein_viz = proteins.to_tmapviz()
protein_viz.add_color_layout("EC class", ec_classes, categorical=True)
protein_viz.add_protein_ids(uniprot_ids)
protein_viz.write_html("proteins.html")
```

The viewer loads available structures from AlphaFold when you select a protein. If you already have PDB or mmCIF files, see the [local structures notebook](notebooks/13_local_protein_structures.ipynb).

## Follow a path between two points

TMAP finds neighbors in the original data, builds a minimum spanning tree and draws it in 2D with OGDF. Two points can look close on the screen yet sit on different branches. There is exactly one path between them in the tree.

In the molecule script, add these lines inside the main block to print the SMILES along the path between the first two molecules. Use `model.distances_from(0)` to get the tree distance from the first molecule to every other one.

```python
for i in model.path(0, 1):
    print(i, smiles[i])
print(model.hops(0, 1))      # Number of edges
print(model.distance(0, 1))  # Sum of their weights
```

In [Oxford Pets](https://tmap2.gdb.tools/demos/pets-audit.html), it takes 34 steps to get from this Miniature Pinscher to this Russian Blue. Here are eight photos along the way. Look at the ears and eyes of the Chihuahua at step 20 and the Sphynx at step 21.

[![Eight photos in path order from a Miniature Pinscher through Chihuahuas, Sphynx cats and an Egyptian Mau to a Russian Blue](docs/images/pet-path.webp)](https://tmap2.gdb.tools/demos/pets-audit.html)

## Use your own data

TMAP also works with other data you can represent as fingerprints, vectors, sets or distances.

| Input | How to fit the map | Worked example |
| --- | --- | --- |
| Binary fingerprints | `TMAP(metric="jaccard").fit(X)` | [Molecules from a CSV](docs/molecule_tutorial.md) |
| Dense vectors | `TMAP(metric="cosine").fit(X)` or `metric="euclidean"` | [Protein embeddings](#explore-protein-embeddings) |
| Token sets or sparse binary features | `TMAP(metric="jaccard").fit(X)` | [MinHash and LSHForest](notebooks/12_lower_level_pipeline.ipynb) |
| Square distance matrix | `TMAP(metric="precomputed").fit(D)` | [Input formats](docs/api_reference.md#input-routing) |
| Neighbor indices and distances | `TMAP().fit(knn_graph=graph)` | [Bring your own graph](notebooks/04_working_with_a_fitted_model.ipynb) |

Set `n_neighbors` below the number of rows. The default is 20. If the neighbor graph splits into pieces, TMAP connects them by default. Check `model.n_components_` and `model.n_bridges_` before interpreting a path across groups.

For repeatable runs, set `reproducible=True`. For new dense vectors, fit with `store_index=True`. Then `transform(X_new)` returns coordinates and `add_points(X_new)` adds the new rows to the map. See [working with a fitted model](notebooks/04_working_with_a_fitted_model.ipynb) for saving and loading.

## Explore and share

| Goal | Method |
| --- | --- |
| Add information to the inspector | `viz.add_label("Name", names)` |
| Filter without adding another color scale | `viz.add_filter("Score", scores)` |
| Show molecular or protein structures | `viz.add_smiles(smiles)` or `viz.add_protein_ids(uniprot_ids)` |
| Explore points in Jupyter | `viz.show()` with the notebook extra. Use HTML to see the edges |
| Save a figure with Matplotlib | `model.plot_static(color_by=props["mw"])` |
| Browse a large map locally | `viz.serve()` |
| Publish a map on a static host | `viz.write_static("site/")` |

The [visualization guide](docs/visualization_guide.md) covers colors, filters, search, links and 3D structures.

## Examples and optional packages

Install the extras you need. Each [example script](examples/README.md) lists any additional packages or downloads.

```bash
pip install "tmap2[chemistry]"    # RDKit for fingerprints and properties
pip install "tmap2[notebook]"     # jupyter-scatter for interactive widgets
pip install "tmap2[proteins]"     # Biopython for sequences and structures
pip install "tmap2[esm]"          # ESM-2 inference with PyTorch and Transformers
pip install "tmap2[singlecell]"   # AnnData for single-cell data
```

From the repository root, try the [bundled molecule table](examples/cluster_65053.csv) with the chemistry extra installed.

```bash
python examples/chemistry/molecules_tmap.py --nrows 3000
```

Open `examples/cluster_65053.html` to inspect the result. Keep parallel chemistry and protein calls inside the main guard when running a script.

## Map builders and command line on master

The [source installation](#development) includes three shortcuts and the `tmap build` command. PyPI 0.3.1 predates these additions.

```python
import tmap

model, viz = tmap.from_smiles(["CCO", "CCN", "CCC"], color=["MW", "LogP"])
viz.write_html("molecules.html")
```

Pass `output=` to write the file directly. See the [builder reference](docs/api_reference.md#map-builders) for metadata, Parquet files and structure directories.

```bash
tmap build data.csv --smiles smiles --color MW,LogP -o molecules.html
tmap build vectors.npy -o vectors.html
tmap build structures/ --alignment hits.m8 -o proteins.html
```

## Notebooks

Run these from the `notebooks/` directory so the relative data paths work. Install Jupyter and the extras each notebook uses. Notebooks 10 and 14 need external files. Notebook 13 includes a small example you can run locally.

| Notebook | Topic |
|----------|-------|
| [01 Quickstart](notebooks/01_quickstart.ipynb) | Shortest end-to-end walkthrough on a small molecule table |
| [02 Cheminformatics](notebooks/02_cheminformatics.ipynb) | SMILES → fingerprints → interactive molecular map |
| [03 Continuous Embeddings](notebooks/03_continuous_embeddings.ipynb) | Cosine and euclidean on MNIST and when to use each |
| [04 Working with a Fitted Model](notebooks/04_working_with_a_fitted_model.ipynb) | `kneighbors`, `transform`, `add_points`, tree paths and hops, disconnected graphs, save/load, external kNN |
| [05 Single-Cell](notebooks/05_single_cell.ipynb) | RNA-seq with PBMC 3k, pseudotime, UMAP comparison |
| [06 FAQ](notebooks/06_faq.ipynb) | Troubleshooting and common questions |
| [07 MinHash Deep Dive](notebooks/07_minhash_deep_dive.ipynb) | Encoding methods and when to use each |
| [08 Notebook Widgets](notebooks/08_jscatter_demo.ipynb) | Coloring, tooltips, lasso selection with jupyter-scatter |
| [09 Card Configuration](notebooks/09_card_configuration.ipynb) | Pinned card layout, fields, and links |
| [10 Protein Analysis](notebooks/10_protein_analysis.ipynb) | FASTA, ESM embeddings, AlphaFold |
| [11 USearch Jaccard](notebooks/11_usearch_jaccard.ipynb) | Native binary Jaccard backend (high recall, low memory) |
| [12 Lower-Level Pipeline](notebooks/12_lower_level_pipeline.ipynb) | MinHash + LSHForest + OGDF layout + `TmapViz`, step by step |
| [13 Local Protein Structures](notebooks/13_local_protein_structures.ipynb) | Pinned cards with locally stored PDB/mmCIF structures |
| [14 CAZyme Analysis](notebooks/14_cazyme_analysis.ipynb) | GH43 glycoside hydrolase family map, contributed example |

## Performance

On master, fitting a map of 500,000 ChEMBL 37 molecules from a precomputed neighbor
graph took **25.45 seconds** and used **71% less peak memory** than the
[previous implementation](https://github.com/afloresep/tmap2/commit/bca1faebf49653e4bebe7579e2e8c9352c1abcb1).

| Molecules | Previous | Current | Speedup | Peak RSS, previous → current |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.53 s | 0.99 s | 1.55× | 198 → 140 MiB |
| 100,000 | 10.78 s | 3.76 s | 2.87× | 873 → 300 MiB |
| 500,000 | 66.19 s | 25.45 s | 2.60× | 3,705 → 1,077 MiB |

These are medians over three seeds on a Ryzen 7 8700F running Linux and
Python 3.12. Both versions used the same frozen graphs (20 neighbors per
molecule), Release builds and 1,000 layout iterations with crossing reduction
enabled. Timings cover `TMAP.fit(knn_graph=...)` and exclude fingerprinting,
neighbor search and HTML export. All nine pairs of runs produced identical
coordinates, ordered tree edges and weights.

The C++ backend reads NumPy arrays directly and sends only the spanning tree
to OGDF. Compact adjacency arrays and a linear-time breadth-first traversal
also speed up tree analysis. On the same 100,000-node tree, `bfs()` ran
3.4× faster and `distances_from()` ran 10.6× faster.

## Development

```bash
git clone --recurse-submodules https://github.com/afloresep/tmap2.git
cd tmap2
pip install -e ".[dev,all]"
pytest -v
```

## License

[MIT License](LICENSE). Based on the original [TMAP](https://github.com/reymond-group/tmap) by Daniel Probst and Jean-Louis Reymond.

## Citation

Please cite the TMAP2 preprint if you use it in your research.

> **From Proteins and Molecules to Cats and Dogs: Visualization as Scalable Minimum Spanning Trees**  
> Alejandro Flores Sepúlveda, Maarten Boneschansker, Daniel Probst, Jean-Louis Reymond  
> *ChemRxiv*, 2026.  
> [https://doi.org/10.26434/chemrxiv.15008307/v1](https://doi.org/10.26434/chemrxiv.15008307/v1)

```bibtex
@article{floressepulveda2026tmap,
  title   = {From Proteins and Molecules to Cats and Dogs: Visualization as Scalable Minimum Spanning Trees},
  author  = {Flores Sepúlveda, Alejandro and Boneschansker, Maarten and Probst, Daniel and Reymond, Jean-Louis},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15008307/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15008307/v1},
  note    = {ChemRxiv preprint}
}
```
