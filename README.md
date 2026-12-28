[![Tests](https://github.com/afloresep/tmap2/actions/workflows/tests.yml/badge.svg)](https://github.com/afloresep/tmap2/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/tmap2)](https://pypi.org/project/tmap2/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](#installation)

# TMAP2

TMAP2 draws a tree from high-dimensional data. Each point is one row of your data. Follow a branch to see which items are similar, or pick two points and inspect every step between them.

[Open a map](https://tmap2.gdb.tools/examples/) · [Documentation](https://tmap2.gdb.tools/docs/overview/) · [API reference](https://tmap2.gdb.tools/api-reference/) · [Examples](examples/README.md) · [Notebooks](#notebooks)

[![Oxford Pets map with a Ragdoll cat selected. The inspector shows its photo, the predicted breed and a neighboring image.](docs/images/pets.webp)](https://tmap2.gdb.tools/demos/pets-audit.html)

The classifier called this Ragdoll a Birman. [Open the pet map](https://tmap2.gdb.tools/demos/pets-audit.html) and switch from **breed** to **predicted breed** to see where else it made the same mistake. The colors change and the tree stays in place.

## Installation

Use Python 3.11 or later. Install `tmap2` and import `tmap`.

```bash
pip install tmap2
```

PyPI has wheels for Linux x86_64, Apple Silicon and Windows x86_64 on Python 3.11 to 3.13. Building from source requires CMake and a C++17 compiler.

## Make your first map

This example uses the 1,797 handwritten digits that come with scikit-learn. Each row contains the 64 pixels of one image. The digit labels only set the colors.

```bash
pip install scikit-learn
```

```python
from sklearn.datasets import load_digits
from tmap import TMAP

X, digits = load_digits(return_X_y=True)
model = TMAP(metric="euclidean", n_neighbors=15).fit(X)

viz = model.to_tmapviz()
viz.add_color_layout("Digit", digits.tolist(), categorical=True)
viz.write_html("digits.html")
```

Open `digits.html` in a browser. Click a point to see its neighbors. Pin a second point to trace the path between them. The file includes your data and loads some JavaScript libraries over the internet.

## Read a branch

The first two images in this dataset show a zero and a one. Print the labels along the path to see where the digit changes.

```python
path = model.path(0, 1)
print(digits[path])
print(model.hops(0, 1))      # Number of edges
print(model.distance(0, 1))  # Sum of their weights
```

TMAP finds neighbors in the original data, builds a minimum spanning tree and draws it in 2D with OGDF. Two points can look close on the screen even when the path between them is long. Use `model.distances_from(0)` to measure the distance along the tree from one point to all others.

## Use your own data

| Input | How to fit the map | Worked example |
| --- | --- | --- |
| Binary fingerprints | `TMAP(metric="jaccard").fit(X)` | [Molecules from a CSV](docs/molecule_tutorial.md) |
| Dense vectors | `TMAP(metric="cosine").fit(X)` or `metric="euclidean"` | [Image embeddings](examples/images/pet_breed_audit.py) |
| Token sets or sparse binary features | `TMAP(metric="jaccard").fit(X)` | [MinHash and LSHForest](notebooks/12_lower_level_pipeline.ipynb) |
| Square distance matrix | `TMAP(metric="precomputed").fit(D)` | [Input formats](docs/api_reference.md#input-routing) |
| Neighbor indices and distances | `TMAP().fit(knn_graph=graph)` | [Bring your own graph](notebooks/04_working_with_a_fitted_model.ipynb) |

Set `n_neighbors` below the number of rows. The default is 20. If the neighbor graph splits into pieces, TMAP connects them by default. Check `model.n_components_` and `model.n_bridges_` before interpreting a path across groups.

For repeatable runs, set `reproducible=True`. For new dense vectors, fit with `store_index=True`. Then `transform(X_new)` returns coordinates and `add_points(X_new)` adds the new rows to the map. See [working with a fitted model](notebooks/04_working_with_a_fitted_model.ipynb) for saving and loading.

## Explore and share

[![Oxford Flowers map showing a sweet william and the two photos connected to it](docs/images/flowers.webp)](https://tmap2.gdb.tools/demos/oxford-flowers.html)

[Explore 8,189 flower photos](https://tmap2.gdb.tools/demos/oxford-flowers.html) or [build the map](examples/images/flowers_tmap.py). Click a flower to compare it with its neighbors.

| Goal | Method |
| --- | --- |
| Add information to the inspector | `viz.add_label("Name", names)` |
| Filter without adding another color scale | `viz.add_filter("Score", scores)` |
| Draw structures or show photos | `viz.add_smiles(smiles)` or `viz.add_images(data_uris)` |
| Explore points in Jupyter | `viz.show()` with the notebook extra. Use HTML to see the edges |
| Save a figure with Matplotlib | `model.plot_static(color_by=digits)` |
| Browse a large map locally | `viz.serve()` |
| Publish a map on a static host | `viz.write_static("site/")` |

The [visualization guide](docs/visualization_guide.md) covers colors, filters, search, links and 3D structures.

## Examples and optional packages

Install the extras you need. Each [example script](examples/README.md) lists any additional packages or downloads.

```bash
pip install "tmap2[chemistry]"    # RDKit for fingerprints and properties
pip install "tmap2[notebook]"     # jupyter-scatter for interactive widgets
pip install "tmap2[proteins]"     # Biopython for sequences and structures
pip install "tmap2[singlecell]"   # AnnData for single-cell data
```

From the repository root, try the [bundled molecule table](examples/cluster_65053.csv) with the chemistry extra installed.

```bash
python examples/chemistry/molecules_tmap.py --nrows 3000
```

Open `examples/cluster_65053.html` to inspect the result. When running parallel chemistry or protein helpers in a script, put the call inside a guarded main function or pass `n_workers=1`.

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
