# TMAP2 documentation

TMAP2 draws one point per row. It connects points using distances in the original data and draws the resulting tree in two dimensions.

## Start here

- [Make your first map](../README.md#make-your-first-map) and open it in a browser.
- [Map molecules](molecule_tutorial.md) from the [example CSV](../examples/cluster_65053.csv) with RDKit.
- [Compare protein structures and Boltz predictions](visualization_guide.md#compare-protein-structures) from local files.
- [Explore a map](visualization_guide.md) with colors, filters, labels and pinned cards.
- [Look up a function](api_reference.md) or [browse the example scripts](../examples/README.md).

## Fit a model

Install `tmap2` and pass a matrix to `TMAP.fit`. This example runs with NumPy and the base package.

```python
import numpy as np
from tmap import TMAP

X = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]])
model = TMAP(metric="euclidean", n_neighbors=2).fit(X)
print(model.path(0, 4))
model.to_html("map.html")
```

Open `map.html` in a browser. For a larger dataset, replace `X` with your own rows and choose a metric below. Keep `n_neighbors` smaller than the number of rows.

The [map builders](api_reference.md#map-builders) also accept files directly. The [fitted model notebook](../notebooks/04_working_with_a_fitted_model.ipynb) covers new points, paths, saving and loading.

## Choose a metric

| Input | Metric | Good for |
|-------|--------|----------|
| Binary matrix | `jaccard` | Molecular fingerprints and other 0/1 features |
| Lists of feature indices, lists of strings, SciPy sparse matrix | `jaccard` | Sets of tokens, k-mers, very sparse features |
| Dense float matrix | `cosine` | Embeddings where direction matters |
| Dense float matrix | `euclidean` | Embeddings where magnitude matters |
| Distance matrix | `precomputed` | Distances you already computed elsewhere |
| `KNNGraph` | `fit(knn_graph=...)` | Neighbors from FAISS, Annoy, alignment tools and so on |

The first two rows use different search backends (USearch and MinHash + LSHForest). The [API reference](api_reference.md#input-routing) has the details.

## Choose an output

| Goal | Method |
|------|--------|
| Quick notebook exploration | `viz.show()` or `model.plot(...)` |
| Share one file | `viz.write_html(...)` or `model.to_html(...)` |
| Host a large map on a web server | `viz.write_static(...)` |
| Browse a large map locally | `viz.serve(...)` or `model.serve(...)` |
| Figure for a paper | `model.plot_static(...)` |

## Advanced guides

- [MinHash Guide](minhash_guide.md)
- [LSHForest Guide](lshforest_guide.md)
- [USearch Backend](usearch_backend.md)
- [Graph Guide](graph_guide.md)
- [Layout Guide](layout_guide.md)

## Notebooks

The [`notebooks/`](../notebooks) folder has worked examples for cheminformatics, embeddings, single-cell data, proteins and the notebook widgets. The [README](../README.md#notebooks) lists them all.
