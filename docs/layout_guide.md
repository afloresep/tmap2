# How TMAP draws the tree

TMAP builds the tree from distances in your data. The layout step assigns 2D coordinates to the points. Changing the drawing can move a branch while keeping the same tree edges.

## From neighbors to coordinates

```txt
Your Data (1000 molecules with 2048-bit fingerprints)
        ↓
    [Neighbor search] → Find the k most similar items for each point
        ↓
    [Graph Building] → Connect neighbors
        ↓
    [Tree Extraction] → Keep the minimum spanning tree
        ↓
    [Layout] → Arrange the tree in 2D space
        ↓
    [Untangle] → Rotate small branches to remove edge crossings
        ↓
    Tree map (x, y coordinates plus tree edges)
```

The neighbor search depends on the input. `TMAP.fit` uses USearch for binary matrices and dense vectors, and MinHash + LSHForest for sets, strings and sparse matrices (see the [API reference](api_reference.md#input-routing)). Steps 1 to 3 below show the MinHash + LSHForest route through the lower-level API, because that is the route where you set the neighbor-search parameters by hand. From Step 4 on, everything applies to every input.

---

## Step 1. Encoding with MinHash

MinHash encodes each row as a fixed number of values.

```python
from tmap import MinHash

mh = MinHash(num_perm=128, seed=42)
signatures = mh.batch_from_binary_array(fingerprints)
```

### Parameters

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `num_perm` | Signature size (class default 128; `TMAP` uses 512) | Higher = more accurate similarity, but slower |
| `seed` | Permutation seed (class default 1; `TMAP` uses `minhash_seed=42`) | The same seed always gives the same signatures |

Similar sets tend to match in more positions of their signatures.

Start with `num_perm=128`. Increase to 256 or 512 if you need more precision for very similar items.

---

## Step 2. Building the LSH Forest Index

LSH Forest indexes the signatures so you can search for similar items.

```python
from tmap import LSHForest

lsh = LSHForest(d=128, l=32)
lsh.batch_add(signatures)
lsh.index()
```

### Parameters

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `d` | Signature dimension | Must equal `num_perm` |
| `l` | Number of prefix trees in the forest (default 8) | Higher = better recall, but more memory |

The forest sorts each of the `l` slices separately. A query searches all of them and combines the candidates.

`TMAP` uses `l = d // 4` (at least 8) for up to a million points, so `l=32` for `d=128` and `l=128` for `d=512`. That is a good starting point for the low-level API too.

---

## Step 3. Finding Neighbors (k-NN Graph)

For each row, find the k nearest neighbors.

With the low-level API this happens inside `layout_from_lsh_forest`, controlled by two `LayoutConfig` fields.

```python
from tmap.layout import LayoutConfig

cfg = LayoutConfig()
cfg.k = 20   # Number of neighbors to keep
cfg.kc = 50  # Search multiplier
```

`cfg.k` and `cfg.kc` are only read by `layout_from_lsh_forest`. The estimator uses its own `n_neighbors` and `kc`, and `layout_from_knn_graph` takes the neighbors you give it.

### Parameters

| Parameter | What it controls | Trade-off |
|-----------|-----------------|-----------|
| `k` | Neighbors per item (default 10) | Higher = denser graph, better connectivity |
| `kc` | Search depth multiplier (default 10) | Higher = better quality neighbors, slower |

### How to think about it

Imagine you're at a party trying to find your 20 closest friends (`k=20`). Asking everyone in the room would take all night. So you ask around your general social circle, check maybe 1000 people (`k * kc = 20 * 50 = 1000`), and pick the 20 you're closest to.

LSH is approximate. Checking more candidates (`k * kc`) makes it more likely that the true nearest neighbors are among them.

- Try `k=10` and `kc=10` for a quick first map.
- Increase `k` or `kc` if related groups look disconnected.

---

## Step 4. The Minimum Spanning Tree (MST)

A minimum spanning tree connects all points in a connected graph with the smallest possible sum of edge weights.

On master, the C++ backend combines duplicate edges, runs Kruskal's algorithm and passes only the selected tree edges to OGDF for layout.

```
k-NN Graph (many edges)  →  MST (n-1 edges)  →  Tree Structure
     ↓                           ↓
   Dense                    Sparse but
  connections              connected
```

If the k-NN graph falls apart into disconnected pieces (some molecules have no path to others), its MST is a forest, and each piece is laid out as a separate island.

With `connect_components=True`, the estimator searches for bridges and links representative points if the search falls short. Check `model.n_components_` and `model.n_bridges_` to see how many pieces and bridges there were. The low-level layout functions leave components separate.

**Ways to reduce fragmentation**

- Increase `k` (more neighbors)
- Increase `kc` (better neighbor quality, LSHForest only)
- Increase `l` in LSHForest (better recall)

---

## Step 5. Force-Directed Layout

OGDF assigns coordinates to the tree nodes.

The layout simulates forces between points.

- **Edges act like springs** (pull connected nodes together)
- **Nodes repel each other** (prevent overlap)
- **The system finds equilibrium** (balanced forces)

It does this on several levels. The tree is first coarsened into smaller and smaller versions, the smallest one is laid out, and then each finer level starts from the coarser layout and relaxes again.

### The adaptive layout (default)

With `adaptive=True` (the default), TMAP sets the repulsion separately for each level. A level with `n` nodes gets a node size of

```
min(ns_cap, ns_coef / n ** ns_exp)
```

so small, coarse levels use `ns_cap`, and very large levels use a smaller size so that millions of points still fit. With the defaults (`ns_cap=0.03`, `ns_coef=2.5`, `ns_exp=0.4`), the cap applies to every level below roughly 60,000 nodes.

```python
cfg = LayoutConfig()
cfg.fme_iterations = 1000  # Simulation steps per level
cfg.ns_cap = 0.03          # Spread
```

#### `ns_cap` (default 0.03)

**The main spread knob.**

| Value | What the map looks like |
|-------|--------|
| 0.01 | A few long branches with open space between them. Easy to follow individual branches |
| 0.03 | Default. Branches fill a disc evenly |
| 0.1 | Fills the disc even more evenly, with short, bushy branches |

These descriptions come from a 10,000-molecule map; the exact look depends on your data, so try two or three values.

#### `ns_coef` and `ns_exp` (defaults 2.5 and 0.4)

Control how fast the node size shrinks on large levels. They matter mostly above about 60,000 points. Leave them alone unless a very large map looks crowded or too sparse at the finest level.

#### `quad_rotate` (default True)

Rotates the simulation frame at each level. Without it, a faint cross can show up through the center of the map.

#### `fme_iterations` (default 1000)

**Number of simulation steps**

| Value | Effect |
|-------|--------|
| 100-500 | Fast but rough. Good for exploration. |
| 1000 | Default. Good balance. |
| 2000-5000 | Smoother, more refined. Takes longer. |

The estimator sets the number of iterations from `layout_iterations` unless you pass your own `layout_config`.

### The legacy layout (`adaptive=False`)

With `adaptive=False`, the older multilevel layout uses two additional settings.

- `node_size` sets one repulsion size for all levels. The default is 1/65. Larger values spread the tree out more.
- `mmm_repeats` sets how often each level is refined. The default is 1.

Use this mode if you want maps closer to the look of the original TMAP.

---

## Step 6. Untangle

The untangle pass moves subtrees to reduce edge crossings.

A force-directed layout usually leaves some branches lying across each other. The untangle pass (`untangle=True` by default) goes through the subtrees of the finished tree, smallest first, and tries turning each one rigidly around the point where it attaches to its parent. It keeps a move only if the total number of crossing tree edges goes down. Edge lengths don't change, and the pass uses no randomness, so the same layout always untangles the same way.

| Field | Default | What it does |
|-------|---------|--------------|
| `untangle` | `True` | Turn the pass on or off |
| `untangle_mode` | `UntangleMode.Rotate` | `Rotate` tries rotations; `Reflect` only mirrors each subtree across the line from its parent |
| `untangle_max_sub` | 2000 | Largest subtree (in points) that may be moved. `0` means no limit |
| `untangle_max_angle` | 90 | Largest turn in degrees. `0` means no limit |
| `untangle_rot_steps` | 64 | Rotation angles tried per subtree, spread around the full circle |
| `untangle_passes` | 4 | Sweeps over all subtrees. Stops early when a sweep changes nothing |
| `untangle_slide_eps` | 0.0 | Lets a subtree also slide along its stem by up to this fraction of the stem length. `0` keeps edge lengths exact |
| `untangle_slide_steps` | 5 | Slide positions tried when `untangle_slide_eps > 0` |

Because it counts crossings only, the pass will sometimes swing a large branch to a spot with fewer crossings that looks worse, for example out to the edge of the map. If that happens, lower `untangle_max_sub` or set `untangle=False`. [`examples/layout/untangle_demo.py`](../examples/layout/untangle_demo.py) shows the pass on and off side by side.

---

## Step 7. Scaling and Final Touches

### `sl_scaling_type`

**How the layout scales during refinement**

| Type | When to use |
|------|-------------|
| `RelativeToDrawing` (default) | Most cases. Scales based on current drawing. |
| `RelativeToAvgLength` | When edge weights vary a lot. Respects average edge length. |
| `RelativeToDesiredLength` | Scales relative to the desired edge length. |
| `Absolute` | Fixed scaling factors (`sl_scaling_min`, `sl_scaling_max`). |

#### `sl_extra_scaling_steps` (default 2)

Additional refinement steps for scaling. Higher = smoother scaling transitions.

### Output coordinates

The final `x` and `y` are each rescaled to [-0.5, 0.5] on their own, so the returned layout always fills a square. The original aspect ratio is not kept.

---

## Placer and merger settings

These control the multilevel algorithm's internal behavior.

### Placer (where to put nodes when expanding)

| Type | Description | Best for |
|------|-------------|----------|
| `Barycenter` (default) | Center of neighbors | Most cases |
| `Zero` | Same as parent | Stable, predictable |
| `Median` | Median of neighbors | Outlier-resistant |
| `Circle` | Circle around neighbors | Spreading out |
| `Solar` | Solar system arrangement | Hierarchical data |
| `Random` | Random placement | Exploration. Still reproducible with `deterministic=True` and a seed |

### Merger (how to simplify the graph)

| Type | Description | Best for |
|------|-------------|----------|
| `LocalBiconnected` (default) | Preserves local structure | Most cases |
| `EdgeCover` | Based on edge coverage | Dense graphs |
| `Solar` | Sun/planet hierarchy | Hierarchical data |
| `IndependentSet` | GRIP-style | Very large graphs |

`merger_factor` (default 2.0) sets how much each coarsening step shrinks the graph for `EdgeCover` and `LocalBiconnected`, and the search depth for `IndependentSet`. `Solar` ignores it.

Stick with defaults (`Barycenter` + `LocalBiconnected`) unless you have a specific reason to change.

---

## Using a LayoutConfig with the estimator

Pass a config to `TMAP` to change the layout while keeping the high-level API.

```python
from tmap import TMAP
from tmap.layout import LayoutConfig

cfg = LayoutConfig()
cfg.ns_cap = 0.015
cfg.untangle_max_sub = 500

model = TMAP(metric="cosine", layout_config=cfg).fit(X)
```

The estimator applies these settings when it builds the layout.

- The estimator sets `cfg.deterministic = True` and `cfg.seed` to its own `seed`, on the object you passed. Everything else you set is kept.
- `layout_iterations` is ignored when you pass a config; set `cfg.fme_iterations` instead.
- `cfg.k` and `cfg.kc` are ignored; use `n_neighbors` and `kc` on `TMAP`.

---

## Reproducible Layouts

The layout is reproducible when `deterministic=True` and `seed` is set. `deterministic=True` runs the simulation on one thread with a seeded random generator. Without it, the simulation uses all cores and each run comes out a little different, even with a seed. With `deterministic=True` and no seed, the seed is 0.

The estimator seeds the layout. For repeatable neighbor search as well, pass `reproducible=True` to build the HNSW index on one thread.

---

## Putting It All Together

Try these settings as a starting point.

### Quick Exploration

```python
cfg = LayoutConfig()
cfg.fme_iterations = 500
cfg.untangle = False
```

### Clear Branches For Figures

```python
cfg = LayoutConfig()
cfg.ns_cap = 0.015           # longer branches with more space between them
cfg.fme_iterations = 2000
cfg.deterministic = True
cfg.seed = 42
```

### Very Large Datasets (>100k points)

```python
cfg = LayoutConfig()
cfg.fme_iterations = 500             # Lower for speed
cfg.merger = Merger.IndependentSet   # Worth trying on large graphs
```

`Merger` comes from `tmap.layout`, like `LayoutConfig`.

---

## Common Issues and Fixes

### Separate islands instead of one tree

The k-NN graph has disconnected components.

1. With the estimator, keep `connect_components=True` (the default) and check `model.n_components_`
2. Increase `k` (more neighbors per point)
3. Increase `kc` (better quality neighbors, LSHForest only)
4. Increase `l` in LSHForest (better recall)
5. Check if your data naturally has isolated clusters

### Tree looks too compact or cluttered

1. Lower `ns_cap` (e.g., from 0.03 to 0.015) to get fewer, longer branches with more space around them
2. Increase `fme_iterations`

### Tree looks too sparse, with lots of empty space

1. Raise `ns_cap` (e.g., from 0.03 to 0.05)

### A big branch jumped to a strange place

The untangle pass moved it to reduce crossings.

1. Lower `untangle_max_sub` so only smaller subtrees can move
2. Set `untangle = False`

### Layout changes each run

```python
cfg.deterministic = True
cfg.seed = 42  # Any fixed number
```

With the estimator, the layout is already deterministic; pass `reproducible=True` to `TMAP` to make the neighbor search deterministic too.

### Layout takes too long

1. Decrease `fme_iterations` (e.g., 500 instead of 1000)
2. Set `untangle = False`
3. Decrease `k` and `kc`

---

## Complete Example

```python
import numpy as np
from tmap import MinHash, LSHForest
from tmap.layout import layout_from_lsh_forest, LayoutConfig

# Your data: binary fingerprints (n_samples x n_bits)
fingerprints = np.random.default_rng(42).integers(0, 2, (1000, 2048), dtype=np.uint8)

# Step 1: Encode
mh = MinHash(num_perm=128, seed=42)
signatures = mh.batch_from_binary_array(fingerprints)

# Step 2: Index
lsh = LSHForest(d=128, l=32)
lsh.batch_add(signatures)
lsh.index()

# Steps 3 to 7: neighbors, tree, layout and untangle in one call
cfg = LayoutConfig()
cfg.k = 20
cfg.kc = 50
cfg.deterministic = True
cfg.seed = 42

x, y, s, t = layout_from_lsh_forest(lsh, cfg)

# x, y: coordinates for each point
# s, t: edges (s[i] connects to t[i])
print(f"Laid out {len(x)} points with {len(s)} edges")
```

---

## Parameter Reference Card

| Parameter | Default | Effect |
|-----------|---------|--------|
| **k** | 10 | Neighbors per point (`layout_from_lsh_forest` only) |
| **kc** | 10 | Search depth (`layout_from_lsh_forest` only) |
| **fme_iterations** | 1000 | Simulation steps. Higher = smoother |
| **fme_precision** | 4 | Accuracy of the multipole approximation of repulsion |
| **adaptive** | True | Per-level node size. `False` = legacy layout |
| **ns_cap** | 0.03 | Spread (adaptive mode). Lower = longer, more separated branches |
| **ns_coef** | 2.5 | Node-size coefficient for large levels (adaptive mode) |
| **ns_exp** | 0.4 | Node-size exponent for large levels (adaptive mode) |
| **quad_rotate** | True | Rotate the frame per level to avoid a central cross (adaptive mode) |
| **node_size** | 1/65 | Repulsion (legacy mode only) |
| **mmm_repeats** | 1 | Refinement passes (legacy mode only) |
| **sl_repeats** | 1 | Scaling layout repeats |
| **sl_extra_scaling_steps** | 2 | Scaling refinement. Higher = smoother |
| **sl_scaling_type** | RelativeToDrawing | How scaling is measured |
| **sl_scaling_min / sl_scaling_max** | 1.0 / 1.0 | Scaling range |
| **placer** | Barycenter | Where nodes go when a level is expanded |
| **merger** | LocalBiconnected | How the graph is coarsened |
| **merger_factor** | 2.0 | Coarsening step size (see Merger above) |
| **merger_adjustment** | 0 | Edge length adjustment when merging |
| **untangle** | True | Crossing-reduction pass (see Step 6 for its other fields) |
| **deterministic** | False | One thread, seeded random generator. The estimator sets it to True |
| **seed** | None | Random seed. The estimator sets it to its own `seed` |

---

## Next Steps

- Run the lower-level pipeline end to end in [notebook 12](../notebooks/12_lower_level_pipeline.ipynb)
- Compare untangle on and off with `examples/layout/untangle_demo.py`
- Experiment with `ns_cap` on your data
- Check `TmapViz` for interactive visualization options

---

## Related Documentation

- [Encode data with MinHash](minhash_guide.md)
- [Build an index and query neighbors](lshforest_guide.md)
- [Build and traverse a tree](graph_guide.md)
- [Look up functions and arguments](api_reference.md)
