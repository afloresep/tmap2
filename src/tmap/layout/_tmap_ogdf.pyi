"""Type stubs for the _tmap_ogdf C++ extension (pybind11)."""

import enum

import numpy as np
from numpy.typing import NDArray

class Placer(enum.Enum):
    """Initial placement strategy during uncoarsening."""

    Barycenter: int
    Solar: int
    Circle: int
    Median: int
    Random: int
    Zero: int

class Merger(enum.Enum):
    """Graph coarsening strategy."""

    EdgeCover: int
    LocalBiconnected: int
    Solar: int
    IndependentSet: int

class ScalingType(enum.Enum):
    """Scaling strategy for layout."""

    Absolute: int
    RelativeToAvgLength: int
    RelativeToDesiredLength: int
    RelativeToDrawing: int

class LayoutConfig:
    """Configuration for OGDF layout."""

    k: int
    """Number of nearest neighbors for k-NN graph (default: 10)."""

    kc: int
    """Query multiplier for LSH (queries k*kc, keeps k) (default: 10)."""

    fme_iterations: int
    """FastMultipoleEmbedder iterations (default: 1000)."""

    fme_precision: int
    """Multipole expansion precision (default: 4)."""

    sl_repeats: int
    """ScalingLayout repeats (default: 1)."""

    sl_extra_scaling_steps: int
    """Extra scaling steps (default: 2)."""

    sl_scaling_min: float
    """Minimum scaling (default: 1.0)."""

    sl_scaling_max: float
    """Maximum scaling (default: 1.0)."""

    sl_scaling_type: ScalingType
    """Scaling type (default: RelativeToDrawing)."""

    mmm_repeats: int
    """ModularMultilevelMixer repeats (default: 1)."""

    placer: Placer
    """Placer algorithm (default: Barycenter)."""

    merger: Merger
    """Merger algorithm (default: LocalBiconnected)."""

    merger_factor: float
    """Merger factor (default: 2.0)."""

    merger_adjustment: int
    """Edge length adjustment (default: 0)."""

    node_size: float
    """Node size for repulsion (default: 1/65)."""

    deterministic: bool
    """Enable deterministic mode (single thread, seeded RNG)."""

    seed: int | None
    """Random seed (None for unseeded)."""

    def __init__(self) -> None: ...

class LayoutResult:
    """Layout computation result."""

    x: NDArray[np.float32]
    """X coordinates."""

    y: NDArray[np.float32]
    """Y coordinates."""

    s: NDArray[np.uint32]
    """Edge source indices."""

    t: NDArray[np.uint32]
    """Edge target indices."""

    w: NDArray[np.float32]
    """Original unnormalized edge weights."""

def layout_from_edge_list(
    vertex_count: int,
    edges: list[tuple[int, int, float]],
    config: LayoutConfig = ...,
    create_mst: bool = True,
) -> LayoutResult:
    """Compute 2D layout from edge list using OGDF."""
    ...

def layout_from_knn_arrays(
    indices: NDArray[np.int32],
    distances: NDArray[np.float32],
    config: LayoutConfig = ...,
    create_mst: bool = True,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.float32],
]:
    """Compute 2D layout directly from contiguous k-NN arrays."""
    ...
