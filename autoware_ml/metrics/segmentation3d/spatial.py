# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fixed-radius neighbourhood helpers for the point-level segmentation metrics.

The neighbourhood-tolerant error rate and the drivable-area cluster count need
spatial neighbour queries on a frame's points. These are tested wrappers over
``scipy.spatial.cKDTree``, so the metric components stay focused on their own math.
The tolerant error rescue first narrows its candidates with a ground grid of
radius-wide cells.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float, Int, Int64
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# Largest occupancy grid the rescue prefilter allocates, one byte per cell. A frame
# whose points span more than this (a stray point far from the scene) skips the
# prefilter and searches every candidate.
_MAX_PREFILTER_CELLS = 1 << 24

# Relative amount by which a prefilter cell is wider than the rescue radius. A cell
# exactly ``radius`` wide would already keep two points within ``radius`` in the same
# or adjacent cells; the margin keeps that true when rounding nudges a coordinate
# across a cell border.
_PREFILTER_CELL_MARGIN = 1e-6


def tolerant_error_mask(
    coord: Float[np.ndarray, "num_points num_coord"],
    pred: Int[np.ndarray, " num_points"],
    target: Int[np.ndarray, " num_points"],
    radius: float,
) -> Bool[np.ndarray, " num_points"]:
    """Misclassified points that have no correct-class neighbour within ``radius``.

    A point ``p`` counts as an error only when it is wrong (``pred != target``)
    *and* no point ``q`` within ``radius`` was predicted as ``p``'s true class
    (``pred[q] == target[p]``). This forgives boundary jitter and annotation noise:
    a flipped point beside a correctly predicted one does not count. At
    ``radius <= 0`` it reduces to the plain misclassification mask. Empty input
    returns an empty mask.

    Evaluated per true class: a wrong point of class ``c`` is rescued exactly when
    its nearest point *predicted* ``c`` lies within ``radius``, so each class is one
    nearest-neighbour query bounded by the radius. Only the candidates in the
    grid cells around a wrong point of the class can rescue one, so the tree of a
    class is built over those alone, not over every point predicted the class.

    Args:
        coord: Point coordinates ``(N, 3)``.
        pred: Predicted labels ``(N,)``.
        target: True labels ``(N,)``.
        radius: Rescue radius in meters.

    Returns:
        Boolean error mask ``(N,)``.
    """
    n = coord.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=bool)
    wrong = pred != target
    if not wrong.any() or radius <= 0.0:
        return wrong.copy()
    mask = wrong.copy()
    points = np.asarray(coord, dtype=np.float64)
    cells, grid_shape = _prefilter_cells(points[:, :2], radius)
    # The search bound sits one step above the radius and the hit is checked against
    # the radius itself, so a neighbour at exactly ``radius`` rescues, as it always did.
    # The check sums the squares in x, y, z order, as the counting query
    # (``query_ball_point``) does, so a distance within rounding of the radius gets
    # the same verdict; a different summation order (``np.einsum``) can flip it.
    bound = np.nextafter(radius, np.inf)
    for true_class in np.unique(target[wrong]):
        candidates = np.flatnonzero(pred == true_class)
        if candidates.size == 0:
            continue  # nothing predicted this class anywhere, no rescue possible
        queries = np.flatnonzero(wrong & (target == true_class))
        if cells is not None:
            neighbourhood = _neighbourhood_mask(cells, grid_shape, queries)
            candidates = candidates[neighbourhood[cells[candidates]]]
            if candidates.size == 0:
                continue
        _, nearest = cKDTree(points[candidates]).query(
            points[queries], k=1, distance_upper_bound=bound
        )
        found = nearest < candidates.size
        offset = points[queries[found]] - points[candidates[nearest[found]]]
        squared = offset[:, 0] ** 2 + offset[:, 1] ** 2 + offset[:, 2] ** 2
        within = squared <= radius * radius
        mask[queries[found][within]] = False
    return mask


def _prefilter_cells(
    xy: Float[np.ndarray, "num_points 2"], radius: float
) -> tuple[Int64[np.ndarray, " num_points"] | None, tuple[int, int]]:
    """Flat index of every point's cell in a ground grid, padded by one cell all round.

    The cell side is a hair above ``radius``, so two points within ``radius`` of each
    other always sit in the same or in adjacent cells.

    Args:
        xy: Ground coordinates ``(N, 2)``.
        radius: Rescue radius in meters.

    Returns:
        The flat cell index per point and the grid shape, or ``None`` and an empty
        shape when the points span too wide an area (or are not finite) for a grid.
    """
    cell_side = radius * (1.0 + _PREFILTER_CELL_MARGIN)
    low = xy.min(axis=0)
    span = (xy.max(axis=0) - low) / cell_side
    if not np.all(np.isfinite(span)) or (span[0] + 3.0) * (span[1] + 3.0) > _MAX_PREFILTER_CELLS:
        return None, (0, 0)
    index = np.floor((xy - low) / cell_side).astype(np.int64) + 1
    shape = (int(index[:, 0].max()) + 2, int(index[:, 1].max()) + 2)
    return index[:, 0] * shape[1] + index[:, 1], shape


def _neighbourhood_mask(
    cells: Int64[np.ndarray, " num_points"],
    grid_shape: tuple[int, int],
    queries: Int64[np.ndarray, " num_queries"],
) -> Bool[np.ndarray, " num_cells"]:
    """Mask of the grid cells within one cell of a query point.

    Args:
        cells: Flat cell index of every point, from :func:`_prefilter_cells`.
        grid_shape: Shape of the padded grid.
        queries: Indices of the query points.

    Returns:
        Flat boolean grid, true in the three-by-three block around every query.
    """
    near = np.zeros(grid_shape[0] * grid_shape[1], dtype=bool)
    occupied = np.unique(cells[queries])
    for row_step in (-grid_shape[1], 0, grid_shape[1]):
        for column_step in (-1, 0, 1):
            near[occupied + row_step + column_step] = True
    return near


def cluster_sizes(
    coord: Float[np.ndarray, "num_points num_coord"], radius: float
) -> Int64[np.ndarray, " num_clusters"]:
    """Sizes of the connected components of the radius-neighbour graph.

    Two points are linked when they lie within ``radius`` and a cluster is a
    connected component. Empty input returns an empty array.

    Args:
        coord: Point coordinates ``(N, 3)``.
        radius: Linking radius in meters.

    Returns:
        Component sizes, one entry per cluster.
    """
    n = coord.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    pairs = cKDTree(coord).query_pairs(r=radius, output_type="ndarray")
    return np.bincount(_component_labels(n, pairs)).astype(np.int64)


def cluster_counts(
    coord: np.ndarray, labels: np.ndarray, num_classes: int, radius: float, min_points: int = 1
) -> tuple[int, np.ndarray]:
    """Clusters among all the points, and per class among that class's own points.

    The per-class count links only points of the same label, as clustering each
    class's points on their own would. Both counts read one neighbour search: the
    pairs of a class are the pairs of the whole set whose two points carry that
    label.

    Args:
        coord: Point coordinates ``(N, 3)``.
        labels: Class index per point ``(N,)``, in ``[0, num_classes)``.
        num_classes: Number of classes the per-class count covers.
        radius: Linking radius in meters.
        min_points: Smallest cluster that counts.

    Returns:
        The number of clusters over all points, and ``(num_classes,)`` clusters per
        class.
    """
    n = coord.shape[0]
    if n == 0:
        return 0, np.zeros((num_classes,), dtype=np.int64)
    pairs = cKDTree(coord).query_pairs(r=radius, output_type="ndarray")
    whole_sizes = np.bincount(_component_labels(n, pairs))
    same_class = labels[pairs[:, 0]] == labels[pairs[:, 1]]
    component = _component_labels(n, pairs[same_class])
    sizes = np.bincount(component)
    # every point of a component carries the same label, so any member names its class
    component_class = np.zeros(sizes.shape[0], dtype=np.int64)
    component_class[component] = labels
    per_class = np.bincount(component_class[sizes >= min_points], minlength=num_classes)
    return int(np.sum(whole_sizes >= min_points)), per_class.astype(np.int64)


def _component_labels(num_points: int, pairs: np.ndarray) -> np.ndarray:
    """Connected-component label of every point, given the linked index pairs.

    Args:
        num_points: Number of points, the nodes of the graph.
        pairs: Linked pairs ``(P, 2)``, every pair once.

    Returns:
        Component label per point ``(num_points,)``.
    """
    # float64 is the dtype csgraph works on, so it takes the graph as it is.
    graph = coo_matrix(
        (np.ones(pairs.shape[0], dtype=np.float64), (pairs[:, 0], pairs[:, 1])),
        shape=(num_points, num_points),
    )
    # The pairs hold no duplicate, and the traversal does not need them ordered, so
    # the conversion can skip sorting every row, which costs more than the search.
    graph.has_canonical_format = True
    _, labels = connected_components(graph.tocsr(), directed=False)
    return labels
