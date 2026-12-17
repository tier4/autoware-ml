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

"""The raster membership test must agree with shapely point for point."""

from __future__ import annotations

import unittest
from unittest import mock
import warnings

import numpy as np
import shapely
import torch
from shapely.geometry import Polygon

from autoware_ml.metrics.geometry.lanelet import LaneletMap
from autoware_ml.metrics.geometry import region_raster
from autoware_ml.metrics.geometry.region_raster import RegionRaster, _device_tables


def _star(center: tuple[float, float], radius: float, spikes: int, rotation: float) -> Polygon:
    """A concave star polygon, edges at every angle."""
    angles = rotation + np.arange(2 * spikes) * np.pi / spikes
    radii = np.where(np.arange(2 * spikes) % 2 == 0, radius, 0.45 * radius)
    return Polygon(
        np.column_stack([center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)])
    )


def _region():
    """A multipolygon with a hole, concave parts, thin slivers and a far-away piece."""
    road = Polygon(
        [(0, 0), (60, 0), (60, 8), (35, 8), (35, 30), (27, 30), (27, 8), (0, 8)],
        holes=[[(40, 2), (44, 2), (44, 5), (40, 5)]],
    )
    sliver = Polygon([(0, 9), (60, 9.07), (60, 9.1), (0, 9.03)])
    return shapely.union_all(
        [road, sliver, _star((80.3, 20.7), 9.0, 7, 0.3), _star((520.0, -300.0), 3.0, 5, 1.1)]
    )


def _probe_points(region, rng: np.random.Generator) -> np.ndarray:
    """Uniform points, points on and hugging every edge, and points hugging every vertex."""
    min_x, min_y, max_x, max_y = region.bounds
    uniform = rng.uniform((min_x - 5, min_y - 5), (max_x + 5, max_y + 5), size=(20000, 2))
    rings = shapely.get_rings(shapely.get_parts(region))
    coords, ring = shapely.get_coordinates(rings, return_index=True)
    near_vertices = np.repeat(coords, 20, axis=0) + rng.normal(0, 1e-3, size=(len(coords) * 20, 2))
    same_ring = ring[1:] == ring[:-1]
    starts, ends = coords[:-1][same_ring], coords[1:][same_ring]
    t = rng.uniform(0, 1, size=(len(starts), 1))
    # On an edge up to the rounding of the interpolation, which the orientation
    # tolerance has to absorb.
    on_edges = starts + t * (ends - starts)
    near_edges = np.repeat(on_edges, 10, axis=0) + rng.normal(0, 1e-4, size=(len(on_edges) * 10, 2))
    return np.concatenate([uniform, near_vertices, on_edges, near_edges])


def _cell_corners(raster: RegionRaster, low: float, high: float) -> np.ndarray:
    """The raster's cell corners between ``low`` and ``high`` metres on both axes."""
    axes = [
        origin
        + raster.cell_size
        * np.arange(np.ceil((low - origin) / raster.cell_size), (high - origin) / raster.cell_size)
        for origin in raster.origin
    ]
    return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)


def _torch_lookup(raster: RegionRaster, points: np.ndarray) -> np.ndarray:
    """The tensor branch of the raster's lookup, run on CPU tensors.

    ``contains_tensor`` sends a CPU tensor to the NumPy branch, so tests reach the tensor
    branch here, where CI runs them without a GPU. The device tables are dropped
    afterwards, so no raster's tables outlive the test.
    """
    try:
        cpu = torch.device("cpu")
        return raster._lookup(torch.from_numpy(points), _device_tables(raster, cpu)).numpy()
    finally:
        _device_tables.cache_clear()


def _devices_with_cuda() -> list[str]:
    """The CPU, and CUDA when a device is available."""
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class RegionRasterTest(unittest.TestCase):
    """Exactness against shapely.contains on NumPy and torch inputs."""

    def setUp(self) -> None:
        _device_tables.cache_clear()
        self.addCleanup(_device_tables.cache_clear)
        self.region = _region()
        shapely.prepare(self.region)
        self.points = _probe_points(self.region, np.random.default_rng(7))
        self.expected = shapely.contains_xy(self.region, self.points[:, 0], self.points[:, 1])

    def test_numpy_lookup_equals_shapely(self) -> None:
        """Test that the NumPy lookup equals shapely at every cell size.

        Input: the multipolygon from ``_region`` (a hole, concave stars, a 3 cm sliver and a
        far-away part), the points from ``_probe_points`` (uniform, on every edge up to
        rounding, scattered about 1 mm around every vertex and 0.1 mm around every edge),
        and the raster's own cell corners over the road and its surroundings.
        Expected: ``contains`` equals shapely.contains point for point.
        Check: cell sizes 0.25, 0.5, 1 and 3 m with 8-cell tiles.
        """
        for cell_size in (0.25, 0.5, 1.0, 3.0):
            with self.subTest(cell_size=cell_size):
                raster = RegionRaster(self.region, cell_size=cell_size, tile_cells=8)
                corners = _cell_corners(raster, -2.0, 62.0)
                points = np.concatenate([self.points, corners])
                expected = np.concatenate(
                    [self.expected, shapely.contains_xy(self.region, corners[:, 0], corners[:, 1])]
                )
                np.testing.assert_array_equal(raster.contains(points), expected)

    def test_tensor_lookup_equals_shapely(self) -> None:
        """Test that the tensor lookup equals shapely and answers on the input's device.

        Input: the same region and points as float64 tensors, on CUDA when available, with
        0.5 m cells and 16-cell tiles. A CPU tensor takes the NumPy lookup, which
        ``test_cpu_tensor_takes_the_numpy_lookup`` covers.
        Expected: ``contains_tensor`` returns a mask on the CUDA device equal to
        shapely.contains, and so does the tensor branch of the lookup run on CPU tensors.
        Check: the CUDA mask's device and values, and the values of the tensor branch.
        """
        raster = RegionRaster(self.region, cell_size=0.5, tile_cells=16)
        if torch.cuda.is_available():
            mask = raster.contains_tensor(torch.from_numpy(self.points).cuda())
            self.assertEqual(mask.device.type, "cuda")
            np.testing.assert_array_equal(mask.cpu().numpy(), self.expected)
        np.testing.assert_array_equal(_torch_lookup(raster, self.points), self.expected)

    def test_grad_tracking_tensor_reaches_shapely(self) -> None:
        """Test that a tensor that tracks gradients is answered, its exact points too.

        Input: the probe points, which include points on every edge, as a float64 tensor with
        ``requires_grad``, on the CPU and, when available, on CUDA.
        Expected: the lookup reads the points without their graph, so the points it sends to
        shapely are read as an array, and the mask equals shapely.contains.
        Check: on every available device, some points reach shapely, and the mask equals
        shapely's.
        """
        raster = RegionRaster(self.region, cell_size=0.5)
        shapely_contains = RegionRaster._shapely_contains
        for device in _devices_with_cuda():
            with self.subTest(device=device):
                points = torch.from_numpy(self.points).to(device).requires_grad_()
                exact_counts = []

                def counting(raster, xy, exact_counts=exact_counts):
                    exact_counts.append(len(xy))
                    return shapely_contains(raster, xy)

                with mock.patch.object(
                    RegionRaster, "_shapely_contains", autospec=True, side_effect=counting
                ):
                    mask = raster.contains_tensor(points)

                self.assertGreater(sum(exact_counts), 0)
                np.testing.assert_array_equal(mask.cpu().numpy(), self.expected)

    def test_cpu_tensor_takes_the_numpy_lookup(self) -> None:
        """Test that a CPU tensor is answered by the NumPy lookup.

        Input: the probe points as a float64 CPU tensor, with any copy of the tables to a
        device made to fail.
        Expected: ``contains_tensor`` answers through the NumPy lookup, which reads the
        tensor's memory, so no tables are copied, and the mask equals shapely.contains.
        Check: no table copy is attempted, and the mask is a boolean CPU tensor equal to
        shapely's.
        """
        raster = RegionRaster(self.region, cell_size=0.5)
        with mock.patch.object(
            region_raster,
            "_device_tables",
            side_effect=AssertionError("tensor lookup of a CPU tensor"),
        ):
            mask = raster.contains_tensor(torch.from_numpy(self.points))

        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.device.type, "cpu")
        np.testing.assert_array_equal(mask.numpy(), self.expected)

    def test_empty_region_and_empty_input(self) -> None:
        """Test that an empty region contains nothing and no points give an empty mask.

        Input: a raster of an empty polygon, which has no grid, probed with the usual points,
        and a raster of the test region probed with zero points, as arrays and as tensors on
        the CPU and, when available, on CUDA.
        Expected: the empty region answers False everywhere, and zero points give shape (0,),
        a tensor on the input's device for a tensor; neither case reaches the grid lookup.
        Check: ``contains`` on arrays, and ``contains_tensor`` on every available device, with
        the grid lookup made to fail.
        """
        empty = RegionRaster(Polygon(), cell_size=0.5)
        raster = RegionRaster(self.region, cell_size=0.5)
        no_lookup = mock.patch.object(
            RegionRaster, "_lookup", side_effect=AssertionError("grid lookup of an empty case")
        )
        no_lookup.start()
        self.addCleanup(no_lookup.stop)
        self.assertFalse(empty.contains(self.points).any())
        self.assertEqual(raster.contains(np.zeros((0, 2))).shape, (0,))
        for device in _devices_with_cuda():
            with self.subTest(device=device):
                empty_mask = empty.contains_tensor(torch.from_numpy(self.points).to(device))
                no_points = raster.contains_tensor(
                    torch.zeros((0, 2), dtype=torch.float64, device=device)
                )

                self.assertFalse(empty_mask.any())
                self.assertEqual(empty_mask.device.type, device)
                self.assertEqual(tuple(no_points.shape), (0,))
                self.assertEqual(no_points.device.type, device)

    def test_points_far_outside_the_raster_are_outside(self) -> None:
        """Test that points far away, not finite, or just outside the region are outside.

        Input: points 1000 km and 100 km away from the region, a point 1e300 m away, points
        with a NaN or an infinite coordinate, and a point at the next float below x = 0,
        just left of the region's edge there.
        Expected: the answers equal shapely.contains, which puts all of them outside, and
        no coordinate too large for a cell index is cast to one, so no warning is raised.
        Check: the NumPy and tensor masks, with warnings turned into errors.
        """
        raster = RegionRaster(self.region, cell_size=0.5)
        far = np.array(
            [
                [-1e6, 0.0],
                [1e6, 1e6],
                [30.0, -1e5],
                [1e300, 4.0],
                [np.nan, 4.0],
                [np.inf, 4.0],
                [30.0, -np.inf],
                [np.nextafter(0.0, -1.0), 4.0],
            ]
        )
        expected = shapely.contains_xy(self.region, far[:, 0], far[:, 1])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mask = raster.contains(far)
            tensor_mask = _torch_lookup(raster, far)
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(tensor_mask, expected)
        self.assertFalse(expected.any())

    def test_cells_whose_centre_lies_on_an_edge_are_exact(self) -> None:
        """Test that cells whose centre lies on an edge give shapely's answer in both orientations.

        Input: an L-shaped region whose inner vertical edge, x = 1.25, runs through the
        centres of a column of 0.5 m cells (the raster starts one cell left of x = 0),
        with its ring counter-clockwise and clockwise, probed on a fine grid, on that
        edge and within 1e-9 m of it.
        Expected: those cells cannot use their centre as the parity reference, so their
        points are answered by shapely, and every answer equals shapely.contains in both
        orientations. Without the fallback the clockwise ring gets 400 grid points wrong.
        Check: at least one such cell, and the NumPy and tensor masks equal shapely's.
        """
        corners = [(0, 0), (4, 0), (4, 4), (1.25, 4), (1.25, 2), (0, 2)]
        grid = np.stack(np.meshgrid(np.arange(-1, 5, 0.05), np.arange(-1, 5, 0.05)), -1)
        edge_y = np.linspace(1.9, 4.1, 221)
        points = np.concatenate(
            [
                grid.reshape(-1, 2),
                np.stack([np.full_like(edge_y, 1.25), edge_y], 1),
                np.stack([np.full_like(edge_y, 1.25 - 1e-9), edge_y], 1),
                np.stack([np.full_like(edge_y, 1.25 + 1e-9), edge_y], 1),
            ]
        )
        for orientation, ring in (("counter-clockwise", corners), ("clockwise", corners[::-1])):
            with self.subTest(orientation=orientation):
                region = Polygon(ring)
                raster = RegionRaster(region, cell_size=0.5)
                expected = shapely.contains_xy(region, points[:, 0], points[:, 1])

                self.assertGreater(int(raster.exact.sum()), 0)
                np.testing.assert_array_equal(raster.contains(points), expected)
                np.testing.assert_array_equal(_torch_lookup(raster, points), expected)

    def test_device_tables_beyond_the_limit_are_evicted(self) -> None:
        """Test that only the most recently used rasters keep their device tables.

        Input: one more small raster than ``MAX_DEVICE_TABLE_SETS``, their tables copied to
        the CPU in order, except that the first raster is used again before the last.
        Expected: copying the last raster's tables evicts the least recently used set, the
        second raster's, while the first raster, used again, keeps its set.
        Check: which rasters' sets are copied again (a cache miss) when asked for once
        more: none of the first and of the third onwards, one of the second.
        """
        cpu = torch.device("cpu")
        rasters = [
            RegionRaster(shapely.box(i, 0.0, i + 1.0, 1.0), cell_size=0.5)
            for i in range(region_raster.MAX_DEVICE_TABLE_SETS + 1)
        ]
        for raster in rasters[:-1]:
            _device_tables(raster, cpu)
        _device_tables(rasters[0], cpu)
        _device_tables(rasters[-1], cpu)

        misses = _device_tables.cache_info().misses
        for raster in [rasters[0], *rasters[2:]]:
            _device_tables(raster, cpu)
        self.assertEqual(_device_tables.cache_info().misses, misses)
        _device_tables(rasters[1], cpu)
        self.assertEqual(_device_tables.cache_info().misses, misses + 1)


class RegionRasterRoundingTest(unittest.TestCase):
    """Vertices on the parity segment and points within rounding of an edge."""

    def test_segment_through_a_vertex_counts_one_crossing(self) -> None:
        """Test that a parity segment through a ring vertex counts the ring once.

        Input: two polygons with a vertex inside a 0.5 m cell, at (1.1, 1.1) and at
        (2.3, 2.2), and points on the line from that cell's centre through the vertex, on
        both sides of the vertex, so the segment from some of them to the centre runs
        exactly through it.
        Expected: the two edges at the vertex agree on its side, so a segment through the
        vertex, where the ring passes through, counts one crossing, and every answer equals
        shapely.contains. Two edges that disagree on the vertex's side count zero or two
        crossings and put inside points outside.
        Check: the masks, which include both inside and outside points.
        """
        cases = (
            (Polygon([(0, 0), (2, 0), (1.1, 1.1), (0, 2)]), (1.1, 1.1), (1.25, 1.25)),
            (Polygon([(0, 0), (4, 0), (4, 4), (2.3, 2.2), (0, 4)]), (2.3, 2.2), (2.25, 2.25)),
        )
        steps = np.array([0.3, 0.9, 1.1, 1.5, 2.0, 2.5, 3.0])
        for region, vertex, centre in cases:
            with self.subTest(vertex=vertex):
                raster = RegionRaster(region, cell_size=0.5)
                points = np.array(centre) + steps[:, None] * (np.array(vertex) - centre)
                expected = shapely.contains_xy(region, points[:, 0], points[:, 1])

                np.testing.assert_array_equal(raster.contains(points), expected)
                self.assertTrue(expected.any())

    def test_point_on_an_inclined_edge_is_decided_exactly(self) -> None:
        """Test that a point on an inclined edge is decided exactly despite rounding.

        Input: the quadrilateral (14, 4), (9.5, 17), (10.5, 20), (20, 17.5) with 1 m cells
        and the point (14.774359357439533, 5.7423085542389485), which lies exactly on the
        edge from (14, 4) to (20, 17.5), while its float orientation determinant is not 0.
        Expected: the determinant is within its error bound, so the point goes to shapely,
        which puts it outside. Trusting the determinant's sign puts it inside.
        Check: the mask equals shapely.contains, which is False.
        """
        region = Polygon([(14, 4), (9.5, 17), (10.5, 20), (20, 17.5)])
        point = np.array([[14.774359357439533, 5.7423085542389485]])

        mask = RegionRaster(region, cell_size=1.0).contains(point)

        np.testing.assert_array_equal(mask, shapely.contains_xy(region, point[:, 0], point[:, 1]))
        self.assertFalse(mask[0])

    def test_cell_centres_within_rounding_of_an_edge_are_exact(self) -> None:
        """Test that cells whose centre lies on an inclined edge up to rounding are exact.

        Input: the clockwise triangle (0.1, 10.3), (10.3, 10.3), (0.1, 0.1) with 0.5 m
        cells, whose edge y = x runs exactly through 20 cell centres, 9 of which get a
        computed distance above 0 from rounding, and a 0.1 m grid over the triangle.
        Expected: all 20 cells give their points to shapely, so every answer equals
        shapely.contains. A cell whose centre counts as clear of the edge uses it as the
        parity reference and gets points on one side of the edge wrong.
        Check: at least 20 exact cells and the mask.
        """
        region = Polygon([(0.1, 10.3), (10.3, 10.3), (0.1, 0.1)])
        raster = RegionRaster(region, cell_size=0.5)
        steps = np.arange(-0.5, 11.0, 0.1)
        points = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)

        self.assertGreaterEqual(int(raster.exact.sum()), 20)
        np.testing.assert_array_equal(
            raster.contains(points), shapely.contains_xy(region, points[:, 0], points[:, 1])
        )


class RegionRasterGridEdgeTest(unittest.TestCase):
    """Edges in the first and last cells of the raster."""

    def _assert_equals_shapely(self, region, raster: RegionRaster, points: np.ndarray) -> None:
        expected = shapely.contains_xy(region, points[:, 0], points[:, 1])
        np.testing.assert_array_equal(raster.contains(points), expected)
        np.testing.assert_array_equal(_torch_lookup(raster, points), expected)

    def test_edge_in_the_last_cell_builds_and_equals_shapely(self) -> None:
        """Test that a region whose far edge lies in the raster's last cell builds and is exact.

        Input: 14 x 3 m and 3 x 14 m boxes at the origin with 1 m cells. The raster starts one
        cell before the region and is a whole number of 16-cell tiles wide, so the far side at
        14 m falls in the last column (or row), whose right-hand neighbour lies past the grid.
        Expected: the raster builds, and its answers equal shapely.contains.
        Check: a 0.1 m grid of points over the boxes and their surroundings, NumPy and tensor.
        """
        steps = np.arange(-2.0, 17.0, 0.1)
        points = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2)
        for width, height in ((14.0, 3.0), (3.0, 14.0)):
            with self.subTest(width=width, height=height):
                region = shapely.box(0.0, 0.0, width, height)
                raster = RegionRaster(region, cell_size=1.0)
                self._assert_equals_shapely(region, raster, points)

    def test_edge_in_the_first_cell_equals_shapely(self) -> None:
        """Test that a region whose near edge rounds into the raster's first cell is exact.

        Input: a hexagon around (300 km, 300 km) with 0.1 m cells. The raster starts one cell
        left of the region, but at this magnitude ``min_x - 0.1`` rounds, so the leftmost
        vertex lands in the first column and its left-hand neighbour lies before the grid.
        Expected: answers equal shapely.contains, also in the far right column of tiles that
        a neighbour before the grid would index from the end.
        Check: a 5 cm grid of points along the right side of the hexagon, NumPy and tensor.
        """
        region = Polygon(
            [
                (299975.230, 299983.076),
                (300002.271, 299970.086),
                (300027.042, 299987.010),
                (300024.770, 300016.924),
                (299997.729, 300029.914),
                (299972.958, 300012.990),
            ]
        )
        raster = RegionRaster(region, cell_size=0.1)
        min_x, min_y, max_x, max_y = region.bounds
        xs = np.arange(max_x - 3.0, max_x + 0.5, 0.05)
        ys = np.arange(min_y - 0.5, max_y + 0.5, 0.05)
        points = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        self._assert_equals_shapely(region, raster, points)


class LaneletMapRasterContainsTest(unittest.TestCase):
    """LaneletMap.contains keeps its margin semantics with the raster lookup."""

    def setUp(self) -> None:
        # Road y in [-10, 0] with a notch, walkway y in [0, 3], adjacent along y = 0.
        self.lanelet_map = LaneletMap(
            {
                "road": [
                    Polygon([(0, -10), (50, -10), (50, 0), (30, 0), (25, -4), (20, 0), (0, 0)])
                ],
                "walkway": [Polygon([(0, 0), (50, 0), (50, 3), (0, 3)])],
            }
        )
        rng = np.random.default_rng(3)
        self.xy = rng.uniform((-3, -13), (53, 6), size=(30000, 2))

    def _shapely_reference(self, tokens: tuple[str, ...], margin: float) -> np.ndarray:
        """The membership LaneletMap.contains defines, straight from the geometries."""
        x, y = self.xy[:, 0], self.xy[:, 1]
        region = self.lanelet_map.region_union(tokens)
        mask = shapely.contains_xy(region, x, y)
        if margin > 0:
            expanded = shapely.contains_xy(self.lanelet_map._expanded_region(tokens, margin), x, y)
            on_map = shapely.contains_xy(self.lanelet_map._full_surface(), x, y)
            return mask | (expanded & ~on_map)
        if margin < 0:
            return mask & shapely.contains_xy(self.lanelet_map._eroded_full_surface(-margin), x, y)
        return mask

    def test_contains_equals_the_shapely_definition(self) -> None:
        """Test that LaneletMap.contains equals its shapely definition for every margin sign.

        Input: a road with a notch and a walkway sharing the edge y = 0, 30,000 random points
        around them, the tokens road, walkway and both, and margins 0, -0.2, -1 and 0.5 m.
        Expected: the mask equals ``_shapely_reference``: the region alone at margin 0, the
        region inside the map surface eroded by the margin when it is negative, and the region
        plus its expansion beyond the map surface when it is positive.
        Check: every token set and margin, NumPy input.
        """
        for tokens in (("road",), ("walkway",), ("road", "walkway")):
            for margin in (0.0, -0.2, -1.0, 0.5):
                with self.subTest(tokens=tokens, margin=margin):
                    np.testing.assert_array_equal(
                        self.lanelet_map.contains(tokens, self.xy, margin),
                        self._shapely_reference(tokens, margin),
                    )

    def test_contains_answers_tensors_on_their_device(self) -> None:
        """Test that LaneletMap.contains answers a tensor with a tensor on the same device.

        Input: the road token with margins 0, -0.2 and 0.5 m, and the points as float64 tensors
        on the CPU and, when available, on CUDA.
        Expected: a torch.Tensor on the input's device, equal to the shapely definition.
        Check: the mask's type, device and values.
        """
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for margin in (0.0, -0.2, 0.5):
                with self.subTest(device=device, margin=margin):
                    mask = self.lanelet_map.contains(
                        ("road",), torch.from_numpy(self.xy).to(device), margin
                    )
                    self.assertIsInstance(mask, torch.Tensor)
                    self.assertEqual(mask.device.type, device)
                    np.testing.assert_array_equal(
                        mask.cpu().numpy(), self._shapely_reference(("road",), margin)
                    )

    def test_region_absent_from_the_map_is_empty(self) -> None:
        """Test that a region type the map has no polygon for contains no point.

        Input: the crosswalk token, absent from this map, with a -0.2 m margin.
        Expected: every point is outside.
        Check: the mask has no True value.
        """
        self.assertFalse(self.lanelet_map.contains(("crosswalk",), self.xy, -0.2).any())


if __name__ == "__main__":
    unittest.main()
