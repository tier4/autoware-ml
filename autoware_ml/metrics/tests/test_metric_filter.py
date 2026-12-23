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

"""Unit tests for the filter interface over points and boxes."""

import unittest
from unittest import mock

from jaxtyping import Bool, Float
import numpy as np
from shapely.geometry import Polygon
import torch
from torch import Tensor

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics import filters as filters_module
from autoware_ml.metrics.base import IDENTITY, IdentityFilter, MetricSuite
from autoware_ml.metrics.filters import CollisionFilter, CorridorFilter, RegionFilter
from autoware_ml.metrics.geometry.lanelet import LaneletMap
from autoware_ml.metrics.geometry.region_raster import RegionRaster, _device_tables
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tests.conftest import EGO
from autoware_ml.metrics.tests.eval_output_fixtures import (
    RawPointsReader,
    frame_meta,
    segmentation_eval_output,
    segmentation_frame,
)


class RecordingFilter(IdentityFilter):
    """A filter that keeps everything and remembers the points it was handed."""

    name = "recording"

    def __init__(self) -> None:
        """Start with nothing seen."""
        self.seen: list = []

    def keep_points(
        self,
        points: Float[np.ndarray, "num_points 3"] | Float[Tensor, "num_points 3"],
        frame_meta: FrameMetaSample | None,
    ) -> Bool[np.ndarray, " num_points"] | Bool[Tensor, " num_points"]:
        """Remember the points, then keep them all."""
        self.seen.append(points)
        return super().keep_points(points, frame_meta)


class ArrayOnlyFilter(IdentityFilter):
    """A filter written for NumPy points, as out-of-tree filters are, keeping x > 50 m."""

    name = "array_only"
    accepts_tensors = False

    def __init__(self) -> None:
        """Start with nothing seen."""
        self.seen: list = []

    def keep_points(
        self, points: Float[np.ndarray, "num_points 3"], frame_meta: FrameMetaSample | None
    ) -> Bool[np.ndarray, " num_points"]:
        """Remember the points, then keep those beyond 50 m ahead."""
        self.seen.append(points)
        return np.asarray(points, dtype=np.float64)[:, 0] > 50.0


class UnavailableFilter(IdentityFilter):
    """A filter that covers no frame, as a region filter in a scene without a map."""

    name = "unavailable"

    def available(self, frame_meta: FrameMetaSample | None) -> bool:
        """No frame is covered."""
        return False


class ForgetfulFilter(IdentityFilter):
    """A filter that declares the frame metadata and never calls require_frame_meta."""

    name = "forgetful"
    needs_frame_meta = True


class TestMetricFilterInterface(unittest.TestCase):
    """Unit tests for keep_points, keep_boxes and the frame metadata requirement."""

    def setUp(self) -> None:
        """Set up two points and two boxes shared by the tests."""
        self.points = np.array([[10.0, 0.0, 0.0], [10.0, 5.0, 0.0]])
        self.boxes = np.array(
            [
                [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [10.0, 5.0, 0.0, 4.0, 2.0, 1.5, 0.0],
            ]
        )

    def test_identity_filter_keeps_every_point_and_box(self) -> None:
        """
        Input: two points and two boxes, no frame metadata.
        Expected: the identity filter keeps every element and needs no metadata.
        Check: both masks are all true and needs_frame_meta is false.
        """
        self.assertFalse(IDENTITY.needs_frame_meta)
        self.assertEqual(IDENTITY.keep_points(self.points, None).tolist(), [True, True])
        self.assertEqual(IDENTITY.keep_boxes(self.boxes, None).tolist(), [True, True])
        self.assertTrue(IDENTITY.available(None))

    def test_corridor_filter_works_without_frame_metadata(self) -> None:
        """
        Input: a 3 m corridor, one point and one box on the centerline, one of each 5 m aside.
        Expected: the strip lives in the ego frame, so no frame metadata is read.
        Check: only the centerline point and box are kept with frame_meta None.
        """
        corridor_filter = CorridorFilter(width_m=3.0)

        self.assertFalse(corridor_filter.needs_frame_meta)
        self.assertEqual(corridor_filter.keep_points(self.points, None).tolist(), [True, False])
        self.assertEqual(corridor_filter.keep_boxes(self.boxes, None).tolist(), [True, False])
        self.assertTrue(corridor_filter.available(None))

    def test_corridor_keeps_a_box_touching_x0_whatever_else_is_in_the_batch(self) -> None:
        """
        Test that a box ending exactly at x = 0 is kept alone and in any batch.

        Input: a 3 m corridor and a box spanning x in [-4, 0] on the centerline, alone, next to
            a box 30 m ahead and next to a box 10 m behind.
        Expected: touching counts, as it does for points at x = 0, and the answer for one box
            does not depend on the other boxes of the frame.
        Check: the touching box is kept in all three batches; the box ahead is kept and the
            box behind is dropped.
        """
        corridor_filter = CorridorFilter(width_m=3.0)
        touching = [-2.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
        ahead = [30.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
        behind = [-10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]

        self.assertEqual(corridor_filter.keep_boxes(np.array([touching]), None).tolist(), [True])
        self.assertEqual(
            corridor_filter.keep_boxes(np.array([touching, ahead]), None).tolist(), [True, True]
        )
        self.assertEqual(
            corridor_filter.keep_boxes(np.array([touching, behind]), None).tolist(), [True, False]
        )

    def test_corridor_drops_a_box_just_behind_x0(self) -> None:
        """
        Test that a box ending a little behind x = 0 is dropped even with no box ahead.

        Input: a 3 m corridor and a box spanning x in [-4.001, -0.001] on the centerline, alone
            and next to a box 30 m ahead.
        Expected: the shortest strip still starts at x = 0, so a box that does not reach it
            stays outside.
        Check: the box is dropped in both batches.
        """
        corridor_filter = CorridorFilter(width_m=3.0)
        short_of_ego = [-2.001, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
        ahead = [30.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]

        self.assertEqual(
            corridor_filter.keep_boxes(np.array([short_of_ego]), None).tolist(), [False]
        )
        self.assertEqual(
            corridor_filter.keep_boxes(np.array([short_of_ego, ahead]), None).tolist(),
            [False, True],
        )

    def test_map_backed_filters_raise_without_frame_metadata(self) -> None:
        """
        Input: a region filter and a collision filter, a frame without metadata.
        Expected: both read the ego pose and the map path, so a missing metadata fails loud.
        Check: keep_points, keep_boxes and available raise a ValueError naming the filter.
        """
        for map_filter in (RegionFilter(["road"]), CollisionFilter(vehicle=EGO)):
            with self.subTest(filter=map_filter.name):
                self.assertTrue(map_filter.needs_frame_meta)
                with self.assertRaisesRegex(ValueError, map_filter.name):
                    map_filter.keep_points(self.points, None)
                with self.assertRaisesRegex(ValueError, map_filter.name):
                    map_filter.keep_boxes(self.boxes, None)
                with self.assertRaisesRegex(ValueError, map_filter.name):
                    map_filter.available(None)

    def test_suite_raises_for_filter_that_skips_the_metadata_check(self) -> None:
        """
        Input: a filter with needs_frame_meta set whose available never reads the metadata.
        Expected: the suite checks the metadata itself before asking the filter.
        Check: a frame without metadata raises a ValueError naming the filter,
            while a filter that needs none is reported available.
        """
        forgetful_filter = ForgetfulFilter()

        self.assertTrue(forgetful_filter.available(None))
        with self.assertRaisesRegex(ValueError, "forgetful"):
            MetricSuite._filter_available(forgetful_filter, None)
        self.assertTrue(MetricSuite._filter_available(IDENTITY, None))

    def test_empty_inputs_still_raise_without_frame_metadata(self) -> None:
        """
        Input: no points and no boxes, a region filter and a collision filter, a frame without metadata.
        Expected: missing metadata fails loud whatever the input size.
        Check: keep_points and keep_boxes raise a ValueError naming the filter.
        """
        for map_filter in (RegionFilter(["road"]), CollisionFilter(vehicle=EGO)):
            with self.subTest(filter=map_filter.name):
                with self.assertRaisesRegex(ValueError, map_filter.name):
                    map_filter.keep_points(np.zeros((0, 3)), None)
                with self.assertRaisesRegex(ValueError, map_filter.name):
                    map_filter.keep_boxes(np.zeros((0, 7)), None)


class TestKeepPointsOnTensors(unittest.TestCase):
    """Unit tests for keep_points given the points as a tensor."""

    def setUp(self) -> None:
        """Set up scattered points, an ego pose far from the map origin and a road around ego."""
        generator = np.random.default_rng(0)
        self.points = np.column_stack(
            [
                generator.uniform(-20.0, 80.0, 4000),
                generator.uniform(-30.0, 30.0, 4000),
                generator.uniform(-2.0, 2.0, 4000),
            ]
        ).astype(np.float32)
        # Map coordinates of this size are where float32 would lose the millimeters.
        yaw = 0.3
        self.pose = np.eye(4)
        self.pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        self.pose[:2, 3] = [81234.5, 43210.25]
        road = np.array([[0.0, -10.0], [50.0, -10.0], [50.0, 10.0], [0.0, 10.0]])
        road_map = LaneletMap({"road": [Polygon(road @ self.pose[:2, :2].T + self.pose[:2, 3])]})
        loader = mock.patch.object(LaneletMap, "from_osm", return_value=road_map)
        loader.start()
        self.addCleanup(loader.stop)
        self.addCleanup(_device_tables.cache_clear)
        self.meta = frame_meta("road.osm", ego2global=torch.from_numpy(self.pose))
        self.filters = (
            IDENTITY,
            CorridorFilter(width_m=3.3),
            RegionFilter(["road"]),
            RegionFilter(["road"], margin=-1.0),
            RegionFilter(["road"], margin=1.0),
            CollisionFilter(vehicle=EGO),
        )

    def test_masks_a_tensor_as_it_masks_an_array(self) -> None:
        """Test that every filter masks points given as a tensor exactly as given as an array.

        Input: 4000 scattered points, once as an array and once as a tensor, every filter.
        Expected: the kind of the points decides the kind of the mask, never its values.
        Check: an array gives an array, a tensor a boolean tensor on its device, with equal
            values, and every filter but the identity keeps some points and drops others.
        """
        tensor = torch.from_numpy(self.points)
        for metric_filter in self.filters:
            with self.subTest(filter=metric_filter.name or "identity"):
                from_array = metric_filter.keep_points(self.points, self.meta)
                from_tensor = metric_filter.keep_points(tensor, self.meta)

                self.assertIsInstance(from_array, np.ndarray)
                self.assertIsInstance(from_tensor, torch.Tensor)
                self.assertEqual(from_tensor.dtype, torch.bool)
                self.assertEqual(from_tensor.device, tensor.device)
                self.assertEqual(from_tensor.tolist(), from_array.tolist())
                if metric_filter is not IDENTITY:
                    self.assertTrue(0 < int(from_array.sum()) < self.points.shape[0])

    def test_cpu_tensor_is_masked_through_numpy(self) -> None:
        """Test that every built-in filter masks a CPU tensor through its NumPy path.

        Input: the 4000 scattered points as a CPU tensor, every filter but the identity.
        Expected: the filter hands the points to its NumPy path once, where it enters the
            filter, so torch's CPU kernels run on none of the points, and the region lookup
            sees an array.
        Check: one call of the NumPy path per filter, and region lookups given only arrays.
        """
        tensor = torch.from_numpy(self.points)
        lanelet_contains = LaneletMap.contains
        lookup_kinds = []

        def recording_contains(lanelet_map, tokens, xy, margin=0.0):
            lookup_kinds.append(type(xy))
            return lanelet_contains(lanelet_map, tokens, xy, margin)

        recording = mock.patch.object(
            LaneletMap, "contains", autospec=True, side_effect=recording_contains
        )
        for metric_filter in self.filters[1:]:
            with self.subTest(filter=metric_filter.name):
                through_numpy = mock.patch.object(
                    filters_module,
                    "_keep_through_numpy",
                    wraps=filters_module._keep_through_numpy,
                )
                with through_numpy as spy, recording:
                    metric_filter.keep_points(tensor, self.meta)

                self.assertEqual(spy.call_count, 1)
        self.assertTrue(lookup_kinds)
        self.assertEqual(set(lookup_kinds), {np.ndarray})

    def test_points_a_millimetre_from_the_road_edge_fall_on_their_side(self) -> None:
        """Test that points a millimetre either side of the road edge fall on their side.

        Input: 40 base_link points, 1 mm inside and 1 mm outside each of the road's four
            sides, with the ego pose about 90 km from the map origin, as a float32 array and
            as a float32 tensor.
        Expected: the map-frame transform runs in float64 for both, which resolves the
            millimetre at that distance, so every inner point is kept and every outer one
            dropped; float32 resolves only a few millimetres there.
        Check: the region filter's masks of the array and of the tensor equal the sides.
        """
        offset = 1e-3
        along, across = np.linspace(5.0, 45.0, 5), np.linspace(-8.0, 8.0, 5)
        inner, outer = [], []
        for side in (-10.0, 10.0):
            inward = -np.sign(side) * offset
            inner += [[x, side + inward, 0.0] for x in along]
            outer += [[x, side - inward, 0.0] for x in along]
        for side, inward in ((0.0, offset), (50.0, -offset)):
            inner += [[side + inward, y, 0.0] for y in across]
            outer += [[side - inward, y, 0.0] for y in across]
        points = np.array(inner + outer, dtype=np.float32)
        expected = [True] * len(inner) + [False] * len(outer)
        region_filter = RegionFilter(["road"])

        self.assertEqual(region_filter.keep_points(points, self.meta).tolist(), expected)
        self.assertEqual(
            region_filter.keep_points(torch.from_numpy(points), self.meta).tolist(), expected
        )

    def test_corridor_edge_falls_on_the_same_side_for_a_tensor(self) -> None:
        """Test that a float32 point just beyond the corridor's edge is outside as a tensor too.

        Input: ``CorridorFilter(width_m=3.2)`` and points at y = float32(1.6) and
            -float32(1.6), 2.4e-8 m beyond the edge at 1.6 m, and at y = 1.5, as a float32
            array and as a float32 tensor.
        Expected: the lateral offset is compared in float64 for both, so the two edge points
            are outside and the inner point inside; in float32 the edge points would land on
            the edge itself and count as inside.
        Check: both masks are False, False, True.
        """
        edge = float(np.float32(1.6))
        points = np.array([[5.0, edge, 0.0], [5.0, -edge, 0.0], [5.0, 1.5, 0.0]], np.float32)
        corridor = CorridorFilter(width_m=3.2)

        self.assertEqual(corridor.keep_points(points, None).tolist(), [False, False, True])
        self.assertEqual(
            corridor.keep_points(torch.from_numpy(points), None).tolist(), [False, False, True]
        )

    def test_tensor_without_points_gives_an_empty_tensor_mask(self) -> None:
        """Test that every filter answers a tensor of no points with an empty tensor mask.

        Input: a tensor of no points, every filter.
        Expected: a frame without points is answered in kind.
        Check: every filter returns an empty boolean tensor.
        """
        for metric_filter in self.filters:
            with self.subTest(filter=metric_filter.name or "identity"):
                mask = metric_filter.keep_points(torch.zeros((0, 3)), self.meta)

                self.assertIsInstance(mask, torch.Tensor)
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(tuple(mask.shape), (0,))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_masks_a_cuda_tensor_on_its_device(self) -> None:
        """Test that every filter masks a CUDA tensor on its device, as it masks the array.

        Input: the points and the ego pose on a CUDA device, as a test run holds them, with
            the NumPy region lookup made to fail and the shared lookup recording the device of
            the points it is given.
        Expected: the region lookups run on the points' device, never through NumPy, and the
            mask stays on that device and equals the mask of the array.
        Check: every filter returns a tensor on the points' device with the array's values,
            and the region lookups saw the points only on that device.
        """
        tensor = torch.from_numpy(self.points).cuda()
        meta = frame_meta("road.osm", ego2global=torch.from_numpy(self.pose).cuda())
        from_arrays = [
            metric_filter.keep_points(self.points, self.meta).tolist()
            for metric_filter in self.filters
        ]
        lookup = RegionRaster._lookup
        lookup_devices = []

        def recording_lookup(raster, xy, tables):
            lookup_devices.append(xy.device)
            return lookup(raster, xy, tables)

        no_numpy = mock.patch.object(
            RegionRaster, "contains", side_effect=AssertionError("NumPy lookup of a CUDA tensor")
        )
        recording = mock.patch.object(
            RegionRaster, "_lookup", autospec=True, side_effect=recording_lookup
        )
        with no_numpy, recording:
            for metric_filter, from_array in zip(self.filters, from_arrays):
                with self.subTest(filter=metric_filter.name or "identity"):
                    mask = metric_filter.keep_points(tensor, meta)

                    self.assertEqual(mask.device, tensor.device)
                    self.assertEqual(mask.tolist(), from_array)
        self.assertTrue(lookup_devices)
        self.assertEqual(set(lookup_devices), {tensor.device})

    def test_segmentation_suites_hand_the_built_in_filters_a_tensor(self) -> None:
        """Test that both segmentation suites hand every built-in filter the points as a tensor.

        Input: 50 of the scattered points as a frame on the CPU, with the ego pose and road map
            of ``setUp``, the corridor, region and collision filters, each segmentation suite.
        Expected: the built-in filters accept tensors, so each gets the frame's points as the
            tensor they are and never a host array first.
        Check: the first points each filter class's ``keep_points`` received are a (50, 3)
            tensor.
        """
        coord = torch.from_numpy(self.points[:50])
        labels = torch.zeros(50, dtype=torch.long)
        suites = (Segmentation3DConfusionMatrixMetricSuite, Segmentation3DPointCloudMetricSuite)
        built_in = (CorridorFilter, RegionFilter, CollisionFilter)
        for suite_class in suites:
            with self.subTest(suite=suite_class.__name__):
                seen = {filter_class: [] for filter_class in built_in}
                patches = []
                for filter_class in built_in:
                    original = filter_class.keep_points

                    def recording(metric_filter, points, frame_meta, original=original):
                        seen[type(metric_filter)].append(points)
                        return original(metric_filter, points, frame_meta)

                    patches.append(
                        mock.patch.object(
                            filter_class, "keep_points", autospec=True, side_effect=recording
                        )
                    )
                suite = suite_class(
                    components=[
                        FrameCount(stages=["test"], filter=metric_filter)
                        for metric_filter in self.filters[1:]
                    ],
                    num_classes=2,
                    ranges=(),
                )
                for patch in patches:
                    patch.start()
                try:
                    suite.update(
                        segmentation_eval_output(
                            [
                                segmentation_frame(
                                    pred=labels,
                                    target=labels,
                                    coord=coord,
                                    scores=torch.nn.functional.one_hot(labels, 2).float(),
                                    meta=self.meta,
                                    gt_boxes=torch.zeros((0, 7)),
                                    gt_box_labels=torch.zeros(0, dtype=torch.long),
                                )
                            ]
                        )
                    )
                finally:
                    for patch in patches:
                        patch.stop()

                for filter_class, points in seen.items():
                    self.assertIsInstance(points[0], torch.Tensor, filter_class.__name__)
                    self.assertEqual(tuple(points[0].shape), (50, 3))

    def test_segmentation_suites_hand_each_filter_the_points_it_accepts(self) -> None:
        """Test that both segmentation suites hand each filter the points it accepts.

        Input: one frame of two points, at x = 10 m and 100 m, on the CPU and, when available,
            on CUDA, with three filters: a recording identity filter that accepts tensors, a
            filter written for NumPy points that keeps x > 50 m and returns an array, and a
            filter that covers no frame. The point-cloud suite also holds a metric that
            reads the raw points, so it caches the frame's masks.
        Expected: the filter that accepts tensors gets the frame's points as a tensor on
            their device and the NumPy filter a host array, the suites take the NumPy
            filter's array mask, and the uncovered filter keeps nothing.
        Check: the type and device of the points each filter saw; the confusion suite counts
            2, 1 and 0 points in the three filter buckets; the point-cloud suite stores the
            point mask on the CPU with columns all, beyond 50 m, and none.
        """
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        suites = (Segmentation3DConfusionMatrixMetricSuite, Segmentation3DPointCloudMetricSuite)
        for device in devices:
            for suite_class in suites:
                with self.subTest(device=device, suite=suite_class.__name__):
                    coord = torch.tensor([[10.0, 0.0, 0.0], [100.0, 0.0, 0.0]], device=device)
                    filters = (RecordingFilter(), ArrayOnlyFilter(), UnavailableFilter())
                    components: list = [
                        FrameCount(stages=["test"], filter=metric_filter)
                        for metric_filter in filters
                    ]
                    if suite_class is Segmentation3DPointCloudMetricSuite:
                        components.append(RawPointsReader(stages=["test"]))
                    suite = suite_class(components=components, num_classes=2, ranges=())
                    suite.update(
                        segmentation_eval_output(
                            [
                                segmentation_frame(
                                    pred=torch.tensor([0, 1], device=device),
                                    target=torch.tensor([0, 0], device=device),
                                    coord=coord,
                                    scores=torch.eye(2, device=device),
                                )
                            ]
                        )
                    )

                    recording, array_only, _ = filters
                    self.assertEqual(len(recording.seen), 1)
                    self.assertIsInstance(recording.seen[0], torch.Tensor)
                    self.assertEqual(tuple(recording.seen[0].shape), (2, 3))
                    self.assertEqual(recording.seen[0].device, coord.device)
                    self.assertEqual(len(array_only.seen), 1)
                    self.assertIsInstance(array_only.seen[0], np.ndarray)
                    self.assertEqual(array_only.seen[0].shape, (2, 3))
                    if suite_class is Segmentation3DConfusionMatrixMetricSuite:
                        kept = suite.confusion[1:4, 0].sum(dim=(1, 2)).tolist()
                        self.assertEqual(kept, [2, 1, 0])
                    else:
                        (mask,) = suite.region_masks
                        self.assertEqual(mask.device.type, "cpu")
                        self.assertEqual(mask.tolist(), [[True, False, False], [True, True, False]])


if __name__ == "__main__":
    unittest.main()
