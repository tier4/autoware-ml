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

import numpy as np
import shapely

from autoware_ml.metrics.base import IDENTITY, IdentityFilter, MetricSuite
from autoware_ml.metrics.detection3d.geometry import bev_corners_batch
from autoware_ml.metrics.filters import (
    CollisionFilter,
    CorridorFilter,
    RegionFilter,
    _overlap_forward_strip,
)
from autoware_ml.metrics.tests.conftest import EGO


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


class TestCorridorBoxes(unittest.TestCase):
    """Unit tests for the corridor's box test, which runs without a geometry library."""

    def test_boxes_equal_the_shapely_definition(self) -> None:
        """Test that the corridor keeps exactly the boxes shapely finds overlapping the strip.

        Input: 20,000 boxes with centers from 12 m behind to 30 m ahead of ego and up to 10 m
            aside, 0.2 to 12 m long, 0.2 to 3 m wide, at any yaw, and corridors 0.4, 3 and
            3.2 m wide.
        Expected: a box is kept exactly when ``shapely.intersects`` holds between its footprint
            and the strip, cut off at the farthest corner of the batch.
        Check: the masks are equal for every width, and each keeps some boxes and drops others.
        """
        generator = np.random.default_rng(0)
        count = 20000
        boxes = np.zeros((count, 7))
        boxes[:, 0] = generator.uniform(-12.0, 30.0, count)
        boxes[:, 1] = generator.uniform(-10.0, 10.0, count)
        boxes[:, 3] = generator.uniform(0.2, 12.0, count)
        boxes[:, 4] = generator.uniform(0.2, 3.0, count)
        boxes[:, 6] = generator.uniform(-np.pi, np.pi, count)
        corners = bev_corners_batch(boxes)
        footprints = shapely.polygons(corners)
        far = float(corners[:, :, 0].max())
        for width in (0.4, 3.0, 3.2):
            with self.subTest(width=width):
                strip = shapely.box(0.0, -width / 2.0, far, width / 2.0)
                expected = shapely.intersects(strip, footprints)

                kept = CorridorFilter(width_m=width).keep_boxes(boxes, None)

                self.assertEqual(kept.dtype, np.bool_)
                np.testing.assert_array_equal(kept, expected)
                self.assertTrue(0 < int(kept.sum()) < count)

    def test_box_touching_the_strip_is_kept_whatever_else_is_in_the_batch(self) -> None:
        """Test that a box that only touches the strip is kept, alone or among other boxes.

        Input: a 3 m corridor; a box whose side lies on the strip's edge y = 1.5, the same box
            one float step further aside, a box whose front lies on x = 0, the same box one
            float step further back, and a box 30 m ahead; then the two boxes on x = 0 alone.
        Expected: touching counts and a float step beyond does not, and the answer for a box
            does not depend on the other boxes of the batch.
        Check: the mask of the five boxes, and the mask of the two boxes behind ego alone.
        """
        beside = np.nextafter(2.5, np.inf)
        behind = np.nextafter(-2.0, -np.inf)
        boxes = np.array(
            [
                # [cx, cy, cz, dx, dy, dz, yaw]
                [10.0, 2.5, 0.0, 4.0, 2.0, 1.5, 0.0],
                [10.0, beside, 0.0, 4.0, 2.0, 1.5, 0.0],
                [-2.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [behind, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [30.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
            ]
        )
        corridor = CorridorFilter(width_m=3.0)

        self.assertEqual(
            corridor.keep_boxes(boxes, None).tolist(), [True, False, True, False, True]
        )
        self.assertEqual(corridor.keep_boxes(boxes[2:4], None).tolist(), [True, False])

    def test_side_through_the_strip_corner_is_decided_exactly(self) -> None:
        """Test that a side passing within rounding of the strip's corner is decided exactly.

        Input: half width 1.5 m and two footprints that reach the strip only where one side
            passes its corner (0, 1.5). As float64 values, the side from (-0.1, 1.3) to
            (1.2, 3.9) misses the corner by 6.7e-17 and the side from (-0.1, 0.9) to
            (0.4, 3.9) passes exactly through it. Evaluated in floats, the determinant that
            decides the side has the wrong sign for both.
        Expected: the exact answer, which the rational re-evaluation gives: the first footprint
            misses the strip and the second touches it.
        Check: the mask is False, True.
        """
        corners = np.array(
            [
                [[-0.1, 1.3], [1.2, 3.9], [-1.4, 5.2], [-2.7, 2.6]],
                [[-0.1, 0.9], [0.4, 3.9], [-2.6, 4.4], [-3.1, 1.4]],
            ]
        )

        self.assertEqual(_overlap_forward_strip(corners, 1.5).tolist(), [False, True])

    def test_box_with_a_corner_that_is_not_finite_is_dropped(self) -> None:
        """Test that a box with a NaN or infinite corner is dropped and the others are unaffected.

        Input: a 3 m corridor and four boxes on the centerline ahead of ego, the second with a
            NaN center and the third with an infinite length.
        Expected: a footprint that is not finite overlaps nothing, and no error is raised.
        Check: the mask is True, False, False, True.
        """
        boxes = np.array(
            [
                [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [np.nan, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
                [10.0, 0.0, 0.0, np.inf, 2.0, 1.5, 0.3],
                [20.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],
            ]
        )

        self.assertEqual(
            CorridorFilter(width_m=3.0).keep_boxes(boxes, None).tolist(),
            [True, False, False, True],
        )


if __name__ == "__main__":
    unittest.main()
