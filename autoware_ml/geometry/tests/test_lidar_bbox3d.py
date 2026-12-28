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

"""Tests for the lidar 3D boxes."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.geometry.utils import points_in_rotated_box
from autoware_ml.types.geometry import Box3DCenterCoordinateType, Box3DFieldIndex


def boxes(params: list[list[float]]) -> LidarBBoxes3D:
    """
    Lidar boxes from (x, y, z, length, width, height, yaw) rows, every other field zero.

    Args:
      params: One row per box.

    Returns:
      LidarBBoxes3D: The boxes, labelled as cars.
    """
    count = len(params)
    bbox_params = torch.zeros((count, len(Box3DFieldIndex)), dtype=torch.float32)
    bbox_params[:, : Box3DFieldIndex.YAW + 1] = torch.tensor(params, dtype=torch.float32).reshape(
        -1, Box3DFieldIndex.YAW + 1
    )
    return LidarBBoxes3D(
        bbox_params=bbox_params,
        bbox_labels=torch.zeros(count, dtype=torch.int32),
        bbox_label_names=["car"] * count,
        bbox_num_lidar_points=torch.zeros(count, dtype=torch.int32),
        bbox_instance_ids=torch.arange(count),
        bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
    )


class TestComputePointsInBBoxes(unittest.TestCase):
    """The point membership test of the lidar boxes."""

    def test_follows_the_box_frame(self) -> None:
        # A box of length 4 along its heading, rotated by 90 degrees, so its length lies along y
        box = boxes([[0.0, 0.0, 0.0, 4.0, 1.0, 2.0, math.pi / 2]])
        points = torch.tensor(
            [
                [0.0, 1.9, 0.0],  # along the rotated length, inside
                [1.9, 0.0, 0.0],  # along the rotated width, outside
                [0.0, 0.0, 0.9],  # below the roof, inside
                [0.0, 0.0, 1.1],  # above the roof, outside
                [0.4, 1.9, -0.9],  # near a corner, inside
                [0.6, 0.0, 0.0],  # past the half width, outside
            ]
        )

        mask = box.compute_points_in_bboxes(points)

        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.tolist(), [[True, False, True, False, True, False]])

    def test_counts_the_box_surface_as_inside(self) -> None:
        box = boxes([[1.0, -2.0, 0.5, 2.0, 1.0, 1.0, 0.0]])
        points = torch.tensor(
            [[2.0, -2.0, 0.5], [1.0, -1.5, 0.5], [1.0, -2.0, 1.0], [2.0, -1.5, 1.0]]
        )

        self.assertTrue(box.compute_points_in_bboxes(points).all())

    def test_matches_the_per_box_reference_on_a_random_cloud(self) -> None:
        generator = torch.Generator().manual_seed(0)
        num_boxes, num_points = 40, 20_000
        params = torch.zeros((num_boxes, 7))
        params[:, :2] = torch.randn((num_boxes, 2), generator=generator) * 20
        params[:, 2] = torch.randn(num_boxes, generator=generator)
        params[:, 3:6] = torch.rand((num_boxes, 3), generator=generator) * 6 + 0.5
        params[:, 6] = (torch.rand(num_boxes, generator=generator) - 0.5) * 2 * math.pi
        points = torch.randn((num_points, 3), generator=generator) * torch.tensor([20.0, 20.0, 1.5])

        mask = boxes(params.tolist()).compute_points_in_bboxes(points)

        # The float32 test and the float64 reference may disagree on a point within rounding
        # distance of a face: the reference is taken on the boxes grown and shrunk by the
        # tolerance, and the points on which those two differ are left out.
        tolerance = 1e-4
        grown, shrunk = params.numpy().copy(), params.numpy().copy()
        grown[:, 3:6] += 2 * tolerance
        shrunk[:, 3:6] -= 2 * tolerance
        outer = np.stack([points_in_rotated_box(points.numpy(), row) for row in grown])
        inner = np.stack([points_in_rotated_box(points.numpy(), row) for row in shrunk])
        decided = outer == inner
        self.assertEqual(mask.shape, (num_boxes, num_points))
        self.assertGreater(int(mask.sum()), 0)
        np.testing.assert_array_equal(mask.numpy()[decided], inner[decided])

    def test_is_empty_without_boxes_or_points(self) -> None:
        points = torch.zeros((3, 3))

        without_boxes = boxes([]).compute_points_in_bboxes(points)
        without_points = boxes([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]).compute_points_in_bboxes(
            points[:0]
        )

        self.assertEqual((without_boxes.shape, without_boxes.dtype), ((0, 3), torch.bool))
        self.assertEqual((without_points.shape, without_points.dtype), ((1, 0), torch.bool))

    def test_counts_as_many_points_as_the_mask_marks(self) -> None:
        """
        Input: 20 random rotated boxes and 5000 random points around them.
        Expected: int32 counts equal to the row sums of the dense inside mask, not all zero.
        """
        generator = torch.Generator().manual_seed(1)
        params = torch.zeros((20, 7))
        params[:, :2] = torch.randn((20, 2), generator=generator) * 10
        params[:, 3:6] = torch.rand((20, 3), generator=generator) * 6 + 0.5
        params[:, 6] = (torch.rand(20, generator=generator) - 0.5) * 2 * math.pi
        points = torch.randn((5_000, 3), generator=generator) * torch.tensor([10.0, 10.0, 1.5])
        box = boxes(params.tolist())

        counts = box.count_points_in_bboxes(points)

        self.assertEqual(counts.dtype, torch.int32)
        self.assertEqual(counts.tolist(), box.compute_points_in_bboxes(points).sum(dim=1).tolist())
        self.assertGreater(int(counts.sum()), 0)


class TestBoxIdentity(unittest.TestCase):
    """The object identity every box carries."""

    def test_moves_with_the_boxes(self) -> None:
        """
        Input: one box moved to another device.
        Expected: its identity moves with its parameters, labels and point counts.
        """
        box = boxes([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])

        box.to(torch.device("meta"))

        tensors = (box.bbox_params, box.bbox_labels, box.bbox_num_lidar_points)
        self.assertEqual({t.device.type for t in (*tensors, box.bbox_instance_ids)}, {"meta"})

    def test_tells_boxes_of_other_objects_apart(self) -> None:
        """
        Input: two boxes of equal geometry, the second of another object.
        Expected: boxes compare equal only when their identities match too.
        """
        first = boxes([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])
        second = boxes([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])
        second.bbox_instance_ids.add_(7)

        self.assertEqual(first, boxes([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]))
        self.assertNotEqual(first, second)

    def test_rejects_identities_of_another_box_count(self) -> None:
        """
        Input: two boxes with three identities.
        Expected: ValueError naming bbox_instance_ids.
        """
        with self.assertRaisesRegex(ValueError, r"bbox_instance_ids must have shape \(2,\)"):
            LidarBBoxes3D(
                bbox_params=torch.zeros((2, len(Box3DFieldIndex)), dtype=torch.float32),
                bbox_labels=torch.zeros(2, dtype=torch.int32),
                bbox_label_names=["car"] * 2,
                bbox_num_lidar_points=torch.zeros(2, dtype=torch.int32),
                bbox_instance_ids=torch.arange(3),
                bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
            )


class TestValidPhysicalMasks(unittest.TestCase):
    """The physical shape rule of the lidar boxes."""

    # Center (1, 2, 3), size (4, 1.5, 1.7) and yaw 0.1.
    SANE_BOX = [1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1]

    def test_empty_boxes_give_an_empty_mask(self) -> None:
        """
        Input: no boxes.
        Expected: an empty boolean mask.
        """
        mask = boxes([]).valid_physical_masks

        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.shape, (0,))

    def test_keeps_a_box_with_a_finite_center_and_yaw_and_positive_sizes(self) -> None:
        """
        Input: one box with finite center and yaw and positive sizes.
        Expected: the box is physical.
        """
        self.assertEqual(boxes([self.SANE_BOX]).valid_physical_masks.tolist(), [True])

    def test_drops_a_box_with_a_non_finite_center_size_or_yaw(self) -> None:
        """
        Input: one box per field of the center, the size and the yaw, each holding a NaN or an
        infinite value.
        Expected: every such box is not physical.
        """
        for field in range(Box3DFieldIndex.YAW + 1):
            for value in (float("nan"), float("inf")):
                with self.subTest(field=field, value=value):
                    row = list(self.SANE_BOX)
                    row[field] = value

                    self.assertEqual(boxes([row]).valid_physical_masks.tolist(), [False])

    def test_drops_a_box_with_a_zero_or_negative_size(self) -> None:
        """
        Input: one box per size field, each holding a zero or a negative value.
        Expected: every such box is not physical.
        """
        for field in range(Box3DFieldIndex.LENGTH, Box3DFieldIndex.HEIGHT + 1):
            for value in (0.0, -1.0):
                with self.subTest(field=field, value=value):
                    row = list(self.SANE_BOX)
                    row[field] = value

                    self.assertEqual(boxes([row]).valid_physical_masks.tolist(), [False])

    def test_ignores_the_velocity(self) -> None:
        """
        Input: one box with a NaN velocity along x and an infinite velocity along z.
        Expected: the box is physical, the velocity is judged by the speed bound of the filter.
        """
        box = boxes([self.SANE_BOX])
        box.bbox_params[0, Box3DFieldIndex.VELOCITY_X] = float("nan")
        box.bbox_params[0, Box3DFieldIndex.VELOCITY_Z] = float("inf")

        self.assertEqual(box.valid_physical_masks.tolist(), [True])

    def test_marks_every_box_in_its_own_row(self) -> None:
        """
        Input: four boxes, a physical one, one with a zero length, a physical one and one with a
        NaN yaw in the last row.
        Expected: the mask is [True, False, True, False].
        """
        zero_length = list(self.SANE_BOX)
        zero_length[Box3DFieldIndex.LENGTH] = 0.0
        nan_yaw = list(self.SANE_BOX)
        nan_yaw[Box3DFieldIndex.YAW] = float("nan")

        mask = boxes([self.SANE_BOX, zero_length, self.SANE_BOX, nan_yaw]).valid_physical_masks

        self.assertEqual(mask.tolist(), [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
