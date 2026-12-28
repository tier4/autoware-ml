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

"""Unit tests for the BasePoints container."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.types.geometry import PointFeatureName

XYZI = [PointFeatureName.X, PointFeatureName.Y, PointFeatureName.Z, PointFeatureName.INTENSITY]
XYZIT = XYZI + [PointFeatureName.TIMESTAMP_DIFFERENCE]


class TestTimestampDifferenceDim(unittest.TestCase):
    """The timestamp difference dimension through construction, mutation and concatenation."""

    def test_defaults_to_absent(self) -> None:
        points = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)

        self.assertEqual(points.timestamp_difference_dim, -1)

    def test_accepts_matching_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)

        self.assertEqual(points.timestamp_difference_dim, 4)

    def test_rejects_out_of_range_or_mismatched_dimension(self) -> None:
        with self.assertRaisesRegex(ValueError, "within"):
            LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=5)
        with self.assertRaisesRegex(ValueError, "points at feature"):
            LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=3)

    def test_add_timestamp_difference_sets_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)

        points.add_timestamp_difference(0.5)

        self.assertEqual(points.timestamp_difference_dim, 4)
        torch.testing.assert_close(points.points[:, 4], torch.full((2,), 0.5))

    def test_concat_keeps_dimension(self) -> None:
        first = LiDARPoints(torch.zeros((2, 4)), XYZI, timestamp=1.0)
        second = LiDARPoints(torch.ones((3, 4)), XYZI, timestamp=0.9)
        first.add_timestamp_difference(0.0)
        second.add_timestamp_difference(0.1)

        merged = LiDARPoints.concat([first, second])

        self.assertEqual(merged.shape, (5, 5))
        self.assertEqual(merged.timestamp_difference_dim, 4)
        self.assertEqual(merged.timestamp, 1.0)
        torch.testing.assert_close(merged.points[:, 4], torch.tensor([0.0, 0.0, 0.1, 0.1, 0.1]))

    def test_concat_without_dimension_stays_absent(self) -> None:
        merged = LiDARPoints.concat(
            [
                LiDARPoints(torch.zeros((2, 4)), XYZI, 1.0),
                LiDARPoints(torch.ones((1, 4)), XYZI, 1.0),
            ]
        )

        self.assertEqual(merged.timestamp_difference_dim, -1)

    def test_concat_rejects_mismatched_dimension(self) -> None:
        first = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)
        second = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0)

        with self.assertRaisesRegex(ValueError, "timestamp_difference_dim"):
            LiDARPoints.concat([first, second])

    def test_copies_keep_dimension(self) -> None:
        points = LiDARPoints(torch.zeros((2, 5)), XYZIT, timestamp=1.0, timestamp_difference_dim=4)

        self.assertEqual(points.deep_copy().timestamp_difference_dim, 4)
        self.assertEqual(points.shallow_copy().timestamp_difference_dim, 4)
        self.assertEqual(points.detach().timestamp_difference_dim, 4)


class TestApplyInverseRigidTransform(unittest.TestCase):
    """The points are moved to the frame a rigid transformation starts from."""

    def test_moves_the_points_to_the_frame_the_transformation_starts_from(self) -> None:
        """
        Input: one point at (2, 10, -1) with an intensity, in a frame reached from a source
        frame by a quarter turn about z, (x, y, z) to (-y, x, z), and then a shift of 3 m
        along x, which the turn does not commute with.
        Expected: the point is given in the source frame, at (10, 1, -1), where the
        transformation takes it back to (2, 10, -1). Its intensity is untouched.
        """
        source_to_points = torch.eye(4)
        source_to_points[:3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        source_to_points[0, 3] = 3.0
        points = LiDARPoints(torch.tensor([[2.0, 10.0, -1.0, 0.5]]), XYZI, timestamp=1.0)

        points.apply_inverse_rigid_transform(source_to_points)

        torch.testing.assert_close(points.points, torch.tensor([[10.0, 1.0, -1.0, 0.5]]))

    def test_an_empty_cloud_passes_through(self) -> None:
        """
        Input: a cloud without points and a transformation with a turn and a shift.
        Expected: the cloud stays empty with its four features, shape (0, 4).
        """
        source_to_points = torch.eye(4)
        source_to_points[:3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        source_to_points[0, 3] = 3.0
        points = LiDARPoints(torch.zeros((0, 4)), XYZI, timestamp=1.0)

        points.apply_inverse_rigid_transform(source_to_points)

        self.assertEqual(points.points.shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
