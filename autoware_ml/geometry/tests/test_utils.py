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

"""Unit tests for the geometry helpers."""

import math
import unittest

import torch

from autoware_ml.geometry.utils import transform_points, uniform_scale


def _pose(yaw: float, translation: tuple[float, float, float]) -> torch.Tensor:
    pose = torch.eye(4, dtype=torch.float64)
    pose[:2, :2] = torch.tensor(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=torch.float64
    )
    pose[:3, 3] = torch.tensor(translation, dtype=torch.float64)
    return pose


class TestGeometryUtils(unittest.TestCase):
    def test_transform_points_matches_the_homogeneous_product(self) -> None:
        """
        Input: points of two samples and one transform per sample, broadcast over the points.
        Expected: the homogeneous matrix product of every point.
        """
        points = torch.tensor(
            [[[1.0, 2.0, 3.0], [-4.0, 0.5, 1.0]], [[100.0, -50.0, 2.0], [0.0, 0.0, 0.0]]],
            dtype=torch.float64,
        )
        poses = torch.stack([_pose(0.3, (1.0, -2.0, 0.5)), _pose(-1.2, (65000.0, 12.0, 3.0))])
        homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
        expected = torch.einsum("bij,bkj->bki", poses, homogeneous)[..., :3]

        torch.testing.assert_close(transform_points(points, poses[:, None]), expected)

    def test_uniform_scale_returns_the_scale_of_a_rotated_translated_transform(self) -> None:
        """
        Input: a rotation scaled by 2.5 along every axis, with a translation.
        Expected: the scale 2.5, the translation does not count.
        """
        matrix = _pose(0.7, (30.0, -4.0, 2.0))
        matrix[:3, :3] *= 2.5

        torch.testing.assert_close(uniform_scale(matrix), torch.tensor(2.5, dtype=torch.float64))

    def test_uniform_scale_accepts_a_flip(self) -> None:
        """
        Input: a rotation scaled by 2.0 whose x axis is flipped.
        Expected: the scale 2.0.
        """
        matrix = _pose(-0.4, (0.0, 0.0, 0.0))
        matrix[:3, :3] *= 2.0
        matrix[0, :3] *= -1.0

        torch.testing.assert_close(uniform_scale(matrix), torch.tensor(2.0, dtype=torch.float64))

    def test_uniform_scale_rejects_a_shear_or_an_anisotropic_scale(self) -> None:
        """
        Input: a shear of the y axis into the x axis, a symmetric shear whose rows all have the
            same length, and a scale of 2.0 along x only.
        Expected: a ValueError for all three.
        """
        shear = torch.eye(4, dtype=torch.float64)
        shear[0, 1] = 0.5
        # Equal row lengths, so only the off-diagonal terms of the Gram matrix reveal the shear.
        equal_rows_shear = torch.eye(4, dtype=torch.float64)
        equal_rows_shear[0, 1] = 0.5
        equal_rows_shear[1, 0] = 0.5
        equal_rows_shear[2, 2] = 1.25**0.5
        anisotropic = torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0], dtype=torch.float64))

        for matrix in (shear, equal_rows_shear, anisotropic):
            with self.subTest(matrix=matrix.tolist()):
                with self.assertRaises(ValueError):
                    uniform_scale(matrix)

    def test_uniform_scale_rejects_a_non_homogeneous_or_degenerate_matrix(self) -> None:
        """
        Input: a bottom row with 2.0 in its last entry, a bottom row with a non-zero first
            entry, a zero linear part and a NaN entry.
        Expected: a ValueError for each of them.
        """
        bottom = torch.eye(4, dtype=torch.float64)
        bottom[3, 3] = 2.0
        projective = torch.eye(4, dtype=torch.float64)
        projective[3, 0] = 0.1
        zero = torch.zeros(4, 4, dtype=torch.float64)
        zero[3, 3] = 1.0
        not_a_number = torch.eye(4, dtype=torch.float64)
        not_a_number[0, 0] = float("nan")

        for matrix in (bottom, projective, zero, not_a_number):
            with self.subTest(matrix=matrix.tolist()):
                with self.assertRaises(ValueError):
                    uniform_scale(matrix)
