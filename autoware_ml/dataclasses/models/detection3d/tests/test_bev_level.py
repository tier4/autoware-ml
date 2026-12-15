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

"""Unit tests for ``BEVLevel``, the BEV map sampled at metric keypoints."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.detection3d.bev_level import BEVLevel


class TestBEVLevel(unittest.TestCase):
    def test_bev_level_reads_cells_at_their_center_ignores_height_and_reads_zeros_outside(
        self,
    ) -> None:
        """
        Input: a 2x2 map of two channels with unit cells at the origin, and four keypoints: the
        center of cell (x 0, y 0), the center of cell (x 1, y 0) with a height of 9, the edge
        between the two cells, and a point far off the map.
        Expected: the values of the cells, their midpoint and zeros off the map, shape (1, 1, 4, 2).
        """
        feat = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]]])
        level = BEVLevel(feat, grid_origin=(0.0, 0.0), cell_size=1.0)
        key_points = torch.tensor(
            [[[[0.5, 0.5, 0.0], [1.5, 0.5, 9.0], [1.0, 0.5, 0.0], [-5.0, 0.0, 0.0]]]]
        )

        sampled = level.sample(key_points)

        expected = torch.tensor([[1.0, 10.0], [2.0, 20.0], [1.5, 15.0], [0.0, 0.0]])
        self.assertEqual(sampled.shape, (1, 1, 4, 2))
        self.assertTrue(torch.allclose(sampled[0, 0], expected))
