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

"""Unit tests of the fused PTv3 stages the Sparse4D detection head samples."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.detection3d.ptv3 import rebuild_point_chain
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_point_chain
from autoware_ml.models.sparse4d.lidar_stages import PTv3Det3DFeaturePyramid


class TestPTv3Det3DFeaturePyramid(unittest.TestCase):
    def test_feature_pyramid_fuses_top_down_and_keeps_the_pooling_chain(self) -> None:
        """
        Input: a three stage chain read by a pyramid.
        Expected: every fused stage is its skip projection plus the fused coarser stage gathered
          through the pooling cluster, the chain stays intact for the segmentation decoder.
        """
        feats, clusters, grid_coords = build_point_chain()
        point = rebuild_point_chain(feats, clusters, grid_coords)
        pyramid = PTv3Det3DFeaturePyramid(
            stage_channels=(4, 8, 16), out_channels=6, compute_dtype="float32"
        ).eval()
        with torch.no_grad():
            levels = pyramid(point)
            middle = pyramid.proj_skip[1](feats[1]) + pyramid.proj_coarse[0](feats[2])[clusters[1]]
            finest = pyramid.proj_skip[0](feats[0]) + pyramid.proj_coarse[1](middle)[clusters[0]]

        self.assertEqual(pyramid.num_levels, 2)
        self.assertEqual([level.feat.shape for level in levels], [(12, 6), (6, 6)])
        torch.testing.assert_close(levels[1].feat, middle)
        torch.testing.assert_close(levels[0].feat, finest)
        self.assertTrue(torch.equal(levels[0].grid_coord, grid_coords[0]))
        self.assertTrue(torch.equal(levels[1].grid_coord, grid_coords[1]))
        # Reading the chain leaves it intact for the segmentation decoder
        self.assertIs(point["pooling_parent"]["pooling_parent"]["feat"], feats[0])

    def test_feature_pyramid_fuses_two_stages_into_one_level(self) -> None:
        """
        Input: a two stage chain, the finest stage and the deepest one, read by a pyramid.
        Expected: one fused level, the skip projection of the finest stage plus the projected
          deepest stage gathered through the pooling cluster.
        """
        feats, clusters, grid_coords = build_point_chain()
        point = rebuild_point_chain(feats[:2], clusters[:1], grid_coords[:1])
        pyramid = PTv3Det3DFeaturePyramid(
            stage_channels=(4, 8), out_channels=6, compute_dtype="float32"
        ).eval()
        with torch.no_grad():
            levels = pyramid(point)
            expected = (
                pyramid.proj_skip[0](feats[0]) + pyramid.proj_coarse[0](feats[1])[clusters[0]]
            )

        self.assertEqual(pyramid.num_levels, 1)
        self.assertEqual(len(levels), 1)
        torch.testing.assert_close(levels[0].feat, expected)
        self.assertTrue(torch.equal(levels[0].grid_coord, grid_coords[0]))

    def test_feature_pyramid_fuses_in_the_compute_dtype(self) -> None:
        """
        Input: a three stage chain of fp32 features read by a bf16 pyramid in training.
        Expected: bf16 fused stages, the projections keep fp32 parameters and gradients.
        """
        feats, clusters, grid_coords = build_point_chain()
        point = rebuild_point_chain(feats, clusters, grid_coords)
        pyramid = PTv3Det3DFeaturePyramid(
            stage_channels=(4, 8, 16), out_channels=6, compute_dtype="bfloat16"
        )

        levels = pyramid(point)
        sum(level.feat.float().sum() for level in levels).backward()

        self.assertEqual([level.feat.dtype for level in levels], [torch.bfloat16] * 2)
        for name, parameter in pyramid.named_parameters():
            with self.subTest(parameter=name):
                self.assertEqual(parameter.dtype, torch.float32)
                self.assertEqual(parameter.grad.dtype, torch.float32)

    def test_feature_pyramid_needs_two_stages(self) -> None:
        """
        Input: a pyramid built from a single stage.
        Expected: ValueError naming the two stage minimum.
        """
        with self.assertRaisesRegex(ValueError, "at least two stages"):
            PTv3Det3DFeaturePyramid(stage_channels=(4,), out_channels=6)


if __name__ == "__main__":
    unittest.main()
