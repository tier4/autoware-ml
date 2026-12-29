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

"""Tests for the query blocks of the polyline map head."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.sparsedrive.online_map_blocks import (
    SparsePolylineEncoder,
    SparsePolylineKeyPointsGenerator,
    SparsePolylineRefinementModule,
)


class TestOnlineMapBlocks(unittest.TestCase):
    def test_keypoints_surround_every_point_at_every_height(self) -> None:
        """
        Input: a generator with zeroed offsets, 3 points, heights 0 and 0.5, 2 keypoints each.
        Expected: 12 keypoints per query, each on its polyline point at its height.
        """
        generator = SparsePolylineKeyPointsGenerator(
            embed_dims=8, num_points=3, fix_heights=(0.0, 0.5), num_learnable_pts=2
        )
        torch.nn.init.zeros_(generator.learnable_fc.weight)
        anchor = torch.tensor([[[0.0, 0.0, 1.0, 0.0, 2.0, 1.0]]])

        key_points = generator(anchor, torch.randn(1, 1, 8))

        self.assertEqual(generator.num_pts, 12)
        self.assertEqual(key_points.shape, (1, 1, 12, 3))
        expected_xy = anchor.reshape(3, 2).repeat_interleave(4, dim=0)
        torch.testing.assert_close(key_points[0, 0, :, :2], expected_xy)
        self.assertEqual(key_points[0, 0, :, 2].tolist(), [0.0, 0.0, 0.5, 0.5] * 3)

    def test_refinement_keeps_the_anchor_shape_and_starts_at_a_low_class_prior(self) -> None:
        """
        Input: a refinement module over 4-point anchors and 3 classes.
        Expected: refined anchors of the anchor shape and class probabilities of 0.01.
        """
        module = SparsePolylineRefinementModule(
            embed_dims=8, num_points=4, num_classes=3, roi=(-50.0, -25.0, 50.0, 25.0)
        )
        torch.nn.init.zeros_(module.cls_layers[-1].weight)

        refined, logits, _ = module(
            torch.randn(2, 5, 8), torch.zeros(2, 5, 8), torch.zeros(2, 5, 8), torch.zeros(2)
        )

        self.assertEqual(refined.shape, (2, 5, 8))
        self.assertEqual(logits.shape, (2, 5, 3))
        torch.testing.assert_close(logits.sigmoid(), torch.full((2, 5, 3), 0.01))

    def test_refinement_offsets_span_an_eighth_of_the_region_per_unit(self) -> None:
        """
        Input: a refinement module over a 100 x 50 m region whose last layer outputs ones.
        Expected: every x moves by 12.5 m and every y by 6.25 m.
        """
        module = SparsePolylineRefinementModule(
            embed_dims=8, num_points=2, num_classes=3, roi=(-50.0, -25.0, 50.0, 25.0)
        )
        torch.nn.init.zeros_(module.refine_layers[-1].weight)
        torch.nn.init.ones_(module.refine_layers[-1].bias)
        anchor = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])

        refined = module(torch.randn(1, 1, 8), anchor, torch.zeros(1, 1, 8), torch.zeros(1)).anchor

        torch.testing.assert_close(refined, anchor + torch.tensor([12.5, 6.25, 12.5, 6.25]))

    def test_polyline_positions_embed_in_fp32_under_bf16_autocast(self) -> None:
        """
        Input: polyline anchors around 100 m, where bf16 rounds positions to 0.5 m, under bf16
          autocast.
        Expected: the first position layer receives the exact fp32 points and the embedding comes
        out in fp32.
        """
        torch.manual_seed(0)
        encoder = SparsePolylineEncoder(16, 2)
        anchor = torch.tensor([[100.2, 0.1, 110.3, 0.2], [100.24, 1.1, 120.2, 1.2]])
        received = []
        encoder.pos_fc[0].register_forward_pre_hook(lambda module, args: received.append(args[0]))

        with torch.autocast("cpu", dtype=torch.bfloat16):
            embedding = encoder(anchor)

        self.assertTrue(torch.equal(received[0], anchor))
        self.assertEqual(embedding.dtype, torch.float32)

    def test_keypoint_offsets_stay_fp32_under_bf16_autocast(self) -> None:
        """
        Input: polyline anchors and instance features under bf16 autocast.
        Expected: the offset layer runs in fp32, so the keypoints equal those of an fp32 run.
        """
        torch.manual_seed(0)
        generator = SparsePolylineKeyPointsGenerator(
            embed_dims=16, num_points=2, fix_heights=[0.0], num_learnable_pts=2
        )
        anchor = torch.tensor([[[100.2, 0.1, 110.3, 0.2]]])
        feature = torch.randn(1, 1, 16)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            key_points = generator(anchor, feature)

        self.assertEqual(key_points.dtype, torch.float32)
        torch.testing.assert_close(key_points, generator(anchor, feature), rtol=0, atol=0)
