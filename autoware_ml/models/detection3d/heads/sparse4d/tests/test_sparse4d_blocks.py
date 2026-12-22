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

"""Tests for the Sparse4D decoder blocks."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn

from autoware_ml.models.detection3d.heads.sparse4d.anchor_encoder import SparseBox3DEncoder
from autoware_ml.models.detection3d.heads.sparse4d.instance_attention import (
    DecoupledInstanceAttention,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import (
    KeypointFeatureAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.refinement import SparseBox3DRefinementModule
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import (
    SparseLevelGrid,
    VoxelKeypointAggregation,
)
from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM


EMBED_DIMS = 32


class TestSparse4DBlocks(unittest.TestCase):
    def test_keypoints_follow_anchor_yaw(self) -> None:
        """
        Input: an anchor at x 10 with a 4 m by 2 m footprint, turned by 90 degrees, and a fixed
          keypoint at its center and another at a half length offset along its heading.
        Expected: the offset keypoint is rotated onto the y axis, the center stays in place.
        """
        generator = SparseBox3DKeyPointsGenerator(
            embed_dims=EMBED_DIMS,
            fix_scale=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            num_learnable_pts=0,
        )
        anchor = torch.zeros((1, 1, NORMALIZED_BOX3D_DIM))
        anchor[..., 0] = 10.0  # x
        anchor[..., 3:6] = torch.log(torch.tensor([4.0, 2.0, 1.5]))
        anchor[..., 6] = 1.0  # sin yaw (90 degrees)
        anchor[..., 7] = 0.0  # cos yaw
        key_points = generator(anchor, torch.zeros((1, 1, EMBED_DIMS)))
        center, front = key_points[0, 0]
        self.assertTrue(torch.allclose(center, torch.tensor([10.0, 0.0, 0.0]), atol=1e-5))
        # +x half-length offset rotated by 90 degrees points along +y.
        self.assertTrue(torch.allclose(front, torch.tensor([10.0, 2.0, 0.0]), atol=1e-5))

    def test_the_velocity_refinement_divides_the_step_by_the_frame_gap(self) -> None:
        """
        Input: a refinement whose regression returns a fixed step, on two samples 0.5 s and 0.1 s
          after their previous frames.
        Expected: every channel moves by its step, except the velocity, which moves by the step
          over the frame gap of its sample.
        """
        refine = SparseBox3DRefinementModule(embed_dims=8, num_classes=3)
        step = torch.tensor([0.1, -0.2, 0.3, 0.05, 0.0, -0.05, 0.02, -0.01, 0.2, -0.1])
        nn.init.zeros_(refine.refine_layers[-1].weight)
        with torch.no_grad():
            refine.refine_layers[-1].bias.copy_(step)
        anchor = torch.randn(2, 4, NORMALIZED_BOX3D_DIM)
        time_interval = torch.tensor([0.5, 0.1])

        refined = refine(torch.randn(2, 4, 8), anchor, torch.randn(2, 4, 8), time_interval).anchor

        torch.testing.assert_close(refined[..., :8], anchor[..., :8] + step[:8])
        torch.testing.assert_close(
            refined[..., 8:], anchor[..., 8:] + step[8:] / time_interval[:, None, None]
        )

    def test_level_sampling_interpolates_and_reads_zeros_off_the_voxels(self) -> None:
        """
        Input: one occupied voxel in a 4 m grid of 1 m voxels, keypoints at its center, halfway
          to an empty neighbour, in an empty cell and outside the grid.
        Expected: the center reads the voxel, the halfway point half of it with half the occupied
          weight, the empty cell and the point outside read zeros, and the gradient reaches the
          voxel features.
        """
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 4.0, 4.0, 4.0], grid_size=1.0, feature_stride=1)
        feat = torch.tensor([[2.0, -4.0]], requires_grad=True)
        level = grid(feat, torch.tensor([[1, 1, 1]]), torch.tensor([1]))
        # The voxel center, halfway to the empty neighbour, an empty cell and outside the grid
        key_points = torch.tensor(
            [[[[1.5, 1.5, 1.5], [2.0, 1.5, 1.5], [3.5, 3.5, 3.5], [-5.0, 0, 0]]]]
        )

        sampled, occupancy = level.sample(key_points)
        sampled.sum().backward()

        self.assertEqual(level.index_grid.dtype, torch.int32)
        expected = torch.tensor([[2.0, -4.0], [1.0, -2.0], [0.0, 0.0], [0.0, 0.0]])
        self.assertTrue(torch.allclose(sampled[0, 0], expected))
        self.assertTrue(torch.allclose(occupancy[0, 0], torch.tensor([1.0, 0.5, 0.0, 0.0])))
        self.assertTrue(torch.allclose(feat.grad, torch.tensor([[1.5, 1.5]])))

    def test_level_sampling_reads_the_voxels_of_each_sample(self) -> None:
        """
        Input: two samples with one voxel each at the same cell, keypoints at that cell in both.
        Expected: every sample reads its own voxel.
        """
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 4.0, 4.0, 4.0], grid_size=1.0, feature_stride=1)
        level = grid(
            torch.tensor([[1.0, 1.0], [5.0, 5.0]]),
            torch.tensor([[1, 1, 1], [1, 1, 1]]),
            torch.tensor([1, 2]),
        )

        sampled, occupancy = level.sample(torch.full((2, 1, 1, 3), 1.5))

        self.assertEqual(sampled[:, 0, 0].tolist(), [[1.0, 1.0], [5.0, 5.0]])
        self.assertEqual(occupancy[:, 0, 0].tolist(), [1.0, 1.0])

    def test_a_voxel_outside_the_grid_is_refused(self) -> None:
        """
        Input: a 4 m grid of 1 m voxels and a stage voxel at x index 4.
        Expected: ValueError, the voxel would land in another cell of the dense lookup.
        """
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 4.0, 4.0, 2.0], grid_size=1.0, feature_stride=1)
        for coord in ([4, 0, 0], [0, -1, 0], [0, 0, 2]):
            with self.subTest(coord=coord), self.assertRaisesRegex(ValueError, "outside the grid"):
                grid(torch.ones((1, 2)), torch.tensor([coord]), torch.tensor([1]))

    def test_keypoints_in_empty_space_do_not_dilute_the_aggregated_features(self) -> None:
        """
        Input: a tiny anchor whose keypoints fall in an occupied voxel of one stage and in the
          empty cells of another, with uniform weights.
        Expected: the aggregated feature equals the occupied voxel feature at full strength.
        """
        aggregation = KeypointFeatureAggregation(
            kps_generator=SparseBox3DKeyPointsGenerator(
                embed_dims=4, fix_scale=((0.0, 0.0, 0.0), (0.45, 0.0, 0.0)), num_learnable_pts=0
            ),
            aggregations=[
                VoxelKeypointAggregation(
                    embed_dims=4, channels=4, num_groups=1, num_levels=2, num_points=2
                )
            ],
        ).eval()
        nn.init.eye_(aggregation.aggregations[0].output_proj.weight)
        nn.init.zeros_(aggregation.aggregations[0].output_proj.bias)
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 8.0, 8.0, 8.0], grid_size=1.0, feature_stride=1)
        feat = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        occupied = grid(feat, torch.tensor([[4, 4, 4]]), torch.tensor([1]))
        empty = grid(feat, torch.tensor([[0, 0, 0]]), torch.tensor([1]))
        # A tiny box at the occupied voxel center, every keypoint reads that voxel
        anchor = torch.zeros((1, 1, NORMALIZED_BOX3D_DIM))
        anchor[..., :3] = 4.5
        anchor[..., 3:6] = math.log(0.01)
        anchor[..., 7] = 1.0
        zeros = torch.zeros((1, 1, 4))

        with torch.no_grad():
            both = aggregation(zeros, anchor, zeros, [[occupied, empty]])

        # Half the keypoints sample the empty stage, the feature still reads at full strength
        self.assertTrue(torch.allclose(both[0, 0], feat[0], atol=1e-5))

    def test_a_stage_stride_coarsens_the_grid_and_the_voxels(self) -> None:
        """
        Input: an 8 m grid of 1 m voxels pooled by a stride of 2, and a stage voxel at (1, 1, 1)
          sampled at its center, 3 m.
        Expected: a 4 by 4 by 4 grid of 2 m cells, the keypoint reads the stage voxel at full
          weight, and a stride below one is refused.
        """
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 8.0, 8.0, 8.0], grid_size=1.0, feature_stride=2)
        level = grid(torch.tensor([[3.0, 4.0]]), torch.tensor([[1, 1, 1]]), torch.tensor([1]))

        sampled, occupancy = level.sample(torch.full((1, 1, 1, 3), 3.0))

        self.assertEqual(grid.grid_dims, (4, 4, 4))
        self.assertEqual(level.voxel_size, 2.0)
        self.assertTrue(torch.allclose(sampled[0, 0, 0], torch.tensor([3.0, 4.0])))
        self.assertTrue(torch.allclose(occupancy, torch.ones((1, 1, 1))))
        with self.assertRaisesRegex(ValueError, "feature_stride must be positive"):
            SparseLevelGrid([0.0, 0.0, 0.0, 8.0, 8.0, 8.0], grid_size=1.0, feature_stride=0)

    def test_learnable_keypoints_stay_within_half_the_box_size(self) -> None:
        """
        Input: a fixed keypoint at the center of a 2 m cube and two learnable keypoints.
        Expected: the keypoints come out as (B, N, P, 3) with P the fixed plus the learnable
          count, and every learnable offset stays within half the box size of the center.
        """
        generator = SparseBox3DKeyPointsGenerator(
            embed_dims=EMBED_DIMS, fix_scale=[[0.0, 0.0, 0.0]], num_learnable_pts=2
        )
        anchor = torch.zeros((1, 3, NORMALIZED_BOX3D_DIM))
        anchor[..., 3:6] = math.log(2.0)
        anchor[..., 7] = 1.0

        key_points = generator(anchor, torch.randn((1, 3, EMBED_DIMS)))

        self.assertEqual(generator.num_pts, 3)
        self.assertEqual(tuple(key_points.shape), (1, 3, 3, 3))
        self.assertTrue(bool((key_points.abs() <= 1.0).all()))

    def test_keypoint_dropout_drops_whole_samples_in_training_only(self) -> None:
        """
        Input: uniform weights over 8 samples and 2 groups, dropout 0.5 in training and in eval.
        Expected: eval returns the weights unchanged. Training drops whole samples, shared by the
          groups, and rescales the kept ones to twice their weight, so every value is 0 or 0.5.
        """
        weights = torch.full((1, 8, 8, 2), 0.25)
        aggregation = VoxelKeypointAggregation(
            embed_dims=4, channels=4, num_groups=2, num_levels=4, num_points=2, attn_drop=0.5
        )
        torch.manual_seed(0)

        dropped = aggregation.train()._keypoint_dropout(weights)

        self.assertTrue(torch.equal(aggregation.eval()._keypoint_dropout(weights), weights))
        self.assertTrue(torch.equal(dropped[..., 0], dropped[..., 1]))
        self.assertTrue(set(dropped.unique().tolist()) <= {0.0, 0.5})
        self.assertTrue(bool((dropped == 0).any()) and bool((dropped > 0).any()))

    def test_keys_hidden_by_the_padding_mask_do_not_reach_the_output(self) -> None:
        """
        Input: a decoupled attention block reading two keys, the second one hidden by the padding
          mask, with its features changed.
        Expected: the output of every query stays the same.
        """
        torch.manual_seed(0)
        block = DecoupledInstanceAttention(embed_dims=8, num_heads=2, dropout=0.0).eval()
        feature = torch.randn((1, 3, 8))
        anchor_embed = torch.randn((1, 3, 8))
        key_feature = torch.randn((1, 2, 8))
        key_embed = torch.randn((1, 2, 8))
        changed = key_feature.clone()
        changed[:, 1] += 10.0
        padding = torch.tensor([[False, True]])

        with torch.no_grad():
            base = block(feature, anchor_embed, key_feature, key_embed, key_padding_mask=padding)
            masked = block(feature, anchor_embed, changed, key_embed, key_padding_mask=padding)

        torch.testing.assert_close(base, masked)

    def test_the_attention_mask_blocks_the_keys_it_marks_for_one_query(self) -> None:
        """
        Input: a decoupled attention block with a mask that blocks the second key for the first
          query only, the second key changed.
        Expected: the first query stays the same, the second query reads the change.
        """
        torch.manual_seed(0)
        block = DecoupledInstanceAttention(embed_dims=8, num_heads=2, dropout=0.0).eval()
        feature = torch.randn((1, 3, 8))
        anchor_embed = torch.randn((1, 3, 8))
        key_feature = torch.randn((1, 2, 8))
        key_embed = torch.randn((1, 2, 8))
        changed = key_feature.clone()
        changed[:, 1] += 10.0
        mask = torch.zeros((3, 2), dtype=torch.bool)
        mask[0, 1] = True

        with torch.no_grad():
            base = block(feature, anchor_embed, key_feature, key_embed, attn_mask=mask)
            masked = block(feature, anchor_embed, changed, key_embed, attn_mask=mask)

        torch.testing.assert_close(base[:, 0], masked[:, 0])
        self.assertFalse(torch.allclose(base[:, 1], masked[:, 1]))

    def test_the_blocks_keep_the_geometry_and_outputs_fp32_under_bf16_autocast(self) -> None:
        """
        Input: fp32 instance features, anchors and stage, through every block under bf16 autocast.
        Expected: the position embedding, the keypoints, the refined anchors, the class and the
          quality logits are fp32, and every parameter and its gradient stays fp32.
        """
        torch.manual_seed(0)
        encoder = SparseBox3DEncoder(embed_dims=8)
        generator = SparseBox3DKeyPointsGenerator(
            embed_dims=8, fix_scale=[[0.0, 0.0, 0.0]], num_learnable_pts=2
        )
        aggregation = KeypointFeatureAggregation(
            kps_generator=generator,
            aggregations=[
                VoxelKeypointAggregation(
                    embed_dims=8, channels=8, num_groups=2, num_levels=1, num_points=3
                )
            ],
        )
        attention = DecoupledInstanceAttention(embed_dims=8, num_heads=2, dropout=0.0)
        refine = SparseBox3DRefinementModule(embed_dims=8, num_classes=3)
        grid = SparseLevelGrid([0.0, 0.0, 0.0, 8.0, 8.0, 8.0], grid_size=1.0, feature_stride=1)
        level = grid(torch.randn((2, 8)), torch.tensor([[4, 4, 4], [5, 4, 4]]), torch.tensor([2]))
        anchor = torch.zeros((1, 3, NORMALIZED_BOX3D_DIM))
        anchor[..., :3] = 4.5
        anchor[..., 7] = 1.0
        feature = torch.randn((1, 3, 8))
        position_embeds = []
        encoder.pos_fc.register_forward_hook(lambda *args: position_embeds.append(args[-1]))

        with torch.autocast("cpu", dtype=torch.bfloat16):
            anchor_embed = encoder(anchor)
            key_points = generator(anchor, feature)
            aggregated = aggregation(feature, anchor, anchor_embed, [[level]])
            attended = attention(aggregated, anchor_embed, feature, anchor_embed)
            refined = refine(attended, anchor, anchor_embed, torch.tensor([0.1]))
        loss = refined.anchor.sum() + refined.cls_logits.sum() + refined.quality.sum()
        loss.backward()

        self.assertEqual(attended.dtype, torch.bfloat16)
        for name, value in (
            ("position_embed", position_embeds[0]),
            ("key_points", key_points),
            *zip(refined._fields, refined),
        ):
            with self.subTest(output=name):
                self.assertEqual(value.dtype, torch.float32)
        modules = (encoder, aggregation, attention, refine)
        for name, parameter in nn.ModuleList(modules).named_parameters():
            with self.subTest(parameter=name):
                self.assertEqual(parameter.dtype, torch.float32)
                self.assertEqual(parameter.grad.dtype, torch.float32)
