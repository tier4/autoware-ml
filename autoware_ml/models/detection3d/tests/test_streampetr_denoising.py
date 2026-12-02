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

"""Unit tests of the denoising queries the StreamPETR head builds from the ground truth."""

from __future__ import annotations

import unittest

from jaxtyping import Float, Int, Int64
import torch

from autoware_ml.models.detection3d.heads.streampetr import StreamPETRHead
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.detection3d.task_modules.bbox_coders import NMSFreeBBoxCoder3D
from autoware_ml.models.detection3d.task_modules.match_costs import (
    BBox3DL1Cost,
    ClassificationCost,
    IoU3DCost,
)

CLASS_NAMES = ["car", "truck", "bus"]
NUM_QUERIES = 16
SCALAR = 2
SPLIT = 1.0
POINT_CLOUD_RANGE = [-10.0, -10.0, -5.0, 10.0, 10.0, 5.0]


class TestStreamPETRDenoisingQueries(unittest.TestCase):
    """Check the layout, the noise and the labels of the denoising queries."""

    def setUp(self) -> None:
        """Build the padded ground truth of a sample with three boxes and a sample with one.

        The boxes sit well inside the point cloud range, so the noise never reaches its
        border, and the batch is collated two slots wider than the largest count.
        """
        generator = torch.Generator().manual_seed(0)
        self.gt_valid_bboxes: Int[torch.Tensor, " batch_size"] = torch.tensor([3, 1])
        self.valid_masks = torch.tensor([[True, True, True], [True, False, False]])
        boxes = torch.rand(2, 5, 9, generator=generator) * 4.0 - 2.0
        boxes[..., 3:6] = boxes[..., 3:6].abs() + 0.5
        labels = torch.randint(0, len(CLASS_NAMES), (2, 5), generator=generator)
        collated = torch.arange(5).unsqueeze(0) < self.gt_valid_bboxes.unsqueeze(1)
        self.gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"] = (
            boxes * collated.unsqueeze(-1)
        )
        self.gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"] = labels.masked_fill(
            ~collated, -1
        )

    def _build_head(self, noise_scale: float) -> StreamPETRHead:
        """Build a small training head.

        Args:
            noise_scale: Scale of the center noise of the denoising queries.

        Returns:
            The head, with ``SCALAR`` denoising groups.
        """
        torch.manual_seed(0)
        return StreamPETRHead(
            class_names=CLASS_NAMES,
            in_channels=64,
            hidden_dim=64,
            num_queries=NUM_QUERIES,
            num_decoder_layers=2,
            num_heads=4,
            feedforward_channels=128,
            memory_len=16,
            topk_proposals=4,
            num_propagated=4,
            with_dn=True,
            with_ego_pos=True,
            depth_num=8,
            LID=True,
            position_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
            scalar=SCALAR,
            noise_scale=noise_scale,
            dn_weight=1.0,
            split=SPLIT,
            bbox_coder=NMSFreeBBoxCoder3D(
                pc_range=POINT_CLOUD_RANGE,
                post_center_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
                score_threshold=0.01,
                max_num=8,
            ),
            assigner=HungarianAssigner3D(
                cls_cost=ClassificationCost(weight=2.0),
                reg_cost=BBox3DL1Cost(weight=0.25),
                iou_cost=IoU3DCost(weight=0.0),
                point_cloud_range=POINT_CLOUD_RANGE,
            ),
            point_cloud_range=POINT_CLOUD_RANGE,
            code_weights=[2.0, 2.0] + [1.0] * 8,
        ).train()

    def _normalized_centers(self) -> Float[torch.Tensor, "batch_size num_denoising_queries 3"]:
        """Normalize the centers of the three leading box slots and repeat them per group.

        Returns:
            The centers inside the point cloud range, in ``[0, 1]``, of every denoising query.
        """
        low = torch.tensor(POINT_CLOUD_RANGE[:3])
        high = torch.tensor(POINT_CLOUD_RANGE[3:])
        return ((self.gt_boxes[:, :3, :3] - low) / (high - low)).repeat(1, SCALAR, 1)

    def test_queries_are_laid_out_by_group_and_box_slot(self) -> None:
        """Test that every sample leads with one query per group and box slot.

        Input: a sample with three boxes and a sample with one, two groups, no noise.
        Expected: six denoising queries per sample before the learnable ones; a query of a
            slot with a box sits at the center of the box and keeps its label, a query of an
            empty slot sits at zero and is not valid.
        Check: the reference points, the valid masks, the labels and the boxes of the valid
            queries, and the size of the attention mask.
        """
        head = self._build_head(noise_scale=0.0)

        reference_points, attn_mask, denoising = head.prepare_for_dn(
            2, self.gt_boxes, self.gt_labels, self.gt_valid_bboxes
        )

        valid_masks = self.valid_masks.repeat(1, SCALAR)
        expected = self._normalized_centers() * valid_masks.unsqueeze(-1)
        self.assertEqual(denoising.num_queries, 6)
        self.assertEqual(reference_points.shape, (2, 6 + NUM_QUERIES, 3))
        torch.testing.assert_close(reference_points[:, :6], expected)
        self.assertTrue(torch.equal(denoising.valid_masks, valid_masks))
        self.assertTrue(
            torch.equal(
                denoising.known_labels[valid_masks],
                self.gt_labels[:, :3].repeat(1, SCALAR)[valid_masks],
            )
        )
        self.assertTrue(
            torch.equal(denoising.known_boxes, self.gt_boxes[:, :3].repeat(1, SCALAR, 1))
        )
        self.assertEqual(attn_mask.shape, (6 + NUM_QUERIES + 4, 6 + NUM_QUERIES + 16))

    def test_noise_stays_inside_the_box_and_labels_the_far_queries_background(self) -> None:
        """Test that the noise is bounded by the box size and decides the label of a query.

        Input: the same batch with a noise scale of one, on a fixed seed.
        Expected: every valid query is moved by at most half the box size per axis; a query
            moved by more than ``SPLIT`` of that, as a norm over the axes, is labelled
            background and the others keep the label of their box; both kinds occur.
        Check: the offset of every valid query against the half sizes, and its label against
            the norm of the offset.
        """
        head = self._build_head(noise_scale=1.0)

        torch.manual_seed(3)
        reference_points, _, denoising = head.prepare_for_dn(
            2, self.gt_boxes, self.gt_labels, self.gt_valid_bboxes
        )

        valid_masks = denoising.valid_masks
        extent = torch.tensor(POINT_CLOUD_RANGE[3:]) - torch.tensor(POINT_CLOUD_RANGE[:3])
        offsets = (reference_points[:, :6] - self._normalized_centers()) * extent
        relative = (offsets / (denoising.known_boxes[..., 3:6] / 2))[valid_masks]
        background = relative.norm(dim=-1) > SPLIT
        labels = denoising.known_labels[valid_masks]
        gt_labels = self.gt_labels[:, :3].repeat(1, SCALAR)[valid_masks]
        self.assertLessEqual(float(relative.abs().max()), 1.0 + 1e-4)
        self.assertTrue(background.any())
        self.assertFalse(background.all())
        self.assertTrue(torch.all(labels[background] == len(CLASS_NAMES)))
        self.assertTrue(torch.equal(labels[~background], gt_labels[~background]))
        self.assertEqual(float(reference_points[:, :6][~valid_masks].abs().max()), 0.0)
