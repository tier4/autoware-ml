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

import math
from typing import NamedTuple
import unittest

from jaxtyping import Float, Int, Int64
import torch

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    StreamPETRDenoisingOutputs,
    StreamPETRHeadOutputs,
)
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


class _FlatQueries(NamedTuple):
    """Denoising queries listed one by one: by group, then by sample, then by box.

    Attributes:
        samples: Sample of every query.
        slots: Denoising slot of every query inside its sample.
        centers: Noised center of every query, normalized by the point cloud range.
        labels: Class of every query, the number of classes for the background.
        boxes: Ground truth box every query was drawn from.
    """

    samples: Int64[torch.Tensor, " num_known"]
    slots: Int64[torch.Tensor, " num_known"]
    centers: Float[torch.Tensor, "num_known 3"]
    labels: Int64[torch.Tensor, " num_known"]
    boxes: Float[torch.Tensor, "num_known 9"]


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
        self.assertLessEqual(relative.abs().max().item(), 1.0 + 1e-4)
        self.assertTrue(background.any())
        self.assertFalse(background.all())
        self.assertTrue(torch.all(labels[background] == len(CLASS_NAMES)))
        self.assertTrue(torch.equal(labels[~background], gt_labels[~background]))
        self.assertEqual(reference_points[:, :6][~valid_masks].abs().max().item(), 0.0)

    def _flat_queries(
        self,
        noise_scale: float,
        noise: Float[torch.Tensor, "batch_size num_denoising_queries 3"],
    ) -> _FlatQueries:
        """Build the denoising queries box by box, as the head did before it used the layout.

        Args:
            noise_scale: Scale of the center noise.
            noise: Uniform draw in ``[0, 1)`` of every denoising slot.

        Returns:
            The queries of the boxes, without the empty slots.
        """
        low = torch.tensor(POINT_CLOUD_RANGE[:3])
        high = torch.tensor(POINT_CLOUD_RANGE[3:])
        counts = self.gt_valid_bboxes.tolist()
        samples, slots, centers, labels, boxes = [], [], [], [], []
        for group in range(SCALAR):
            for sample, count in enumerate(counts):
                for index in range(count):
                    slot = max(counts) * group + index
                    box = self.gt_boxes[sample, index]
                    offset = noise[sample, slot] * 2 - 1.0
                    center = box[:3] + offset * (box[3:6] / 2) * noise_scale
                    background = torch.norm(offset) > SPLIT
                    samples.append(sample)
                    slots.append(slot)
                    centers.append(((center - low) / (high - low)).clamp(min=0.0, max=1.0))
                    labels.append(len(CLASS_NAMES) if background else self.gt_labels[sample, index])
                    boxes.append(box)
        return _FlatQueries(
            samples=torch.tensor(samples),
            slots=torch.tensor(slots),
            centers=torch.stack(centers),
            labels=torch.tensor(labels),
            boxes=torch.stack(boxes),
        )

    def test_queries_losses_and_gradients_match_the_box_by_box_construction(self) -> None:
        """Test that the layout changes where a query is kept, not the query or its loss.

        Input: the same batch with a noise scale of one; the head draws its noise on a fixed
        seed, and the queries are built again box by box from the same draw. Random outputs
        of the denoising slots go through the loss of the head and through the loss of the
        box-by-box queries.
        Expected: the same centers, labels and boxes for every box, the same denoising loss
        of every decoder layer, and the same gradients, zero in the empty slots.
        Check: the reference points, labels and boxes at the slot of every box, the four
        denoising losses, and the gradients of the logits and the boxes of every slot.
        """
        head = self._build_head(noise_scale=1.0)
        num_layers = head.num_decoder_layers

        torch.manual_seed(3)
        reference_points, _, denoising = head.prepare_for_dn(
            2, self.gt_boxes, self.gt_labels, self.gt_valid_bboxes
        )
        torch.manual_seed(3)
        flat = self._flat_queries(1.0, torch.rand(2, denoising.num_queries, 3))

        torch.testing.assert_close(reference_points[flat.samples, flat.slots], flat.centers)
        self.assertTrue(torch.equal(denoising.known_labels[flat.samples, flat.slots], flat.labels))
        self.assertTrue(torch.equal(denoising.known_boxes[flat.samples, flat.slots], flat.boxes))
        self.assertEqual(int(denoising.valid_masks.sum()), flat.labels.numel())

        generator = torch.Generator().manual_seed(4)
        cls_scores = torch.randn(
            num_layers, 2, denoising.num_queries, len(CLASS_NAMES), generator=generator
        ).requires_grad_()
        bbox_preds = torch.randn(
            num_layers, 2, denoising.num_queries, 10, generator=generator
        ).requires_grad_()
        outputs = StreamPETRHeadOutputs(
            all_cls_scores=torch.randn(
                num_layers, 2, NUM_QUERIES, len(CLASS_NAMES), generator=generator
            ),
            all_bbox_preds=torch.randn(num_layers, 2, NUM_QUERIES, 10, generator=generator),
            denoising=StreamPETRDenoisingOutputs(
                cls_scores=cls_scores,
                bbox_preds=bbox_preds,
                known_labels=denoising.known_labels,
                known_boxes=denoising.known_boxes,
                valid_masks=denoising.valid_masks,
            ),
        )
        losses = head.loss(
            outputs,
            self.gt_boxes,
            self.gt_labels,
            self.gt_valid_bboxes,
            padding_mask=torch.zeros(2, dtype=torch.bool),
        )
        names = ["d0.dn_loss_cls", "d0.dn_loss_bbox", "dn_loss_cls", "dn_loss_bbox"]
        gradients = torch.autograd.grad(
            sum(losses[name] for name in names), [cls_scores, bbox_preds]
        )

        num_known = flat.labels.numel()
        flat_losses = []
        for layer in range(num_layers):
            flat_losses += head.dn_loss_single(
                cls_scores[layer, flat.samples, flat.slots],
                bbox_preds[layer, flat.samples, flat.slots],
                flat.boxes,
                flat.labels,
                num_known * math.pi / 6 * SPLIT**3,
                float(num_known),
                torch.ones(num_known, 1),
            )
        flat_gradients = torch.autograd.grad(sum(flat_losses), [cls_scores, bbox_preds])

        for name, flat_loss in zip(names, flat_losses):
            with self.subTest(loss=name):
                torch.testing.assert_close(losses[name], flat_loss)
        for gradient, flat_gradient in zip(gradients, flat_gradients):
            torch.testing.assert_close(gradient, flat_gradient)
            self.assertEqual(gradient[:, ~denoising.valid_masks].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
