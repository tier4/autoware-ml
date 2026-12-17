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

"""Unit tests for the Sparse4D denoising training."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.models.detection3d.head_outputs import Sparse4DDenoisingOutputs
from autoware_ml.models.detection3d.heads.sparse4d.denoising import DenoisingQueryGenerator
from autoware_ml.models.sparse4d.lidar_stages import SparseStage
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    normalize_boxes3d,
)
from autoware_ml.models.sparse4d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    forward_frame,
    gt_batch,
    head_loss,
    make_anchor,
    random_stage,
)

_REG_WEIGHTS = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2])
_NOISE_KWARGS = {
    "noise_center": 0.5,
    "noise_center_neg": 1.0,
    "noise_size": 0.2,
    "noise_yaw": 0.39,
    "noise_velocity": 1.0,
}


def _build_gt() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Two-sample batch: two boxes and one box (padding case)."""
    gt_boxes = [
        torch.tensor(
            [
                [2.5, 3.0, 0.2, 1.8, 0.9, 1.6, 0.1, 0.5, -0.2],
                [5.5, 5.0, -0.4, 3.6, 1.7, 1.5, -0.8, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        torch.tensor(
            [[4.0, 2.0, 0.0, 1.0, 1.0, 1.8, 1.2, 0.1, 0.1]],
            dtype=torch.float32,
        ),
    ]
    gt_labels = [torch.tensor([0, 1], dtype=torch.long), torch.tensor([1], dtype=torch.long)]
    return gt_boxes, gt_labels


def _build_gt_batch() -> Detection3DGTBatch:
    """The two-sample batch as the detection ground truth of the head."""
    return gt_batch(*_build_gt())


def _build_stages() -> list[SparseStage]:
    """Sparse stage of the two samples for the fixture head (grid 8x8x4, 32 channels)."""
    return [random_stage((8, 8, 4), 6, batch_size=2)]


class TestSparse4DDenoising(unittest.TestCase):
    def test_denoising_queries_targets_and_layout(self) -> None:
        """
        Input: two samples of two and one boxes with a budget of 12, so three groups of width four,
          and a sample without boxes.
        Expected: positives carry the clean targets, one-hot labels and full regression weights,
          negatives carry background targets, padding gets no weight, the noise stays within its
          bounds, and a sample without boxes gives an empty group with an all-false mask.
        """
        gt_boxes, gt_labels = _build_gt()
        torch.manual_seed(0)
        denoising = DenoisingQueryGenerator(query_budget=12, **_NOISE_KWARGS)(
            gt_boxes,
            gt_labels,
            num_query=8,
            num_classes=2,
            reg_weights=_REG_WEIGHTS,
        )

        # budget 12 with max_gt 2 gives 3 groups of width 4 (2 positive and 2 negative).
        self.assertEqual(denoising.anchor.shape, (2, 12, NORMALIZED_BOX3D_DIM))
        self.assertEqual(denoising.cls_targets.shape, (2, 12, 2))

        encoded_sample0 = normalize_boxes3d(gt_boxes[0])
        for group in range(3):
            pos = slice(group * 4, group * 4 + 2)
            neg = slice(group * 4 + 2, group * 4 + 4)
            # Positives: clean targets, one-hot labels, full regression weights.
            self.assertTrue(torch.allclose(denoising.box_targets[0, pos], encoded_sample0))
            self.assertTrue(
                torch.allclose(denoising.box_weights[0, pos], _REG_WEIGHTS.expand(2, -1))
            )
            self.assertTrue(torch.equal(denoising.cls_targets[0, pos].argmax(dim=-1), gt_labels[0]))
            self.assertEqual(denoising.cls_targets[0, pos].sum(), 2.0)
            # Negatives: background targets, no box supervision, cls supervised.
            self.assertEqual(denoising.cls_targets[0, neg].sum(), 0.0)
            self.assertEqual(denoising.box_weights[0, neg].sum(), 0.0)
            self.assertTrue(torch.all(denoising.cls_weights[0, group * 4 : group * 4 + 4] == 1.0))
            # Sample 1 has one box: its second slot per half is padding.
            self.assertEqual(denoising.cls_weights[1, group * 4 + 1], 0.0)
            self.assertEqual(denoising.cls_weights[1, group * 4 + 3], 0.0)
            self.assertEqual(denoising.box_weights[1, group * 4 + 1].sum(), 0.0)

        # Noise bounds: z offsets stay within the configured half-extent fractions
        # and heading rotations within the yaw half-range.
        half_height = encoded_sample0[:, 5].exp() / 2.0
        for group in range(3):
            pos_anchor = denoising.anchor[0, group * 4 : group * 4 + 2]
            neg_anchor = denoising.anchor[0, group * 4 + 2 : group * 4 + 4]
            pos_dz = (pos_anchor[:, 2] - encoded_sample0[:, 2]).abs()
            neg_dz = (neg_anchor[:, 2] - encoded_sample0[:, 2]).abs()
            self.assertTrue(torch.all(pos_dz <= 0.5 * half_height + 1e-6))
            self.assertTrue(torch.all(neg_dz >= 0.5 * half_height - 1e-6))
            self.assertTrue(torch.all(neg_dz <= 1.0 * half_height + 1e-6))
            clean_yaw = torch.atan2(encoded_sample0[:, 6], encoded_sample0[:, 7])
            noised_yaw = torch.atan2(pos_anchor[:, 6], pos_anchor[:, 7])
            delta_yaw = torch.atan2(
                torch.sin(noised_yaw - clean_yaw), torch.cos(noised_yaw - clean_yaw)
            )
            self.assertTrue(torch.all(delta_yaw.abs() <= 0.39 + 1e-6))
            size_jitter = (pos_anchor[:, 3:6] - encoded_sample0[:, 3:6]).abs()
            self.assertTrue(torch.all(size_jitter <= 0.2 + 1e-6))
            velocity_jitter = (pos_anchor[:, 8:10] - encoded_sample0[:, 8:10]).abs()
            self.assertTrue(torch.all(velocity_jitter <= 1.0 + 1e-6))

        empty = DenoisingQueryGenerator(query_budget=12, **_NOISE_KWARGS)(
            [torch.zeros((0, 9))],
            [torch.zeros((0,), dtype=torch.long)],
            num_query=8,
            num_classes=2,
            reg_weights=_REG_WEIGHTS,
        )
        self.assertEqual(empty.anchor.shape, (1, 0, NORMALIZED_BOX3D_DIM))
        self.assertEqual(empty.attn_mask.shape, (8, 8))
        self.assertFalse(empty.attn_mask.any())

    def test_denoising_padding_stays_out_of_the_real_queries(self) -> None:
        """
        Input: a budget of two, one box in the first sample and one box (case A) or three boxes
          (case B) in the second, so the second sample pads the denoising groups of the first.
        Expected: the denoising outputs of the first sample are the same in both cases, its
          padding slots are never attended to.
        """
        head = build_sparse4d_head(
            make_anchor(),
            denoising=DenoisingQueryGenerator(query_budget=2),
            dropout=0.0,
            attn_drop=0.0,
        )
        stages = _build_stages()
        first = [[2.5, 3.0, 0.2, 1.8, 0.9, 1.6, 0.1, 0.5, -0.2]]
        second_one = [[4.0, 2.0, 0.0, 1.0, 1.0, 1.8, 1.2, 0.1, 0.1]]
        second_three = [
            *second_one,
            [5.5, 5.0, -0.4, 3.6, 1.7, 1.5, -0.8, 0.0, 0.0],
            [1.0, -4.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ]

        def first_sample_denoising(second_boxes: list[list[float]]) -> Sparse4DDenoisingOutputs:
            gt = gt_batch(
                [torch.tensor(first), torch.tensor(second_boxes)],
                [torch.tensor([0]), torch.zeros(len(second_boxes), dtype=torch.long)],
            )
            head.reset()
            torch.manual_seed(0)
            return forward_frame(head, stages, gt_detections=gt).denoising

        single = first_sample_denoising(second_one)
        padded = first_sample_denoising(second_three)

        # One group of width 2 in case A and of width 6 in case B, the positive and the negative
        # of the first sample sit at 0 and 1, and at 0 and 3
        torch.testing.assert_close(
            padded.classification[0][:, [0, 3]], single.classification[0], atol=1e-5, rtol=0
        )
        torch.testing.assert_close(
            padded.prediction[0][:, [0, 3]], single.prediction[0], atol=1e-5, rtol=0
        )

    def test_denoising_isolation_keeps_real_outputs_identical(self) -> None:
        """
        Input: one frame of two samples, run in eval mode without denoising and in training mode
          with it.
        Expected: the regular outputs match, and the denoising outputs have the group shape.
        """
        head = build_sparse4d_head(
            make_anchor(),
            denoising=DenoisingQueryGenerator(query_budget=12),
            dropout=0.0,
            attn_drop=0.0,
        )
        stages = _build_stages()
        gt = _build_gt_batch()

        with torch.no_grad():
            plain = forward_frame(head.eval(), stages, gt_detections=gt)
            head.reset()
            torch.manual_seed(0)
            denoised = forward_frame(head.train(), stages, gt_detections=gt)

        # The eval step runs the fused attention kernel, hence the float tolerance
        self.assertIsNone(plain.denoising)
        self.assertTrue(torch.allclose(plain.classification, denoised.classification, atol=1e-5))
        self.assertTrue(torch.allclose(plain.prediction, denoised.prediction, atol=1e-5))
        self.assertTrue(torch.allclose(plain.quality, denoised.quality, atol=1e-5))
        self.assertEqual(denoised.denoising.classification.shape, (2, 2, 12, 2))
        self.assertEqual(denoised.denoising.prediction.shape, (2, 2, 12, NORMALIZED_BOX3D_DIM))

    def test_denoising_loss_terms(self) -> None:
        """
        Input: one training frame of two samples with three boxes in total and denoising.
        Expected: the denoising terms of the first and the last layer are finite and positive, nine
          positive denoising queries are counted, the total includes the denoising terms, and the
          anchors get a gradient.
        """
        head = build_sparse4d_head(
            make_anchor(), denoising=DenoisingQueryGenerator(query_budget=12)
        )
        gt = _build_gt_batch()

        torch.manual_seed(0)
        outputs = forward_frame(head, _build_stages(), gt_detections=gt)
        losses = head_loss(head, outputs, gt, [0, 1])

        for prefix in ("layer_0", "layer_-1"):
            self.assertTrue(torch.isfinite(losses[f"{prefix}_loss_dn_cls"]))
            self.assertTrue(torch.isfinite(losses[f"{prefix}_loss_dn_bbox"]))
            self.assertGreater(losses[f"{prefix}_loss_dn_bbox"], 0.0)
        # 3 groups x 3 boxes in the batch = 9 positive denoising queries.
        self.assertEqual(losses["dn_num_pos"], 9.0)
        dn_sum = sum(value for key, value in losses.items() if "loss_dn" in key)
        self.assertGreater(losses["loss"], dn_sum)

        losses.pop("loss").backward()
        self.assertIsNotNone(head.instance_bank.anchor.anchors.grad)

    def test_a_negative_denoising_query_skips_the_unannotated_class(self) -> None:
        """
        Input: denoising queries of a batch whose second sample does not annotate class 0.
        Expected: the negatives of that sample get no gradient toward class 0, its positives and the
        negatives of the first sample do.
        """
        head = build_sparse4d_head(
            make_anchor(), denoising=DenoisingQueryGenerator(query_budget=12)
        )
        gt = _build_gt_batch()
        torch.manual_seed(0)
        outputs = forward_frame(head, _build_stages(), gt_detections=gt)
        annotated = torch.tensor([[True, True], [False, True]])

        loss = head_loss(head, outputs, gt, [0, 1], annotated)["layer_-1_loss_dn_cls"]
        gradient = torch.autograd.grad(loss, outputs.denoising.classification)[0][:, -1, :, 0]

        denoising = outputs.denoising
        positive = denoising.cls_targets.sum(dim=-1) > 0
        negative = ~positive & (denoising.cls_weights > 0)
        self.assertTrue(negative[1].any())
        self.assertTrue((gradient[1][negative[1]] == 0).all())
        self.assertTrue((gradient[1][positive[1]] != 0).all())
        self.assertTrue((gradient[0][negative[0]] != 0).all())

    def test_a_batch_without_boxes_reports_zero_denoising_terms(self) -> None:
        """
        Input: a training step whose samples carry no box, and a step of the same head with boxes.
        Expected: an empty denoising group with zero terms, and the same loss terms as the step
          with boxes.
        """
        head = build_sparse4d_head(
            make_anchor(), denoising=DenoisingQueryGenerator(query_budget=12)
        )
        gt = gt_batch([torch.zeros((0, 9))] * 2, [torch.zeros((0,), dtype=torch.long)] * 2)

        outputs = forward_frame(head, _build_stages(), gt_detections=gt)
        losses = head_loss(head, outputs, gt, [0, 1])

        self.assertEqual(outputs.denoising.classification.shape[2], 0)
        self.assertEqual(losses["layer_-1_loss_dn_cls"], 0.0)
        self.assertEqual(losses["layer_-1_loss_dn_bbox"], 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))

        boxed = build_sparse4d_head(
            make_anchor(), denoising=DenoisingQueryGenerator(query_budget=12)
        )
        boxes = _build_gt_batch()
        boxed_losses = head_loss(
            boxed, forward_frame(boxed, _build_stages(), gt_detections=boxes), boxes, [0, 1]
        )
        self.assertEqual(list(losses), list(boxed_losses))

    def test_denoising_runs_with_temporal_memory(self) -> None:
        """
        Input: two frames of one scene per lane with denoising and temporal instances.
        Expected: both losses are finite and backpropagate, both lanes keep their stream, and the
          cached state holds regular queries only.
        """
        head = build_sparse4d_head(
            make_anchor(), num_temp_instances=2, denoising=DenoisingQueryGenerator(query_budget=12)
        )
        gt = _build_gt_batch()

        for frame_index in range(2):
            outputs = forward_frame(head, _build_stages(), 10.0 + 0.1 * frame_index, gt)
            losses = head_loss(head, outputs, gt, [0, 1])
            self.assertIsNotNone(outputs.denoising)
            self.assertTrue(torch.isfinite(losses["loss"]))
            losses["loss"].backward()

        # The temporal state holds regular queries only, never the denoising tail
        self.assertEqual(head.instance_bank.lane_continues.tolist(), [True, True])
        self.assertEqual(head.instance_bank._cached_feature.shape, (2, 2, 32))
        self.assertLess(
            int(head.instance_bank._cached_query_index.max()), head.instance_bank.num_anchor
        )

    def test_denoising_refuses_settings_that_do_not_go_together(self) -> None:
        """
        Input: one invalid setting at a time, from the query budget to the noise half ranges.
        Expected: each setting raises a ValueError that names it.
        """
        cases = [
            ({"query_budget": 0}, "query_budget must be positive"),
            ({"noise_center": 0.0}, "0 < noise_center < noise_center_neg"),
            ({"noise_center": 1.0, "noise_center_neg": 0.5}, "0 < noise_center < noise_center_neg"),
            ({"noise_size": -0.1}, "half ranges must be non-negative"),
            ({"noise_yaw": -0.1}, "half ranges must be non-negative"),
            ({"noise_velocity": -0.1}, "half ranges must be non-negative"),
        ]
        for overrides, match in cases:
            settings = {"query_budget": 12, **overrides}
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, match):
                DenoisingQueryGenerator(**settings)

    def test_denoising_refuses_a_non_finite_velocity(self) -> None:
        """
        Input: ground truth with an infinite velocity, which would noise into non-finite anchors.
        Expected: the builder raises and names BBoxesPhysicalFilter.
        """
        gt_boxes, gt_labels = _build_gt()
        gt_boxes[1][0, 7] = float("inf")
        with self.assertRaisesRegex(ValueError, "BBoxesPhysicalFilter"):
            DenoisingQueryGenerator(query_budget=12, **_NOISE_KWARGS)(
                gt_boxes,
                gt_labels,
                num_query=8,
                num_classes=2,
                reg_weights=_REG_WEIGHTS,
            )
