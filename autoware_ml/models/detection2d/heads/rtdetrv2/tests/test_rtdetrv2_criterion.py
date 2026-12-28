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

"""Unit tests for the losses of the RT-DETRv2 head."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.detection2d.head_outputs import (
    RTDETRv2DenoisingOutputs,
    RTDETRv2HeadOutputs,
)
from autoware_ml.models.detection2d.heads.rtdetrv2.tests.test_rtdetrv2_head import (
    TestRTDETRv2Head,
)


class TestRTDETRv2Criterion(unittest.TestCase):
    """The losses RTDETRv2Head.loss computes with RTDETRv2Criterion."""

    def test_losses_match_the_official_criterion(self) -> None:
        """Test that the losses reproduce those of the official criterion and matcher.

        Input: the head of the official-output test in training on three images with 3, 0
        and 1 boxes, seed 3 for the denoising noise.
        Expected: the 21 weighted losses that ``RTDETRCriterionv2`` with ``HungarianMatcher`` of
        lyuwenyu/RT-DETR@df2a96c gives for the same outputs, with the official config:
        matching costs 2, 5 and 2 with alpha 0.25, varifocal alpha 0.75, loss weights 1, 5
        and 2; the last layer, the two earlier layers, the query selection and the
        denoising queries of the three layers, the image without boxes included.
        Check: the loss names and values, to 1e-6.
        """
        head = TestRTDETRv2Head._perturbed_head().train()
        gt_labels, gt_boxes, num_valid_boxes = TestRTDETRv2Head._ground_truth((3, 0, 1))
        torch.manual_seed(3)
        outputs = head(TestRTDETRv2Head._feats(batch_size=3), gt_labels, gt_boxes, num_valid_boxes)
        official = {
            "loss_bbox": 2.01408052444458,
            "loss_bbox_aux_0": 2.076575994491577,
            "loss_bbox_aux_1": 2.129635810852051,
            "loss_bbox_dn_0": 1.0607421398162842,
            "loss_bbox_dn_1": 1.1822001934051514,
            "loss_bbox_dn_2": 0.9070740938186646,
            "loss_bbox_enc_0": 1.9336605072021484,
            "loss_giou": 2.6584572792053223,
            "loss_giou_aux_0": 2.627852201461792,
            "loss_giou_aux_1": 2.6097617149353027,
            "loss_giou_dn_0": 2.006885528564453,
            "loss_giou_dn_1": 2.201097011566162,
            "loss_giou_dn_2": 1.6082892417907715,
            "loss_giou_enc_0": 2.637009382247925,
            "loss_vfl": 0.01605505309998989,
            "loss_vfl_aux_0": 0.018533486872911453,
            "loss_vfl_aux_1": 0.01358499750494957,
            "loss_vfl_dn_0": 0.2746495008468628,
            "loss_vfl_dn_1": 0.1287773847579956,
            "loss_vfl_dn_2": 0.6292399764060974,
            "loss_vfl_enc_0": 0.001229134970344603,
        }

        losses = head.loss(outputs, gt_labels, gt_boxes, num_valid_boxes)

        self.assertEqual(sorted(losses), sorted(official))
        for name, value in official.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(losses[name].item(), value, delta=1e-6)

    def test_loss_rejects_counts_other_than_those_of_forward(self) -> None:
        """Test that the loss refuses box counts the outputs were not built from.

        Input: a head in training run with 3 and 1 boxes, scored with the counts 1 and 1,
        and with the counts 3 and 6 on ground truth 5 columns wide.
        Expected: a ValueError naming the image and both counts for the first, and one
        naming the counts and the width for the second, instead of losses that push the
        denoising queries of a dropped box to background while still regressing them to it.
        Check: the raised errors and their messages.
        """
        head = TestRTDETRv2Head._head().train()
        gt_labels, gt_boxes, num_valid_boxes = TestRTDETRv2Head._ground_truth((3, 1))
        outputs = head(TestRTDETRv2Head._feats(), gt_labels, gt_boxes, num_valid_boxes)

        with self.assertRaisesRegex(ValueError, "Image 0 has 12 .* 4 groups, but 1 valid"):
            head.loss(outputs, gt_labels, gt_boxes, torch.tensor([1, 1], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, r"\[3, 6\] exceeds the 5 columns"):
            head.loss(outputs, gt_labels, gt_boxes, torch.tensor([3, 6], dtype=torch.int32))

    def test_loss_ignores_the_values_of_the_padded_boxes(self) -> None:
        """Test that the padded boxes take no part in the losses, whatever their values.

        Input: the outputs of a head in training on three images with 3, 0 and 1 boxes,
        scored once with zero padding and once with NaN padding.
        Expected: the same finite losses, as the background queries of the image without
        boxes gather a padded box.
        Check: every loss of the NaN padding against that of the zero padding, exactly.
        """
        head = TestRTDETRv2Head._head().train()
        gt_labels, gt_boxes, num_valid_boxes = TestRTDETRv2Head._ground_truth((3, 0, 1))
        outputs = head(TestRTDETRv2Head._feats(batch_size=3), gt_labels, gt_boxes, num_valid_boxes)
        nan_boxes = gt_boxes.clone()
        nan_boxes[torch.arange(gt_boxes.shape[1]) >= num_valid_boxes.unsqueeze(1)] = torch.nan

        zero_padded = head.loss(outputs, gt_labels, gt_boxes, num_valid_boxes)
        nan_padded = head.loss(outputs, gt_labels, nan_boxes, num_valid_boxes)

        for name, value in zero_padded.items():
            with self.subTest(name=name):
                self.assertTrue(torch.isfinite(nan_padded[name]))
                torch.testing.assert_close(nan_padded[name], value, rtol=0, atol=0)

    def test_loss_without_boxes_trains_the_background_only(self) -> None:
        """Test that a batch without boxes gives finite losses that reach every parameter.

        Input: a head in training on two images without boxes, once with the padded
        ground truth two columns wide and once with no column at all.
        Expected: the box losses are 0 and the varifocal losses positive, as every score is
        pushed toward 0, and the backward pass gives every parameter a gradient, so ranks with
        and without boxes take part in the same gradient reduction.
        Check: the loss values and the presence of every gradient.
        """
        for width in (2, 0):
            with self.subTest(width=width):
                head = TestRTDETRv2Head._head().train()
                gt_labels = torch.full((2, width), -1, dtype=torch.int32)
                gt_boxes = torch.zeros(2, width, 4)
                num_valid_boxes = torch.zeros(2, dtype=torch.int32)

                losses = head.loss(
                    head(TestRTDETRv2Head._feats(), gt_labels, gt_boxes, num_valid_boxes),
                    gt_labels,
                    gt_boxes,
                    num_valid_boxes,
                )
                sum(losses.values()).backward()

                for name, value in losses.items():
                    if name.startswith("loss_vfl"):
                        self.assertGreater(value.item(), 0.0, name)
                    else:
                        self.assertEqual(value.item(), 0.0, name)
                for name, parameter in head.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)

    def test_inference_loss_covers_the_returned_layer_only(self) -> None:
        """Test that the loss of inference outputs covers the one layer they hold.

        Input: a head at inference, which returns the eval_idx layer only, and the ground
        truth.
        Expected: the three losses of that layer, without suffix, and no others.
        Check: the loss names.
        """
        head = TestRTDETRv2Head._head().eval()
        gt_labels, gt_boxes, num_valid_boxes = TestRTDETRv2Head._ground_truth()

        with torch.no_grad():
            losses = head.loss(
                head(TestRTDETRv2Head._feats()), gt_labels, gt_boxes, num_valid_boxes
            )

        self.assertEqual(sorted(losses), ["loss_bbox", "loss_giou", "loss_vfl"])

    def test_loss_under_autocast_is_the_float32_loss_of_the_same_outputs(self) -> None:
        """Test that the losses of half-precision outputs are computed in float32.

        Input: the head in training under bfloat16 autocast, as training runs it, and the
        same outputs cast to float32.
        Expected: float32 losses equal to those of the float32 copies of the outputs, since the
        matching and the losses cast the outputs before any arithmetic.
        Check: the dtype of every loss and its value against the float32 copies, to 1e-6.
        """
        head = TestRTDETRv2Head._head().train()
        gt_labels, gt_boxes, num_valid_boxes = TestRTDETRv2Head._ground_truth()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = head(TestRTDETRv2Head._feats(), gt_labels, gt_boxes, num_valid_boxes)
            losses = head.loss(outputs, gt_labels, gt_boxes, num_valid_boxes)
        denoising = outputs.denoising
        copies = RTDETRv2HeadOutputs(
            all_cls_scores=outputs.all_cls_scores.float(),
            all_bbox_preds=outputs.all_bbox_preds.float(),
            encoder_cls_scores=outputs.encoder_cls_scores.float(),
            encoder_bbox_preds=outputs.encoder_bbox_preds.float(),
            denoising=RTDETRv2DenoisingOutputs(
                cls_scores=denoising.cls_scores.float(),
                bbox_preds=denoising.bbox_preds.float(),
                positive_indices=denoising.positive_indices,
                num_groups=denoising.num_groups,
            ),
        )

        expected = head.loss(copies, gt_labels, gt_boxes, num_valid_boxes)

        self.assertEqual(outputs.all_cls_scores.dtype, torch.bfloat16)
        for name, value in losses.items():
            with self.subTest(name=name):
                self.assertEqual(value.dtype, torch.float32)
                self.assertAlmostEqual(value.item(), expected[name].item(), delta=1e-6)


if __name__ == "__main__":
    unittest.main()
