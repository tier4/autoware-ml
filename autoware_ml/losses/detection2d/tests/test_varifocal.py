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

"""Unit tests for VarifocalLoss."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from autoware_ml.losses.detection2d.varifocal import VarifocalLoss


class TestVarifocalLoss(unittest.TestCase):
    """The varifocal loss of RT-DETR."""

    def test_every_term_follows_the_rt_detr_formula(self) -> None:
        """Test that every score costs its weighted cross-entropy as RT-DETR computes it.

        Input: four queries over three classes with random logits: positives of classes 0 and
        2 with IoUs 0.6 and 0, one background by the class count and one by a negative label;
        alpha 0.75, gamma 2 and a normalizer of 2.
        Expected: on the class of a positive, the cross-entropy toward its IoU weighted by the
        IoU, so the positive with IoU 0 costs nothing there; on every other score, the
        cross-entropy toward 0 weighted by 0.75 * sigmoid(logit)^2; the sum divided by 2.
        Check: the loss against the terms computed score by score.
        """
        logits = torch.randn(4, 3, generator=torch.Generator().manual_seed(0)) * 3
        labels = torch.tensor([0, 3, 2, -1])
        ious = torch.tensor([0.6, 0.9, 0.0, 0.5])
        expected = logits.new_zeros(())
        for row in range(4):
            for column in range(3):
                logit = logits[row, column]
                if labels[row] == column:
                    target, weight = ious[row], ious[row]
                else:
                    target, weight = logit.new_tensor(0.0), 0.75 * logit.sigmoid() ** 2
                expected = expected + weight * F.binary_cross_entropy_with_logits(logit, target)

        loss = VarifocalLoss(alpha=0.75, gamma=2.0)(logits, labels, ious, avg_factor=2.0)

        torch.testing.assert_close(loss, expected / 2.0)

    def test_the_background_weight_is_a_constant_of_the_step(self) -> None:
        """Test that the background weight passes no gradient to the logits.

        Input: one positive and one background query with logits that require gradients.
        Expected: the gradient of the logits is that of the cross-entropy weighted by a
        detached ``alpha * sigmoid(logit)^gamma``, as in RT-DETR, not one that also
        differentiates the weight.
        Check: the gradient of the logits against autograd of the formula with a detached
        weight.
        """
        logits = torch.tensor([[1.5, -0.5], [0.3, 2.0]], requires_grad=True)

        VarifocalLoss()(logits, torch.tensor([1, -1]), torch.tensor([0.7, 0.0]), 1.0).backward()

        reference = logits.detach().clone().requires_grad_(True)
        one_hot = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
        targets = one_hot * 0.7
        weights = 0.75 * reference.sigmoid().detach() ** 2 * (1 - one_hot) + targets
        F.binary_cross_entropy_with_logits(
            reference, targets, weight=weights, reduction="sum"
        ).backward()
        torch.testing.assert_close(logits.grad, reference.grad)

    def test_rejects_inputs_other_than_float32(self) -> None:
        """Test that half-precision logits and IoUs are refused.

        Input: bfloat16 logits with float32 IoUs, and float32 logits with bfloat16 IoUs.
        Expected: each is refused, as the IoU targets and the background weights lose precision
        in half precision.
        Check: a ValueError is raised for each.
        """
        logits = torch.zeros(2, 3)
        labels = torch.tensor([0, 3])
        ious = torch.ones(2)
        for logits_dtype, ious_dtype in (
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16),
        ):
            with (
                self.subTest(logits=logits_dtype, ious=ious_dtype),
                self.assertRaises(ValueError),
            ):
                VarifocalLoss()(logits.to(logits_dtype), labels, ious.to(ious_dtype), 1.0)
