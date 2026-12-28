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

"""Unit tests for the FinestLevelRefinedFPN neck."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from autoware_ml.models.common.necks.fpn import FinestLevelRefinedFPN


class TestFinestLevelRefinedFPN(unittest.TestCase):
    """The levels FinestLevelRefinedFPN returns and the one it refines."""

    def test_finest_level_refined_fpn_outputs_match_input_levels_and_channels(self) -> None:
        """Test that the neck returns one map of ``out_channels`` per level, at its resolution.

        Input: a two-level pyramid of 24 and 40 channels at 12 x 20 and 6 x 10.
        Expected: two 16-channel maps at the resolutions of the input levels.
        Check: the number of outputs and their shapes.
        """
        neck = FinestLevelRefinedFPN(in_channels=[24, 40], out_channels=16)
        high = torch.randn(2, 24, 12, 20)
        low = torch.randn(2, 40, 6, 10)
        outputs = neck((high, low))
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0].shape, (2, 16, 12, 20))
        self.assertEqual(outputs[1].shape, (2, 16, 6, 10))

    def test_finest_level_refined_fpn_checkpoint_keys_hold_one_lateral_per_level_and_one_output(
        self,
    ) -> None:
        """Test that the checkpoint keys hold one lateral per level and one output convolution.

        Input: the state dict of a two-level neck.
        Expected: the keys the converted reference checkpoints carry, a lateral convolution per
        level and a single output convolution, in that order.
        Check: the list of state dict keys.
        """
        neck = FinestLevelRefinedFPN(in_channels=[24, 40], out_channels=16)

        self.assertEqual(
            list(neck.state_dict()),
            [
                "lateral_convs.0.weight",
                "lateral_convs.0.bias",
                "lateral_convs.1.weight",
                "lateral_convs.1.bias",
                "fpn_conv.weight",
                "fpn_conv.bias",
            ],
        )

    def test_finest_level_refined_fpn_adds_the_coarse_level_and_refines_the_finest_level_only(
        self,
    ) -> None:
        """Test that the finest output is the 3x3 convolution of the fused map, the coarse is not.

        Input: one-channel levels of 4 x 6 and 2 x 3, unit laterals with the coarse one adding 0.5,
        and a 3x3 output convolution of distinct taps.
        Expected: the coarse output is its lateral; the finest output is the 3x3 convolution of the
        fine lateral plus the nearest-upsampled coarse lateral. The kernel is not an identity, so a
        bypassed or 1x1 output convolution fails the check.
        Check: both outputs against the maps computed by hand, and the finest output against the
        fused map before the output convolution.
        """
        neck = FinestLevelRefinedFPN(in_channels=[1, 1], out_channels=1)
        kernel = torch.arange(1.0, 10.0).reshape(1, 1, 3, 3) / 10.0
        with torch.no_grad():
            for lateral in neck.lateral_convs:
                lateral.weight.fill_(1.0)
                lateral.bias.zero_()
            neck.fpn_conv.weight.copy_(kernel)
            neck.fpn_conv.bias.fill_(0.25)
            neck.lateral_convs[1].bias.fill_(0.5)
        high = torch.randn(1, 1, 4, 6)
        low = torch.randn(1, 1, 2, 3)

        fine, coarse = neck((high, low))

        torch.testing.assert_close(coarse, low + 0.5)
        fused = high + F.interpolate(low + 0.5, size=(4, 6), mode="nearest")
        torch.testing.assert_close(fine, F.conv2d(fused, kernel, torch.tensor([0.25]), padding=1))
        self.assertFalse(torch.allclose(fine, fused))

    def test_finest_level_refined_fpn_rejects_another_number_of_levels(self) -> None:
        """Test that another number of levels than the neck was built for is refused.

        Input: one level for a two-level neck.
        Expected: every level has its own lateral convolution, so the neck refuses the input.
        Check: a ValueError naming both counts.
        """
        neck = FinestLevelRefinedFPN(in_channels=[24, 40], out_channels=16)

        with self.assertRaisesRegex(ValueError, "Expected 2 inputs, got 1"):
            neck((torch.randn(1, 24, 12, 20),))
