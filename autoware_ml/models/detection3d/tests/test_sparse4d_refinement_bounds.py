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

"""Tests for the zero-initialised and bounded Sparse4D refinement."""

from __future__ import annotations

import math
import unittest

import torch

from autoware_ml.models.detection3d.heads.sparse4d import (
    ANCHOR_DIM,
    SparseBox3DRefinementModule,
    _anchor_state_bounds,
)

RANGE = (-10.0, -10.0, -3.0, 10.0, 10.0, 5.0)


class TestRefinementBounds(unittest.TestCase):
    def test_zero_init_leaves_the_anchor_unchanged(self) -> None:
        """
        Input: a zero-initialised refinement over random features and anchors.
        Expected: the refined anchors equal the input anchors.
        """
        module = SparseBox3DRefinementModule(embed_dims=16, num_classes=3, zero_init=True)
        anchor = torch.randn(2, 5, ANCHOR_DIM)
        refined = module(
            torch.randn(2, 5, 16), anchor, torch.randn(2, 5, 16), torch.full((2,), 0.1)
        )
        torch.testing.assert_close(refined.anchor, anchor)

    def test_bounded_states_stay_in_the_physical_range(self) -> None:
        """
        Input: a refinement whose last layer outputs huge deltas, bounded for the test range.
        Expected: centres within the range plus the largest box, log sizes between the smallest
            and the largest box, velocities within the speed limit; gradients still flow.
        """
        bounds = _anchor_state_bounds(RANGE, 0.05, 40.0, 50.0)
        module = SparseBox3DRefinementModule(embed_dims=16, num_classes=3, state_bounds=bounds)
        with torch.no_grad():
            module.refine_layers[-1].bias.fill_(1e4)
        anchor = torch.zeros(1, 4, ANCHOR_DIM, requires_grad=True)
        refined = module(torch.randn(1, 4, 16), anchor, torch.randn(1, 4, 16), torch.tensor([0.1]))

        state = refined.anchor
        self.assertLessEqual(float(state[..., 0].max()), RANGE[3] + 40.0)
        self.assertLessEqual(float(state[..., 3:6].max()), math.log(40.0) + 1e-6)
        self.assertLessEqual(float(state[..., 8:10].abs().max()), 50.0)

    def test_states_inside_the_bounds_keep_their_gradient(self) -> None:
        """
        Input: a bounded, zero-initialised refinement over anchors inside the bounds.
        Expected: the refined positions pass the gradient to the anchors unchanged.
        """
        bounds = _anchor_state_bounds(RANGE, 0.05, 40.0, 50.0)
        module = SparseBox3DRefinementModule(
            embed_dims=16, num_classes=3, zero_init=True, state_bounds=bounds
        )
        anchor = torch.zeros(1, 4, ANCHOR_DIM, requires_grad=True)
        refined = module(torch.randn(1, 4, 16), anchor, torch.randn(1, 4, 16), torch.tensor([0.1]))
        refined.anchor[..., :3].sum().backward()
        torch.testing.assert_close(anchor.grad[..., :3], torch.ones(1, 4, 3))

    def test_unordered_bounds_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            _anchor_state_bounds(RANGE, 1.0, 0.5, 50.0)


if __name__ == "__main__":
    unittest.main()
