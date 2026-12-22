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

"""Tests for the decoder every sparse query head shares."""

from __future__ import annotations

import contextlib
import unittest
from unittest import mock

import numpy as np
import torch

from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.multi.sparse4d.tests.anchor_fixtures import FixedAnchor, fill_anchors
from autoware_ml.models.multi.sparse4d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    make_anchor,
    random_stage,
)


class _StillBank(InstanceBank):
    """A bank whose anchors stay where they are between frames."""

    @staticmethod
    def project_anchor(
        anchor: torch.Tensor, time_interval: torch.Tensor, transform: torch.Tensor
    ) -> torch.Tensor:
        return anchor


def _still_bank(anchors: np.ndarray, anchor_dim: int) -> InstanceBank:
    """A bank of eight queries, two of them temporal, over the given anchors."""
    return fill_anchors(
        _StillBank(
            num_anchor=8,
            embed_dims=32,
            anchor=FixedAnchor(anchors),
            num_temp_instances=2,
            anchor_dim=anchor_dim,
        )
    )


class TestSparseQueryHead(unittest.TestCase):
    def test_the_bank_keeps_anchors_of_its_own_width(self) -> None:
        """The bank state follows the anchor width of the bank, not the box layout.

        Input: A bank of 4 wide anchors over two frames, and a 4 wide bank given box anchors.
        Expected: The temporal anchors are 4 wide and hold the selected queries, the box wide
            anchors are refused.
        """
        bank = _still_bank(np.zeros((8, 4), dtype=np.float32), anchor_dim=4)
        pose = torch.eye(4, dtype=torch.float64)[None]
        bank.get(1, torch.tensor([100.0], dtype=torch.float64), pose, ["scene"])
        anchor = torch.randn(1, 8, 4)
        bank.cache(torch.randn(1, 8, 32), anchor, torch.randn(1, 8, 3), pose)
        state = bank.get(1, torch.tensor([100.1], dtype=torch.float64), pose, ["scene"])

        self.assertEqual(state.temp_anchor.shape, (1, 2, 4))
        torch.testing.assert_close(state.temp_anchor[0], anchor[0, bank.carried_query_index[0]])
        with self.assertRaisesRegex(ValueError, "the bank needs"):
            _still_bank(np.zeros((8, NORMALIZED_BOX3D_DIM), dtype=np.float32), anchor_dim=4)

    def test_a_head_without_quality_exports_no_quality(self) -> None:
        """A refinement without quality leaves the quality out of the exported frame.

        Input: The temporal export of a Sparse4D head, once with its refinement and once with
            the quality of the refinement dropped.
        Expected: No quality output, every other output unchanged.
        """
        head = build_sparse4d_head(make_anchor()).eval()
        stages = [random_stage((8, 8, 4), 6)]
        state = head.temporal_state_export_inputs(torch.device("cpu"))
        with torch.no_grad():
            reference = head.forward_temporal_export(stages, state)
            with contextlib.ExitStack() as stack:
                for block in head.blocks:
                    refine = block.refine.forward
                    stack.enter_context(
                        mock.patch.object(
                            block.refine,
                            "forward",
                            lambda *args, refine=refine: refine(*args)._replace(quality=None),
                        )
                    )
                outputs = head.forward_temporal_export(stages, state)

        self.assertIsNone(outputs.quality)
        for name in outputs._fields:
            if name != "quality":
                with self.subTest(name=name):
                    self.assertTrue(torch.equal(getattr(outputs, name), getattr(reference, name)))


if __name__ == "__main__":
    unittest.main()
