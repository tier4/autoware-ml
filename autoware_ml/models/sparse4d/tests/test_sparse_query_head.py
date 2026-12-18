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

import unittest
from unittest import mock

import numpy as np
import torch

from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import POINT_CLOUD_RANGE
from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM
from autoware_ml.models.sparse4d.sparse4d_head import (
    BEVDeformableAggregation,
    InstanceBank,
    Refinement,
    SparseBox3DEncoder,
    SparseBox3DKeyPointsGenerator,
    SparseBox3DRefinementModule,
    SparseQueryHead,
)
from autoware_ml.models.sparse4d.tests.anchor_fixtures import FixedAnchor, fill_anchors
from autoware_ml.models.sparse4d.tests.sparse4d_fixtures import (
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


class _BareHead(SparseQueryHead):
    """The shared decoder with the box blocks and no checks of a head of its own."""

    def __init__(self, **overrides: object) -> None:
        super().__init__()
        kwargs: dict[str, object] = {
            "embed_dims": 32,
            "num_decoder": 2,
            "num_heads": 4,
            "num_groups": 4,
            "feedforward_channels": 64,
            "dropout": 0.0,
            "attn_drop": 0.0,
            "point_cloud_range": POINT_CLOUD_RANGE,
            "grid_size": 1.0,
            "feature_strides": (1,),
            "anchor_encoder": SparseBox3DEncoder(32),
            "kps_generator": lambda: SparseBox3DKeyPointsGenerator(
                embed_dims=32, fix_scale=((0.0, 0.0, 0.0),), num_learnable_pts=1
            ),
            "refine": lambda: SparseBox3DRefinementModule(embed_dims=32, num_classes=2),
            **overrides,
        }
        self._build_decoder(**kwargs)

    def _refine(
        self,
        block_index: int,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        time_interval: torch.Tensor,
    ) -> Refinement:
        return self.refine[block_index](instance_feature, anchor, anchor_embed, time_interval)


class TestSparseQueryHead(unittest.TestCase):
    def test_the_decoder_refuses_a_single_block(self) -> None:
        """A subclass without checks of its own gets the depth check of the shared decoder.

        Input: A decoder of one block, whose outputs would mix the order before and after the
            temporal merge.
        Expected: A ValueError, two blocks build.
        """
        with self.assertRaisesRegex(ValueError, "num_decoder must be at least 2"):
            _BareHead(num_decoder=1)
        self.assertEqual(len(_BareHead(num_decoder=2).refine), 2)

    def test_the_decoder_refuses_a_bev_sampling_without_bev_levels(self) -> None:
        """The BEV sampling of the blocks needs the BEV levels of the frame.

        Input: Blocks with a BEV sampling and no BEV pyramid.
        Expected: A ValueError.
        """
        with self.assertRaisesRegex(ValueError, "BEV levels and the BEV sampling"):
            _BareHead(
                bev_aggregation=lambda: BEVDeformableAggregation(
                    embed_dims=32, channels=32, num_groups=4, num_levels=1, num_points=2
                )
            )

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
        refine = head._refine
        with torch.no_grad():
            reference = head.forward_temporal_export(stages, state)
            with mock.patch.object(
                head, "_refine", lambda *args: refine(*args)._replace(quality=None)
            ):
                outputs = head.forward_temporal_export(stages, state)

        self.assertIsNone(outputs.quality)
        for name in outputs._fields:
            if name != "quality":
                with self.subTest(name=name):
                    self.assertTrue(torch.equal(getattr(outputs, name), getattr(reference, name)))


if __name__ == "__main__":
    unittest.main()
