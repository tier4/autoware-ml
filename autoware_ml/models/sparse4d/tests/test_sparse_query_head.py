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

import torch

from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import POINT_CLOUD_RANGE
from autoware_ml.models.sparse4d.sparse4d_head import (
    BEVDeformableAggregation,
    Refinement,
    SparseBox3DEncoder,
    SparseBox3DKeyPointsGenerator,
    SparseBox3DRefinementModule,
    SparseQueryHead,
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


if __name__ == "__main__":
    unittest.main()
