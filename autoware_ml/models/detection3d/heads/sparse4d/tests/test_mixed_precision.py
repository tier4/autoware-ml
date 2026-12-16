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

"""Tests of the fp32 parts the Sparse4D heads keep while they compute in bf16."""

import unittest

import torch

from autoware_ml.models.detection3d.heads.sparse4d.anchor_encoder import SparseBox3DEncoder
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator


class TestMixedPrecision(unittest.TestCase):
    def test_keypoints_are_fp32_from_bf16_features(self) -> None:
        """
        Input: anchors 100 m away and bf16 instance features.
        Expected: the keypoints come out fp32, the fixed ones exact and the learned ones off by the
        bf16 rounding of their offsets only, far below the 0.5 m steps of bf16 at 100 m.
        """
        torch.manual_seed(0)
        generator = SparseBox3DKeyPointsGenerator(
            embed_dims=8, fix_scale=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], num_learnable_pts=2
        )
        anchor = torch.zeros(1, 3, 10)
        anchor[..., 0] = torch.tensor([100.1, 100.2, 100.3])
        anchor[..., 7] = 1.0
        feature = torch.randn(1, 3, 8).bfloat16()

        reference = generator(anchor, feature.float())
        key_points = generator(anchor, feature)

        self.assertEqual(key_points.dtype, torch.float32)
        torch.testing.assert_close(key_points[:, :, :2], reference[:, :, :2])
        torch.testing.assert_close(key_points, reference, atol=1e-2, rtol=0)

    def test_box_positions_reach_the_encoder_in_fp32(self) -> None:
        """
        Input: anchors around 100 m, where bf16 rounds positions to 0.5 m.
        Expected: the first position layer receives the exact fp32 positions and the embedding
        comes out in the bf16 compute dtype.
        """
        torch.manual_seed(0)
        encoder = SparseBox3DEncoder(16)
        anchor = torch.zeros(2, 10)
        anchor[:, 0] = torch.tensor([100.2, 120.24])
        positions = anchor[:, :3]
        received = []
        encoder.pos_fc[0].register_forward_pre_hook(lambda module, args: received.append(args[0]))

        embedding = encoder(anchor)

        self.assertEqual(received[0].dtype, torch.float32)
        self.assertTrue(torch.equal(received[0], positions))
        self.assertEqual(embedding.dtype, torch.bfloat16)
