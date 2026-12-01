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

"""Tests of the fp32 guards the SparseDrive heads keep under bf16 autocast."""

import torch

from autoware_ml.models.sparsedrive.sparse4d_head import (
    SparseBox3DEncoder,
    SparseBox3DKeyPointsGenerator,
)


def _bf16() -> torch.autocast:
    return torch.autocast("cpu", dtype=torch.bfloat16)


def test_keypoints_stay_fp32_under_autocast() -> None:
    """
    Input: anchors 100 m away and bf16 instance features, with and without bf16 autocast.
    Expected: the keypoints come out fp32 and equal to the fp32 ones of the same features.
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
    with _bf16():
        guarded = generator(anchor, feature)

    assert guarded.dtype == torch.float32
    torch.testing.assert_close(guarded, reference)


def test_box_positions_reach_the_encoder_in_fp32_under_autocast() -> None:
    """
    Input: anchors around 100 m, where bf16 rounds positions to 0.5 m, under bf16 autocast.
    Expected: the first position layer receives the exact fp32 positions.
    """
    torch.manual_seed(0)
    encoder = SparseBox3DEncoder(16)
    anchor = torch.zeros(2, 10)
    anchor[:, 0] = torch.tensor([100.2, 120.24])
    positions = anchor[:, :3]
    received = []
    encoder.pos_fc[0].register_forward_pre_hook(lambda module, args: received.append(args[0]))

    with _bf16():
        encoder(anchor)

    assert received[0].dtype == torch.float32
    assert torch.equal(received[0], positions)
