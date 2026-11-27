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

import pytest
import torch

from autoware_ml.dataclasses.batch.online_map import OnlineMapGTBatch
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.models.sparsedrive.online_map_blocks import (
    PolylineInstanceBank,
    SparsePolylineEncoder,
)
from autoware_ml.models.sparsedrive.online_map_matching import assign_polylines
from autoware_ml.models.sparsedrive.sparse4d_head import (
    SparseBox3DEncoder,
    SparseBox3DKeyPointsGenerator,
)

ROI = (-10.0, -10.0, 10.0, 10.0)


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


@pytest.mark.parametrize("kind", ["box", "polyline"])
def test_anchor_positions_reach_the_encoder_in_fp32_under_autocast(kind: str) -> None:
    """
    Input: anchors around 100 m, where bf16 rounds positions to 0.5 m, under bf16 autocast.
    Expected: the first position layer receives the exact fp32 positions.
    """
    torch.manual_seed(0)
    if kind == "box":
        encoder = SparseBox3DEncoder(16)
        anchor = torch.zeros(2, 10)
        anchor[:, 0] = torch.tensor([100.2, 120.24])
        positions = anchor[:, :3]
    else:
        encoder = SparsePolylineEncoder(16, 2)
        anchor = torch.tensor([[100.2, 0.1, 110.3, 0.2], [100.24, 1.1, 120.2, 1.2]])
        positions = anchor
    received = []
    encoder.pos_fc[0].register_forward_pre_hook(lambda module, args: received.append(args[0]))

    with _bf16():
        encoder(anchor)

    assert received[0].dtype == torch.float32
    assert torch.equal(received[0], positions)


def test_the_map_warp_stays_fp32_under_autocast() -> None:
    """
    Input: cached polylines 50 m away moved by a rotation and a translation, under bf16 autocast.
    Expected: the warped points come out fp32 and equal to the fp32 warp.
    """
    angle = torch.tensor(0.1)
    transform = torch.eye(4)[None]
    transform[0, :2, :2] = torch.tensor(
        [[torch.cos(angle), -torch.sin(angle)], [torch.sin(angle), torch.cos(angle)]]
    )
    transform[0, :2, 3] = torch.tensor([1.25, -0.5])
    anchor = torch.tensor([[[50.03, 10.01, 49.97, 10.02]]])

    reference = PolylineInstanceBank.project_anchor(anchor, torch.zeros(1), transform)
    with _bf16():
        guarded = PolylineInstanceBank.project_anchor(anchor, torch.zeros(1), transform)

    assert guarded.dtype == torch.float32
    torch.testing.assert_close(guarded, reference)


def test_the_map_matcher_rejects_diverged_predictions() -> None:
    """
    Input: one query whose points diverged to NaN and one ground truth line.
    Expected: the matcher raises instead of handing a non-finite cost to the assignment.
    """
    ground_truth = OnlineMapGTBatch(
        points=torch.tensor([[[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]]]),
        labels=torch.tensor([[0]]),
        closed=torch.tensor([[False]]),
        has_map=torch.tensor([True]),
    )

    with pytest.raises(ValueError, match="not finite"):
        assign_polylines(
            torch.zeros(1, 1, 3),
            torch.full((1, 1, 3, 2), float("nan")),
            ground_truth,
            ROI,
            ClassificationCost(),
            line_cost_weight=10.0,
            beta=0.01,
        )
