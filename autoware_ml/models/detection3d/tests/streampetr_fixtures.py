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

"""Shared test fixtures for the StreamPETR head."""

from __future__ import annotations

from collections.abc import Sequence

from jaxtyping import Float, Int64
import torch
from torch.nn.utils.rnn import pad_sequence

from autoware_ml.models.detection3d.heads.streampetr import StreamPETRHead
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.detection3d.task_modules.bbox_coders import NMSFreeBBoxCoder3D
from autoware_ml.models.detection3d.task_modules.match_costs import (
    BBox3DL1Cost,
    ClassificationCost,
    IoU3DCost,
)

NUM_QUERIES = 16
NUM_LAYERS = 2
SCALAR = 2
POINT_CLOUD_RANGE = [-10.0, -10.0, -5.0, 10.0, 10.0, 5.0]


def build_streampetr_head(class_names: Sequence[str]) -> StreamPETRHead:
    """Build a small training head with denoising queries on a fixed seed.

    Args:
        class_names: Classes of the head.

    Returns:
        The head, with ``NUM_QUERIES`` queries, ``NUM_LAYERS`` decoder layers and ``SCALAR``
        denoising groups over ``POINT_CLOUD_RANGE``.
    """
    torch.manual_seed(0)
    return StreamPETRHead(
        class_names=list(class_names),
        in_channels=32,
        hidden_dim=32,
        num_queries=NUM_QUERIES,
        num_decoder_layers=NUM_LAYERS,
        num_heads=4,
        feedforward_channels=64,
        memory_len=16,
        topk_proposals=4,
        num_propagated=4,
        with_dn=True,
        depth_num=8,
        position_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
        scalar=SCALAR,
        noise_scale=0.5,
        split=0.5,
        bbox_coder=NMSFreeBBoxCoder3D(
            pc_range=POINT_CLOUD_RANGE,
            post_center_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
            score_threshold=0.01,
            max_num=8,
        ),
        assigner=HungarianAssigner3D(
            cls_cost=ClassificationCost(weight=2.0),
            reg_cost=BBox3DL1Cost(weight=0.25),
            iou_cost=IoU3DCost(weight=0.0),
            point_cloud_range=POINT_CLOUD_RANGE,
        ),
        point_cloud_range=POINT_CLOUD_RANGE,
        code_weights=[2.0, 2.0] + [1.0] * 8,
    ).train()


def pad_ground_truth(
    gt_boxes: Sequence[Float[torch.Tensor, "num_boxes 9"]],
    gt_labels: Sequence[Int64[torch.Tensor, " num_boxes"]],
) -> tuple[
    Float[torch.Tensor, "batch_size max_num_boxes 9"],
    Int64[torch.Tensor, "batch_size max_num_boxes"],
    Int64[torch.Tensor, " batch_size"],
]:
    """Pad the boxes and labels of every sample as the head takes them.

    Args:
        gt_boxes: Boxes of every sample.
        gt_labels: Labels of every sample.

    Returns:
        The boxes padded with zeros, the labels padded with -1 and the box count of every
        sample.
    """
    return (
        pad_sequence(list(gt_boxes), batch_first=True),
        pad_sequence(list(gt_labels), batch_first=True, padding_value=-1),
        torch.tensor([labels.numel() for labels in gt_labels]),
    )
