# Copyright (c) Horizon Robotics. All rights reserved.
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

"""Ground truth of the Sparse4D head, padded and encoded for matching and losses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from jaxtyping import Float, Float32, Int64, Integer

from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    normalize_boxes3d,
)


class EncodedGroundTruth(NamedTuple):
    """Ground truth of one sample in anchor space.

    Attributes:
        anchor: Anchor state targets.
        labels: Class indices.
    """

    anchor: Float[torch.Tensor, "num_gt_boxes anchor_dim"]
    labels: Int64[torch.Tensor, " num_gt_boxes"]


class MatchingGroundTruth(NamedTuple):
    """Ground truth of a batch padded to the most boxes of a sample, as the matching reads it.

    Attributes:
        anchor: Anchor state targets, zeros for padding.
        labels: Class indices, -1 for padding.
        num_boxes: Boxes of every sample.
        instance_ids: Instance id of every box of every sample, on the host.
    """

    anchor: Float32[torch.Tensor, "batch_size max_num_gt_boxes anchor_dim"]
    labels: Int64[torch.Tensor, "batch_size max_num_gt_boxes"]
    num_boxes: list[int]
    instance_ids: list[Int64[np.ndarray, " _num_gt_boxes"]]


def pad_ground_truth(
    ground_truth: Sequence[EncodedGroundTruth],
    instance_ids: Sequence[Int64[torch.Tensor, " _num_gt_boxes"]],
    device: torch.device,
) -> MatchingGroundTruth:
    """Pad the encoded ground truth of every sample into batch tensors for the matching.

    Args:
        ground_truth: Encoded ground truth of every sample.
        instance_ids: Instance id of every ground truth box of every sample.
        device: Device of the padded tensors.

    Returns:
        The padded ground truth, with the instance ids copied to the host once.
    """
    num_boxes = [sample_gt.labels.shape[0] for sample_gt in ground_truth]
    shape = (len(ground_truth), max(num_boxes, default=0))
    anchor = torch.zeros((*shape, NORMALIZED_BOX3D_DIM), dtype=torch.float32, device=device)
    labels = torch.full(shape, -1, dtype=torch.long, device=device)
    for sample_index, (sample_gt, count) in enumerate(zip(ground_truth, num_boxes, strict=True)):
        anchor[sample_index, :count] = sample_gt.anchor
        labels[sample_index, :count] = sample_gt.labels
    # The empty leading tensor keeps a batch without samples valid
    host_ids = (
        torch.cat(
            [
                torch.zeros(0, dtype=torch.long, device=device),
                *(ids.to(device) for ids in instance_ids),
            ]
        )
        .cpu()
        .numpy()
    )
    offsets = np.cumsum([0, *num_boxes])
    return MatchingGroundTruth(
        anchor=anchor,
        labels=labels,
        num_boxes=num_boxes,
        instance_ids=[host_ids[start:end] for start, end in zip(offsets[:-1], offsets[1:])],
    )


def encode_ground_truth(
    boxes: Sequence[Float[torch.Tensor, "_num_gt_boxes box_dim"]],
    labels: Sequence[Integer[torch.Tensor, " _num_gt_boxes"]],
    device: torch.device,
    dtype: torch.dtype,
) -> list[EncodedGroundTruth]:
    """Encode the ground truth of every sample into anchor space.

    Every channel is regressed, so every box needs a finite state. The records store a
    non-finite velocity for a box whose velocity is not annotated, which means it stands still,
    and ``BBoxesPhysicalFilter`` sets it to zero before the batch reaches the head. One check
    covers the boxes of every sample, so the host waits for the GPU once.

    Args:
        boxes: Ground truth boxes ``(M, >=9)`` of every sample in the repository layout.
        labels: Ground truth class indices ``(M,)`` of every sample.
        device: Device of the encoded tensors.
        dtype: Floating point type of the encoded tensors.

    Returns:
        The encoded ground truth of every sample.

    Raises:
        ValueError: If a box has a non-finite center, yaw or velocity or a non-positive size.
    """
    boxes = [sample_boxes.to(device=device, dtype=dtype) for sample_boxes in boxes]
    anchors = [normalize_boxes3d(sample_boxes[:, :9]) for sample_boxes in boxes]
    # The empty leading tensor keeps a batch without samples valid. The anchors hold the log of
    # every size, so a zero or negative size fails the check as well.
    encoded = torch.cat(
        [torch.zeros((0, NORMALIZED_BOX3D_DIM), dtype=dtype, device=device), *anchors]
    )
    if not bool(torch.isfinite(encoded).all()):
        raise ValueError(
            "Every ground truth box needs a finite center, size, yaw and velocity and a positive "
            "size, compose BBoxesPhysicalFilter into the pipeline to set an unannotated velocity "
            "to zero."
        )
    return [
        EncodedGroundTruth(
            anchor=anchor,
            labels=sample_labels.to(device=device, dtype=torch.long),
        )
        for anchor, sample_labels in zip(anchors, labels, strict=True)
    ]
