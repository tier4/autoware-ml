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

"""Denoising queries of the Sparse4D head, noised ground truth boxes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from jaxtyping import Bool, Float, Integer

from autoware_ml.models.common.functional import build_denoising_attention_mask
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth import encode_ground_truth


class Sparse4DDenoisingQueries(NamedTuple):
    """Denoising queries of one batch and their fixed targets.

    Each group holds noised positives followed by displaced negatives.

    Attributes:
        anchor: Noised anchors of the denoising queries.
        cls_targets: One-hot class targets, zero for the negatives.
        box_targets: Anchor state targets of the positives.
        box_weights: Regression weights, zero for the negatives and the padding.
        cls_weights: Classification weights, zero for the padding.
        attn_mask: Isolation mask of the regular and the denoising queries, True blocks.
    """

    anchor: Float[torch.Tensor, "batch_size num_dn_queries anchor_dim"]
    cls_targets: Float[torch.Tensor, "batch_size num_dn_queries num_classes"]
    box_targets: Float[torch.Tensor, "batch_size num_dn_queries anchor_dim"]
    box_weights: Float[torch.Tensor, "batch_size num_dn_queries anchor_dim"]
    cls_weights: Float[torch.Tensor, "batch_size num_dn_queries"]
    attn_mask: Bool[torch.Tensor, "num_all_queries num_all_queries"]


def _signed_uniform(
    shape: tuple[int, ...], low: float, high: float, device: torch.device
) -> Float[torch.Tensor, "..."]:
    """Sample ``sign * U(low, high)`` with an independent random sign per element."""
    magnitude = torch.empty(shape, device=device).uniform_(low, high)
    sign = torch.randint(0, 2, shape, device=device, dtype=torch.float32) * 2.0 - 1.0
    return magnitude * sign


class DenoisingQueryGenerator:
    """Build noised ground truth queries with their targets fixed at construction.

    Every group holds noised positives followed by displaced negatives. The noise is relative to
    the box size. Groups follow the DINO budget ``max(query_budget // (2 * max_gt), 1)``. A batch
    without boxes gets an empty group, so every training step reports the same denoising terms.
    """

    def __init__(
        self,
        *,
        query_budget: int,
        noise_center: float = 0.5,
        noise_center_neg: float = 1.0,
        noise_size: float = 0.2,
        noise_yaw: float = 0.39,
        noise_velocity: float = 1.0,
    ) -> None:
        """Initialize the denoising query generator.

        Args:
            query_budget: Approximate number of denoising queries per sample.
            noise_center: Upper bound of the positive center offset magnitude, as a fraction of
                the box half extent.
            noise_center_neg: Upper bound of the negative center offset magnitude, negatives are
                displaced by ``U(noise_center, noise_center_neg)``.
            noise_size: Half range of the uniform log size jitter.
            noise_yaw: Half range of the uniform heading rotation in radians.
            noise_velocity: Half range of the uniform velocity jitter in m/s.

        Raises:
            ValueError: If the budget is not positive, the center bounds are not increasing or a
                half range is negative.
        """
        if query_budget <= 0:
            raise ValueError(f"query_budget must be positive, got {query_budget}.")
        if not 0.0 < noise_center < noise_center_neg:
            raise ValueError(
                f"Denoising needs 0 < noise_center < noise_center_neg, got {noise_center} and "
                f"{noise_center_neg}."
            )
        if min(noise_size, noise_yaw, noise_velocity) < 0.0:
            raise ValueError("Denoising noise half ranges must be non-negative.")
        self.query_budget = query_budget
        self.noise_center = noise_center
        self.noise_center_neg = noise_center_neg
        self.noise_size = noise_size
        self.noise_yaw = noise_yaw
        self.noise_velocity = noise_velocity

    def _noise_anchors(
        self,
        encoded_gt: Float[torch.Tensor, "num_gt_boxes anchor_dim"],
        num_groups: int,
        center_low: float,
        center_high: float,
    ) -> Float[torch.Tensor, "num_groups num_gt_boxes anchor_dim"]:
        """Corrupt encoded ground truth boxes with noise relative to the box size.

        Args:
            encoded_gt: Clean anchor space boxes ``(M, 10)``.
            num_groups: Number of independent noised copies ``G``.
            center_low: Lower bound of the per axis center offset magnitude.
            center_high: Upper bound of the per axis center offset magnitude.

        Returns:
            Noised anchors ``(G, M, 10)``.
        """
        device = encoded_gt.device
        num_gt = encoded_gt.shape[0]
        noised = encoded_gt[None].repeat(num_groups, 1, 1)
        size = slice(NormalizedBox3DChannel.LOG_LENGTH, NormalizedBox3DChannel.LOG_HEIGHT + 1)
        velocity = slice(NormalizedBox3DChannel.VELOCITY_X, NormalizedBox3DChannel.VELOCITY_Y + 1)

        half_extent = noised[..., size].exp() / 2.0
        units = _signed_uniform((num_groups, num_gt, 3), center_low, center_high, device)
        offsets = units * half_extent
        sin_yaw = noised[..., NormalizedBox3DChannel.SIN_YAW].clone()
        cos_yaw = noised[..., NormalizedBox3DChannel.COS_YAW].clone()
        noised[..., NormalizedBox3DChannel.X] += (
            offsets[..., 0] * cos_yaw - offsets[..., 1] * sin_yaw
        )
        noised[..., NormalizedBox3DChannel.Y] += (
            offsets[..., 0] * sin_yaw + offsets[..., 1] * cos_yaw
        )
        noised[..., NormalizedBox3DChannel.Z] += offsets[..., 2]

        noised[..., size] += _signed_uniform((num_groups, num_gt, 3), 0.0, self.noise_size, device)

        theta = _signed_uniform((num_groups, num_gt), 0.0, self.noise_yaw, device)
        noised[..., NormalizedBox3DChannel.SIN_YAW] = sin_yaw * theta.cos() + cos_yaw * theta.sin()
        noised[..., NormalizedBox3DChannel.COS_YAW] = cos_yaw * theta.cos() - sin_yaw * theta.sin()

        noised[..., velocity] += _signed_uniform(
            (num_groups, num_gt, 2), 0.0, self.noise_velocity, device
        )
        return noised

    @torch.no_grad()
    def __call__(
        self,
        gt_boxes: Sequence[Float[torch.Tensor, "_num_gt_boxes box_dim"]],
        gt_labels: Sequence[Integer[torch.Tensor, " _num_gt_boxes"]],
        *,
        num_query: int,
        num_classes: int,
        reg_weights: Float[torch.Tensor, " anchor_dim"],
    ) -> Sparse4DDenoisingQueries:
        """Build the denoising queries of a batch.

        Args:
            gt_boxes: Ground truth boxes ``(M, >=9)`` of every sample.
            gt_labels: Ground truth labels ``(M,)`` of every sample.
            num_query: Number of regular queries before the denoising tail.
            num_classes: Number of detection classes.
            reg_weights: Regression weight of every anchor channel ``(10,)``, it also gives the
                device and the type of every built tensor.

        Returns:
            The built queries.

        Raises:
            ValueError: If a box has a non-finite center, yaw or velocity or a non-positive size.
        """
        max_gt = max(boxes.shape[0] for boxes in gt_boxes)
        device = reg_weights.device
        group_width = 2 * max_gt
        num_groups = max(self.query_budget // group_width, 1) if group_width else 1
        total = num_groups * group_width
        batch_size = len(gt_boxes)

        anchor = reg_weights.new_zeros((batch_size, total, NORMALIZED_BOX3D_DIM))
        cls_targets = reg_weights.new_zeros((batch_size, total, num_classes), dtype=torch.float32)
        box_targets = reg_weights.new_zeros((batch_size, total, NORMALIZED_BOX3D_DIM))
        box_weights = reg_weights.new_zeros((batch_size, total, NORMALIZED_BOX3D_DIM))
        cls_weights = reg_weights.new_zeros((batch_size, total))

        group_offsets = torch.arange(num_groups, device=device) * group_width
        encoded = encode_ground_truth(gt_boxes, gt_labels, device, reg_weights.dtype)
        for sample_index, ground_truth in enumerate(encoded):
            num_gt = ground_truth.anchor.shape[0]
            if num_gt == 0:
                continue

            positive = self._noise_anchors(ground_truth.anchor, num_groups, 0.0, self.noise_center)
            negative = self._noise_anchors(
                ground_truth.anchor, num_groups, self.noise_center, self.noise_center_neg
            )

            pos_index = (
                group_offsets[:, None] + torch.arange(num_gt, device=device)[None]
            ).reshape(-1)
            neg_index = pos_index + max_gt
            anchor[sample_index, pos_index] = positive.reshape(-1, NORMALIZED_BOX3D_DIM)
            anchor[sample_index, neg_index] = negative.reshape(-1, NORMALIZED_BOX3D_DIM)
            cls_targets[sample_index, pos_index, ground_truth.labels.repeat(num_groups)] = 1.0
            box_targets[sample_index, pos_index] = ground_truth.anchor.repeat(num_groups, 1)
            box_weights[sample_index, pos_index] = reg_weights
            cls_weights[sample_index, pos_index] = 1.0
            cls_weights[sample_index, neg_index] = 1.0

        attn_mask = build_denoising_attention_mask(
            num_query, num_groups, group_width, device, denoising_first=False
        )
        return Sparse4DDenoisingQueries(
            anchor=anchor,
            cls_targets=cls_targets,
            box_targets=box_targets,
            box_weights=box_weights,
            cls_weights=cls_weights,
            attn_mask=attn_mask,
        )
