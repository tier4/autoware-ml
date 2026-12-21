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

"""Reusable box coders for detection3d heads.

This module implements reusable box encoding and decoding logic for 3D
detection heads and deployment paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from collections.abc import Sequence
from typing import NamedTuple

from jaxtyping import Bool, Float32, Int64
import torch

from autoware_ml.types.geometry import Box3DFieldIndex


class ScoreThresholdConfig(NamedTuple):
    """
    Config for the score threshold of one class group.

    Args:
        class_names: Names of the classes in this group.
        score_threshold: Score threshold to keep bboxes of this group.
    """

    class_names: Sequence[str]
    score_threshold: float


class NormalizedBox3DChannel(IntEnum):
    """
    Channel of a 3D box encoded by ``normalize_boxes3d``.

    Attributes:
      X: Center x.
      Y: Center y.
      Z: Center z.
      LOG_LENGTH: Logarithm of the length.
      LOG_WIDTH: Logarithm of the width.
      LOG_HEIGHT: Logarithm of the height.
      SIN_YAW: Sine of the heading.
      COS_YAW: Cosine of the heading.
      VELOCITY_X: Velocity along x in m/s.
      VELOCITY_Y: Velocity along y in m/s.
    """

    X = 0
    Y = 1
    Z = 2
    LOG_LENGTH = 3
    LOG_WIDTH = 4
    LOG_HEIGHT = 5
    SIN_YAW = 6
    COS_YAW = 7
    VELOCITY_X = 8
    VELOCITY_Y = 9


# Channels of an encoded 3D box: center, log size, sine and cosine of the heading, velocity
NORMALIZED_BOX3D_DIM = len(NormalizedBox3DChannel)


def normalize_boxes3d(boxes: Float32[torch.Tensor, " 9"]) -> torch.Tensor:
    """Encode metric 3D boxes into the query-regression space.

    Args:
        boxes: Metric boxes ``[cx, cy, cz, dx, dy, dz, yaw, vx, vy]``.

    Returns:
        Encoded boxes ``[cx, cy, cz, log dx, log dy, log dz, sin, cos, vx, vy]``.
    """
    yaw = boxes[..., Box3DFieldIndex.YAW : Box3DFieldIndex.YAW + 1]
    return torch.cat(
        [
            boxes[..., Box3DFieldIndex.X : Box3DFieldIndex.Z + 1],
            boxes[..., Box3DFieldIndex.LENGTH : Box3DFieldIndex.HEIGHT + 1].log(),
            torch.sin(yaw),
            torch.cos(yaw),
            boxes[..., Box3DFieldIndex.VELOCITY_X : Box3DFieldIndex.VELOCITY_Y + 1],
        ],
        dim=-1,
    )


def denormalize_boxes3d(boxes: Float32[torch.Tensor, " 10"]) -> torch.Tensor:
    """Decode query-regression boxes back into the metric space.

    Args:
        boxes: Encoded boxes ``[cx, cy, cz, log dx, log dy, log dz, sin, cos, vx, vy]``.

    Returns:
        Metric boxes ``[cx, cy, cz, dx, dy, dz, yaw, vx, vy]``.
    """
    channel = NormalizedBox3DChannel
    return torch.cat(
        [
            boxes[..., channel.X : channel.Z + 1],
            boxes[..., channel.LOG_LENGTH : channel.LOG_HEIGHT + 1].exp(),
            torch.atan2(
                boxes[..., channel.SIN_YAW : channel.SIN_YAW + 1],
                boxes[..., channel.COS_YAW : channel.COS_YAW + 1],
            ),
            boxes[..., channel.VELOCITY_X : channel.VELOCITY_Y + 1],
        ],
        dim=-1,
    )


@dataclass
class TransFusionBBoxCoder:
    """Encode and decode boxes for TransFusion-style query heads.

    Attributes:
        pc_range: Point-cloud range used by the detector.
        out_size_factor: BEV downsampling factor between point space and feature space.
        voxel_size: Voxel size along each spatial axis.
        class_names: Ordered class names of the head. The score threshold groups are resolved
            against them, and their length is the number of classes.
        score_threshold_configs: Score threshold groups, each naming the classes it applies to.
            A class may appear in at most one group, classes no group names keep every score.
            ``None`` disables the score filter altogether.
        post_center_range: Optional metric-space range used to filter predictions.
        code_size: Number of regression channels produced by the head.
        class_score_thresholds: One threshold per class, resolved once from
            ``score_threshold_configs`` at construction. ``None`` when the filter is disabled.
    """

    pc_range: list[float]
    out_size_factor: int
    voxel_size: list[float]
    class_names: Sequence[str]
    score_threshold_configs: Sequence[ScoreThresholdConfig] | None
    post_center_range: Sequence[float] | None = None
    code_size: int = 8
    class_score_thresholds: tuple[float, ...] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Resolve the score threshold groups into one threshold per class, once."""
        self.class_score_thresholds = self._resolve_class_score_thresholds()

    def _resolve_class_score_thresholds(self) -> tuple[float, ...] | None:
        """Flatten the class-name groups into a per-class threshold vector.

        Returns:
            One threshold per class in ``class_names`` order, zero for classes no group names,
            or ``None`` when no groups are configured.

        Raises:
            ValueError: If a group names a class that is not in ``class_names``, or a class is
                named by two groups, which would make its threshold ambiguous.
        """
        if self.score_threshold_configs is None:
            return None

        class_thresholds = [0.0] * len(self.class_names)
        # Maps each claimed class to the group that claimed it, so the error can name both.
        claimed_classes: dict[str, int] = {}
        for group_index, group in enumerate(self.score_threshold_configs):
            for class_name in group.class_names:
                if class_name not in self.class_names:
                    raise ValueError(
                        f"TransFusionBBoxCoder score threshold group {group_index} names class "
                        f"{class_name!r}, which is not one of {list(self.class_names)}."
                    )
                if class_name in claimed_classes:
                    raise ValueError(
                        f"TransFusionBBoxCoder class {class_name!r} appears in score threshold "
                        f"groups {claimed_classes[class_name]} and {group_index}, so its "
                        "threshold is ambiguous."
                    )
                claimed_classes[class_name] = group_index
                class_thresholds[self.class_names.index(class_name)] = float(group.score_threshold)
        return tuple(class_thresholds)

    def encode(
        self,
        gt_boxes: Float32[torch.Tensor, "batch_size max_num_boxes 9"],
    ) -> Float32[torch.Tensor, "batch_size max_num_boxes code_size"]:
        """Encode metric-space boxes into normalized regression targets.

        Args:
            gt_boxes: Ground-truth boxes in metric coordinates, where each box is represented as
                (center_x, center_y, center_z, length, width, height, yaw, velocity_x, velocity_y).
                Note that it will also encode invalid boxes (e.g., zero-padded boxes) into
                regression targets, so the caller should mask out invalid boxes if necessary.

        Returns:
            Encoded regression targets aligned with the TransFusion head layout.
        """
        batch_size, max_num_boxes, _ = gt_boxes.shape
        targets = torch.zeros(
            (batch_size, max_num_boxes, self.code_size),
            device=gt_boxes.device,
            dtype=gt_boxes.dtype,
        )
        targets[:, :, 0] = (gt_boxes[:, :, 0] - self.pc_range[0]) / (
            self.out_size_factor * self.voxel_size[0]
        )
        targets[:, :, 1] = (gt_boxes[:, :, 1] - self.pc_range[1]) / (
            self.out_size_factor * self.voxel_size[1]
        )
        dims = gt_boxes[:, :, 3:6]
        log_dims = dims.log()
        targets[:, :, 3] = log_dims[:, :, 0]
        targets[:, :, 4] = log_dims[:, :, 1]
        targets[:, :, 5] = log_dims[:, :, 2]
        # NOTE: gt_bbox is always in gravity center, so it doesn't need to shift
        targets[:, :, 2] = gt_boxes[:, :, 2]
        targets[:, :, 6] = torch.sin(gt_boxes[:, :, 6])
        targets[:, :, 7] = torch.cos(gt_boxes[:, :, 6])
        if self.code_size == 10:
            targets[:, :, 8:10] = gt_boxes[:, :, 7:9]
        return targets

    def decode_heatmaps(
        self,
        heatmaps: Float32[torch.Tensor, "batch_size num_classes num_proposals"],
    ) -> tuple[
        Float32[torch.Tensor, "batch_size num_proposals"],
        Float32[torch.Tensor, "batch_size num_proposals"],
    ]:
        """Decode heatmaps into class predictions and scores.

        Args:
            heatmaps: Class confidence heatmap.
        """
        final_scores, final_preds = heatmaps.max(dim=1)
        return final_scores, final_preds

    def filter_bboxes_center_range(
        self,
        bbox_centers: Float32[torch.Tensor, "batch_size num_proposals 3"],
    ) -> Bool[torch.Tensor, "batch_size num_proposals"]:
        """
        Build a per-proposal keep mask from the detector's post-processing center range.

        The test is axis aligned rather than a distance: a proposal is kept when its center lies
        inside the (x_min, y_min, z_min, x_max, y_max, z_max) box, inclusive at both ends.

        Args:
            bbox_centers: Box centers as (center_x, center_y, center_z).

        Returns:
            True where the proposal's center is inside post_center_range, False otherwise. All
            True when no range is configured.
        """
        batch_size, num_bboxes, _ = bbox_centers.shape
        if self.post_center_range is None:
            return torch.ones(
                (batch_size, num_bboxes), device=bbox_centers.device, dtype=torch.bool
            )
        if len(self.post_center_range) != 6:
            raise ValueError(
                "TransFusionBBoxCoder post_center_range must hold 6 values "
                f"(x_min, y_min, z_min, x_max, y_max, z_max), got {len(self.post_center_range)}."
            )

        # (6,) -> (1, 1, 6) so the minimums and maximums broadcast over batch and proposals.
        center_range = torch.tensor(
            self.post_center_range,
            dtype=bbox_centers.dtype,
            device=bbox_centers.device,
        ).view(1, 1, 6)

        # Reduce over the trailing coordinate axis: x, y and z must all be inside.
        # (batch_size, num_proposals, 3) -> (batch_size, num_proposals)
        keep_masks = (bbox_centers >= center_range[..., :3]).all(dim=-1)
        keep_masks &= (bbox_centers <= center_range[..., 3:]).all(dim=-1)
        return keep_masks

    def filter_bboxes_score(
        self,
        bbox_scores: Float32[torch.Tensor, "batch_size num_proposals"],
        bbox_classes: Int64[torch.Tensor, "batch_size num_proposals"],
    ) -> Bool[torch.Tensor, "batch_size num_proposals"]:
        """
        Build a per-proposal keep mask by comparing each score against its class's threshold.

        The per-class thresholds were resolved at construction, so this is a single lookup by
        predicted class followed by one elementwise comparison over the whole batch, with no loop
        over samples or proposals. It exports as a constant Gather plus a Greater.

        Args:
            bbox_scores: Confidence score for each proposal.
            bbox_classes: Predicted class id for each proposal. Must be a valid class index in
                [0, num_classes), since it indexes the per-class threshold vector.

        Returns:
            True where the proposal's score clears its class threshold, False otherwise. All True
            when no score threshold groups are configured.
        """
        if self.class_score_thresholds is None:
            return torch.ones_like(bbox_scores, dtype=torch.bool)

        # (num_classes,) on the scores' device and dtype.
        class_thresholds = bbox_scores.new_tensor(self.class_score_thresholds)
        # (num_classes,)[(batch_size, num_proposals)] -> (batch_size, num_proposals)
        return bbox_scores > class_thresholds[bbox_classes]

    def decode_boxes(
        self,
        rots: Float32[torch.Tensor, "batch_size 2 num_proposals"],
        dims: Float32[torch.Tensor, "batch_size 3 num_proposals"],
        centers: Float32[torch.Tensor, "batch_size 2 num_proposals"],
        heights: Float32[torch.Tensor, "batch_size 1 num_proposals"],
        vels: Float32[torch.Tensor, "batch_size 2 num_proposals"] | None,
    ) -> Float32[torch.Tensor, "batch_size num_proposals code_size"]:
        """
        Decode regression channels into metric-space boxes, where each box is represented as
        (center_x, center_y, center_z, length, width, height, yaw,  velocity_x, velocity_y).

        Args:
            rots: Rotation channels storing sine and cosine values.
            dims: Log-space box dimensions.
            centers: Predicted BEV center offsets.
            heights: Predicted z of the box gravity center. The channel is regressed as the
                center directly (``encode`` stores the GT gravity center), so no half-height
                shift is applied here or in the runtime nodes.
            vels: Optional velocity channels.

        Returns:
            Decoded boxes in metric coordinates.
        """
        centers = centers.clone()
        dims = dims.clone()
        heights = heights.clone()
        centers[:, 0, :] = (
            centers[:, 0, :] * self.out_size_factor * self.voxel_size[0] + self.pc_range[0]
        )
        centers[:, 1, :] = (
            centers[:, 1, :] * self.out_size_factor * self.voxel_size[1] + self.pc_range[1]
        )
        dims = dims.exp()
        yaw = torch.atan2(rots[:, 0:1, :], rots[:, 1:2, :])
        if vels is None:
            final_boxes = torch.cat([centers, heights, dims, yaw], dim=1)
        else:
            final_boxes = torch.cat([centers, heights, dims, yaw, vels], dim=1)
        return final_boxes.permute(0, 2, 1).contiguous()


@dataclass
class NMSFreeBBoxCoder3D:
    """Decode box predictions for query-based 3D detectors without NMS.

    Attributes:
        pc_range: Point-cloud range used by the detector.
        post_center_range: Optional metric-space range used to filter predictions.
        score_threshold: Optional confidence threshold applied during decoding.
        max_num: Maximum number of predictions retained per sample.
    """

    pc_range: list[float]
    post_center_range: list[float] | None = None
    score_threshold: float | None = None
    max_num: int = 100

    def decode(
        self,
        cls_logits: torch.Tensor,
        box_params: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Decode class logits and box parameters into metric-space predictions.

        Args:
            cls_logits: Classification logits for each query.
            box_params: Box regression outputs for each query.

        Returns:
            Per-sample prediction dictionaries with boxes, scores, and labels.
        """
        batch_predictions: list[dict[str, torch.Tensor]] = []
        center_range = None
        if self.post_center_range is not None:
            center_range = box_params.new_tensor(self.post_center_range)

        for sample_scores, sample_boxes in zip(cls_logits.sigmoid(), box_params):
            flat_scores = sample_scores.flatten()
            topk = min(self.max_num, flat_scores.numel())
            scores, flat_indices = flat_scores.topk(topk)
            labels = flat_indices % sample_scores.shape[1]
            box_indices = flat_indices // sample_scores.shape[1]
            selected_boxes = sample_boxes[box_indices]

            if self.score_threshold is not None:
                keep = scores >= self.score_threshold
                scores = scores[keep]
                labels = labels[keep]
                selected_boxes = selected_boxes[keep]

            metric_boxes = denormalize_boxes3d(selected_boxes)
            if center_range is not None and metric_boxes.numel() > 0:
                keep = (metric_boxes[:, :3] >= center_range[:3]).all(dim=1)
                keep &= (metric_boxes[:, :3] <= center_range[3:]).all(dim=1)
                metric_boxes = metric_boxes[keep]
                scores = scores[keep]
                labels = labels[keep]

            batch_predictions.append({"bboxes": metric_boxes, "scores": scores, "labels": labels})
        return batch_predictions
