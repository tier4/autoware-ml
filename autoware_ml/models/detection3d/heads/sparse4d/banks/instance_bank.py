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

"""Temporal instance bank carrying the confident Sparse4D instances."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64

from autoware_ml.models.common.anchors import Anchors
from autoware_ml.models.detection3d.task_modules.streaming import (
    StreamContinuity,
    transform_reference_points,
)
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.models.detection3d.heads.sparse4d.banks.bank_state import (
    BankState,
    GatedTemporalState,
    InstanceQueries,
    TemporalSelection,
)
from autoware_ml.models.detection3d.heads.sparse4d.layers import rotate_2d


def _det3x3(matrix: Float[torch.Tensor, "*batch 3 3"]) -> Float[torch.Tensor, "*batch"]:
    """Batched 3x3 determinant from elementary ops, which ONNX and TensorRT support."""
    a, b, c = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    d, e, f = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    g, h, i = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


class InstanceBank(nn.Module):
    """Hold the anchors and propagate confident instances across frames.

    The bank needs scene continuous batch slots, a ``StreamingDataModule`` composed with
    ``/datamodule/streaming@datamodule: default_streaming_datamodule``.
    """

    def __init__(
        self,
        *,
        num_anchor: int,
        embed_dims: int,
        anchor: Anchors,
        num_temp_instances: int,
        default_time_interval: float = 0.1,
        min_time_interval: float = 0.05,
        max_time_interval: float = 2.0,
        confidence_decay: float = 0.36,
    ) -> None:
        """Initialize the instance bank.

        Args:
            num_anchor: Total number of instances per frame.
            embed_dims: Instance feature dimension.
            anchor: Initial anchors ``(num_anchor, 10)``, derived from the data.
            num_temp_instances: Number of instances propagated across frames.
            default_time_interval: Time interval in seconds used without
                temporal history.
            min_time_interval: Smallest frame gap in seconds that keeps the
                cached state of a slot. A shorter gap is not a frame interval,
                the velocity refinement divides by it.
            max_time_interval: Largest frame gap in seconds that keeps the
                cached state of a slot.
            confidence_decay: Decay of the cached instance confidence per
                second, applied as ``confidence_decay ** dt``, so the memory
                horizon does not depend on the frame rate.

        Raises:
            ValueError: If the anchors have another shape, the temporal instances do not fit the
                anchors, the time gate is empty or the confidence decay leaves ``(0, 1]``.
        """
        super().__init__()
        if tuple(anchor.anchors.shape) != (num_anchor, NORMALIZED_BOX3D_DIM):
            raise ValueError(
                f"The anchors have the shape {tuple(anchor.anchors.shape)}, the bank needs "
                f"{(num_anchor, NORMALIZED_BOX3D_DIM)}."
            )
        if not 0 < num_temp_instances < num_anchor:
            raise ValueError(
                f"num_temp_instances must be in (0, num_anchor), got {num_temp_instances} "
                f"with num_anchor={num_anchor}."
            )
        if not 0 < min_time_interval < max_time_interval:
            raise ValueError(
                "The time gate needs 0 < min_time_interval < max_time_interval, got "
                f"{min_time_interval} and {max_time_interval}."
            )
        if not 0 < confidence_decay <= 1:
            raise ValueError(f"confidence_decay must be in (0, 1], got {confidence_decay}.")
        self.num_anchor = num_anchor
        self.embed_dims = embed_dims
        self.num_temp_instances = num_temp_instances
        self.default_time_interval = default_time_interval
        self.min_time_interval = min_time_interval
        self.max_time_interval = max_time_interval
        self.confidence_decay = confidence_decay
        self.stream_continuity = StreamContinuity(
            max_stream_gap=max_time_interval, min_stream_gap=min_time_interval
        )
        self.anchor = anchor
        self.instance_feature = nn.Parameter(
            torch.zeros(num_anchor, embed_dims), requires_grad=False
        )
        self.reset()

    def reset(self) -> None:
        """Drop the cached temporal state of every slot."""
        self.stream_continuity.reset()
        self._cached_feature: (
            Float[torch.Tensor, "batch_size num_temp_instances embed_dims"] | None
        ) = None
        self._cached_anchor: (
            Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"] | None
        ) = None
        self._cached_confidence: Float[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self._cached_pose: Float[torch.Tensor, "batch_size 4 4"] | None = None
        self._slot_valid: Bool[torch.Tensor, " batch_size"] | None = None
        self._temp_time_interval: Float[torch.Tensor, " batch_size"] | None = None
        self._temp_prev_confidence: Float[torch.Tensor, "batch_size num_temp_instances"] | None = (
            None
        )
        self._cached_query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self.carried_query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None

    @property
    def lane_continues(self) -> Bool[torch.Tensor, " batch_size"]:
        """Whether every batch lane continues the stream of its previous frame.

        Raises:
            RuntimeError: If the bank served no frame yet.
        """
        if self._slot_valid is None:
            raise RuntimeError("The lane continuity is known only after get() of the bank.")
        return self._slot_valid

    def fresh_instances(self, batch_size: int) -> InstanceQueries:
        """Instance features and anchors every frame starts from.

        Args:
            batch_size: Number of samples in the batch.

        Returns:
            The instance features and the anchors, broadcast over the batch.
        """
        return InstanceQueries(
            instance_feature=self.instance_feature[None].expand(batch_size, -1, -1),
            anchor=self.anchor.anchors[None].expand(batch_size, -1, -1),
        )

    @staticmethod
    def project_anchor(
        anchor: Float[torch.Tensor, "batch_size num_instances anchor_dim"],
        time_interval: Float[torch.Tensor, " batch_size"],
        transform: Float[torch.Tensor, "batch_size 4 4"],
    ) -> Float[torch.Tensor, "batch_size num_instances anchor_dim"]:
        """Warp cached anchors into the current frame.

        Args:
            anchor: Cached anchors ``(B, K, 10)``.
            time_interval: Frame gaps ``(B,)`` in seconds.
            transform: Frame to frame transforms ``(B, 4, 4)``.

        Returns:
            Warped anchors ``(B, K, 10)``.
        """
        linear = transform[:, :3, :3]

        velocity = anchor[
            ..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1
        ]
        advanced_xy = (
            anchor[..., NormalizedBox3DChannel.X : NormalizedBox3DChannel.Y + 1]
            + velocity * time_interval[:, None, None]
        )
        center = torch.cat(
            [advanced_xy, anchor[..., NormalizedBox3DChannel.Z : NormalizedBox3DChannel.Z + 1]],
            dim=-1,
        )
        # Sums of elementwise products, a float32 matmul follows the global TF32 precision
        center = transform_reference_points(center, transform)

        heading = torch.stack(
            [
                anchor[..., NormalizedBox3DChannel.COS_YAW],
                anchor[..., NormalizedBox3DChannel.SIN_YAW],
            ],
            dim=-1,
        )
        heading = rotate_2d(heading, linear[:, :2, :2])
        heading = F.normalize(heading, dim=-1, eps=1e-6)

        velocity = rotate_2d(velocity, linear[:, :2, :2])

        scale = _det3x3(linear).abs().clamp(min=1e-6) ** (1.0 / 3.0)
        sizes = (
            anchor[..., NormalizedBox3DChannel.LOG_LENGTH : NormalizedBox3DChannel.LOG_HEIGHT + 1]
            + scale.log()[:, None, None]
        )

        return torch.cat([center, sizes, heading[..., 1:2], heading[..., 0:1], velocity], dim=-1)

    @classmethod
    def gate_temporal_state(
        cls,
        feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"],
        confidence: Float[torch.Tensor, "batch_size num_temp_instances"],
        valid: Float[torch.Tensor, " batch_size"],
        time_interval: Float[torch.Tensor, " batch_size"],
        transform: Float[torch.Tensor, "batch_size 4 4"],
    ) -> GatedTemporalState:
        """Warp the cached state into the current frame and zero the slots of restarted lanes.

        Args:
            feature: Cached instance features ``(B, K, C)``.
            anchor: Cached anchors ``(B, K, D)`` in the previous frame.
            confidence: Cached instance confidences ``(B, K)``.
            valid: Continuity gates of the lanes ``(B,)`` in ``{0, 1}``.
            time_interval: Frame gaps ``(B,)`` in seconds.
            transform: Transforms from the previous into the current frame ``(B, 4, 4)``.

        Returns:
            The gated features, the warped anchors and the confidences.
        """
        # Selected, not multiplied, so a restart also drops a non-finite cache
        keep = valid > 0.5
        warped_anchor = cls.project_anchor(anchor, time_interval, transform)
        return GatedTemporalState(
            feature=feature.masked_fill(~keep[:, None, None], 0.0),
            anchor=warped_anchor.masked_fill(~keep[:, None, None], 0.0),
            confidence=confidence.masked_fill(~keep[:, None], 0.0),
        )

    def get(
        self,
        batch_size: int,
        timestamps_seconds: Float[torch.Tensor, " batch_size"],
        lidar2global: Float[torch.Tensor, "batch_size 4 4"],
        scene_tokens: Sequence[str],
    ) -> BankState:
        """Return the fresh instances and the warped temporal instances.

        Args:
            batch_size: Number of samples in the batch.
            timestamps_seconds: Frame timestamps ``(B,)`` in seconds.
            lidar2global: Poses ``(B, 4, 4)`` with the augmentations folded in.
            scene_tokens: Scene identifiers of the frames.

        Returns:
            The instances of the frame, the cached ones zeroed for the slots without valid
            history.

        Raises:
            ValueError: If there is not one scene per lane.
        """
        if len(scene_tokens) != batch_size:
            raise ValueError(
                f"The bank needs one scene per lane, got {len(scene_tokens)} for {batch_size} lanes."
            )
        fresh = self.fresh_instances(batch_size)
        device = self.anchor.anchors.device
        timestamp = timestamps_seconds.to(device=device, dtype=torch.float64)
        lidar2global = lidar2global.to(device=device, dtype=torch.float64)
        step = self.stream_continuity(scene_tokens, timestamp)
        valid = step.prev_exists.bool()

        if self._cached_feature is None or self._cached_feature.shape[0] != batch_size:
            self._cached_feature = self.anchor.anchors.new_zeros(
                (batch_size, self.num_temp_instances, self.embed_dims)
            )
            self._cached_anchor = self.anchor.anchors.new_zeros(
                (batch_size, self.num_temp_instances, NORMALIZED_BOX3D_DIM)
            )
            self._cached_confidence = self.anchor.anchors.new_zeros(
                (batch_size, self.num_temp_instances)
            )
            self._cached_pose = lidar2global.clone()
            # The slots of the previous batch size index no query of this one
            self._cached_query_index = None

        time_interval = torch.where(
            valid,
            step.gap,
            torch.full_like(timestamp, self.default_time_interval),
        ).to(dtype=torch.float32)

        transform = torch.linalg.solve(lidar2global, self._cached_pose).to(dtype=torch.float32)
        gate = valid.to(dtype=torch.float32)
        gated = self.gate_temporal_state(
            self._cached_feature,
            self._cached_anchor,
            self._cached_confidence,
            gate,
            time_interval,
            transform,
        )

        self._slot_valid = valid
        self._temp_prev_confidence = gated.confidence
        self._temp_time_interval = time_interval
        self._cached_anchor = gated.anchor
        self._cached_feature = gated.feature
        # Query of the previous frame every slot of this frame carries, kept until the next get
        self.carried_query_index = self._cached_query_index
        return BankState(
            instance_feature=fresh.instance_feature,
            anchor=fresh.anchor,
            time_interval=time_interval,
            temp_feature=gated.feature,
            temp_anchor=gated.anchor,
            temp_valid=gate,
        )

    @staticmethod
    def merge_temporal(
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        temp_feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"],
        temp_anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"],
        gate: Float[torch.Tensor, " batch_size"],
        num_temp_instances: int,
    ) -> InstanceQueries:
        """Merge the propagated instances into the working set after block 0.

        The temporal block replaces the least confident fresh instances at the leading positions.

        Args:
            instance_feature: Fresh instance features ``(B, N, C)``.
            anchor: Anchors refined by block 0 ``(B, N, 10)``.
            cls_logits: Class logits of block 0 ``(B, N, num_classes)``.
            temp_feature: Propagated instance features ``(B, K, C)``.
            temp_anchor: Propagated (warped) anchors ``(B, K, 10)``.
            gate: Continuity gate of every lane ``(B,)`` in ``{0, 1}``.
            num_temp_instances: Size ``K`` of the temporal block.

        Returns:
            The merged instance features and anchors, the temporal block leading.
        """
        num_fresh = instance_feature.shape[1] - num_temp_instances
        # 16-bit logits near the top tie, fp32 keeps the ranking
        confidence = cls_logits.float().max(dim=-1).values
        order = confidence.argsort(dim=1, descending=True)
        top_index = order[:, :num_fresh]
        remainder_index = order[:, num_fresh:]

        def gather(
            source: Float[torch.Tensor, "batch_size num_queries channels"],
            index: Int64[torch.Tensor, "batch_size num_selected"],
        ) -> Float[torch.Tensor, "batch_size num_selected channels"]:
            return source.gather(1, index[..., None].expand(-1, -1, source.shape[-1]))

        keep = gate[:, None, None] > 0.5
        temporal_feature = torch.where(
            keep, temp_feature, gather(instance_feature, remainder_index)
        )
        temporal_anchor = torch.where(keep, temp_anchor, gather(anchor, remainder_index))

        return InstanceQueries(
            instance_feature=torch.cat(
                [temporal_feature, gather(instance_feature, top_index)], dim=1
            ),
            anchor=torch.cat([temporal_anchor, gather(anchor, top_index)], dim=1),
        )

    @staticmethod
    def select_temporal_state(
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        prev_confidence: Float[torch.Tensor, "batch_size num_temp_instances"],
        confidence_decay: float,
        time_interval: Float[torch.Tensor, " batch_size"],
        num_temp_instances: int,
    ) -> TemporalSelection:
        """Select the most confident instances as the state of the next frame.

        The previous confidence decays as ``confidence_decay ** dt``.

        Args:
            instance_feature: Instance features of the last layer ``(B, N, C)``.
            anchor: Anchors refined by the last layer ``(B, N, 10)``.
            cls_logits: Class logits of the last layer ``(B, N, num_classes)``.
            prev_confidence: Previous confidence of the temporal block
                ``(B, K)``, zeros for reset slots.
            confidence_decay: Decay per second.
            time_interval: Frame gaps ``(B,)`` in seconds.
            num_temp_instances: Size ``K`` of the temporal state.

        Returns:
            The state of the next frame and the query every state slot was selected from.
        """
        confidence = cls_logits.float().max(dim=-1).values.sigmoid()
        decay = torch.pow(confidence_decay, time_interval.to(confidence.dtype))
        decayed = torch.cat(
            [
                prev_confidence * decay[:, None],
                torch.zeros_like(confidence[:, num_temp_instances:]),
            ],
            dim=1,
        )
        confidence = torch.maximum(confidence, decayed)

        top_confidence, top_index = confidence.topk(num_temp_instances, dim=1)
        index = top_index[..., None]
        # The anchor width is a constant of the exported graph
        return TemporalSelection(
            feature=instance_feature.gather(1, index.expand(-1, -1, instance_feature.shape[-1])),
            anchor=anchor.gather(1, index.expand(-1, -1, NORMALIZED_BOX3D_DIM)),
            confidence=top_confidence,
            query_index=top_index,
        )

    def cache(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        lidar2global: Float[torch.Tensor, "batch_size 4 4"],
    ) -> None:
        """Write the most confident instances back as the state of the next frame.

        Args:
            instance_feature: Instance features of the last layer ``(B, N, C)``.
            anchor: Anchors refined by the last layer ``(B, N, 10)``.
            cls_logits: Class logits of the last layer ``(B, N, num_classes)``.
            lidar2global: Poses ``(B, 4, 4)`` with the augmentations folded in.
        """
        selection = self.select_temporal_state(
            instance_feature,
            anchor,
            cls_logits,
            self._temp_prev_confidence,
            self.confidence_decay,
            self._temp_time_interval,
            self.num_temp_instances,
        )
        self._cached_feature = selection.feature.detach()
        self._cached_anchor = selection.anchor.detach()
        self._cached_confidence = selection.confidence.detach()
        self._cached_query_index = selection.query_index
        self._cached_pose = lidar2global.to(
            device=self.anchor.anchors.device, dtype=torch.float64
        ).clone()
