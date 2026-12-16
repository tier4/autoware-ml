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

"""Sparse4D v3 query detection head (arXiv 2311.11722) sampling a sparse voxel stage."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import IntEnum
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64, Integer

from autoware_ml.models.common.anchors import Anchors
from autoware_ml.models.common.layers.input_dtype import (
    LayerNorm,
    Linear,
    MultiheadAttention,
    resolve_dtype,
)
from autoware_ml.models.detection3d.task_modules.streaming import (
    StreamContinuity,
    transform_reference_points,
)
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import (
    EMPTY_ROW,
    SparseLevel,
    sparse_deformable_aggregation,
)
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.utils.point_cloud.batching import offset_to_batch


def _det3x3(matrix: Float[torch.Tensor, "*batch 3 3"]) -> Float[torch.Tensor, "*batch"]:
    """Batched 3x3 determinant from elementary ops, which ONNX and TensorRT support."""
    a, b, c = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    d, e, f = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    g, h, i = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def rotate_2d(
    vectors: Float[torch.Tensor, "batch_size num_vectors 2"],
    linear: Float[torch.Tensor, "batch_size 2 2"],
) -> Float[torch.Tensor, "batch_size num_vectors 2"]:
    """``vectors @ linear.T`` per sample, exact under TF32 as products and a sum."""
    return (vectors.unsqueeze(-2) * linear[:, None]).sum(-1)


def linear_relu_ln(
    embed_dims: int, in_loops: int, out_loops: int, input_dims: int
) -> list[nn.Module]:
    """Stack ``Linear + ReLU`` blocks terminated by LayerNorm per outer loop."""
    layers: list[nn.Module] = []
    current_dims = input_dims
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.append(Linear(current_dims, embed_dims))
            layers.append(nn.ReLU(inplace=True))
            current_dims = embed_dims
        layers.append(LayerNorm(embed_dims))
    return layers


class BankState(NamedTuple):
    """Instances of one frame and the cached instances warped into it.

    Attributes:
        instance_feature: Fresh instance features.
        anchor: Fresh anchors.
        time_interval: Frame gap of every lane in seconds, the default gap for a lane that starts
            a stream.
        temp_feature: Cached instance features, zero for a lane that starts a stream.
        temp_anchor: Cached anchors warped into the frame, zero for such a lane.
        temp_valid: Continuity gate of every lane in ``{0, 1}``.
    """

    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    time_interval: Float[torch.Tensor, " batch_size"]
    temp_feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    temp_anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    temp_valid: Float[torch.Tensor, " batch_size"]


class GatedTemporalState(NamedTuple):
    """Cached state warped into the current frame, zero for the lanes that start a stream.

    Attributes:
        feature: Cached instance features.
        anchor: Cached anchors in the current frame.
        confidence: Cached instance confidences.
    """

    feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    confidence: Float[torch.Tensor, "batch_size num_temp_instances"]


class InstanceQueries(NamedTuple):
    """Instance features and anchors of a set of queries.

    Attributes:
        instance_feature: Instance feature of every query.
        anchor: Anchor of every query.
    """

    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]


class TemporalSelection(NamedTuple):
    """Most confident instances of a frame, the state of the next frame.

    Attributes:
        feature: Instance features of the state slots.
        anchor: Anchors of the state slots.
        confidence: Decayed confidences of the state slots.
        query_index: Query every state slot was selected from.
    """

    feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    confidence: Float[torch.Tensor, "batch_size num_temp_instances"]
    query_index: Int64[torch.Tensor, "batch_size num_temp_instances"]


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


class SparseBox3DEncoder(nn.Module):
    """Embed anchor states into positional features.

    The positions embed in fp32, bf16 steps 0.5 m beyond 64 m. The other fields and the output
    run in the compute dtype.
    """

    def __init__(self, embed_dims: int, compute_dtype: str = "bfloat16") -> None:
        """Initialize the anchor encoder.

        Args:
            embed_dims: Output embedding dimension.
            compute_dtype: Dtype of the embedding, a torch dtype name.
        """
        super().__init__()
        self.compute_dtype = resolve_dtype(compute_dtype)
        self.pos_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 3))
        self.size_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 3))
        self.yaw_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 2))
        self.vel_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 2))
        self.output_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, embed_dims))

    def forward(
        self, anchor: Float[torch.Tensor, "*batch anchor_dim"]
    ) -> Float[torch.Tensor, "*batch embed_dims"]:
        """Encode anchors ``(..., 10)`` into embeddings ``(..., C)``."""
        pos_feat = self.pos_fc(
            anchor[..., NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1].float()
        )
        fields = anchor.to(self.compute_dtype)
        size_feat = self.size_fc(
            fields[..., NormalizedBox3DChannel.LOG_LENGTH : NormalizedBox3DChannel.LOG_HEIGHT + 1]
        )
        yaw_feat = self.yaw_fc(
            fields[..., NormalizedBox3DChannel.SIN_YAW : NormalizedBox3DChannel.COS_YAW + 1]
        )
        vel_feat = self.vel_fc(
            fields[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
        )
        return self.output_fc((pos_feat + size_feat + yaw_feat + vel_feat).to(self.compute_dtype))


class SparseBox3DKeyPointsGenerator(nn.Module):
    """Generate 3D keypoints from anchors in the shared metric frame.

    The keypoints are fp32, 16-bit metres would blur far keypoints. The learnable offsets layer
    runs in the dtype of the instance features.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        fix_scale: Sequence[Sequence[float]],
        num_learnable_pts: int,
    ) -> None:
        """Initialize the keypoint generator.

        Args:
            embed_dims: Instance feature dimension driving the learnable offsets.
            fix_scale: Fixed keypoint offsets as fractions of the box size.
            num_learnable_pts: Number of keypoints the instance feature places.

        Raises:
            ValueError: If the fixed offsets are not 3D points.
        """
        super().__init__()
        fix_scale_tensor = torch.tensor(fix_scale, dtype=torch.float32)
        if fix_scale_tensor.ndim != 2 or fix_scale_tensor.shape[1] != 3:
            raise ValueError(f"fix_scale must be (P, 3), got {tuple(fix_scale_tensor.shape)}.")
        self.fix_scale: Float[torch.Tensor, "num_fixed_points 3"]
        self.register_buffer("fix_scale", fix_scale_tensor, persistent=False)
        self.num_learnable_pts = num_learnable_pts
        self.num_pts: int = fix_scale_tensor.shape[0] + num_learnable_pts
        if num_learnable_pts > 0:
            self.learnable_fc = Linear(embed_dims, num_learnable_pts * 3)

    def forward(
        self,
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
    ) -> Float[torch.Tensor, "batch_size num_queries num_points 3"]:
        """Generate keypoints ``(B, N, P, 3)`` from anchors ``(B, N, 10)``."""
        anchor = anchor.float()
        batch_size, num_queries = anchor.shape[:2]
        size = anchor[
            ..., None, NormalizedBox3DChannel.LOG_LENGTH : NormalizedBox3DChannel.LOG_HEIGHT + 1
        ].exp()
        key_points = self.fix_scale * size
        if self.num_learnable_pts > 0:
            learnable_scale = (
                self.learnable_fc(instance_feature)
                .float()
                .reshape(batch_size, num_queries, self.num_learnable_pts, 3)
                .sigmoid()
                - 0.5
            )
            key_points = torch.cat([key_points, learnable_scale * size], dim=-2)

        sin_yaw = anchor[..., NormalizedBox3DChannel.SIN_YAW, None]
        cos_yaw = anchor[..., NormalizedBox3DChannel.COS_YAW, None]
        x, y, z = key_points.unbind(dim=-1)
        key_points = torch.stack([cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y, z], dim=-1)
        return (
            key_points + anchor[..., None, NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1]
        )


# Below this occupied weight the aggregated features fade to zero instead of amplifying a sliver
_MIN_OCCUPANCY = 0.05


class SparseLevelGrid(nn.Module):
    """Dense voxel grid of one sparse encoder stage that builds the lookup of its voxels."""

    def __init__(
        self, point_cloud_range: Sequence[float], grid_size: float, feature_stride: int
    ) -> None:
        """Initialize the stage grid.

        Args:
            point_cloud_range: Metric range of the voxel grid.
            grid_size: Metric size of the input voxel grid.
            feature_stride: Total pooling stride of the stage.

        Raises:
            ValueError: If the range or the stride is invalid.
        """
        super().__init__()
        if feature_stride < 1:
            raise ValueError(f"feature_stride must be positive, got {feature_stride}.")
        pc_range = [float(value) for value in point_cloud_range]
        if len(pc_range) != 6:
            raise ValueError(f"point_cloud_range must have 6 values, got {pc_range}.")
        base_cells = [round((pc_range[axis + 3] - pc_range[axis]) / grid_size) for axis in range(3)]
        self.feature_stride = feature_stride
        size_x, size_y, size_z = (math.ceil(cells / feature_stride) for cells in base_cells)
        self.grid_dims: tuple[int, int, int] = (size_x, size_y, size_z)
        self.num_cells: int = size_x * size_y * size_z
        self.voxel_size: float = grid_size * feature_stride
        self.grid_origin: tuple[float, float, float] = (pc_range[0], pc_range[1], pc_range[2])

    def forward(
        self,
        feat: Float[torch.Tensor, "num_voxels channels"],
        grid_coord: Integer[torch.Tensor, "num_voxels 3"],
        offset: Integer[torch.Tensor, " batch_size"],
    ) -> SparseLevel:
        """Look up the stage voxels in the dense grid of every sample.

        Args:
            feat: Stage features ``(V, C)``.
            grid_coord: Stage voxel coordinates ``(V, 3)`` as ``(x, y, z)``.
            offset: Cumulative voxel offsets of the samples ``(B,)``.

        Returns:
            The stage with its voxel lookup.

        Raises:
            ValueError: If a voxel lies outside the grid, outside an export.
        """
        if not torch.onnx.is_in_onnx_export():
            outside = (grid_coord < 0) | (grid_coord >= grid_coord.new_tensor(self.grid_dims))
            num_outside = int(outside.any(dim=1).sum())
            if num_outside > 0:
                raise ValueError(
                    f"{num_outside} stage voxels lie outside the grid {self.grid_dims}, the head "
                    "range or grid size differs from the voxelizer."
                )
        size_x, size_y, size_z = self.grid_dims
        batch_index = offset_to_batch(offset, grid_coord)
        flat_cells = (
            (batch_index * size_z + grid_coord[:, 2].long()) * size_y + grid_coord[:, 1].long()
        ) * size_x + grid_coord[:, 0].long()
        # The rows fit int32, which halves the dense grid against int64
        index_grid = torch.full(
            (offset.shape[0] * self.num_cells,),
            EMPTY_ROW,
            dtype=torch.int32,
            device=feat.device,
        )
        index_grid[flat_cells] = torch.arange(
            1, feat.shape[0] + 1, dtype=torch.int32, device=feat.device
        )
        # The sampling op reads fp32 features, as its TensorRT plugin
        padded = torch.cat([feat.new_zeros((1, feat.shape[1])), feat]).float()
        return SparseLevel(padded, index_grid, self.grid_dims, self.grid_origin, self.voxel_size)


class SparseDeformableAggregation(nn.Module):
    """Sample sparse voxel features at anchor keypoints with learned weights.

    Keypoints interpolate trilinearly over every sampled stage, the weights normalize over the
    stages and the keypoints of every feature group. Keypoints in empty space read zeros, so the
    weighted sum is divided by the weight that landed on occupied voxels.

    The weights, the keypoints and the sampled features are fp32, the projections run in the
    dtype of the instance features.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        num_groups: int,
        num_levels: int,
        kps_generator: SparseBox3DKeyPointsGenerator,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
    ) -> None:
        """Initialize the sparse deformable aggregation branch.

        Args:
            embed_dims: Instance and voxel feature dimension.
            num_groups: Number of feature groups sharing one weight.
            num_levels: Number of sampled encoder stages.
            kps_generator: Shared keypoint generator.
            proj_drop: Dropout on the output projection.
            attn_drop: Probability of dropping whole keypoints in training.

        Raises:
            ValueError: If the features do not split into the groups.
        """
        super().__init__()
        if embed_dims % num_groups != 0:
            raise ValueError(f"embed_dims {embed_dims} not divisible by num_groups {num_groups}.")
        self.num_levels = num_levels
        self.kps_generator = kps_generator
        self.num_pts: int = kps_generator.num_pts
        self.attn_drop = attn_drop
        self.weights_fc = Linear(embed_dims, num_groups * num_levels * self.num_pts)
        self.output_proj = Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.zeros_(self.weights_fc.weight)
        nn.init.zeros_(self.weights_fc.bias)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        levels: Sequence[SparseLevel],
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Aggregate sparse voxel features into the instance features.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            levels: Sampled encoder stages with their voxel lookup.

        Returns:
            Updated instance features ``(B, N, C)``.
        """
        key_points = self.kps_generator(anchor, instance_feature)
        query = instance_feature + anchor_embed
        weights = _keypoint_dropout(
            _group_softmax(self.weights_fc(query).float(), self.num_levels * self.num_pts),
            self.attn_drop,
            self.training,
        )
        features = sparse_deformable_aggregation(key_points, weights, levels, _MIN_OCCUPANCY)
        return instance_feature + self.proj_drop(self.output_proj(features.to(query.dtype)))


def _group_softmax(
    logits: Float[torch.Tensor, "batch_size num_queries num_weights"], num_samples: int
) -> Float[torch.Tensor, "batch_size num_queries num_samples num_groups"]:
    """Softmax over the samples of every feature group, ``(B, N, S * G)`` to ``(B, N, S, G)``."""
    batch_size, num_queries = logits.shape[:2]
    return logits.reshape(batch_size, num_queries, num_samples, -1).softmax(dim=-2)


def _keypoint_dropout(
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
    drop: float,
    training: bool,
) -> Float[torch.Tensor, "batch_size num_queries num_samples num_groups"]:
    """Drop whole samples of the aggregation weights in training and rescale the rest."""
    if not training or drop == 0.0:
        return weights
    mask = torch.rand_like(weights[..., :1]) > drop
    return weights * mask / (1.0 - drop)


class DecoupledInstanceAttention(nn.Module):
    """Instance attention with decoupled (concatenated) anchor embeddings.

    With key inputs it reads the temporal memory. It computes in the dtype of the instance
    features, the keys cast to it.
    """

    def __init__(self, embed_dims: int, num_heads: int, dropout: float) -> None:
        """Initialize the decoupled attention block.

        Args:
            embed_dims: Instance feature dimension.
            num_heads: Number of attention heads.
            dropout: Attention and residual dropout probability.
        """
        super().__init__()
        self.attn = MultiheadAttention(embed_dims * 2, num_heads, dropout=dropout)
        self.fc_value = Linear(embed_dims, embed_dims * 2, bias=False)
        self.fc_out = Linear(embed_dims * 2, embed_dims, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        key_feature: Float[torch.Tensor, "batch_size num_keys embed_dims"] | None = None,
        key_embed: Float[torch.Tensor, "batch_size num_keys embed_dims"] | None = None,
        attn_mask: Bool[torch.Tensor, "num_queries num_keys"] | None = None,
        key_padding_mask: Bool[torch.Tensor, "batch_size num_keys"] | None = None,
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Attend with anchor position aware queries and keys.

        Args:
            instance_feature: Query instance features ``(B, N, C)``.
            anchor_embed: Query anchor embeddings ``(B, N, C)``.
            key_feature: Optional key and value instance features ``(B, K, C)``.
            key_embed: Optional key anchor embeddings ``(B, K, C)``.
            attn_mask: Optional boolean mask ``(N, K)`` where ``True`` blocks
                attention, the denoising isolation mask of training steps.
            key_padding_mask: Optional boolean mask ``(B, K)`` where ``True`` hides a key from
                every query of its row.

        Returns:
            Updated instance features ``(B, N, C)``.
        """
        dtype = instance_feature.dtype
        tokens = torch.cat([instance_feature, anchor_embed.to(dtype)], dim=-1)
        if key_feature is None:
            key_tokens = tokens
            value = self.fc_value(instance_feature)
        else:
            key_feature = key_feature.to(dtype)
            key_tokens = torch.cat([key_feature, key_embed.to(dtype)], dim=-1)
            value = self.fc_value(key_feature)
        attended = self.attn(
            tokens, key_tokens, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        return self.fc_out(tokens + self.dropout(attended))


class QualityChannel(IntEnum):
    """Channel of the quality estimate of a query.

    Attributes:
        CENTERNESS: Logit of how close the box center lies to its ground truth.
        YAWNESS: Logit of the heading pointing the way of its ground truth.
    """

    CENTERNESS = 0
    YAWNESS = 1


class Refinement(NamedTuple):
    """Outputs of one refinement block.

    Attributes:
        anchor: Refined anchors.
        cls_logits: Class logits.
        quality: Centerness and yawness logits.
    """

    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"]
    quality: Float[torch.Tensor, "batch_size num_queries 2"]


class SparseBox3DRefinementModule(nn.Module):
    """Refine anchor states, classify instances and estimate the box quality.

    The layers run in the dtype of the instance features, the anchors and every output are fp32.
    """

    def __init__(self, *, embed_dims: int, num_classes: int) -> None:
        """Initialize the refinement module.

        Args:
            embed_dims: Instance feature dimension.
            num_classes: Number of detection classes.
        """
        super().__init__()
        self.refine_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2, embed_dims),
            Linear(embed_dims, NORMALIZED_BOX3D_DIM),
        )
        self.cls_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2, embed_dims),
            Linear(embed_dims, num_classes),
        )
        self.quality_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2, embed_dims),
            Linear(embed_dims, len(QualityChannel)),
        )
        cls_bias = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.cls_layers[-1].bias, cls_bias)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        time_interval: Float[torch.Tensor, " batch_size"],
    ) -> Refinement:
        """Refine anchors, classify instances and estimate their quality.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            time_interval: Time intervals of the samples ``(B,)`` in seconds.

        Returns:
            The refined anchors, the class logits and the centerness and yawness logits.
        """
        feature = instance_feature + anchor_embed
        delta = self.refine_layers(feature).float()
        refined = anchor + delta
        velocity = (
            delta[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
            / time_interval[:, None, None]
            + anchor[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
        )
        return Refinement(
            anchor=torch.cat([refined[..., : NormalizedBox3DChannel.VELOCITY_X], velocity], dim=-1),
            cls_logits=self.cls_layers(instance_feature).float(),
            quality=self.quality_layers(feature).float(),
        )
