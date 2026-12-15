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
from jaxtyping import Bool, Float, Integer

from autoware_ml.models.common.layers.input_dtype import (
    LayerNorm,
    Linear,
    MultiheadAttention,
    resolve_dtype,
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
    """Dense voxel grid of one sparse encoder stage, it builds the lookup of the stage voxels."""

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
