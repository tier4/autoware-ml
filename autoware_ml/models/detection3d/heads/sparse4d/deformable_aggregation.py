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

"""Sparse4D feature sampling over the chosen LiDAR features."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.common.layers.input_dtype import Linear
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import (
    SparseLevel,
    sparse_deformable_aggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator


# Below this occupied weight the aggregated features fade to zero instead of amplifying a sliver
_MIN_OCCUPANCY = 0.05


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
