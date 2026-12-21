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
from enum import StrEnum

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.models.detection3d.heads.sparse4d.bev_aggregation import BEVDeformableAggregation
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import SparseVoxelAggregation


class LidarSampling(StrEnum):
    """Lidar features the decoder blocks sample at the keypoints.

    Attributes:
        SPARSE: The sparse voxels of the fused stages. Every keypoint interpolates the 8 voxels
            around it trilinearly on every stage. Empty voxels read zeros and the weighted sum is
            divided by the weight that landed on occupied voxels. Keeps the height of the
            features, but a keypoint in empty space reads nothing.
        SPARSE_BEV: Both samples of the same keypoints, each with its own learned weights and
            projection, the BEV features added to the voxel features.
        BEV: The dense BEV maps alone. Every keypoint interpolates the 4 cells around its
            ``(x, y)`` bilinearly on every BEV level, its height is not read. Every keypoint inside
            the map reads a feature.
    """

    SPARSE = "sparse"
    SPARSE_BEV = "sparse_bev"
    BEV = "bev"


class SparseDeformableAggregation(nn.Module):
    """Sample lidar features at the keypoints of the anchors and add them to the instances.

    The block samples the sparse voxels, dense BEV maps or both at the same keypoints and adds the
    projected samples of both.
    """

    def __init__(
        self,
        *,
        kps_generator: SparseBox3DKeyPointsGenerator,
        sparse_aggregation: SparseVoxelAggregation | None = None,
        bev_aggregation: BEVDeformableAggregation | None = None,
        proj_drop: float = 0.0,
    ) -> None:
        """Initialize the deformable aggregation block.

        Args:
            kps_generator: Shared keypoint generator.
            sparse_aggregation: Sparse voxel sampling at the keypoints, None without it.
            bev_aggregation: BEV map sampling at the keypoints, None without BEV maps.
            proj_drop: Dropout on the aggregated features.

        Raises:
            ValueError: If the block samples no lidar features.
        """
        super().__init__()
        if sparse_aggregation is None and bev_aggregation is None:
            raise ValueError("The block samples the sparse voxels, BEV maps or both.")
        self.kps_generator = kps_generator
        self.sparse_aggregation = sparse_aggregation
        self.bev_aggregation = bev_aggregation
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        levels: Sequence[SparseLevel],
        bev_levels: Sequence[BEVLevel] = (),
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Aggregate lidar features into the instance features.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            levels: Sampled encoder stages with their voxel lookup.
            bev_levels: Dense BEV maps of the BEV branch.

        Returns:
            Updated instance features ``(B, N, C)``.
        """
        key_points = self.kps_generator(anchor, instance_feature)
        query = instance_feature + anchor_embed
        bev = (
            None
            if self.bev_aggregation is None
            else self.bev_aggregation(query, key_points, bev_levels)
        )
        if self.sparse_aggregation is None:
            output = bev
        else:
            output = self.sparse_aggregation(query, key_points, levels)
            output = output if bev is None else output + bev
        return instance_feature + self.proj_drop(output)
