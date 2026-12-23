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

"""Sparse4D feature sampling at the keypoints from the sparse voxel stages."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from jaxtyping import Float, Integer

from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import (
    EMPTY_ROW,
    SparseLevel,
    sparse_deformable_aggregation,
)
from autoware_ml.utils.point_cloud.batching import offset_to_batch
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import KeypointAggregation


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

    def check_voxels(self, grid_coord: Integer[torch.Tensor, "num_voxels 3"]) -> None:
        """Check that every stage voxel lies inside the grid, outside an export.

        Args:
            grid_coord: Stage voxel coordinates ``(V, 3)`` as ``(x, y, z)``.

        Raises:
            ValueError: If a voxel lies outside the grid.
        """
        if torch.onnx.is_in_onnx_export():
            return
        outside = (grid_coord < 0) | (grid_coord >= grid_coord.new_tensor(self.grid_dims))
        num_outside = int(outside.any(dim=1).sum())
        if num_outside > 0:
            raise ValueError(
                f"{num_outside} stage voxels lie outside the grid {self.grid_dims}, the head "
                "range or grid size differs from the voxelizer."
            )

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
        self.check_voxels(grid_coord)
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


class VoxelKeypointAggregation(KeypointAggregation[SparseLevel]):
    """Sample the sparse voxels of the encoder stages at the keypoints.

    Keypoints interpolate trilinearly over every sampled stage. Keypoints in empty space read
    zeros, so the weighted sum is divided by the weight that landed on occupied voxels.
    """

    def _aggregate(
        self,
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
        levels: Sequence[SparseLevel],
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Weighted sum of the voxel samples, divided by the weight on occupied voxels."""
        return sparse_deformable_aggregation(key_points, weights, levels, _MIN_OCCUPANCY)
