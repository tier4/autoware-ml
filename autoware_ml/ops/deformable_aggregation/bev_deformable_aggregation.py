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

"""Dense BEV levels and their deformable aggregation at the (x, y) of keypoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from jaxtyping import Float

from autoware_ml.ops.deformable_aggregation.weighted_sum import group_weighted_sum
from autoware_ml.utils.device_constant import device_constant


@dataclass(frozen=True)
class BEVLevel:
    """Dense BEV features of one scale with the metric placement of their cells.

    Attributes:
        feat: BEV features ``(B, C, H, W)``, row ``y`` and column ``x`` of the cell grid.
        grid_origin: Metric ``(x, y)`` of the outer corner of the first cell, the minimum ``x`` and
            ``y`` of the map, not the center of that cell. Cell ``(row, col)`` has its center at
            ``grid_origin + (col + 0.5, row + 0.5) * cell_size``.
        cell_size: Metric size of a BEV cell.
    """

    feat: Float[torch.Tensor, "batch_size channels height width"]
    grid_origin: tuple[float, float]
    cell_size: float

    def sample(
        self, key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"]
    ) -> Float[torch.Tensor, "batch_size num_queries num_points channels"]:
        """Sample the map bilinearly at the keypoints' (x, y), outside the map reads zeros.

        The positions and weights are fp32 whatever the map's dtype: a 16-bit sampling grid
        places the taps up to half a cell off. The four taps are gathered as rows of the map
        in its own dtype.

        Args:
            key_points: Metric keypoints ``(B, N, P, 3)``, the height is not read.

        Returns:
            Sampled features ``(B, N, P, C)`` in fp32.
        """
        batch_size, channels, height, width = self.feat.shape
        origin = device_constant(tuple(self.grid_origin), torch.float32, key_points.device)
        position = (key_points[..., :2].float() - origin) / self.cell_size - 0.5
        corner = position.floor()
        fraction = position - corner
        rows = self.feat.permute(0, 2, 3, 1).reshape(batch_size * height * width, channels)
        first_row = torch.arange(batch_size, device=key_points.device).view(-1, 1, 1) * (
            height * width
        )
        sampled = torch.zeros((*key_points.shape[:-1], channels), device=key_points.device)
        for offset_x, offset_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x = corner[..., 0] + offset_x
            y = corner[..., 1] + offset_y
            weight_x = fraction[..., 0] if offset_x else 1.0 - fraction[..., 0]
            weight_y = fraction[..., 1] if offset_y else 1.0 - fraction[..., 1]
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            row = (y.clamp(0, height - 1) * width + x.clamp(0, width - 1)).long() + first_row
            weight = torch.where(inside, weight_x * weight_y, 0.0)
            sampled = sampled + rows[row].float() * weight[..., None]
        return sampled


def bev_deformable_aggregation(
    key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
    levels: Sequence[BEVLevel],
) -> Float[torch.Tensor, "batch_size num_queries channels"]:
    """Sum the BEV samples of every level and keypoint with their weights per feature group.

    Exports as row gathers and plain arithmetic.

    Args:
        key_points: Metric keypoints ``(B, N, P, 3)``.
        weights: Softmaxed sampling weights ``(B, N, L * P, G)``, level major.
        levels: Sampled BEV levels, in the level order of ``weights``.

    Returns:
        Aggregated features ``(B, N, C)``.
    """
    batch_size, num_anchor = weights.shape[:2]
    channels = levels[0].feat.shape[1]
    summed = group_weighted_sum([level.sample(key_points) for level in levels], weights)
    return summed.reshape(batch_size, num_anchor, channels)
