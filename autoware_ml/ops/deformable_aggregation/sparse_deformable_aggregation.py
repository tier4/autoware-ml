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

"""Sparse deformable aggregation of multi-level voxel features at keypoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int32, Integer, Shaped
from torch.autograd import Function
from torch.onnx.symbolic_helper import _get_tensor_sizes

from autoware_ml.utils.device_constant import device_constant

# Row of the zero feature that backs the empty cells, a constant so the lookup exports to ONNX
EMPTY_ROW = 0
# Rows past the features that the gradients of empty corners spread over in backward
EMPTY_GRADIENT_ROWS = 4096
# Mode of the embedding_bag kernels that sums every bag
EMBEDDING_BAG_SUM = 0
# Offsets of the 8 cells around a keypoint, x major
CORNERS = tuple((x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1))


class LevelSamples(NamedTuple):
    """Samples of one sparse stage at the keypoints.

    Attributes:
        features: Interpolated feature of every keypoint, empty cells read zeros.
        occupancy: Interpolation weight of every keypoint that landed on occupied voxels.
    """

    features: Float[torch.Tensor, "batch_size num_queries num_points channels"]
    occupancy: Float[torch.Tensor, "batch_size num_queries num_points"]


@dataclass(frozen=True)
class SparseLevel:
    """Features of one sparse encoder stage with the voxel lookup of its dense grid.

    Attributes:
        feat: Stage features ``(V + 1, C)``, the first row is zeros and backs the empty cells.
        index_grid: Row of every dense grid cell of every sample ``(B * cells,)`` in int32, the
            cell ``(x, y, z)`` of sample ``b`` at ``((b * Z + z) * Y + y) * X + x``.
        grid_dims: Cells of the dense grid along ``(x, y, z)``.
        grid_origin: Metric origin of the grid.
        voxel_size: Metric size of a stage voxel.
    """

    feat: Float[torch.Tensor, "num_rows channels"]
    index_grid: Int32[torch.Tensor, " num_cells"]
    grid_dims: tuple[int, int, int]
    grid_origin: tuple[float, float, float]
    voxel_size: float

    def sample(
        self, key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"]
    ) -> LevelSamples:
        """Sample the stage trilinearly at metric keypoints, empty cells read zeros.

        Args:
            key_points: Metric keypoints ``(B, N, P, 3)``.

        Returns:
            Sampled features ``(B, N, P, C)`` and the interpolation weight on occupied voxels
            ``(B, N, P)``.
        """
        return _sample_level(
            self.feat,
            self.index_grid,
            key_points,
            self.grid_dims,
            self.grid_origin,
            self.voxel_size,
        )


class CornerLookup(NamedTuple):
    """The 8 cells around every keypoint of one sparse stage.

    Attributes:
        rows: Feature row of every corner, ``EMPTY_ROW`` for empty or outside cells.
        weights: Trilinear weight of every corner.
    """

    rows: Integer[torch.Tensor, "batch_size num_queries num_points 8"]
    weights: Float[torch.Tensor, "batch_size num_queries num_points 8"]


def _lookup_corners(
    index_grid: Int32[torch.Tensor, " num_cells"],
    key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
    grid_dims: tuple[int, int, int],
    grid_origin: tuple[float, float, float],
    voxel_size: float,
) -> CornerLookup:
    """Find the feature rows and the trilinear weights of the 8 cells around every keypoint.

    Args:
        index_grid: Feature row of every cell of the dense grid of every sample, ``EMPTY_ROW``
            for empty cells.
        key_points: Metric keypoints ``(B, N, P, 3)``.
        grid_dims: Cells of the grid along x, y and z.
        grid_origin: Metric corner of the grid.
        voxel_size: Cell size in meters.

    Returns:
        The feature rows and the weights of the corners of every keypoint.
    """
    size_x, size_y, size_z = grid_dims
    num_cells = size_x * size_y * size_z
    batch_size = key_points.shape[0]
    device = index_grid.device
    origin = device_constant(grid_origin, key_points.dtype, key_points.device)
    continuous = (key_points - origin) / voxel_size - 0.5
    base_cell = continuous.floor()
    fraction = continuous - base_cell
    corners = device_constant(CORNERS, torch.long, device)
    cells = base_cell.long()[..., None, :] + corners
    upper_corner = device_constant(CORNERS, torch.bool, device)
    factor = torch.where(upper_corner, fraction[..., None, :], 1.0 - fraction[..., None, :])
    # The product of the three axis factors written out: the backward of prod() checks its input
    # for zeros on the host and then takes a cumulative product, both slow at this size
    weights = factor[..., 0] * factor[..., 1] * factor[..., 2]
    upper = device_constant(grid_dims, torch.long, device)
    in_bounds = ((cells >= 0) & (cells < upper)).all(dim=-1)
    batch_offsets = torch.arange(batch_size, device=device).view(-1, 1, 1, 1) * num_cells
    flat = ((cells[..., 2] * size_y + cells[..., 1]) * size_x + cells[..., 0]) + batch_offsets
    rows = torch.where(in_bounds, index_grid[flat.clamp(0, batch_size * num_cells - 1)], EMPTY_ROW)
    return CornerLookup(rows=rows, weights=weights)


def _occupancy(corners: CornerLookup) -> Float[torch.Tensor, "batch_size num_queries num_points"]:
    """Sum the trilinear weights of the occupied corners of every keypoint.

    Args:
        corners: Feature rows and weights of the corners.

    Returns:
        Interpolation weight of every keypoint that landed on occupied voxels.
    """
    return (corners.weights * (corners.rows != EMPTY_ROW)).sum(dim=-1)


def _sample_level(
    feat: Float[torch.Tensor, "num_rows channels"],
    index_grid: Int32[torch.Tensor, " num_cells"],
    key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
    grid_dims: tuple[int, int, int],
    grid_origin: tuple[float, float, float],
    voxel_size: float,
) -> LevelSamples:
    """Interpolate the features of the 8 cells around every keypoint, see :class:`SparseLevel`."""
    corners = _lookup_corners(index_grid, key_points, grid_dims, grid_origin, voxel_size)
    gathered = F.embedding(corners.rows, feat, padding_idx=EMPTY_ROW)
    return LevelSamples(
        features=(gathered * corners.weights[..., None]).sum(dim=-2), occupancy=_occupancy(corners)
    )


class _WeightedGather(Function):
    """Weighted sum of feature rows on the fused kernels of ``embedding_bag``.

    Every keypoint is a bag of its 8 corner rows with the trilinear weights as per sample weights.
    The kernels gather, weight and sum in one pass, forward and backward, so the ``(..., 8, C)``
    rows are never stored. They compute in the promoted type of features and weights, which is
    fp32 for bf16 features with fp32 weights, as the product with the fp32 weights did.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        feat: Float[torch.Tensor, "num_rows channels"],
        rows: Integer[torch.Tensor, "*batch corners"],
        weights: Float[torch.Tensor, "*batch corners"],
    ) -> Float[torch.Tensor, "*batch channels"]:
        """Sum the rows of ``feat`` at ``rows`` weighted with ``weights`` over the corners.

        Args:
            ctx: Autograd context that keeps the inputs for backward.
            feat: Feature rows, ``EMPTY_ROW`` holding zeros.
            rows: Feature row of every corner.
            weights: Weight of every corner.

        Returns:
            Weighted sum over the last corner dimension, in the promoted type of the inputs.
        """
        dtype = torch.promote_types(feat.dtype, weights.dtype)
        flat_rows = rows.reshape(-1)
        offsets = torch.arange(
            0, flat_rows.shape[0], rows.shape[-1], dtype=flat_rows.dtype, device=rows.device
        )
        summed, offset2bag, bag_size, max_indices = torch.ops.aten._embedding_bag(
            feat.to(dtype),
            flat_rows,
            offsets,
            False,
            EMBEDDING_BAG_SUM,
            False,
            weights.reshape(-1).to(dtype),
            False,
            EMPTY_ROW,
        )
        ctx.save_for_backward(feat, rows, weights, offsets, offset2bag, bag_size, max_indices)
        return summed.view(*rows.shape[:-1], feat.shape[1])

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: Float[torch.Tensor, "*batch channels"],
    ) -> tuple[torch.Tensor | None, None, torch.Tensor | None]:
        """Scatter the weighted gradients to the feature rows, ``EMPTY_ROW`` gets none.

        Args:
            ctx: Autograd context with the inputs of forward.
            grad_output: Gradient of the weighted sum.

        Returns:
            Gradients of the features and the weights, none for the integer rows.
        """
        feat, rows, weights, offsets, offset2bag, bag_size, max_indices = ctx.saved_tensors
        dtype = torch.promote_types(feat.dtype, weights.dtype)
        grad = grad_output.reshape(-1, feat.shape[1]).to(dtype).contiguous()
        grad_feat = grad_weights = None
        if ctx.needs_input_grad[0]:
            # The sort based scatter sums the run of every row in sequence, and most corners are
            # empty. Their gradients go to rows past the features, spread so no run is long, and
            # are dropped like the padding row of an embedding.
            spread = torch.arange(rows.numel(), dtype=rows.dtype, device=rows.device).view_as(rows)
            empty_rows = spread % EMPTY_GRADIENT_ROWS + feat.shape[0]
            scatter_rows = torch.where(rows == EMPTY_ROW, empty_rows, rows)
            grad_feat = torch.ops.aten._embedding_bag_dense_backward(
                grad,
                scatter_rows.reshape(-1),
                offset2bag,
                bag_size,
                max_indices,
                feat.shape[0] + EMPTY_GRADIENT_ROWS,
                False,
                EMBEDDING_BAG_SUM,
                weights.reshape(-1).to(dtype),
                -1,
            )[: feat.shape[0]].to(feat.dtype)
        if ctx.needs_input_grad[2]:
            grad_weights = (
                torch.ops.aten._embedding_bag_per_sample_weights_backward(
                    grad,
                    feat.to(dtype),
                    rows.reshape(-1),
                    offsets,
                    offset2bag,
                    EMBEDDING_BAG_SUM,
                    EMPTY_ROW,
                )
                .view_as(weights)
                .to(weights.dtype)
            )
        return grad_feat, None, grad_weights


def _sample_stage(
    level: SparseLevel, key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"]
) -> LevelSamples:
    """Sample one stage, without keeping the gathered rows for backward when it trains.

    Args:
        level: The sampled stage.
        key_points: Metric keypoints ``(B, N, P, 3)``.

    Returns:
        The samples of the stage at the keypoints.
    """
    if torch.is_grad_enabled():
        corners = _lookup_corners(
            level.index_grid, key_points, level.grid_dims, level.grid_origin, level.voxel_size
        )
        return LevelSamples(
            features=_WeightedGather.apply(level.feat, corners.rows, corners.weights),
            occupancy=_occupancy(corners),
        )
    return level.sample(key_points)


def _aggregate(
    key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
    levels: Sequence[SparseLevel],
    min_occupancy: float,
) -> Float[torch.Tensor, "batch_size num_queries channels"]:
    """Weighted sum of the samples of every level, divided by the weight on occupied voxels."""
    batch_size, num_anchor, num_samples, num_groups = weights.shape
    channels = levels[0].feat.shape[1]
    samples = [_sample_stage(level, key_points) for level in levels]
    sampled = torch.cat([sample.features for sample in samples], dim=2).reshape(
        batch_size, num_anchor, num_samples, num_groups, channels // num_groups
    )
    occupancy = torch.cat([sample.occupancy for sample in samples], dim=2)
    occupied_weight = (weights * occupancy[..., None]).sum(dim=2).clamp_min(min_occupancy)
    return ((sampled * weights[..., None]).sum(dim=2) / occupied_weight[..., None]).reshape(
        batch_size, num_anchor, channels
    )


class _SparseDeformableAggregation(Function):
    """Bridge the multi-level aggregation into eager execution and one ONNX node."""

    @staticmethod
    def symbolic(
        g: torch.Graph,
        key_points: torch.Value,
        weights: torch.Value,
        grid_dims: tuple[int, ...],
        voxel_sizes: tuple[float, ...],
        grid_origin: tuple[float, float, float],
        min_occupancy: float,
        *level_tensors: torch.Value,
    ) -> torch.Value:
        """Emit ``autoware::SparseDeformableAggregation`` with the features then the int32 grids."""
        output = g.op(
            "autoware::SparseDeformableAggregation",
            key_points,
            weights,
            *level_tensors,
            grid_dims_i=list(grid_dims),
            voxel_sizes_f=list(voxel_sizes),
            grid_origin_f=list(grid_origin),
            min_occupancy_f=min_occupancy,
            outputs=1,
        )
        key_shape = _get_tensor_sizes(key_points)
        feat_shape = _get_tensor_sizes(level_tensors[0])
        output.setType(level_tensors[0].type().with_sizes([*key_shape[:2], feat_shape[1]]))
        return output

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
        grid_dims: tuple[int, ...],
        voxel_sizes: tuple[float, ...],
        grid_origin: tuple[float, float, float],
        min_occupancy: float,
        *level_tensors: Shaped[torch.Tensor, "..."],
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Run the aggregation in eager mode, it traces the export shapes."""
        num_levels = len(voxel_sizes)
        levels = [
            SparseLevel(
                feat=level_tensors[level],
                index_grid=level_tensors[num_levels + level],
                grid_dims=tuple(grid_dims[3 * level : 3 * level + 3]),
                grid_origin=grid_origin,
                voxel_size=voxel_sizes[level],
            )
            for level in range(num_levels)
        ]
        return _aggregate(key_points, weights, levels, min_occupancy)


def sparse_deformable_aggregation(
    key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
    levels: Sequence[SparseLevel],
    min_occupancy: float,
) -> Float[torch.Tensor, "batch_size num_queries channels"]:
    """Aggregate multi-level voxel features at the keypoints of every anchor.

    Every keypoint interpolates trilinearly over the 8 cells around it on every level. The samples
    are summed with their weights per feature group and divided by the weight that landed on
    occupied voxels, floored at ``min_occupancy``. During ONNX export the whole aggregation is one
    ``autoware::SparseDeformableAggregation`` node, served by the TensorRT plugin of the same name,
    which reads the keypoints, the weights, the float features and the int32 grids of every level.
    The node comes from the TorchScript exporter, so export with ``dynamo: false``. A
    ``torch.export`` export (``dynamo: true``) traces the primitive ops instead.

    Args:
        key_points: Metric keypoints ``(B, N, P, 3)``.
        weights: Softmaxed sampling weights ``(B, N, L * P, G)``, level major.
        levels: Sampled stages, finest first.
        min_occupancy: Floor of the occupied weight.

    Returns:
        Aggregated features ``(B, N, C)``.

    Raises:
        ValueError: If an export gets more than one sample or levels with different origins.
    """
    if not torch.onnx.is_in_onnx_export():
        return _aggregate(key_points, weights, levels, min_occupancy)
    if key_points.shape[0] != 1:
        raise ValueError(f"The aggregation exports one sample, got {key_points.shape[0]}.")
    origins = {level.grid_origin for level in levels}
    if len(origins) != 1:
        raise ValueError(f"The aggregated levels must share one grid origin, got {origins}.")
    return _SparseDeformableAggregation.apply(
        key_points,
        weights,
        tuple(dim for level in levels for dim in level.grid_dims),
        tuple(level.voxel_size for level in levels),
        levels[0].grid_origin,
        min_occupancy,
        *(level.feat for level in levels),
        *(level.index_grid for level in levels),
    )
