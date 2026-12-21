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

"""Tests for the sparse deformable aggregation operator."""

from __future__ import annotations

import unittest

import io
import itertools
from dataclasses import replace
from unittest import mock

import onnx
import torch
import torch.nn as nn
from jaxtyping import Float, Int32
from onnx import helper

from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import (
    SparseLevel,
    sparse_deformable_aggregation,
)

GRID_ORIGIN = (-1.0, -1.0, -0.5)
MIN_OCCUPANCY = 0.05


def _random_level(
    grid_dims: tuple[int, int, int], voxel_size: float, num_voxels: int, channels: int
) -> SparseLevel:
    num_cells = grid_dims[0] * grid_dims[1] * grid_dims[2]
    index_grid = torch.zeros(num_cells, dtype=torch.int32)
    index_grid[torch.randperm(num_cells)[:num_voxels]] = torch.arange(
        1, num_voxels + 1, dtype=torch.int32
    )
    feat = torch.cat([torch.zeros(1, channels), torch.randn(num_voxels, channels)]).double()
    return SparseLevel(feat, index_grid, grid_dims, GRID_ORIGIN, voxel_size)


def _reference(
    key_points: Float[torch.Tensor, "1 num_queries num_points 3"],
    weights: Float[torch.Tensor, "1 num_queries num_samples num_groups"],
    levels: list[SparseLevel],
) -> Float[torch.Tensor, "1 num_queries channels"]:
    """Loop over anchors, samples and corners as the TensorRT plugin does."""
    _, num_anchor, num_points, _ = key_points.shape
    num_groups = weights.shape[-1]
    channels = levels[0].feat.shape[1]
    group_channels = channels // num_groups
    output = torch.zeros(1, num_anchor, channels, dtype=torch.float64)
    for anchor in range(num_anchor):
        total = torch.zeros(channels, dtype=torch.float64)
        occupied = torch.zeros(num_groups, dtype=torch.float64)
        for level_index, level in enumerate(levels):
            size_x, size_y, size_z = level.grid_dims
            for point in range(num_points):
                weight = weights[0, anchor, level_index * num_points + point]
                origin = torch.tensor(level.grid_origin, dtype=torch.float64)
                cell = (key_points[0, anchor, point] - origin) / level.voxel_size - 0.5
                base = cell.floor()
                fraction = cell - base
                for corner in itertools.product((0, 1), repeat=3):
                    x, y, z = (int(base[axis]) + corner[axis] for axis in range(3))
                    inside = 0 <= x < size_x and 0 <= y < size_y and 0 <= z < size_z
                    row = int(level.index_grid[(z * size_y + y) * size_x + x]) if inside else 0
                    if row == 0:
                        continue
                    corner_weight = 1.0
                    for axis in range(3):
                        corner_weight *= fraction[axis] if corner[axis] else 1.0 - fraction[axis]
                    total += (
                        weight.repeat_interleave(group_channels) * corner_weight * level.feat[row]
                    )
                    occupied += weight * corner_weight
        output[0, anchor] = total / occupied.clamp_min(MIN_OCCUPANCY).repeat_interleave(
            group_channels
        )
    return output


class _TwoLevelAggregation(nn.Module):
    """Aggregation over a fine and a coarse level, the module the export tests trace."""

    def forward(
        self,
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
        feat_fine: Float[torch.Tensor, "num_fine_rows channels"],
        feat_coarse: Float[torch.Tensor, "num_coarse_rows channels"],
        grid_fine: Int32[torch.Tensor, " num_fine_cells"],
        grid_coarse: Int32[torch.Tensor, " num_coarse_cells"],
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Aggregate both levels at the keypoints.

        Args:
            key_points: Metric keypoints.
            weights: Weight of every sample and channel group.
            feat_fine: Features of the fine level, the first row zeros.
            feat_coarse: Features of the coarse level, the first row zeros.
            grid_fine: Feature row of every cell of the fine grid.
            grid_coarse: Feature row of every cell of the coarse grid.

        Returns:
            The aggregated feature of every query.
        """
        levels = [
            SparseLevel(feat_fine, grid_fine, (4, 4, 2), GRID_ORIGIN, 0.5),
            SparseLevel(feat_coarse, grid_coarse, (2, 2, 1), GRID_ORIGIN, 1.0),
        ]
        return sparse_deformable_aggregation(key_points, weights, levels, MIN_OCCUPANCY)


def _aggregation_gradients(
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Gradients of the aggregation on the device and of the reference loop on the CPU.

    Args:
        device: Device the aggregation runs on.

    Returns:
        Gradients of the keypoints, the weights and every level feature, the aggregation first.
    """
    torch.manual_seed(0)
    levels = [
        _random_level((6, 5, 4), voxel_size=0.5, num_voxels=40, channels=4),
        _random_level((3, 3, 2), voxel_size=1.0, num_voxels=6, channels=4),
    ]
    key_points = (torch.rand(1, 7, 3, 3, dtype=torch.float64) * 4.0 - 2.0) + torch.tensor(
        [0.5, 0.25, 0.5], dtype=torch.float64
    )
    weights = torch.randn(1, 7, 2 * 3, 2, dtype=torch.float64).softmax(dim=-2)
    projection = torch.randn(1, 7, 4, dtype=torch.float64)

    device_levels = [
        replace(
            level,
            feat=level.feat.to(device).requires_grad_(),
            index_grid=level.index_grid.to(device),
        )
        for level in levels
    ]
    device_inputs = [
        key_points.to(device).requires_grad_(),
        weights.to(device).requires_grad_(),
        *(level.feat for level in device_levels),
    ]
    features = sparse_deformable_aggregation(
        device_inputs[0], device_inputs[1], device_levels, MIN_OCCUPANCY
    )
    actual = torch.autograd.grad((features * projection.to(device)).sum(), device_inputs)

    inputs = [
        key_points.requires_grad_(),
        weights.requires_grad_(),
        *(level.feat.requires_grad_() for level in levels),
    ]
    reference = _reference(key_points, weights, levels)
    expected = torch.autograd.grad((reference * projection).sum(), inputs)
    return actual, expected


class TestSparseDeformableAggregation(unittest.TestCase):
    def test_aggregation_matches_the_plugin_contract(self) -> None:
        """The aggregation agrees with the plugin loop with autograd on and off.

        Input: two float64 levels, keypoints past the grid on every side, and softmaxed weights.
        Expected: the features match the reference loop on the forward path and under no_grad.
        """
        torch.manual_seed(0)
        levels = [
            _random_level((6, 5, 4), voxel_size=0.5, num_voxels=40, channels=4),
            _random_level((3, 3, 2), voxel_size=1.0, num_voxels=6, channels=4),
        ]
        # Keypoints reach past the grid on every side, so the bounds check is covered
        key_points = (torch.rand(1, 7, 3, 3, dtype=torch.float64) * 4.0 - 2.0) + torch.tensor(
            [0.5, 0.25, 0.5], dtype=torch.float64
        )
        weights = torch.randn(1, 7, 2 * 3, 2, dtype=torch.float64).softmax(dim=-2)

        expected = _reference(key_points, weights, levels)
        features = sparse_deformable_aggregation(key_points, weights, levels, MIN_OCCUPANCY)
        self.assertTrue(torch.allclose(features, expected))
        with torch.no_grad():
            features = sparse_deformable_aggregation(key_points, weights, levels, MIN_OCCUPANCY)
        self.assertTrue(torch.allclose(features, expected))

    def test_gradients_match_the_plugin_contract(self) -> None:
        """The backward of the aggregation agrees with the plugin loop.

        Input: two float64 levels, keypoints past the grid on every side, and the keypoints, the
        weights and the level features requiring grad.
        Expected: the gradients of all three match the gradients of the reference loop.
        """
        actual, expected = _aggregation_gradients(torch.device("cpu"))

        for gradient, expected_gradient in zip(actual, expected, strict=True):
            self.assertTrue(torch.allclose(gradient, expected_gradient))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_cuda_gradients_match_the_plugin_contract(self) -> None:
        """The CUDA backward of the aggregation agrees with the plugin loop.

        Input: the levels, keypoints and weights of the CPU gradient check, on the GPU.
        Expected: the gradients of the keypoints, the weights and the level features match the
        gradients of the reference loop on the CPU.
        """
        actual, expected = _aggregation_gradients(torch.device("cuda"))

        for gradient, expected_gradient in zip(actual, expected, strict=True):
            self.assertTrue(torch.allclose(gradient.cpu(), expected_gradient))

    def test_export_emits_one_aggregation_node_with_the_level_attributes(self) -> None:
        """
        Input: a TorchScript export of two levels with an int32 grid each, for one sample.
        Expected: one autoware::SparseDeformableAggregation node that takes the inputs in order,
        with the grid dims, voxel sizes, origin and occupancy floor as attributes, and outputs
        features of shape (1, 5, 8).
        """
        names = ["key_points", "weights", "feat_fine", "feat_coarse", "grid_fine", "grid_coarse"]
        inputs = (
            torch.rand(1, 5, 3, 3),
            torch.rand(1, 5, 6, 2).softmax(dim=-2),
            torch.rand(4, 8),
            torch.rand(2, 8),
            torch.randint(0, 4, (32,), dtype=torch.int32),
            torch.randint(0, 2, (4,), dtype=torch.int32),
        )
        buffer = io.BytesIO()

        torch.onnx.export(
            _TwoLevelAggregation(),
            inputs,
            buffer,
            input_names=names,
            output_names=["features"],
            opset_version=17,
            dynamo=False,
        )

        graph = onnx.load_from_string(buffer.getvalue()).graph
        (node,) = graph.node
        attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        self.assertEqual((node.domain, node.op_type), ("autoware", "SparseDeformableAggregation"))
        self.assertEqual(list(node.input), names)
        self.assertEqual(list(node.output), ["features"])
        self.assertEqual(attributes["grid_dims"], [4, 4, 2, 2, 2, 1])
        self.assertEqual(attributes["voxel_sizes"], [0.5, 1.0])
        self.assertTrue(
            torch.allclose(torch.tensor(attributes["grid_origin"]), torch.tensor(GRID_ORIGIN))
        )
        self.assertAlmostEqual(attributes["min_occupancy"], MIN_OCCUPANCY, delta=1e-7)
        dims = [dim.dim_value for dim in graph.output[0].type.tensor_type.shape.dim]
        self.assertEqual(dims, [1, 5, 8])
        grid_types = {value.name: value.type.tensor_type.elem_type for value in graph.input}
        self.assertEqual(grid_types["grid_fine"], onnx.TensorProto.INT32)
        self.assertEqual(grid_types["grid_coarse"], onnx.TensorProto.INT32)

    def test_export_refuses_batches_and_mixed_origins(self) -> None:
        """
        Input: an export of two samples, then an export of levels with two grid origins.
        Expected: ValueError for both, the plugin aggregates one sample on one origin.
        """
        fine = _random_level((4, 4, 2), 0.5, 6, 8)
        coarse = _random_level((2, 2, 1), 1.0, 2, 8)
        cases = [
            ("exports one sample", torch.zeros(2, 5, 3, 3), [fine, coarse]),
            (
                "share one grid origin",
                torch.zeros(1, 5, 3, 3),
                [fine, replace(coarse, grid_origin=(0.0, 0.0, 0.0))],
            ),
        ]
        for match, key_points, levels in cases:
            weights = torch.full((key_points.shape[0], 5, 6, 2), 1.0 / 6.0)
            with (
                self.subTest(match=match),
                mock.patch("torch.onnx.is_in_onnx_export", return_value=True),
                self.assertRaisesRegex(ValueError, match),
            ):
                sparse_deformable_aggregation(key_points, weights, levels, MIN_OCCUPANCY)
