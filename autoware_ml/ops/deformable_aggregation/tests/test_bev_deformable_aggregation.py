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

"""Tests for the BEV deformable aggregation operator."""

from __future__ import annotations

import io
import unittest

import onnx
import onnxruntime
import torch
import torch.nn as nn

from autoware_ml.dataclasses.models.detection3d.bev_level import BEVLevel
from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import (
    bev_deformable_aggregation,
)


def _two_by_two() -> torch.Tensor:
    """Map of one sample, two channels, rows y and columns x."""
    return torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]]])


class _BEVAggregation(nn.Module):
    """One level aggregation at the export boundary."""

    def forward(
        self, key_points: torch.Tensor, weights: torch.Tensor, feat: torch.Tensor
    ) -> torch.Tensor:
        return bev_deformable_aggregation(
            key_points, weights, [BEVLevel(feat, grid_origin=(-4.0, -4.0), cell_size=0.5)]
        )


class TestBEVDeformableAggregation(unittest.TestCase):
    def test_aggregation_weights_every_level_and_keypoint_per_group(self) -> None:
        """
        Input: a fine level of 2x2 cells and a coarse level of one cell, two keypoints, and weights
        that pick one sample per group: group 0 the fine sample of the second keypoint, group 1 the
        coarse sample of the first.
        Expected: features [[[4.0, 7.0]]].
        """
        fine = BEVLevel(_two_by_two(), grid_origin=(0.0, 0.0), cell_size=1.0)
        coarse = BEVLevel(torch.full((1, 2, 1, 1), 7.0), grid_origin=(0.0, 0.0), cell_size=2.0)
        # The first keypoint sits at the center of the coarse cell, the second of a fine one
        key_points = torch.tensor([[[[1.0, 1.0, 0.0], [1.5, 1.5, 0.0]]]])
        # Two groups of one channel: the first reads the second fine sample, the second the first
        # coarse sample
        weights = torch.zeros((1, 1, 4, 2))
        weights[0, 0, 1, 0] = 1.0
        weights[0, 0, 2, 1] = 1.0

        features = bev_deformable_aggregation(key_points, weights, [fine, coarse])

        self.assertTrue(torch.allclose(features, torch.tensor([[[4.0, 7.0]]])))

    def test_each_group_weights_its_contiguous_channels(self) -> None:
        """
        Input: a one cell map of four channels with values 1 to 4, one keypoint on it, and two
        groups of two channels weighted 0.25 and 0.75.
        Expected: the first two channels scaled by 0.25 and the last two by 0.75, features
        [[[0.25, 0.5, 2.25, 3.0]]].
        """
        level = BEVLevel(
            torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]]),
            grid_origin=(0.0, 0.0),
            cell_size=1.0,
        )
        key_points = torch.tensor([[[[0.5, 0.5, 0.0]]]])
        weights = torch.tensor([[[[0.25, 0.75]]]])

        features = bev_deformable_aggregation(key_points, weights, [level])

        self.assertTrue(torch.allclose(features, torch.tensor([[[0.25, 0.5, 2.25, 3.0]]])))

    def test_export_samples_the_map_with_standard_onnx_ops(self) -> None:
        """
        Input: a TorchScript export of one level, for one sample with random keypoints, weights
        and map.
        Expected: row gathers, no GridSample and no custom domain, and ONNX Runtime returns the
        features of the eager aggregation.
        """
        names = ["key_points", "weights", "bev"]
        inputs = (
            torch.rand(1, 5, 3, 3),
            torch.rand(1, 5, 3, 2).softmax(dim=-2),
            torch.rand(1, 8, 16, 16),
        )
        buffer = io.BytesIO()

        torch.onnx.export(
            _BEVAggregation(),
            inputs,
            buffer,
            input_names=names,
            output_names=["features"],
            opset_version=17,
            dynamo=False,
        )

        graph = onnx.load_from_string(buffer.getvalue()).graph
        op_types = {node.op_type for node in graph.node}
        self.assertIn("Gather", op_types)
        self.assertNotIn("GridSample", op_types)
        self.assertTrue(all(node.domain in ("", "ai.onnx") for node in graph.node))

        session = onnxruntime.InferenceSession(
            buffer.getvalue(), providers=["CPUExecutionProvider"]
        )
        (exported,) = session.run(
            None, {name: tensor.numpy() for name, tensor in zip(names, inputs, strict=True)}
        )
        expected = _BEVAggregation()(*inputs)
        self.assertTrue(torch.allclose(torch.from_numpy(exported), expected, atol=1e-5))
