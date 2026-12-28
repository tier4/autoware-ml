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

"""Unit tests for the multi-scale deformable attention of RT-DETRv2."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import tempfile
import unittest
import warnings

from jaxtyping import Bool, Float
import numpy as np
import onnx
import onnxruntime
import torch
from torch import Tensor

from autoware_ml.models.detection2d.layers.ms_deformable_attention import (
    MSDeformableAttention,
    deformable_attention_core,
)

# A non-square level, so a swapped x and y would land elsewhere.
HEIGHT, WIDTH = 4, 8


class _DeformableAttentionTestCase(unittest.TestCase):
    """The fixtures shared by the deformable attention tests."""

    @staticmethod
    def _ramp(height: int = HEIGHT, width: int = WIDTH) -> Float[Tensor, "1 num_values 1 2"]:
        """Build the values of a level whose two channels are the column and row of each pixel.

        Bilinear sampling inside the map then returns the sampled pixel coordinates exactly.

        Args:
            height: Level height.
            width: Level width.

        Returns:
            The values of one image and one head, flattened row by row.
        """
        rows, cols = torch.meshgrid(
            torch.arange(height, dtype=torch.float32),
            torch.arange(width, dtype=torch.float32),
            indexing="ij",
        )
        return torch.stack([cols, rows], dim=-1).reshape(1, height * width, 1, 2)

    @staticmethod
    def _bilinear(
        level: Float[Tensor, "channels height width"], x: float, y: float
    ) -> Float[Tensor, " channels"]:
        """Sample a level at normalized ``(x, y)`` pixel by pixel, zero outside the map.

        Args:
            level: The level to sample.
            x: Normalized column coordinate.
            y: Normalized row coordinate.

        Returns:
            The bilinear sample of every channel.
        """
        channels, height, width = level.shape
        col, row = x * width - 0.5, y * height - 0.5
        col0, row0 = math.floor(col), math.floor(row)
        sample = torch.zeros(channels)
        for r, c in ((row0, col0), (row0, col0 + 1), (row0 + 1, col0), (row0 + 1, col0 + 1)):
            if 0 <= r < height and 0 <= c < width:
                sample += level[:, r, c] * (1 - abs(row - r)) * (1 - abs(col - c))
        return sample

    @staticmethod
    def _reference_attention(
        attention: MSDeformableAttention,
        query: Float[Tensor, "batch_size num_queries embed_dim"],
        reference_points: Float[Tensor, "batch_size num_queries 1 4"],
        value: Float[Tensor, "batch_size num_values embed_dim"],
        shapes: list[tuple[int, int]],
        value_mask: Bool[Tensor, "batch_size num_values"],
    ) -> Float[Tensor, "batch_size num_queries embed_dim"]:
        """Compute the attention one batch entry, query, head and point at a time.

        Args:
            attention: The attention whose weights are used.
            query: Queries.
            reference_points: Reference box of every query.
            value: Values of every level.
            shapes: ``(height, width)`` of each level.
            value_mask: True for the values that are kept.

        Returns:
            The attended features.
        """
        batch_size, num_queries, _ = query.shape
        num_heads, head_dim = attention.num_heads, attention.head_dim
        points = attention.num_points_list
        projected = attention.value_proj(value) * value_mask[..., None]
        offsets = attention.sampling_offsets(query).reshape(
            batch_size, num_queries, num_heads, sum(points), 2
        )
        weights = attention.attention_weights(query).reshape(
            batch_size, num_queries, num_heads, sum(points)
        )
        weights = weights.softmax(-1)
        starts = [0, *itertools.accumulate(height * width for height, width in shapes)]
        out = torch.zeros(batch_size, num_queries, num_heads * head_dim)
        for b, q, h in itertools.product(range(batch_size), range(num_queries), range(num_heads)):
            center, size = reference_points[b, q, 0, :2], reference_points[b, q, 0, 2:]
            point = 0
            for level, ((height, width), count) in enumerate(zip(shapes, points, strict=True)):
                channels = slice(h * head_dim, (h + 1) * head_dim)
                level_value = projected[b, starts[level] : starts[level + 1], channels]
                level_value = level_value.T.reshape(head_dim, height, width)
                for _ in range(count):
                    x, y = center + offsets[b, q, h, point] / count * size * attention.offset_scale
                    out[b, q, channels] += weights[
                        b, q, h, point
                    ] * _DeformableAttentionTestCase._bilinear(level_value, x, y)
                    point += 1
        return attention.output_proj(out)


class TestDeformableAttentionCore(_DeformableAttentionTestCase):
    """The sampling and weighting of the deformable attention."""

    def test_samples_x_along_the_width_and_y_along_the_height(self) -> None:
        """Test that x samples along the width and y along the height.

        Input: the coordinate ramp of a 4 x 8 level, sampled at normalized (x, y) =
        (0.6, 0.45) with weight 1.
        Expected: column 0.6 * 8 - 0.5 = 4.3 and row 0.45 * 4 - 0.5 = 1.3, since pixel centers
        sit at half-pixel offsets.
        Check: the two output channels.
        """
        out = deformable_attention_core(
            self._ramp(),
            [(HEIGHT, WIDTH)],
            torch.tensor([0.6, 0.45]).reshape(1, 1, 1, 1, 2),
            torch.ones(1, 1, 1, 1),
            [1],
        )

        torch.testing.assert_close(out, torch.tensor([[[4.3, 1.3]]]))

    def test_points_outside_the_map_sample_zeros(self) -> None:
        """Test that points outside the map sample zeros.

        Input: a level of ones, sampled at a point beyond its right edge with weight 1.
        Expected: zero, as with the zero padding of ``grid_sample``.
        Check: the output.
        """
        out = deformable_attention_core(
            torch.ones(1, HEIGHT * WIDTH, 1, 2),
            [(HEIGHT, WIDTH)],
            torch.tensor([1.5, 0.5]).reshape(1, 1, 1, 1, 2),
            torch.ones(1, 1, 1, 1),
            [1],
        )

        torch.testing.assert_close(out, torch.zeros(1, 1, 2))

    def test_each_level_takes_its_own_points_and_weights(self) -> None:
        """Test that each level takes its own points and weights.

        Input: the coordinate ramps of a 4 x 8 and a 2 x 4 level, 2 points on the first at
        (0.6, 0.45) and (0.3, 0.6), 1 on the second at (0.5, 0.75), with weights 0.2, 0.3 and
        0.5.
        Expected: the points sample (column, row) = (4.3, 1.3), (1.9, 1.9) and (1.5, 1.0), so
        the weighted sum is (2.18, 1.33). It holds only if the values, the points and the
        weights are all split by level.
        Check: the output.
        """
        value = torch.concat([self._ramp(), self._ramp(2, 4)], dim=1)
        locations = torch.tensor([[0.6, 0.45], [0.3, 0.6], [0.5, 0.75]]).reshape(1, 1, 1, 3, 2)

        out = deformable_attention_core(
            value,
            [(HEIGHT, WIDTH), (2, 4)],
            locations,
            torch.tensor([0.2, 0.3, 0.5]).reshape(1, 1, 1, 3),
            [2, 1],
        )

        torch.testing.assert_close(out, torch.tensor([[[2.18, 1.33]]]))


class TestMSDeformableAttention(_DeformableAttentionTestCase):
    """The deformable attention module."""

    def test_offsets_scale_with_the_box_and_the_point_count(self) -> None:
        """Test that the offsets scale with the box size and the point count.

        Input: a single-head attention over the coordinate ramp with identity projections and
        two points, whose offsets are set to (1, -1) and (-2, 2). The weights select one
        point at a time. The reference box is (0.5, 0.5, 0.4, 0.2).
        Expected: point k sits at center + offset_k * box size * 0.5 / ``num_points``, that is
        (0.6, 0.45) and (0.3, 0.6). They sample (column, row) = (4.3, 1.3) and (1.9, 1.9).
        Check: the output for each selected point.
        """
        attention = MSDeformableAttention(embed_dim=2, num_heads=1, num_levels=1, num_points=2)
        with torch.no_grad():
            for proj in (attention.value_proj, attention.output_proj):
                proj.weight.copy_(torch.eye(2))
                proj.bias.zero_()
            attention.sampling_offsets.bias.copy_(torch.tensor([1.0, -1.0, -2.0, 2.0]))
        reference = torch.tensor([0.5, 0.5, 0.4, 0.2]).reshape(1, 1, 1, 4)

        for point, expected in ((0, [4.3, 1.3]), (1, [1.9, 1.9])):
            with self.subTest(point=point):
                with torch.no_grad():
                    selection = torch.full((2,), -1e4)
                    selection[point] = 0.0
                    attention.attention_weights.bias.copy_(selection)

                    out = attention(
                        torch.zeros(1, 1, 2),
                        reference,
                        self._ramp().reshape(1, -1, 2),
                        [(HEIGHT, WIDTH)],
                    )

                torch.testing.assert_close(out, torch.tensor([[expected]]))

    def test_initial_points_spread_outwards_with_uniform_weights(self) -> None:
        """Test that the initial points spread outwards with uniform weights.

        Input: a fresh attention of 8 heads with 2 points on the first level and 1 on the
        second.
        Expected: head h points along angle 2 pi h / 8, scaled so that its larger coordinate
        is 1, so the diagonal heads point at (1, 1) and not (0.71, 0.71); on each level, the
        k-th point is k times as far as the first; the weights start uniform.
        Check: the offset biases, and the zero weights of the offset and weight layers.
        """
        attention = MSDeformableAttention(
            embed_dim=16, num_heads=8, num_levels=2, num_points=[2, 1]
        )

        offsets = attention.sampling_offsets.bias.reshape(8, 3, 2)
        directions = torch.tensor(
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0]]
            + [[-1.0, 0.0], [-1.0, -1.0], [0.0, -1.0], [1.0, -1.0]]
        )
        distances = torch.tensor([1.0, 2.0, 1.0]).reshape(1, 3, 1)
        torch.testing.assert_close(offsets, directions[:, None] * distances, atol=1e-5, rtol=0)
        self.assertEqual(attention.sampling_offsets.weight.abs().sum().item(), 0.0)
        self.assertEqual(attention.attention_weights.weight.abs().sum().item(), 0.0)
        self.assertEqual(attention.attention_weights.bias.abs().sum().item(), 0.0)

    def test_rejects_wrong_point_counts_and_channels_not_divisible_by_heads(self) -> None:
        """Test that wrong level and point counts and channels not divisible by heads are refused.

        Input: two point counts for three levels; no level; a level of no point, given as a
            list and as one count; and 30 channels for 8 heads.
        Expected: each is refused at construction, instead of a level silently left out or an
            error from the parameter initialization that does not name the argument.
        Check: a ValueError naming the cause is raised for each.
        """
        cases = (
            ("two counts for three levels", 8, 2, 3, [4, 4], "one count per level"),
            ("no level", 8, 2, 0, 4, "num_levels must be positive"),
            ("a level of no point", 8, 2, 2, [0, 2], "at least one sampling point"),
            ("no point on any level", 8, 2, 2, 0, "at least one sampling point"),
            ("30 channels for 8 heads", 30, 8, 4, 4, "divisible"),
        )
        for name, embed_dim, num_heads, num_levels, num_points, message in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, message):
                MSDeformableAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_levels=num_levels,
                    num_points=num_points,
                )

    def test_rejects_level_shapes_that_do_not_match_the_values(self) -> None:
        """Test that forward refuses level shapes that do not cover the values exactly.

        Input: an attention over two levels, 4 x 8 and 2 x 4, so 40 values; called with 45
            and with 38 values, and with one shape for the two levels.
        Expected: each refused naming the mismatch, instead of the extra values silently
            dropped or a reshape error that does not say why.
        Check: the ValueError and its message.
        """
        attention = MSDeformableAttention(embed_dim=8, num_heads=2, num_levels=2, num_points=2)
        query = torch.zeros(1, 3, 8)
        reference_points = torch.full((1, 3, 1, 4), 0.5)
        cases = (
            ("45 values", 45, [(4, 8), (2, 4)], "holds 45 values"),
            ("38 values", 38, [(4, 8), (2, 4)], "holds 38 values"),
            ("one shape for two levels", 32, [(4, 8)], "1 shapes for 2 levels"),
        )
        for name, num_values, shapes, message in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, message):
                attention(query, reference_points, torch.zeros(1, num_values, 8), shapes)

    def test_core_rejects_values_its_level_shapes_do_not_cover(self) -> None:
        """Test that the core refuses values its level shapes do not cover, called directly.

        Input: deformable_attention_core over a 4 x 8 and a 2 x 4 level, so 40 values, called
            with 45 and with 38 values.
        Expected: each refused naming the counts, instead of the extra values silently
            dropped or a reshape error that does not say why.
        Check: the ValueError and its message.
        """
        for num_values in (45, 38):
            with (
                self.subTest(num_values=num_values),
                self.assertRaisesRegex(ValueError, f"holds {num_values} values.*cover 40"),
            ):
                deformable_attention_core(
                    torch.randn(1, num_values, 2, 4),
                    [(4, 8), (2, 4)],
                    torch.rand(1, 3, 2, 6, 2),
                    torch.rand(1, 3, 2, 6),
                    [4, 2],
                )

    def test_seeded_output_matches_the_official_code(self) -> None:
        """Test that a seeded attention reproduces the official output in float32 and bfloat16.

        Input: an attention over a 4 x 8 and a 2 x 4 level with 4 and 2 points, every
            parameter shifted by seeded noise (so the offsets and weights are not their
            initial zeros), seeded queries and values, three reference boxes and two masked
            values; run in float32, then with the module and the inputs cast to bfloat16.
        Expected: the outputs of the three queries that ``MSDeformableAttention`` of
            lyuwenyu/RT-DETR@df2a96c gives with the same weights and inputs, in each dtype. They
            were made by loading the state dict of this module, after the same seeded shift,
            into ``MSDeformableAttention`` of ``rtdetrv2_pytorch/src/zoo/rtdetr/
            rtdetrv2_decoder.py`` and running it on these inputs, cast to each dtype.
        Check: the outputs against the official ones, to 1e-6 in float32 and to one bfloat16
            step below 2 in bfloat16, so another kernel build rounding differently still passes.
        """
        torch.manual_seed(0)
        attention = MSDeformableAttention(embed_dim=8, num_heads=2, num_levels=2, num_points=[4, 2])
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for _, parameter in sorted(attention.named_parameters()):
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
        shapes = [(HEIGHT, WIDTH), (HEIGHT // 2, WIDTH // 2)]
        generator = torch.Generator().manual_seed(5)
        query = torch.randn(1, 3, 8, generator=generator)
        reference = torch.tensor(
            [[[[0.3, 0.4, 0.2, 0.3]], [[0.7, 0.6, 0.4, 0.2]], [[0.5, 0.5, 0.1, 0.1]]]]
        )
        value = torch.randn(1, 40, 8, generator=generator)
        mask = torch.ones(1, 40, dtype=torch.bool)
        mask[0, 6:8] = False
        cases = (
            (
                torch.float32,
                [
                    [-0.7195879, -0.9979215, -1.6403658, 0.4397174],
                    [-0.4261510, 0.9773239, -0.0338956, -0.7563437],
                    [-0.0885072, -0.1520297, 1.0023755, -0.5526201],
                    [1.1054429, 0.1625579, 0.7306762, 0.4040165],
                    [-0.4215580, -0.1333348, 0.5545291, -0.2302657],
                    [0.6568655, -0.1051753, 0.1585166, 0.6678743],
                ],
                1e-6,
            ),
            (
                torch.bfloat16,
                [
                    [-0.7148438, -0.9921875, -1.6328125, 0.4414062],
                    [-0.4355469, 0.9687500, -0.0346680, -0.7460938],
                    [-0.0834961, -0.1533203, 0.9882812, -0.5507812],
                    [1.1015625, 0.1728516, 0.7382812, 0.3945312],
                    [-0.4199219, -0.1298828, 0.5625000, -0.2343750],
                    [0.6601562, -0.1103516, 0.1582031, 0.6718750],
                ],
                2**-7,
            ),
        )
        for dtype, expected, tolerance in cases:
            with self.subTest(dtype=dtype):
                attention = attention.to(dtype)

                with torch.no_grad():
                    output = attention(
                        query.to(dtype), reference.to(dtype), value.to(dtype), shapes, mask
                    )

                self.assertEqual(output.dtype, dtype)
                torch.testing.assert_close(
                    output[0].float().reshape(6, 4),
                    torch.tensor(expected),
                    rtol=0,
                    atol=tolerance,
                )

    def test_matches_a_point_by_point_reference(self) -> None:
        """Test that the attention matches a point-by-point reference.

        Input: 2 images, 3 queries, 2 heads, a 4 x 8 level of 3 points and a 2 x 4 level of 1,
        ``offset_scale=0.7``, random weights including the biases of the projections, and a
        random ``value_mask``.
        Expected: the output of a reference that samples one batch entry, query, head and
        point at a time with explicit bilinear weights, so the layout of the batch, heads and
        points, the scaling of the offsets and the order of the mask and the value projection
        all follow the definition.
        Check: the output against the reference.
        """
        torch.manual_seed(0)
        attention = MSDeformableAttention(
            embed_dim=8, num_heads=2, num_levels=2, num_points=[3, 1], offset_scale=0.7
        )
        with torch.no_grad():
            for layer in (attention.sampling_offsets, attention.attention_weights):
                layer.weight.normal_(std=0.1)
            attention.value_proj.bias.normal_()
            attention.output_proj.bias.normal_()
        shapes = [(HEIGHT, WIDTH), (2, 4)]
        query = torch.randn(2, 3, 8)
        reference = torch.rand(2, 3, 1, 4) * torch.tensor([0.6, 0.6, 0.4, 0.4]) + 0.2
        value = torch.randn(2, HEIGHT * WIDTH + 2 * 4, 8)
        value_mask = torch.rand(2, HEIGHT * WIDTH + 2 * 4) > 0.3

        with torch.no_grad():
            out = attention(query, reference, value, shapes, value_mask)
            expected = self._reference_attention(
                attention, query, reference, value, shapes, value_mask
            )

        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    def test_exports_to_onnx_opset_17_and_onnxruntime_matches_eager(self) -> None:
        """Test that the attention exports at opset 17 with both exporters and runs the same.

        Input: an attention over a 4 x 8 and a 2 x 4 level with 4 and 2 points, exported at
            opset 17 by the dynamo exporter, which Tensor.split made fail below opset 18, and by
            the legacy exporter, which the opset 17 task configs use.
        Expected: each export is at opset 17, samples with the standard GridSample operator
            so no custom op is needed, onnxruntime reproduces the eager output, and the
            exporters trace the attention without a TracerWarning.
        Check: the opset, the GridSample node and the domains of the graph nodes, the
            onnxruntime output against eager, and the warnings raised while exporting.
        """
        shapes = [(HEIGHT, WIDTH), (HEIGHT // 2, WIDTH // 2)]

        class Attention(torch.nn.Module):
            """The attention with its level shapes fixed, as the exported graph takes them."""

            def __init__(self) -> None:
                """Initialize the wrapped attention."""
                super().__init__()
                self.attention = MSDeformableAttention(
                    embed_dim=8, num_heads=2, num_levels=2, num_points=[4, 2]
                )

            def forward(
                self,
                query: Float[Tensor, "batch_size num_queries embed_dim"],
                reference_points: Float[Tensor, "batch_size num_queries 1 4"],
                value: Float[Tensor, "batch_size num_values embed_dim"],
            ) -> Float[Tensor, "batch_size num_queries embed_dim"]:
                """Attend over the fixed levels.

                Args:
                    query: Queries.
                    reference_points: Reference box of every query.
                    value: Values of both levels.

                Returns:
                    Attended features.
                """
                return self.attention(query, reference_points, value, shapes)

        torch.manual_seed(0)
        args = (
            torch.randn(1, 3, 8),
            torch.rand(1, 3, 1, 4),
            torch.randn(1, sum(height * width for height, width in shapes), 8),
        )

        model = Attention().eval()
        with torch.no_grad():
            expected = model(*args).numpy()

        for dynamo in (True, False):
            with (
                self.subTest(dynamo=dynamo),
                tempfile.TemporaryDirectory() as directory,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                path = Path(directory) / "attention.onnx"
                torch.onnx.export(
                    model,
                    args,
                    str(path),
                    dynamo=dynamo,
                    opset_version=17,
                    input_names=["query", "reference_points", "value"],
                )
                tracer_warnings = [
                    str(warning.message)
                    for warning in caught
                    if issubclass(warning.category, torch.jit.TracerWarning)
                ]
                self.assertEqual(tracer_warnings, [])
                exported = onnx.load(str(path))
                session = onnxruntime.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
                output = session.run(
                    None,
                    {
                        name: tensor.numpy()
                        for name, tensor in zip(
                            ("query", "reference_points", "value"), args, strict=True
                        )
                    },
                )[0]

                opset_versions = {entry.domain: entry.version for entry in exported.opset_import}
                self.assertEqual(opset_versions.get("", opset_versions.get("ai.onnx")), 17)
                nodes = exported.graph.node
                self.assertIn("GridSample", {node.op_type for node in nodes})
                self.assertEqual({node.domain for node in nodes} - {"", "ai.onnx"}, set())
                np.testing.assert_allclose(output, expected, rtol=0, atol=1e-5)

    def test_state_dict_follows_rt_detr_v2_checkpoints(self) -> None:
        """Test that the state dict follows the attention layout of RT-DETRv2 checkpoints.

        Input: the attention of the RT-DETRv2 decoder layers: 256 channels, 8 heads, 3
        levels of 4 points.
        Expected: the entries and shapes of the cross-attention in RT-DETRv2 checkpoints of
        the official code, including the persistent ``num_points_scale`` buffer.
        Check: the state dict shapes.
        """
        attention = MSDeformableAttention(embed_dim=256, num_heads=8, num_levels=3, num_points=4)

        self.assertEqual(
            {key: tuple(value.shape) for key, value in attention.state_dict().items()},
            {
                "num_points_scale": (12,),
                "sampling_offsets.weight": (192, 256),
                "sampling_offsets.bias": (192,),
                "attention_weights.weight": (96, 256),
                "attention_weights.bias": (96,),
                "value_proj.weight": (256, 256),
                "value_proj.bias": (256,),
                "output_proj.weight": (256, 256),
                "output_proj.bias": (256,),
            },
        )

    def test_value_mask_zeroes_the_padding_after_the_value_projection(self) -> None:
        """Test that the value mask zeroes the projected values of the padding.

        Input: an attention over two levels with a non-zero value projection bias and random
        values, the right half of every level marked as padding by ``value_mask``.
        Expected: the output equals that of the attention whose projected values are zeroed
        at the padding, as the official code masks after the projection; masking the values
        before it differs, since the bias would reach the padding.
        Check: the masked output against both.
        """
        torch.manual_seed(0)
        attention = MSDeformableAttention(embed_dim=16, num_heads=2, num_levels=2, num_points=2)
        with torch.no_grad():
            attention.value_proj.bias.uniform_(0.5, 1.0)
        shapes = [(HEIGHT, WIDTH), (2, 4)]
        query = torch.randn(1, 5, 16)
        reference = torch.tensor([0.5, 0.5, 0.8, 0.8]).expand(1, 5, 1, 4)
        value = torch.randn(1, HEIGHT * WIDTH + 2 * 4, 16)
        value_mask = torch.concat(
            [(torch.arange(width) < width // 2).tile(height) for height, width in shapes]
        )[None]

        masked = attention(query, reference, value, shapes, value_mask)

        handle = attention.value_proj.register_forward_hook(
            lambda module, inputs, output: output * value_mask[..., None]
        )
        projected_then_zeroed = attention(query, reference, value, shapes)
        handle.remove()
        torch.testing.assert_close(masked, projected_then_zeroed)
        zeroed_then_projected = attention(query, reference, value * value_mask[..., None], shapes)
        self.assertFalse(torch.allclose(masked, zeroed_then_projected))

    def test_gradients_reach_every_parameter_the_queries_and_the_values(self) -> None:
        """Test that gradients reach every parameter, the queries and the values.

        Input: an attention with 3 points on the first level and 1 on the second, and random
        queries, boxes and values that require gradients. The offset and weight layers are
        randomized: freshly initialized, their weights are zero, so they ignore the queries.
        Expected: a loss on the output reaches every parameter, the queries and the values.
        Check: every gradient is present and non-zero.
        """
        torch.manual_seed(0)
        attention = MSDeformableAttention(
            embed_dim=16, num_heads=2, num_levels=2, num_points=[3, 1]
        )
        torch.nn.init.normal_(attention.sampling_offsets.weight, std=0.1)
        torch.nn.init.normal_(attention.attention_weights.weight, std=0.1)
        query = torch.randn(2, 5, 16, requires_grad=True)
        value = torch.randn(2, HEIGHT * WIDTH + 2 * 4, 16, requires_grad=True)
        reference = torch.rand(2, 5, 1, 4) * 0.5 + 0.25

        out = attention(query, reference, value, [(HEIGHT, WIDTH), (2, 4)])
        (out * torch.randn_like(out)).sum().backward()

        for name, param in attention.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)
        self.assertGreater(query.grad.abs().sum().item(), 0.0)
        self.assertGreater(value.grad.abs().sum().item(), 0.0)
