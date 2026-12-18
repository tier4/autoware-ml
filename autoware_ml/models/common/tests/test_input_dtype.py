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

"""Unit tests for the layers that compute in the dtype of their input."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from autoware_ml.models.common.layers.input_dtype import (
    Conv2d,
    LayerNorm,
    Linear,
    MultiheadAttention,
    resolve_dtype,
)


class TestInputDtypeLayers(unittest.TestCase):
    def test_layers_follow_the_input_dtype_with_fp32_parameters(self) -> None:
        """
        Input: bf16 inputs to the linear, convolution and norm layers.
        Expected: bf16 outputs, the parameters and their gradients stay fp32.
        """
        layers = (Linear(4, 4), LayerNorm(4), Conv2d(4, 4, kernel_size=1))
        inputs = (
            torch.randn(2, 4, dtype=torch.bfloat16),
            torch.randn(2, 4, dtype=torch.bfloat16),
            torch.randn(1, 4, 3, 3, dtype=torch.bfloat16),
        )
        for layer, value in zip(layers, inputs, strict=True):
            with self.subTest(layer=type(layer).__name__):
                output = layer(value)
                output.float().sum().backward()
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(layer.weight.dtype, torch.float32)
                self.assertEqual(layer.weight.grad.dtype, torch.float32)

    def test_layers_trace_no_cast_when_the_input_has_their_dtype(self) -> None:
        """
        Input: fp32 inputs to the linear, convolution and norm layers, traced.
        Expected: no ``aten::to`` in the graphs, so an fp32 export equals the torch layers' one.
        """
        layers = (Linear(4, 4), Conv2d(4, 4, kernel_size=1), LayerNorm(4))
        inputs = (torch.randn(2, 4), torch.randn(1, 4, 3, 3), torch.randn(2, 4))
        for layer, value in zip(layers, inputs, strict=True):
            with self.subTest(layer=type(layer).__name__):
                graph = torch.jit.trace(layer.eval(), value).inlined_graph
                self.assertNotIn("aten::to", [node.kind() for node in graph.nodes()])

    def test_attention_matches_torch_with_its_parameters_and_masks(self) -> None:
        """
        Input: an ``nn.MultiheadAttention`` state dict, a blocking mask and a key padding mask.
        Expected: the attention loads it unchanged and returns the torch output in fp32.
        """
        torch.manual_seed(0)
        reference = nn.MultiheadAttention(8, 2, batch_first=True).eval()
        attention = MultiheadAttention(8, 2).eval()
        attention.load_state_dict(reference.state_dict())
        query, key = torch.randn(2, 3, 8), torch.randn(2, 4, 8)
        attn_mask = torch.tensor([[False, True, False, False]] * 3)
        key_padding_mask = torch.tensor([[False, False, False, True], [False] * 4])

        output = attention(query, key, key, attn_mask=attn_mask, key_padding_mask=key_padding_mask)

        expected = reference(
            query, key, key, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )[0]
        torch.testing.assert_close(output, expected)

    def test_resolve_dtype_takes_floating_names_only(self) -> None:
        """Input: a floating and an integer dtype name. Expected: the dtype, then a ValueError."""
        self.assertEqual(resolve_dtype("bfloat16"), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "floating"):
            resolve_dtype("int32")


if __name__ == "__main__":
    unittest.main()
