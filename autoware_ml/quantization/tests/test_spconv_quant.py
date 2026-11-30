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

"""Tests for quantizing sparse convolutions on modelopt's registry."""

from __future__ import annotations

import copy
import unittest

import torch
from modelopt.torch.quantization.tensor_quant import fake_tensor_quant
from torch import nn

from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.quantization.config import Precision
from autoware_ml.quantization.core.replace import replace_quantizable_modules

if IS_SPCONV_AVAILABLE:
    import spconv.pytorch as spconv
    from spconv.pytorch.core import SparseConvTensor

    from autoware_ml.ops.submanifold_conv_spconv import SpconvSubMConv3d


@unittest.skipUnless(IS_SPCONV_AVAILABLE, "needs spconv")
class TestSparseConvolutionConversion(unittest.TestCase):
    """Both submanifold convolutions a model can hold become quantized modules."""

    def test_spconv_and_the_autocast_safe_class_convert(self) -> None:
        """Test that the ``spconv`` kind converts both submanifold convolution classes.

        Input: spconv's ``SubMConv3d`` and ``SpconvSubMConv3d``, which overrides forward.
        Expected: both are converted and keep their class.
        Check: ``isinstance`` and the presence of the two quantizers on each.
        """
        model = nn.ModuleDict(
            {
                "plain": spconv.SubMConv3d(8, 8, 3, indice_key="a"),
                "autocast_safe": SpconvSubMConv3d(8, 8, 3, indice_key="b"),
            }
        )
        replace_quantizable_modules(model, kinds=("spconv",), precision=Precision.INT8)
        for name, cls in (("plain", spconv.SubMConv3d), ("autocast_safe", SpconvSubMConv3d)):
            self.assertIsInstance(model[name], cls, name)
            self.assertTrue(hasattr(model[name], "input_quantizer"), name)
            self.assertTrue(hasattr(model[name], "weight_quantizer"), name)

    def test_fp8_is_not_available_for_sparse_convolutions(self) -> None:
        """Test that a sparse convolution cannot be converted at FP8.

        Input: a ``SubMConv3d`` and the ``spconv`` kind at FP8.
        Expected: ``NotImplementedError`` naming the precision.
        Check: the error message.
        """
        model = nn.ModuleDict({"plain": spconv.SubMConv3d(8, 8, 3, indice_key="a")})
        with self.assertRaisesRegex(NotImplementedError, "fp8"):
            replace_quantizable_modules(model, kinds=("spconv",), precision=Precision.FP8)


@unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(), "spconv's kernels need a CUDA device"
)
class TestQuantizedForward(unittest.TestCase):
    """The quantized module quantizes features and weight around the original forward."""

    def setUp(self) -> None:
        """Build an ``SpconvSubMConv3d`` and a two-sample random sparse tensor on the GPU."""
        torch.manual_seed(0)
        device = torch.device("cuda")
        self.layer = SpconvSubMConv3d(16, 16, 3, indice_key="k").to(device).eval()
        generator = torch.Generator().manual_seed(0)
        coords = torch.unique(torch.randint(0, 32, (2000, 3), generator=generator), dim=0)
        batch = (torch.arange(coords.shape[0]) >= coords.shape[0] // 2).int().unsqueeze(1)
        indices = torch.cat([batch, coords.int()], dim=1).to(device)
        features = torch.randn(coords.shape[0], 16, generator=generator).to(device)
        self.x = SparseConvTensor(features, indices, [32, 32, 32], 2)

    def converted(self, quantizers_enabled: bool) -> nn.Module:
        """Convert a copy of the layer.

        Args:
            quantizers_enabled: Whether the copy's two quantizers stay enabled.

        Returns:
            The converted copy.
        """
        model = nn.ModuleDict({"layer": copy.deepcopy(self.layer)})
        replace_quantizable_modules(
            model, kinds=("spconv",), precision=Precision.INT8, calibrator="max"
        )
        if not quantizers_enabled:
            model["layer"].input_quantizer.disable()
            model["layer"].weight_quantizer.disable()
        return model["layer"]

    def test_half_precision_features_are_cast_to_the_weight_dtype(self) -> None:
        """Test that the converted layer still runs the forward of ``SpconvSubMConv3d``.

        Input: fp16 features against fp32 weights, quantizers disabled.
        Expected: the features are cast as ``SpconvSubMConv3d.forward`` does.
        Check: the call succeeds and returns fp32 features.
        """
        half = self.x.replace_feature(self.x.features.half())
        with torch.no_grad():
            y = self.converted(quantizers_enabled=False)(half)
        self.assertEqual(y.features.dtype, torch.float32)

    def test_quantizers_off_reproduce_the_layer_under_autocast(self) -> None:
        """Test that a converted layer with its quantizers disabled equals the layer.

        Input: the sparse tensor under fp16 autocast, through the layer and its converted copy.
        Expected: the copy runs in fp32 like the layer and returns the same features.
        Check: the dtype and closeness of the two outputs.
        """
        quantized = self.converted(quantizers_enabled=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            expected = self.layer(self.x).features
            actual = quantized(self.x).features
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_enabled_quantizers_quantize_features_and_weight(self) -> None:
        """Test that the input quantizer reaches the features and the weight is quantized.

        Input: the converted layer with ``amax`` set to the maximum of the features and of
            each output channel of the weight.
        Expected: the output of the plain layer holding the fake-quantized weight, run on the
            fake-quantized features.
        Check: closeness of the two outputs, and that they differ from the unquantized one.
        """
        quantized = self.converted(quantizers_enabled=True)
        feature_amax = self.x.features.abs().max()
        weight_amax = self.layer.weight.detach().abs().amax(dim=(1, 2, 3, 4), keepdim=True)
        quantized.input_quantizer.amax = feature_amax
        quantized.weight_quantizer.amax = weight_amax
        reference = copy.deepcopy(self.layer)
        with torch.no_grad():
            reference.weight.copy_(
                fake_tensor_quant(self.layer.weight, weight_amax, None, 8, False, False)
            )
            features = fake_tensor_quant(self.x.features, feature_amax, None, 8, False, False)
            expected = reference(self.x.replace_feature(features)).features
            actual = quantized(self.x).features
            unquantized = self.layer(self.x).features
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(actual, unquantized, atol=1e-5))
