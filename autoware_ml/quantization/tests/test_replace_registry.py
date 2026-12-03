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

"""Tests for converting modules in place to modelopt's quantized classes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F
from jaxtyping import Float32
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.tensor_quant import fake_tensor_quant
from torch import nn

from autoware_ml.quantization.config import Precision
from autoware_ml.quantization.core.replace import replace_quantizable_modules


class _Net(nn.Module):
    """A convolution, a transposed convolution and a linear layer in a row."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.up = nn.ConvTranspose2d(4, 2, 2, stride=2)
        self.linear = nn.Linear(2, 5)

    def forward(
        self, x: Float32[torch.Tensor, "batch_size 3 height width"]
    ) -> Float32[torch.Tensor, "batch_size 5"]:
        """Run the three layers, averaging over the image before the linear one.

        Args:
            x: The input image.

        Returns:
            The linear layer's output.
        """
        y = self.up(self.conv(x))
        return self.linear(y.mean((2, 3)))


class _DoublingLinear(nn.Linear):
    """A ``Linear`` subclass with its own ``forward``: twice the linear output."""

    def forward(
        self, input: Float32[torch.Tensor, "batch_size in_features"]
    ) -> Float32[torch.Tensor, "batch_size out_features"]:
        """Double the linear output.

        Args:
            input: The input features.

        Returns:
            Twice ``Linear.forward(input)``.
        """
        return 2 * super().forward(input)


class _ReplaceRecorder:
    """Records the name and the original class of each converted module."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    def __call__(self, name: str, original: str, module: nn.Module) -> None:
        """Record one conversion.

        Args:
            name: Dotted name of the converted module.
            original: Class name of the module before the conversion.
            module: The converted module.
        """
        self.seen.append((name, original))


class TestReplaceOnRegistry(unittest.TestCase):
    """Modules convert in place to modelopt's quantized classes and quantize as by hand."""

    def setUp(self) -> None:
        """Seed torch, build the network and give the test a directory for the ONNX file."""
        torch.manual_seed(0)
        self.net = _Net().eval()
        self.image = torch.randn(2, 3, 8, 8)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def calibrate_max(self, model: nn.Module, x: Float32[torch.Tensor, "*shape"]) -> None:
        """Set every quantizer's ``amax`` to the maximum seen in one forward of ``x``.

        Args:
            model: The converted model.
            x: The calibration input.
        """
        quantizers = [
            m for m in model.modules() if isinstance(m, TensorQuantizer) and not m._disabled
        ]
        for quantizer in quantizers:
            quantizer.disable_quant()
            quantizer.enable_calib()
        with torch.no_grad():
            model(x)
        for quantizer in quantizers:
            if type(quantizer._calibrator).__name__ == "HistogramCalibrator":
                quantizer.load_calib_amax("percentile", percentile=100.0)
            else:
                quantizer.load_calib_amax()
            quantizer.enable_quant()
            quantizer.disable_calib()

    def fake_quant(
        self, tensor: Float32[torch.Tensor, "*shape"], quantizer: TensorQuantizer
    ) -> Float32[torch.Tensor, "*shape"]:
        """Fake-quantize ``tensor`` to 8 bits with the ``amax`` of ``quantizer``.

        Args:
            tensor: The values to quantize.
            quantizer: The calibrated quantizer whose ``amax`` is used.

        Returns:
            The values after quantization and dequantization.
        """
        return fake_tensor_quant(tensor, quantizer._amax, None, 8, False, False)

    def test_conversion_is_in_place_and_keeps_type_identity(self) -> None:
        """Test that a converted module is the same object and still its original type.

        Input: the network converted for ``conv`` and ``linear`` at INT8.
        Expected: the three modules are the same objects, pass ``isinstance`` of their
            original class and carry modelopt's quantized class names.
        Check: identity, ``isinstance`` and the class names.
        """
        conv, up, linear = self.net.conv, self.net.up, self.net.linear
        replace_quantizable_modules(self.net, kinds=("conv", "linear"), precision=Precision.INT8)
        self.assertIs(self.net.conv, conv)
        self.assertIs(self.net.up, up)
        self.assertIs(self.net.linear, linear)
        self.assertIsInstance(self.net.conv, nn.Conv2d)
        self.assertIsInstance(self.net.linear, nn.Linear)
        self.assertEqual(type(self.net.conv).__name__, "QuantConv2d")
        self.assertEqual(type(self.net.up).__name__, "QuantConvTranspose2d")
        self.assertEqual(type(self.net.linear).__name__, "QuantLinear")

    def test_a_subclass_that_overrides_forward_converts_and_keeps_its_forward(self) -> None:
        """Test that a subclass with its own ``forward`` is quantized around that forward.

        Input: a ``Linear`` subclass that doubles its output, converted and max-calibrated.
        Expected: the module keeps its class and returns twice the linear output of the
            fake-quantized input and weight.
        Check: ``isinstance`` and the output against the value computed by hand.
        """
        net = nn.Sequential(_DoublingLinear(4, 3)).eval()
        x = torch.randn(8, 4)
        replace_quantizable_modules(net, kinds=("linear",), precision=Precision.INT8)
        self.assertIsInstance(net[0], _DoublingLinear)
        self.calibrate_max(net, x)
        expected = 2 * F.linear(
            self.fake_quant(x, net[0].input_quantizer),
            net[0].weight_quantizer(net[0].weight),
            net[0].bias,
        )
        self.assertTrue(torch.allclose(net(x), expected, atol=1e-6))

    def test_int8_descriptors_per_layer_type(self) -> None:
        """Test that INT8 quantizers get the calibrator and weight axis of their layer type.

        Input: the network converted at INT8 with the default calibrator, and a second one
            converted with the ``max`` calibrator.
        Expected: histogram-calibrated per-tensor inputs; per-channel weights for the
            convolution and the linear layer, per-tensor for the transposed convolution;
            the max calibrator when requested.
        Check: the calibrator class names and the quantizer axes.
        """
        replace_quantizable_modules(self.net, kinds=("conv", "linear"), precision=Precision.INT8)
        input_quantizer = self.net.conv.input_quantizer
        self.assertEqual(type(input_quantizer._calibrator).__name__, "HistogramCalibrator")
        self.assertIsNone(input_quantizer.axis)
        self.assertEqual(self.net.conv.weight_quantizer.axis, 0)
        self.assertIsNone(self.net.up.weight_quantizer.axis)
        self.assertEqual(self.net.linear.weight_quantizer.axis, 0)
        other = _Net().eval()
        replace_quantizable_modules(
            other, kinds=("conv",), precision=Precision.INT8, calibrator="max"
        )
        self.assertEqual(type(other.conv.input_quantizer._calibrator).__name__, "MaxCalibrator")

    def test_fp8_is_e4m3_with_max_calibration(self) -> None:
        """Test that FP8 quantizers are E4M3 and max-calibrated whatever the request.

        Input: the linear layer converted at FP8 with the ``histogram`` calibrator requested.
        Expected: ``num_bits`` of ``(4, 3)`` and the max calibrator.
        Check: the weight quantizer's bits and the input calibrator's class name.
        """
        replace_quantizable_modules(
            self.net, kinds=("linear",), precision=Precision.FP8, calibrator="histogram"
        )
        self.assertEqual(self.net.linear.weight_quantizer.num_bits, (4, 3))
        calibrator = self.net.linear.input_quantizer._calibrator
        self.assertEqual(type(calibrator).__name__, "MaxCalibrator")

    def test_state_dict_gets_the_quantizer_keys_after_calibration(self) -> None:
        """Test that the ``state_dict`` carries ``amax`` under modelopt's names once calibrated.

        Input: the converted network, before and after max calibration.
        Expected: no quantizer key before; ``input_quantizer._amax`` and
            ``weight_quantizer._amax`` of each layer after.
        Check: the quantizer keys of the two ``state_dict``.
        """
        replace_quantizable_modules(self.net, kinds=("conv", "linear"), precision=Precision.INT8)
        self.assertFalse([k for k in self.net.state_dict() if "quantizer" in k])
        self.calibrate_max(self.net, self.image)
        keys = sorted(k for k in self.net.state_dict() if "quantizer" in k)
        self.assertEqual(
            keys,
            [
                "conv.input_quantizer._amax",
                "conv.weight_quantizer._amax",
                "linear.input_quantizer._amax",
                "linear.weight_quantizer._amax",
                "up.input_quantizer._amax",
                "up.weight_quantizer._amax",
            ],
        )

    def test_forward_equals_hand_fake_quant_and_weights_stay_clean(self) -> None:
        """Test that the converted forward equals fake quantization written out by hand.

        Input: the converted, max-calibrated network and an unconverted copy of its weights.
        Expected: the same output as fake-quantizing each layer's input and weight by hand;
            the stored weights are not quantized.
        Check: bitwise equality of the outputs and of the convolution weight.
        """
        ref = _Net().eval()
        ref.load_state_dict(self.net.state_dict())
        net = self.net
        replace_quantizable_modules(net, kinds=("conv", "linear"), precision=Precision.INT8)
        self.calibrate_max(net, self.image)
        with torch.no_grad():
            got = net(self.image)
            h = F.conv2d(
                self.fake_quant(self.image, net.conv.input_quantizer),
                self.fake_quant(ref.conv.weight, net.conv.weight_quantizer),
                ref.conv.bias,
                padding=1,
            )
            h = F.conv_transpose2d(
                self.fake_quant(h, net.up.input_quantizer),
                self.fake_quant(ref.up.weight, net.up.weight_quantizer),
                ref.up.bias,
                stride=2,
            )
            h = self.fake_quant(h.mean((2, 3)), net.linear.input_quantizer)
            want = F.linear(
                h, self.fake_quant(ref.linear.weight, net.linear.weight_quantizer), ref.linear.bias
            )
        self.assertTrue(torch.equal(got, want))
        self.assertTrue(torch.equal(net.conv.weight, ref.conv.weight))

    def test_skip_names_and_kinds_are_honored(self) -> None:
        """Test that only the requested kinds outside the skipped names are converted.

        Input: the ``conv`` kind with ``up`` skipped.
        Expected: only the convolution is converted.
        Check: which of the three modules has a weight quantizer.
        """
        replace_quantizable_modules(
            self.net, kinds=("conv",), skip_names={"up"}, precision=Precision.INT8
        )
        self.assertTrue(hasattr(self.net.conv, "weight_quantizer"))
        self.assertFalse(hasattr(self.net.up, "weight_quantizer"))
        self.assertFalse(hasattr(self.net.linear, "weight_quantizer"))

    def test_a_kind_without_a_replacement_is_refused(self) -> None:
        """Test that a kind the engine cannot convert is refused.

        Input: the kind ``pooling``.
        Expected: ``RuntimeError`` naming the kind.
        Check: the error message.
        """
        with self.assertRaisesRegex(RuntimeError, "pooling"):
            replace_quantizable_modules(self.net, kinds=("pooling",), precision=Precision.INT8)

    def test_second_pass_converts_nothing(self) -> None:
        """Test that converting twice leaves the already converted modules alone.

        Input: two conversion passes over the network, each with a recorder.
        Expected: the first pass reports the three modules, the second none.
        Check: what each recorder saw.
        """
        first = _ReplaceRecorder()
        replace_quantizable_modules(
            self.net, kinds=("conv", "linear"), precision=Precision.INT8, on_replace=first
        )
        self.assertEqual(
            first.seen, [("conv", "Conv2d"), ("up", "ConvTranspose2d"), ("linear", "Linear")]
        )
        second = _ReplaceRecorder()
        replace_quantizable_modules(
            self.net, kinds=("conv", "linear"), precision=Precision.INT8, on_replace=second
        )
        self.assertEqual(second.seen, [])

    def test_onnx_export_emits_qdq(self) -> None:
        """Test that the calibrated network exports with a Q/DQ pair per quantizer.

        Input: the converted, max-calibrated network exported with the TorchScript exporter.
        Expected: six ``QuantizeLinear`` and six ``DequantizeLinear`` nodes.
        Check: the node counts of the exported graph.
        """
        replace_quantizable_modules(self.net, kinds=("conv", "linear"), precision=Precision.INT8)
        self.calibrate_max(self.net, self.image)
        path = self.tmp_path / "net.onnx"
        torch.onnx.export(self.net, self.image[:1], str(path), opset_version=17, dynamo=False)
        ops = [node.op_type for node in onnx.load(str(path)).graph.node]
        self.assertEqual(ops.count("QuantizeLinear"), 6)
        self.assertEqual(ops.count("DequantizeLinear"), 6)

    def test_calibrated_state_dict_loads_into_a_fresh_tree(self) -> None:
        """Test that a calibrated ``state_dict`` loads into a converted, uncalibrated network.

        Input: the ``state_dict`` of the calibrated network, loaded into a fresh converted one.
        Expected: no missing or unexpected key, and the same ``amax``.
        Check: the load result and one loaded ``amax``.
        """
        replace_quantizable_modules(self.net, kinds=("conv", "linear"), precision=Precision.INT8)
        self.calibrate_max(self.net, self.image)
        fresh = _Net().eval()
        replace_quantizable_modules(fresh, kinds=("conv", "linear"), precision=Precision.INT8)
        result = fresh.load_state_dict(self.net.state_dict(), strict=False)
        self.assertEqual(result.unexpected_keys, [])
        self.assertEqual(result.missing_keys, [])
        self.assertTrue(
            torch.equal(fresh.conv.input_quantizer._amax, self.net.conv.input_quantizer._amax)
        )
