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

"""Tests for quantizer calibration and the quantizer state helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import onnx
import torch
from jaxtyping import Float32
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

from autoware_ml.quantization.config import CalibrationConfig, Precision
from autoware_ml.quantization.core.calibration import Calibrator
from autoware_ml.quantization.core.quantizer_state import (
    QuantizerCounts,
    count_quantizers,
    disable_quantizers_in,
    validate_quantizer_amax,
)
from autoware_ml.quantization.core.replace import replace_quantizable_modules

_Image = Float32[torch.Tensor, "batch_size 3 height width"]


class _Net(nn.Module):
    """A convolution followed by a linear layer on the image average."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.linear = nn.Linear(4, 6)

    def forward(self, x: _Image) -> Float32[torch.Tensor, "batch_size 6"]:
        """Run the two layers.

        Args:
            x: The input image.

        Returns:
            The linear layer's output.
        """
        return self.linear(self.conv(x).mean((2, 3)))


class _CalibrationCase(unittest.TestCase):
    """Builds converted networks and calibration batches for the tests below."""

    def setUp(self) -> None:
        """Build four batches whose second channel is eight times larger than the others."""
        torch.manual_seed(1)
        channel_scale = torch.tensor([1.0, 8.0, 1.0]).view(1, 3, 1, 1)
        self.batches = [torch.randn(2, 3, 8, 8) * channel_scale for _ in range(4)]

    def prepared(self, calibration: CalibrationConfig) -> _Net:
        """Build a network converted at INT8 for a calibration method.

        Args:
            calibration: The method, which selects the activation calibrator.

        Returns:
            The converted, uncalibrated network.
        """
        torch.manual_seed(0)
        net = _Net().eval()
        replace_quantizable_modules(
            net,
            kinds=("conv", "linear"),
            precision=Precision.INT8,
            calibrator=calibration.activation_calibrator,
        )
        return net

    def calibrated(self, calibration: CalibrationConfig) -> _Net:
        """Build a network and calibrate it on the four batches.

        Args:
            calibration: The calibration method and its knob.

        Returns:
            The calibrated network.
        """
        net = self.prepared(calibration)
        Calibrator(net).calibrate(
            self.batches, num_batches=4, calibration=calibration, forward_fn=self.forward_batch
        )
        return net

    @staticmethod
    def forward_batch(model: nn.Module, batch: _Image) -> None:
        """Run one calibration batch.

        Args:
            model: The network being calibrated.
            batch: The batch.
        """
        model(batch)


class TestCalibrationMethods(_CalibrationCase):
    """Every calibration method leaves a usable amax on every quantizer."""

    def test_every_method_yields_validated_amax(self) -> None:
        """Test that each method calibrates every quantizer and turns quantization back on.

        Input: the network calibrated with ``mse``, ``entropy``, ``percentile`` and ``max``.
        Expected: a finite ``amax`` on every quantizer, quantizing and no longer collecting;
            the weight ``amax`` is the per-channel maximum whatever the method.
        Check: validation passes, the quantizer flags, and the linear weight ``amax``.
        """
        for method in ("mse", "entropy", "percentile", "max"):
            with self.subTest(method=method):
                net = self.calibrated(CalibrationConfig.model_validate(method))
                validate_quantizer_amax(net)
                for quantizer in net.modules():
                    if isinstance(quantizer, TensorQuantizer) and not quantizer._disabled:
                        self.assertTrue(torch.isfinite(quantizer._amax).all())
                        self.assertTrue(quantizer._if_quant)
                        self.assertFalse(quantizer._if_calib)
                self.assertTrue(
                    torch.allclose(
                        net.linear.weight_quantizer._amax.squeeze(),
                        net.linear.weight.abs().amax(dim=1),
                    )
                )

    def test_percentile_clips_below_max(self) -> None:
        """Test that the percentile knob reaches the calibrator.

        Input: the network calibrated with ``max`` and with the 90th percentile.
        Expected: a smaller activation ``amax`` for the percentile.
        Check: the input ``amax`` of the convolution in both networks.
        """
        by_max = self.calibrated(CalibrationConfig.model_validate("max"))
        by_percentile = self.calibrated(
            CalibrationConfig.model_validate({"method": "percentile", "percentile": 90.0})
        )
        self.assertLess(by_percentile.conv.input_quantizer._amax, by_max.conv.input_quantizer._amax)

    def test_only_the_requested_batches_are_used(self) -> None:
        """Test that calibration stops after ``num_batches`` batches.

        Input: max calibration over the first batch only, the later batches being larger.
        Expected: the activation ``amax`` is the maximum of the first batch.
        Check: the input ``amax`` of the convolution.
        """
        calibration = CalibrationConfig.model_validate("max")
        net = self.prepared(calibration)
        batches = [self.batches[0], self.batches[1] * 100.0]
        Calibrator(net).calibrate(
            batches, num_batches=1, calibration=calibration, forward_fn=self.forward_batch
        )
        self.assertTrue(torch.equal(net.conv.input_quantizer._amax, self.batches[0].abs().max()))

    def test_calibration_runs_under_deterministic_algorithms(self) -> None:
        """Test that the deterministic-algorithms flag is lifted and then restored.

        Input: histogram calibration while ``torch.use_deterministic_algorithms`` is on, on
            the GPU when there is one (``torch.histc`` has no deterministic CUDA kernel).
        Expected: calibration succeeds and the flag is on again afterwards.
        Check: validation passes and the flag's value.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calibration = CalibrationConfig.model_validate("mse")
        net = self.prepared(calibration).to(device)
        torch.use_deterministic_algorithms(True)
        self.addCleanup(torch.use_deterministic_algorithms, False)
        Calibrator(net).calibrate(
            [batch.to(device) for batch in self.batches],
            num_batches=4,
            calibration=calibration,
            forward_fn=self.forward_batch,
        )
        validate_quantizer_amax(net)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())


class TestSmoothQuant(_CalibrationCase):
    """SmoothQuant moves activation outliers into the weights and survives load and export."""

    def setUp(self) -> None:
        """Calibrate the network with SmoothQuant, keeping the linear weight from before."""
        super().setUp()
        self.calibration = CalibrationConfig.model_validate(
            {"method": "smoothquant", "smoothquant_alpha": 0.5}
        )
        self.weight_before = self.prepared(self.calibration).linear.weight.detach().clone()
        self.net = self.calibrated(self.calibration)

    def test_smoothquant_rescales_the_linear_layer_only(self) -> None:
        """Test that the linear layer gets a per-channel scale and the convolution none.

        Input: the network calibrated with SmoothQuant.
        Expected: a scale of four values in front of the linear layer, a changed linear
            weight, no scale on the convolution, and the scale in the ``state_dict``.
        Check: the scale's shape, the weight, the convolution's scale and the scale keys.
        """
        validate_quantizer_amax(self.net)
        scale = self.net.linear.input_quantizer.pre_quant_scale
        self.assertEqual(scale.shape, (4,))
        self.assertFalse(torch.equal(self.net.linear.weight, self.weight_before))
        self.assertIsNone(self.net.linear.input_quantizer.axis)
        self.assertIsNone(self.net.conv.input_quantizer.pre_quant_scale)
        keys = [k for k in self.net.state_dict() if "pre_quant_scale" in k]
        self.assertEqual(keys, ["linear.input_quantizer._pre_quant_scale"])

    def test_smoothquant_state_loads_into_a_fresh_tree(self) -> None:
        """Test that the scale and ``amax`` load into an uncalibrated network.

        Input: the ``state_dict`` of the calibrated network, loaded into a fresh converted one.
        Expected: no missing or unexpected key, and the same output.
        Check: the load result and bitwise equality of the two outputs.
        """
        fresh = self.prepared(self.calibration)
        result = fresh.load_state_dict(self.net.state_dict(), strict=False)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(self.batches[0]), self.net(self.batches[0])))

    def test_smoothquant_scale_exports_as_a_mul(self) -> None:
        """Test that the scale is part of the exported graph.

        Input: the calibrated network exported with the TorchScript exporter.
        Expected: four ``QuantizeLinear`` nodes and a ``Mul`` for the scale.
        Check: the node types of the exported graph.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "smoothquant.onnx"
        torch.onnx.export(self.net, self.batches[0], str(path), opset_version=17, dynamo=False)
        ops = [node.op_type for node in onnx.load(str(path)).graph.node]
        self.assertEqual(ops.count("QuantizeLinear"), 4)
        self.assertIn("Mul", ops)


class TestQuantizerState(_CalibrationCase):
    """The state helpers count, disable and validate the quantizers of a model."""

    def test_an_uncalibrated_quantizer_fails_validation(self) -> None:
        """Test that an enabled quantizer without ``amax`` is refused.

        Input: a converted network that was never calibrated.
        Expected: ``RuntimeError`` saying a quantizer was never calibrated.
        Check: the error message.
        """
        net = self.prepared(CalibrationConfig.model_validate("max"))
        with self.assertRaisesRegex(RuntimeError, "never calibrated"):
            validate_quantizer_amax(net)

    def test_a_non_finite_amax_fails_validation(self) -> None:
        """Test that a NaN ``amax`` is refused.

        Input: a calibrated network whose convolution input ``amax`` is set to NaN.
        Expected: ``RuntimeError`` naming the quantizer.
        Check: the error message.
        """
        net = self.calibrated(CalibrationConfig.model_validate("max"))
        net.conv.input_quantizer._amax.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "conv.input_quantizer: amax has NaN"):
            validate_quantizer_amax(net)

    def test_a_zero_amax_is_clamped(self) -> None:
        """Test that an all-zero channel gets a small positive ``amax``.

        Input: a calibrated network with one linear weight ``amax`` set to zero.
        Expected: validation passes and that ``amax`` becomes 1e-8.
        Check: the minimum of the weight ``amax`` after validation.
        """
        net = self.calibrated(CalibrationConfig.model_validate("max"))
        net.linear.weight_quantizer._amax.view(-1)[0] = 0.0
        validate_quantizer_amax(net)
        self.assertAlmostEqual(float(net.linear.weight_quantizer._amax.min()), 1e-8)

    def test_disabled_quantizers_are_counted_and_not_validated(self) -> None:
        """Test that the quantizers of a named module can be disabled.

        Input: an uncalibrated network with the quantizers of ``conv`` disabled and one
            unknown module name.
        Expected: one module found; the three quantizers of ``conv`` are disabled; validation
            only complains about ``linear``.
        Check: the returned count, the quantizer counts and the validation message.
        """
        net = self.prepared(CalibrationConfig.model_validate("max"))
        self.assertEqual(disable_quantizers_in(net, ["conv", "absent"]), 1)
        self.assertEqual(
            count_quantizers(net), QuantizerCounts(enabled=2, disabled=4, calibrated=0)
        )
        with self.assertRaisesRegex(RuntimeError, r"Found 2 TensorQuantizer\(s\)"):
            validate_quantizer_amax(net)
