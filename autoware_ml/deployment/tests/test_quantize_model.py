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

"""Unit tests for the INT8 quantization of a model before its export."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from jaxtyping import Float32
import lightning as L
from modelopt.torch.quantization.nn import TensorQuantizer
from omegaconf import OmegaConf
import onnx
import onnxruntime
from pydantic import ValidationError
import torch
from torch import nn

from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.deployment.backends.tensorrt_engine_runner import TensorRTEngineRunner
from autoware_ml.deployment.quantization import quantize_model as quantize_script
from autoware_ml.deployment.quantization.config import QuantizationConfig
from autoware_ml.deployment.quantization.histogram_mse_calibrator import HistogramMseCalibrator
from autoware_ml.deployment.quantization.quantize_model import quantize_model
from autoware_ml.deployment.tests.tensorrt_fixtures import build_engine
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.deploy import ExportSpec, export_to_onnx
from autoware_ml.utils.onnx_precision import OnnxPrecision, convert_onnx_precision


class _Batch:
    """A collated batch of one image."""

    def __init__(self, image: Float32[torch.Tensor, "1 2 height width"]) -> None:
        self.image = image

    def to_device(self, device: torch.device) -> _Batch:
        """Move the image.

        Args:
            device: The target device.

        Returns:
            The batch on the device.
        """
        return _Batch(self.image.to(device))


class _Model(L.LightningModule):
    """Two convolutions, the first without a bias, a transposed one and a linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(2, 4, 3, bias=False), nn.ReLU(), nn.Conv2d(4, 5, 3))
        self.neck = nn.ConvTranspose2d(5, 3, 2, stride=2)
        self.head = nn.Linear(3, 2)
        self.auxiliary = nn.Conv2d(2, 2, 1)

    def on_after_batch_transfer(
        self, batch: _Batch, dataloader_idx: int
    ) -> Float32[torch.Tensor, "1 2 height width"]:
        """Double the image, as the runtime preprocessing of this model.

        Args:
            batch: The batch on the device.
            dataloader_idx: Lightning dataloader index.

        Returns:
            The model input.
        """
        del dataloader_idx
        return 2 * batch.image

    def forward(
        self, image: Float32[torch.Tensor, "1 2 height width"]
    ) -> Float32[torch.Tensor, "1 height width 2"]:
        """Run every layer but ``auxiliary``.

        Args:
            image: The model input.

        Returns:
            The head's output at every position.
        """
        return self.head(self.neck(self.backbone(image)).permute(0, 2, 3, 1))


def _data_module(images: Sequence[Float32[torch.Tensor, "1 2 height width"]]) -> Mock:
    """Mock a data module whose validation split holds given images.

    Args:
        images: The images, one per sample.

    Returns:
        The data module, which records its calls.
    """
    configured = DataLoaderConfig(batch_size=4, shuffle=True, num_workers=3)
    datamodule = Mock(spec=DataModule, validation_dataloader_config=configured)
    datamodule.build_dataloader.return_value = [_Batch(image) for image in images]
    return datamodule


class TestQuantizeModel(unittest.TestCase):
    """The layers that are quantized, their ranges and what is refused."""

    def setUp(self) -> None:
        """Build the model and a split whose images reach 1, 2, 3 and 4 in absolute value."""
        torch.manual_seed(0)
        self.model = _Model().eval().requires_grad_(False)
        self.image = torch.rand(1, 2, 8, 8) * 2 - 1
        self.image[0, 0, 0, 0] = 1
        self.datamodule = _data_module([self.image * peak for peak in (1, 2, 3, 4)])

    def _quantize(self, modules: tuple[str, ...], calibration_samples: int = 4) -> None:
        """Quantize the model on the split.

        Args:
            modules: The submodules to quantize.
            calibration_samples: How many images to calibrate on.
        """
        cfg = QuantizationConfig(modules=modules, calibration_samples=calibration_samples)
        quantize_model(self.model, cfg, self.datamodule)

    def test_only_the_convolutions_of_the_named_submodules_are_quantized(self) -> None:
        """Test that a name stands for the convolutions below it and nothing else is touched.

        Input: a config that names one layer of the backbone and the neck.
        Expected: INT8 on the input and the weight of these two layers; the other convolution and
            the linear head stay as they are.
        Check: the names of the enabled quantizers, and that the model is still in eval mode.
        """
        self._quantize(("backbone.2", "neck"))

        self.assertCountEqual(
            [
                name
                for name, module in self.model.named_modules()
                if isinstance(module, TensorQuantizer) and module.is_enabled
            ],
            [
                "backbone.2.input_quantizer",
                "backbone.2.weight_quantizer",
                "neck.input_quantizer",
                "neck.weight_quantizer",
            ],
        )
        self.assertFalse(any(module.training for module in self.model.modules()))

    def test_every_output_channel_of_a_weight_has_its_own_range(self) -> None:
        """Test that the weight ranges follow the output channels, also when transposed.

        Input: a convolution with weight (4, 2, 3, 3) and a transposed one with (5, 3, 2, 2),
            whose output channels are the first and the second axis.
        Expected: 4 and 3 ranges, each the largest absolute weight of its output channel.
        Check: the ranges against the maximum over the other axes.
        """
        self._quantize(("backbone.0", "neck"))

        for layer, other_axes in (
            (self.model.backbone[0], (1, 2, 3)),
            (self.model.neck, (0, 2, 3)),
        ):
            with self.subTest(layer=type(layer).__name__):
                torch.testing.assert_close(
                    layer.weight_quantizer.amax,
                    layer.weight.abs().amax(dim=other_axes, keepdim=True),
                )

    def test_the_activation_ranges_come_from_the_first_validation_samples(self) -> None:
        """Test that the calibration reads the first samples in order, preprocessed.

        Input: images that reach 1, 2, 3 and 4, a preprocessing that doubles them, and two
            calibration samples.
        Expected: a range between 2 and 4 for the first convolution, whose input reaches 2 and
            then 4; the record tables prepared, as the calibration comes first in a deploy; the
            validation split loaded in order, one sample per batch, with the configured workers.
            All of it twice, for the ranges and for the biases.
        Check: the range, and the calls of the data module with the dataloader settings.
        """
        self._quantize(("backbone.0",), calibration_samples=2)

        amax = self.model.backbone[0].input_quantizer.amax.item()
        self.assertGreater(amax, 2)
        self.assertLessEqual(amax, 4)
        config = DataLoaderConfig(batch_size=1, shuffle=False, num_workers=3)
        self.assertEqual(
            self.datamodule.mock_calls,
            2
            * [
                call.prepare_data(),
                call.setup("validate"),
                call.build_dataloader(SplitType.VAL, config),
            ],
        )

    def test_the_range_of_an_input_is_not_its_largest_value(self) -> None:
        """Test that the range of an input comes from the search, not from its largest value.

        Input: an image of values up to 1 with a single value of 40, which the preprocessing
            doubles.
        Expected: a range far below 80, the largest value.
        Check: the range.
        """
        image = torch.rand(1, 2, 256, 256) * 2 - 1
        image[0, 0, 0, 0] = 40
        self.datamodule = _data_module([image])
        self._quantize(("backbone.0",), calibration_samples=1)

        self.assertLess(self.model.backbone[0].input_quantizer.amax.item(), 60)

    def test_a_config_without_modules_leaves_the_model_as_it_is(self) -> None:
        """Test that a deploy without INT8 pays nothing for it.

        Input: no module.
        Expected: no layer replaced, and no calibration sample asked for.
        Check: the type of a convolution, and the calls that set up the data module.
        """
        self._quantize(())

        self.assertIs(type(self.model.backbone[0]), nn.Conv2d)
        self.assertEqual(self.datamodule.mock_calls, [])

    def test_the_rounding_errors_of_equal_cells_do_not_shift_the_output(self) -> None:
        """Test that the biases take the mean rounding errors of several layers in a row.

        Input: an image whose cells are equal but for a corner of large values, which make the
            steps coarse, and three quantized convolutions.
        Expected: the mean output of the model in floating point, up to 0.001. With the trained
            biases it is more than 0.005 away.
        Check: the largest difference over the output channels, for both.
        """
        image = torch.tensor([0.3, 0.5]).view(1, 2, 1, 1).repeat(1, 1, 32, 32)
        image[:, :, :8, :8] = 40 * torch.rand(1, 2, 8, 8)
        self.datamodule = _data_module([image])
        layers = [self.model.backbone[0], self.model.backbone[2], self.model.neck]
        trained = [deepcopy(layer.bias) for layer in layers]
        expected = self.model(2 * image).mean(dim=(0, 1, 2))

        self._quantize(("backbone", "neck"), calibration_samples=1)

        corrected = self.model(2 * image).mean(dim=(0, 1, 2))
        for layer, bias in zip(layers, trained, strict=True):
            layer.bias = bias
        shifted = self.model(2 * image).mean(dim=(0, 1, 2))
        self.assertLess((corrected - expected).abs().max().item(), 0.001)
        self.assertGreater((shifted - expected).abs().max().item(), 0.005)

    def test_every_sample_counts_the_same_in_a_bias(self) -> None:
        """Test that the bias takes the mean of the errors of the samples.

        Input: two images, one of them with values that are 32 times as large.
        Expected: mean errors of the layer that cancel out between the two, and are not zero.
        Check: the error of the first image against the one of the second with the other sign, and
            its size.
        """
        inputs = [2 * self.image, 64 * self.image]
        self.datamodule = _data_module([self.image, 32 * self.image])
        layer = self.model.backbone[0]
        expected = [layer(image).mean(dim=(0, 2, 3)) for image in inputs]

        self._quantize(("backbone.0",), calibration_samples=2)

        first, second = (
            layer(image).mean(dim=(0, 2, 3)) - output
            for image, output in zip(inputs, expected, strict=True)
        )
        torch.testing.assert_close(first, -second, rtol=0, atol=1e-5)
        self.assertGreater(first.abs().max().item(), 1e-3)

    def test_too_few_validation_samples_are_refused(self) -> None:
        """Test that a calibration does not run on fewer samples than configured.

        Input: a split of four images and five calibration samples.
        Expected: ValueError with both numbers, before the kernels are compiled and a layer is
            replaced.
        Check: the message, that no kernel was compiled, and the type of a convolution.
        """
        with (
            patch.object(_Model, "device", torch.device("cuda")),
            patch.object(quantize_script, "get_cuda_ext") as build_mock,
            self.assertRaisesRegex(ValueError, "is 5, but the validation split has 4 samples"),
        ):
            self._quantize(("backbone",), calibration_samples=5)
        build_mock.assert_not_called()
        self.assertIs(type(self.model.backbone[0]), nn.Conv2d)

    def test_a_submodule_without_a_convolution_is_refused(self) -> None:
        """Test that a name that would quantize nothing is an error.

        Input: the linear head next to the backbone.
        Expected: ValueError naming the head, before the validation split is set up.
        Check: the message, and the calls that set up the data module.
        """
        with self.assertRaisesRegex(ValueError, "'head' holds no 2D convolution"):
            self._quantize(("backbone", "head"))
        self.assertEqual(self.datamodule.mock_calls, [])

    def test_a_convolution_without_activations_is_refused(self) -> None:
        """Test that a layer whose range the samples cannot give is an error.

        Input: a convolution the forward pass never runs, then a first convolution that reads
            only zeros.
        Expected: ValueError naming the layer, for both.
        Check: the messages.
        """
        with self.assertRaisesRegex(ValueError, "'auxiliary' no input other than zero"):
            self._quantize(("auxiliary",))

        self.model = _Model().eval()
        self.datamodule = _data_module([torch.zeros(1, 2, 8, 8)])
        with self.assertRaisesRegex(ValueError, "'backbone.0' no input other than zero"):
            self._quantize(("backbone.0",), calibration_samples=1)

    def test_a_failed_build_of_the_cuda_kernels_stops_before_the_calibration(self) -> None:
        """Test that a model on the GPU is not quantized without ModelOpt's CUDA kernels.

        Input: a model that says it is on the GPU, and kernels that do not compile.
        Expected: the error of the build, before a layer is replaced.
        Check: the error, and the type of a convolution.
        """
        error = RuntimeError("nvcc not found")
        with (
            patch.object(_Model, "device", torch.device("cuda")),
            patch.object(quantize_script, "get_cuda_ext", side_effect=error) as build_mock,
            self.assertRaisesRegex(RuntimeError, "nvcc not found"),
        ):
            self._quantize(("backbone",))
        build_mock.assert_called_once_with(raise_if_failed=True)
        self.assertIs(type(self.model.backbone[0]), nn.Conv2d)

    def _export(self) -> Path:
        """Export the model at the first opset with fp16 scales.

        Returns:
            The path of the ONNX file.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model.onnx"
        spec = ExportSpec(self.model, (self.image,), ["image"], ["output"])
        export_to_onnx(spec, OmegaConf.create({"dynamo": False, "opset_version": 19}), path)
        return path

    def test_the_exported_graph_computes_what_the_quantized_model_does(self) -> None:
        """Test that the ONNX graph carries the scales.

        Input: a model with three quantized convolutions, two of them without a bias, and a batch
            normalization behind the first one, as in the real models.
        Expected: a ``QuantizeLinear`` node for the input and the weight of each, and the outputs
            of the quantized model, which differ from those before the quantization.
        Check: the number of nodes, and the ONNX Runtime outputs.
        """
        self.model.backbone[1] = nn.BatchNorm2d(4).eval()
        nn.init.uniform_(self.model.backbone[1].running_mean)
        nn.init.uniform_(self.model.backbone[1].running_var, 0.5, 2)
        self.model.neck = nn.ConvTranspose2d(5, 3, 2, stride=2, bias=False)
        before = self.model(self.image)
        self._quantize(("backbone", "neck"))
        quantized = self.model(self.image)
        self.assertGreater((before - quantized).abs().max().item(), 1e-4)
        # The graph optimizer would merge layers into integer kernels, which round differently.
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL

        path = self._export()

        nodes = onnx.load(path).graph.node
        self.assertEqual(sum(node.op_type == "QuantizeLinear" for node in nodes), 6)
        session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        [output] = session.run(None, {"image": self.image.numpy()})
        torch.testing.assert_close(torch.from_numpy(output), quantized, rtol=0, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "TensorRT needs CUDA")
    def test_tensorrt_builds_the_graph_with_its_other_layers_in_fp16(self) -> None:
        """Test that TensorRT computes the INT8 layers, the transposed convolution included.

        Input: a model on the GPU with three quantized convolutions, whose graph is converted to
            fp16. The calibration image is 32 times the tested one, which makes the steps coarse,
            and comes from the CPU, as from a dataloader.
        Expected: an engine that gives the outputs of the quantized model. In floating point they
            are about 0.01 away on average.
        Check: the mean difference of the outputs.
        """
        self.model.cuda()
        self.image = self.image.cuda()
        self.datamodule = _data_module([32 * self.image.cpu()])
        self._quantize(("backbone", "neck"), calibration_samples=1)
        path = convert_onnx_precision(self._export(), OnnxPrecision.FP16)

        engine = TensorRTEngineRunner(build_engine(path, {}), torch.device("cuda"))
        output = engine.run({"image": self.image})["output"]

        # The mean, because the GPU decides which way a value between two INT8 steps is rounded.
        difference = (output - self.model(self.image)).abs().mean().item()
        self.assertLess(difference, 0.002)


class TestQuantizationConfig(unittest.TestCase):
    """The ``deploy.quantization`` section."""

    def test_a_config_without_the_section_quantizes_nothing(self) -> None:
        """Test that INT8 is opt-in.

        Input: a ``deploy`` section without ``quantization``, and one that lists a module.
        Expected: no module, then the listed one.
        Check: the modules of the parsed sections.
        """
        without = QuantizationConfig.from_deploy_cfg(OmegaConf.create({"onnx": {}}))
        listed = OmegaConf.create({"quantization": {"modules": ["backbone"]}})

        self.assertEqual(without.modules, ())
        self.assertEqual(QuantizationConfig.from_deploy_cfg(listed).modules, ("backbone",))

    def test_a_key_or_a_value_that_has_no_meaning_is_refused(self) -> None:
        """Test that a mistake in the section stops the deploy.

        Input: a misspelt key, then a calibration on no sample.
        Expected: a validation error that names the key.
        Check: the message.
        """
        for section in ({"module": ["backbone"]}, {"calibration_samples": 0}):
            [key] = section
            with self.subTest(key=key), self.assertRaisesRegex(ValidationError, key):
                QuantizationConfig.from_deploy_cfg(OmegaConf.create({"quantization": section}))


class TestHistogramMseCalibrator(unittest.TestCase):
    """The range that is chosen for an activation."""

    def _range(self, samples: Sequence[Float32[torch.Tensor, " values"]]) -> float:
        """Collect samples and compute their range.

        Args:
            samples: The activations, one per sample.

        Returns:
            The range.
        """
        calibrator = HistogramMseCalibrator()
        for sample in samples:
            calibrator.collect(sample)
        return calibrator.compute_amax().item()

    def test_the_range_has_the_lowest_squared_error(self) -> None:
        """Test that no other range rounds the activations better, wherever an outlier comes.

        Input: 100 samples of the same 100000 negative values, and one of a single outlier of 100
            after or before them. The best range is less than 1/20 of the outlier.
        Expected: a range whose error on the values themselves no other range undercuts by more
            than 1 %.
        Check: the error against those of 100 ranges up to 50.
        """
        torch.manual_seed(0)
        negative, outlier = -torch.randn(100000).abs(), torch.tensor([100.0])
        samples = [negative] * 100 + [outlier]

        def error(amax: float) -> float:
            """Round the values themselves with a range.

            Args:
                amax: The range.

            Returns:
                The sum of the squared errors.
            """
            total = 0
            for count, values in ((100, negative), (1, outlier)):
                rounded = torch.fake_quantize_per_tensor_affine(values, amax / 127, 0, -127, 127)
                total += count * (rounded - values).square().sum().item()
            return total

        lowest = min(error(amax) for amax in torch.linspace(0.5, 50, 100).tolist())
        for order in (samples, samples[::-1]):
            with self.subTest(outlier_first=order[0] is outlier):
                self.assertLess(error(self._range(order)), 1.01 * lowest)

    def test_samples_of_zeros_do_not_count(self) -> None:
        """Test that a layer may read only zeros in some samples, the first one included.

        Input: 1000 normal values, alone and between two samples of zeros.
        Expected: the same range.
        Check: both ranges.
        """
        values = torch.randn(1000)
        zeros = torch.zeros(1000)
        self.assertEqual(self._range([values]), self._range([zeros, values, zeros]))

    def test_a_sample_that_is_not_finite_is_refused(self) -> None:
        """Test that a NaN or an infinite value stops the calibration.

        Input: 1000 normal values, one of them replaced.
        Expected: ValueError.
        Check: the message.
        """
        for value in (torch.nan, -torch.inf):
            values = torch.randn(1000)
            values[0] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "input that is not finite"),
            ):
                self._range([values])


if __name__ == "__main__":
    unittest.main()
