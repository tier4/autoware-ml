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

"""INT8 quantization of a model before its export."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import islice
import logging

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.extensions import get_cuda_ext
from torch import nn

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.deployment.quantization.bias_correction import correct_biases
from autoware_ml.deployment.quantization.config import QuantizationConfig
from autoware_ml.deployment.quantization.histogram_mse_calibrator import HistogramMseCalibrator
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.types.dataset import SplitType

logger = logging.getLogger(__name__)


def quantize_model(model: ModuleBaseModel, cfg: QuantizationConfig, datamodule: DataModule) -> None:
    """Quantize the input and the weight of the configured convolutions to INT8, in place.

    The model then computes with rounded values, and its ONNX export carries each scale in a
    ``QuantizeLinear`` / ``DequantizeLinear`` pair. The biases of the convolutions take back the
    shift that the rounding gives their outputs. The export works with ``dynamo: false`` only, and
    scales in fp16 need opset 19.

    Args:
        model: The model with its trained weights, in eval mode.
        cfg: The ``deploy.quantization`` section.
        datamodule: Data module of the calibration samples.

    Raises:
        AttributeError: When a configured name is not a submodule of the model.
        RuntimeError: When ModelOpt cannot compile its CUDA kernels.
        ValueError: When a configured submodule holds no convolution, the validation split has
            too few samples, or they give a convolution only zeros or a value that is not finite.
    """
    if not cfg.modules:
        return
    layers = select_convolutions(model, cfg.modules)
    batches = calibration_batches(model, cfg.calibration_samples, datamodule)
    if model.device.type == "cuda":
        # ModelOpt only warns when it cannot compile its CUDA kernels, and the export then ends in
        # a segmentation fault. The first build takes minutes.
        get_cuda_ext(raise_if_failed=True)

    activation = {"num_bits": 8, "calibrator": HistogramMseCalibrator}
    quantizers = [{"quantizer_name": "*", "enable": False}]
    for name, layer in layers.items():
        # One range per output channel, the second weight axis of a transposed convolution.
        weight = {"num_bits": 8, "axis": 1 if isinstance(layer, nn.ConvTranspose2d) else 0}
        quantizers += [
            {"quantizer_name": f"{name}.input_quantizer", "cfg": activation},
            {"quantizer_name": f"{name}.weight_quantizer", "cfg": weight},
        ]
        if layer.bias is None:  # correct_biases() writes to it
            layer.bias = nn.Parameter(layer.weight.new_zeros(layer.out_channels))

    def run_calibration(model: ModuleBaseModel) -> None:
        """Run the calibration samples through the model.

        Args:
            model: The model with its quantizers, which collect the activations.
        """
        for batch in batches:
            model(batch)

    # "max" runs the samples once and asks the calibrator of each quantizer for its range.
    mtq.quantize(model, {"quant_cfg": quantizers, "algorithm": "max"}, run_calibration)

    for name, layer in layers.items():
        if layer.input_quantizer.amax is None:
            raise ValueError(
                f"The calibration samples give '{name}' no input other than zero. Leave the layer "
                "out of deploy.quantization.modules, or calibrate on other samples."
            )
    correct_biases(
        model, layers.values(), calibration_batches(model, cfg.calibration_samples, datamodule)
    )
    logger.info("Quantized %d convolutions to INT8: %s", len(layers), ", ".join(layers))


def select_convolutions(
    model: nn.Module, roots: Sequence[str]
) -> dict[str, nn.Conv2d | nn.ConvTranspose2d]:
    """Give the 2D convolutions of some submodules.

    Args:
        model: The model.
        roots: Dotted names of the submodules.

    Returns:
        The convolutions by their dotted name in the model.

    Raises:
        AttributeError: When a name is not a submodule of the model.
        ValueError: When a submodule holds no convolution.
    """
    selected = {}
    for root in roots:
        layers = {
            name: layer
            for name, layer in model.get_submodule(root).named_modules(prefix=root)
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))
        }
        if not layers:
            raise ValueError(f"deploy.quantization.modules: '{root}' holds no 2D convolution.")
        selected.update(layers)
    return selected


def calibration_batches(
    model: ModuleBaseModel, num_samples: int, datamodule: DataModule
) -> Iterator[ModelBatchInputs]:
    """Give the first samples of the validation split, one per batch.

    Args:
        model: The model, which preprocesses the batches on its device.
        num_samples: How many samples to load.
        datamodule: Data module of the split.

    Returns:
        The preprocessed batches. The workers of the dataloader start with this call.

    Raises:
        ValueError: When the split has fewer samples.
    """
    datamodule.prepare_data()
    datamodule.setup("validate")
    dataloader = datamodule.build_dataloader(
        SplitType.VAL,
        replace(datamodule.validation_dataloader_config, batch_size=1, shuffle=False),
    )
    if len(dataloader) < num_samples:
        raise ValueError(
            f"deploy.quantization.calibration_samples is {num_samples}, but the validation split "
            f"has {len(dataloader)} samples."
        )
    return (
        model.on_after_batch_transfer(batch.to_device(model.device), dataloader_idx=0)
        for batch in islice(dataloader, num_samples)
    )
