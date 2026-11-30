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

"""Quantizer descriptors (modelopt ``QuantizerAttributeConfig``) per precision.

FP8 is E4M3 (``num_bits=(4, 3)``) with max-calibrated activations. FP8 weights are per-tensor
because modelopt's E4M3 ONNX export requires a scalar ``amax``.
"""

from __future__ import annotations

from collections.abc import Mapping

from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.config import QuantizerAttributeConfig

from autoware_ml.quantization.config import Precision

_INPUT_BITS: Mapping[Precision, int | tuple[int, int]] = {
    Precision.INT8: 8,
    Precision.FP8: (4, 3),
}

_CONV2D_WEIGHT: Mapping[Precision, QuantizerAttributeConfig] = {
    Precision.INT8: tensor_quant.QUANT_DESC_8BIT_CONV2D_WEIGHT_PER_CHANNEL,
    Precision.FP8: QuantizerAttributeConfig(num_bits=(4, 3)),
}

_CONV_TRANSPOSE2D_WEIGHT: Mapping[Precision, QuantizerAttributeConfig] = {
    Precision.INT8: tensor_quant.QUANT_DESC_8BIT_PER_TENSOR,
    Precision.FP8: QuantizerAttributeConfig(num_bits=(4, 3)),
}

_LINEAR_WEIGHT: Mapping[Precision, QuantizerAttributeConfig] = {
    Precision.INT8: QuantizerAttributeConfig(num_bits=8, axis=0),
    Precision.FP8: QuantizerAttributeConfig(num_bits=(4, 3)),
}


def lookup_weight_desc(
    table: Mapping[Precision, QuantizerAttributeConfig], precision: Precision, layer: str
) -> QuantizerAttributeConfig:
    """Pick the weight descriptor of ``precision`` from a layer type's table.

    Args:
        table: The descriptors of one layer type.
        precision: The requested precision.
        layer: Name of the layer type, for the error message.

    Returns:
        The descriptor.

    Raises:
        NotImplementedError: When the layer type has no descriptor for ``precision``.
    """
    if precision not in table:
        raise NotImplementedError(
            f"No {layer} weight descriptor is defined for precision {precision.value!r}; "
            f"supported: {[p.value for p in table]}."
        )
    return table[precision]


def input_desc(precision: Precision, calibrator: str = "histogram") -> QuantizerAttributeConfig:
    """Build the activation descriptor for ``precision``.

    Args:
        precision: The requested precision.
        calibrator: modelopt calibrator kind, ``"histogram"`` or ``"max"``; FP8 always
            uses ``"max"``.

    Returns:
        The descriptor.
    """
    if precision is Precision.FP8:
        calibrator = "max"
    return QuantizerAttributeConfig(num_bits=_INPUT_BITS[precision], calibrator=calibrator)


def conv2d_weight_desc(precision: Precision) -> QuantizerAttributeConfig:
    """Give the ``Conv2d`` weight descriptor: per output channel for INT8.

    Args:
        precision: The requested precision.

    Returns:
        The descriptor.
    """
    return lookup_weight_desc(_CONV2D_WEIGHT, precision, "Conv2d")


def conv_transpose2d_weight_desc(precision: Precision) -> QuantizerAttributeConfig:
    """Give the ``ConvTranspose2d`` weight descriptor: per tensor.

    Args:
        precision: The requested precision.

    Returns:
        The descriptor.
    """
    return lookup_weight_desc(_CONV_TRANSPOSE2D_WEIGHT, precision, "ConvTranspose2d")


def linear_weight_desc(precision: Precision) -> QuantizerAttributeConfig:
    """Give the ``Linear`` weight descriptor: per output feature for INT8.

    Args:
        precision: The requested precision.

    Returns:
        The descriptor.
    """
    return lookup_weight_desc(_LINEAR_WEIGHT, precision, "Linear")
