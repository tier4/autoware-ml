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

"""Quantized sparse convolution: the ``spconv`` module kind, on modelopt's registry.

modelopt's ``QuantConv2d`` cannot be reused because the activations sit in a
``SparseConvTensor`` and the input quantizer has to reach ``input.features``. Importing this
module registers the quantized class; it needs spconv.
"""

from __future__ import annotations

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.nn.modules.quant_module import QuantLinearConvBase
from spconv.pytorch.conv import SparseConvolution
from spconv.pytorch.core import SparseConvTensor

from autoware_ml.ops.submanifold_conv_spconv import SpconvSubMConv3d
from autoware_ml.quantization.config import Precision
from autoware_ml.quantization.core.descriptors import lookup_weight_desc

_SPCONV_WEIGHT = {Precision.INT8: QuantizerAttributeConfig(num_bits=8, axis=0)}


def spconv_weight_desc(precision: Precision) -> QuantizerAttributeConfig:
    """Give the sparse convolution weight descriptor: per output channel, INT8 only.

    Args:
        precision: The requested precision.

    Returns:
        The descriptor.
    """
    return lookup_weight_desc(_SPCONV_WEIGHT, precision, "sparse convolution")


# SpconvSubMConv3d overrides forward, and modelopt converts a subclass through its base's
# registration only when it inherits the forward, so it is registered by name.
@QuantModuleRegistry.register(
    {
        SparseConvolution: "spconv.SparseConvolution",
        SpconvSubMConv3d: "autoware_ml.SpconvSubMConv3d",
    }
)
class QuantSparseConvolution(QuantLinearConvBase):
    """Sparse convolution with a quantized input and weight."""

    def forward(self, input: SparseConvTensor) -> SparseConvTensor:
        """Quantize ``input.features`` and the weight, then run the module's own forward.

        Args:
            input: The sparse input tensor.

        Returns:
            The sparse output tensor.
        """
        quantized = input.replace_feature(self.input_quantizer(input.features))
        with self.quantize_weight():
            return self.original_cls.forward(self, quantized)
