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

"""Correction of the shift that INT8 gives the outputs of convolutions."""

from __future__ import annotations

from collections.abc import Iterable

from jaxtyping import Float
import torch
from torch import nn

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.models.module_base_model import ModuleBaseModel


@torch.no_grad()
def correct_biases(
    model: ModuleBaseModel,
    layers: Iterable[nn.Conv2d | nn.ConvTranspose2d],
    batches: Iterable[ModelBatchInputs],
) -> None:
    """Take the mean rounding error of quantized convolutions out of their outputs, in place.

    The errors do not cancel out where many cells hold the same value, as the empty cells of a BEV
    grid do. The bias of every output channel takes the mean error of the channel. This is the
    empirical bias correction of "A White Paper on Neural Network Quantization",
    https://arxiv.org/abs/2106.08295, section 3.3, here for the rounding of the input as well.

    Args:
        model: The model with calibrated quantizers.
        layers: Its quantized convolutions, which all have a bias.
        batches: Preprocessed samples.
    """
    errors: dict[nn.Module, list[Float[torch.Tensor, " channels"]]] = {
        layer: [] for layer in layers
    }

    def correct(
        layer: nn.Conv2d | nn.ConvTranspose2d,
        args: tuple[Float[torch.Tensor, "batch_size in_channels in_height in_width"]],
        output: Float[torch.Tensor, "batch_size channels height width"],
    ) -> Float[torch.Tensor, "batch_size channels height width"]:
        """Measure the error of a layer that has run.

        Args:
            layer: The layer.
            args: Its input.
            output: Its output.

        Returns:
            The output without its mean error, as the layers behind will read it.
        """
        # The original class computes the layer without its quantizers.
        error = (output - layer.original_cls.forward(layer, *args)).mean(dim=(0, 2, 3))
        errors[layer].append(error)
        return output - error[:, None, None]

    hooks = [layer.register_forward_hook(correct) for layer in errors]
    for batch in batches:
        model(batch)
    for hook in hooks:
        hook.remove()
    for layer, measured in errors.items():
        layer.bias -= torch.stack(measured).mean(dim=0)
