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

"""Workarounds for two nvidia-modelopt 0.46.0 bugs, applied when the package is imported.

Each one probes for the bug first, so a modelopt release that fixes it is left untouched.

1. Histogram MSE calibration calls ``fake_tensor_quant(centers, amax, num_bits, unsigned)``,
   but the function takes ``bias`` third: ``num_bits`` lands in ``bias`` and ``unsigned`` in
   ``num_bits``, and the search no longer minimizes the quantization error.
2. ``TensorQuantizer`` registers its ``_amax`` and ``_pre_quant_scale`` buffers only at
   calibration, so loading a calibrated ``state_dict`` into a fresh tree drops every scale
   as an unexpected key.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import torch
from jaxtyping import Float, Shaped
from modelopt.torch.quantization.calib import histogram
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.tensor_quant import fake_tensor_quant

logger = logging.getLogger(__name__)

_LAZY_BUFFERS = ("_amax", "_pre_quant_scale")


def _histogram_fake_tensor_quant(
    inputs: Float[torch.Tensor, " num_bins"],
    amax: Float[torch.Tensor, ""],
    num_bits: int,
    unsigned: bool,
) -> Float[torch.Tensor, " num_bins"]:
    """Fake-quantize with the argument order the histogram calibrator calls it with.

    Args:
        inputs: The histogram bin centers.
        amax: The candidate clipping value.
        num_bits: Bit width of the quantized values.
        unsigned: Whether the quantized range is unsigned.

    Returns:
        ``inputs`` after quantization and dequantization.
    """
    # narrow_range=False is the [-128, 127] range of the exported Q/DQ.
    return fake_tensor_quant(inputs, amax, None, num_bits, unsigned, False)


def _fix_histogram_mse() -> None:
    """Route the histogram calibrator's fake quantization through the corrected call."""
    probe = torch.tensor([-1.0, -0.5, 0.5, 1.0])
    try:
        if torch.allclose(
            histogram.fake_tensor_quant(probe, torch.tensor(1.0), 8, False), probe, atol=0.05
        ):
            return
    except (TypeError, RuntimeError, AssertionError) as error:
        logger.debug("modelopt fake_tensor_quant probe raised %r", error)
    histogram.fake_tensor_quant = _histogram_fake_tensor_quant
    logger.info("Applied the modelopt workaround for histogram MSE calibration.")


def _load_from_state_dict_creating_buffers(
    quantizer: TensorQuantizer,
    state_dict: Mapping[str, Shaped[torch.Tensor, "*shape"]],
    prefix: str,
    *args: object,
) -> None:
    """Create the calibration buffers a ``state_dict`` carries, then load as ``nn.Module`` does.

    Args:
        quantizer: The quantizer being loaded.
        state_dict: The whole ``state_dict`` being loaded.
        prefix: Key prefix of ``quantizer`` in ``state_dict``.
        *args: The remaining arguments of ``nn.Module._load_from_state_dict``.
    """
    for name in _LAZY_BUFFERS:
        value = state_dict.get(prefix + name)
        if value is not None and name not in quantizer._buffers:
            quantizer.register_buffer(name, value.detach().clone())
    torch.nn.Module._load_from_state_dict(quantizer, state_dict, prefix, *args)


def _fix_state_dict_load() -> None:
    """Make ``TensorQuantizer`` accept its calibration buffers from a ``state_dict``."""
    probe = TensorQuantizer()
    probe._load_from_state_dict({"_amax": torch.tensor(1.5)}, "", {}, True, [], [], [])
    if getattr(probe, "_amax", None) is not None:
        return
    TensorQuantizer._load_from_state_dict = _load_from_state_dict_creating_buffers
    logger.info("Applied the modelopt workaround for loading calibrated quantizers.")


_fix_histogram_mse()
_fix_state_dict_load()
