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

"""Operations on the quantizers of a prepared model; none changes a ``state_dict`` key."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import NamedTuple

import torch
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

logger = logging.getLogger(__name__)


class QuantizerCounts(NamedTuple):
    """How many quantizers of a model are enabled, disabled and calibrated."""

    enabled: int
    disabled: int
    calibrated: int

    @property
    def total(self) -> int:
        """Number of quantizers, enabled or not."""
        return self.enabled + self.disabled


def set_quantizers_enabled(module: nn.Module, enabled: bool) -> int:
    """Enable or disable every quantizer under ``module``.

    Args:
        module: Root of the subtree.
        enabled: Whether the quantizers quantize afterwards.

    Returns:
        The number of quantizers under ``module``.
    """
    count = 0
    for submodule in module.modules():
        if isinstance(submodule, TensorQuantizer):
            submodule._disabled = not enabled
            count += 1
    return count


def disable_quantizers_in(model: nn.Module, module_names: Iterable[str]) -> int:
    """Disable the quantizers under each named module.

    Args:
        model: The prepared model.
        module_names: Exact dotted module names, e.g. the ``skip_names`` of the prepared
            tree; a name the model does not have is logged and skipped.

    Returns:
        The number of named modules found.
    """
    modules = dict(model.named_modules())
    count = 0
    for name in sorted(module_names):
        if name not in modules:
            logger.warning("disable_quantizers_in: module not found, skipping: %s", name)
            continue
        set_quantizers_enabled(modules[name], False)
        count += 1
    if count:
        logger.info("Disabled quantizers in %d skip_quantize module(s)", count)
    return count


def validate_quantizer_amax(model: nn.Module) -> None:
    """Check the ``amax`` of every enabled quantizer; TensorRT needs positive finite scales.

    A non-positive ``amax`` (a dead channel) is clamped to 1e-8 with a warning: the channel
    quantizes to zero either way, and TensorRT rejects a zero scale.

    Args:
        model: The calibrated model.

    Raises:
        RuntimeError: When an enabled quantizer has no ``amax`` or a non-finite one.
    """
    fatal: list[str] = []
    clamped: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or module._disabled:
            continue
        amax = getattr(module, "_amax", None)
        if amax is None:
            fatal.append(f"{name}: amax=None (never calibrated)")
        elif not torch.isfinite(amax).all():
            fatal.append(f"{name}: amax has NaN/Inf (non-finite calibration input)")
        elif float(amax.min()) <= 0.0:
            module._amax = amax.clamp(min=1e-8)
            clamped.append(name)
    if clamped:
        logger.warning(
            "Clamped non-positive amax to 1e-8 in %d quantizer(s) (all-zero channels): %s%s",
            len(clamped),
            clamped[:10],
            " ..." if len(clamped) > 10 else "",
        )
    if fatal:
        preview = "\n  ".join(fatal[:20])
        raise RuntimeError(
            f"Found {len(fatal)} TensorQuantizer(s) with unusable amax; an exported graph "
            f"would carry invalid Q/DQ scales. First offenders:\n  {preview}\n"
            "Calibrate on clean data, or add the layer to skip_quantize."
        )


def count_quantizers(model: nn.Module) -> QuantizerCounts:
    """Count the quantizers of ``model``.

    Args:
        model: The prepared model.

    Returns:
        The enabled, disabled and calibrated counts.
    """
    enabled = disabled = calibrated = 0
    for module in model.modules():
        if not isinstance(module, TensorQuantizer):
            continue
        if module._disabled:
            disabled += 1
        else:
            enabled += 1
        if getattr(module, "_amax", None) is not None:
            calibrated += 1
    return QuantizerCounts(enabled, disabled, calibrated)


def log_quantizer_status(model: nn.Module) -> None:
    """Log the enabled, disabled and calibrated quantizer counts.

    Args:
        model: The prepared model.
    """
    counts = count_quantizers(model)
    logger.info(
        "Quantizer status: %d enabled, %d disabled, %d calibrated (%d total)",
        counts.enabled,
        counts.disabled,
        counts.calibrated,
        counts.total,
    )
