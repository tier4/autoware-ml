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

"""Quantizer insertion through modelopt's ``QuantModuleRegistry``.

The registry swaps a module's class in place: the module keeps its weights, still passes
``isinstance(m, nn.Conv2d)``, and gains ``input_quantizer``, ``weight_quantizer`` and a
disabled ``output_quantizer``. The ``conv`` kind covers ``Conv2d`` and ``ConvTranspose2d``;
``Conv1d`` stays un-quantized. The ``spconv`` kind exists when spconv is installed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence, Set
from fnmatch import fnmatch

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.nn.modules.quant_module import QuantModule
from torch import nn

from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.quantization.config import Precision
from autoware_ml.quantization.core.descriptors import (
    conv2d_weight_desc,
    conv_transpose2d_weight_desc,
    input_desc,
    linear_weight_desc,
)

if IS_SPCONV_AVAILABLE:
    from spconv.pytorch.conv import SparseConvolution

    from autoware_ml.quantization.core.spconv import spconv_weight_desc

logger = logging.getLogger(__name__)

WeightDesc = Callable[[Precision], QuantizerAttributeConfig]
ReplacementRule = tuple[type[nn.Module], WeightDesc]
#: Called after each conversion with the module name, its original class name and the module.
OnReplace = Callable[[str, str, nn.Module], None]

_REPLACEMENT_KINDS: dict[str, tuple[ReplacementRule, ...]] = {
    "conv": (
        (nn.Conv2d, conv2d_weight_desc),
        (nn.ConvTranspose2d, conv_transpose2d_weight_desc),
    ),
    "linear": ((nn.Linear, linear_weight_desc),),
}

if IS_SPCONV_AVAILABLE:
    _REPLACEMENT_KINDS["spconv"] = ((SparseConvolution, spconv_weight_desc),)

# nn.MultiheadAttention reads out_proj.weight itself, so a quantizer there would never run.
_NEVER_REPLACE = (nn.modules.linear.NonDynamicallyQuantizableLinear,)


def match_skip_quantize_roots(
    model: nn.Module, patterns: Iterable[str], *, log: bool = True
) -> list[tuple[str, str]]:
    """Find the modules each ``skip_quantize`` glob matches.

    Args:
        model: The model whose module names are matched.
        patterns: Glob patterns over the dotted module names.
        log: Log each pattern's match count and refuse a pattern that matches nothing;
            ``False`` for patterns that were already checked.

    Returns:
        ``(pattern, module name)`` for every match, without the modules below a match.

    Raises:
        ValueError: When ``log`` is set and a pattern matches no module, which would
            quantize the layers the pattern meant to exclude.
    """
    all_names = [name for name, _ in model.named_modules() if name]
    matches: list[tuple[str, str]] = []
    for pattern in patterns:
        matched = [name for name in all_names if name == pattern or fnmatch(name, pattern)]
        if log and not matched:
            raise ValueError(
                f"[skip_quantize] pattern {pattern!r} matched no module of "
                f"{type(model).__name__}: it would exclude no layer from quantization. "
                "Check the module path (a typo, or a module tree that was renamed)."
            )
        if log:
            logger.info("[skip_quantize] pattern %r matched %d module(s)", pattern, len(matched))
        matches.extend((pattern, name) for name in matched)
    return matches


def expand_skip_quantize(
    model: nn.Module, patterns: Iterable[str], *, log: bool = True
) -> set[str]:
    """Name the modules ``patterns`` match together with all their descendants.

    Args:
        model: The model whose module names are matched.
        patterns: Glob patterns over the dotted module names.
        log: See :func:`match_skip_quantize_roots`.

    Returns:
        The names of the matched modules and of every module below them.
    """
    all_names = [name for name, _ in model.named_modules() if name]
    skip: set[str] = set()
    for _pattern, name in match_skip_quantize_roots(model, patterns, log=log):
        skip.add(name)
        prefix = name + "."
        skip.update(child for child in all_names if child.startswith(prefix))
    return skip


def register_forward_override(module_cls: type[nn.Module]) -> None:
    """Register a subclass that overrides ``forward`` under the quantized class of its base.

    modelopt converts a subclass of a registered class only when it inherits that class's
    ``forward``. Registered by name, the subclass gets a quantized ``forward`` that quantizes
    the input and the weight, then calls the subclass's own.

    Args:
        module_cls: The class of a module about to be converted.
    """
    if module_cls in QuantModuleRegistry:
        return
    for base in module_cls.__mro__[1:]:
        quant_base = QuantModuleRegistry._registry.get(base)
        if quant_base is not None:
            key = f"{module_cls.__module__}.{module_cls.__qualname__}"
            QuantModuleRegistry.register({module_cls: key})(quant_base)
            return


def convert_to_quant_module(
    module: nn.Module,
    weight_desc: WeightDesc,
    precision: Precision,
    calibrator: str,
) -> QuantModule:
    """Convert ``module`` in place to its modelopt quantized class and set up its quantizers.

    Args:
        module: The module to convert.
        weight_desc: Gives the weight descriptor of the module's layer type.
        precision: Precision of the input and weight quantizers.
        calibrator: modelopt calibrator kind of the input quantizer.

    Returns:
        ``module``, now an instance of the quantized class.
    """
    register_forward_override(type(module))
    quant = QuantModuleRegistry.convert(module)
    quant.input_quantizer.set_from_attribute_config(input_desc(precision, calibrator))
    quant.weight_quantizer.set_from_attribute_config(weight_desc(precision))
    return quant


def replace_quantizable_modules(
    model: nn.Module,
    kinds: Sequence[str],
    skip_names: Set[str] = frozenset(),
    prefix: str = "",
    on_replace: OnReplace | None = None,
    *,
    precision: Precision,
    calibrator: str = "histogram",
) -> None:
    """Convert every module of ``kinds`` under ``model`` in place, children before parents.

    Args:
        model: Root of the subtree to convert.
        kinds: Module kinds to convert, e.g. ``("conv", "linear")``.
        skip_names: Dotted names, from the model root, whose whole subtree is left alone.
        prefix: Dotted name of ``model`` from the model root.
        on_replace: Called after each conversion.
        precision: Precision of the inserted quantizers.
        calibrator: modelopt calibrator kind of the input quantizers.

    Raises:
        RuntimeError: When a kind has no replacement in this environment.
    """
    missing = [kind for kind in kinds if kind not in _REPLACEMENT_KINDS]
    if missing:
        raise RuntimeError(
            f"No replacement is available for the module kind(s) {missing}; "
            f"available: {sorted(_REPLACEMENT_KINDS)}. The 'spconv' kind needs spconv installed."
        )
    rules = tuple(rule for kind in kinds for rule in _REPLACEMENT_KINDS[kind])
    _replace_children(model, rules, skip_names, prefix, on_replace, precision, calibrator)


def _replace_children(
    model: nn.Module,
    rules: tuple[ReplacementRule, ...],
    skip_names: Set[str],
    prefix: str,
    on_replace: OnReplace | None,
    precision: Precision,
    calibrator: str,
) -> None:
    """Convert the matching modules below ``model``, depth first.

    Args:
        model: Root of the subtree to convert.
        rules: The source classes to convert, with their weight descriptors.
        skip_names: Dotted names whose whole subtree is left alone.
        prefix: Dotted name of ``model`` from the model root.
        on_replace: Called after each conversion.
        precision: Precision of the inserted quantizers.
        calibrator: modelopt calibrator kind of the input quantizers.
    """
    for name, submodule in list(model._modules.items()):
        full_name = f"{prefix}.{name}" if prefix else name
        if full_name in skip_names or submodule is None:
            continue
        _replace_children(
            submodule, rules, skip_names, full_name, on_replace, precision, calibrator
        )
        if isinstance(submodule, (*_NEVER_REPLACE, QuantModule)):
            continue
        for source_cls, weight_desc in rules:
            if isinstance(submodule, source_cls):
                original = type(submodule).__name__
                convert_to_quant_module(submodule, weight_desc, precision, calibrator)
                if on_replace is not None:
                    on_replace(full_name, original, submodule)
                break
