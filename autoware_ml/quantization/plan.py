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

"""Build a model's quantized tree and record every decision that shapes it."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING

from torch import nn

from autoware_ml.quantization.config import Precision, QuantizationConfig
from autoware_ml.quantization.core.replace import (
    expand_skip_quantize,
    match_skip_quantize_roots,
    replace_quantizable_modules,
)
from autoware_ml.quantization.rules import QuantRules
from autoware_ml.utils.bn_fusion import fuse_model_bn

if TYPE_CHECKING:
    from autoware_ml.models.module_base_model import ModuleBaseModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlacementDecision:
    """One recorded decision: which module, which transform, why.

    Attributes:
        module: Dotted module name from the model root.
        transform: ``fuse_bn`` (Conv+BN fold, the BN becomes ``nn.Identity``),
            ``skip_quantize`` (the module's subtree stays un-quantized) or ``replace_module``
            (converted in place to its quantized class).
        reason: Why the transform applies.
        detail: What it did, e.g. the classes swapped.
    """

    module: str
    transform: str
    reason: str
    detail: str = ""


class PlacementRecord:
    """The decisions of one :func:`prepare_quantized_tree`, in the order they were made."""

    def __init__(self, decisions: Sequence[PlacementDecision] = ()) -> None:
        """Start from existing decisions.

        Args:
            decisions: The decisions to hold.
        """
        self.decisions: list[PlacementDecision] = list(decisions)

    def add(self, module: str, transform: str, reason: str, detail: str = "") -> None:
        """Append one decision.

        Args:
            module: Dotted module name from the model root.
            transform: ``fuse_bn``, ``skip_quantize`` or ``replace_module``.
            reason: Why the transform applies.
            detail: What it did.
        """
        self.decisions.append(
            PlacementDecision(module=module, transform=transform, reason=reason, detail=detail)
        )

    def add_replacement(
        self, reason: str, precision_note: str, module: str, original: str, converted: nn.Module
    ) -> None:
        """Append the decision for one converted module.

        Args:
            reason: Why the module was converted.
            precision_note: Suffix naming the precision when it is not the default one.
            module: Dotted module name from the model root.
            original: Class name of the module before the conversion.
            converted: The converted module.
        """
        detail = f"{original} -> {type(converted).__name__}{precision_note}"
        self.add(module, "replace_module", reason=reason, detail=detail)

    def __len__(self) -> int:
        """Count the decisions.

        Returns:
            The number of decisions.
        """
        return len(self.decisions)

    def to_json_dict(self) -> dict[str, list[dict[str, str]]]:
        """Serialize to a JSON-ready dict.

        Returns:
            ``{"decisions": [...]}`` with one mapping per decision.
        """
        return {"decisions": [asdict(decision) for decision in self.decisions]}

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Sequence[Mapping[str, str]]]) -> PlacementRecord:
        """Deserialize the output of :meth:`to_json_dict`.

        Args:
            data: The serialized record.

        Returns:
            The record.
        """
        return cls(
            [
                PlacementDecision(
                    module=entry["module"],
                    transform=entry["transform"],
                    reason=entry["reason"],
                    detail=entry.get("detail", ""),
                )
                for entry in data.get("decisions", [])
            ]
        )

    def verify_matches(self, produced: PlacementRecord, source: str) -> None:
        """Check that this record, of a rebuilt tree, matches the one saved with the weights.

        Only ``(module, transform)`` pairs are compared, in any order, so a reworded reason
        or a renamed quantized class does not invalidate a checkpoint. A decision made twice
        is a difference.

        Args:
            produced: The record saved when the weights were calibrated.
            source: Where ``produced`` comes from, for the messages.

        Raises:
            RuntimeError: When the two trees differ, since loading would then put calibrated
                scales on the wrong modules or drop them.
        """
        mine = Counter((d.module, d.transform) for d in self.decisions)
        theirs = Counter((d.module, d.transform) for d in produced.decisions)
        only_rebuilt = sorted((mine - theirs).elements())
        only_produced = sorted((theirs - mine).elements())
        if only_rebuilt or only_produced:
            preview = "\n  ".join(
                [f"rebuilt only: {module} ({transform})" for module, transform in only_rebuilt[:5]]
                + [f"saved only: {module} ({transform})" for module, transform in only_produced[:5]]
            )
            raise RuntimeError(
                f"Quantized tree drift: the rebuilt tree does not match the placement record from "
                f"{source} ({len(only_rebuilt)} decision(s) only here, {len(only_produced)} only in "
                f"the saved record). Loading would silently mis-map calibrated weights. "
                f"First differences:\n  {preview}"
            )
        logger.info(
            "Placement record verified: rebuilt tree matches %s (%d decisions).",
            source,
            len(produced),
        )

    def log_summary(self) -> None:
        """Log the decision count of each transform on one line."""
        counts = Counter(decision.transform for decision in self.decisions)
        summary = ", ".join(f"{transform}={count}" for transform, count in sorted(counts.items()))
        logger.info(
            "[quant-plan] placement record: %d decisions (%s)", len(self), summary or "empty"
        )

    def log_table(self) -> None:
        """Log one line per decision: the module, the transform, the reason and the detail."""
        logger.info("[quant-plan] placement record (%d decisions):", len(self))
        logger.info("    %-52s %-16s %s", "module", "transform", "reason / detail")
        for decision in self.decisions:
            note = decision.reason + (f" - {decision.detail}" if decision.detail else "")
            logger.info("    %-52s %-16s %s", decision.module, decision.transform, note)


@dataclass(frozen=True)
class PreparedTree:
    """What :func:`prepare_quantized_tree` did to the model.

    Attributes:
        placement_record: Every decision that shaped the tree.
        skip_names: The ``skip_quantize`` modules with their descendants, named on the
            prepared tree; the quantizers under them are to be disabled after calibration.
    """

    placement_record: PlacementRecord
    skip_names: frozenset[str]


def prepare_quantized_tree(
    model: ModuleBaseModel | nn.Module,
    config: QuantizationConfig,
    rules: QuantRules | None = None,
) -> PreparedTree:
    """Fold BN and insert the quantizers in place, recording every decision.

    Calibration and loading both build the tree through this function, so the calibrated
    ``state_dict`` keys match on load. BN is folded over the whole model first, because
    TensorRT folds it too and a weight quantizer must calibrate on the folded weight.

    Args:
        model: The model to prepare, in place.
        config: The ``quantization`` section.
        rules: The model's declaration; ``model.build_quantization_rules()`` by default.

    Returns:
        The placement record and the names of the skipped modules.

    Raises:
        NotImplementedError: When the model declares no quantization rules.
        ValueError: When the rules name a submodule the model does not have, or a
            ``skip_quantize`` pattern matches nothing.
    """
    if rules is None:
        rules = model.build_quantization_rules()
    if rules is None:
        raise NotImplementedError(
            f"{type(model).__name__} declares no quantization rules "
            "(build_quantization_rules returned None), so it cannot be quantized."
        )
    record = PlacementRecord()
    model.eval()
    for conv_name, bn_name in fuse_model_bn(model):
        record.add(
            conv_name,
            "fuse_bn",
            reason="Conv+BN pair (sequential container or declared bn_fusion_pairs)",
            detail=f"folds {bn_name}; BN becomes Identity",
        )
    for pattern, root_name in match_skip_quantize_roots(model, config.skip_quantize):
        record.add(
            root_name,
            "skip_quantize",
            reason=f"skip_quantize pattern {pattern!r}",
            detail="module and all descendants stay un-quantized",
        )
    skip_names = expand_skip_quantize(model, config.skip_quantize, log=False)
    _replace_declared_modules(model, rules, config, skip_names, record)
    # The replacement adds the quantizer submodules, which a glob can match as well.
    skip_names = expand_skip_quantize(model, config.skip_quantize, log=False)
    record.log_summary()
    return PreparedTree(placement_record=record, skip_names=frozenset(skip_names))


def _replace_declared_modules(
    model: nn.Module,
    rules: QuantRules,
    config: QuantizationConfig,
    skip_names: Set[str],
    record: PlacementRecord,
) -> None:
    """Convert the module kinds each declared submodule asks for, one precision at a time.

    Args:
        model: The model, with BN already folded.
        rules: The model's declaration.
        config: The ``quantization`` section.
        skip_names: Dotted names whose whole subtree is left alone.
        record: Receives one decision per converted module.

    Raises:
        ValueError: When the rules name a submodule the model does not have.
    """
    calibrator = config.calibration.activation_calibrator
    for submodule_name in rules.quantize_submodules:
        try:
            submodule = model.get_submodule(submodule_name)
        except AttributeError as error:
            raise ValueError(
                f"{type(model).__name__} declares the submodule '{submodule_name}' in its "
                "QuantRules, but the model has no such submodule. The rules name dotted "
                "paths of the module tree."
            ) from error
        by_precision: dict[Precision, list[str]] = {}
        resolved = rules.resolved_kinds(submodule_name, config.default_precision)
        for kind, precision in resolved.items():
            by_precision.setdefault(precision, []).append(kind)
        for precision, kinds in by_precision.items():
            reason = f"submodule rule: {submodule_name} ({', '.join(kinds)})"
            note = "" if precision is config.default_precision else f" @{precision.value}"
            replace_quantizable_modules(
                submodule,
                kinds=tuple(kinds),
                skip_names=skip_names,
                prefix=submodule_name,
                on_replace=partial(record.add_replacement, reason, note),
                precision=precision,
                calibrator=calibrator,
            )
