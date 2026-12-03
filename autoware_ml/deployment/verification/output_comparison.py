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

"""Element-wise comparison of the outputs of two runs of a deployment graph.

An :class:`OutputRule` sets how one output is compared: skipped, with its own tolerance, or
after an activation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto

from pydantic import BaseModel, ConfigDict, Field
import torch

from autoware_ml.deployment.graphs import GraphTensor


class OutputActivation(StrEnum):
    """An activation both runs of a float output pass through before they are compared.

    Attributes:
        SIGMOID: The logistic sigmoid, for logits whose scores are what the model uses.
    """

    SIGMOID = auto()


class OutputRule(BaseModel):
    """How one output is compared; an unset tolerance is the one of the whole comparison.

    Attributes:
        skip: Whether the output is left out, for one whose elements two backends may give
            in another order (the proposals a top-k selects).
        tolerance: Largest absolute difference of a float output.
        mismatch_tolerance: Largest share of the elements of an integer or boolean output
            that may differ.
        activation: Applied to both runs of a float output before the comparison.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    skip: bool = False
    tolerance: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    mismatch_tolerance: float | None = Field(default=None, ge=0, le=1)
    activation: OutputActivation | None = None


@dataclass(frozen=True)
class OutputDifference:
    """How one model output differs between a reference run and a tested run.

    Attributes:
        name: The output's name.
        shape: Shape of the reference tensor.
        max_diff: Largest absolute difference. For an integer or boolean output, the share
            of elements that differ. Infinite when the shapes or the kinds of dtype differ.
        mean_diff: Mean absolute difference. For an integer or boolean output, the share
            of elements that differ. Infinite when the shapes or the kinds of dtype differ.
        failure: Why the output fails the comparison, ``None`` when it passes.
    """

    name: str
    shape: tuple[int, ...]
    max_diff: float
    mean_diff: float
    failure: str | None


def _dtype_kind(tensor: GraphTensor) -> str:
    """Name the kind of a tensor's dtype, which two runs of one output have to share.

    Args:
        tensor: The tensor.

    Returns:
        ``"boolean"``, ``"float"`` or ``"integer"``.
    """
    if tensor.dtype == torch.bool:
        return "boolean"
    return "float" if tensor.is_floating_point() else "integer"


def compare_output(
    name: str,
    reference: GraphTensor,
    test: GraphTensor,
    tolerance: float,
    mismatch_tolerance: float,
    activation: OutputActivation | None = None,
) -> OutputDifference:
    """Compare one output of two runs.

    A float output passes when every element agrees within ``tolerance``, after
    ``activation`` when one is given; elements that are equal, infinities included, count as
    no difference, and a NaN fails. An integer or boolean output passes when at most a
    ``mismatch_tolerance`` share of its elements differ. The two runs may give an output in
    different widths (float16 and float32, int32 and int64), not in different kinds.

    Args:
        name: The output's name.
        reference: The output of the reference run.
        test: The output of the tested run, on any device.
        tolerance: Largest absolute difference a float output may have.
        mismatch_tolerance: Largest share of the elements of an integer or boolean output
            that may differ, 0 for an exact match.
        activation: Applied to both runs of a float output before the comparison.

    Returns:
        The difference, with the failure when the output does not pass.

    Raises:
        ValueError: When an activation is given for an integer or boolean output.
    """
    shape = tuple(reference.shape)
    if test.shape != reference.shape:
        failure = f"{name}: shape {tuple(test.shape)} differs from the reference {shape}"
        return OutputDifference(name, shape, float("inf"), float("inf"), failure)
    kind = _dtype_kind(reference)
    if _dtype_kind(test) != kind:
        failure = (
            f"{name}: dtype {test.dtype} is not of the {kind} kind of the reference "
            f"{reference.dtype}"
        )
        return OutputDifference(name, shape, float("inf"), float("inf"), failure)
    if activation is not None and kind != "float":
        raise ValueError(
            f"{name}: the activation {activation} applies to float outputs, not {kind}"
        )
    if reference.numel() == 0:
        return OutputDifference(name, shape, 0.0, 0.0, None)

    test = test.to(reference.device)
    if kind != "float":
        mismatch_ratio = (reference != test).double().mean().item()
        failure = None
        if mismatch_ratio > mismatch_tolerance:
            failure = (
                f"{name}: {mismatch_ratio:.2%} of the elements differ, more than the "
                f"mismatch tolerance {mismatch_tolerance:.2%}"
            )
        return OutputDifference(name, shape, mismatch_ratio, mismatch_ratio, failure)

    reference, test = reference.double(), test.double()
    if activation is OutputActivation.SIGMOID:
        reference, test = reference.sigmoid(), test.sigmoid()
    diff = (reference - test).abs()
    diff = torch.where(reference == test, torch.zeros_like(diff), diff)
    max_diff = diff.max().item()
    failure = None
    # Not `max_diff > tolerance`: a NaN compares False both ways and has to fail.
    if not max_diff <= tolerance:
        failure = f"{name}: max_diff={max_diff:.6f} exceeds the tolerance {tolerance:.6f}"
    return OutputDifference(name, shape, max_diff, diff.mean().item(), failure)


def compare_outputs(
    reference: Mapping[str, GraphTensor],
    test: Mapping[str, GraphTensor],
    tolerance: float,
    mismatch_tolerance: float,
    rules: Mapping[str, OutputRule],
) -> list[OutputDifference]:
    """Compare the outputs of two runs of the same graph.

    Args:
        reference: The outputs of the reference run, by name.
        test: The outputs of the tested run, under the same names.
        tolerance: Largest absolute difference a float output may have.
        mismatch_tolerance: Largest share of the elements of an integer or boolean output
            that may differ, 0 for an exact match.
        rules: The rule of each output compared otherwise, by name.

    Returns:
        One difference per output that is not skipped, in the order of ``reference``.

    Raises:
        ValueError: When the two runs do not return the same output names, or as
            :func:`compare_output`.
    """
    if set(test) != set(reference):
        raise ValueError(
            f"The reference run returned the outputs {list(reference)}, the tested run "
            f"{sorted(test)}: missing {sorted(set(reference) - set(test))}, unknown "
            f"{sorted(set(test) - set(reference))}."
        )
    differences = []
    for name in reference:
        rule = rules.get(name, OutputRule())
        if rule.skip:
            continue
        differences.append(
            compare_output(
                name,
                reference[name],
                test[name],
                tolerance if rule.tolerance is None else rule.tolerance,
                mismatch_tolerance if rule.mismatch_tolerance is None else rule.mismatch_tolerance,
                rule.activation,
            )
        )
    return differences
