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

"""Typed view of the Hydra ``quantization`` config section."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Module kinds a submodule rule may request.
VALID_MODULE_KINDS = ("conv", "linear", "spconv")


class Precision(StrEnum):
    """Quantization target precision.

    INT8 is the path for convolutions. FP8 (E4M3) is meant for Linear layers; Conv FP8 is
    blocked at ONNX export for now.
    """

    INT8 = "int8"
    FP8 = "fp8"


class Mode(StrEnum):
    """How the quantized checkpoint is produced."""

    PTQ = "ptq"


class CalibrationMethod(StrEnum):
    """How activation ``amax`` is computed."""

    MSE = "mse"
    ENTROPY = "entropy"
    PERCENTILE = "percentile"
    MAX = "max"
    SMOOTHQUANT = "smoothquant"


class SelectorKnobsConfig(BaseModel):
    """A config block whose knobs each apply to some values of one selector field only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def reject_foreign_knobs(self, section: str, selector: str, allowed: frozenset[str]) -> None:
        """Reject a knob set to a non-default value that the chosen selector does not use.

        A knob at its default is accepted whatever the selector: a serialized config carries
        every field, and reading it back must not fail.

        Args:
            section: Dotted config path of the block, for the error message.
            selector: Name of the field that selects which knobs apply.
            allowed: The knobs that apply to the chosen value of ``selector``.

        Raises:
            ValueError: When a knob outside ``allowed`` has a non-default value.
        """
        foreign = sorted(
            name
            for name in self.model_fields_set - allowed - {selector}
            if getattr(self, name) != type(self).model_fields[name].default
        )
        if foreign:
            raise ValueError(
                f"{section} key(s) {foreign} do not apply to {selector} "
                f"{getattr(self, selector).value!r} (valid: {sorted(allowed)})."
            )


class CalibrationConfig(SelectorKnobsConfig):
    """How activation ``amax`` is computed (``quantization.calibration``).

    ``mse`` (default), ``entropy`` and ``percentile`` calibrate on a histogram; ``max`` keeps
    the running maximum; ``smoothquant`` runs max calibration, then moves the activation
    outliers of every INT8 ``Linear`` into its weight. Weights and FP8 activations always use
    max calibration. A bare method string is accepted in place of the mapping.
    """

    method: CalibrationMethod = CalibrationMethod.MSE
    percentile: float = Field(default=99.99, gt=0.0, le=100.0)
    smoothquant_alpha: float = Field(default=0.5, ge=0.0, le=1.0)

    _KNOBS: ClassVar[Mapping[CalibrationMethod, frozenset[str]]] = {
        CalibrationMethod.PERCENTILE: frozenset({"percentile"}),
        CalibrationMethod.SMOOTHQUANT: frozenset({"smoothquant_alpha"}),
    }
    _HISTOGRAM_METHODS: ClassVar[frozenset[CalibrationMethod]] = frozenset(
        {CalibrationMethod.MSE, CalibrationMethod.ENTROPY, CalibrationMethod.PERCENTILE}
    )

    @model_validator(mode="before")
    @classmethod
    def _method_string(cls, raw: str | Mapping[str, object]) -> Mapping[str, object]:
        """Expand a bare method string into the mapping form.

        Args:
            raw: The block as written: a method name or a mapping.

        Returns:
            The mapping form of the block.
        """
        return {"method": raw} if isinstance(raw, str) else raw

    @model_validator(mode="after")
    def _knobs_apply_to_the_method(self) -> CalibrationConfig:
        """Reject the knobs of another method.

        Returns:
            The validated block.
        """
        self.reject_foreign_knobs(
            "quantization.calibration", "method", self._KNOBS.get(self.method, frozenset())
        )
        return self

    @property
    def activation_calibrator(self) -> str:
        """modelopt calibrator kind the activation quantizers need: ``"histogram"`` or ``"max"``."""
        return "histogram" if self.method in self._HISTOGRAM_METHODS else "max"

    def describe(self) -> str:
        """Summarize the block for logs.

        Returns:
            A one-line description of the method and its knob.
        """
        if self.method is CalibrationMethod.PERCENTILE:
            return f"histogram percentile {self.percentile:g}"
        if self.method is CalibrationMethod.SMOOTHQUANT:
            return f"smoothquant (alpha={self.smoothquant_alpha:g}, max calibration)"
        if self.method is CalibrationMethod.MAX:
            return "max"
        return f"histogram {self.method.value}"


class PTQConfig(BaseModel):
    """The calibration run of post-training quantization (``quantization.ptq``).

    The settings live in the experiment config, so one file reproduces the checkpoint.
    ``calibrate_samples`` counts samples, not batches.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    calibrate_samples: int
    batch_size: int = Field(default=1, ge=1)
    calib_seed: int | None = None
    calib_shuffle: bool = False


class QuantizationConfig(BaseModel):
    """Typed view of the ``quantization`` config section.

    Attributes:
        enabled: Whether the experiment asks for a quantized model.
        mode: How the quantized checkpoint is produced.
        default_precision: Precision of the module kinds that declare none.
        skip_quantize: Glob patterns over module names; a matched module and its whole
            subtree stay un-quantized.
        calibration: How activation ``amax`` is computed.
        dry_run: Log the placement and stop before calibrating.
        ptq: The calibration run; loading a quantized checkpoint never reads it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    mode: Mode = Mode.PTQ
    default_precision: Precision = Precision.INT8
    skip_quantize: tuple[str, ...] = ()
    calibration: CalibrationConfig = CalibrationConfig()
    dry_run: bool = False
    ptq: PTQConfig | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, object] | None) -> QuantizationConfig:
        """Build from the resolved ``quantization`` mapping.

        Args:
            raw: The section; an empty or absent one gives the disabled config.

        Returns:
            The validated config.
        """
        return cls.model_validate(raw or {})

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-ready mapping that round-trips through :meth:`from_dict`.

        Returns:
            The config as plain values.
        """
        return self.model_dump(mode="json")
