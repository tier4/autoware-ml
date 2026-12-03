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
    QAT = "qat"


class CalibrationMethod(StrEnum):
    """How activation ``amax`` is computed."""

    MSE = "mse"
    ENTROPY = "entropy"
    PERCENTILE = "percentile"
    MAX = "max"
    SMOOTHQUANT = "smoothquant"


class ScheduleType(StrEnum):
    """Learning-rate schedule of the QAT fine-tune."""

    COSINE = "cosine"
    ONE_CYCLE = "one_cycle"
    CONSTANT = "constant"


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


class QATScheduleConfig(SelectorKnobsConfig):
    """Learning-rate schedule of the QAT fine-tune (``quantization.qat.schedule``).

    A type string or a ``{type: ..., <knobs>}`` mapping; ``QATConfig.lr`` is the peak.
    ``cosine`` (default) anneals from the peak to ``lr * final_lr_ratio`` without warmup,
    ``one_cycle`` warms up from ``lr / div_factor`` over ``pct_start`` of the run and then
    anneals, ``constant`` keeps the optimizer lr. The annealing types run as a ``OneCycleLR``
    stepped every iteration.
    """

    type: ScheduleType = ScheduleType.COSINE
    final_lr_ratio: float = Field(default=0.01, gt=0.0, le=1.0)
    div_factor: float = Field(default=10.0, ge=1.0)
    pct_start: float = Field(default=0.4, ge=0.0, le=1.0)
    final_div_factor: float = Field(default=1.0e4, ge=1.0)
    cycle_momentum: bool = False
    base_momentum: float = 0.85
    max_momentum: float = 0.95

    _KNOBS: ClassVar[Mapping[ScheduleType, frozenset[str]]] = {
        ScheduleType.COSINE: frozenset({"final_lr_ratio"}),
        ScheduleType.ONE_CYCLE: frozenset(
            {
                "div_factor",
                "pct_start",
                "final_div_factor",
                "cycle_momentum",
                "base_momentum",
                "max_momentum",
            }
        ),
        ScheduleType.CONSTANT: frozenset(),
    }

    @model_validator(mode="before")
    @classmethod
    def _type_string(cls, raw: str | Mapping[str, object]) -> Mapping[str, object]:
        """Expand a bare type string into the mapping form.

        Args:
            raw: The block as written: a schedule type or a mapping.

        Returns:
            The mapping form of the block.
        """
        return {"type": raw} if isinstance(raw, str) else raw

    @model_validator(mode="after")
    def _knobs_apply_to_the_type(self) -> QATScheduleConfig:
        """Reject the knobs of another schedule type.

        Returns:
            The validated block.
        """
        self.reject_foreign_knobs("quantization.qat.schedule", "type", self._KNOBS[self.type])
        return self

    def build_lightning_scheduler(
        self, peak_lr: float
    ) -> tuple[dict[str, object] | None, dict[str, str] | None]:
        """Build the Hydra nodes for ``model.scheduler`` and ``model.scheduler_config``.

        ``OneCycleLR`` is left partial: the optimizer builder fills in ``total_steps`` from
        the trainer's estimated stepping batches.

        Args:
            peak_lr: The highest learning rate of the schedule.

        Returns:
            The scheduler node and the scheduler config; both ``None`` for ``constant``.
        """
        if self.type is ScheduleType.CONSTANT:
            return None, None
        scheduler: dict[str, object] = {
            "_target_": "torch.optim.lr_scheduler.OneCycleLR",
            "_partial_": True,
            "max_lr": float(peak_lr),
            "anneal_strategy": "cos",
        }
        if self.type is ScheduleType.COSINE:
            # div_factor=1 and pct_start=0 leave OneCycleLR a single cosine phase from the peak.
            scheduler.update(
                div_factor=1.0,
                pct_start=0.0,
                final_div_factor=1.0 / self.final_lr_ratio,
                cycle_momentum=False,
            )
        else:
            scheduler.update(
                div_factor=self.div_factor,
                pct_start=self.pct_start,
                final_div_factor=self.final_div_factor,
                cycle_momentum=self.cycle_momentum,
                base_momentum=self.base_momentum,
                max_momentum=self.max_momentum,
            )
        return scheduler, {"interval": "step"}

    def describe(self) -> str:
        """Summarize the schedule for logs.

        Returns:
            A one-line description of the learning-rate curve.
        """
        if self.type is ScheduleType.CONSTANT:
            return "constant lr"
        if self.type is ScheduleType.COSINE:
            return f"cosine from peak to peak x {self.final_lr_ratio:g}, no warmup"
        return (
            f"one_cycle: peak/{self.div_factor:g} -> peak at {self.pct_start:.0%} -> "
            f"peak/{self.div_factor * self.final_div_factor:g}"
            + (", momentum cycling" if self.cycle_momentum else "")
        )


class QATConfig(BaseModel):
    """The fine-tune of quantization-aware training (``quantization.qat``).

    Attributes:
        epochs: Length of the fine-tune; about 10 % of the original training is usual.
        lr: Peak learning rate; about 1 % of the original is usual.
        schedule: The learning-rate schedule.
        freeze_unquantized: Freeze the ``skip_quantize`` subtrees, which would otherwise
            drift past the frozen ``amax`` of the layers after them.
        val_check_interval: Fraction of an epoch between validations; QAT can degrade
            inside one epoch and the best checkpoint is picked among validated states.
        calibrate_samples: Samples (not batches) of the calibration that starts QAT.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int
    lr: float
    schedule: QATScheduleConfig = QATScheduleConfig()
    freeze_unquantized: bool = True
    val_check_interval: float = Field(default=0.25, gt=0.0, le=1.0)
    calibrate_samples: int = 400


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
        ptq: The calibration run, under ``mode: ptq`` only; loading a quantized checkpoint
            never reads it.
        qat: The fine-tune, under ``mode: qat`` only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    mode: Mode = Mode.PTQ
    default_precision: Precision = Precision.INT8
    skip_quantize: tuple[str, ...] = ()
    calibration: CalibrationConfig = CalibrationConfig()
    dry_run: bool = False
    ptq: PTQConfig | None = None
    qat: QATConfig | None = None

    @model_validator(mode="after")
    def _producer_block_matches_the_mode(self) -> QuantizationConfig:
        """Reject a ``ptq`` or ``qat`` block under the other mode.

        Returns:
            The validated config.
        """
        if self.qat is not None and self.mode is not Mode.QAT:
            raise ValueError(
                f"quantization has a qat block but mode={self.mode.value!r}; set mode: qat or "
                "drop the block."
            )
        if self.ptq is not None and self.mode is not Mode.PTQ:
            raise ValueError(
                f"quantization has a ptq block but mode={self.mode.value!r}; set mode: ptq or "
                "drop the block (a qat config inheriting one can set ptq: null)."
            )
        return self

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
