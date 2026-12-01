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

"""Scale the learning rate when a resumed run trains with another global batch.

The learning rates of a config are tuned for one global batch: GPUs times batch size times
gradient accumulation. A relaunch on fewer or more GPUs without a matching accumulation trains
with another global batch, and the same learning rate then takes steps of another size per
sample. This callback remembers the global batch of the run's first launch in the checkpoint
and, in every later launch, multiplies the learning rate of every optimizer step by a factor of
the ratio of the two. It also stores the layout of the launch that wrote each checkpoint, so a
relaunch is checked against the checkpoint it resumes.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, TypeAlias

import lightning as L
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.hooks import RemovableHandle

from autoware_ml.resume.data_loader import LAYOUT_CHANGE_HINT

logger = logging.getLogger(__name__)

# Positional and keyword arguments of an optimizer's step, passed through to its step hooks.
StepArguments: TypeAlias = tuple[object, ...]
StepKeywordArguments: TypeAlias = dict[str, object]
# Signature of the step pre-hooks and post-hooks the callback registers on every optimizer.
OptimizerStepHook: TypeAlias = Callable[[Optimizer, StepArguments, StepKeywordArguments], None]
# A param group's learning rate; torch also accepts a tensor.
LearningRate: TypeAlias = float | Tensor

# Name of the metric the factor is logged under, at the first step of every launch.
FACTOR_METRIC = "learning_rate_scale_factor"


class LearningRateScalingRule(StrEnum):
    """
    How the learning rate follows the ratio of the global batch to the tuned one.

    Attributes:
      SQRT: Factor of the square root of the ratio, the rule for adaptive optimizers such as
        Adam and AdamW.
      LINEAR: Factor of the ratio, the rule for SGD.
      NONE: Keep the learning rate.
    """

    SQRT = auto()
    LINEAR = auto()
    NONE = auto()

    def factor(self, ratio: float) -> float:
        """
        Return the learning-rate factor for a ratio of global batches.

        Args:
          ratio: Global batch of the run divided by the tuned global batch.

        Returns:
          float: Factor every learning rate is multiplied with.
        """

        if self is LearningRateScalingRule.SQRT:
            return math.sqrt(ratio)
        if self is LearningRateScalingRule.LINEAR:
            return ratio
        return 1.0


@dataclass(frozen=True)
class TrainingLayout:
    """
    How a launch splits its global batch.

    Attributes:
      world_size: Number of ranks.
      batch_size: Samples per batch on every rank.
      accumulate_grad_batches: Batches accumulated into one optimizer step.
    """

    world_size: int
    batch_size: int
    accumulate_grad_batches: int

    @property
    def global_batch(self) -> int:
        """Return the samples of one optimizer step over every rank."""
        return self.world_size * self.batch_size * self.accumulate_grad_batches

    @classmethod
    def of_trainer(cls, trainer: L.Trainer) -> TrainingLayout | None:
        """
        Return the layout of a trainer, None when its batch size is unknown.

        Args:
          trainer: Trainer with its training dataloader built.

        Returns:
          TrainingLayout | None: The trainer's layout.
        """

        batch_size = getattr(trainer.train_dataloader, "batch_size", None)
        if batch_size is None:
            return None
        return cls(
            world_size=int(trainer.world_size),
            batch_size=int(batch_size),
            accumulate_grad_batches=int(trainer.accumulate_grad_batches),
        )

    def to_dict(self) -> dict[str, int]:
        """Return the layout as the plain mapping stored in the checkpoint."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, state_dict: Mapping[str, int]) -> TrainingLayout:
        """
        Build a layout from the mapping stored in the checkpoint.

        Args:
          state_dict: Mapping produced by :meth:`to_dict`.

        Returns:
          TrainingLayout: The layout.
        """

        return cls(**{field.name: int(state_dict[field.name]) for field in dataclasses.fields(cls)})

    def __str__(self) -> str:
        """Describe the layout for messages."""
        return (
            f"{self.world_size} ranks x batch size {self.batch_size} x accumulation "
            f"{self.accumulate_grad_batches} (global batch {self.global_batch})"
        )


class BatchSizeLearningRateScaling(L.Callback):
    """
    Multiply the learning rate of every optimizer step after a change of the global batch.

    The factor is applied around each optimizer step only: the param groups hold the tuned
    learning rate at every other moment, so schedulers keep computing from it, checkpoints
    store it and the logged learning rate is the tuned one. The factor itself is logged as the
    ``learning_rate_scale_factor`` metric at the first step of every launch. The tuned global
    batch is the one of the run's first launch and travels in the checkpoint, so successive
    relaunches do not compound their factors. Include it through ``/defaults/preemption``.

    Every checkpoint also stores the layout of the launch that wrote it. A resume whose
    number of ranks, batch size or gradient accumulation differs from it is refused unless
    ``allow_layout_change`` is set.
    """

    def __init__(
        self,
        rule: str | LearningRateScalingRule = LearningRateScalingRule.SQRT,
        allow_layout_change: bool = False,
    ) -> None:
        """
        Initialize the callback.

        Args:
          rule: Scaling rule, ``sqrt``, ``linear`` or ``none``.
          allow_layout_change: Accept a resume in another layout than the checkpoint's, and
            scale the learning rate when its global batch differs from the tuned one,
            instead of failing it.
        """

        self.rule = LearningRateScalingRule(rule)
        self.allow_layout_change = allow_layout_change
        self.reference_global_batch: int | None = None
        # Layout of the launch that wrote the resumed checkpoint, and of this launch.
        self.checkpoint_layout: TrainingLayout | None = None
        self.layout: TrainingLayout | None = None
        self.factor = 1.0
        self._handles: list[RemovableHandle] = []

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Check the layout against the checkpoint's and hook the optimizers when scaling.

        Args:
          trainer: Trainer of the run, with a resumed checkpoint already restored.
          pl_module: Trained module.

        Raises:
          RuntimeError: Raised when the layout differs from the checkpoint's and the callback
            does not allow a layout change.
        """

        layout = TrainingLayout.of_trainer(trainer)
        if layout is None:
            logger.warning("The global batch of the run is unknown; keeping the learning rate.")
            return
        if trainer.ckpt_path is not None:
            self._check_resumed_layout(layout)
        self.layout = layout
        if self.reference_global_batch is None:
            self.reference_global_batch = layout.global_batch
        ratio = layout.global_batch / self.reference_global_batch
        self.factor = self.rule.factor(ratio)
        for run_logger in trainer.loggers:
            run_logger.log_metrics({FACTOR_METRIC: self.factor}, step=trainer.global_step)
        if self.factor == 1.0:
            return
        logger.warning(
            "Global batch %d instead of the tuned %d: every learning rate is multiplied by "
            "%.4g (%s rule) in the optimizer steps of this run.",
            layout.global_batch,
            self.reference_global_batch,
            self.factor,
            self.rule,
        )
        for optimizer in trainer.optimizers:
            pre_hook, post_hook = self._step_hooks()
            self._handles.append(optimizer.register_step_pre_hook(pre_hook))
            self._handles.append(optimizer.register_step_post_hook(post_hook))

    def _check_resumed_layout(self, layout: TrainingLayout) -> None:
        """
        Refuse a resume in another layout than the checkpoint's unless it is allowed.

        Args:
          layout: Layout of this launch.

        Raises:
          RuntimeError: Raised when the layouts differ and a layout change is not allowed.
        """

        if self.checkpoint_layout is not None:
            changed = layout != self.checkpoint_layout
            previous = str(self.checkpoint_layout)
        elif self.reference_global_batch is not None:
            # Written before the layout was stored: only the global batch is known.
            changed = layout.global_batch != self.reference_global_batch
            previous = f"a global batch of {self.reference_global_batch}"
        else:
            logger.warning(
                "The checkpoint does not record the layout it was written with; the number of "
                "ranks and the batch size are checked by the dataloader, the gradient "
                "accumulation cannot be checked."
            )
            return
        if changed and not self.allow_layout_change:
            raise RuntimeError(
                f"The checkpoint was written with {previous}, this run uses {layout}. "
                f"{LAYOUT_CHANGE_HINT}"
            )

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Remove the optimizer hooks."""
        self._remove_hooks()

    def on_exception(
        self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException
    ) -> None:
        """Remove the optimizer hooks when the run fails."""
        self._remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        """Return the tuned global batch and the layout of this launch for the checkpoint."""
        return {
            "reference_global_batch": self.reference_global_batch,
            "layout": None if self.layout is None else self.layout.to_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Restore the tuned global batch and the layout the checkpoint was written with.

        Args:
          state_dict: Mapping produced by :meth:`state_dict`.
        """

        self.reference_global_batch = state_dict.get("reference_global_batch")
        layout = state_dict.get("layout")
        self.checkpoint_layout = None if layout is None else TrainingLayout.from_dict(layout)

    def _step_hooks(self) -> tuple[OptimizerStepHook, OptimizerStepHook]:
        """
        Build the hooks that scale the learning rates of one optimizer around its step.

        Returns:
          tuple: The step pre-hook, which scales, and the step post-hook, which restores.
        """

        # An optimizer whose step calls its parent class's step runs the hooks once per
        # level; only the outermost call scales and restores.
        tuned: list[LearningRate] = []
        depth = 0

        def scale(optimizer: Optimizer, args: StepArguments, kwargs: StepKeywordArguments) -> None:
            nonlocal depth
            depth += 1
            if depth > 1:
                return
            tuned[:] = [group["lr"] for group in optimizer.param_groups]
            for group in optimizer.param_groups:
                group["lr"] = group["lr"] * self.factor

        def restore(
            optimizer: Optimizer, args: StepArguments, kwargs: StepKeywordArguments
        ) -> None:
            nonlocal depth
            depth -= 1
            if depth > 0:
                return
            for group, learning_rate in zip(optimizer.param_groups, tuned, strict=True):
                group["lr"] = learning_rate
            tuned.clear()

        return scale, restore

    def _remove_hooks(self) -> None:
        """Remove every registered optimizer hook."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
