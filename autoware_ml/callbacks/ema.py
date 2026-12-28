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

"""Exponential moving average of the model weights, with a warmup of the decay.

The decay rises from 0 towards ``decay`` with a time constant of ``warmup_steps`` updates, so
the average follows the model closely early in training and smooths it more later.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from jaxtyping import Int, Shaped
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import WeightAveraging
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.exceptions import MisconfigurationException
import torch
from torch import Tensor

from autoware_ml.callbacks.utils import SHARDED_STRATEGIES, callbacks_before
from autoware_ml.resume.periodic_checkpoint import PeriodicCheckpoint


class ExponentialMovingAverage(WeightAveraging):
    """Keep an exponential moving average of the model weights and validate with it.

    The first update copies the model. The ``n``-th one, counted from 1, moves the average by

        average = d * average + (1 - d) * weight,  d = decay * (1 - exp(-n / warmup_steps))

    with ``d = decay`` when ``warmup_steps`` is 0. One update follows every optimizer step.
    Parameters and floating-point buffers are averaged, integer buffers are copied from the
    model. An infinite value of a buffer stays infinite.

    ``WeightAveraging`` validates with the average, saves it as the ``state_dict`` of a
    checkpoint, with the model weights as ``current_model_state`` to resume from, and copies it
    into the model when training ends.

    Fitting fails at start when the model is not float32 (``32-true``, ``bf16-mixed`` and
    ``16-mixed`` precision), under a sharded strategy, and when a ``PeriodicCheckpoint`` comes
    before this callback, since it would save the average before the update of its step.
    """

    def __init__(
        self,
        decay: float = 0.9999,
        warmup_steps: int = 2000,
    ) -> None:
        """Initialize the callback.

        Args:
            decay: Decay the warmup converges to.
            warmup_steps: Time constant of the warmup, in updates; 0 keeps the decay constant.

        Raises:
            ValueError: If ``decay`` is not in (0, 1) or ``warmup_steps`` is negative.
        """
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}.")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be at least 0, got {warmup_steps}.")
        self.decay = decay
        self.warmup_steps = warmup_steps
        super().__init__(use_buffers=True, multi_avg_fn=self._update)
        # Whether the model holds the average, as during validation
        self._swapped = False

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Create the average when fitting begins.

        Args:
            trainer: The trainer.
            pl_module: The model.
            stage: The trainer stage.

        Raises:
            ValueError: If a ``PeriodicCheckpoint`` comes before this callback.
        """
        if stage != TrainerFn.FITTING:
            return
        earlier = callbacks_before(trainer, self)
        if any(isinstance(callback, PeriodicCheckpoint) for callback in earlier):
            raise ValueError(
                f"A PeriodicCheckpoint before {type(self).__name__} saves the average "
                "before the update of its step, list it after."
            )
        super().setup(trainer, pl_module, stage)
        # A callback that has fitted before starts over; a resumed run restores the step later
        self._latest_update_step = 0
        self._swapped = False

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Reject the strategies and precisions the average does not support.

        The precision plugin has converted the model at this point, unlike in ``setup``.

        Args:
            trainer: The trainer.
            pl_module: The model.

        Raises:
            MisconfigurationException: Under a sharded strategy, or when the model is not
                float32.
        """
        self._check_strategy(trainer)
        self._check_precision(pl_module)

    def _check_strategy(self, trainer: Trainer) -> None:
        """Reject a strategy that shards the model across ranks.

        Args:
            trainer: The trainer.

        Raises:
            MisconfigurationException: Under a sharded strategy.
        """
        if isinstance(trainer.strategy, SHARDED_STRATEGIES):
            raise MisconfigurationException(
                f"{type(self).__name__} keeps a full copy of the model, which "
                f"{type(trainer.strategy).__name__} shards. Use a non-sharded strategy such as "
                "DDP."
            )

    def _check_precision(self, pl_module: LightningModule) -> None:
        """Reject a model whose weights are not float32.

        Args:
            pl_module: The model.

        Raises:
            MisconfigurationException: When a parameter is not float32.
        """
        dtypes = {param.dtype for param in pl_module.parameters()}
        if dtypes != {torch.float32}:
            raise MisconfigurationException(
                f"{type(self).__name__} needs float32 weights, the model has "
                f"{sorted(map(str, dtypes))}. Use 32-true, or bf16-mixed or 16-mixed, which keep "
                "the weights in float32."
            )

    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        """Save the average as the ``state_dict`` and the model as ``current_model_state``.

        A checkpoint saved during validation, such as on an interrupt, finds the two swapped,
        so their entries are exchanged back.

        Args:
            trainer: The trainer.
            pl_module: The model.
            checkpoint: The checkpoint being saved.
        """
        super().on_save_checkpoint(trainer, pl_module, checkpoint)
        if self._swapped:
            checkpoint["state_dict"], checkpoint["current_model_state"] = (
                checkpoint["current_model_state"],
                checkpoint["state_dict"],
            )

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Swap the average into the model and record it.

        Args:
            trainer: The trainer.
            pl_module: The model.
        """
        super().on_validation_epoch_start(trainer, pl_module)
        self._swapped = self._average_model is not None

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Swap the model weights back and record it.

        Args:
            trainer: The trainer.
            pl_module: The model.
        """
        super().on_validation_epoch_end(trainer, pl_module)
        self._swapped = False

    def decay_at(self, update: int) -> float:
        """Decay of the given update, counted from 1.

        Args:
            update: Index of the update.

        Returns:
            Weight of the average in the update.
        """
        if self.warmup_steps == 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-update / self.warmup_steps))

    @torch.no_grad()
    def _update(
        self,
        averages: Sequence[Shaped[Tensor, "..."]],
        weights: Sequence[Shaped[Tensor, "..."]],
        num_averaged: Int[Tensor, ""],
    ) -> None:
        """Move a group of averaged tensors of one device and dtype towards the model.

        ``AveragedModel`` calls it from the second update on.

        Args:
            averages: Averaged tensors, updated in place.
            weights: The matching tensors of the model.
            num_averaged: Count of the previous updates.
        """
        if not (averages[0].is_floating_point() or averages[0].is_complex()):
            torch._foreach_copy_(averages, weights)
            return
        decay = self.decay_at(int(num_averaged) + 1)
        # A lerp would compute inf - inf for an infinite value, which is NaN
        torch._foreach_mul_(averages, decay)
        torch._foreach_add_(averages, weights, alpha=1.0 - decay)
