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

from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import WeightAveraging
import torch
from torch import Tensor


class ExponentialMovingAverage(WeightAveraging):
    """Keep an exponential moving average of the model weights and validate with it.

    The first update copies the model. The ``n``-th one, counted from 1, moves the average by

        average = d * average + (1 - d) * weight,  d = decay * (1 - exp(-n / warmup_steps))

    with ``d = decay`` when ``warmup_steps`` is 0. One update follows every optimizer step.
    Parameters and persistent floating-point buffers are averaged; integer and non-persistent
    buffers are copied from the model.

    The average keeps the dtype of the model, which must be float32 (``32-true`` or
    ``bf16-mixed`` precision): in ``bf16-true`` its small steps round away.

    ``WeightAveraging`` validates with the average, saves it as the ``state_dict`` of a
    checkpoint, with the model weights as ``current_model_state`` to resume from, and copies it
    into the model when training ends.
    """

    def __init__(
        self,
        decay: float = 0.9999,
        warmup_steps: int = 2000,
        use_buffers: bool = True,
    ) -> None:
        """Initialize the callback.

        Args:
            decay: Decay the warmup converges to.
            warmup_steps: Time constant of the warmup, in updates; 0 keeps the decay constant.
            use_buffers: Whether the floating-point buffers, such as the running statistics
                of the batch norms, are averaged too, rather than copied from the model.

        Raises:
            ValueError: If ``decay`` is not in [0, 1) or ``warmup_steps`` is negative.
        """
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}.")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be at least 0, got {warmup_steps}.")
        self.decay = decay
        self.warmup_steps = warmup_steps
        super().__init__(use_buffers=use_buffers, multi_avg_fn=self._update)
        self._derived_buffer_names: list[str] = []

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Create the average when fitting begins and list the buffers it copies.

        Args:
            trainer: The trainer.
            pl_module: The model.
            stage: The trainer stage.
        """
        super().setup(trainer, pl_module, stage)
        saved = pl_module.state_dict().keys()
        self._derived_buffer_names = [
            name for name, _ in pl_module.named_buffers() if name not in saved
        ]

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Update the average after an optimizer step, then copy the derived buffers.

        Args:
            trainer: The trainer.
            pl_module: The model.
            outputs: Outputs of the training step.
            batch: The batch.
            batch_idx: Index of the batch.
        """
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        self._copy_derived_buffers(pl_module)

    @torch.no_grad()
    def _copy_derived_buffers(self, pl_module: LightningModule) -> None:
        """Copy the non-persistent buffers of the model into the average.

        They hold values derived from the configuration, where averaging an infinite value
        would give NaN.

        Args:
            pl_module: The model.
        """
        if self._average_model is None:
            return
        average = self._average_model.module
        for name in self._derived_buffer_names:
            average.get_buffer(name).copy_(pl_module.get_buffer(name))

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
        self, averages: Sequence[Tensor], weights: Sequence[Tensor], num_averaged: Tensor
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
        torch._foreach_lerp_(averages, weights, 1.0 - decay)
