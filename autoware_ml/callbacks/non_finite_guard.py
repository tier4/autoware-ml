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

"""Abort a run that can no longer learn instead of finishing the epoch on NaN.

A run whose loss goes non-finite keeps going: the weights or BatchNorm running statistics turn
NaN, and the epoch ends hours later with a NaN loss that ``EarlyStopping`` then reports as a
normal end of training. This happens in any precision, from an activation overflow, a model bug
or a learning rate the model cannot take, and under ``16-mixed`` the gradient scaler can also
skip every step so that the weights never change. This callback watches every training batch
on every rank and raises as soon as the run is dead, so the job exits non-zero within minutes
and a dependent job does not start from the poisoned checkpoint. Without a gradient scaler the
first non-finite loss already reaches the weights through the optimizer step, so the callback
raises at once; under ``16-mixed`` the scaler skips such steps, so it tolerates isolated ones.
"""

from __future__ import annotations

import math

from jaxtyping import Float
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.plugins.precision import FSDPPrecision, MixedPrecision
from lightning.pytorch.utilities.types import STEP_OUTPUT
import torch
from torch.optim import Optimizer


class NonFiniteTrainingError(RuntimeError):
    """Raised when training can no longer make progress."""


class NonFiniteGuard(Callback):
    """Stop at a non-finite loss that reached the weights or at a dead gradient scaler.

    The loss check covers every precision. Without a gradient scaler, as in ``32-true`` and
    ``bf16-mixed`` training, the optimizer applies a non-finite gradient as it is, so the first
    batch whose loss is non-finite on any rank aborts the run before a checkpoint can save the
    NaN weights. Under ``16-mixed`` the scaler skips the optimizer step of such a batch, so only
    ``max_consecutive_non_finite`` of them in a row abort the run.

    The scaler check applies to ``16-mixed`` training, whose precision plugin is the only one
    with a gradient scaler. The scaler skips the
    optimizer step and lowers its scale on every overflow and raises it again after a run of
    clean steps, so a small scale on its own is not fatal. The scaler is dead when it skips
    ``max_consecutive_skipped_steps`` optimizer steps in a row, or when its scale is zero or
    non-finite, from where it can never grow back.
    """

    def __init__(
        self, max_consecutive_non_finite: int = 20, max_consecutive_skipped_steps: int = 50
    ) -> None:
        """Initialize the callback.

        Args:
            max_consecutive_non_finite: Number of consecutive training batches with a
                non-finite loss on any rank after which a run with a gradient scaler
                (``16-mixed``) is aborted. A few isolated overflows are normal while the scaler
                finds its scale, and it skips their optimizer steps. Without a scaler the first
                such batch aborts the run, whatever this limit.
            max_consecutive_skipped_steps: Number of consecutive optimizer steps the gradient
                scaler skips after which the run is aborted.

        Raises:
            ValueError: When either limit is below 1.
        """
        super().__init__()
        if max_consecutive_non_finite < 1 or max_consecutive_skipped_steps < 1:
            raise ValueError(
                "max_consecutive_non_finite and max_consecutive_skipped_steps must be at "
                f"least 1, got {max_consecutive_non_finite} and {max_consecutive_skipped_steps}."
            )
        self.max_consecutive_non_finite = max_consecutive_non_finite
        self.max_consecutive_skipped_steps = max_consecutive_skipped_steps
        self._consecutive_non_finite = 0
        self._consecutive_skipped_steps = 0
        self._scale_before_step: float | None = None

    @staticmethod
    def _loss_of(outputs: STEP_OUTPUT) -> Float[torch.Tensor, "*loss_shape"] | None:
        """Return the training loss of a step's outputs.

        Args:
            outputs: Outputs of ``training_step``, a loss tensor or a mapping with ``loss``.

        Returns:
            The loss tensor, or ``None`` when the outputs carry none.
        """
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        return loss if isinstance(loss, torch.Tensor) else None

    @staticmethod
    def _scaler_of(trainer: Trainer) -> torch.amp.GradScaler | None:
        """Return the trainer's gradient scaler.

        Args:
            trainer: The running trainer.

        Returns:
            The scaler, or ``None`` when the precision plugin has none, as in ``bf16-mixed``
            and ``32-true`` training.
        """
        plugin = trainer.precision_plugin
        if not isinstance(plugin, MixedPrecision | FSDPPrecision):
            return None
        return plugin.scaler

    @classmethod
    def _scale_of(cls, trainer: Trainer) -> float | None:
        """Return the current scale of the trainer's gradient scaler.

        Args:
            trainer: The running trainer.

        Returns:
            The scale, or ``None`` when the precision plugin has no gradient scaler.
        """
        scaler = cls._scaler_of(trainer)
        return None if scaler is None else float(scaler.get_scale())

    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: LightningModule, optimizer: Optimizer
    ) -> None:
        """Record the scale the gradient scaler steps with, before the step updates it.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
            optimizer: The optimizer about to step.
        """
        self._scale_before_step = self._scale_of(trainer)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Abort the run when the loss or the gradient scaler shows it can no longer learn.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
            outputs: Outputs of the training step.
            batch: The training batch.
            batch_idx: Index of the batch in the epoch.

        Raises:
            NonFiniteTrainingError: Raised by the loss or the scaler check.
        """
        scale_before_step, self._scale_before_step = self._scale_before_step, None
        loss = self._loss_of(outputs)
        if loss is None:
            return
        self._check_loss(trainer, loss, batch_idx)
        # Batches that accumulate gradients without an optimizer step leave the count as is.
        if scale_before_step is not None:
            self._check_scaler(trainer, scale_before_step, batch_idx)

    def _check_loss(
        self, trainer: Trainer, loss: Float[torch.Tensor, "*loss_shape"], batch_idx: int
    ) -> None:
        """Count consecutive batches whose loss is non-finite on any rank.

        Args:
            trainer: The running trainer.
            loss: Training loss of this rank.
            batch_idx: Index of the batch in the epoch.

        Raises:
            NonFiniteTrainingError: Raised at the first such batch without a gradient scaler,
                and after ``max_consecutive_non_finite`` such batches with one.
        """
        non_finite: Float[torch.Tensor, ""] = (~torch.isfinite(loss.detach())).any().float()
        # One rank overflowing poisons the all-reduced gradients of every rank, so the
        # decision has to be shared; otherwise the ranks would disagree on stopping.
        non_finite_on_any_rank = float(trainer.strategy.reduce(non_finite, reduce_op="sum")) > 0
        self._consecutive_non_finite = (
            self._consecutive_non_finite + 1 if non_finite_on_any_rank else 0
        )
        if non_finite_on_any_rank and self._scaler_of(trainer) is None:
            raise NonFiniteTrainingError(
                f"NonFiniteGuard: the training loss was non-finite at batch {batch_idx} of epoch "
                f"{trainer.current_epoch} and the precision has no gradient scaler to skip the "
                "optimizer step, so the weights are no longer finite. Typical causes are an "
                "activation overflow, a model bug or a learning rate the model cannot take."
            )
        if self._consecutive_non_finite >= self.max_consecutive_non_finite:
            raise NonFiniteTrainingError(
                f"NonFiniteGuard: the training loss was non-finite on {self._consecutive_non_finite} "
                f"consecutive batches (last batch {batch_idx}, epoch {trainer.current_epoch}); "
                "the run cannot recover. Typical causes are an activation overflow, a model bug or a "
                "learning rate the model cannot take."
            )

    def _check_scaler(self, trainer: Trainer, scale_before_step: float, batch_idx: int) -> None:
        """Count consecutive skipped optimizer steps and reject an unrecoverable scale.

        The scaler only lowers its scale when it skips a step, so a scale below the one the
        step started with marks a skipped step. The scaler state is the same on every rank.

        Args:
            trainer: The running trainer.
            scale_before_step: Scale of the gradient scaler before this batch's optimizer step.
            batch_idx: Index of the batch in the epoch.

        Raises:
            NonFiniteTrainingError: Raised after ``max_consecutive_skipped_steps`` skipped steps
                or when the scale is zero or non-finite.
        """
        scale = self._scale_of(trainer)
        if scale is None:
            return
        if scale <= 0.0 or not math.isfinite(scale):
            raise NonFiniteTrainingError(
                f"NonFiniteGuard: the gradient scaler reached the unrecoverable scale {scale:g} "
                f"at batch {batch_idx} of epoch {trainer.current_epoch}; it can never grow back."
            )
        skipped = scale < scale_before_step
        self._consecutive_skipped_steps = self._consecutive_skipped_steps + 1 if skipped else 0
        if self._consecutive_skipped_steps >= self.max_consecutive_skipped_steps:
            raise NonFiniteTrainingError(
                f"NonFiniteGuard: the gradient scaler skipped {self._consecutive_skipped_steps} "
                f"consecutive optimizer steps (scale now {scale:g}, batch {batch_idx}, epoch "
                f"{trainer.current_epoch}); the weights no longer change. The backward pass "
                "overflows fp16."
            )
