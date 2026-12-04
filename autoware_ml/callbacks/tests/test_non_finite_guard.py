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

"""Unit tests for the non-finite training guard: the first non-finite loss without a gradient
scaler, consecutive non-finite losses under one, outputs without a loss, and the gradient scaler
of fp16 training that recovers from a low scale, skips every step or reaches an unrecoverable
scale."""

from __future__ import annotations

from dataclasses import dataclass
import unittest

from lightning.pytorch import Trainer
from lightning.pytorch.plugins.precision import MixedPrecision
import torch
from torch.optim import SGD

from autoware_ml.callbacks.non_finite_guard import NonFiniteGuard, NonFiniteTrainingError


def build_trainer(
    scaler: torch.amp.GradScaler | None = None, precision: str = "32-true"
) -> Trainer:
    """Build a single-process CPU trainer in ``precision``, or in fp16 with ``scaler`` if given."""
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        precision=precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    if scaler is not None:
        trainer.strategy.precision_plugin = MixedPrecision("16-mixed", "cpu", scaler=scaler)
    return trainer


@dataclass
class ScaledTraining:
    """One parameter trained through a real gradient scaler, with the guard's hooks around it.

    Attributes:
        guard: The guard under test.
        scaler: Gradient scaler of the fp16 trainer.
        trainer: Trainer whose precision plugin holds ``scaler``.
        param: The trained parameter.
        optimizer: Optimizer stepping ``param`` through ``scaler``.
    """

    guard: NonFiniteGuard
    scaler: torch.amp.GradScaler
    trainer: Trainer
    param: torch.nn.Parameter
    optimizer: SGD

    @classmethod
    def build(
        cls, guard: NonFiniteGuard, init_scale: float, growth_interval: int = 1
    ) -> ScaledTraining:
        """Build the training around a scaler starting at ``init_scale``."""
        scaler = torch.amp.GradScaler("cpu", init_scale=init_scale, growth_interval=growth_interval)
        param = torch.nn.Parameter(torch.ones(2))
        return cls(guard, scaler, build_trainer(scaler), param, SGD([param], lr=0.1))

    def step(self, batch_idx: int, overflow: bool) -> None:
        """Run one batch with a finite loss, giving it non-finite gradients when ``overflow``."""
        self.optimizer.zero_grad()
        loss = self.param.sum()
        self.scaler.scale(loss).backward()
        if overflow:
            self.param.grad.fill_(float("inf"))
        self.guard.on_before_optimizer_step(self.trainer, None, self.optimizer)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.guard.on_train_batch_end(self.trainer, None, {"loss": loss.detach()}, None, batch_idx)


class TestNonFiniteLoss(unittest.TestCase):
    """Unit tests for the non-finite loss check."""

    def test_first_non_finite_loss_without_scaler_aborts(self) -> None:
        """Test that without a gradient scaler the first non-finite loss aborts the run.

        Input: a finite loss, then a nan loss, on a 32-true and a bf16-mixed trainer with
        max_consecutive_non_finite=20.
        Expected: the nan loss raises NonFiniteTrainingError, since its optimizer step has
        already written NaN into the weights.
        Check: the error names batch 1 and the missing gradient scaler.
        """
        for precision in ("32-true", "bf16-mixed"):
            with self.subTest(precision=precision):
                guard = NonFiniteGuard(max_consecutive_non_finite=20)
                trainer = build_trainer(precision=precision)
                guard.on_train_batch_end(trainer, None, {"loss": torch.tensor(1.0)}, None, 0)

                with self.assertRaisesRegex(NonFiniteTrainingError, "batch 1.*no gradient scaler"):
                    guard.on_train_batch_end(
                        trainer, None, {"loss": torch.tensor(float("nan"))}, None, 1
                    )

    def test_isolated_non_finite_losses_with_scaler_are_tolerated(self) -> None:
        """Test that under a gradient scaler a finite loss resets the count of non-finite ones.

        Input: losses 1, nan, 0.9, inf, nan, 0.8 on a 16-mixed trainer with a CPU gradient
        scaler and max_consecutive_non_finite=3.
        Expected: no error, since the scaler skips those steps and at most two non-finite
        losses come in a row.
        Check: the count of consecutive non-finite losses is 0 after the last finite loss.
        """
        guard = NonFiniteGuard(max_consecutive_non_finite=3)
        trainer = build_trainer(torch.amp.GradScaler("cpu"))
        losses = [1.0, float("nan"), 0.9, float("inf"), float("nan"), 0.8]

        for batch_idx, value in enumerate(losses):
            guard.on_train_batch_end(trainer, None, {"loss": torch.tensor(value)}, None, batch_idx)

        self.assertEqual(guard._consecutive_non_finite, 0)

    def test_consecutive_non_finite_losses_with_scaler_abort(self) -> None:
        """Test that under a gradient scaler max_consecutive_non_finite nan losses in a row abort.

        Input: three nan losses, returned as bare tensors, on a 16-mixed trainer with a CPU
        gradient scaler and max_consecutive_non_finite=3.
        Expected: the third loss raises NonFiniteTrainingError.
        Check: the error names the three consecutive batches.
        """
        guard = NonFiniteGuard(max_consecutive_non_finite=3)
        trainer = build_trainer(torch.amp.GradScaler("cpu"))
        guard.on_train_batch_end(trainer, None, torch.tensor(float("nan")), None, 0)
        guard.on_train_batch_end(trainer, None, torch.tensor(float("nan")), None, 1)

        with self.assertRaisesRegex(NonFiniteTrainingError, "3 consecutive"):
            guard.on_train_batch_end(trainer, None, torch.tensor(float("nan")), None, 2)

    def test_outputs_without_a_loss_are_ignored(self) -> None:
        """Test that steps returning no loss tensor are not counted.

        Input: outputs None and a mapping without a loss, with max_consecutive_non_finite=1.
        Expected: no error.
        Check: the count of consecutive non-finite losses stays 0.
        """
        guard = NonFiniteGuard(max_consecutive_non_finite=1)

        for batch_idx, outputs in enumerate((None, {"other": 1})):
            with self.subTest(outputs=outputs):
                guard.on_train_batch_end(build_trainer(), None, outputs, None, batch_idx)
                self.assertEqual(guard._consecutive_non_finite, 0)

    def test_limits_below_one_are_rejected(self) -> None:
        """Test that a limit below 1 is rejected at construction.

        Input: max_consecutive_non_finite=0, then max_consecutive_skipped_steps=0.
        Expected: ValueError for each.
        Check: the raised exception type.
        """
        for kwargs in ({"max_consecutive_non_finite": 0}, {"max_consecutive_skipped_steps": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                NonFiniteGuard(**kwargs)


class TestGradientScaler(unittest.TestCase):
    """Unit tests for the gradient scaler check of fp16 training."""

    def test_scaler_recovers_from_a_scale_below_one(self) -> None:
        """Test that a scaler that drops below 1 and grows back does not abort the run.

        Input: a scaler starting at 4 that skips five steps on non-finite gradients (scale
        0.125), then takes five clean steps, with max_consecutive_skipped_steps=10.
        Expected: no error; the clean steps reset the count and grow the scale again.
        Check: the count of skipped steps is 0 and the final scale is above 1.
        """
        training = ScaledTraining.build(NonFiniteGuard(max_consecutive_skipped_steps=10), 4.0)

        for batch_idx in range(5):
            training.step(batch_idx, overflow=True)
        self.assertLess(training.scaler.get_scale(), 1.0)
        for batch_idx in range(5, 10):
            training.step(batch_idx, overflow=False)

        self.assertEqual(training.guard._consecutive_skipped_steps, 0)
        self.assertGreater(training.scaler.get_scale(), 1.0)

    def test_scaler_that_skips_every_step_aborts(self) -> None:
        """Test that sustained skipped optimizer steps abort the run although the loss is finite.

        Input: a scaler starting at 65536 whose every step has non-finite gradients, with
        max_consecutive_skipped_steps=5.
        Expected: the fifth skipped step raises NonFiniteTrainingError.
        Check: the error names the five skipped steps, raised at batch 4.
        """
        training = ScaledTraining.build(NonFiniteGuard(max_consecutive_skipped_steps=5), 65536.0)
        for batch_idx in range(4):
            training.step(batch_idx, overflow=True)

        with self.assertRaisesRegex(NonFiniteTrainingError, "skipped 5 consecutive.*batch 4"):
            training.step(4, overflow=True)

    def test_zero_scale_aborts(self) -> None:
        """Test that a zero scale, which can never grow back, aborts the run at once.

        Input: a scaler at scale 0 taking one step with finite gradients.
        Expected: NonFiniteTrainingError on that step.
        Check: the error names the unrecoverable scale.
        """
        training = ScaledTraining.build(NonFiniteGuard(), 0.0)

        with self.assertRaisesRegex(NonFiniteTrainingError, "unrecoverable scale 0"):
            training.step(0, overflow=False)

    def test_batches_without_an_optimizer_step_keep_the_count(self) -> None:
        """Test that accumulation batches neither count nor reset skipped steps.

        Input: two skipped steps, then a batch end without an optimizer step.
        Expected: no error.
        Check: the count of skipped steps is still 2.
        """
        training = ScaledTraining.build(NonFiniteGuard(), 65536.0)
        training.step(0, overflow=True)
        training.step(1, overflow=True)

        training.guard.on_train_batch_end(
            training.trainer, None, {"loss": torch.tensor(1.0)}, None, 2
        )

        self.assertEqual(training.guard._consecutive_skipped_steps, 2)

    def test_trainer_without_scaler_skips_the_scaler_check(self) -> None:
        """Test that bf16 and fp32 training, which have no gradient scaler, pass the scaler check.

        Input: an fp32 trainer and an optimizer step hook followed by a finite loss.
        Expected: no error and no recorded scale.
        Check: the count of skipped steps stays 0.
        """
        guard = NonFiniteGuard(max_consecutive_skipped_steps=1)
        trainer = build_trainer()
        optimizer = SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)

        guard.on_before_optimizer_step(trainer, None, optimizer)
        guard.on_train_batch_end(trainer, None, {"loss": torch.tensor(1.0)}, None, 0)

        self.assertEqual(guard._consecutive_skipped_steps, 0)


if __name__ == "__main__":
    unittest.main()
