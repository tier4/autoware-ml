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

"""End to end tests of a resume with another batch size: epoch end and learning rate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from autoware_ml.resume.data_loader import (
    ResumableDataLoader,
    ResumableDistributedSampler,
    ResumableTrainLoaderMixin,
)
from autoware_ml.resume.scheduler_horizon import SchedulerHorizon
from autoware_ml.utils.schedulers.iter_warmup_epoch_cosine import IterWarmupEpochCosineLR

_NUM_SAMPLES = 40


class IndexDataset(Dataset):
    """Dataset whose samples are their own indices."""

    def __len__(self) -> int:
        return _NUM_SAMPLES

    def __getitem__(self, index: int) -> int:
        return index


class Preempted(RuntimeError):
    """Stands in for the kill a requeue delivers without any grace period."""


class TinyModule(L.LightningModule):
    """Tiny model with an epoch-wise or a step-wise scheduler that records its training.

    ``scheduler`` is ``epoch`` (StepLR), ``step`` (OneCycleLR sized from the run), ``fixed``
    (OneCycleLR over a fixed 1000 steps) or ``cosine`` (IterWarmupEpochCosineLR, stepped every
    optimizer step).
    """

    def __init__(self, scheduler: str) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.scheduler = scheduler
        self.batch_indices: list[tuple[int, int]] = []
        self.validated_epochs: list[int] = []

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        self.batch_indices.append((self.current_epoch, batch_idx))
        return self.layer(batch.float().unsqueeze(1)).mean()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        self.layer(batch.float().unsqueeze(1))

    def on_validation_epoch_end(self) -> None:
        self.validated_epochs.append(self.current_epoch)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1, momentum=0.9)
        if self.scheduler == "epoch":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        if self.scheduler == "fixed":
            total_steps = 1000
        else:
            total_steps = int(self.trainer.estimated_stepping_batches)
        if self.scheduler == "cosine":
            scheduler = IterWarmupEpochCosineLR(
                optimizer,
                total_steps=total_steps,
                max_epochs=int(self.trainer.max_epochs),
                warmup_iters=1,
                warmup_start_factor=0.5,
                eta_min_factor=0.01,
            )
        else:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=0.1, total_steps=total_steps
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class IndexDataModule(ResumableTrainLoaderMixin, L.LightningDataModule):
    """Index datamodule carrying its loader position through the framework's mixin."""

    def __init__(self, batch_size: int) -> None:
        super().__init__()
        self.batch_size = batch_size

    def train_dataloader(self) -> ResumableDataLoader:
        dataset = IndexDataset()
        sampler = ResumableDistributedSampler(dataset, shuffle=True, seed=3)
        loader = ResumableDataLoader(
            dataset,
            sampler=sampler,
            batch_size=self.batch_size,
            collate_fn=torch.tensor,
            allow_layout_change=True,
        )
        return self._attach_train_loader(loader)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(IndexDataset(), batch_size=10, collate_fn=torch.tensor)


class SaveAndDie(L.Callback):
    """Save a checkpoint after a given batch of a given epoch, then die like a preemption."""

    def __init__(self, path: Path, epoch: int, batch_idx: int) -> None:
        self.path = path
        self.epoch = epoch
        self.batch_idx = batch_idx

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if (trainer.current_epoch, batch_idx) == (self.epoch, self.batch_idx):
            trainer.save_checkpoint(self.path)
            raise Preempted(f"killed after batch {batch_idx}")


def _fit(
    module: TinyModule,
    batch_size: int,
    max_epochs: int,
    callbacks: list[L.Callback],
    ckpt_path: Path | None = None,
    accumulate_grad_batches: int = 1,
    max_steps: int = -1,
) -> L.Trainer:
    """Fit on CPU with the given callbacks, validating after every epoch."""
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        max_steps=max_steps,
        accumulate_grad_batches=accumulate_grad_batches,
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, datamodule=IndexDataModule(batch_size), ckpt_path=ckpt_path)
    return trainer


def _learning_rate(trainer: L.Trainer) -> float:
    """Learning rate of the first param group at the end of the run."""
    return float(trainer.optimizers[0].param_groups[0]["lr"])


class TestResumeWithAnotherBatchSize(unittest.TestCase):
    """A run killed mid-epoch and resumed with another batch size."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.checkpoint = Path(temp_dir.name) / "killed.ckpt"

    def _kill(self, scheduler: str, batch_size: int, max_epochs: int, epoch: int, batch: int):
        """Train until the given batch, save and die."""
        with self.assertRaises(Preempted):
            _fit(
                TinyModule(scheduler),
                batch_size,
                max_epochs,
                callbacks=[SaveAndDie(self.checkpoint, epoch, batch)],
            )

    def test_resumed_epoch_ends_with_validation_and_the_epoch_scheduler_step(self) -> None:
        """
        Test that an epoch resumed with another batch size still ends with validation.

        Input: batch size 4 (10 batches per epoch), killed after batch 6 of epoch 1, resumed
        with batch size 8 (5 batches per epoch).
        Expected: the loader continues at batch 3 of 5 and Lightning counts from there, so
        epochs 1 and 2 both end with validation and a scheduler step, and the learning rate
        equals the one of an uninterrupted run.
        Check: the trained batches, the validated epochs, the scheduler's step count and the
        final learning rate against an uninterrupted run.
        """
        reference = _fit(TinyModule("epoch"), batch_size=4, max_epochs=3, callbacks=[])
        self._kill("epoch", batch_size=4, max_epochs=3, epoch=1, batch=5)

        resumed = TinyModule("epoch")
        trainer = _fit(resumed, 8, max_epochs=3, callbacks=[], ckpt_path=self.checkpoint)

        self.assertEqual(
            resumed.batch_indices,
            [(1, 3), (1, 4)] + [(2, index) for index in range(5)],
        )
        self.assertEqual(resumed.validated_epochs, [1, 2])
        self.assertEqual(trainer.lr_scheduler_configs[0].scheduler.last_epoch, 3)
        self.assertAlmostEqual(_learning_rate(trainer), _learning_rate(reference))

    def test_one_cycle_refit_to_a_larger_batch_ends_on_the_last_step(self) -> None:
        """
        Test that OneCycleLR resumed with a larger batch is refit to end on the last step.

        Input: OneCycleLR over 2 epochs of batch size 4 (20 steps), killed after step 5,
        resumed with batch size 8 (10 steps for the run).
        Expected: the scheduler is refit to 10 steps at step 2 (8 steps remain: 3 of epoch 0
        and 5 of epoch 1) and ends exactly on its last step with the final learning rate.
        Check: the scheduler's horizon and last step, and the final learning rate against an
        uninterrupted run with batch size 8.
        """
        reference = _fit(TinyModule("step"), batch_size=8, max_epochs=2, callbacks=[])
        self._kill("step", batch_size=4, max_epochs=2, epoch=0, batch=4)

        trainer = _fit(
            TinyModule("step"),
            8,
            max_epochs=2,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual(scheduler.total_steps, 10)
        self.assertEqual(scheduler.last_epoch, 10)
        self.assertAlmostEqual(_learning_rate(trainer), _learning_rate(reference))

    def test_one_cycle_refit_to_a_smaller_batch_does_not_step_past_its_end(self) -> None:
        """
        Test that OneCycleLR resumed with a smaller batch does not step past its end.

        Input: OneCycleLR over 2 epochs of batch size 4 with accumulation 2 (10 steps),
        killed after batch 6 of epoch 0, resumed with batch size 2 and accumulation 1 (40
        steps for the run).
        Expected: the restored 10-step schedule would raise past its end; the refit one ends
        on step 40 with the final learning rate.
        Check: the scheduler's horizon and last step, and the final learning rate against an
        uninterrupted run with batch size 2.
        """
        reference = _fit(TinyModule("step"), batch_size=2, max_epochs=2, callbacks=[])
        with self.assertRaises(Preempted):
            _fit(
                TinyModule("step"),
                4,
                max_epochs=2,
                callbacks=[SaveAndDie(self.checkpoint, 0, 5)],
                accumulate_grad_batches=2,
            )

        trainer = _fit(
            TinyModule("step"),
            2,
            max_epochs=2,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual(scheduler.total_steps, 40)
        self.assertEqual(scheduler.last_epoch, 40)
        self.assertAlmostEqual(_learning_rate(trainer), _learning_rate(reference))

    def test_one_cycle_refit_at_an_equal_horizon_moves_to_the_resumed_position(self) -> None:
        """
        Test that a converted loader position refits a scheduler whose horizon is unchanged.

        Input: OneCycleLR over 2 epochs of batch size 10 (8 steps), killed after the first
        step, resumed with batch size 12 (also 8 steps). The 10 trained samples are less than
        one batch of 12, so the loader restarts the epoch at batch 0.
        Expected: the scheduler, restored at step 1, is moved back to step 0 and ends on step 8
        with the final learning rate instead of raising on a ninth step.
        Check: the scheduler's horizon and last step, and the final learning rate against an
        uninterrupted run with batch size 12.
        """
        reference = _fit(TinyModule("step"), batch_size=12, max_epochs=2, callbacks=[])
        self._kill("step", batch_size=10, max_epochs=2, epoch=0, batch=0)

        trainer = _fit(
            TinyModule("step"),
            12,
            max_epochs=2,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual((scheduler.total_steps, scheduler.last_epoch), (8, 8))
        self.assertAlmostEqual(_learning_rate(trainer), _learning_rate(reference))

    def test_epoch_cosine_state_without_total_steps_is_refit(self) -> None:
        """
        Test that an epoch-cosine state saved before total_steps was stored is still refit.

        Input: IterWarmupEpochCosineLR over 2 epochs of batch size 4 (20 steps, 10 per
        epoch), killed after step 4; the checkpoint's scheduler state is stripped of
        ``total_steps`` as an older checkpoint has it. Resumed with accumulation 2 (10 steps,
        5 per epoch), so the loader position needs no conversion.
        Expected: the restored horizon is rebuilt as 20 steps from the saved geometry, so the
        scheduler is refit to 10 steps and ends on its last step.
        Check: the scheduler's horizon, steps per epoch and last step.
        """
        self._kill("cosine", batch_size=4, max_epochs=2, epoch=0, batch=3)
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        del checkpoint["lr_schedulers"][0]["total_steps"]
        torch.save(checkpoint, self.checkpoint)

        trainer = _fit(
            TinyModule("cosine"),
            4,
            max_epochs=2,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
            accumulate_grad_batches=2,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual(
            (scheduler.total_steps, scheduler.steps_per_epoch, scheduler.last_epoch),
            (10, 5, 10),
        )

    def test_one_cycle_refit_with_max_steps_set_ends_on_the_last_step(self) -> None:
        """
        Test that OneCycleLR is refit when the run also sets a step limit above its epochs.

        Input: OneCycleLR over 2 epochs of batch size 4 (20 steps) with ``max_steps`` 1000,
        killed after step 5, resumed with batch size 2 (40 steps for the run).
        Expected: the epochs bound the run before ``max_steps``, so the scheduler is refit to
        40 steps and ends on its last step instead of raising past the restored 20.
        Check: the scheduler's horizon and last step, and the final learning rate against an
        uninterrupted run with batch size 2.
        """
        reference = _fit(
            TinyModule("step"), batch_size=2, max_epochs=2, callbacks=[], max_steps=1000
        )
        with self.assertRaises(Preempted):
            _fit(
                TinyModule("step"),
                4,
                max_epochs=2,
                callbacks=[SaveAndDie(self.checkpoint, 0, 4)],
                max_steps=1000,
            )

        trainer = _fit(
            TinyModule("step"),
            2,
            max_epochs=2,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
            max_steps=1000,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual((scheduler.total_steps, scheduler.last_epoch), (40, 40))
        self.assertAlmostEqual(_learning_rate(trainer), _learning_rate(reference))

    def test_one_cycle_refit_bounded_by_max_steps_ends_on_the_last_step(self) -> None:
        """
        Test that OneCycleLR bounded by ``max_steps`` is refit to the steps that remain.

        Input: OneCycleLR over 4 epochs of batch size 4 capped by ``max_steps`` 30 (30
        steps), killed after step 5, resumed with batch size 8 (4 epochs of 5 steps, 20).
        Expected: the epochs now bound the run before ``max_steps``: 18 steps remain (3 of
        epoch 0 and 15 of the later epochs), so the scheduler is refit to 20 steps at step 2
        and ends on its last step.
        Check: the scheduler's horizon and last step.
        """
        with self.assertRaises(Preempted):
            _fit(
                TinyModule("step"),
                4,
                max_epochs=4,
                callbacks=[SaveAndDie(self.checkpoint, 0, 4)],
                max_steps=30,
            )

        trainer = _fit(
            TinyModule("step"),
            8,
            max_epochs=4,
            callbacks=[SchedulerHorizon(allow_layout_change=True)],
            ckpt_path=self.checkpoint,
            max_steps=30,
        )

        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual((scheduler.total_steps, scheduler.last_epoch), (20, 20))

    def test_unknown_remaining_steps_fail_the_resume(self) -> None:
        """
        Test that a converted resume whose remaining steps are unknown fails before training.

        Input: OneCycleLR over a fixed 1000 steps, killed after step 5 of batch size 4 and
        resumed with batch size 8 with neither an epoch nor a step limit.
        Expected: the restored step cannot be checked against the converted loader position,
        so the resume fails instead of keeping the scheduler.
        Check: the error message.
        """
        with self.assertRaises(Preempted):
            _fit(
                TinyModule("fixed"),
                4,
                max_epochs=2,
                callbacks=[SaveAndDie(self.checkpoint, 0, 4)],
            )

        with self.assertRaisesRegex(RuntimeError, "cannot be determined"):
            _fit(
                TinyModule("fixed"),
                8,
                max_epochs=-1,
                callbacks=[SchedulerHorizon(allow_layout_change=True)],
                ckpt_path=self.checkpoint,
            )

    def test_same_layout_keeps_the_restored_scheduler(self) -> None:
        """
        Test that a resume in the same layout keeps the restored scheduler.

        Input: OneCycleLR killed after step 5 and resumed with the same batch size.
        Expected: the callback leaves the restored state alone; the run ends on step 20.
        Check: the scheduler's horizon and last step.
        """
        self._kill("step", batch_size=4, max_epochs=2, epoch=0, batch=4)
        horizon = SchedulerHorizon(allow_layout_change=False)
        trainer = _fit(
            TinyModule("step"), 4, max_epochs=2, callbacks=[horizon], ckpt_path=self.checkpoint
        )
        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual((scheduler.total_steps, scheduler.last_epoch), (20, 20))

    def test_refit_is_refused_by_default(self) -> None:
        """
        Test that a scheduler refit is refused unless a layout change is allowed.

        Input: OneCycleLR killed after step 5 and resumed with batch size 8 by a callback
        that does not allow a layout change.
        Expected: the resume fails before training, naming the option.
        Check: the error message.
        """
        self._kill("step", batch_size=4, max_epochs=2, epoch=0, batch=4)
        with self.assertRaisesRegex(RuntimeError, "allow_resume_layout_change"):
            _fit(
                TinyModule("step"),
                8,
                max_epochs=2,
                callbacks=[SchedulerHorizon()],
                ckpt_path=self.checkpoint,
            )


class TestIterWarmupEpochCosineStateWithoutTotalSteps(unittest.TestCase):
    """Loading an epoch-cosine state saved before ``total_steps`` was part of it."""

    @staticmethod
    def _build(total_steps: int) -> IterWarmupEpochCosineLR:
        optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.1)
        return IterWarmupEpochCosineLR(
            optimizer,
            total_steps=total_steps,
            max_epochs=4,
            warmup_iters=1,
            warmup_start_factor=0.5,
            eta_min_factor=0.01,
        )

    def test_saved_geometry_rebuilds_the_horizon(self) -> None:
        """
        Test that the saved steps per epoch rebuild the horizon of an older state.

        Input: a state of a 40-step, 4-epoch scheduler without ``total_steps``, loaded into a
        scheduler sized for 20 steps.
        Expected: the saved 10 steps per epoch are kept and the horizon becomes 40.
        Check: ``steps_per_epoch`` and ``total_steps`` after loading.
        """
        state = self._build(40).state_dict()
        del state["total_steps"]
        scheduler = self._build(20)
        scheduler.load_state_dict(state)
        self.assertEqual((scheduler.steps_per_epoch, scheduler.total_steps), (10, 40))

    def test_same_geometry_keeps_the_horizon(self) -> None:
        """
        Test that an older state with this scheduler's geometry keeps its horizon.

        Input: a state of a 42-step, 4-epoch scheduler without ``total_steps`` (10 steps per
        epoch), loaded into a scheduler sized for 42 steps.
        Expected: the geometry matches, so the horizon stays 42 rather than 40.
        Check: ``steps_per_epoch`` and ``total_steps`` after loading.
        """
        state = self._build(42).state_dict()
        del state["total_steps"]
        scheduler = self._build(42)
        scheduler.load_state_dict(state)
        self.assertEqual((scheduler.steps_per_epoch, scheduler.total_steps), (10, 42))


if __name__ == "__main__":
    unittest.main()
