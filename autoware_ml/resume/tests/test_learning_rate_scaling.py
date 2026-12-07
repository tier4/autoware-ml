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

"""End to end tests of the learning-rate scaling of a resume with another global batch."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lightning as L
import torch
from lightning.pytorch.loggers import Logger
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler

from autoware_ml.resume.data_loader import (
    ResumableDataLoader,
    ResumableDistributedSampler,
    ResumableTrainLoaderMixin,
)
from autoware_ml.resume.learning_rate_scaling import (
    FACTOR_METRIC,
    BatchSizeLearningRateScaling,
    LearningRateScalingRule,
    TrainingLayout,
)

_LEARNING_RATE = 0.1


class IndexDataset(Dataset):
    """Dataset whose samples are their own indices."""

    def __len__(self) -> int:
        return 32

    def __getitem__(self, index: int) -> int:
        return index


class Preempted(RuntimeError):
    """Stands in for the kill a requeue delivers without any grace period."""


class RecordingSGD(torch.optim.SGD):
    """SGD that records the learning rate every step trains with."""

    def __init__(self, params, lr: float) -> None:
        super().__init__(params, lr=lr)
        self.step_learning_rates: list[float] = []

    def step(self, closure=None):
        self.step_learning_rates.append(float(self.param_groups[0]["lr"]))
        return super().step(closure)


class TinyModule(L.LightningModule):
    """Tiny model with a constant learning rate."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        return self.layer(batch.float().unsqueeze(1)).mean()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return RecordingSGD(self.parameters(), lr=_LEARNING_RATE)


class IndexDataModule(ResumableTrainLoaderMixin, L.LightningDataModule):
    """Index datamodule carrying its loader position through the framework's mixin."""

    def __init__(self, batch_size: int) -> None:
        super().__init__()
        self.batch_size = batch_size

    def train_dataloader(self) -> ResumableDataLoader:
        dataset = IndexDataset()
        sampler = ResumableDistributedSampler(dataset, shuffle=True, seed=5)
        loader = ResumableDataLoader(
            dataset,
            sampler=sampler,
            batch_size=self.batch_size,
            collate_fn=torch.tensor,
            allow_layout_change=True,
        )
        return self._attach_train_loader(loader)


class SaveAndDie(L.Callback):
    """Save a checkpoint after a given batch of the first epoch, then die."""

    def __init__(self, path: Path, batch_idx: int) -> None:
        self.path = path
        self.batch_idx = batch_idx

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if (trainer.current_epoch, batch_idx) == (0, self.batch_idx):
            trainer.save_checkpoint(self.path)
            raise Preempted(f"killed after batch {batch_idx}")


class RecordingLogger(Logger):
    """Logger that keeps every logged metric with its step."""

    def __init__(self) -> None:
        super().__init__()
        self.metrics: list[tuple[dict[str, float], int | None]] = []

    @property
    def name(self) -> str:
        return "recording"

    @property
    def version(self) -> int:
        return 0

    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.metrics.append((dict(metrics), step))


class TestBatchSizeLearningRateScaling(unittest.TestCase):
    """A run resumed with another global batch trains with a scaled learning rate."""

    @classmethod
    def setUpClass(cls) -> None:
        # A plain SGD makes torch wrap SGD.step with the step hooks as well, so the recording
        # subclass, which calls it, runs the hooks nested, as any optimizer subclass may.
        torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=_LEARNING_RATE)

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.directory = Path(temp_dir.name)

    def _fit(
        self,
        batch_size: int,
        rule: str,
        resume_from: Path | None = None,
        die_after: tuple[Path, int] | None = None,
        accumulate_grad_batches: int = 1,
        allow_layout_change: bool = True,
        run_logger: Logger | None = None,
    ) -> tuple[L.Trainer, TinyModule]:
        """Fit two epochs with the scaling callback; kill the run when asked."""
        module = TinyModule()
        callbacks: list[L.Callback] = [
            BatchSizeLearningRateScaling(rule, allow_layout_change=allow_layout_change)
        ]
        if die_after is not None:
            callbacks.append(SaveAndDie(*die_after))
        trainer = L.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=2,
            accumulate_grad_batches=accumulate_grad_batches,
            callbacks=callbacks,
            logger=run_logger if run_logger is not None else False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        try:
            trainer.fit(module, datamodule=IndexDataModule(batch_size), ckpt_path=resume_from)
        except Preempted:
            pass
        return trainer, module

    @staticmethod
    def _step_rates(trainer: L.Trainer) -> list[float]:
        return trainer.optimizers[0].step_learning_rates

    def test_first_launch_keeps_the_learning_rate(self) -> None:
        """
        Test that the first launch of a run keeps the configured learning rate.

        Input: a fresh run with batch size 4.
        Expected: every step trains with the configured learning rate.
        Check: the learning rate of every optimizer step.
        """
        trainer, _ = self._fit(4, "sqrt")
        self.assertEqual(set(self._step_rates(trainer)), {_LEARNING_RATE})

    def test_resume_with_a_larger_batch_scales_every_step(self) -> None:
        """
        Test that a resume with a larger global batch scales every optimizer step.

        Input: launched with batch size 4, resumed with batch size 8 under each rule.
        Expected: the resumed steps train with 0.1 times sqrt(2), 2 or 1, while the param
        group holds the tuned 0.1.
        Check: the number of steps, the learning rate of every step and the param group's
        learning rate after the run.
        """
        expected = {"sqrt": math.sqrt(2.0), "linear": 2.0, "none": 1.0}
        for rule, factor in expected.items():
            with self.subTest(rule=rule):
                checkpoint = self.directory / f"{rule}.ckpt"
                self._fit(4, rule, die_after=(checkpoint, 2))
                trainer, _ = self._fit(8, rule, resume_from=checkpoint)

                rates = self._step_rates(trainer)
                self.assertEqual(len(rates), 4 + 4 - 1)
                for rate in rates:
                    self.assertAlmostEqual(rate, _LEARNING_RATE * factor)
                self.assertEqual(trainer.optimizers[0].param_groups[0]["lr"], _LEARNING_RATE)

    def test_accumulation_keeping_the_global_batch_keeps_the_learning_rate(self) -> None:
        """
        Test that an accumulation keeping the global batch keeps the learning rate.

        Input: launched with batch size 8, resumed with batch size 4 and accumulation 2.
        Expected: the global batch is unchanged, so the learning rate is too.
        Check: the learning rate of every optimizer step.
        """
        checkpoint = self.directory / "killed.ckpt"
        self._fit(8, "linear", die_after=(checkpoint, 1))
        trainer, _ = self._fit(4, "linear", resume_from=checkpoint, accumulate_grad_batches=2)
        self.assertEqual(set(self._step_rates(trainer)), {_LEARNING_RATE})

    def test_relaunches_do_not_compound(self) -> None:
        """
        Test that successive relaunches do not compound their learning-rate factors.

        Input: launched with batch size 4, resumed with batch size 8, killed and resumed
        again with batch size 8.
        Expected: the second relaunch still scales against the first launch's batch size
        (factor 2), not against the previous relaunch (factor 1).
        Check: the learning rate stored in the second checkpoint and the learning rate of
        every step of the last relaunch.
        """
        first = self.directory / "first.ckpt"
        second = self.directory / "second.ckpt"
        self._fit(4, "linear", die_after=(first, 2))
        self._fit(8, "linear", resume_from=first, die_after=(second, 2))

        state = torch.load(second, map_location="cpu", weights_only=False)
        self.assertEqual(state["optimizer_states"][0]["param_groups"][0]["lr"], _LEARNING_RATE)

        trainer, _ = self._fit(8, "linear", resume_from=second)
        self.assertEqual(set(self._step_rates(trainer)), {_LEARNING_RATE * 2.0})

    def test_another_global_batch_is_refused_by_default(self) -> None:
        """
        Test that a resume with another global batch is refused by default.

        Input: launched with batch size 8, resumed with batch size 4 and accumulation 1 by a
        callback that does not allow a layout change.
        Expected: the resume fails before training, naming the option.
        Check: the error message.
        """
        checkpoint = self.directory / "killed.ckpt"
        self._fit(8, "sqrt", die_after=(checkpoint, 1))
        with self.assertRaisesRegex(RuntimeError, "allow_resume_layout_change"):
            self._fit(4, "sqrt", resume_from=checkpoint, allow_layout_change=False)

    def test_relaunch_from_a_resized_checkpoint_checks_its_own_layout(self) -> None:
        """
        Test that a relaunch is checked against the layout of the checkpoint it resumes.

        Input: launched with batch size 4, resumed with batch size 8 with the layout change
        allowed, killed, and resumed again with batch size 8 without allowing it.
        Expected: the second relaunch keeps the checkpoint's layout, so it is accepted, and it
        still scales against the first launch's global batch.
        Check: the stored layouts of the second checkpoint and the learning rate of every
        step of the last relaunch.
        """
        first = self.directory / "first.ckpt"
        second = self.directory / "second.ckpt"
        self._fit(4, "linear", die_after=(first, 2))
        self._fit(8, "linear", resume_from=first, die_after=(second, 2))

        state = torch.load(second, map_location="cpu", weights_only=False)
        (callback_state,) = state["callbacks"].values()
        self.assertEqual(callback_state["reference_global_batch"], 4)
        self.assertEqual(
            TrainingLayout.from_dict(callback_state["layout"]), TrainingLayout(1, 8, 1)
        )

        trainer, _ = self._fit(8, "linear", resume_from=second, allow_layout_change=False)
        self.assertEqual(set(self._step_rates(trainer)), {_LEARNING_RATE * 2.0})

    def test_accumulation_change_is_refused_by_default(self) -> None:
        """
        Test that a change of the gradient accumulation alone is refused by default.

        Input: launched with batch size 4 and accumulation 1, resumed with batch size 4 and
        accumulation 2 by a callback that does not allow a layout change.
        Expected: the dataloader sees no change, the callback compares the stored layout and
        fails the resume before training, naming the option.
        Check: the error message.
        """
        checkpoint = self.directory / "killed.ckpt"
        self._fit(4, "sqrt", die_after=(checkpoint, 1))
        with self.assertRaisesRegex(RuntimeError, "accumulation 1.*allow_resume_layout_change"):
            self._fit(
                4,
                "sqrt",
                resume_from=checkpoint,
                accumulate_grad_batches=2,
                allow_layout_change=False,
            )

    def test_factor_is_logged_at_every_launch(self) -> None:
        """
        Test that the learning-rate factor is logged as a metric at the start of every launch.

        Input: launched with batch size 4 and killed after 3 steps, resumed with batch size 8
        under the linear rule, each with a recording logger.
        Expected: the first launch logs a factor of 1 at step 0, the relaunch a factor of 2 at
        the step it resumes at.
        Check: the logged values and steps of the factor metric.
        """
        checkpoint = self.directory / "killed.ckpt"
        first_logger, second_logger = RecordingLogger(), RecordingLogger()
        self._fit(4, "linear", die_after=(checkpoint, 2), run_logger=first_logger)
        self._fit(8, "linear", resume_from=checkpoint, run_logger=second_logger)

        def factors(run_logger: RecordingLogger) -> list[tuple[float, int | None]]:
            return [
                (metrics[FACTOR_METRIC], step)
                for metrics, step in run_logger.metrics
                if FACTOR_METRIC in metrics
            ]

        self.assertEqual(factors(first_logger), [(1.0, 0)])
        self.assertEqual(factors(second_logger), [(2.0, 3)])

    def test_unknown_batch_size_is_rejected(self) -> None:
        """
        Test that a training loader without a batch size fails instead of keeping the rate.

        Input: a trainer whose training loader batches through a batch sampler, so its
        ``batch_size`` is None.
        Expected: the layout, and with it the global batch, cannot be read.
        Check: the ValueError of ``TrainingLayout.of_trainer``.
        """
        loader = DataLoader(
            IndexDataset(), batch_sampler=BatchSampler(SequentialSampler(range(32)), 4, False)
        )
        trainer = mock.Mock(train_dataloader=loader, world_size=1, accumulate_grad_batches=1)
        with self.assertRaisesRegex(ValueError, "batch size"):
            TrainingLayout.of_trainer(trainer)

    def test_state_without_layout_is_rejected(self) -> None:
        """
        Test that a callback state missing one of its keys fails to load.

        Input: a state with the tuned global batch but without the stored layout.
        Expected: the missing key fails the load instead of a default being guessed.
        Check: the KeyError naming ``layout``.
        """
        callback = BatchSizeLearningRateScaling()
        with self.assertRaisesRegex(KeyError, "layout"):
            callback.load_state_dict({"reference_global_batch": 4})

    def test_rule_factors(self) -> None:
        """
        Test that every rule returns its factor and an unknown rule is rejected.

        Input: a halved global batch (ratio 0.5) and the rule name ``cubic``.
        Expected: sqrt(0.5) for ``sqrt``, 0.5 for ``linear``, 1 for ``none``, and a
        ValueError for the unknown name.
        Check: the factor of every rule and the error.
        """
        self.assertAlmostEqual(LearningRateScalingRule.SQRT.factor(0.5), math.sqrt(0.5))
        self.assertEqual(LearningRateScalingRule.LINEAR.factor(0.5), 0.5)
        self.assertEqual(LearningRateScalingRule.NONE.factor(0.5), 1.0)
        with self.assertRaises(ValueError):
            LearningRateScalingRule("cubic")


if __name__ == "__main__":
    unittest.main()
