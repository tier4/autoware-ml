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

"""Unit tests for the exponential moving average of the model weights."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from jaxtyping import Float
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import EMAWeightAveraging, ModelCheckpoint, WeightAveraging
from lightning.pytorch.strategies import FSDPStrategy
from lightning.pytorch.utilities.exceptions import MisconfigurationException
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from autoware_ml.callbacks.ema import ExponentialMovingAverage
from autoware_ml.resume.periodic_checkpoint import PeriodicCheckpoint


class _Regression(LightningModule):
    """One weight fitted to y = x by SGD, recording the weight of every step it runs."""

    def __init__(self, checkpoint_in_validation: str | None = None) -> None:
        """Start the weight at 0, with a batch norm for its buffers.

        A non-persistent buffer holding +inf stands for values derived from the
        configuration, such as masked anchors.

        Args:
            checkpoint_in_validation: Path of a checkpoint to save in the first validation
                step, as an interrupt during validation does.
        """
        super().__init__()
        self.layer = nn.Linear(1, 1, bias=False)
        self.norm = nn.BatchNorm1d(1)
        self.register_buffer("derived", torch.tensor([0.5, math.inf]), persistent=False)
        nn.init.zeros_(self.layer.weight)
        self.checkpoint_in_validation = checkpoint_in_validation
        self.train_weights: list[float] = []
        self.val_weights: list[float] = []
        self.val_means: list[float] = []
        self.val_derived: list[Float[torch.Tensor, "2"]] = []

    def training_step(
        self, batch: list[Float[torch.Tensor, "batch 1"]], batch_idx: int
    ) -> Float[torch.Tensor, ""]:
        """Compute the squared error of the prediction and set the batch norm mean to the step.

        The running mean of step ``n``, counted from 1, is ``n``, so its average shows whether
        the floating-point buffers are averaged.

        Args:
            batch: Inputs and targets.
            batch_idx: Index of the batch.

        Returns:
            The mean squared error.
        """
        del batch_idx
        with torch.no_grad():
            self.norm.running_mean.fill_(len(self.train_weights) + 1)
        x, y = batch
        return ((self.layer(x) - y) ** 2).mean()

    def on_train_batch_end(self, outputs: object, batch: object, batch_idx: int) -> None:
        """Record the weight after the optimizer step.

        Args:
            outputs: Outputs of the training step.
            batch: The batch.
            batch_idx: Index of the batch.
        """
        del outputs, batch, batch_idx
        self.train_weights.append(self.layer.weight.item())

    def validation_step(self, batch: list[Float[torch.Tensor, "batch 1"]], batch_idx: int) -> None:
        """Record the weight and the buffers validation runs with.

        Args:
            batch: Inputs and targets.
            batch_idx: Index of the batch.
        """
        del batch, batch_idx
        self.val_weights.append(self.layer.weight.item())
        self.val_means.append(self.norm.running_mean.item())
        self.val_derived.append(self.derived.clone())
        if self.checkpoint_in_validation is not None and len(self.val_weights) == 1:
            self.trainer.save_checkpoint(self.checkpoint_in_validation)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Build plain SGD, so every step is w <- w - 0.2 * (w - 1).

        Returns:
            The optimizer.
        """
        return torch.optim.SGD(self.parameters(), lr=0.1)


class _StopInValidation(Callback):
    """Raise in the first validation batch, where the model holds the average."""

    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Raise an error.

        Args:
            trainer: The trainer.
            pl_module: The model.
            batch: The batch.
            batch_idx: Index of the batch.
            dataloader_idx: Index of the dataloader.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("validation stopped")


class TestExponentialMovingAverage(unittest.TestCase):
    """The decay, the updates of the average and the weights validation runs with."""

    @staticmethod
    def _loader() -> DataLoader:
        """Build four batches of the single sample x = y = 1.

        Returns:
            The loader.
        """
        ones = torch.ones(4, 1)
        return DataLoader(TensorDataset(ones, ones), batch_size=1)

    @classmethod
    def _fit(
        cls,
        module: LightningModule,
        callbacks: list[Callback],
        ckpt_path: str | None = None,
        limit_val_batches: int = 1,
        enable_checkpointing: bool = False,
        default_root_dir: str | None = None,
        precision: str = "32-true",
    ) -> Trainer:
        """Fit 4 steps on the four batches of ``_loader``, validating after the second.

        Args:
            module: The model.
            callbacks: Callbacks of the trainer.
            ckpt_path: Checkpoint to resume from.
            limit_val_batches: Batches of a validation, 0 to run none.
            enable_checkpointing: Whether the callbacks hold a ``ModelCheckpoint``.
            default_root_dir: Output directory of the trainer.
            precision: Precision of the trainer.

        Returns:
            The trainer after the fit.
        """
        trainer = Trainer(
            accelerator="cpu",
            callbacks=callbacks,
            max_steps=4,
            val_check_interval=2,
            limit_val_batches=limit_val_batches,
            num_sanity_val_steps=0,
            precision=precision,
            logger=False,
            enable_checkpointing=enable_checkpointing,
            default_root_dir=default_root_dir,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(module, cls._loader(), cls._loader(), ckpt_path=ckpt_path)
        return trainer

    @staticmethod
    def _average_after_each_update(callback: WeightAveraging, num_updates: int) -> torch.Tensor:
        """Average a random sequence of weights and batch norm means with a callback.

        Args:
            callback: The callback that averages.
            num_updates: Number of updates.

        Returns:
            The averaged weight and running mean after each update, of shape (num_updates, 2),
            in float64. The sequence is the same in every call.
        """
        module = _Regression().double()
        callback.setup(MagicMock(), module, "fit")
        average = callback._average_model.module
        generator = torch.Generator().manual_seed(0)
        averages = []
        for weight, mean in torch.randn(
            num_updates, 2, dtype=torch.float64, generator=generator
        ).tolist():
            with torch.no_grad():
                module.layer.weight.fill_(weight)
                module.norm.running_mean.fill_(mean)
            callback._average_model.update_parameters(module)
            averages.append([average.layer.weight.item(), average.norm.running_mean.item()])
        return torch.tensor(averages, dtype=torch.float64)

    def test_without_warmup_every_update_is_the_one_of_lightning(self) -> None:
        """Test that without a warmup every update equals the one of Lightning.

        Input: 50 random weights and batch norm means, averaged with ``decay=0.9`` by this
        callback with ``warmup_steps=0`` and by ``EMAWeightAveraging``.
        Expected: the same averages after every update, up to float64 rounding.
        Check: the averaged weight and running mean after each update.
        """
        averages = self._average_after_each_update(
            ExponentialMovingAverage(decay=0.9, warmup_steps=0), 50
        )
        lightning = self._average_after_each_update(EMAWeightAveraging(decay=0.9), 50)

        torch.testing.assert_close(averages, lightning, rtol=0.0, atol=1e-12)

    def test_long_after_the_warmup_the_average_is_the_one_of_lightning(self) -> None:
        """Test that the average converges to the one of Lightning after the warmup.

        Input: 2000 random weights and batch norm means, averaged with ``decay=0.9`` by this
        callback with ``warmup_steps=100`` and by ``EMAWeightAveraging``. 2000 updates are 20
        warmups, and 200 times the 10 updates the average remembers.
        Expected: averages that differ during the warmup and agree at the end, where the decay
        is within 0.9 * exp(-19) = 5e-9 of 0.9 over the last 100 updates.
        Check: the largest difference over the first 100 updates and over the last 100.
        """
        averages = self._average_after_each_update(
            ExponentialMovingAverage(decay=0.9, warmup_steps=100), 2000
        )
        lightning = self._average_after_each_update(EMAWeightAveraging(decay=0.9), 2000)

        self.assertGreater((averages[:100] - lightning[:100]).abs().max().item(), 1.0)
        torch.testing.assert_close(averages[-100:], lightning[-100:], rtol=0.0, atol=1e-6)

    def test_decay_rises_from_zero_towards_its_limit(self) -> None:
        """Test that the decay rises from zero towards its limit.

        Input: the default decay 0.9999 and warmup of 2000 updates.
        Expected: 0.9999 * (1 - exp(-n / 2000)) at update n, as in RT-DETR: about 5e-4 at the
        first update, 0.632 * 0.9999 after one warmup, and 0.9999 in the limit.
        Check: the decay at updates 1, 2000 and 10^6.
        """
        ema = ExponentialMovingAverage()

        self.assertAlmostEqual(ema.decay_at(1), 0.9999 * (1 - math.exp(-1 / 2000)))
        self.assertAlmostEqual(ema.decay_at(2000), 0.9999 * (1 - math.exp(-1)))
        self.assertAlmostEqual(ema.decay_at(10**6), 0.9999)

    def test_updates_reproduce_the_model_ema_of_rt_detr(self) -> None:
        """Test that the updates reproduce the averages of the ModelEMA of RT-DETR.

        Input: a weight set to 1, 2, 4 and 8 before four updates, with ``decay=0.5`` and
        ``warmup_steps=1``; the batch count of the batch norm set to 3, 5, 7 and 9; the bias of
        the batch norm held at 0.1.
        Expected: the averaged weights that ``ModelEMA`` of lyuwenyu/RT-DETR@df2a96c gives for
        a model initialized with the weight 1, whose first update then also gives 1; each
        batch count is copied, as an integer cannot be averaged; the constant bias stays 0.1.
        Check: the averaged weight, batch count and bias after each update.
        """
        module = _Regression()
        with torch.no_grad():
            module.norm.bias.fill_(0.1)
        ema = ExponentialMovingAverage(decay=0.5, warmup_steps=1)
        ema.setup(MagicMock(), module, "fit")
        average = ema._average_model.module

        for weight, count, official in (
            (1.0, 3, 1.0),
            (2.0, 5, 1.5676677227020264),
            (4.0, 7, 2.8443832397460938),
            (8.0, 9, 5.4694061279296875),
        ):
            with self.subTest(weight=weight):
                with torch.no_grad():
                    module.layer.weight.fill_(weight)
                    module.norm.num_batches_tracked.fill_(count)

                ema._average_model.update_parameters(module)

                self.assertAlmostEqual(average.layer.weight.item(), official, places=6)
                self.assertEqual(average.norm.num_batches_tracked.item(), count)
                self.assertAlmostEqual(average.norm.bias.item(), 0.1, places=6)

    def test_resuming_continues_the_average(self) -> None:
        """Test that resuming from a checkpoint continues the average where it stopped.

        Input: 4 SGD steps of the regression with ``decay=0.5`` and ``warmup_steps=1`` that
        save a checkpoint after step 2, with ``ModelCheckpoint`` and with ``PeriodicCheckpoint``
        listed after this callback; then a second run resumed from that checkpoint up to step 4.
        Expected: the resumed run ends with the average of the uninterrupted one, its update
        count restored from the checkpoint, and the infinite buffer entry is still infinite.
        Check: the final averaged weight, the update count and the buffer of both runs.
        """
        savers = {
            "ModelCheckpoint": lambda directory: ModelCheckpoint(
                dirpath=directory, filename="{step}", every_n_train_steps=2, save_top_k=-1
            ),
            "PeriodicCheckpoint": lambda directory: PeriodicCheckpoint(
                dirpath=directory,
                saves_per_epoch=2,
                keep_last=2,
                save_on_train_epoch_end=False,
                filename="step={step}.ckpt",
            ),
        }
        for name, saver in savers.items():
            with self.subTest(saver=name), tempfile.TemporaryDirectory() as directory:
                results = []
                for resume_from in (None, f"{directory}/step=2.ckpt"):
                    ema = ExponentialMovingAverage(decay=0.5, warmup_steps=1)
                    self._fit(
                        _Regression(),
                        [ema, saver(directory)],
                        limit_val_batches=0,
                        enable_checkpointing=True,
                        default_root_dir=directory,
                        ckpt_path=resume_from,
                    )
                    results.append(
                        (
                            ema._average_model.module.layer.weight.item(),
                            int(ema._average_model.n_averaged),
                            ema._average_model.module.derived.clone(),
                        )
                    )

                uninterrupted, resumed = results
                self.assertEqual(resumed[0], uninterrupted[0])
                self.assertEqual((uninterrupted[1], resumed[1]), (4, 4))
                for _, _, derived in results:
                    torch.testing.assert_close(derived, torch.tensor([0.5, math.inf]))

    def test_validation_runs_with_the_average_and_training_with_the_model(self) -> None:
        """Test that validation runs with the average and training with the model.

        Input: 4 SGD steps of the regression with ``decay=0.5`` and ``warmup_steps=1``, whose
        batch norm running mean is set to 1, 2, 3 and 4 in the steps, and a validation after
        the second step.
        Expected: validation sees the average of the first two weights, d2 * w1 + (1 - d2) *
        w2, and of the first two running means, d2 * 1 + (1 - d2) * 2, while training continues
        from w2, so every step stays w <- w - 0.2 * (w - 1).
        Check: the weight and running mean recorded in validation, the weights in training.
        """
        module = _Regression()

        self._fit(module, [ExponentialMovingAverage(decay=0.5, warmup_steps=1)])

        weights = [0.0]
        for _ in range(4):
            weights.append(weights[-1] - 0.2 * (weights[-1] - 1))
        decay = 0.5 * (1 - math.exp(-2))
        for recorded, expected in zip(module.train_weights, weights[1:], strict=True):
            self.assertAlmostEqual(recorded, expected, places=6)
        self.assertAlmostEqual(
            module.val_weights[0], decay * weights[1] + (1 - decay) * weights[2], places=6
        )
        self.assertAlmostEqual(module.val_means[0], decay * 1 + (1 - decay) * 2, places=6)

    def test_infinite_buffer_values_stay_infinite(self) -> None:
        """Test that averaging a buffer with infinite values gives no NaN.

        Input: 4 SGD steps of the regression, whose non-persistent buffer holds 0.5 and +inf,
        with an added persistent buffer of 1, +inf and -inf, ``decay=0.5`` and
        ``warmup_steps=1``, and a validation after the second step.
        Expected: validation and the model after training, which both take the buffers of the
        average, see the same values.
        Check: the buffer recorded in validation and both buffers after training.
        """
        module = _Regression()
        saved = torch.tensor([1.0, math.inf, -math.inf])
        module.register_buffer("saved", saved.clone())

        self._fit(module, [ExponentialMovingAverage(decay=0.5, warmup_steps=1)])

        derived = torch.tensor([0.5, math.inf])
        torch.testing.assert_close(module.val_derived[0], derived)
        torch.testing.assert_close(module.derived, derived)
        torch.testing.assert_close(module.saved, saved)

    def test_checkpoint_saved_in_validation_keeps_the_average_as_state_dict(self) -> None:
        """Test that a checkpoint saved during validation is laid out as any other.

        Input: the validation test with a checkpoint saved in the validation step, where the
        model holds the average, as an interrupt during validation saves it.
        Expected: ``state_dict`` holds the average seen by validation and
        ``current_model_state`` the model weight after step 2, 0.36.
        Check: the weight in both entries of the checkpoint.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "validation.ckpt")
            module = _Regression(checkpoint_in_validation=path)

            self._fit(module, [ExponentialMovingAverage(decay=0.5, warmup_steps=1)])

            checkpoint = torch.load(path, weights_only=False)
        self.assertEqual(checkpoint["state_dict"]["layer.weight"].item(), module.val_weights[0])
        self.assertAlmostEqual(
            checkpoint["current_model_state"]["layer.weight"].item(), 0.36, places=6
        )

    def test_a_callback_that_has_fitted_before_starts_over(self) -> None:
        """Test that a second fit with the same callback ignores the state of the first.

        Input: a fit that raises in the validation after step 2, where the model holds the
        average; then a fit of a new model with the same callback, which saves a checkpoint
        after step 2, and the same fit with a new callback.
        Expected: both second fits make 4 updates and give the same average, and the
        checkpoints hold the same average and model weights.
        Check: the update count, the weight after training and the weights of the checkpoints.
        """
        reused = ExponentialMovingAverage(decay=0.5, warmup_steps=1)
        with self.assertRaisesRegex(RuntimeError, "validation stopped"):
            self._fit(_Regression(), [reused, _StopInValidation()])

        results = []
        for ema in (reused, ExponentialMovingAverage(decay=0.5, warmup_steps=1)):
            with tempfile.TemporaryDirectory() as directory:
                saver = ModelCheckpoint(
                    dirpath=directory, filename="{step}", every_n_train_steps=2, save_top_k=-1
                )
                module = _Regression()
                self._fit(module, [ema, saver], enable_checkpointing=True)
                checkpoint = torch.load(f"{directory}/step=2.ckpt", weights_only=False)
            results.append(
                (
                    int(ema._average_model.n_averaged),
                    module.layer.weight.item(),
                    checkpoint["state_dict"]["layer.weight"].item(),
                    checkpoint["current_model_state"]["layer.weight"].item(),
                )
            )

        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0], 4)

    def test_rejects_a_periodic_checkpoint_listed_before_it(self) -> None:
        """Test that a PeriodicCheckpoint listed first is refused.

        Input: a fit with ``PeriodicCheckpoint`` before this callback, which would save the
        average before the update of its step.
        Expected: the fit is refused at setup.
        Check: a ValueError naming PeriodicCheckpoint.
        """
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "PeriodicCheckpoint before"),
        ):
            self._fit(
                _Regression(), [PeriodicCheckpoint(dirpath=directory), ExponentialMovingAverage()]
            )

    def test_rejects_a_model_that_is_not_float32(self) -> None:
        """Test that a model in another dtype than float32 is refused.

        Input: a fit in ``64-true`` precision, which converts the model after ``setup``.
        Expected: the fit is refused at start, before the first update fails on the dtypes.
        Check: a MisconfigurationException naming the precisions to use.
        """
        with self.assertRaisesRegex(
            MisconfigurationException, "32-true, or bf16-mixed or 16-mixed"
        ):
            self._fit(_Regression(), [ExponentialMovingAverage()], precision="64-true")

    def test_rejects_a_sharded_strategy(self) -> None:
        """Test that a sharded strategy is refused.

        Input: a trainer whose strategy is an ``FSDPStrategy``.
        Expected: refused at fit start, since the average is a full copy of the model.
        Check: a MisconfigurationException naming the strategy.
        """
        trainer = MagicMock(strategy=MagicMock(spec=FSDPStrategy))

        with self.assertRaisesRegex(MisconfigurationException, "shards"):
            ExponentialMovingAverage().on_fit_start(trainer, _Regression())

    def test_rejects_a_decay_outside_0_and_1_and_a_negative_warmup(self) -> None:
        """Test that a decay outside (0, 1) and a negative warmup are refused.

        Input: ``decay=1.0``, ``decay=0.0``, ``decay=-0.1`` and ``warmup_steps=-1``.
        Expected: each is refused at construction.
        Check: a ValueError is raised for each.
        """
        for decay, warmup_steps in ((1.0, 2000), (0.0, 2000), (-0.1, 2000), (0.9999, -1)):
            with (
                self.subTest(decay=decay, warmup_steps=warmup_steps),
                self.assertRaises(ValueError),
            ):
                ExponentialMovingAverage(decay=decay, warmup_steps=warmup_steps)
