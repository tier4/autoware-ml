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

"""Tests for the QAT callback."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
import torch
from torch import nn
from torch.utils.data import DataLoader

from autoware_ml.quantization.checkpoint import read_quantization
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.core.quantizer_state import QuantizerCounts, count_quantizers
from autoware_ml.quantization.qat_callback import QATCallback
from autoware_ml.quantization.rules import QuantRules

_Image = Float32[torch.Tensor, "batch_size 3 height width"]

_QAT_CONFIG = QuantizationConfig.from_dict(
    {
        "enabled": True,
        "mode": "qat",
        "calibration": "max",
        "skip_quantize": ["head"],
        "qat": {"epochs": 1, "lr": 1e-2, "calibrate_samples": 4},
    }
)


class _FakeTrainer:
    """The trainer attributes ``QATCallback`` reads before and during a fit."""

    def __init__(
        self,
        num_devices: int = 1,
        world_size: int = 1,
        precision: str = "32-true",
        ckpt_path: str | None = None,
        current_epoch: int = 0,
    ) -> None:
        self.num_devices = num_devices
        self.world_size = world_size
        self.precision = precision
        self.ckpt_path = ckpt_path
        self.current_epoch = current_epoch


class _ImageModel(L.LightningModule):
    """A Conv+BN backbone and a convolutional head trained to output zeros."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(4, 2, 1))

    def build_quantization_rules(self) -> QuantRules:
        """Declare the convolutions of both submodules.

        Returns:
            The rules.
        """
        return QuantRules(quantize_submodules={"backbone": ("conv",), "head": ("conv",)})

    def forward(self, x: _Image) -> Float32[torch.Tensor, "batch_size 2 height width"]:
        """Run the backbone and the head.

        Args:
            x: The image batch.

        Returns:
            The head's output.
        """
        return self.head(self.backbone(x))

    def training_step(self, batch: _Image, batch_idx: int) -> Float32[torch.Tensor, ""]:
        """Return the mean squared output as the loss.

        Args:
            batch: The image batch.
            batch_idx: Index of the batch in the epoch.

        Returns:
            The loss.
        """
        return self(batch).pow(2).mean()

    def validation_step(self, batch: _Image, batch_idx: int) -> None:
        """Log the mean squared output.

        Args:
            batch: The image batch.
            batch_idx: Index of the batch in the epoch.
        """
        self.log("val/loss", self(batch).pow(2).mean())

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Build SGD over the parameters that still take gradients.

        Returns:
            The optimizer.
        """
        return torch.optim.SGD([p for p in self.parameters() if p.requires_grad], lr=1e-2)


class _ImageDataModule(L.LightningDataModule):
    """Eight random images for training and for validation, in batches of two."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.images = [torch.randn(3, 8, 8, generator=generator) for _ in range(8)]

    def train_dataloader(self) -> DataLoader:
        """Build the training dataloader.

        Returns:
            A dataloader over the eight images.
        """
        return DataLoader(self.images, batch_size=2, num_workers=0)

    def val_dataloader(self) -> DataLoader:
        """Build the validation dataloader.

        Returns:
            A dataloader over the eight images.
        """
        return DataLoader(self.images, batch_size=2, num_workers=0)


class _FirstBatchRecorder(L.Callback):
    """Records the backbone's weight and input ``amax`` as the first training batch starts."""

    def __init__(self) -> None:
        self.weight: Float32[torch.Tensor, "4 3 3 3"] | None = None
        self.amax: Float32[torch.Tensor, ""] | None = None

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: _Image, batch_idx: int
    ) -> None:
        """Copy the two tensors before the first weight update.

        Args:
            trainer: The fitting trainer.
            pl_module: The prepared and calibrated model.
            batch: The training batch.
            batch_idx: Index of the batch in the epoch.
        """
        if self.weight is None:
            self.weight = pl_module.backbone[0].weight.detach().clone()
            self.amax = pl_module.backbone[0].input_quantizer._amax.detach().clone()


class TestQATCallbackBoundaries(unittest.TestCase):
    """``QATCallback`` refuses the configurations and trainers it does not support."""

    def test_a_ptq_section_is_refused(self) -> None:
        """Test that the callback needs a QAT section.

        Input: an enabled PTQ section.
        Expected: ``ValueError`` naming the mode.
        Check: the error message.
        """
        ptq_config = QuantizationConfig.from_dict(
            {"enabled": True, "mode": "ptq", "ptq": {"calibrate_samples": 4}}
        )
        with self.assertRaisesRegex(ValueError, "mode='qat'"):
            QATCallback(ptq_config)

    def test_another_stage_than_fit_leaves_the_model_alone(self) -> None:
        """Test that ``setup`` does nothing outside ``fit``.

        Input: ``setup`` for the ``validate`` stage on a floating-point model.
        Expected: the model gets no quantizers.
        Check: the quantizer counts.
        """
        model = _ImageModel()
        QATCallback(_QAT_CONFIG).setup(_FakeTrainer(), model, stage="validate")
        self.assertEqual(count_quantizers(model).total, 0)

    def test_more_than_one_device_is_refused(self) -> None:
        """Test that a multi-device trainer is refused.

        Input: a trainer with two devices.
        Expected: ``RuntimeError`` naming single-device training.
        Check: the error message.
        """
        with self.assertRaisesRegex(RuntimeError, "single-device"):
            QATCallback(_QAT_CONFIG).setup(_FakeTrainer(num_devices=2), _ImageModel(), stage="fit")

    def test_mixed_precision_is_refused(self) -> None:
        """Test that a trainer below full precision is refused.

        Input: a trainer at ``16-mixed``.
        Expected: ``RuntimeError`` naming ``32-true``.
        Check: the error message.
        """
        trainer = _FakeTrainer(precision="16-mixed")
        with self.assertRaisesRegex(RuntimeError, "32-true"):
            QATCallback(_QAT_CONFIG).setup(trainer, _ImageModel(), stage="fit")

    def test_a_resumed_run_is_refused(self) -> None:
        """Test that resuming from a checkpoint is refused.

        Input: a trainer with a ``ckpt_path``.
        Expected: ``RuntimeError`` naming resume.
        Check: the error message.
        """
        trainer = _FakeTrainer(ckpt_path="last.ckpt")
        with self.assertRaisesRegex(RuntimeError, "resume"):
            QATCallback(_QAT_CONFIG).setup(trainer, _ImageModel(), stage="fit")

    def test_a_quantized_tree_is_refused(self) -> None:
        """Test that a model that already has quantizers is refused.

        Input: a model one callback prepared, given to a second callback.
        Expected: ``RuntimeError`` naming the quantized tree.
        Check: the error message.
        """
        model = _ImageModel()
        QATCallback(_QAT_CONFIG).setup(_FakeTrainer(), model, stage="fit")
        with self.assertRaisesRegex(RuntimeError, "already quantized"):
            QATCallback(_QAT_CONFIG).setup(_FakeTrainer(), model, stage="fit")

    def test_calibration_needs_the_prepared_tree(self) -> None:
        """Test that the epoch hook refuses to run before ``setup("fit")``.

        Input: ``on_train_epoch_start`` on a fresh callback.
        Expected: ``RuntimeError`` naming ``setup``.
        Check: the error message.
        """
        with self.assertRaisesRegex(RuntimeError, "setup"):
            QATCallback(_QAT_CONFIG).on_train_epoch_start(_FakeTrainer(), _ImageModel())


class TestQATCallbackSetup(unittest.TestCase):
    """``setup("fit")`` quantizes the tree and freezes its unquantized layers."""

    def test_the_skipped_modules_are_frozen_and_the_model_trains(self) -> None:
        """Test that the ``skip_quantize`` subtree stops taking gradients.

        Input: a config that skips the head, with ``freeze_unquantized`` at its default.
        Expected: quantizers in the tree, the model in training mode, the head's parameters
            frozen and the backbone's trainable.
        Check: the quantizer count, ``training`` and ``requires_grad`` of both submodules.
        """
        model = _ImageModel()
        QATCallback(_QAT_CONFIG).setup(_FakeTrainer(), model, stage="fit")
        self.assertEqual(count_quantizers(model).total, 3)
        self.assertTrue(model.training)
        self.assertFalse(any(p.requires_grad for p in model.head.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))

    def test_freeze_unquantized_off_keeps_the_skipped_modules_trainable(self) -> None:
        """Test that ``freeze_unquantized: false`` leaves the skipped subtree trainable.

        Input: the config with ``qat.freeze_unquantized`` set to false.
        Expected: the head's parameters still take gradients.
        Check: ``requires_grad`` of the head's parameters.
        """
        raw = _QAT_CONFIG.to_dict()
        raw["qat"]["freeze_unquantized"] = False
        model = _ImageModel()
        QATCallback(QuantizationConfig.from_dict(raw)).setup(_FakeTrainer(), model, stage="fit")
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))


class TestQATCallbackFit(unittest.TestCase):
    """A fit with the callback calibrates first, trains the quantized layers and saves them."""

    def test_a_fit_calibrates_trains_and_saves_a_described_checkpoint(self) -> None:
        """Test that one epoch of QAT calibrates, trains only the quantized layers and saves them.

        Input: a floating-point model, a config that skips the head and calibrates on four
            samples, and a trainer of one epoch with a checkpoint callback.
        Expected: the backbone is calibrated before the first batch and its ``amax`` stays
            fixed; its weight trains and the head's does not; the head's quantizer is
            disabled; ``last.ckpt`` embeds the config and holds the ``amax`` buffers.
        Check: the quantizer counts, the weights and ``amax`` before and after training, and
            the checkpoint.
        """
        torch.manual_seed(0)
        model = _ImageModel()
        head_before = copy.deepcopy(model.head[0].weight.detach())
        recorder = _FirstBatchRecorder()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = L.Trainer(
                accelerator="cpu",
                devices=1,
                precision="32-true",
                max_epochs=1,
                num_sanity_val_steps=0,
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                callbacks=[
                    ModelCheckpoint(dirpath=tmp, save_last=True),
                    QATCallback(_QAT_CONFIG),
                    recorder,
                ],
            )
            trainer.fit(model, datamodule=_ImageDataModule())
            checkpoint = torch.load(Path(tmp) / "last.ckpt", weights_only=False)

        self.assertEqual(
            count_quantizers(model), QuantizerCounts(enabled=2, disabled=1, calibrated=2)
        )
        torch.testing.assert_close(model.head[0].weight.detach(), head_before)
        backbone = model.backbone[0]
        self.assertFalse(torch.equal(backbone.weight.detach(), recorder.weight))
        self.assertTrue(torch.equal(backbone.input_quantizer._amax, recorder.amax))
        self.assertEqual(read_quantization(checkpoint).config, _QAT_CONFIG)
        self.assertTrue(
            torch.equal(checkpoint["state_dict"]["backbone.0.input_quantizer._amax"], recorder.amax)
        )
