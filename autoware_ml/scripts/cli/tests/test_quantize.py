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

"""Tests for the quantize entrypoint."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightning as L
import torch
from jaxtyping import Float32
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from autoware_ml.quantization.checkpoint import read_quantization
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.core.quantizer_state import QuantizerCounts, count_quantizers
from autoware_ml.quantization.rules import QuantRules
from autoware_ml.scripts.cli import quantize
from autoware_ml.scripts.cli.quantize import (
    PTQ_CHECKPOINT_NAME,
    apply_qat_trainer_overrides,
    build_calibration_dataloader,
    parse_quantization_config,
    run_ptq,
    run_qat,
)

_Image = Float32[torch.Tensor, "batch_size 3 height width"]


class _ImageModel(L.LightningModule):
    """A Conv+BN backbone and a convolutional head taking image batches."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(4, 2, 1))
        self.seen_batch_sizes: list[int] = []

    def build_quantization_rules(self) -> QuantRules:
        """Declare the convolutions of both submodules.

        Returns:
            The rules.
        """
        return QuantRules(quantize_submodules={"backbone": ("conv",), "head": ("conv",)})

    def transfer_batch_to_device(
        self, batch: _Image, device: torch.device, dataloader_idx: int
    ) -> _Image:
        """Move the batch to the device.

        Args:
            batch: The image batch.
            device: Target device.
            dataloader_idx: Lightning dataloader index.

        Returns:
            The batch on the device.
        """
        return batch.to(device)

    def on_after_batch_transfer(self, batch: _Image, dataloader_idx: int) -> _Image:
        """Record the batch size; this model has no preprocessing.

        Args:
            batch: The image batch on the device.
            dataloader_idx: Lightning dataloader index.

        Returns:
            The batch unchanged.
        """
        self.seen_batch_sizes.append(batch.shape[0])
        return batch

    def forward(self, x: _Image) -> Float32[torch.Tensor, "batch_size 2 height width"]:
        """Run the backbone and the head.

        Args:
            x: The image batch.

        Returns:
            The head's output.
        """
        return self.head(self.backbone(x))


class _ImageDataModule:
    """A data module whose validation split is ten images, the last one a hundred times larger."""

    def __init__(self) -> None:
        self.setup_stages: list[str] = []
        generator = torch.Generator().manual_seed(0)
        self.images = [torch.randn(3, 8, 8, generator=generator) for _ in range(9)]
        self.images.append(100.0 * torch.ones(3, 8, 8))

    def prepare_data(self) -> None:
        """Do nothing; the images are in memory."""

    def setup(self, stage: str) -> None:
        """Record the requested Lightning stage.

        Args:
            stage: The stage the split is set up for.
        """
        self.setup_stages.append(stage)

    def val_dataloader(self) -> DataLoader:
        """Build the validation dataloader the experiment would use.

        Returns:
            A dataloader over the ten images with a batch size of five.
        """
        return DataLoader(self.images, batch_size=5, num_workers=0)


class _TrainableImageModel(_ImageModel):
    """The image model with the steps and the optimizer a fit needs."""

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


class _ImageLightningDataModule(L.LightningDataModule):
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


class _ModelBuilt(Exception):
    """Raised by the stand-in model builder to stop ``run_quantize`` where the model is built."""


class _HydraJob:
    """The ``job`` node of Hydra's runtime config: the name of the composed config."""

    def __init__(self, config_name: str) -> None:
        self.config_name = config_name


class _HydraRuntimeConfig:
    """Hydra's runtime config, as ``HydraConfig.get()`` returns it."""

    def __init__(self, config_name: str) -> None:
        self.job = _HydraJob(config_name)


def _qat_experiment_config() -> DictConfig:
    """Build a config shaped like an experiment config with a QAT section.

    Returns:
        A config whose ``model.optimizer`` interpolates the top-level node and that registers
        the dynamic validation callback, as the task configs do.
    """
    return OmegaConf.create(
        {
            "quantization": {
                "enabled": True,
                "mode": "qat",
                "dry_run": True,
                "qat": {"epochs": 2, "lr": 1.0e-5, "val_check_interval": 0.5},
            },
            "optimizer": {"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 1.0e-3},
            "model": {
                "_target_": "unused.Model",
                "optimizer": "${optimizer}",
                "scheduler": None,
                "scheduler_config": None,
            },
            "trainer": {"max_epochs": 30, "devices": 4, "precision": "16-mixed"},
            "callbacks": {"dynamic_validation": {"_target_": "unused.DynamicValidation"}},
        }
    )


class TestParseQuantizationConfig(unittest.TestCase):
    """The quantize command needs an enabled ``quantization`` section."""

    def test_an_enabled_ptq_section_is_parsed(self) -> None:
        """Test that an enabled PTQ section is returned as the typed config.

        Input: a config with an enabled section and a ``ptq`` block of 8 samples.
        Expected: the typed config with that block.
        Check: ``enabled`` and ``ptq.calibrate_samples``.
        """
        cfg = OmegaConf.create({"quantization": {"enabled": True, "ptq": {"calibrate_samples": 8}}})
        config = parse_quantization_config(cfg)
        self.assertTrue(config.enabled)
        self.assertEqual(config.ptq.calibrate_samples, 8)

    def test_a_config_without_the_section_is_refused(self) -> None:
        """Test that a config without a ``quantization`` section is refused.

        Input: a config with only a ``model`` node.
        Expected: ``ValueError`` naming the section.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "'quantization' section"):
            parse_quantization_config(OmegaConf.create({"model": {}}))

    def test_a_disabled_section_is_refused(self) -> None:
        """Test that a disabled section is refused.

        Input: a config whose section has ``enabled: false``.
        Expected: ``ValueError`` naming ``quantization.enabled``.
        Check: the error message.
        """
        cfg = OmegaConf.create({"quantization": {"enabled": False}})
        with self.assertRaisesRegex(ValueError, "quantization.enabled must be true"):
            parse_quantization_config(cfg)

    def test_an_enabled_qat_section_is_parsed(self) -> None:
        """Test that an enabled QAT section is returned as the typed config.

        Input: an enabled section with ``mode: qat`` and a ``qat`` block of one epoch.
        Expected: the typed config with that block.
        Check: ``qat.epochs`` and ``qat.lr``.
        """
        cfg = OmegaConf.create(
            {"quantization": {"enabled": True, "mode": "qat", "qat": {"epochs": 1, "lr": 1e-5}}}
        )
        config = parse_quantization_config(cfg)
        self.assertEqual(config.qat.epochs, 1)
        self.assertEqual(config.qat.lr, 1e-5)


class TestApplyQatTrainerOverrides(unittest.TestCase):
    """The QAT section replaces the training schedule of the experiment config."""

    def setUp(self) -> None:
        """Build the experiment config and its parsed QAT section."""
        self.cfg = _qat_experiment_config()
        self.quantization_config = parse_quantization_config(self.cfg)

    def test_the_trainer_runs_the_qat_epochs_on_one_device_in_fp32(self) -> None:
        """Test that the trainer node takes the QAT run's settings.

        Input: a training config of 30 epochs on 4 devices at ``16-mixed``, and a QAT block
            of 2 epochs validating every half epoch.
        Expected: 2 epochs, 1 device, ``32-true``, no sanity validation, validation every
            half epoch of every epoch, and no dynamic validation callback.
        Check: the six trainer keys and the callback node.
        """
        apply_qat_trainer_overrides(self.cfg, self.quantization_config)
        self.assertEqual(self.cfg.trainer.max_epochs, 2)
        self.assertEqual(self.cfg.trainer.devices, 1)
        self.assertEqual(self.cfg.trainer.precision, "32-true")
        self.assertEqual(self.cfg.trainer.num_sanity_val_steps, 0)
        self.assertEqual(self.cfg.trainer.check_val_every_n_epoch, 1)
        self.assertEqual(self.cfg.trainer.val_check_interval, 0.5)
        self.assertIsNone(self.cfg.callbacks.dynamic_validation)

    def test_the_optimizer_keeps_its_target_and_takes_the_qat_lr(self) -> None:
        """Test that only the model's optimizer node takes the QAT learning rate.

        Input: ``model.optimizer`` interpolating a top-level AdamW node at lr 1e-3.
        Expected: ``model.optimizer`` is AdamW at 1e-5, the top-level node is unchanged, and
            the model gets a per-step ``OneCycleLR`` peaking at 1e-5.
        Check: the optimizer target and lr, the top-level lr, and the scheduler nodes.
        """
        apply_qat_trainer_overrides(self.cfg, self.quantization_config)
        self.assertEqual(self.cfg.model.optimizer._target_, "torch.optim.AdamW")
        self.assertEqual(self.cfg.model.optimizer.lr, 1.0e-5)
        self.assertEqual(self.cfg.optimizer.lr, 1.0e-3)
        self.assertEqual(self.cfg.model.scheduler._target_, "torch.optim.lr_scheduler.OneCycleLR")
        self.assertEqual(self.cfg.model.scheduler.max_lr, 1.0e-5)
        self.assertEqual(self.cfg.model.scheduler_config.interval, "step")

    def test_a_missing_qat_block_is_refused(self) -> None:
        """Test that the overrides need the ``qat`` block.

        Input: an enabled PTQ section.
        Expected: ``ValueError`` naming the block.
        Check: the error message.
        """
        config = QuantizationConfig.from_dict({"enabled": True})
        with self.assertRaisesRegex(ValueError, "quantization.qat block"):
            apply_qat_trainer_overrides(self.cfg, config)


class TestRunQuantize(unittest.TestCase):
    """``run_quantize`` applies the QAT schedule before it builds anything from the config."""

    def test_the_model_is_built_from_the_qat_schedule(self) -> None:
        """Test that the model builder sees the QAT optimizer and scheduler.

        Input: a QAT experiment config, and a stand-in ``build_model`` that records the
            resolved ``model`` node and stops the run.
        Expected: the recorded node has the QAT lr on the AdamW target and a scheduler.
        Check: the optimizer lr and target, and the two scheduler nodes.
        """
        cfg = _qat_experiment_config()
        seen: dict[str, object] = {}

        def build_model(
            cfg: DictConfig,
            data_preprocessor: None,
            weights_path: None,
            resume_checkpoint_path: None,
            device: torch.device,
            set_eval: bool,
        ) -> None:
            """Record the model node the builder would instantiate, then stop the run.

            Args:
                cfg: Hydra configuration.
                data_preprocessor: Unused.
                weights_path: Unused.
                resume_checkpoint_path: Unused.
                device: Unused.
                set_eval: Unused.
            """
            seen.update(OmegaConf.to_container(cfg.model, resolve=True))
            raise _ModelBuilt

        with (
            patch.object(quantize, "build_model", build_model),
            patch.object(quantize, "build_data_preprocessor", lambda cfg: None),
            patch.object(quantize, "log_configuration", lambda cfg: None),
            patch.object(quantize, "restrict_console_logging_to_rank_zero", lambda: None),
            patch.object(
                quantize.HydraConfig, "get", staticmethod(lambda: _HydraRuntimeConfig("tasks/toy"))
            ),
            self.assertRaises(_ModelBuilt),
        ):
            quantize.run_quantize(cfg)

        self.assertEqual(seen["optimizer"]["lr"], 1.0e-5)
        self.assertEqual(seen["optimizer"]["_target_"], "torch.optim.AdamW")
        self.assertIsNotNone(seen["scheduler"])
        self.assertIsNotNone(seen["scheduler_config"])


class TestBuildCalibrationDataloader(unittest.TestCase):
    """The calibration batches come from the validation dataset at the PTQ batch size."""

    def setUp(self) -> None:
        """Build the data module."""
        self.datamodule = _ImageDataModule()

    def test_batches_come_from_the_validation_dataset_in_order(self) -> None:
        """Test that the validation dataset is read in order at the requested batch size.

        Input: batch size 2, no shuffling.
        Expected: the validation split is set up; five batches of two images, in order.
        Check: the setup stage, the batch count and the first batch.
        """
        loader = build_calibration_dataloader(self.datamodule, batch_size=2, seed=0, shuffle=False)
        batches = list(loader)
        self.assertEqual(self.datamodule.setup_stages, ["validate"])
        self.assertEqual(len(batches), 5)
        self.assertTrue(torch.equal(batches[0], torch.stack(self.datamodule.images[:2])))

    def test_shuffling_is_reproducible_from_the_seed(self) -> None:
        """Test that a shuffled calibration set depends only on the seed.

        Input: two shuffled loaders with seed 3 and one with seed 4, batch size 10.
        Expected: the same order for the same seed, another order for another seed.
        Check: equality of the single batch of each loader.
        """
        first = build_calibration_dataloader(self.datamodule, batch_size=10, seed=3, shuffle=True)
        second = build_calibration_dataloader(self.datamodule, batch_size=10, seed=3, shuffle=True)
        other = build_calibration_dataloader(self.datamodule, batch_size=10, seed=4, shuffle=True)
        batch = next(iter(first))
        self.assertTrue(torch.equal(batch, next(iter(second))))
        self.assertFalse(torch.equal(batch, next(iter(other))))


class TestRunPtq(unittest.TestCase):
    """PTQ prepares, calibrates on the configured samples and saves a described checkpoint."""

    def setUp(self) -> None:
        """Build the model, the data module and a directory for the checkpoint."""
        torch.manual_seed(0)
        self.model = _ImageModel()
        self.datamodule = _ImageDataModule()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoints_dir = Path(directory.name)

    def config(self, calibrate_samples: int) -> QuantizationConfig:
        """Build a max-calibration PTQ config that skips the head.

        Args:
            calibrate_samples: Number of calibration samples.

        Returns:
            The config, with a calibration batch size of 2.
        """
        return QuantizationConfig.from_dict(
            {
                "enabled": True,
                "calibration": "max",
                "skip_quantize": ["head"],
                "ptq": {"calibrate_samples": calibrate_samples, "batch_size": 2},
            }
        )

    def test_the_checkpoint_holds_the_calibrated_weights_and_the_description(self) -> None:
        """Test that PTQ writes a checkpoint that describes its own quantization.

        Input: PTQ over 8 samples with the head skipped.
        Expected: ``ptq.ckpt`` with the backbone's ``amax`` keys, the config and a record of
            the BN fold, the skip and the conversion; the head's quantizers disabled.
        Check: the path, the ``amax`` keys, the embedded config, the recorded transforms
            and the quantizer counts.
        """
        config = self.config(calibrate_samples=8)
        path = run_ptq(self.model, config, self.datamodule, self.checkpoints_dir)
        self.assertEqual(path, self.checkpoints_dir / PTQ_CHECKPOINT_NAME)
        checkpoint = torch.load(path, weights_only=False)
        amax_keys = sorted(key for key in checkpoint["state_dict"] if key.endswith("_amax"))
        self.assertEqual(
            amax_keys, ["backbone.0.input_quantizer._amax", "backbone.0.weight_quantizer._amax"]
        )
        description = read_quantization(checkpoint)
        self.assertEqual(description.config, config)
        self.assertEqual(
            [(d.module, d.transform) for d in description.placement_record.decisions],
            [
                ("backbone.0", "fuse_bn"),
                ("head", "skip_quantize"),
                ("backbone.0", "replace_module"),
            ],
        )
        self.assertEqual(
            count_quantizers(self.model), QuantizerCounts(enabled=2, disabled=1, calibrated=2)
        )

    def test_only_the_configured_samples_are_used(self) -> None:
        """Test that calibration stops after ``calibrate_samples`` samples.

        Input: PTQ over 8 samples at batch size 2; the tenth image is a hundred times larger.
        Expected: four batches of two run through the model, and the large image is not seen.
        Check: the batch sizes the model saw and the input ``amax`` of the backbone.
        """
        run_ptq(self.model, self.config(calibrate_samples=8), self.datamodule, self.checkpoints_dir)
        self.assertEqual(self.model.seen_batch_sizes, [2, 2, 2, 2])
        self.assertLess(float(self.model.backbone[0].input_quantizer._amax), 100.0)

    def test_a_missing_ptq_block_is_refused(self) -> None:
        """Test that PTQ needs its ``ptq`` block.

        Input: an enabled section without a ``ptq`` block.
        Expected: ``ValueError`` naming the block.
        Check: the error message.
        """
        config = QuantizationConfig.from_dict({"enabled": True})
        with self.assertRaisesRegex(ValueError, "quantization.ptq block"):
            run_ptq(self.model, config, self.datamodule, self.checkpoints_dir)


class TestRunQat(unittest.TestCase):
    """QAT fits the model with the callback and returns a described checkpoint."""

    def test_the_returned_checkpoint_is_quantized_and_describes_itself(self) -> None:
        """Test that a QAT run returns a checkpoint of the fine-tuned quantized tree.

        Input: a floating-point model, a QAT section of one epoch that skips the head, and a
            train config with a CPU trainer and a checkpoint callback.
        Expected: a checkpoint inside the given directory that embeds the section and holds
            the calibrated ``amax`` of the backbone; the model is left quantized.
        Check: the directory of the returned path, the embedded config, the ``amax`` key and
            the quantizer counts of the model.
        """
        torch.manual_seed(0)
        config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "mode": "qat",
                "calibration": "max",
                "skip_quantize": ["head"],
                "qat": {"epochs": 1, "lr": 1e-2, "calibrate_samples": 4},
            }
        )
        model = _TrainableImageModel()
        with tempfile.TemporaryDirectory() as directory:
            checkpoints_dir = Path(directory) / "checkpoints"
            cfg = OmegaConf.create(
                {
                    "experiment_run_dir": str(Path(directory) / "run"),
                    "trainer": {
                        "_target_": "lightning.Trainer",
                        "accelerator": "cpu",
                        "devices": 1,
                        "precision": "32-true",
                        "max_epochs": 1,
                        "num_sanity_val_steps": 0,
                        "enable_progress_bar": False,
                        "enable_model_summary": False,
                    },
                    "callbacks": {
                        "checkpoint": {
                            "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                            "dirpath": str(Path(directory) / "configured"),
                            "save_last": True,
                        }
                    },
                }
            )
            path = run_qat(
                cfg, model, config, _ImageLightningDataModule(), checkpoints_dir, None, "toy"
            )
            checkpoint = torch.load(path, weights_only=False)

        self.assertEqual(path.parent, checkpoints_dir)
        self.assertEqual(read_quantization(checkpoint).config, config)
        self.assertIn("backbone.0.input_quantizer._amax", checkpoint["state_dict"])
        self.assertEqual(
            count_quantizers(model), QuantizerCounts(enabled=2, disabled=1, calibrated=2)
        )
