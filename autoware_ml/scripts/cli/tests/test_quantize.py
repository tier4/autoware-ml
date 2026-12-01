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

import lightning as L
import torch
from jaxtyping import Float32
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from autoware_ml.quantization.checkpoint import read_quantization
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.core.quantizer_state import QuantizerCounts, count_quantizers
from autoware_ml.quantization.rules import QuantRules
from autoware_ml.scripts.cli.quantize import (
    PTQ_CHECKPOINT_NAME,
    build_calibration_dataloader,
    parse_quantization_config,
    run_ptq,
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


class TestParseQuantizationConfig(unittest.TestCase):
    """The quantize command needs an enabled PTQ ``quantization`` section."""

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

    def test_qat_mode_is_refused(self) -> None:
        """Test that the command only runs post-training quantization.

        Input: an enabled section with ``mode: qat``.
        Expected: ``NotImplementedError`` naming the mode.
        Check: the error message.
        """
        cfg = OmegaConf.create(
            {"quantization": {"enabled": True, "mode": "qat", "qat": {"epochs": 1, "lr": 1e-5}}}
        )
        with self.assertRaisesRegex(NotImplementedError, "mode='qat'"):
            parse_quantization_config(cfg)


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
