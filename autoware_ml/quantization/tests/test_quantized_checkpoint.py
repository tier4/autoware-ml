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

"""Tests for self-describing quantized checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from autoware_ml.quantization.checkpoint import (
    QUANTIZATION_KEY,
    QuantizationDescription,
    attach_quantization,
    find_quantization,
    read_quantization,
    read_quantization_from_file,
    save_quantized_checkpoint,
)
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.plan import PlacementDecision, PlacementRecord


class TestQuantizedCheckpoint(unittest.TestCase):
    """A quantized checkpoint carries its description and is told apart from other ones."""

    def setUp(self) -> None:
        """Build a PTQ config and give the test a directory for the checkpoint files."""
        self.config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "mode": "ptq",
                "skip_quantize": ["pts_voxel_encoder"],
                "ptq": {"calibrate_samples": 4, "calib_seed": 0},
            }
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def description(self, modules: Sequence[str]) -> QuantizationDescription:
        """Build a description whose record replaces the given modules.

        Args:
            modules: Dotted names of the replaced modules.

        Returns:
            The description, with the test's config.
        """
        record = PlacementRecord(
            [
                PlacementDecision(module, "replace_module", "submodule rule", "Conv2d -> Quant")
                for module in modules
            ]
        )
        return QuantizationDescription(config=self.config, placement_record=record)

    def test_payload_round_trips_config_and_record(self) -> None:
        """Test that a description survives its payload form.

        Input: a description with two decisions.
        Expected: an equal config and equal decisions after ``to_payload`` and ``from_payload``.
        Check: equality of both.
        """
        description = self.description(["a.conv", "b.conv"])
        restored = QuantizationDescription.from_payload(description.to_payload())
        self.assertEqual(restored.config, self.config)
        self.assertEqual(
            restored.placement_record.decisions, description.placement_record.decisions
        )

    def test_another_format_version_is_refused(self) -> None:
        """Test that a payload of another format version is refused.

        Input: a payload whose ``format`` is 2.
        Expected: ``ValueError`` naming the version.
        Check: the error message.
        """
        payload = self.description(["a.conv"]).to_payload()
        payload["format"] = 2
        with self.assertRaisesRegex(ValueError, "payload format 2"):
            QuantizationDescription.from_payload(payload)

    def test_save_and_read_back(self) -> None:
        """Test that a saved checkpoint holds the weights and the description.

        Input: a linear layer saved with a description of one decision.
        Expected: a file with ``state_dict`` and ``quantization``, read back to the same
            config and decisions, from the dict and from the file.
        Check: the top-level keys, the weight keys, the config and the decisions.
        """
        description = self.description(["a.conv"])
        path = save_quantized_checkpoint(nn.Linear(2, 2), self.tmp_path / "ptq.ckpt", description)
        checkpoint = torch.load(path, weights_only=False)
        self.assertEqual(set(checkpoint), {"state_dict", QUANTIZATION_KEY})
        self.assertEqual(set(checkpoint["state_dict"]), {"weight", "bias"})
        self.assertEqual(read_quantization(checkpoint).config, self.config)
        self.assertEqual(
            read_quantization_from_file(path).placement_record.decisions,
            description.placement_record.decisions,
        )

    def test_a_floating_point_checkpoint_has_no_description(self) -> None:
        """Test that a checkpoint without the entry is not quantized.

        Input: a file holding only a ``state_dict``.
        Expected: no description, and no quantized checkpoint found.
        Check: both readers return ``None``.
        """
        path = self.tmp_path / "fp.ckpt"
        torch.save({"state_dict": nn.Linear(2, 2).state_dict()}, path)
        self.assertIsNone(read_quantization_from_file(path))
        self.assertIsNone(find_quantization([path]))

    def test_find_returns_the_single_quantized_checkpoint(self) -> None:
        """Test that the quantized checkpoint is found among several files.

        Input: a floating-point checkpoint and a quantized one.
        Expected: the path of the quantized one.
        Check: the returned path.
        """
        floating_point = self.tmp_path / "fp.ckpt"
        torch.save({"state_dict": {}}, floating_point)
        quantized = save_quantized_checkpoint(
            nn.Linear(2, 2), self.tmp_path / "ptq.ckpt", self.description([])
        )
        found = find_quantization([floating_point, quantized])
        self.assertEqual(found[0], quantized)

    def test_two_quantized_checkpoints_are_rejected(self) -> None:
        """Test that two quantized checkpoints cannot be combined.

        Input: two quantized checkpoint files.
        Expected: ``ValueError`` saying a quantized model loads from exactly one.
        Check: the error message.
        """
        description = self.description([])
        first = save_quantized_checkpoint(nn.Linear(2, 2), self.tmp_path / "a.ckpt", description)
        second = save_quantized_checkpoint(nn.Linear(2, 2), self.tmp_path / "b.ckpt", description)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            find_quantization([first, second])

    def test_attach_keeps_the_other_checkpoint_entries(self) -> None:
        """Test that a description can be added to a Lightning checkpoint dict.

        Input: a checkpoint dict with ``state_dict`` and ``epoch``.
        Expected: the description is readable and ``epoch`` is untouched.
        Check: the read decision and the ``epoch`` entry.
        """
        checkpoint = {"state_dict": {}, "epoch": 3}
        attach_quantization(checkpoint, self.description(["x"]))
        self.assertEqual(read_quantization(checkpoint).placement_record.decisions[0].module, "x")
        self.assertEqual(checkpoint["epoch"], 3)
