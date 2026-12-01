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

"""Tests for loading weights into a freshly built model, quantized or not."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from jaxtyping import Float32
from torch import nn

from autoware_ml.quantization.checkpoint import (
    QuantizationDescription,
    save_quantized_checkpoint,
)
from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.core.calibration import Calibrator
from autoware_ml.quantization.core.quantizer_state import (
    QuantizerCounts,
    count_quantizers,
    disable_quantizers_in,
)
from autoware_ml.quantization.loader import load_model_weights
from autoware_ml.quantization.plan import PlacementRecord, prepare_quantized_tree
from autoware_ml.quantization.rules import QuantRules

_Image = Float32[torch.Tensor, "batch_size 3 height width"]


class _Model(nn.Module):
    """A Conv+BN backbone and a convolutional head, both declared for quantization."""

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
            x: The input image.

        Returns:
            The head's output.
        """
        return self.head(self.backbone(x))


class TestLoadModelWeights(unittest.TestCase):
    """A quantized checkpoint rebuilds its tree on load; any other loads as before."""

    def setUp(self) -> None:
        """Save a floating-point checkpoint and its quantized one, with the head skipped."""
        torch.manual_seed(0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)
        self.device = torch.device("cpu")
        self.image = torch.randn(2, 3, 8, 8)

        model = _Model()
        model.backbone[1].running_mean.normal_()
        model.backbone[1].running_var.uniform_(0.5, 2.0)
        self.fp_path = self.tmp_path / "fp.ckpt"
        torch.save({"state_dict": model.state_dict()}, self.fp_path)

        self.config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "calibration": "max",
                "skip_quantize": ["head"],
                "ptq": {"calibrate_samples": 2},
            }
        )
        prepared = prepare_quantized_tree(model, self.config)
        Calibrator(model).calibrate(
            [self.image],
            num_batches=1,
            calibration=self.config.calibration,
            forward_fn=nn.Module.__call__,
        )
        disable_quantizers_in(model, prepared.skip_names)
        self.description = QuantizationDescription(self.config, prepared.placement_record)
        self.quantized_path = save_quantized_checkpoint(
            model, self.tmp_path / "ptq.ckpt", self.description
        )
        with torch.no_grad():
            self.quantized_output = model(self.image)

    def test_a_quantized_checkpoint_rebuilds_the_quantized_model(self) -> None:
        """Test that loading a quantized checkpoint gives back the calibrated model.

        Input: a fresh model and the quantized checkpoint.
        Expected: the backbone's quantizers are enabled and calibrated, the skipped head has
            none, the model is in eval mode and reproduces the saved model's output.
        Check: the quantizer counts, ``training`` and bitwise equality of the output.
        """
        model = _Model()
        load_model_weights(model, self.quantized_path, self.device)
        self.assertEqual(
            count_quantizers(model), QuantizerCounts(enabled=2, disabled=1, calibrated=2)
        )
        self.assertFalse(hasattr(model.head[0], "weight_quantizer"))
        self.assertFalse(model.training)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(self.image), self.quantized_output))

    def test_set_eval_false_leaves_the_quantized_model_in_training_mode(self) -> None:
        """Test that ``set_eval=False`` is honored for a quantized checkpoint.

        Input: a fresh model and the quantized checkpoint, ``set_eval=False``.
        Expected: a quantized model in training mode.
        Check: ``training`` and the presence of a weight quantizer.
        """
        model = _Model()
        load_model_weights(model, [self.quantized_path], self.device, set_eval=False)
        self.assertTrue(model.training)
        self.assertTrue(hasattr(model.backbone[0], "weight_quantizer"))

    def test_a_floating_point_checkpoint_loads_without_quantizers(self) -> None:
        """Test that a checkpoint without a description leaves the model floating-point.

        Input: a fresh model and the floating-point checkpoint.
        Expected: no quantizer, BN not folded, and the saved weights.
        Check: the quantizer count, the BN module's type and its running mean.
        """
        model = _Model()
        load_model_weights(model, self.fp_path, self.device)
        self.assertEqual(count_quantizers(model).total, 0)
        self.assertIsInstance(model.backbone[1], nn.BatchNorm2d)
        saved = torch.load(self.fp_path)["state_dict"]
        self.assertTrue(
            torch.equal(model.backbone[1].running_mean, saved["backbone.1.running_mean"])
        )

    def test_a_quantized_checkpoint_is_refused_when_not_allowed(self) -> None:
        """Test that a caller needing the floating-point model refuses a quantized checkpoint.

        Input: the quantized checkpoint with ``allow_quantized=False``.
        Expected: ``ValueError`` saying the checkpoint is quantized.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "is a quantized checkpoint"):
            load_model_weights(_Model(), self.quantized_path, self.device, allow_quantized=False)

    def test_skipping_mismatched_shapes_is_refused_for_a_quantized_checkpoint(self) -> None:
        """Test that a quantized checkpoint must match its tree exactly.

        Input: the quantized checkpoint with ``skip_mismatched_shapes=True``.
        Expected: ``ValueError`` naming the option.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "skip-mismatched-weights"):
            load_model_weights(
                _Model(), self.quantized_path, self.device, skip_mismatched_shapes=True
            )

    def test_a_tree_that_differs_from_the_record_is_refused(self) -> None:
        """Test that a checkpoint whose record does not match the rebuilt tree is refused.

        Input: a quantized checkpoint saved with an empty placement record.
        Expected: ``RuntimeError`` reporting the drift.
        Check: the error message.
        """
        description = QuantizationDescription(self.config, PlacementRecord())
        path = save_quantized_checkpoint(_Model(), self.tmp_path / "drift.ckpt", description)
        with self.assertRaisesRegex(RuntimeError, "Quantized tree drift"):
            load_model_weights(_Model(), path, self.device)

    def test_an_uncovered_parameter_is_an_error_under_full_coverage(self) -> None:
        """Test that a quantized checkpoint missing a model key is refused.

        Input: the quantized checkpoint with the head's bias removed.
        Expected: ``RuntimeError`` naming the key.
        Check: the error message.
        """
        checkpoint = torch.load(self.quantized_path, weights_only=False)
        del checkpoint["state_dict"]["head.0.bias"]
        path = self.tmp_path / "partial.ckpt"
        torch.save(checkpoint, path)
        with self.assertRaisesRegex(RuntimeError, "head.0.bias"):
            load_model_weights(_Model(), path, self.device)
