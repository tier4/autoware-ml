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

"""Unit tests for the VoVNet multiscale backbone."""

from __future__ import annotations

import unittest

from jaxtyping import Float32
from lightning.pytorch.utilities.model_helpers import _ModuleMode
import torch

from autoware_ml.models.common.backbones.vovnet import VoVNet99MultiScale


class TestVoVNetOutputs(unittest.TestCase):
    """The stages VoVNet99MultiScale returns."""

    def test_returns_requested_stages_with_reference_channels(self) -> None:
        """Test that the requested stages come back with the reference channels and strides.

        Input: a 64 x 64 image through a VoVNet-99 asked for stage4 and stage5.
        Expected: the 768-channel stride-16 and the 1024-channel stride-32 maps the StreamPETR neck
        is built for.
        Check: the shapes of the two maps.
        """
        backbone = VoVNet99MultiScale(input_ch=3, out_features=["stage4", "stage5"])
        stage4, stage5 = backbone(torch.randn(1, 3, 64, 64))

        self.assertEqual(stage4.shape, (1, 768, 4, 4))
        self.assertEqual(stage5.shape, (1, 1024, 2, 2))

    def test_out_features_are_returned_in_stage_order(self) -> None:
        """Test that the requested stages come back in stage order, not in the requested order.

        Input: a VoVNet-99 asked for stage5 before stage3.
        Expected: the backbone returns the stages it runs through in that order, stage3 first.
        Check: the channels of the two maps, 512 then 1024.
        """
        backbone = VoVNet99MultiScale(out_features=["stage5", "stage3"])
        first, second = backbone(torch.randn(1, 3, 64, 64))

        self.assertEqual(first.shape[1], 512)
        self.assertEqual(second.shape[1], 1024)

    def test_unknown_stage_name_is_rejected(self) -> None:
        """Test that an unknown stage name is refused at construction.

        Input: a VoVNet-99 asked for stage9.
        Expected: a typo would otherwise silently drop the stage from the output tuple, so the
        backbone refuses it.
        Check: a ValueError naming the unsupported out_features.
        """
        with self.assertRaisesRegex(ValueError, "Unsupported out_features"):
            VoVNet99MultiScale(out_features=["stage9"])


class TestVoVNetFreezing(unittest.TestCase):
    """The frozen normalization layers and stages."""

    @staticmethod
    def _batch_norms(backbone: torch.nn.Module) -> list[torch.nn.BatchNorm2d]:
        """Every BatchNorm layer of the backbone.

        Args:
            backbone: The backbone.

        Returns:
            The BatchNorm layers in module order.
        """
        return [module for module in backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)]

    @classmethod
    def _running_stats(cls, backbone: torch.nn.Module) -> list[Float32[torch.Tensor, " channels"]]:
        """A copy of the running mean and variance of every BatchNorm layer.

        Args:
            backbone: The backbone.

        Returns:
            The statistics, mean then variance per layer.
        """
        return [
            stat.clone()
            for layer in cls._batch_norms(backbone)
            for stat in (layer.running_mean, layer.running_var)
        ]

    def test_norm_eval_holds_through_a_lightning_fit_without_a_train_call(self) -> None:
        """Test that ``norm_eval`` holds through a Lightning fit without a ``train()`` call.

        Input: a VoVNet built with ``norm_eval``, through a Lightning validation round trip, a
        training forward and an explicit ``train()``.
        Expected: ``norm_eval`` holds from construction on, since Lightning restores the module
        flags around validation without calling ``train()``.
        Check: every BatchNorm layer stays in eval mode at each step while the backbone trains, and
        the forward leaves the running statistics unchanged.
        """
        backbone = VoVNet99MultiScale(norm_eval=True)
        norm_layers = self._batch_norms(backbone)
        self.assertTrue(norm_layers)
        self.assertTrue(backbone.training)
        self.assertFalse(any(layer.training for layer in norm_layers))

        # The mode round trip of a validation run inside fit.
        mode = _ModuleMode()
        mode.capture(backbone)
        backbone.eval()
        mode.restore(backbone)
        self.assertTrue(backbone.training)
        self.assertFalse(any(layer.training for layer in norm_layers))

        # A training forward leaves the statistics alone.
        running_stats = self._running_stats(backbone)
        backbone(torch.randn(2, 3, 64, 64))
        for before, after in zip(running_stats, self._running_stats(backbone), strict=True):
            torch.testing.assert_close(after, before, rtol=0.0, atol=0.0)

        # An explicit train() keeps norm_eval as well.
        backbone.train()
        self.assertFalse(any(layer.training for layer in norm_layers))

    def test_batchnorm_updates_its_statistics_without_norm_eval(self) -> None:
        """Test that the BatchNorm layers train without ``norm_eval``.

        Input: a VoVNet built without ``norm_eval`` and one training forward.
        Expected: without ``norm_eval`` the BatchNorm layers train from construction on, so the
        forward moves their running statistics.
        Check: every BatchNorm layer is in training mode, and every running statistic changed.
        """
        backbone = VoVNet99MultiScale(norm_eval=False)
        self.assertTrue(all(layer.training for layer in self._batch_norms(backbone)))

        running_stats = self._running_stats(backbone)
        backbone(torch.randn(2, 3, 64, 64))

        for before, after in zip(running_stats, self._running_stats(backbone), strict=True):
            self.assertFalse(torch.equal(before, after))

    def test_frozen_stages_disable_gradients_from_construction(self) -> None:
        """Test that the frozen stages take no gradient and run in eval mode from construction on.

        Input: a VoVNet built with ``frozen_stages=1``, and one built with the defaults.
        Expected: ``frozen_stages=1`` freezes the stem and stage2 from construction on, as the
        reference does: their parameters take no gradient and they run in eval mode without a
        ``train()`` call, while stage3 trains; nothing is frozen by default.
        Check: read ``requires_grad`` of the stage parameters and the ``training`` flag of the
        stages.
        """
        # frozen_stages=1 freezes the stem and stage2, matching the reference.
        backbone = VoVNet99MultiScale(frozen_stages=1)

        self.assertTrue(all(not p.requires_grad for p in backbone.stem.parameters()))
        self.assertTrue(all(not p.requires_grad for p in backbone.stage2.parameters()))
        self.assertTrue(any(p.requires_grad for p in backbone.stage3.parameters()))
        # The frozen stages also run in eval mode, without a train() call.
        self.assertFalse(backbone.stem.training)
        self.assertFalse(backbone.stage2.training)
        self.assertTrue(backbone.stage3.training)

        # Nothing is frozen by default.
        self.assertTrue(all(p.requires_grad for p in VoVNet99MultiScale().parameters()))
