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

from lightning.pytorch.utilities.model_helpers import _ModuleMode
import torch

from autoware_ml.models.common.backbones.vovnet import VoVNet99MultiScale


class TestVoVNetOutputs(unittest.TestCase):
    """The stages VoVNet99MultiScale returns."""

    def test_returns_requested_stages_with_reference_channels(self) -> None:
        backbone = VoVNet99MultiScale(input_ch=3, out_features=["stage4", "stage5"])
        stage4, stage5 = backbone(torch.randn(1, 3, 64, 64))

        # Channel counts and strides the StreamPETR neck depends on.
        self.assertEqual(stage4.shape, (1, 768, 4, 4))
        self.assertEqual(stage5.shape, (1, 1024, 2, 2))

    def test_out_features_selects_and_orders_outputs(self) -> None:
        backbone = VoVNet99MultiScale(out_features=["stage3", "stage5"])
        stage3, stage5 = backbone(torch.randn(1, 3, 64, 64))

        self.assertEqual(stage3.shape[1], 512)
        self.assertEqual(stage5.shape[1], 1024)


def _batch_norms(backbone: torch.nn.Module) -> list[torch.nn.BatchNorm2d]:
    return [module for module in backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)]


def _running_stats(backbone: torch.nn.Module) -> list[torch.Tensor]:
    return [
        stat.clone()
        for layer in _batch_norms(backbone)
        for stat in (layer.running_mean, layer.running_var)
    ]


class TestVoVNetFreezing(unittest.TestCase):
    """The frozen normalization layers and stages, and the stage names."""

    def test_norm_eval_holds_through_a_lightning_fit_without_a_train_call(self) -> None:
        """
        Input: a VoVNet built with ``norm_eval``, through a Lightning validation round trip, a
        training forward and an explicit ``train()``.
        Expected: ``norm_eval`` holds from construction on, since Lightning restores the module
        flags around validation without calling ``train()``.
        Check: every BatchNorm layer stays in eval mode at each step while the backbone trains, and
        the forward leaves the running statistics unchanged.
        """
        backbone = VoVNet99MultiScale(norm_eval=True)
        norm_layers = _batch_norms(backbone)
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
        running_stats = _running_stats(backbone)
        backbone(torch.randn(2, 3, 64, 64))
        self.assertTrue(
            all(
                torch.equal(before, after)
                for before, after in zip(running_stats, _running_stats(backbone), strict=True)
            )
        )

        # An explicit train() keeps norm_eval as well.
        backbone.train()
        self.assertFalse(any(layer.training for layer in norm_layers))

    def test_batchnorm_updates_its_statistics_without_norm_eval(self) -> None:
        """
        Input: a VoVNet built without ``norm_eval`` and one training forward.
        Expected: without ``norm_eval`` the BatchNorm layers train from construction on, so the
        forward moves their running statistics.
        Check: every BatchNorm layer is in training mode, and every running statistic changed.
        """
        backbone = VoVNet99MultiScale(norm_eval=False)
        self.assertTrue(all(layer.training for layer in _batch_norms(backbone)))

        running_stats = _running_stats(backbone)
        backbone(torch.randn(2, 3, 64, 64))

        self.assertFalse(
            any(
                torch.equal(before, after)
                for before, after in zip(running_stats, _running_stats(backbone), strict=True)
            )
        )

    def test_frozen_stages_disable_gradients_from_construction(self) -> None:
        """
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
        self.assertTrue(not backbone.stem.training and not backbone.stage2.training)
        self.assertTrue(backbone.stage3.training)

        # Nothing is frozen by default.
        self.assertTrue(all(p.requires_grad for p in VoVNet99MultiScale().parameters()))

    def test_unknown_stage_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported out_features"):
            VoVNet99MultiScale(out_features=["stage9"])
