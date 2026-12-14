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

"""Tests of ``grad_scaler_of``, the gradient scaler lookup shared by the callbacks."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from lightning.pytorch.plugins.precision import MixedPrecision, Precision
import torch

from autoware_ml.utils.precision import grad_scaler_of


def _trainer(precision_plugin: Precision) -> MagicMock:
    """Build a stand-in Trainer holding ``precision_plugin``."""
    trainer = MagicMock()
    trainer.precision_plugin = precision_plugin
    return trainer


class TestGradScalerOf(unittest.TestCase):
    """The scaler is returned only for a precision plugin that trains with one."""

    def test_returns_the_scaler_of_16_mixed(self) -> None:
        """
        Input: a 16-mixed plugin built with a scaler.
        Expected: the lookup returns the scaler the plugin trains with.
        Check: the returned object is that scaler.
        """
        scaler = torch.amp.GradScaler(device="cpu")

        found = grad_scaler_of(_trainer(MixedPrecision("16-mixed", "cpu", scaler=scaler)))

        self.assertIs(found, scaler)

    def test_bf16_mixed_has_no_scaler(self) -> None:
        """
        Input: a bf16-mixed plugin, which trains without a scaler.
        Expected: there is no scaler to return.
        Check: the lookup returns ``None``.
        """
        self.assertIsNone(grad_scaler_of(_trainer(MixedPrecision("bf16-mixed", "cpu"))))

    def test_full_precision_has_no_scaler(self) -> None:
        """
        Input: the plain precision plugin, which has no scaler attribute.
        Expected: there is no scaler to return.
        Check: the lookup returns ``None``.
        """
        self.assertIsNone(grad_scaler_of(_trainer(Precision())))

    def test_scaler_on_another_plugin_is_ignored(self) -> None:
        """
        Input: a plain precision plugin that carries a ``scaler`` attribute.
        Expected: only the mixed precision plugins step through a scaler, so the attribute
            of another plugin is not a scaler in use.
        Check: the lookup returns ``None``.
        """
        plugin = Precision()
        plugin.scaler = torch.amp.GradScaler(device="cpu")

        self.assertIsNone(grad_scaler_of(_trainer(plugin)))


if __name__ == "__main__":
    unittest.main()
