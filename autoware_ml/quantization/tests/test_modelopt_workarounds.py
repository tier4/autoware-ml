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

"""Tests for the nvidia-modelopt workarounds."""

from __future__ import annotations

import unittest

import torch
from modelopt.torch.quantization.calib import HistogramCalibrator
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

# Importing the package applies the workarounds under test.
import autoware_ml.quantization.core  # noqa: F401


class TestHistogramMse(unittest.TestCase):
    """Histogram MSE calibration balances the rounding error against the clipping error."""

    def test_mse_amax_balances_rounding_and_clipping(self) -> None:
        """Test that the MSE search trades the rounding error against the clipping error.

        Input: one million standard normal values plus one value at 100, in an 8-bit
            histogram calibrator. The mean squared error is lowest near ``amax`` 12; the
            lowest candidate of the search is 6.3 and the largest is 100.
        Expected: an ``amax`` near the minimum, at neither end of the search.
        Check: ``amax`` lies between 8 and 30.
        """
        torch.manual_seed(0)
        values = torch.cat([torch.randn(1_000_000), torch.tensor([100.0])])
        calibrator = HistogramCalibrator(num_bits=8, axis=None, unsigned=False)
        calibrator.collect(values)
        amax = float(calibrator.compute_amax("mse"))
        self.assertGreater(amax, 8.0)
        self.assertLess(amax, 30.0)


class TestStateDictLoad(unittest.TestCase):
    """A calibrated ``state_dict`` loads into quantizers that were never calibrated."""

    def test_amax_loads_into_a_fresh_quantizer(self) -> None:
        """Test that ``_amax`` is created on load.

        Input: the ``state_dict`` of a module holding a quantizer with ``amax`` 1.5, loaded
            into the same module with a fresh quantizer.
        Expected: no missing or unexpected key, and the same ``amax``.
        Check: the load result and the loaded buffer.
        """
        calibrated = nn.Sequential(TensorQuantizer())
        calibrated[0].amax = torch.tensor(1.5)
        fresh = nn.Sequential(TensorQuantizer())
        result = fresh.load_state_dict(calibrated.state_dict())
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(fresh[0]._amax, torch.tensor(1.5)))

    def test_pre_quant_scale_loads_into_a_fresh_quantizer(self) -> None:
        """Test that the SmoothQuant scale is created on load.

        Input: a ``state_dict`` with a per-channel ``_pre_quant_scale`` of three values.
        Expected: no unexpected key, and the same scale.
        Check: the load result and the loaded buffer.
        """
        scale = torch.tensor([0.5, 1.0, 2.0])
        calibrated = nn.Sequential(TensorQuantizer())
        calibrated[0].amax = torch.tensor(1.5)
        calibrated[0].pre_quant_scale = scale
        fresh = nn.Sequential(TensorQuantizer())
        result = fresh.load_state_dict(calibrated.state_dict())
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(fresh[0]._pre_quant_scale, scale))

    def test_loading_copies_the_values(self) -> None:
        """Test that the loaded buffer does not alias the source tensor.

        Input: a ``state_dict`` with ``amax`` 1.5, whose tensor is changed after the load.
        Expected: the loaded ``amax`` keeps its value.
        Check: the loaded buffer after the source changed.
        """
        state_dict = {"0._amax": torch.tensor(1.5)}
        fresh = nn.Sequential(TensorQuantizer())
        fresh.load_state_dict(state_dict)
        state_dict["0._amax"].fill_(9.0)
        self.assertEqual(float(fresh[0]._amax), 1.5)
