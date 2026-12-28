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

"""Calibration of INT8 activation ranges by the squared rounding error."""

from __future__ import annotations

from jaxtyping import Float
from modelopt.torch.quantization.calib import _Calibrator
import torch


class HistogramMseCalibrator(_Calibrator):
    """Choose the range that rounds the calibration data with the lowest squared error.

    ModelOpt has two such searches, and neither fits an activation. ``HistogramCalibrator`` hands
    the bit width to the rounding as the bias (0.49.0), so its range is wrong, and the first sample
    fixes the width of its bins. ``MseCalibrator`` only refines a range that is already known.
    """

    # A step of INT8 is wider than a bin, even when the range is 1/64 of the largest value.
    _NUM_BINS = 16384

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        """Forget the collected activations."""
        self._counts: Float[torch.Tensor, " bins"] | None = None
        self._limit = 0.0

    def collect(self, x: Float[torch.Tensor, "*shape"]) -> None:
        """Count the absolute values of an activation.

        Args:
            x: The activation.

        Raises:
            ValueError: When a value is not finite.
        """
        if not x.isfinite().all():
            raise ValueError("A calibration sample gives a layer an input that is not finite.")
        # Flat, because a mask with four dimensions takes several times the memory.
        values = x.flatten().abs().float()
        # Every range represents 0.
        values = values[values != 0]
        if not len(values):
            return
        largest = values.max().item()
        if self._counts is None:
            self._counts = values.new_zeros(self._NUM_BINS)
            self._limit = largest
        while largest > self._limit:
            # Merge the bins in pairs, so that the histogram reaches twice as far.
            merged = self._counts.view(-1, 2).sum(dim=1)
            self._counts = torch.cat([merged, torch.zeros_like(merged)])
            self._limit *= 2
        self._counts += torch.histc(values, self._NUM_BINS, min=0, max=self._limit)

    def compute_amax(self) -> Float[torch.Tensor, ""] | None:
        """Search the range from the end of the histogram down to 1/256 of it.

        Returns:
            The largest absolute value INT8 should represent, None when nothing was collected.
        """
        if self._counts is None:
            return None
        device = self._counts.device
        centers = (torch.arange(self._NUM_BINS, device=device) + 0.5) * self._limit / self._NUM_BINS
        # Each range is 0.5 % larger than the one before.
        ranges = self._limit * 2 ** torch.linspace(-8, 0, 1025, device=device)
        steps = ranges[:, None] / 127
        rounded = (centers / steps).round().clamp(max=127) * steps
        errors = ((rounded - centers) ** 2 * self._counts).sum(dim=1)
        return ranges[errors.argmin()]
