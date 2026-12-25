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
from modelopt.torch.quantization.calib import HistogramCalibrator
import torch


class MseCalibrator(HistogramCalibrator):
    """Choose the range that rounds the calibration data with the lowest squared error.

    ModelOpt has this method as ``HistogramCalibrator.compute_amax("mse")``, but as of 0.49.0 it
    hands the bit width to the fake quantization as the bias, so the range it returns is wrong.
    """

    # A lower range would divide a histogram bin into several INT8 steps.
    _FIRST_CANDIDATE = 128
    # Ranges per tensor operation. A large activation can grow the histogram to 100000 bins.
    _BLOCK_SIZE = 64

    def collect(self, x: Float[torch.Tensor, "*shape"]) -> None:
        """Count the absolute values of an activation.

        Args:
            x: The activation.

        Raises:
            ValueError: When a value is not finite.
        """
        # The histogram would drop values without a word, and the range would be too small.
        if not x.isfinite().all():
            raise ValueError("A calibration sample gives a layer an input that is not finite.")
        # Every range represents 0, and a histogram that starts with zeros alone cannot grow.
        if x.any():
            super().collect(x)

    def compute_amax(self) -> Float[torch.Tensor, ""] | None:
        """Search the range over the bins of the histogram.

        Returns:
            The largest absolute value INT8 should represent, None when nothing was collected.
        """
        counts = self._calib_hist
        if counts is None:
            return None
        # Not from the edges, because a histogram that has grown can have one more than it needs.
        width = self._calib_bin_edges[-1].item() / len(counts)
        centers = (torch.arange(len(counts), device=counts.device) + 0.5) * width
        candidates = centers[self._FIRST_CANDIDATE :]
        errors = []
        for ranges in candidates.split(self._BLOCK_SIZE):
            steps = ranges[:, None] / 127
            rounded = (centers / steps).round().clamp(max=127) * steps
            errors.append(((rounded - centers).square() * counts).sum(dim=1))
        return candidates[torch.cat(errors).argmin()]
