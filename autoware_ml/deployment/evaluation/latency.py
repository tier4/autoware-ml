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

"""Latency of a run: the wall time of one call and the statistics of many."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import statistics
import time
from typing import TypeVar

import torch

from autoware_ml.deployment.devices import pinned_cuda_device

ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class LatencyStats:
    """Statistics of the wall times of a number of runs, in milliseconds.

    Attributes:
        mean: Mean of the samples.
        std: Population standard deviation of the samples, 0 for one sample.
        min: Fastest sample.
        max: Slowest sample.
        median: Median of the samples.
    """

    mean: float
    std: float
    min: float
    max: float
    median: float

    @classmethod
    def from_samples(cls, samples_ms: Sequence[float]) -> LatencyStats:
        """Compute the statistics of the measured wall times.

        Args:
            samples_ms: One wall time per run, in milliseconds; at least one.

        Returns:
            The statistics of the samples.

        Raises:
            ValueError: When there is no sample.
        """
        if not samples_ms:
            raise ValueError("samples_ms must have at least one sample, got none.")
        return cls(
            mean=statistics.fmean(samples_ms),
            std=statistics.pstdev(samples_ms),
            min=min(samples_ms),
            max=max(samples_ms),
            median=statistics.median(samples_ms),
        )


def measure_wall_time_ms(run: Callable[[], ResultT], device: torch.device) -> tuple[ResultT, float]:
    """Run once and measure its wall time, the CUDA work the call leaves pending included.

    Args:
        run: The call to measure.
        device: Device the call computes on. A CUDA device is synchronized before the clock
            starts and before it stops, so the time covers the kernels the call launched and
            none launched before it. ``cuda`` without an index is the current device when the
            measurement starts.

    Returns:
        What ``run`` returned, and its wall time in milliseconds.
    """
    cuda_device = pinned_cuda_device(device) if device.type == "cuda" else None
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
    start = time.perf_counter()
    result = run()
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
    return result, (time.perf_counter() - start) * 1000.0
