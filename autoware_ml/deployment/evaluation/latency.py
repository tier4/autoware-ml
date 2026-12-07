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
        """
        return cls(
            mean=statistics.fmean(samples_ms),
            std=statistics.pstdev(samples_ms),
            min=min(samples_ms),
            max=max(samples_ms),
            median=statistics.median(samples_ms),
        )


def measure_wall_time_ms(run: Callable[[], ResultT], device: torch.device) -> tuple[ResultT, float]:
    """Run once and measure its wall time, the pending CUDA work of the device included.

    Args:
        run: The call to measure.
        device: Device the call computes on. A CUDA device is synchronized before the clock
            starts and before it stops, so the time covers the kernels the call launched and
            none launched before it.

    Returns:
        What ``run`` returned, and its wall time in milliseconds.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000.0
