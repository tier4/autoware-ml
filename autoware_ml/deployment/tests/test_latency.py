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

"""Unit tests for the latency statistics and the wall time of a run."""

from __future__ import annotations

import statistics
import time
import unittest
from unittest.mock import patch

import torch

from autoware_ml.deployment.evaluation.latency import LatencyStats, measure_wall_time_ms


class TestLatencyStats(unittest.TestCase):
    """The statistics of a list of wall times."""

    def test_one_sample_is_every_statistic_with_no_deviation(self) -> None:
        """Test that one sample is its own mean, minimum, maximum and median.

        Input: one sample of 7.5 ms.
        Expected: 7.5 for every statistic but the deviation, which is 0.
        Check: the dataclass against the expected one.
        """
        self.assertEqual(
            LatencyStats.from_samples([7.5]),
            LatencyStats(mean=7.5, std=0.0, min=7.5, max=7.5, median=7.5),
        )

    def test_the_statistics_are_those_of_the_samples_in_any_order(self) -> None:
        """Test that the statistics describe the samples, whatever their order.

        Input: the samples 9, 1, 5 and 3 ms, unsorted.
        Expected: mean 4.5, the population deviation, minimum 1, maximum 9, median 4.
        Check: every field, the deviation against ``statistics.pstdev``.
        """
        samples = [9.0, 1.0, 5.0, 3.0]
        stats = LatencyStats.from_samples(samples)
        self.assertAlmostEqual(stats.mean, 4.5)
        self.assertAlmostEqual(stats.std, statistics.pstdev(samples))
        self.assertEqual((stats.min, stats.max, stats.median), (1.0, 9.0, 4.0))

    def test_the_median_of_an_odd_number_of_samples_is_the_middle_one(self) -> None:
        """Test that the median of an odd number of samples is a sample, not a mean.

        Input: the samples 9, 1 and 5 ms.
        Expected: median 5.
        Check: the median.
        """
        self.assertEqual(LatencyStats.from_samples([9.0, 1.0, 5.0]).median, 5.0)

    def test_no_samples_are_refused_instead_of_summarized(self) -> None:
        """Test that no samples raise instead of yielding a statistic of nothing.

        Input: an empty sequence of samples.
        Expected: ValueError naming ``samples_ms``.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "samples_ms must have at least one sample"):
            LatencyStats.from_samples([])


class TestMeasureWallTime(unittest.TestCase):
    """The wall time of one call."""

    def test_the_result_is_returned_with_the_time_the_call_took(self) -> None:
        """Test that the call's result comes back with at least the time it slept.

        Input: a call that sleeps 20 ms and returns a value, measured on the CPU.
        Expected: the value, and a wall time of 20 ms or more, below a second.
        Check: the returned pair.
        """

        def run() -> str:
            time.sleep(0.02)
            return "done"

        result, wall_time_ms = measure_wall_time_ms(run, torch.device("cpu"))
        self.assertEqual(result, "done")
        self.assertGreaterEqual(wall_time_ms, 20.0)
        self.assertLess(wall_time_ms, 1000.0)

    def test_a_cuda_device_is_synchronized_before_and_after_the_call(self) -> None:
        """Test that a CUDA device is drained on both sides of the clock.

        Input: a call measured on ``cuda:1``, with ``torch.cuda.synchronize`` patched and
            recording whether the call had run.
        Expected: one synchronization of that device before the call and one after it.
        Check: the recorded devices and the order of the call among them.
        """
        device = torch.device("cuda", 1)
        events: list[str] = []

        def synchronize(synchronized: torch.device) -> None:
            events.append(f"synchronize {synchronized}")

        with patch.object(torch.cuda, "synchronize", synchronize):
            measure_wall_time_ms(lambda: events.append("run"), device)
        self.assertEqual(events, ["synchronize cuda:1", "run", "synchronize cuda:1"])

    def test_a_bare_cuda_device_stays_the_device_the_measurement_started_on(self) -> None:
        """Test that ``cuda`` without an index is fixed once, not resolved at every use.

        Input: a call measured on ``torch.device("cuda")``, with ``torch.cuda.synchronize``
            patched and ``torch.cuda.current_device`` patched to answer 3, then 4.
        Expected: both synchronizations name ``cuda:3``, the device at the start.
        Check: the recorded devices.
        """
        current = iter([3, 4])
        synchronized: list[torch.device] = []
        with (
            patch.object(torch.cuda, "current_device", lambda: next(current)),
            patch.object(torch.cuda, "synchronize", synchronized.append),
        ):
            measure_wall_time_ms(lambda: None, torch.device("cuda"))
        self.assertEqual(synchronized, [torch.device("cuda", 3), torch.device("cuda", 3)])

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_the_time_covers_the_kernels_the_call_launched(self) -> None:
        """Test that work launched on the GPU is finished when the clock stops.

        Input: a call that launches 50 large matrix products on the GPU and returns at once,
            measured with the device and, for comparison, as a CPU call that does not wait.
        Expected: the synchronized time is longer than the time to launch the kernels.
        Check: the two wall times.
        """
        device = torch.device("cuda")
        matrix = torch.randn(2048, 2048, device=device)

        def run() -> None:
            for _ in range(50):
                torch.mm(matrix, matrix)

        measure_wall_time_ms(run, device)
        _, launched_ms = measure_wall_time_ms(run, torch.device("cpu"))
        _, finished_ms = measure_wall_time_ms(run, device)
        self.assertGreater(finished_ms, launched_ms)


if __name__ == "__main__":
    unittest.main()
