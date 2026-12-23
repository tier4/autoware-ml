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

"""Confident-error rate.

An error the model is unsure about is recoverable, a confident error is what
triggers a hard brake or hides an obstacle. Over the misclassified points
(prediction disagrees with ground truth, no class partitioning), this reports the
fraction made at high confidence, i.e. low predictive entropy. Like the error-cluster rate, the area
comes from an attached lanelet ``RegionFilter``: on the road this is the
confident-phantom rate, whole-scene it characterizes the model overall.
"""

from __future__ import annotations

from dataclasses import dataclass

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    valid_point_mask,
)


@dataclass
class ConfidentErrorStatistics:
    """Error counts of one bucket, added up over its frames.

    Attributes:
        error_total: Misclassified points.
        confident_total: Misclassified points whose entropy is below the threshold.
    """

    error_total: int = 0
    confident_total: int = 0


class ConfidentErrorRate(FrameStatisticsMetric[ConfidentErrorStatistics]):
    """Fraction of misclassified points made at high confidence (low entropy)."""

    def __init__(
        self,
        entropy_threshold: float = 0.3,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the confidence boundary.

        Args:
            entropy_threshold: Normalized-entropy value in ``[0, 1]`` below which an error
                counts as confident.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.entropy_threshold = float(entropy_threshold)
        if not 0.0 <= self.entropy_threshold <= 1.0:
            raise ValueError("entropy_threshold must be in [0, 1], the entropy is normalized.")

    def new_statistics(self, view: PointClassView) -> ConfidentErrorStatistics:
        """Build the counts of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The zero counts.
        """
        return ConfidentErrorStatistics()

    def add_frame(
        self, statistics: ConfidentErrorStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Add the errors of one frame, split by confidence.

        Args:
            statistics: Empty counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        valid = valid_point_mask(frame, view.num_classes, view.ignore_index)
        if not valid.any():
            return
        wrong = frame.pred[valid] != frame.target[valid]
        if not wrong.any():
            return
        entropy = frame.entropy[valid][wrong]
        statistics.error_total += int(wrong.sum())
        statistics.confident_total += int((entropy < self.entropy_threshold).sum())

    def report(self, statistics: ConfidentErrorStatistics, view: PointClassView) -> MetricReport:
        """Report the share and the count of the confident errors.

        Args:
            statistics: Counts of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        report = MetricReport()
        report.record(
            "confident_error_rate",
            (statistics.confident_total / statistics.error_total)
            if statistics.error_total
            else float("nan"),
        )
        report.record("confident_error_count", float(statistics.confident_total))
        return report
