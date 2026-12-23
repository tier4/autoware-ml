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

"""Segmentation calibration error.

A model that says "90% road" should be right about 90% of the time, and confident
wrong predictions are the dangerous ones. Expected Calibration Error bins points by
predicted confidence (max softmax) and sums the gap between confidence and
accuracy. Reported overall and macro-averaged per class, so the dominant road
class does not hide poor calibration on rare classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float, Shaped

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.fixed_point import FIXED_POINT_ONE, to_fixed_point
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    valid_point_mask,
)


@dataclass
class CalibrationStatistics:
    """Confidence bins of one bucket per predicted class, added up over its frames.

    Attributes:
        conf_sum: Confidence summed per class and bin, as Python integers in fixed point, so the
            sum does not depend on the order of the frames.
        correct_sum: Correct predictions per class and bin.
        count: Points per class and bin.
    """

    conf_sum: Shaped[np.ndarray, "num_classes num_bins"]
    correct_sum: Float[np.ndarray, "num_classes num_bins"]
    count: Float[np.ndarray, "num_classes num_bins"]


def _ece_from_bins(conf_sum: np.ndarray, correct_sum: np.ndarray, count: np.ndarray) -> float:
    """Expected calibration error from confidence bins.

    The count-weighted sum over the non-empty bins of the gap between accuracy and mean
    confidence, NaN when no bin holds a point.

    Args:
        conf_sum: Confidence summed per bin.
        correct_sum: Correct predictions summed per bin.
        count: Points per bin.

    Returns:
        The expected calibration error.
    """
    total = count.sum()
    if total == 0:
        return float("nan")
    nonempty = count > 0
    accuracy = correct_sum[nonempty] / count[nonempty]
    mean_conf = conf_sum[nonempty] / count[nonempty]
    weight = count[nonempty] / total
    return float(np.sum(weight * np.abs(accuracy - mean_conf)))


class CalibrationError(FrameStatisticsMetric[CalibrationStatistics]):
    """Expected Calibration Error, overall and macro-averaged per class.

    Standard classwise ECE: the per-class rows bin by the point's **predicted**
    class (the class whose confidence was reported), the overall ECE over all
    points. A class the model never predicts contributes no row.
    """

    def __init__(
        self,
        num_bins: int = 15,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the bin count.

        Args:
            num_bins: Number of equal-width confidence bins.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.num_bins = int(num_bins)
        if self.num_bins < 1:
            raise ValueError("num_bins must be >= 1.")

    def new_statistics(self, view: PointClassView) -> CalibrationStatistics:
        """Build the bins of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The empty bins.
        """
        shape = (view.num_classes, self.num_bins)
        return CalibrationStatistics(
            conf_sum=np.zeros(shape, dtype=object),
            correct_sum=np.zeros(shape, dtype=np.float64),
            count=np.zeros(shape, dtype=np.float64),
        )

    def add_frame(
        self, statistics: CalibrationStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Bin the confidence and the correctness of one frame's points.

        Args:
            statistics: Bins of the bucket so far.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        valid = valid_point_mask(frame, view.num_classes, view.ignore_index)
        target = frame.target[valid]
        pred = frame.pred[valid]
        if target.shape[0] == 0:
            return
        conf = frame.confidence[valid]
        correct = (pred == target).astype(np.float64)
        bin_index = np.clip((conf * self.num_bins).astype(np.int64), 0, self.num_bins - 1)
        frame_conf_sum = np.zeros(statistics.conf_sum.shape, dtype=np.int64)
        np.add.at(frame_conf_sum, (pred, bin_index), to_fixed_point(conf))
        statistics.conf_sum += frame_conf_sum
        np.add.at(statistics.correct_sum, (pred, bin_index), correct)
        np.add.at(statistics.count, (pred, bin_index), 1.0)

    def report(self, statistics: CalibrationStatistics, view: PointClassView) -> MetricReport:
        """Reduce the confidence bins to the overall and the macro-averaged ECE.

        Args:
            statistics: Bins of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        conf_sum, correct_sum, count = (
            (statistics.conf_sum / FIXED_POINT_ONE).astype(np.float64),
            statistics.correct_sum,
            statistics.count,
        )
        overall = _ece_from_bins(conf_sum.sum(0), correct_sum.sum(0), count.sum(0))
        per_class = [
            _ece_from_bins(conf_sum[c], correct_sum[c], count[c])
            for c in range(view.num_classes)
            if count[c].sum() > 0
        ]
        macro = float(np.mean(per_class)) if per_class else float("nan")
        report = MetricReport()
        report.record("ece", overall)
        report.record("ece_macro", macro)
        return report
