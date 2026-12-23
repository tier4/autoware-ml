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

"""Neighbourhood-tolerant error rate.

Point-wise ground-truth labels are not perfect, and for driving a handful of
flipped points do not matter as long as the right class is present right there. A
misclassified point counts as an error only when it is wrong *and* the model
predicted its true class on no point within ``radius``, a genuinely wrong region,
not annotation jitter at a class boundary. The tolerance only ever removes errors,
so this rate is always at most the strict error rate, and it equals it at
``radius = 0``.

Reported whole-scene and per class (over points whose ground truth is that
class). Run in a grouped suite (labels folded onto the behaviour taxonomy), the
per-class values become per-group and intra-group confusion counts as correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Int

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    class_token,
    valid_point_mask,
)
from autoware_ml.metrics.segmentation3d.spatial import tolerant_error_mask


@dataclass
class TolerantErrorStatistics:
    """Tolerant-error counts of one bucket, added up over its frames.

    Attributes:
        scored_per_class: Scored points per target class.
        wrong_per_class: Points still wrong after the neighbourhood rescue, per target class.
        scored_points: Points the filter and the ignore index kept.
        wrong_points: Scored points still wrong after the neighbourhood rescue.
    """

    scored_per_class: Int[np.ndarray, " num_classes"]
    wrong_per_class: Int[np.ndarray, " num_classes"]
    scored_points: int = 0
    wrong_points: int = 0


class NeighbourhoodTolerantErrorRate(FrameStatisticsMetric[TolerantErrorStatistics]):
    """Fraction of valid points that are wrong with no correct-class neighbour."""

    def __init__(
        self,
        radius: float = 0.2,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the rescue radius.

        Args:
            radius: Neighbourhood radius in meters within which a correct-class prediction
                rescues a wrong point. Zero disables the tolerance.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.radius = float(radius)
        if self.radius < 0.0:
            raise ValueError("radius must be >= 0, zero disables the tolerance.")

    def new_statistics(self, view: PointClassView) -> TolerantErrorStatistics:
        """Build the counts of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The zero counts.
        """
        return TolerantErrorStatistics(
            scored_per_class=np.zeros(view.num_classes, dtype=np.int64),
            wrong_per_class=np.zeros(view.num_classes, dtype=np.int64),
        )

    def add_frame(
        self, statistics: TolerantErrorStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Add the tolerant errors of one frame.

        Args:
            statistics: Empty counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        # Scored points are the ones the filter and the ignore index kept, a point is
        # wrong when the neighbourhood rescue still leaves it disagreeing with its target.
        num_classes = view.num_classes
        valid = valid_point_mask(frame, num_classes, view.ignore_index)
        if not valid.any():
            return
        coord, pred, target = frame.coord[valid], frame.pred[valid], frame.target[valid]
        # The neighbourhood rescue uses every valid point's prediction, so the
        # mask is computed once over the whole frame and then counted per class.
        errors = tolerant_error_mask(coord, pred, target, self.radius)
        statistics.scored_points += int(valid.sum())
        statistics.wrong_points += int(errors.sum())
        statistics.scored_per_class += np.bincount(target, minlength=num_classes)
        statistics.wrong_per_class += np.bincount(target[errors], minlength=num_classes)

    def report(self, statistics: TolerantErrorStatistics, view: PointClassView) -> MetricReport:
        """Report the tolerant error rate, whole-scene and per class.

        Args:
            statistics: Counts of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        report = MetricReport()
        report.record(
            "tolerant_error_rate",
            statistics.wrong_points / statistics.scored_points
            if statistics.scored_points
            else float("nan"),
        )
        report.record("tolerant_error_count", float(statistics.wrong_points))
        for class_index in range(view.num_classes):
            name = class_token(class_index, view.class_names)
            report.record(
                f"tolerant_error_rate_{name}",
                int(statistics.wrong_per_class[class_index])
                / int(statistics.scored_per_class[class_index])
                if statistics.scored_per_class[class_index]
                else float("nan"),
            )
            report.record(
                f"tolerant_error_count_{name}", float(statistics.wrong_per_class[class_index])
            )
        return report
