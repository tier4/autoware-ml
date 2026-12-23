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

"""Uncertainty usefulness, entropy as an error detector.

Uncertainty is only worth anything if it flags the model's own mistakes. This
measures how well per-point predictive entropy separates correct from
misclassified points, via the AUROC of entropy for the binary "is this point
wrong?" task. 0.5 means the uncertainty is meaningless, higher means it is a
usable error flag. Diagnostic only: it characterizes the uncertainty signal, it
does not rank accuracy.

Entropy is normalized to ``[0, 1]``, so the AUROC is computed from two
fixed-width histograms (wrong / correct) accumulated per frame. Memory stays
O(num_bins) instead of pooling every point of the test split, and the tie-aware
closed form over the bins quantizes entropy to ``1 / num_bins`` (an error of at
most one bin width in the separation, negligible at the default resolution).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.fixed_point import FIXED_POINT_ONE, to_fixed_point
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    valid_point_mask,
)


@dataclass
class EntropyStatistics:
    """Entropy histograms and sums of one bucket, added up over its frames.

    Attributes:
        wrong_hist: Entropy histogram of the misclassified points.
        correct_hist: Entropy histogram of the correctly classified points.
        wrong_entropy: Entropy summed over the misclassified points, in fixed point, so the sum
            does not depend on the order of the frames.
        correct_entropy: Entropy summed over the correctly classified points, likewise.
        wrong_count: Misclassified points.
        correct_count: Correctly classified points.
    """

    wrong_hist: Float[np.ndarray, " num_bins"]
    correct_hist: Float[np.ndarray, " num_bins"]
    wrong_entropy: int = 0
    correct_entropy: int = 0
    wrong_count: int = 0
    correct_count: int = 0


def binned_auroc(positive_hist: np.ndarray, negative_hist: np.ndarray) -> float:
    """Tie-aware AUROC of a score for the positive class, from two histograms.

    Treats all values inside one bin as tied (the standard mid-rank convention):
    ``P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)``.

    Args:
        positive_hist: Score histogram of the positive class.
        negative_hist: Score histogram of the negative class.

    Returns:
        The AUROC estimate in ``[0, 1]``.
    """
    num_positive = float(positive_hist.sum())
    num_negative = float(negative_hist.sum())
    if num_positive == 0.0 or num_negative == 0.0:
        return float("nan")
    negative_below = np.concatenate(([0.0], np.cumsum(negative_hist)[:-1]))
    wins = float(np.sum(positive_hist * negative_below))
    ties = float(np.sum(positive_hist * negative_hist))
    return (wins + 0.5 * ties) / (num_positive * num_negative)


class UncertaintyUsefulness(FrameStatisticsMetric[EntropyStatistics]):
    """AUROC of entropy as a misclassification detector, plus mean entropy split."""

    def __init__(
        self,
        num_bins: int = 8192,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the histogram resolution.

        Args:
            num_bins: Number of fixed-width entropy bins the AUROC is computed over.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.num_bins = int(num_bins)
        if self.num_bins < 2:
            raise ValueError("num_bins must be >= 2.")

    def new_statistics(self, view: PointClassView) -> EntropyStatistics:
        """Build the histograms of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The empty histograms.
        """
        return EntropyStatistics(
            wrong_hist=np.zeros(self.num_bins, dtype=np.float64),
            correct_hist=np.zeros(self.num_bins, dtype=np.float64),
        )

    def add_frame(
        self, statistics: EntropyStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Add the entropy of one frame's wrong and correct points.

        Args:
            statistics: Histograms and sums of the bucket so far.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        valid = valid_point_mask(frame, view.num_classes, view.ignore_index)
        if not valid.any():
            return
        entropy = frame.entropy[valid]
        wrong = frame.pred[valid] != frame.target[valid]
        bins = np.minimum((entropy * self.num_bins).astype(np.int64), self.num_bins - 1)
        statistics.wrong_hist += np.bincount(bins[wrong], minlength=self.num_bins)
        statistics.correct_hist += np.bincount(bins[~wrong], minlength=self.num_bins)
        fixed_entropy = to_fixed_point(entropy)
        statistics.wrong_entropy += int(fixed_entropy[wrong].sum())
        statistics.correct_entropy += int(fixed_entropy[~wrong].sum())
        statistics.wrong_count += int(wrong.sum())
        statistics.correct_count += int((~wrong).sum())

    def report(self, statistics: EntropyStatistics, view: PointClassView) -> MetricReport:
        """Score the AUROC of the entropy histograms and the mean entropy split.

        Args:
            statistics: Histograms and sums of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        # Every key is always present, a bucket without errors reports NaN rather
        # than a key that comes and goes between epochs.
        report = MetricReport()
        report.record("entropy_auroc", binned_auroc(statistics.wrong_hist, statistics.correct_hist))
        report.record(
            "mean_entropy_wrong",
            statistics.wrong_entropy / FIXED_POINT_ONE / statistics.wrong_count
            if statistics.wrong_count
            else float("nan"),
        )
        report.record(
            "mean_entropy_correct",
            statistics.correct_entropy / FIXED_POINT_ONE / statistics.correct_count
            if statistics.correct_count
            else float("nan"),
        )
        return report
