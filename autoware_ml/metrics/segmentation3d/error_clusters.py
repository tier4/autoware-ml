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

"""Misclassification rate and error clusters.

An error is simply a point whose predicted class disagrees with the ground
truth. The *area* that makes an error dangerous (the road) is not this metric's
concern: attach a lanelet ``RegionFilter`` and the same metric reports errors on
the road, in the corridor, or whole-scene.

Besides the point rate, nearby error points are merged into spatial clusters
and each cluster counts as one phantom regardless of size: one stray point
and a ten-point blob both cause a single emergency stop, so they carry the same
penalty.

Reported whole-scene and per class (over points whose ground truth is that
class). Run in a grouped suite the per-class values become per-group with
intra-group confusion counted as correct, e.g. error clusters on
``grouped_flat_surface`` are phantom obstacles on the drivable area.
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
from autoware_ml.metrics.segmentation3d.spatial import cluster_counts


@dataclass
class ErrorClusterStatistics:
    """Error and cluster counts of one bucket, added up over its frames.

    Attributes:
        scored_per_class: Scored points per target class.
        wrong_per_class: Wrong points per target class.
        clusters_per_class: Error clusters per target class.
        scored_points: Points the filter and the ignore index kept.
        wrong_points: Scored points whose predicted class differs from their target.
        clusters: Error clusters of the whole scene.
        frames_seen: Frames with at least one scored point.
    """

    scored_per_class: Int[np.ndarray, " num_classes"]
    wrong_per_class: Int[np.ndarray, " num_classes"]
    clusters_per_class: Int[np.ndarray, " num_classes"]
    scored_points: int = 0
    wrong_points: int = 0
    clusters: int = 0
    frames_seen: int = 0


class ErrorClusters(FrameStatisticsMetric[ErrorClusterStatistics]):
    """Misclassified-point rate plus the count of error clusters.

    The linking radius is fixed, so the cluster count is range dependent: the same
    phantom splits into more clusters the further out it sits, where the points that
    form it are further apart. Compare counts within a range bucket, not across them.
    """

    def __init__(
        self,
        cluster_radius: float = 0.5,
        min_cluster_points: int = 1,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the clustering parameters.

        Args:
            cluster_radius: Neighbour distance in meters merging error points into one
                cluster. Fixed, so see the class docstring on comparing across ranges.
            min_cluster_points: Smallest error cluster that counts.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.cluster_radius = float(cluster_radius)
        # Default 1: every error cluster counts once regardless of size. Raise it
        # only to deliberately ignore very small phantoms.
        self.min_cluster_points = int(min_cluster_points)
        if self.cluster_radius <= 0.0:
            raise ValueError("cluster_radius must be > 0.")
        if self.min_cluster_points < 1:
            raise ValueError("min_cluster_points must be >= 1.")

    def new_statistics(self, view: PointClassView) -> ErrorClusterStatistics:
        """Build the counts of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The zero counts.
        """
        return ErrorClusterStatistics(
            scored_per_class=np.zeros(view.num_classes, dtype=np.int64),
            wrong_per_class=np.zeros(view.num_classes, dtype=np.int64),
            clusters_per_class=np.zeros(view.num_classes, dtype=np.int64),
        )

    def add_frame(
        self, statistics: ErrorClusterStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Add the errors and the error clusters of one frame.

        Args:
            statistics: Empty counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        # Scored points are the ones the filter and the ignore index kept, a point is
        # wrong when its predicted class differs from its target.
        num_classes = view.num_classes
        valid = valid_point_mask(frame, num_classes, view.ignore_index)
        if not valid.any():
            return
        statistics.frames_seen += 1
        coord, pred, target = frame.coord[valid], frame.pred[valid], frame.target[valid]
        wrong = pred != target
        wrong_target = target[wrong]
        statistics.scored_points += int(valid.sum())
        statistics.wrong_points += int(wrong.sum())
        statistics.scored_per_class += np.bincount(target, minlength=num_classes)
        statistics.wrong_per_class += np.bincount(wrong_target, minlength=num_classes)
        # One neighbour search serves the whole-scene count and every class's.
        frame_clusters, frame_clusters_per_class = cluster_counts(
            coord[wrong],
            wrong_target,
            num_classes,
            self.cluster_radius,
            self.min_cluster_points,
        )
        statistics.clusters += frame_clusters
        statistics.clusters_per_class += frame_clusters_per_class

    def report(self, statistics: ErrorClusterStatistics, view: PointClassView) -> MetricReport:
        """Report the error rate and cluster counts, whole-scene and per class.

        Args:
            statistics: Counts of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        report = MetricReport()
        report.record(
            "error_rate",
            (statistics.wrong_points / statistics.scored_points)
            if statistics.scored_points
            else float("nan"),
        )
        report.record("error_cluster_count", float(statistics.clusters))
        report.record(
            "error_clusters_per_frame",
            statistics.clusters / statistics.frames_seen
            if statistics.frames_seen
            else float("nan"),
        )
        for class_index in range(view.num_classes):
            name = class_token(class_index, view.class_names)
            report.record(
                f"error_rate_{name}",
                int(statistics.wrong_per_class[class_index])
                / int(statistics.scored_per_class[class_index])
                if statistics.scored_per_class[class_index]
                else float("nan"),
            )
            report.record(
                f"error_cluster_count_{name}", float(statistics.clusters_per_class[class_index])
            )
        return report
