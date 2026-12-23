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

"""Small-object partial-detection score (diagnostic).

For a pedestrian or cone, classifying even a few points correctly is far better
than none, and mIoU, point-averaged and dominated by large classes, cannot see it.
The score groups segmentation points inside each small-object detection box and rewards
partial hits with a saturating credit: the first correct point earns about half
(existence), further points add diminishing refinement up to 1 at all-correct,
and zero correct points score exactly 0. Instances below ``min_points`` are
excluded and reported as ``pd_skipped_low_point_boxes``. Diagnostic only, never
a release gate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from autoware_ml.geometry.utils import points_in_rotated_box
from autoware_ml.metrics.detection3d.matching import mean_valid
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    valid_point_mask,
)


@dataclass
class PartialDetectionStatistics:
    """Per-box credits of one bucket, collected over its frames.

    Attributes:
        credits: Per scored detection label, the credit of every scored box in the order
            the boxes were seen. One value per box, so the mean over boxes stays the mean
            of the same values in the same order.
        skipped: Boxes of a scored class with fewer own points than ``min_points``.
    """

    credits: dict[int, list[float]]
    skipped: int = 0


class PartialDetection3DScore(FrameStatisticsMetric[PartialDetectionStatistics]):
    """Saturating credit for partial segmentation of small-object detection boxes.

    A box is scored on its own interior points: how many of them the model segmented as
    the box class, saturating, so finding the object counts for more than segmenting all
    of it.

    The segmentation taxonomy starts with the detection taxonomy, so a box class and a
    point class share an index and no hand written mapping can drift. A grouped state
    folds labels into another index space, so the metric refuses to run on one.
    """

    needs_boxes = True

    def __init__(
        self,
        det3d_class_names: Sequence[str],
        seg3d_class_names: Sequence[str],
        class_names: Sequence[str],
        half_saturation: float = 1.0,
        min_points: int = 1,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the two label spaces and the scored class selection.

        Args:
            det3d_class_names: Ordered detection class names, the label space of the boxes.
            seg3d_class_names: Ordered segmentation class names the suite state must match.
                They must start with ``det3d_class_names``.
            class_names: Detection class names the score is reported for, a subset of
                ``det3d_class_names``.
            half_saturation: Correct-point count earning half the existence credit.
            min_points: Smallest interior point count a box needs to be scored.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.det3d_class_names = tuple(det3d_class_names)
        self.seg3d_class_names = tuple(seg3d_class_names)
        self.class_names = tuple(class_names)
        self.half_saturation = float(half_saturation)
        self.min_points = int(min_points)
        if self.half_saturation <= 0.0:
            raise ValueError("half_saturation must be > 0 (it is the credit's saturation point).")
        if self.min_points < 1:
            raise ValueError("min_points must be >= 1.")
        if not self.det3d_class_names:
            raise ValueError("det3d_class_names must not be empty.")
        if self.seg3d_class_names[: len(self.det3d_class_names)] != self.det3d_class_names:
            raise ValueError(
                f"seg3d_class_names {self.seg3d_class_names} must start with det3d_class_names "
                f"{self.det3d_class_names}, a detection class and its segmentation class share "
                "one index."
            )
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must name each scored detection class once.")
        unknown = sorted(set(self.class_names) - set(self.det3d_class_names))
        if unknown:
            raise ValueError(f"class_names {unknown} are not detection classes.")
        self.scored_labels: dict[int, str] = {
            self.det3d_class_names.index(name): name for name in self.class_names
        }

    def _credit(self, k: int, n: int) -> float:
        """Credit a box earns for ``k`` correct points out of its ``n`` own points.

        With ``s(x) = x / (x + h)`` the credit is ``s(k) / s(n)``. Saturating means the
        first points matter most: finding an object at all is what the score rewards,
        segmenting all of it only completes the credit. ``h`` is the count earning half
        the existence credit.

        Args:
            k: Interior points of the box predicted as its class.
            n: Interior points of the box carrying its class as target.

        Returns:
            The credit in ``[0, 1]``.
        """

        def saturate(x: float) -> float:
            return x / (x + self.half_saturation)

        return saturate(k) / saturate(n)

    def new_statistics(self, view: PointClassView) -> PartialDetectionStatistics:
        """Build the credits of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            One empty credit list per scored detection label.

        Raises:
            ValueError: If the view is not the segmentation taxonomy the metric was
                configured for.
        """
        if view.class_names != self.seg3d_class_names:
            raise ValueError(
                "PartialDetection3DScore was configured for segmentation classes "
                f"{self.seg3d_class_names} but the suite provides {view.class_names}, "
                "the shared class index would score the wrong index space."
            )
        return PartialDetectionStatistics(credits={label: [] for label in self.scored_labels})

    def add_frame(
        self, statistics: PartialDetectionStatistics, frame: FramePoints, view: PointClassView
    ) -> None:
        """Add the credit of every scored box of one frame.

        Args:
            statistics: Empty credits, as ``new_statistics`` built them.
            frame: Points and boxes of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        scored_labels = np.array(list(statistics.credits), dtype=np.int64)
        box_labels = np.asarray(frame.gt_box_labels)
        scored_boxes = np.isin(box_labels, scored_labels)
        if not scored_boxes.any():
            return
        valid = valid_point_mask(frame, view.num_classes, view.ignore_index)
        if not valid.any():
            statistics.skipped += int(scored_boxes.sum())
            return
        for label in np.unique(box_labels[scored_boxes]).tolist():
            # Only the object's own returns are scored. A box reaches the ground,
            # so counting every interior point would let ground returns dilute the
            # credit, and counting every interior point predicted as the box class
            # would let ground returns mispredicted as the object inflate it.
            # The detection class and its segmentation class share the index, so
            # the points carrying the class as target are picked once per frame and
            # every box of the class is tested against those alone, a small part
            # of the frame.
            own = np.flatnonzero(valid & (frame.target == label))
            coord = frame.coord[own][:, :3].astype(np.float64)
            correct_point = frame.pred[own] == label
            for box in frame.gt_boxes[box_labels == label]:
                # Rectangular prefilter at the footprint's circumradius, then the
                # exact yaw-aware test on the candidates only. Tiny epsilon: box is
                # float32, the coordinates float64, so a corner point can otherwise
                # land about 1e-7 outside the circumradius (the exact test still
                # gates).
                radius = float(np.linalg.norm(box[3:5])) / 2.0 * (1.0 + 1e-9)
                center = box[:2].astype(np.float64)
                in_bounding_square = (np.abs(coord[:, 0] - center[0]) <= radius) & (
                    np.abs(coord[:, 1] - center[1]) <= radius
                )
                candidates = np.flatnonzero(in_bounding_square)
                if candidates.shape[0]:
                    inside = candidates[points_in_rotated_box(coord[candidates], box)]
                else:
                    inside = candidates
                n = int(inside.shape[0])
                if n < self.min_points:
                    statistics.skipped += 1
                    continue
                correct = int(np.sum(correct_point[inside]))
                statistics.credits[label].append(self._credit(correct, n))

    def report(self, statistics: PartialDetectionStatistics, view: PointClassView) -> MetricReport:
        """Mean per-instance credit per detection class, over small-object boxes.

        Args:
            statistics: Credits of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """
        report = MetricReport()
        report.record("pd_skipped_low_point_boxes", float(statistics.skipped))
        per_class_means: list[float] = []
        for label, values in statistics.credits.items():
            name = self.scored_labels[label]
            if not values:
                report.record(f"pd_score_{name}", float("nan"))
                continue
            mean_credit = float(np.mean(values))
            report.record(f"pd_score_{name}", mean_credit)
            per_class_means.append(mean_credit)
        report.record("mpd_score", mean_valid(per_class_means))
        return report
