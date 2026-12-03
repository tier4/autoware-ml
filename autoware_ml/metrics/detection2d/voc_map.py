# Copyright (c) OpenMMLab. All rights reserved.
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

"""Pascal VOC mean average precision of 2D detection.

Ported from the ``VOCMetric`` and ``eval_map`` of mmdet 3.3.0, the metric AWML reports for its
2D detectors:
https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/evaluation/metrics/voc_metric.py,
https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/evaluation/functional/mean_ap.py
and https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/evaluation/functional/bbox_overlaps.py.
"""

from __future__ import annotations

from jaxtyping import Bool, Float32, Float64
import numpy as np

from autoware_ml.metrics.base import EvalStage, Metric, MetricFilter
from autoware_ml.metrics.detection2d.suite import Detection2DState
from autoware_ml.metrics.detection3d.naming import label_metric_name
from autoware_ml.metrics.report import MetricReport
from autoware_ml.types.metrics import VOCAveragingMode


class VOCMeanAP(Metric[Detection2DState]):
    """Pascal VOC mAP: the AP of every class at every IoU threshold, averaged.

    A prediction matches the unclaimed ground truth box of its class it overlaps most, by
    descending score, when that IoU reaches the threshold. The AP of a class is the area under
    its precision-recall curve, by the 11 points of VOC 2007 or exactly. A class without a
    ground truth box is left out of the mean, as ``VOCMetric`` leaves it out, and gets no
    per-class key.

    The overlaps keep the legacy pixel convention of ``VOCMetric``: a box spans
    ``x_max - x_min + 1`` pixels, so the boxes must be in original-image pixels for the
    numbers to match AWML's. Every step keeps the dtypes of mmdet: float32 overlaps,
    precisions and APs, and float64 recalls, which the 11-point AP compares with the thresholds
    of ``np.arange(0, 1.001, 0.1)``. A recall of exactly 0.3 therefore misses the threshold
    0.30000000000000004, as it does in mmdet. Ground truth boxes flagged as difficult or
    ignored are not supported: every ground truth box counts.

    It reports ``mAP``, the mean over classes and thresholds, and ``mAP_<class>``. Test also
    reports, per threshold, ``AP<threshold>`` and ``AP<threshold>_<class>`` (``AP50``,
    ``AP50_car``), and ``gt_count_<class>``.
    """

    def __init__(
        self,
        iou_thresholds: tuple[float, ...] = (0.5,),
        averaging: VOCAveragingMode | str = VOCAveragingMode.ELEVEN_POINTS,
        stages: tuple[str, ...] | list[str] = ("val", "test"),
        filter: MetricFilter | None = None,
    ) -> None:
        """Validate the IoU thresholds.

        The defaults are those of ``VOCMetric``.

        Args:
            iou_thresholds: IoU thresholds a match needs, the AP is averaged over them.
            averaging: How the AP integrates the precision-recall curve.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`. The 2D detection suite
                refuses any.

        Raises:
            ValueError: If no threshold is given, one leaves (0, 1], or two give the same
                ``AP<threshold>`` key.
        """
        super().__init__(stages, filter=filter)
        self.iou_thresholds = tuple(float(threshold) for threshold in iou_thresholds)
        if not self.iou_thresholds or not all(0.0 < t <= 1.0 for t in self.iou_thresholds):
            raise ValueError(
                f"iou_thresholds must be one or more values in (0, 1], got {iou_thresholds}."
            )
        tokens = [self._threshold_token(threshold) for threshold in self.iou_thresholds]
        if len(set(tokens)) != len(tokens):
            raise ValueError(
                f"iou_thresholds {iou_thresholds} give the keys {tokens}, two of them the same."
            )
        self.averaging = VOCAveragingMode(averaging)

    def evaluate(self, state: Detection2DState, stage: EvalStage) -> MetricReport:
        """Compute the VOC mAP of the accumulated images.

        Args:
            state: Predictions and ground truth of every accumulated image.
            stage: Evaluation stage requesting the metrics.

        Returns:
            This metric's report. ``mAP`` is NaN when no class has a ground truth box, where
            ``VOCMetric`` reports 0, so the monitored key always exists without being mistaken
            for a score.
        """
        report = MetricReport()
        aps: dict[int, list[float]] = {}
        gt_counts: dict[int, int] = {}
        for label in range(len(state.class_names)):
            for threshold in self.iou_thresholds:
                ap, num_gts = self.class_average_precision(state, label, threshold)
                if num_gts > 0:
                    aps.setdefault(label, []).append(ap)
                    gt_counts[label] = num_gts
        if not aps:
            report.record("mAP", float("nan"))
            return report

        # Per threshold in float32, as mmdet averages its float32 per-class APs, then over the
        # thresholds, as VOCMetric does.
        threshold_maps = [
            float(np.array([class_aps[index] for class_aps in aps.values()], np.float32).mean())
            for index in range(len(self.iou_thresholds))
        ]
        report.record("mAP", float(np.mean(threshold_maps)))
        for label, class_aps in aps.items():
            name = label_metric_name(label, state.class_names)
            report.record(f"mAP_{name}", float(np.array(class_aps, dtype=np.float32).mean()))
        if stage is EvalStage.VAL:
            return report

        for index, threshold in enumerate(self.iou_thresholds):
            token = self._threshold_token(threshold)
            report.record(token, threshold_maps[index])
            for label, class_aps in aps.items():
                name = label_metric_name(label, state.class_names)
                report.record(f"{token}_{name}", class_aps[index])
        for label, num_gts in gt_counts.items():
            report.record(f"gt_count_{label_metric_name(label, state.class_names)}", float(num_gts))
        return report

    def class_average_precision(
        self, state: Detection2DState, label: int, iou_threshold: float
    ) -> tuple[float, int]:
        """Compute the AP of one class over every image.

        Args:
            state: Predictions and ground truth of every accumulated image.
            label: Class to evaluate.
            iou_threshold: IoU a match needs.

        Returns:
            The AP of the class and its number of ground truth boxes.
        """
        true_positives, false_positives, scores = [], [], []
        num_gts = 0
        for pred_bboxes, pred_scores, pred_labels, gt_bboxes, gt_labels in zip(
            state.pred_bboxes,
            state.pred_scores,
            state.pred_labels,
            state.gt_bboxes,
            state.gt_labels,
            strict=True,
        ):
            is_class = pred_labels == label
            class_scores = pred_scores[is_class]
            class_gts = gt_bboxes[gt_labels == label]
            num_gts += class_gts.shape[0]
            true_positive = self.match_image(
                pred_bboxes[is_class], class_scores, class_gts, iou_threshold
            )
            true_positives.append(true_positive.astype(np.float32))
            false_positives.append((~true_positive).astype(np.float32))
            scores.append(class_scores)

        if not scores:
            # No image: the class has no ground truth, so the mean leaves it out.
            return 0.0, 0
        order = np.argsort(-np.concatenate(scores))
        true_positive_count = np.cumsum(np.concatenate(true_positives)[order])
        false_positive_count = np.cumsum(np.concatenate(false_positives)[order])
        eps = np.finfo(np.float32).eps
        # An int array over a float32 scalar, as in mmdet, which makes the recalls float64.
        recalls = true_positive_count / np.maximum(np.array([num_gts]), eps)
        precisions = true_positive_count / np.maximum(
            true_positive_count + false_positive_count, eps
        )
        return self.average_precision(recalls, precisions), num_gts

    @staticmethod
    def _threshold_token(threshold: float) -> str:
        """Name the AP of an IoU threshold, ``AP50`` for 0.5.

        Args:
            threshold: IoU threshold.

        Returns:
            The key of its AP, the threshold in hundredths rounded to the nearest.
        """
        return f"AP{round(threshold * 100):02d}"

    @staticmethod
    def match_image(
        pred_bboxes: Float32[np.ndarray, "num_preds 4"],
        pred_scores: Float32[np.ndarray, " num_preds"],
        gt_bboxes: Float32[np.ndarray, "num_gts 4"],
        iou_threshold: float,
    ) -> Bool[np.ndarray, " num_preds"]:
        """Flag the predictions of one class in one image as true positives.

        Args:
            pred_bboxes: Predicted boxes of the class.
            pred_scores: Score of every predicted box.
            gt_bboxes: Ground truth boxes of the class.
            iou_threshold: IoU a match needs.

        Returns:
            Whether every prediction, in input order, matches a ground truth box. The others
            are false positives.
        """
        true_positive = np.zeros(pred_bboxes.shape[0], dtype=bool)
        if gt_bboxes.shape[0] == 0 or pred_bboxes.shape[0] == 0:
            return true_positive
        ious = VOCMeanAP.legacy_overlaps(pred_bboxes, gt_bboxes)
        best_ious, best_gts = ious.max(axis=1), ious.argmax(axis=1)
        claimed = np.zeros(gt_bboxes.shape[0], dtype=bool)
        for index in np.argsort(-pred_scores):
            if best_ious[index] >= iou_threshold and not claimed[best_gts[index]]:
                claimed[best_gts[index]] = True
                true_positive[index] = True
        return true_positive

    @staticmethod
    def legacy_overlaps(
        bboxes1: Float32[np.ndarray, "num_boxes1 4"],
        bboxes2: Float32[np.ndarray, "num_boxes2 4"],
    ) -> Float32[np.ndarray, "num_boxes1 num_boxes2"]:
        """Compute the pairwise IoU in the legacy pixel convention, in float32.

        ``BaseBBoxes2D.iou`` is not reused: it spans ``x_max - x_min`` pixels. mmdet loops over
        the shorter side of the pairs, which gives the same values, as every operation of a
        pair is symmetric.

        Args:
            bboxes1: Boxes, ``(x_min, y_min, x_max, y_max)``.
            bboxes2: Boxes, ``(x_min, y_min, x_max, y_max)``.

        Returns:
            The IoU of every pair.
        """
        ious = np.zeros((bboxes1.shape[0], bboxes2.shape[0]), dtype=np.float32)
        area1 = (bboxes1[:, 2] - bboxes1[:, 0] + 1) * (bboxes1[:, 3] - bboxes1[:, 1] + 1)
        area2 = (bboxes2[:, 2] - bboxes2[:, 0] + 1) * (bboxes2[:, 3] - bboxes2[:, 1] + 1)
        for index in range(bboxes1.shape[0]):
            x_start = np.maximum(bboxes1[index, 0], bboxes2[:, 0])
            y_start = np.maximum(bboxes1[index, 1], bboxes2[:, 1])
            x_end = np.minimum(bboxes1[index, 2], bboxes2[:, 2])
            y_end = np.minimum(bboxes1[index, 3], bboxes2[:, 3])
            overlap = np.maximum(x_end - x_start + 1, 0) * np.maximum(y_end - y_start + 1, 0)
            ious[index, :] = overlap / np.maximum(area1[index] + area2 - overlap, 1e-6)
        return ious

    def average_precision(
        self,
        recalls: Float64[np.ndarray, " num_preds"],
        precisions: Float32[np.ndarray, " num_preds"],
    ) -> float:
        """Integrate a precision-recall curve.

        Args:
            recalls: Recall after every prediction, by descending score.
            precisions: Precision after every prediction, by descending score.

        Returns:
            The average precision.
        """
        if self.averaging is VOCAveragingMode.ELEVEN_POINTS:
            # mmdet accumulates the AP in a float32 array.
            ap = np.zeros(1, dtype=np.float32)
            for threshold in np.arange(0, 1 + 1e-3, 0.1):
                reached = precisions[recalls >= threshold]
                ap += reached.max() if reached.size > 0 else 0
            ap /= 11
            return float(ap[0])
        recall_points = np.concatenate(([0.0], recalls, [1.0]))
        precision_envelope = np.concatenate(([0.0], precisions, [0.0]))
        for index in range(precision_envelope.size - 1, 0, -1):
            precision_envelope[index - 1] = max(
                precision_envelope[index - 1], precision_envelope[index]
            )
        steps = np.where(recall_points[1:] != recall_points[:-1])[0]
        area = np.sum(
            (recall_points[steps + 1] - recall_points[steps]) * precision_envelope[steps + 1]
        )
        return float(np.float32(area))
