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

"""Unit tests for the point cloud segmentation suite and its components.

The suite and every point-level metric are exercised on hand-built frames, so the
spatial math (boundary detection, clustering) and the suite's bookkeeping are
pinned without a model or GPU.
"""

from __future__ import annotations

import dataclasses
import os
import threading
import unittest
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from unittest import mock

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import torch

from autoware_ml.geometry.utils import points_in_rotated_box
from autoware_ml.metrics.base import IDENTITY, EvalStage, MetricRange
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.segmentation3d.calibration import CalibrationError
from autoware_ml.metrics.segmentation3d.confident_error import ConfidentErrorRate
from autoware_ml.metrics.segmentation3d.entropy_auroc import UncertaintyUsefulness, binned_auroc
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.partial_detection3d import PartialDetection3DScore
from autoware_ml.metrics.segmentation3d.tolerant_error import NeighbourhoodTolerantErrorRate
from autoware_ml.metrics.segmentation3d import point_cloud
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    PointCloudSeg3DState,
    Segmentation3DPointCloudMetricSuite,
    add_statistics,
    confidence,
    normalized_entropy,
)
from autoware_ml.metrics.segmentation3d.spatial import (
    _prefilter_cells,
    cluster_counts,
    cluster_sizes,
    tolerant_error_mask,
)
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.tests.eval_output_fixtures import (
    AddedFrameCounter,
    FailingFrameMetric,
    LargestFrameMetric,
    RawPointsReader,
    SlowFrameOrderRecorder,
    WorkerKillingMetric,
    segmentation_eval_output,
    segmentation_frame,
)

CLASS_NAMES = ("road", "obstacle")
# The partial detection score joins the taxonomies by a shared prefix: one
# detection class, and a segmentation taxonomy that starts with it.
DET3D_CLASS_NAMES = ("ped",)
SEG3D_CLASS_NAMES = ("ped", "road")


def _scores_for(pred, confidence: float, num_classes: int = 2) -> np.ndarray:
    """Softmax rows whose argmax is ``pred`` at the given max probability."""
    rest = (1.0 - confidence) / (num_classes - 1)
    scores = np.full((len(pred), num_classes), rest, dtype=np.float64)
    scores[np.arange(len(pred)), np.array(pred)] = confidence
    return scores


def _frame(xs, target, pred, num_classes: int = 2, scores=None) -> FramePoints:
    coord = np.array([[float(x), 0.0, 0.0] for x in xs], dtype=np.float64)
    if scores is None:
        scores = np.full((len(xs), num_classes), 1.0 / num_classes, dtype=np.float64)
    return FramePoints(
        coord=coord,
        pred=np.array(pred, dtype=np.int64),
        target=np.array(target, dtype=np.int64),
        confidence=confidence(scores),
        entropy=normalized_entropy(scores),
        gt_boxes=np.zeros((0, 7), dtype=np.float64),
        gt_box_labels=np.zeros((0,), dtype=np.int64),
    )


def _state(frames, class_names=CLASS_NAMES) -> PointCloudSeg3DState:
    return PointCloudSeg3DState(
        frames, num_classes=2, ignore_index=-1, class_names=class_names, num_frames=len(frames)
    )


def test_error_clusters_merges_nearby_errors_into_one() -> None:
    # Ten points, the first three misclassified and adjacent -> one error cluster.
    target = [0] * 10
    pred = [1, 1, 1] + [0] * 7
    out = ErrorClusters(cluster_radius=1.5).evaluate(
        _state([_frame(range(10), target, pred)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="error_rate")) == pytest.approx(3.0 / 10.0)
    assert out.metric_value(MetricKey(name="error_cluster_count")) == pytest.approx(1.0)


def test_error_clusters_counts_singleton_error() -> None:
    # A lone misclassified point counts as one cluster (default min size 1),
    # the same penalty as a dense blob, both cause one emergency stop.
    target = [0] * 10
    pred = [1] + [0] * 9  # points are 1 m apart, radius 0.5 keeps it isolated
    out = ErrorClusters(cluster_radius=0.5).evaluate(
        _state([_frame(range(10), target, pred)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="error_cluster_count")) == pytest.approx(1.0)


def test_error_clusters_clean_prediction() -> None:
    target = [0] * 10
    out = ErrorClusters().evaluate(_state([_frame(range(10), target, target)]), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="error_rate")) == pytest.approx(0.0)
    assert out.metric_value(MetricKey(name="error_cluster_count")) == pytest.approx(0.0)


def test_suite_adds_frames_and_runs_components() -> None:
    target = [0] * 5 + [1] * 5
    suite = Segmentation3DPointCloudMetricSuite(
        components=[
            ErrorClusters(stages=["test"]),
            NeighbourhoodTolerantErrorRate(stages=["test"]),
        ],
        num_classes=2,
        class_names=CLASS_NAMES,
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.tensor([[float(x), 0.0, 0.0] for x in range(10)]),
                    pred=torch.tensor(target),
                    target=torch.tensor(target),
                    scores=torch.full((10, 2), 0.5),
                )
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    assert MetricKey(name="error_rate") in report.metric_names()
    assert MetricKey(name="tolerant_error_rate") in report.metric_names()
    assert report.metric_value(MetricKey(name="error_rate")) == pytest.approx(0.0)


def test_suite_frame_count_counts_every_updated_frame() -> None:
    suite = Segmentation3DPointCloudMetricSuite(
        components=[FrameCount(stages=["test"])],
        num_classes=2,
        class_names=CLASS_NAMES,
    )
    frame = segmentation_frame(
        coord=torch.tensor([[1.0, 0.0, 0.0]]),
        pred=torch.tensor([0]),
        target=torch.tensor([0]),
        scores=torch.full((1, 2), 0.5),
    )
    suite.update(segmentation_eval_output([frame, frame]))
    suite.update(segmentation_eval_output([frame]))

    report = suite.result(EvalStage.TEST)

    assert report.metric_value(MetricKey(name="num_frames")) == 3.0
    # The count is range-invariant: reported once per slice, not per window.
    assert MetricKey(name="num_frames", range_suffix="50m_90m") not in report.metric_names()


def test_suite_demands_boxes_for_box_reading_components() -> None:
    # A frame without detection ground truth is a miswired experiment when a
    # component reads boxes, empty tensors are the explicit no-objects form.
    suite = Segmentation3DPointCloudMetricSuite(
        components=[
            PartialDetection3DScore(
                det3d_class_names=DET3D_CLASS_NAMES,
                seg3d_class_names=SEG3D_CLASS_NAMES,
                class_names=("ped",),
                stages=["test"],
            )
        ],
        num_classes=2,
        class_names=SEG3D_CLASS_NAMES,
    )
    without_boxes = segmentation_frame(
        coord=torch.tensor([[0.0, 0.0, 0.0]]),
        pred=torch.tensor([0]),
        target=torch.tensor([0]),
        scores=torch.full((1, 2), 0.5),
    )
    with pytest.raises(ValueError, match="gt_boxes and gt_box_labels"):
        suite.update(segmentation_eval_output([without_boxes]))
    with_empty_boxes = segmentation_frame(
        coord=torch.tensor([[0.0, 0.0, 0.0]]),
        pred=torch.tensor([0]),
        target=torch.tensor([0]),
        scores=torch.full((1, 2), 0.5),
        gt_boxes=torch.zeros((0, 7)),
        gt_box_labels=torch.zeros((0,), dtype=torch.long),
    )
    suite.update(segmentation_eval_output([with_empty_boxes]))


def test_calibration_error_zero_when_confidence_matches_accuracy() -> None:
    # All correct at 100% confidence -> perfectly calibrated -> ECE 0.
    target = [0, 0, 1, 1]
    scores = _scores_for(target, confidence=1.0)
    out = CalibrationError(num_bins=10).evaluate(
        _state([_frame([0, 1, 2, 3], target, target, scores=scores)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="ece")) == pytest.approx(0.0)


def test_calibration_error_penalizes_overconfident_mistakes() -> None:
    # Predicts confidently (95%) but is wrong half the time -> large ECE.
    target = [0, 0, 1, 1]
    pred = [0, 0, 0, 0]
    scores = _scores_for(pred, confidence=0.95)
    out = CalibrationError(num_bins=10).evaluate(
        _state([_frame([0, 1, 2, 3], target, pred, scores=scores)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="ece")) > 0.4


def test_entropy_auroc_perfect_separation() -> None:
    # Wrong points get high entropy (uniform), correct points get low entropy.
    target = [0, 0, 1, 1]
    pred = [0, 0, 0, 0]  # last two wrong
    scores = np.array([[0.99, 0.01], [0.99, 0.01], [0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    out = UncertaintyUsefulness().evaluate(
        _state([_frame([0, 1, 2, 3], target, pred, scores=scores)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="entropy_auroc")) == pytest.approx(1.0)


def test_confident_error_rate_flags_confident_mistakes() -> None:
    # Two misclassified points at high confidence (low entropy) -> all errors confident.
    target = [0, 0, 0, 0]
    pred = [1, 1, 0, 0]
    scores = _scores_for(pred, confidence=0.99)
    out = ConfidentErrorRate(entropy_threshold=0.3).evaluate(
        _state([_frame([0, 1, 2, 3], target, pred, scores=scores)]), EvalStage.TEST
    )
    assert out.metric_value(MetricKey(name="confident_error_rate")) == pytest.approx(1.0)
    assert out.metric_value(MetricKey(name="confident_error_count")) == pytest.approx(2.0)


def test_tolerant_error_forgives_correct_neighbour() -> None:
    # Point 0 (x=0) is wrong (pred 1, GT 0), point 1 (x=1) predicts 0 = point 0's true class.
    frame = _frame([0, 1], target=[0, 0], pred=[1, 0])
    state = _state([frame])
    # radius reaches the correct-class neighbour -> the wrong point is tolerated
    seen = NeighbourhoodTolerantErrorRate(radius=1.5).evaluate(state, EvalStage.TEST)
    assert seen.metric_value(MetricKey(name="tolerant_error_rate")) == pytest.approx(0.0)
    assert seen.metric_value(MetricKey(name="tolerant_error_count")) == pytest.approx(0.0)
    # radius too small to see it -> the wrong point survives as an error
    unseen = NeighbourhoodTolerantErrorRate(radius=0.5).evaluate(state, EvalStage.TEST)
    assert unseen.metric_value(MetricKey(name="tolerant_error_rate")) == pytest.approx(0.5)
    assert unseen.metric_value(MetricKey(name="tolerant_error_count")) == pytest.approx(1.0)


def test_tolerant_error_radius_zero_is_strict_error_rate() -> None:
    frame = _frame([0, 1], target=[0, 0], pred=[1, 0])
    out = NeighbourhoodTolerantErrorRate(radius=0.0).evaluate(_state([frame]), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="tolerant_error_rate")) == pytest.approx(
        0.5
    )  # one wrong of two, no tolerance


def test_tolerant_error_emits_global_and_per_class() -> None:
    # Points far apart (no neighbour rescue): road (class 0) has 1 wrong of 2,
    # obstacle (class 1) 0 of 2. Both global and every class are logged.
    frame = _frame([0, 10, 20, 30], target=[0, 0, 1, 1], pred=[1, 0, 1, 1])
    out = NeighbourhoodTolerantErrorRate(radius=0.5).evaluate(_state([frame]), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="tolerant_error_rate")) == pytest.approx(0.25)
    assert out.metric_value(MetricKey(name="tolerant_error_rate_road")) == pytest.approx(0.5)
    assert out.metric_value(MetricKey(name="tolerant_error_rate_obstacle")) == pytest.approx(0.0)


def test_error_clusters_emits_global_and_per_class() -> None:
    # Road: 2 adjacent wrong points -> one cluster, obstacle points all correct.
    frame = _frame([0, 1, 20, 30], target=[0, 0, 1, 1], pred=[1, 1, 1, 1])
    out = ErrorClusters(cluster_radius=1.5).evaluate(_state([frame]), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="error_rate")) == pytest.approx(0.5)
    assert out.metric_value(MetricKey(name="error_rate_road")) == pytest.approx(1.0)
    assert out.metric_value(MetricKey(name="error_cluster_count_road")) == pytest.approx(1.0)
    assert out.metric_value(MetricKey(name="error_rate_obstacle")) == pytest.approx(0.0)
    assert out.metric_value(MetricKey(name="error_cluster_count_obstacle")) == pytest.approx(0.0)


def test_partial_detection3d_credit_landmarks() -> None:
    # One box (det class 0, the shared index) containing 4 points, 1 correct -> credit ~0.5.
    coord = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, 0.0]])
    scores = np.full((4, 2), 0.5)
    frame = FramePoints(
        coord=coord,
        pred=np.array([0, 1, 1, 1], dtype=np.int64),
        target=np.array([0, 0, 0, 0], dtype=np.int64),
        confidence=confidence(scores),
        entropy=normalized_entropy(scores),
        gt_boxes=np.array([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]], dtype=np.float64),
        gt_box_labels=np.array([0], dtype=np.int64),
    )
    out = PartialDetection3DScore(
        det3d_class_names=DET3D_CLASS_NAMES,
        seg3d_class_names=SEG3D_CLASS_NAMES,
        class_names=("ped",),
    ).evaluate(_state([frame], SEG3D_CLASS_NAMES), EvalStage.TEST)
    # s(1)/s(4) with h=1 -> (1/2)/(4/5) = 0.625
    assert out.metric_value(MetricKey(name="pd_score_ped")) == pytest.approx(0.625)
    assert out.metric_value(MetricKey(name="pd_skipped_low_point_boxes")) == pytest.approx(0.0)


def test_partial_detection3d_ignores_points_outside_the_box_height() -> None:
    # A return from an object above the box shares its footprint but is not the
    # annotated object's point, so it must change neither n nor the credit.
    coord = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 5.0]]
    )
    scores = np.full((5, 2), 0.5)
    frame = FramePoints(
        coord=coord,
        pred=np.array([0, 1, 1, 1, 0], dtype=np.int64),
        target=np.array([0, 0, 0, 0, 0], dtype=np.int64),
        confidence=confidence(scores),
        entropy=normalized_entropy(scores),
        gt_boxes=np.array([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]], dtype=np.float64),
        gt_box_labels=np.array([0], dtype=np.int64),
    )
    out = PartialDetection3DScore(
        det3d_class_names=DET3D_CLASS_NAMES,
        seg3d_class_names=SEG3D_CLASS_NAMES,
        class_names=("ped",),
    ).evaluate(_state([frame], SEG3D_CLASS_NAMES), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="pd_score_ped")) == pytest.approx(0.625)


def test_partial_detection3d_scores_only_the_objects_own_points() -> None:
    # A pedestrian box reaches the ground, so ground returns share its footprint. They
    # carry the ground target, so neither the count nor the credit may see them: all
    # four pedestrian points correct is a full credit, whatever the ground does.
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.3, 0.3, -0.9],
            [-0.3, -0.3, -0.9],
        ]
    )
    scores = np.full((6, 2), 0.5)
    frame = FramePoints(
        coord=coord,
        pred=np.array([0, 0, 0, 0, 1, 1], dtype=np.int64),
        target=np.array([0, 0, 0, 0, 1, 1], dtype=np.int64),
        confidence=confidence(scores),
        entropy=normalized_entropy(scores),
        gt_boxes=np.array([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]], dtype=np.float64),
        gt_box_labels=np.array([0], dtype=np.int64),
    )
    out = PartialDetection3DScore(
        det3d_class_names=DET3D_CLASS_NAMES,
        seg3d_class_names=SEG3D_CLASS_NAMES,
        class_names=("ped",),
    ).evaluate(_state([frame], SEG3D_CLASS_NAMES), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="pd_score_ped")) == pytest.approx(1.0)


def test_partial_detection3d_does_not_credit_ground_predicted_as_the_object() -> None:
    # None of the pedestrian's own points were found, and the ground inside the box was
    # mispredicted as pedestrian. The box scores zero, the ground cannot stand in for it.
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.3, 0.3, -0.9],
            [-0.3, -0.3, -0.9],
        ]
    )
    scores = np.full((4, 2), 0.5)
    frame = FramePoints(
        coord=coord,
        pred=np.array([1, 1, 0, 0], dtype=np.int64),
        target=np.array([0, 0, 1, 1], dtype=np.int64),
        confidence=confidence(scores),
        entropy=normalized_entropy(scores),
        gt_boxes=np.array([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]], dtype=np.float64),
        gt_box_labels=np.array([0], dtype=np.int64),
    )
    out = PartialDetection3DScore(
        det3d_class_names=DET3D_CLASS_NAMES,
        seg3d_class_names=SEG3D_CLASS_NAMES,
        class_names=("ped",),
    ).evaluate(_state([frame], SEG3D_CLASS_NAMES), EvalStage.TEST)
    assert out.metric_value(MetricKey(name="pd_score_ped")) == pytest.approx(0.0)


def test_partial_detection3d_rejects_non_positive_half_saturation() -> None:
    # h = 0 divides by zero for a box without a single correct point.
    with pytest.raises(ValueError, match="half_saturation"):
        PartialDetection3DScore(
            det3d_class_names=DET3D_CLASS_NAMES,
            seg3d_class_names=SEG3D_CLASS_NAMES,
            class_names=("ped",),
            half_saturation=0.0,
        )


def test_partial_detection3d_rejects_mismatched_class_space() -> None:
    # A grouped suite folds labels into another index space, the shared index
    # must refuse to score it rather than hit the wrong classes.
    frame = _frame([0, 1], target=[0, 0], pred=[0, 0])
    metric = PartialDetection3DScore(
        det3d_class_names=DET3D_CLASS_NAMES,
        seg3d_class_names=SEG3D_CLASS_NAMES,
        class_names=("ped",),
    )
    with pytest.raises(ValueError, match="index space"):
        metric.evaluate(_state([frame]), EvalStage.TEST)


def test_partial_detection3d_requires_the_shared_taxonomy_prefix() -> None:
    # The score relies on a detection class and its segmentation class sharing an
    # index, so a segmentation taxonomy that does not start with the detection one
    # is refused up front, and so is a scored class the detection taxonomy lacks.
    with pytest.raises(ValueError, match="must start with"):
        PartialDetection3DScore(
            det3d_class_names=("ped",), seg3d_class_names=("road", "ped"), class_names=("ped",)
        )
    with pytest.raises(ValueError, match="not detection classes"):
        PartialDetection3DScore(
            det3d_class_names=DET3D_CLASS_NAMES,
            seg3d_class_names=SEG3D_CLASS_NAMES,
            class_names=("car",),
        )


class TestPointCloudSuiteClassNames(unittest.TestCase):
    """Unit tests for the class names the point cloud suite accepts."""

    def test_class_names_of_the_wrong_length_are_rejected(self) -> None:
        """
        Input: a suite of four classes built with one name, and with five names.
        Expected: too few names would emit error_rate_car next to error_rate_class_1, so both
        fail when the suite is built.
        Check: ValueError naming class_names for both lengths.
        """
        wrong_names = {
            "too_few": ("car",),
            "too_many": ("car", "truck", "road", "sidewalk", "pole"),
        }
        for name, class_names in wrong_names.items():
            with self.subTest(names=name):
                with self.assertRaisesRegex(ValueError, "class_names names"):
                    Segmentation3DPointCloudMetricSuite(
                        components=[ErrorClusters(stages=["test"])],
                        num_classes=4,
                        class_names=class_names,
                    )

    def test_suite_without_class_names_is_built(self) -> None:
        """
        Input: a suite of four classes built without names.
        Expected: None stays valid and leaves the keys to the index fallback.
        Check: the suite holds no names.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"])], num_classes=4
        )
        self.assertIsNone(suite.class_names)


class TestPartialDetection3DScoreOnManyBoxes(unittest.TestCase):
    """Tests the partial detection score on frames with many boxes of several classes."""

    DET3D_NAMES = ("ped", "cone", "car")
    SEG3D_NAMES = ("ped", "cone", "car", "road")

    def _random_frame(self, seed: int) -> FramePoints:
        rng = np.random.default_rng(seed)
        num_points, num_boxes = 4000, 40
        coord = np.column_stack(
            [rng.uniform(-10.0, 10.0, (num_points, 2)), rng.uniform(-1.0, 1.0, num_points)]
        )
        boxes = np.column_stack(
            [
                rng.uniform(-9.0, 9.0, (num_boxes, 2)),
                rng.uniform(-0.5, 0.5, num_boxes),
                rng.uniform(0.5, 4.0, (num_boxes, 2)),
                rng.uniform(0.5, 2.0, num_boxes),
                rng.uniform(-np.pi, np.pi, num_boxes),
            ]
        ).astype(np.float32)
        return FramePoints(
            coord=coord,
            pred=rng.integers(0, 4, num_points),
            # -1 is the ignore index, so some points inside a box are not scored at all
            target=rng.integers(-1, 4, num_points),
            confidence=np.zeros(num_points, dtype=np.float32),
            entropy=np.zeros(num_points, dtype=np.float32),
            gt_boxes=boxes,
            gt_box_labels=rng.integers(0, 3, num_boxes),
        )

    def _state(self, frames: list[FramePoints]) -> PointCloudSeg3DState:
        return PointCloudSeg3DState(
            frames, num_classes=4, ignore_index=-1, class_names=self.SEG3D_NAMES, num_frames=1
        )

    def test_scores_equal_testing_every_box_against_every_point(self) -> None:
        """Test that the scores equal those of testing each box against the whole frame."""
        for seed in range(3):
            for min_points in (1, 4):
                with self.subTest(seed=seed, min_points=min_points):
                    frame = self._random_frame(seed)
                    out = PartialDetection3DScore(
                        det3d_class_names=self.DET3D_NAMES,
                        seg3d_class_names=self.SEG3D_NAMES,
                        class_names=("ped", "cone"),
                        min_points=min_points,
                    ).evaluate(self._state([frame]), EvalStage.TEST)

                    valid = frame.target >= 0
                    credits: dict[int, list[float]] = {0: [], 1: []}
                    skipped = 0
                    for box, label in zip(frame.gt_boxes, frame.gt_box_labels, strict=True):
                        if int(label) not in credits:
                            continue
                        own = valid & points_in_rotated_box(frame.coord, box)
                        own &= frame.target == label
                        n = int(own.sum())
                        if n < min_points:
                            skipped += 1
                            continue
                        k = int((frame.pred[own] == label).sum())
                        credits[int(label)].append((k / (k + 1.0)) / (n / (n + 1.0)))

                    self.assertGreater(min(len(values) for values in credits.values()), 3)
                    self.assertEqual(
                        out.metric_value(MetricKey(name="pd_skipped_low_point_boxes")),
                        float(skipped),
                    )
                    for label, name in ((0, "ped"), (1, "cone")):
                        self.assertAlmostEqual(
                            out.metric_value(MetricKey(name=f"pd_score_{name}")),
                            float(np.mean(credits[label])),
                            places=12,
                        )

    def test_skips_every_scored_box_of_a_frame_without_a_valid_point(self) -> None:
        """Test that a frame whose points are all ignored skips its scored boxes only."""
        frame = self._random_frame(0)
        ignored = FramePoints(
            coord=frame.coord,
            pred=frame.pred,
            target=np.full_like(frame.target, -1),
            confidence=frame.confidence,
            entropy=frame.entropy,
            gt_boxes=frame.gt_boxes,
            gt_box_labels=frame.gt_box_labels,
        )
        out = PartialDetection3DScore(
            det3d_class_names=self.DET3D_NAMES,
            seg3d_class_names=self.SEG3D_NAMES,
            class_names=("ped", "cone"),
        ).evaluate(self._state([ignored]), EvalStage.TEST)
        self.assertEqual(
            out.metric_value(MetricKey(name="pd_skipped_low_point_boxes")),
            float(np.sum(frame.gt_box_labels < 2)),
        )
        self.assertTrue(np.isnan(out.metric_value(MetricKey(name="mpd_score"))))


def test_tolerant_error_mask_equals_brute_force_reference() -> None:
    # The per-class nearest-neighbour formulation must reproduce the direct
    # definition: wrong, and no point predicted the true class within radius.
    rng = np.random.default_rng(3)
    coord = rng.uniform(-20, 20, (2000, 3))
    target = rng.integers(0, 3, 2000)
    pred = target.copy()
    flip = rng.random(2000) < 0.15
    pred[flip] = rng.integers(0, 3, int(flip.sum()))

    def _reference(radius: float) -> np.ndarray:
        wrong = pred != target
        mask = np.zeros(coord.shape[0], dtype=bool)
        for index in np.flatnonzero(wrong):
            distance = np.linalg.norm(coord - coord[index], axis=1)
            rescued = np.any((distance <= radius) & (pred == target[index]))
            mask[index] = not rescued
        return mask

    for radius in (0.0, 0.8, 3.0):
        np.testing.assert_array_equal(
            tolerant_error_mask(coord, pred, target, radius), _reference(radius)
        )


class TestTolerantErrorMask(unittest.TestCase):
    """Tests the neighbourhood rescue at and around its radius and with a stray point."""

    def test_rescues_at_exactly_the_radius(self) -> None:
        """Test that a candidate at the radius rescues and one a float step beyond does not.

        Input: two wrong points, each the other's only candidate of its true class, once
        exactly 0.25 m apart and once one float step further, with a 0.25 m radius.
        Expected: a candidate at exactly the radius rescues, as the counting query did, and
        one a step beyond does not.
        Check: no error at the radius, both points errors one step beyond it.
        """
        target = np.array([0, 1])
        pred = np.array([1, 0])
        at_radius = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
        beyond = np.array([[0.0, 0.0, 0.0], [np.nextafter(0.25, 1.0), 0.0, 0.0]])

        np.testing.assert_array_equal(
            tolerant_error_mask(at_radius, pred, target, 0.25), [False, False]
        )
        np.testing.assert_array_equal(tolerant_error_mask(beyond, pred, target, 0.25), [True, True])

    def test_rescues_pairs_on_either_side_of_a_cell_border(self) -> None:
        """Test that the ground grid keeps every candidate within the radius.

        Input: one correct point at the origin, which fixes the grid's origin, and 17
        pairs of wrong points, each point the other's only candidate within the radius,
        placed one 0.25 m radius apart along x, for a 0.25 m radius. The first point of a
        pair sits below the first cell border by 0.3 of a radius halved 0 to 16 times;
        the pairs lie 1 m apart in y.
        Expected: the two points of a pair sit in adjacent cells, so each rescues the
        other. A cell narrower than the radius by m puts a pair whose first point is
        between m and 2m of a radius below the border two cells apart, so halving
        steps catch every narrowing from 0.3 down to 2.3e-6 of a radius.
        Check: no point is an error.
        """
        radius = 0.25
        fractions = [1 - 0.3 * 2.0**-halvings for halvings in range(17)]
        coord = [[0.0, 0.0, 0.0]]
        for row, fraction in enumerate(fractions, start=1):
            y = 4 * radius * row
            coord += [[fraction * radius, y, 0.0], [fraction * radius + radius, y, 0.0]]
        target = np.array([2] + [0, 1] * len(fractions))
        pred = np.array([2] + [1, 0] * len(fractions))

        mask = tolerant_error_mask(np.array(coord), pred, target, radius)

        np.testing.assert_array_equal(mask, np.zeros(len(coord), dtype=bool))

    def test_matches_the_counting_query_within_rounding_of_the_radius(self) -> None:
        """Test that the rescue matches the counting query within rounding of the radius.

        Input: 20,000 pairs of wrong points, each point the other's candidate, spread over
        200 m, with the two points of a pair a radius apart give or take up to four float
        steps in a random direction, for a 1 m radius.
        Expected: every pair whose distance rounds to within the radius is rescued exactly
        as the previous counting query (``query_ball_point``) rescued it, so the distance
        check must use the query's own arithmetic.
        Check: the mask equals the counting query's mask, and the pairs include both
        points that are rescued and points that are not.
        """
        rng = np.random.default_rng(7)
        radius, pairs = 1.0, 20_000
        first = rng.uniform(-100.0, 100.0, (pairs, 3))
        direction = rng.normal(size=(pairs, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        steps = rng.integers(-4, 5, pairs) * np.finfo(np.float64).eps
        second = first + direction * (radius * (1.0 + steps))[:, None]
        coord = np.concatenate([first, second])
        target = np.repeat([0, 1], pairs)
        pred = np.repeat([1, 0], pairs)

        expected = np.ones(2 * pairs, dtype=bool)
        for true_class in (0, 1):
            queries = np.flatnonzero(target == true_class)
            counts = cKDTree(coord[pred == true_class]).query_ball_point(
                coord[queries], r=radius, return_length=True
            )
            expected[queries[counts > 0]] = False
        self.assertTrue(expected.any() and not expected.all())

        np.testing.assert_array_equal(tolerant_error_mask(coord, pred, target, radius), expected)

    def test_ignores_a_point_far_from_the_scene(self) -> None:
        """Test that a point far from the scene changes no mask and rescues no one.

        Input: 600 random points with some errors, then the same points plus one correct
        point 1e9 m away, of a class no other point has.
        Expected: the stray point makes the candidate grid too large, so the search falls
        back to every candidate and still gives the same mask; the stray point rescues no
        one.
        Check: the 600 points alone get a grid and the stray point makes the search fall
        back; the mask of the 600 points is unchanged and the stray point is no error.
        """
        rng = np.random.default_rng(11)
        coord = rng.uniform(-5, 5, (600, 3))
        target = rng.integers(0, 4, 600)
        pred = np.where(rng.random(600) < 0.3, rng.integers(0, 4, 600), target)
        expected = tolerant_error_mask(coord, pred, target, 0.6)
        self.assertTrue(expected.any() and not expected.all())

        far = np.vstack([coord, [[1.0e9, 0.0, 0.0]]])
        mask = tolerant_error_mask(far, np.append(pred, 9), np.append(target, 9), 0.6)

        np.testing.assert_array_equal(mask[:600], expected)
        self.assertFalse(mask[600])
        self.assertIsNotNone(_prefilter_cells(coord[:, :2], 0.6)[0])
        self.assertIsNone(_prefilter_cells(far[:, :2], 0.6)[0])


class TestClusterCounts(unittest.TestCase):
    """Tests the cluster counts that share one neighbour search."""

    def test_equal_clustering_each_class_on_its_own(self) -> None:
        """
        Input: 1,500 points scattered around 40 random centres with five labels, for three
        seeds and a smallest cluster of 1 and 3 points, counted over six classes.
        Expected: one shared search gives the count of clustering all points and the count
        of clustering each class's points on their own; the sixth class, which has no
        points, has no cluster.
        Check: the whole count and every per-class count against ``cluster_sizes``.
        """
        for seed in range(3):
            for min_points in (1, 3):
                with self.subTest(seed=seed, min_points=min_points):
                    rng = np.random.default_rng(seed)
                    centres = rng.uniform(-15, 15, (40, 3))
                    coord = centres[rng.integers(0, 40, 1500)] + rng.normal(0, 0.4, (1500, 3))
                    coord = coord.astype(np.float32)
                    labels = rng.integers(0, 5, 1500)

                    whole, per_class = cluster_counts(
                        coord, labels, 6, radius=0.5, min_points=min_points
                    )

                    self.assertEqual(whole, int(np.sum(cluster_sizes(coord, 0.5) >= min_points)))
                    expected = [
                        int(np.sum(cluster_sizes(coord[labels == c], 0.5) >= min_points))
                        for c in range(6)
                    ]
                    self.assertEqual(per_class.tolist(), expected)
                    self.assertEqual(expected[5], 0)

    def test_without_points_or_links(self) -> None:
        """
        Input: no points, then three points 5 m apart with labels 0, 0 and 2, radius 0.5 m.
        Expected: no points give no cluster; unlinked points are one cluster each, whole
        and per class.
        Check: (0, [0, 0, 0]) for no points, (3, [2, 0, 1]) and sizes [1, 1, 1] for the
        three.
        """
        whole, per_class = cluster_counts(np.zeros((0, 3)), np.zeros((0,), dtype=np.int64), 3, 0.5)
        self.assertEqual((whole, per_class.tolist()), (0, [0, 0, 0]))

        apart = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        whole, per_class = cluster_counts(apart, np.array([0, 0, 2]), 3, 0.5)
        self.assertEqual((whole, per_class.tolist()), (3, [2, 0, 1]))
        self.assertEqual(cluster_sizes(apart, 0.5).tolist(), [1, 1, 1])


def test_entropy_auroc_binned_matches_rankdata_reference() -> None:
    # The histogram closed form must agree with exact tie-aware ranking to well
    # under one bin width.
    rng = np.random.default_rng(5)
    entropy = rng.beta(2.0, 5.0, 50_000)
    wrong = rng.random(50_000) < 0.2
    entropy[wrong] += 0.15  # wrong points shifted toward higher entropy
    entropy = np.clip(entropy, 0.0, 1.0)

    ranks = rankdata(entropy)
    n_pos, n_neg = int(wrong.sum()), int((~wrong).sum())
    exact = (ranks[wrong].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    num_bins = 8192
    bins = np.minimum((entropy * num_bins).astype(np.int64), num_bins - 1)
    wrong_hist = np.bincount(bins[wrong], minlength=num_bins).astype(np.float64)
    correct_hist = np.bincount(bins[~wrong], minlength=num_bins).astype(np.float64)
    assert abs(binned_auroc(wrong_hist, correct_hist) - exact) < 1e-3


class TestFrameStatistics(unittest.TestCase):
    """Tests the statistics the point cloud suite adds up frame by frame at update."""

    DET3D_NAMES = ("ped", "cone")
    SEG3D_NAMES = ("ped", "cone", "road", "sidewalk")
    NEAR = MetricRange("0-30m", 0.0, 30.0)
    FAR = MetricRange("30-90m", 30.0, 90.0)
    NUM_FRAMES = 5

    def _components(self, with_boxes: bool) -> list:
        """Every frame-statistics metric, once for the whole scene and once for a corridor."""
        components: list = []
        for metric_filter in (None, CorridorFilter(width_m=40.0)):
            components += [
                ErrorClusters(stages=["test"], filter=metric_filter),
                NeighbourhoodTolerantErrorRate(stages=["test"], filter=metric_filter),
                CalibrationError(stages=["test"], filter=metric_filter),
                UncertaintyUsefulness(num_bins=64, stages=["test"], filter=metric_filter),
                ConfidentErrorRate(stages=["test"], filter=metric_filter),
            ]
            if with_boxes:
                components.append(
                    PartialDetection3DScore(
                        det3d_class_names=self.DET3D_NAMES,
                        seg3d_class_names=self.SEG3D_NAMES,
                        class_names=self.DET3D_NAMES,
                        stages=["test"],
                        filter=metric_filter,
                    )
                )
        return components

    def _suite(
        self, raw_points_reader: bool, frame_workers: int = 0
    ) -> Segmentation3DPointCloudMetricSuite:
        """A suite of both views, two range windows and a corridor filter."""
        components = self._components(with_boxes=True)
        if raw_points_reader:
            components.append(RawPointsReader(stages=["test"]))
        return Segmentation3DPointCloudMetricSuite(
            components=components,
            grouped_components=self._components(with_boxes=False),
            num_classes=4,
            class_names=self.SEG3D_NAMES,
            ranges=(self.NEAR, self.FAR),
            class_table=self._class_table(),
            frame_workers=frame_workers,
        )

    def _class_table(self) -> Segmentation3DClassTable:
        """Two behaviour groups over the four classes."""
        return Segmentation3DClassTable.from_catalog(
            {
                "ped": {"group": "object"},
                "cone": {"group": "object"},
                "road": {"group": "flat"},
                "sidewalk": {"group": "flat"},
            },
            self.SEG3D_NAMES,
        )

    def _random_frame(self, seed: int):
        """One frame of 600 scattered points and six boxes with 40 own points each."""
        rng = np.random.default_rng(seed)
        boxes = np.zeros((6, 7), dtype=np.float32)
        boxes[:, :2] = rng.uniform(-60.0, 60.0, size=(6, 2))
        boxes[:, 3:6] = (2.0, 2.0, 2.0)
        boxes[:, 6] = rng.uniform(-np.pi, np.pi, size=6)
        box_labels = rng.integers(0, 2, size=6)
        scattered = np.concatenate(
            [rng.uniform(-80.0, 80.0, size=(600, 2)), rng.uniform(-1.0, 1.0, size=(600, 1))],
            axis=1,
        )
        on_boxes = np.repeat(boxes[:, :3], 40, axis=0) + rng.uniform(-0.6, 0.6, size=(240, 3))
        coord = np.concatenate([scattered, on_boxes]).astype(np.float32)
        target = np.concatenate([rng.integers(-1, 4, size=600), np.repeat(box_labels, 40)])
        logits = rng.normal(size=(coord.shape[0], 4)) * 2.0
        scores = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        # Most points report their most likely class, the rest any class.
        pred = np.where(
            rng.random(coord.shape[0]) < 0.7,
            scores.argmax(axis=1),
            rng.integers(0, 4, size=coord.shape[0]),
        )
        return segmentation_frame(
            pred=torch.from_numpy(pred),
            target=torch.from_numpy(target),
            coord=torch.from_numpy(coord),
            scores=torch.from_numpy(scores.astype(np.float32)),
            gt_boxes=torch.from_numpy(boxes),
            gt_box_labels=torch.from_numpy(box_labels),
        )

    def test_statistics_report_what_the_cached_frames_report(self) -> None:
        """Test that statistics added up at update report what the cached frames report.

        Input: five random frames of 840 points and six boxes, given to a suite whose
            metrics all add frames up and to a second one that also holds a metric reading
            the raw points, so it caches every frame. Both hold every frame-statistics
            metric for the whole scene and a 40 m corridor, per class and grouped, with
            two range windows.
        Expected: for every view, filter and range window, each metric reports from the
            statistics of the first suite exactly what it reports from the cached frames
            of the second one, added up at epoch end.
        Check: the first suite caches nothing and hands out no frames, the second one five
            frames per bucket; a bucket's state holds the statistics of the metrics of its
            own filter and of no other; the two reports of every metric and bucket carry
            the same keys and bit-equal values, 12 buckets in all; the whole-scene error
            cluster count is above zero, so the frames do hold errors.
        """
        from_update = self._suite(raw_points_reader=False)
        from_cache = self._suite(raw_points_reader=True)
        for seed in range(self.NUM_FRAMES):
            for suite in (from_update, from_cache):
                suite.update(segmentation_eval_output([self._random_frame(seed)]))
        self.assertEqual(len(from_update.coord), 0)
        self.assertEqual(len(from_update.region_masks), 0)
        self.assertEqual(len(from_cache.coord), self.NUM_FRAMES)

        corridor = CorridorFilter(width_m=40.0)
        views = (("state_for", "components"), ("_grouped_state_for", "_grouped_components"))
        buckets = 0
        for builder, components_name in views:
            for metric_filter in (IDENTITY, corridor):
                for metric_range in (None, self.NEAR, self.FAR):
                    buckets += 1
                    statistics_state = getattr(from_update, builder)(metric_range, metric_filter)
                    frames_state = getattr(from_cache, builder)(metric_range, metric_filter)
                    frames_state.statistics = None
                    self.assertEqual(statistics_state.frames, [])
                    self.assertEqual(len(frames_state.frames), self.NUM_FRAMES)
                    own_metrics = {
                        id(metric)
                        for metric in getattr(from_update, components_name)
                        if metric.filter.cache_key == metric_filter.cache_key
                    }
                    self.assertEqual(set(statistics_state.statistics), own_metrics)
                    pairs = zip(
                        getattr(from_update, components_name),
                        getattr(from_cache, components_name),
                    )
                    for metric, cached_metric in pairs:
                        if metric.filter.cache_key != metric_filter.cache_key:
                            continue
                        name = type(metric).__name__
                        with self.subTest(
                            view=builder,
                            filter=metric_filter.cache_key,
                            range=None if metric_range is None else metric_range.name,
                            metric=name,
                        ):
                            reported = metric.evaluate(statistics_state, EvalStage.TEST)
                            expected = cached_metric.evaluate(frames_state, EvalStage.TEST)
                            self.assertEqual(reported.metric_names(), expected.metric_names())
                            self.assertGreater(len(expected), 0)
                            for key in expected.metric_names():
                                self.assertTrue(
                                    np.array_equal(
                                        reported.metric_value(key),
                                        expected.metric_value(key),
                                        equal_nan=True,
                                    ),
                                    f"{name} {key}: {reported.metric_value(key)!r} != "
                                    f"{expected.metric_value(key)!r}",
                                )
        self.assertEqual(buckets, 12)
        whole_scene = from_update.result(EvalStage.TEST)
        self.assertGreater(whole_scene.metric_value(MetricKey(name="error_cluster_count")), 0.0)

    def test_points_are_cached_only_for_a_metric_that_reads_them(self) -> None:
        """Test that the suite caches a frame's points only for a metric that reads them.

        Input: one frame of two points, the second one misclassified, given to a suite of
            an error cluster metric and a frame count, and to a second suite that also
            holds a metric written to read the raw points at epoch end.
        Expected: the first suite keeps no point of the frame and still reports it; the
            second one caches the frame for the metric that reads it.
        Check: the first suite's point states are empty and its state holds no frames, the
            second one's hold one frame and its reader counts 2 points; both report an
            error rate of 0.5 and one frame.
        """
        for raw_points_reader, cached_frames in ((False, 0), (True, 1)):
            with self.subTest(raw_points_reader=raw_points_reader):
                components: list = [ErrorClusters(stages=["test"]), FrameCount(stages=["test"])]
                if raw_points_reader:
                    components.append(RawPointsReader(stages=["test"]))
                suite = Segmentation3DPointCloudMetricSuite(
                    components=components, num_classes=2, ranges=()
                )
                suite.update(
                    segmentation_eval_output(
                        [
                            segmentation_frame(
                                coord=torch.tensor([[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
                                pred=torch.tensor([0, 0]),
                                target=torch.tensor([0, 1]),
                                scores=torch.tensor([[0.9, 0.1], [0.8, 0.2]]),
                            )
                        ]
                    )
                )
                for name in ("coord", "pred", "target", "confidence", "entropy", "gt_boxes"):
                    self.assertEqual(len(getattr(suite, name)), cached_frames, name)
                self.assertEqual(len(suite.state_for(None).frames), cached_frames)
                report = suite.result(EvalStage.TEST)
                self.assertEqual(report.metric_value(MetricKey(name="error_rate")), 0.5)
                self.assertEqual(report.metric_value(MetricKey(name="num_frames")), 1.0)
                if raw_points_reader:
                    self.assertEqual(report.metric_value(MetricKey(name="raw_points")), 2.0)

    def test_a_metric_of_another_stage_caches_no_points(self) -> None:
        """Test that a raw points reader of another stage does not turn the cache on.

        Input: a suite bound to the test stage with an error cluster metric of that stage and
            a raw points reader of the validation stage, per class and grouped, given one
            random frame.
        Expected: nothing reads the points at this stage, so none are kept.
        Check: no cached coordinates.
        """
        readers = {"components": [], "grouped_components": []}
        for name in readers:
            with self.subTest(reader_in=name):
                components = {
                    key: [ErrorClusters(stages=["test"])]
                    + ([RawPointsReader(stages=["val"])] if key == name else [])
                    for key in readers
                }
                suite = Segmentation3DPointCloudMetricSuite(
                    **components,
                    num_classes=4,
                    class_names=self.SEG3D_NAMES,
                    ranges=(),
                    class_table=self._class_table(),
                )
                suite.bind_stage(EvalStage.TEST)
                suite.update(segmentation_eval_output([self._random_frame(0)]))
                self.assertEqual(len(suite.coord), 0)

    def test_a_grouped_reader_alone_caches_the_points(self) -> None:
        """Test that a raw points reader of the grouped view turns the cache on.

        Input: a suite whose only reader is a grouped raw points reader of the test stage,
            next to a per-class error cluster metric, given one random frame.
        Expected: the frame is cached and the reader gets all its points.
        Check: one cached frame, and its number of points under the grouped view.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"])],
            grouped_components=[RawPointsReader(stages=["test"])],
            num_classes=4,
            class_names=self.SEG3D_NAMES,
            ranges=(),
            class_table=self._class_table(),
        )
        suite.bind_stage(EvalStage.TEST)
        frame = self._random_frame(0)
        suite.update(segmentation_eval_output([frame]))
        self.assertEqual(len(suite.coord), 1)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(
            report.metric_value(MetricKey(name="raw_points", view="grouped")),
            float(frame.coord.shape[0]),
        )

    def test_statistics_exist_only_for_the_reported_buckets(self) -> None:
        """Test that a frame is added only to the buckets the report reads.

        Input: a suite bound to the test stage with two range windows and three frame
            counters: one of the validation stage, one of the test stage, and one of the
            test stage whose value does not depend on the range; given one random frame.
        Expected: nothing for the first, every window for the second, the whole range alone
            for the third.
        Check: the component position and range window of every statistics entry.
        """

        class RangeInvariantCounter(AddedFrameCounter):
            range_invariant = True

        ranges = (MetricRange("0-30m", 0.0, 30.0), MetricRange("30-80m", 30.0, 80.0))
        suite = Segmentation3DPointCloudMetricSuite(
            components=[
                AddedFrameCounter(stages=["val"]),
                AddedFrameCounter(stages=["test"]),
                RangeInvariantCounter(stages=["test"]),
            ],
            num_classes=4,
            class_names=self.SEG3D_NAMES,
            ranges=ranges,
        )
        suite.bind_stage(EvalStage.TEST)
        suite.update(segmentation_eval_output([self._random_frame(0)]))
        self.assertCountEqual(
            [(position, metric_range) for _, position, metric_range in suite._statistics],
            [(1, None), (1, ranges[0]), (1, ranges[1]), (2, None)],
        )

    def _hand_frame(self, x: float, pred: list[int], score: float):
        """Seven points and two boxes at ``x``, the second box without a point.

        Three "ped" points lie in the first box, 0.125 m apart, four "road" points follow
        10 m to 30 m further, the first two 0.125 m apart.
        """
        offsets = [0.0, 0.125, 0.25, 10.0, 10.125, 20.0, 30.0]
        return segmentation_frame(
            coord=torch.tensor([[x + offset, 0.0, 0.0] for offset in offsets]),
            pred=torch.tensor(pred),
            target=torch.tensor([0, 0, 0, 1, 1, 1, 1]),
            scores=torch.from_numpy(_scores_for(pred, score)).to(torch.float32),
            gt_boxes=torch.tensor(
                [[x, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0], [x + 50.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]]
            ),
            gt_box_labels=torch.tensor([0, 0]),
        )

    def test_every_metric_adds_its_frames_up(self) -> None:
        """Test that every metric reports several frames as one frame holding all their points.

        Input: a frame with three wrong points at high confidence, a frame whose points all
            carry the ignore index around one box, and a frame with five wrong points at low
            confidence. A second suite gets the three as one frame, 1000 m apart, so that no
            neighbourhood or cluster spans two of them.
        Expected: every count, rate and score is the same, the clusters per frame alone
            depend on the number of frames with a scored point.
        Check: the reports agree on every other key; six clusters over two frames; three
            boxes skipped, one per frame; a tolerant error count of 5.
        """
        frames = [
            self._hand_frame(0.0, [1, 0, 0, 0, 1, 1, 0], 0.98),
            segmentation_frame(
                coord=torch.tensor([[1000.0, 0.0, 0.0], [1000.5, 0.0, 0.0]]),
                pred=torch.tensor([0, 1]),
                target=torch.tensor([-1, -1]),
                scores=torch.full((2, 2), 0.5),
                gt_boxes=torch.tensor([[1000.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]]),
                gt_box_labels=torch.tensor([0]),
            ),
            self._hand_frame(2000.0, [0, 1, 1, 0, 0, 1, 0], 0.6),
        ]
        joined = segmentation_frame(
            **{
                name: torch.cat([getattr(frame, name) for frame in frames])
                for name in ("coord", "pred", "target", "scores", "gt_boxes", "gt_box_labels")
            }
        )
        reports = []
        for batches in (frames, [joined]):
            suite = Segmentation3DPointCloudMetricSuite(
                components=[
                    ErrorClusters(stages=["test"]),
                    NeighbourhoodTolerantErrorRate(stages=["test"]),
                    CalibrationError(stages=["test"]),
                    UncertaintyUsefulness(stages=["test"]),
                    ConfidentErrorRate(stages=["test"]),
                    PartialDetection3DScore(
                        det3d_class_names=DET3D_CLASS_NAMES,
                        seg3d_class_names=SEG3D_CLASS_NAMES,
                        class_names=("ped",),
                        stages=["test"],
                    ),
                ],
                num_classes=2,
                class_names=SEG3D_CLASS_NAMES,
                ranges=(),
            )
            for frame in batches:
                suite.update(segmentation_eval_output([frame]))
            reports.append(suite.result(EvalStage.TEST))
        one_by_one, at_once = reports

        per_frame = MetricKey(name="error_clusters_per_frame")
        self.assertEqual(one_by_one.metric_value(per_frame), 6.0 / 2.0)
        self.assertEqual(one_by_one.metric_names(), at_once.metric_names())
        for key in at_once.metric_names():
            if key != per_frame:
                with self.subTest(key=key):
                    self.assertAlmostEqual(
                        one_by_one.metric_value(key), at_once.metric_value(key), places=6
                    )
        for name, value in (
            ("error_cluster_count", 6.0),
            ("pd_skipped_low_point_boxes", 3.0),
            ("tolerant_error_count", 5.0),
        ):
            self.assertEqual(one_by_one.metric_value(MetricKey(name=name)), value, name)

    def test_a_metric_without_statistics_in_the_state_is_refused(self) -> None:
        """Test that a metric the suite does not hold fails on a state of the suite.

        Input: the state of a suite that added one frame up, given to an error cluster metric
            that is not one of its components.
        Expected: the state holds no statistics of it, so it raises instead of reporting an
            empty bucket.
        Check: a KeyError.
        """
        suite = self._suite(raw_points_reader=False)
        suite.bind_stage(EvalStage.TEST)
        suite.update(segmentation_eval_output([self._random_frame(0)]))
        with self.assertRaises(KeyError):
            ErrorClusters(stages=["test"]).evaluate(suite.state_for(None), EvalStage.TEST)

    def test_a_wrong_taxonomy_is_refused_at_the_first_frame(self) -> None:
        """Test that the partial detection score refuses a grouped view at update.

        Input: a suite with the score among its grouped components, given one frame.
        Expected: the statistics of the bucket are built at the first frame, so the wrong
            index space raises there and not at epoch end.
        Check: a ValueError naming the index space from update.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"])],
            grouped_components=[
                PartialDetection3DScore(
                    det3d_class_names=self.DET3D_NAMES,
                    seg3d_class_names=self.SEG3D_NAMES,
                    class_names=self.DET3D_NAMES,
                    stages=["test"],
                )
            ],
            num_classes=4,
            class_names=self.SEG3D_NAMES,
            ranges=(),
            class_table=self._class_table(),
        )
        suite.bind_stage(EvalStage.TEST)
        with self.assertRaisesRegex(ValueError, "index space"):
            suite.update(segmentation_eval_output([self._random_frame(0)]))

    def test_reset_drops_the_statistics(self) -> None:
        """Test that a reset drops the statistics of the frames seen so far.

        Input: a suite of an error cluster metric given one frame whose two points are
            both wrong, reset, and then given one frame whose two points are both right.
        Expected: the report after the reset covers the second frame alone.
        Check: an error rate of 1.0 with one error cluster before the reset; an error rate
            of 0.0 with no error cluster and one frame after it.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"]), FrameCount(stages=["test"])],
            num_classes=2,
            ranges=(),
        )
        coord = torch.tensor([[1.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        scores = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
        wrong = segmentation_frame(
            coord=coord, pred=torch.tensor([0, 0]), target=torch.tensor([1, 1]), scores=scores
        )
        right = segmentation_frame(
            coord=coord, pred=torch.tensor([0, 0]), target=torch.tensor([0, 0]), scores=scores
        )
        suite.update(segmentation_eval_output([wrong]))
        before = suite.result(EvalStage.TEST)
        self.assertEqual(before.metric_value(MetricKey(name="error_rate")), 1.0)
        self.assertEqual(before.metric_value(MetricKey(name="error_cluster_count")), 1.0)

        suite.reset()
        suite.update(segmentation_eval_output([right]))
        after = suite.result(EvalStage.TEST)
        self.assertEqual(after.metric_value(MetricKey(name="error_rate")), 0.0)
        self.assertEqual(after.metric_value(MetricKey(name="error_cluster_count")), 0.0)
        self.assertEqual(after.metric_value(MetricKey(name="num_frames")), 1.0)

    def test_calling_the_suite_itself_is_refused(self) -> None:
        """Test that the suite refuses a call of itself and keeps what it added up.

        Input: a suite of an error cluster metric given one frame whose second point is
            misclassified, then called like a function with the same frame, which in
            torchmetrics resets a metric before it computes the value of the batch.
        Expected: the call is refused before anything is reset, so the statistics of the
            first frame are still reported.
        Check: the call raises NotImplementedError naming update and result; the report
            afterwards has an error rate of 0.5 over one frame.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"]), FrameCount(stages=["test"])],
            num_classes=2,
            ranges=(),
        )
        suite.bind_stage(EvalStage.TEST)
        output = segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.tensor([[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
                    pred=torch.tensor([0, 0]),
                    target=torch.tensor([0, 1]),
                    scores=torch.tensor([[0.9, 0.1], [0.8, 0.2]]),
                )
            ]
        )
        suite.update(output)
        with self.assertRaisesRegex(NotImplementedError, r"update\(\).*result\(\)"):
            suite(output)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="error_rate")), 0.5)
        self.assertEqual(report.metric_value(MetricKey(name="num_frames")), 1.0)

    def test_worker_processes_report_what_the_calling_process_reports(self) -> None:
        """Test that the report is the same whether worker processes compute the statistics.

        Input: five random frames of 840 points and six boxes, given to a suite that
            computes the frame statistics in the calling process and to one that hands
            the frames to two worker processes. Both hold every frame-statistics metric
            for the whole scene and a 40 m corridor, per class and grouped, with two range
            windows.
        Expected: the two suites report the same keys with the same values.
        Check: the same metric names and bit-equal values, NaN equal to NaN, for more than
            100 keys; the whole-scene error cluster count is above zero, so the frames do
            hold errors; no frame is left in the pool after the report.
        """
        in_process = self._suite(raw_points_reader=False)
        with_workers = self._suite(raw_points_reader=False, frame_workers=2)
        for seed in range(self.NUM_FRAMES):
            for suite in (in_process, with_workers):
                suite.update(segmentation_eval_output([self._random_frame(seed)]))
        expected = in_process.result(EvalStage.TEST)
        reported = with_workers.result(EvalStage.TEST)
        self.assertEqual(len(with_workers._pending), 0)
        self.assertEqual(reported.metric_names(), expected.metric_names())
        self.assertGreater(len(expected.metric_names()), 100)
        for key in expected.metric_names():
            self.assertTrue(
                np.array_equal(
                    reported.metric_value(key), expected.metric_value(key), equal_nan=True
                ),
                f"{key}: {reported.metric_value(key)!r} != {expected.metric_value(key)!r}",
            )
        self.assertGreater(expected.metric_value(MetricKey(name="error_cluster_count")), 0.0)

    def test_worker_statistics_are_added_in_frame_order(self) -> None:
        """Test that statistics from worker processes are added in the order of the frames.

        Input: frames of 30, 1 and 2 points given one by one to a suite with two worker
            processes and a metric that takes 0.02 s per point, so the first frame takes
            0.6 s, ten times as long as both later frames together.
        Expected: the metric's statistics hold the frames in the order they were given,
            not in the order the workers finished them.
        Check: three frames reported, with 30, 1 and 2 points at positions 0, 1 and 2.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[SlowFrameOrderRecorder(stages=["test"])],
            num_classes=2,
            ranges=(),
            frame_workers=2,
        )
        point_counts = (30, 1, 2)
        for points in point_counts:
            suite.update(
                segmentation_eval_output(
                    [
                        segmentation_frame(
                            coord=torch.zeros((points, 3)),
                            pred=torch.zeros(points, dtype=torch.long),
                            target=torch.zeros(points, dtype=torch.long),
                            scores=torch.tensor([[0.9, 0.1]]).repeat(points, 1),
                        )
                    ]
                )
            )
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 3.0)
        for position, points in enumerate(point_counts):
            self.assertEqual(
                report.metric_value(MetricKey(name=f"points_of_frame_{position}")), float(points)
            )

    def test_a_finished_frame_waits_for_the_unfinished_frames_before_it(self) -> None:
        """Test that a frame's statistics are not added before those of an earlier frame.

        Input: a suite with two worker processes whose pool holds two frames put there by
            hand: the first one unfinished, the second one finished with a statistics list
            of [2]. The first frame is then finished with [30].
        Expected: nothing is added while the first frame is unfinished; once it is, both
            are added, the first frame first.
        Check: two frames still in the pool and no statistics after the first pass; an
            empty pool and the statistics [30, 2] after the second pass.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[SlowFrameOrderRecorder(stages=["test"])],
            num_classes=2,
            ranges=(),
            frame_workers=2,
        )
        key = ("per_class", 0, None)
        first: Future = Future()
        second: Future = Future()
        second.set_result({key: [2]})
        suite._pending.extend([first, second])
        suite._add_pending_statistics(wait_for_all=False)
        self.assertEqual(len(suite._pending), 2)
        self.assertEqual(suite._statistics, {})

        first.set_result({key: [30]})
        suite._add_pending_statistics(wait_for_all=False)
        self.assertEqual(len(suite._pending), 0)
        self.assertEqual(suite._statistics, {key: [30, 2]})

    def test_reset_drops_the_frames_still_in_the_pool(self) -> None:
        """Test that a reset drops the frames whose statistics are still being computed.

        Input: a suite with two worker processes and a metric that takes 0.02 s per point,
            given a frame of 20 points, reset straight away, and then given a frame of
            one point.
        Expected: the report after the reset covers the second frame alone.
        Check: no frame is left in the pool right after the reset; one frame reported,
            with one point at position 0.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[SlowFrameOrderRecorder(stages=["test"])],
            num_classes=2,
            ranges=(),
            frame_workers=2,
        )
        for points in (20, 1):
            suite.update(
                segmentation_eval_output(
                    [
                        segmentation_frame(
                            coord=torch.zeros((points, 3)),
                            pred=torch.zeros(points, dtype=torch.long),
                            target=torch.zeros(points, dtype=torch.long),
                            scores=torch.tensor([[0.9, 0.1]]).repeat(points, 1),
                        )
                    ]
                )
            )
            if points == 20:
                suite.reset()
                self.assertEqual(len(suite._pending), 0)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 1.0)
        self.assertEqual(report.metric_value(MetricKey(name="points_of_frame_0")), 1.0)

    def test_a_failure_in_a_worker_process_reaches_the_report(self) -> None:
        """Test that a metric failing in a worker process fails the suite's report.

        Input: a suite with two worker processes and a metric that raises on every frame,
            given one frame of two points.
        Expected: the failure is raised in the calling process whenever the report is
            asked for, so a run cannot report without the frame.
        Check: result raises ValueError with the metric's message, twice in a row.
        """
        suite = self._suite_of(FailingFrameMetric(stages=["test"]), frame_workers=2)
        # update raises the failure itself when the worker is already done.
        with self.assertRaisesRegex(ValueError, "this metric fails on every frame"):
            self._add_frame_of(suite, 2)
            suite.result(EvalStage.TEST)
        with self.assertRaisesRegex(ValueError, "this metric fails on every frame"):
            suite.result(EvalStage.TEST)

    def _suite_of(self, metric, frame_workers: int) -> Segmentation3DPointCloudMetricSuite:
        """A suite of one metric over the whole scene."""
        return Segmentation3DPointCloudMetricSuite(
            components=[metric], num_classes=2, ranges=(), frame_workers=frame_workers
        )

    def _add_frame_of(self, suite: Segmentation3DPointCloudMetricSuite, points: int) -> None:
        """Give the suite one frame of ``points`` points at the origin."""
        suite.update(
            segmentation_eval_output(
                [
                    segmentation_frame(
                        coord=torch.zeros((points, 3)),
                        pred=torch.zeros(points, dtype=torch.long),
                        target=torch.zeros(points, dtype=torch.long),
                        scores=torch.tensor([[0.9, 0.1]]).repeat(points, 1),
                    )
                ]
            )
        )

    def test_the_number_of_frames_in_the_pool_is_limited(self) -> None:
        """Test that the suite waits for the oldest frame once the pool holds enough frames.

        Input: a suite with two worker processes, whose pool is replaced by one that
            computes a frame only when its result is waited for, given ten frames.
        Expected: at most four frames per worker stay in the pool.
        Check: one to eight frames in the pool after the first eight updates, and eight
            after the ninth and the tenth; ten frames in the report.
        """

        class LazyFuture(Future):
            def __init__(self, function, *args) -> None:
                super().__init__()
                self.call = lambda: function(*args)

            def result(self, timeout=None):
                if not self.done():
                    self.set_result(self.call())
                return super().result(timeout)

        pool = mock.Mock(submit=LazyFuture)
        suite = self._suite_of(AddedFrameCounter(stages=["test"]), frame_workers=2)
        in_pool = []
        with mock.patch.object(point_cloud, "frame_pool", return_value=pool):
            for _ in range(10):
                self._add_frame_of(suite, 1)
                in_pool.append(len(suite._pending))
        self.assertEqual(in_pool, [1, 2, 3, 4, 5, 6, 7, 8, 8, 8])
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 10.0)

    def test_an_overridden_merge_builds_the_totals(self) -> None:
        """Test that the totals of a metric are built with its own merge.

        Input: frames of 2, 5 and 3 points given to a metric that keeps the maximum of two
            point counts, without worker processes, with two of them, and as the frames of
            a state built by hand.
        Expected: the report holds the largest frame, where the default merge would keep
            all three counts.
        Check: 5 each time, not the sum 10.
        """
        key = MetricKey(name="largest_frame")
        for frame_workers in (0, 2):
            with self.subTest(frame_workers=frame_workers):
                suite = self._suite_of(LargestFrameMetric(stages=["test"]), frame_workers)
                for points in (2, 5, 3):
                    self._add_frame_of(suite, points)
                self.assertEqual(suite.result(EvalStage.TEST).metric_value(key), 5.0)
        frames = [_frame([0.0] * n, target=[0] * n, pred=[0] * n) for n in (2, 5, 3)]
        report = LargestFrameMetric(stages=["test"]).evaluate(_state(frames), EvalStage.TEST)
        self.assertEqual(report.metric_value(key), 5.0)

    def test_a_metric_that_does_not_pickle_works_without_workers_alone(self) -> None:
        """Test that only a suite with worker processes needs its metrics to pickle.

        Input: a metric holding a lock, which does not pickle, in a suite without worker
            processes and in one with two, each given one frame. A third suite with two
            worker processes holds such a metric for the validation stage alone.
        Expected: the first suite reports the frame, the second one refuses it at update,
            and the third one reports it, since the test stage does not run the metric.
        Check: one frame reported by the first and the third suite; a TypeError that names
            the lock from the second.
        """
        metric = AddedFrameCounter(stages=["test"])
        metric.lock = threading.Lock()
        suite = self._suite_of(metric, frame_workers=0)
        self._add_frame_of(suite, 1)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 1.0)
        suite = self._suite_of(metric, frame_workers=2)
        suite.bind_stage(EvalStage.TEST)
        with self.assertRaisesRegex(TypeError, "lock"):
            self._add_frame_of(suite, 1)
        metric.stages = frozenset({EvalStage.VAL})
        suite = Segmentation3DPointCloudMetricSuite(
            components=[AddedFrameCounter(stages=["test"]), metric],
            num_classes=2,
            ranges=(),
            frame_workers=2,
        )
        suite.bind_stage(EvalStage.TEST)
        self._add_frame_of(suite, 1)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 1.0)

    def test_a_new_pool_replaces_a_broken_one(self) -> None:
        """Test that a killed worker process fails its suite but not the next one.

        Input: a suite with one worker process and a metric that kills it, given one
            frame, and then a second suite with one worker process and a counting metric.
        Expected: the first report fails, the second suite gets a new pool.
        Check: BrokenProcessPool from the first suite; one frame reported by the second.
        """
        suite = self._suite_of(WorkerKillingMetric(stages=["test"]), frame_workers=1)
        with self.assertRaises(BrokenProcessPool):
            self._add_frame_of(suite, 1)
            suite.result(EvalStage.TEST)
        suite = self._suite_of(AddedFrameCounter(stages=["test"]), frame_workers=1)
        self._add_frame_of(suite, 1)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 1.0)

    def test_a_pool_broken_before_the_first_frame_is_replaced(self) -> None:
        """Test that a suite replaces a pool that broke before its first frame.

        Input: a pool of one worker process that was killed without any suite reading the
            error, then a suite with one worker process given one frame.
        Expected: the update succeeds on a new pool.
        Check: one frame reported, and a pool other than the broken one.
        """
        broken = point_cloud.frame_pool(1)
        with self.assertRaises(BrokenProcessPool):
            broken.submit(os._exit, 1).result()
        suite = self._suite_of(AddedFrameCounter(stages=["test"]), frame_workers=1)
        self._add_frame_of(suite, 1)
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 1.0)
        self.assertIsNot(point_cloud.frame_pool(1), broken)

    def test_a_failed_suite_leaves_the_new_pool_alone(self) -> None:
        """Test that asking a failed suite again does not drop the pool of the next suite.

        Input: a suite whose worker process was killed, then a second suite that reported
            from a new pool, then the first suite asked for its report again.
        Expected: the first suite fails again and the new pool stays.
        Check: BrokenProcessPool, and the same pool before and after.
        """
        failed = self._suite_of(WorkerKillingMetric(stages=["test"]), frame_workers=1)
        with self.assertRaises(BrokenProcessPool):
            self._add_frame_of(failed, 1)
            failed.result(EvalStage.TEST)
        suite = self._suite_of(AddedFrameCounter(stages=["test"]), frame_workers=1)
        self._add_frame_of(suite, 1)
        suite.result(EvalStage.TEST)
        pool = point_cloud.frame_pool(1)
        with self.assertRaises(BrokenProcessPool):
            failed.result(EvalStage.TEST)
        self.assertIs(point_cloud.frame_pool(1), pool)

    def test_a_negative_number_of_workers_is_rejected(self) -> None:
        """Test that the suite refuses a negative number of worker processes.

        Input: a suite built with frame_workers of -1.
        Expected: the constructor refuses it.
        Check: ValueError naming frame_workers.
        """
        with self.assertRaisesRegex(ValueError, "frame_workers"):
            Segmentation3DPointCloudMetricSuite(
                components=[ErrorClusters(stages=["test"])], num_classes=2, frame_workers=-1
            )


@dataclasses.dataclass
class _NestedStatistics:
    """Statistics holding every kind of field ``add_statistics`` adds."""

    counts: np.ndarray
    total: int
    weight: float
    per_label: dict[int, list[float]]


class TestAddStatistics(unittest.TestCase):
    """Tests the field-by-field sum of two frame statistics."""

    def test_adds_every_kind_of_field(self) -> None:
        """Test that arrays, numbers, lists and dictionaries of a dataclass are each added.

        Input: two statistics of one dataclass, the first with counts [1, 2], a total of
            3, a weight of 0.5 and the credits {7: [0.25]}, the second with counts
            [10, 20], a total of 4, a weight of 0.25 and the credits {7: [0.75, 1.0]}.
        Expected: the first one holds the sum and is the object handed back.
        Check: counts [11, 22] in the same array object, total 7, weight 0.75 and credits
            {7: [0.25, 0.75, 1.0]}; the second statistics are unchanged.
        """
        counts = np.array([1, 2], dtype=np.int64)
        total = _NestedStatistics(counts=counts, total=3, weight=0.5, per_label={7: [0.25]})
        part = _NestedStatistics(
            counts=np.array([10, 20], dtype=np.int64),
            total=4,
            weight=0.25,
            per_label={7: [0.75, 1.0]},
        )
        summed = add_statistics(total, part)
        self.assertIs(summed, total)
        self.assertIs(total.counts, counts)
        np.testing.assert_array_equal(total.counts, [11, 22])
        self.assertEqual(total.total, 7)
        self.assertEqual(total.weight, 0.75)
        self.assertEqual(total.per_label, {7: [0.25, 0.75, 1.0]})
        np.testing.assert_array_equal(part.counts, [10, 20])
        self.assertEqual(part.per_label, {7: [0.75, 1.0]})

    def test_statistics_of_another_structure_are_rejected(self) -> None:
        """Test that statistics which do not have the same structure are not added.

        Input: a list added to an array, arrays of three and one and of zero and one
            values, two dictionaries with the keys {1} and {2}, and two strings.
        Expected: each pair is refused instead of being added in part or broadcast.
        Check: TypeError for the list and the array, ValueError naming the shapes for the
            arrays and the keys for the dictionaries, TypeError for the strings, which have
            no sum.
        """
        for size in (3, 0):
            with self.assertRaisesRegex(ValueError, "arrays of shapes"):
                add_statistics(np.zeros(size), np.ones(1))
        with self.assertRaisesRegex(TypeError, "Cannot add statistics"):
            add_statistics(np.zeros(2), [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "different keys"):
            add_statistics({1: 0}, {2: 0})
        with self.assertRaisesRegex(TypeError, "have no sum"):
            add_statistics("a", "b")
