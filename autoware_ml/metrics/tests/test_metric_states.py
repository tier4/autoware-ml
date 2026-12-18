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

"""Unit tests for the typed states the suites hand to the metrics."""

import unittest

import numpy as np
import torch
from pydantic import ValidationError

from autoware_ml.metrics.base import MetricRange
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.structures import Detection3DSample, MatchCurve
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.segmentation3d.confusion import ConfusionState
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    Segmentation3DPointCloudMetricSuite,
)
from autoware_ml.metrics.tests.eval_output_fixtures import (
    RawPointsReader,
    detection_eval_output,
    detection_frame,
    prediction,
    segmentation_eval_output,
    segmentation_frame,
)


class TestDetection3DSample(unittest.TestCase):
    """Unit tests for the shape and dtype contract of one detection frame."""

    def setUp(self) -> None:
        """Set up the fields of a frame with two predictions, one ground truth box and one
        ignored ground truth box."""
        self.fields = {
            "pred_boxes": torch.zeros((2, 9), dtype=torch.float32),
            "pred_scores": torch.tensor([0.9, 0.4], dtype=torch.float32),
            "pred_labels": torch.tensor([0, 1], dtype=torch.long),
            "gt_boxes": torch.zeros((1, 9), dtype=torch.float32),
            "gt_labels": torch.tensor([0], dtype=torch.long),
            "ignored_gt_boxes": torch.zeros((1, 9), dtype=torch.float32),
            "ignored_gt_labels": torch.tensor([0], dtype=torch.long),
        }

    def test_valid_frame_keeps_the_tensors_it_was_given(self) -> None:
        """
        Input: two predictions and one ground truth box, no time-to-collision.
        Expected: the sample holds the very tensors it was built from, the time-to-collision
        stays unset and the frame counts as covered.
        Check: identity of the box tensors and the defaults of the optional fields.
        """
        sample = Detection3DSample.model_validate(self.fields)
        self.assertIs(sample.pred_boxes, self.fields["pred_boxes"])
        self.assertIs(sample.gt_boxes, self.fields["gt_boxes"])
        self.assertIsNone(sample.gt_ttc)
        self.assertIsNone(sample.pred_ttc)
        self.assertTrue(sample.ttc_covered)

    def test_frame_without_boxes_is_valid(self) -> None:
        """
        Input: a frame with no prediction and no ground truth box.
        Expected: empty tensors of the right rank describe the frame.
        Check: the sample builds and counts zero boxes on both sides.
        """
        sample = Detection3DSample(
            pred_boxes=torch.zeros((0, 7), dtype=torch.float32),
            pred_scores=torch.zeros(0, dtype=torch.float32),
            pred_labels=torch.zeros(0, dtype=torch.long),
            gt_boxes=torch.zeros((0, 7), dtype=torch.float32),
            gt_labels=torch.zeros(0, dtype=torch.long),
            ignored_gt_boxes=torch.zeros((0, 7), dtype=torch.float32),
            ignored_gt_labels=torch.zeros(0, dtype=torch.long),
        )
        self.assertEqual(sample.pred_boxes.shape[0], 0)
        self.assertEqual(sample.gt_boxes.shape[0], 0)

    def test_wrong_dtype_or_rank_is_rejected(self) -> None:
        """
        Input: the valid frame with one field replaced by a tensor of the wrong dtype or rank.
        Expected: float64 boxes, int32 labels, integer scores and a flat box tensor all fail.
        Check: pydantic raises for every replaced field.
        """
        wrong_fields = {
            "pred_boxes": torch.zeros((2, 9), dtype=torch.float64),
            "pred_labels": torch.tensor([0, 1], dtype=torch.int32),
            "pred_scores": torch.tensor([1, 0], dtype=torch.long),
            "gt_boxes": torch.zeros(9, dtype=torch.float32),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaises(ValidationError):
                    Detection3DSample.model_validate(fields)

    def test_per_box_tensor_of_another_length_is_rejected(self) -> None:
        """
        Input: the valid frame with one per-box tensor describing a different number of boxes.
        Expected: scores, labels and time-to-collision must describe the boxes of their side.
        Check: pydantic raises and the message names the offending field.
        """
        wrong_fields = {
            "pred_scores": torch.zeros(3, dtype=torch.float32),
            "pred_labels": torch.zeros(1, dtype=torch.long),
            "gt_labels": torch.zeros(2, dtype=torch.long),
            "ignored_gt_labels": torch.zeros(2, dtype=torch.long),
            "pred_ttc": torch.zeros(1, dtype=torch.float32),
            "gt_ttc": torch.zeros(2, dtype=torch.float32),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaisesRegex(ValidationError, name):
                    Detection3DSample.model_validate(fields)

    def test_time_to_collision_is_set_for_both_sides_or_neither(self) -> None:
        """
        Input: the valid frame with a time-to-collision of the right length on one side only,
        then on both sides.
        Expected: the criticality metrics read both sides, so a frame carrying only one fails at
        construction instead of inside a metric.
        Check: pydantic raises naming the missing side for each one-sided frame, and the frame
        with both builds.
        """
        one_sided = {
            "pred_ttc": (torch.zeros(2, dtype=torch.float32), "gt_ttc is None"),
            "gt_ttc": (torch.zeros(1, dtype=torch.float32), "pred_ttc is None"),
        }
        for name, (value, message) in one_sided.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaisesRegex(ValidationError, message):
                    Detection3DSample.model_validate(fields)
        fields = dict(self.fields)
        fields["pred_ttc"] = torch.zeros(2, dtype=torch.float32)
        fields["gt_ttc"] = torch.zeros(1, dtype=torch.float32)
        sample = Detection3DSample.model_validate(fields)
        self.assertIsNotNone(sample.pred_ttc)
        self.assertIsNotNone(sample.gt_ttc)

    def test_boxes_with_fewer_than_seven_parameters_are_rejected(self) -> None:
        """
        Input: the valid frame with six parameters per predicted, ground truth or ignored
        ground truth box.
        Expected: the matching reads the yaw at column six, so narrower boxes fail at
        construction instead of inside the matching.
        Check: pydantic raises and the message names the side.
        """
        for name, rows in (("pred_boxes", 2), ("gt_boxes", 1), ("ignored_gt_boxes", 1)):
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = torch.zeros((rows, 6), dtype=torch.float32)
                with self.assertRaisesRegex(ValidationError, name):
                    Detection3DSample.model_validate(fields)


class TestMatchCurve(unittest.TestCase):
    """Unit tests for the per-prediction contract of a match curve."""

    def setUp(self) -> None:
        """Set up the fields of a curve with one match followed by one false positive."""
        nan = float("nan")
        self.fields = {
            "total_gt": 1,
            "scores": np.array([0.9, 0.4], dtype=np.float64),
            "true_positive": np.array([True, False]),
            "false_positive": np.array([False, True]),
            "heading_score": np.array([0.5, 0.0], dtype=np.float64),
            "translation_error": np.array([0.1, nan], dtype=np.float64),
            "orientation_error": np.array([0.2, nan], dtype=np.float64),
            "scale_error": np.array([0.3, nan], dtype=np.float64),
            "velocity_error": np.array([0.4, nan], dtype=np.float64),
            "attribute_error": np.array([1.0, nan], dtype=np.float64),
            "corner_error": np.array([0.5, nan], dtype=np.float64),
            "nearest_surface_error": np.array([-0.1, nan], dtype=np.float64),
        }

    def test_counts_and_cumulative_curves(self) -> None:
        """
        Input: a curve with one match followed by one false positive.
        Expected: two predictions, one match, and cumulative counts in score order.
        Check: the counts and the three cumulative arrays.
        """
        curve = MatchCurve.model_validate(self.fields)
        self.assertEqual(curve.num_predictions, 2)
        self.assertEqual(curve.num_match, 1)
        self.assertEqual(curve.cumulative_tp.tolist(), [1, 1])
        self.assertEqual(curve.cumulative_fp.tolist(), [0, 1])
        self.assertEqual(curve.cumulative_heading_tp.tolist(), [0.5, 0.5])

    def test_array_of_another_length_is_rejected(self) -> None:
        """
        Input: the valid curve with one array holding three entries instead of two, for each
        of the ten arrays next to the scores.
        Expected: every array describes the same predictions, so the odd one fails.
        Check: pydantic raises and the message names the offending field.
        """
        flags = ("true_positive", "false_positive")
        channels = (
            "heading_score",
            "translation_error",
            "orientation_error",
            "scale_error",
            "velocity_error",
            "attribute_error",
            "corner_error",
            "nearest_surface_error",
        )
        wrong_fields = {name: np.zeros(3, dtype=bool) for name in flags}
        wrong_fields.update({name: np.zeros(3, dtype=np.float64) for name in channels})
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaisesRegex(ValidationError, f"{name} describes 3 predictions"):
                    MatchCurve.model_validate(fields)

    def test_wrong_dtype_is_rejected(self) -> None:
        """
        Input: the valid curve with float32 scores, and with an integer match flag.
        Expected: the channels are float64 and the flags boolean.
        Check: pydantic raises for both.
        """
        wrong_fields = {
            "scores": np.array([0.9, 0.4], dtype=np.float32),
            "true_positive": np.array([1, 0], dtype=np.int64),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaises(ValidationError):
                    MatchCurve.model_validate(fields)


class TestConfusionState(unittest.TestCase):
    """Unit tests for the matrix contract and the cached marginals of a confusion state."""

    def setUp(self) -> None:
        """Set up the fields of a two class matrix: rows are ground truth, columns predictions."""
        self.fields = {
            "confusion": torch.tensor([[5, 1], [2, 7]], dtype=torch.long),
            "class_names": ("road", "obstacle"),
            "num_classes": 2,
            "num_frames": 3,
        }

    def test_marginals_read_rows_as_ground_truth(self) -> None:
        """
        Input: the matrix [[5, 1], [2, 7]].
        Expected: the diagonal is the true positives, the row sums the ground truth counts and
        the column sums the predicted counts, cached on the frozen state.
        Check: every marginal, and that a second read returns the cached tensor.
        """
        state = ConfusionState.model_validate(self.fields)
        self.assertEqual(state.true_positive.tolist(), [5.0, 7.0])
        self.assertEqual(state.actual.tolist(), [6.0, 9.0])
        self.assertEqual(state.predicted.tolist(), [7.0, 8.0])
        self.assertEqual(float(state.total), 15.0)
        self.assertEqual(state.has_support.tolist(), [True, True])
        self.assertEqual(state.frequency.tolist(), [0.4, 0.6])
        self.assertIs(state.actual, state.actual)

    def test_matrix_that_is_not_square_or_not_integer_is_rejected(self) -> None:
        """
        Input: a 2 by 3 matrix, a flat vector and a float matrix.
        Expected: the state holds a square matrix of integer point counts.
        Check: pydantic raises for each.
        """
        wrong_matrices = {
            "not_square": torch.zeros((2, 3), dtype=torch.long),
            "flat": torch.zeros(4, dtype=torch.long),
            "float": torch.zeros((2, 2), dtype=torch.float32),
        }
        for name, confusion in wrong_matrices.items():
            with self.subTest(matrix=name):
                fields = dict(self.fields)
                fields["confusion"] = confusion
                with self.assertRaises(ValidationError):
                    ConfusionState.model_validate(fields)

    def test_num_classes_must_match_the_matrix(self) -> None:
        """
        Input: a two class matrix declared as three classes.
        Expected: the metrics loop over num_classes, so a mismatch fails at construction.
        Check: pydantic raises and the message names num_classes.
        """
        fields = dict(self.fields)
        fields["num_classes"] = 3
        with self.assertRaisesRegex(ValidationError, "num_classes"):
            ConfusionState.model_validate(fields)

    def test_class_names_must_name_every_class(self) -> None:
        """
        Input: a two class matrix with one name, with three names, and with no names.
        Expected: a name list of the wrong length would shift or drop the metric keys, so it
        fails at construction, while None stays valid and leaves the keys to the index fallback.
        Check: pydantic raises naming class_names for both wrong lengths, and None is accepted.
        """
        wrong_names = {"too_few": ("road",), "too_many": ("road", "obstacle", "car")}
        for name, class_names in wrong_names.items():
            with self.subTest(names=name):
                fields = dict(self.fields)
                fields["class_names"] = class_names
                with self.assertRaisesRegex(ValidationError, "class_names"):
                    ConfusionState.model_validate(fields)
        fields = dict(self.fields)
        fields["class_names"] = None
        self.assertIsNone(ConfusionState.model_validate(fields).class_names)


class TestFramePoints(unittest.TestCase):
    """Unit tests for the per-point contract of one cached segmentation frame."""

    def setUp(self) -> None:
        """Set up the fields of a frame with three points and one ground truth box."""
        self.fields = {
            "coord": np.zeros((3, 3), dtype=np.float32),
            "pred": np.array([0, 1, 1], dtype=np.int16),
            "target": np.array([0, 1, -1], dtype=np.int16),
            "confidence": np.array([0.9, 0.8, 0.7], dtype=np.float32),
            "entropy": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "gt_boxes": np.zeros((1, 7), dtype=np.float32),
            "gt_box_labels": np.array([0], dtype=np.int64),
        }

    def test_frame_without_points_or_boxes_is_valid(self) -> None:
        """
        Input: a frame with no point and no ground truth box, as an empty sweep or a range
        window nothing falls into.
        Expected: empty arrays of the right rank describe the frame.
        Check: the frame builds and counts zero points and zero boxes.
        """
        frame = FramePoints(
            coord=np.zeros((0, 3), dtype=np.float32),
            pred=np.zeros(0, dtype=np.int16),
            target=np.zeros(0, dtype=np.int16),
            confidence=np.zeros(0, dtype=np.float32),
            entropy=np.zeros(0, dtype=np.float32),
            gt_boxes=np.zeros((0, 7), dtype=np.float32),
            gt_box_labels=np.zeros(0, dtype=np.int64),
        )
        self.assertEqual(frame.coord.shape[0], 0)
        self.assertEqual(frame.gt_boxes.shape[0], 0)

    def test_per_point_array_of_another_length_is_rejected(self) -> None:
        """
        Input: the valid frame with one per-point array holding two entries for three points.
        Expected: every per-point array describes the same points.
        Check: pydantic raises and the message names the offending field.
        """
        wrong_fields = {
            "pred": np.zeros(2, dtype=np.int16),
            "target": np.zeros(2, dtype=np.int16),
            "confidence": np.zeros(2, dtype=np.float32),
            "entropy": np.zeros(2, dtype=np.float32),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaisesRegex(ValidationError, name):
                    FramePoints.model_validate(fields)

    def test_boxes_and_their_labels_must_agree(self) -> None:
        """
        Input: one ground truth box with two labels, and one box with six parameters.
        Expected: the labels describe the boxes, and a box carries at least seven parameters.
        Check: pydantic raises and the message names the offending field.
        """
        wrong_fields = {
            "gt_box_labels": np.zeros(2, dtype=np.int64),
            "gt_boxes": np.zeros((1, 6), dtype=np.float32),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaisesRegex(ValidationError, name):
                    FramePoints.model_validate(fields)

    def test_wrong_dtype_or_rank_is_rejected(self) -> None:
        """
        Input: the valid frame with float labels, integer coordinates and flat coordinates.
        Expected: labels are integers and coordinates a float array with one row per point.
        Check: pydantic raises for each.
        """
        wrong_fields = {
            "pred": np.zeros(3, dtype=np.float32),
            "coord": np.zeros((3, 3), dtype=np.int64),
            "entropy": np.zeros((3, 1), dtype=np.float32),
        }
        for name, value in wrong_fields.items():
            with self.subTest(field=name):
                fields = dict(self.fields)
                fields[name] = value
                with self.assertRaises(ValidationError):
                    FramePoints.model_validate(fields)


class TestUncheckedStatesStayValid(unittest.TestCase):
    """Unit tests for the samples and frames the suites build without validation.

    Each frame is validated once at update. The range clip, the region filter and the point
    slicing then build their objects unchecked, so these tests validate what they hand out.
    """

    def setUp(self) -> None:
        """Set up a 3 m corridor ahead of ego and a 0 to 50 m range window."""
        self.corridor = CorridorFilter(width_m=3.0)
        self.near = MetricRange("0-50m", 0.0, 50.0)
        self.buckets = {
            "whole": (None, None),
            "range": (self.near, None),
            "filter": (None, self.corridor),
            "range_and_filter": (self.near, self.corridor),
        }

    def test_detection_samples_of_every_bucket_validate(self) -> None:
        """
        Input: one frame of 9-parameter predictions and 7-parameter ground truth, a box in
        the corridor at 10 m, one in the corridor at 60 m and one 20 m aside, read through
        the whole scene, the range clip, the region filter and both.
        Expected: every bucket hands out a sample that passes the validation it skipped, and
        keeps only its own boxes.
        Check: the sample validates, and each bucket holds 3, 2, 2 and 1 boxes per side.
        """
        suite = Detection3DMetricSuite(
            components=[MeanAP(stages=["test"]), MeanAP(stages=["test"], filter=self.corridor)],
            class_names=("car",),
            ranges=(self.near,),
        )
        centers = ((10.0, 0.0), (60.0, 0.0), (10.0, 20.0))
        gt_boxes = torch.tensor([[x, y, 0.0, 4.0, 2.0, 1.5, 0.0] for x, y in centers])
        pred_boxes = torch.tensor([[x, y, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0] for x, y in centers])
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=prediction(
                            pred_boxes, torch.tensor([0.9, 0.8, 0.7]), torch.tensor([0, 0, 0])
                        ),
                        gt_boxes=gt_boxes,
                        gt_labels=torch.tensor([0, 0, 0]),
                    )
                ]
            )
        )
        expected_boxes = {"whole": 3, "range": 2, "filter": 2, "range_and_filter": 1}
        for name, (metric_range, metric_filter) in self.buckets.items():
            with self.subTest(bucket=name):
                state = (
                    suite.state_for(metric_range)
                    if metric_filter is None
                    else suite.state_for(metric_range, metric_filter)
                )
                sample = Detection3DSample.model_validate(dict(state.samples[0]))
                self.assertEqual(sample.pred_boxes.shape, (expected_boxes[name], 9))
                self.assertEqual(sample.gt_boxes.shape, (expected_boxes[name], 7))
                self.assertEqual(sample.pred_scores.shape[0], expected_boxes[name])

    def test_point_frames_of_every_bucket_and_view_validate(self) -> None:
        """
        Input: one frame of three points, in the corridor at 10 m, in the corridor at 60 m
        and 20 m aside, with one ground truth box on each, read per class and grouped through
        the whole scene, the range clip, the region filter and both.
        Expected: every bucket of both views hands out a frame that passes the validation it
        skipped, and keeps only its own points and boxes.
        Check: the frame validates, and each bucket holds 3, 2, 2 and 1 points and boxes.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[
                ErrorClusters(stages=["test"]),
                ErrorClusters(stages=["test"], filter=self.corridor),
                RawPointsReader(stages=["test"]),
            ],
            grouped_components=[ErrorClusters(stages=["test"])],
            num_classes=4,
            class_names=("car", "truck", "road", "sidewalk"),
            ranges=(self.near,),
            class_table=Segmentation3DClassTable.from_catalog(
                {
                    "car": {"group": "vehicle"},
                    "truck": {"group": "vehicle"},
                    "road": {"group": "flat"},
                    "sidewalk": {"group": "flat"},
                },
                ("car", "truck", "road", "sidewalk"),
            ),
        )
        centers = ((10.0, 0.0), (60.0, 0.0), (10.0, 20.0))
        suite.update(
            segmentation_eval_output(
                [
                    segmentation_frame(
                        coord=torch.tensor([[x, y, 0.0] for x, y in centers]),
                        pred=torch.tensor([0, 1, 2]),
                        target=torch.tensor([0, 2, 3]),
                        scores=torch.full((3, 4), 0.25),
                        gt_boxes=torch.tensor(
                            [[x, y, 0.0, 4.0, 2.0, 1.5, 0.0] for x, y in centers]
                        ),
                        gt_box_labels=torch.tensor([0, 0, 0]),
                    )
                ]
            )
        )
        expected_points = {"whole": 3, "range": 2, "filter": 2, "range_and_filter": 1}
        views = {"per_class": suite.state_for, "grouped": suite._grouped_state_for}
        for view, state_for in views.items():
            for name, (metric_range, metric_filter) in self.buckets.items():
                with self.subTest(view=view, bucket=name):
                    state = (
                        state_for(metric_range)
                        if metric_filter is None
                        else state_for(metric_range, metric_filter)
                    )
                    frame = FramePoints.model_validate(dict(state.frames[0]))
                    self.assertEqual(frame.coord.shape[0], expected_points[name])
                    self.assertEqual(frame.confidence.shape[0], expected_points[name])
                    self.assertEqual(frame.gt_boxes.shape[0], expected_points[name])

    def test_whole_scene_frame_shares_the_cache_read_only(self) -> None:
        """
        Input: a point cloud suite without ranges after one frame of three points and one
        ground truth box, read through the whole scene.
        Expected: no point is sliced away, so the frame shares the cached per-point arrays
        instead of copying them, and hands every array out read only so a metric cannot
        corrupt the cache.
        Check: every per-point array shares memory with its cached tensor, and every array of
        the frame rejects a write.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"]), RawPointsReader(stages=["test"])],
            num_classes=4,
            class_names=("car", "truck", "road", "sidewalk"),
            ranges=(),
        )
        suite.update(
            segmentation_eval_output(
                [
                    segmentation_frame(
                        coord=torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
                        pred=torch.tensor([0, 1, 2]),
                        target=torch.tensor([0, 2, 3]),
                        scores=torch.full((3, 4), 0.25),
                        gt_boxes=torch.tensor([[1.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
                        gt_box_labels=torch.tensor([0]),
                    )
                ]
            )
        )
        frame = suite.state_for(None).frames[0]
        per_point = {
            "coord": suite.coord,
            "pred": suite.pred,
            "target": suite.target,
            "confidence": suite.confidence,
            "entropy": suite.entropy,
        }
        for name, tensors in per_point.items():
            with self.subTest(shared=name):
                self.assertTrue(np.shares_memory(getattr(frame, name), tensors[0].numpy()))
        for name, array in dict(frame).items():
            with self.subTest(read_only=name):
                with self.assertRaises(ValueError):
                    array.fill(0)
