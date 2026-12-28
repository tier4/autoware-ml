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

"""Tests for behaviour-taxonomy class grouping (fold, confusion + point suites)."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pytest
import torch

from autoware_ml.metrics.base import IDENTITY, EvalStage
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.class_groups import fold_labels
from autoware_ml.metrics.eval_output import (
    EvalOutput,
    Segmentation3DEvalFrame,
    Segmentation3DEvalOutput,
)
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d import point_cloud
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.tests.eval_output_fixtures import (
    RawPointsReader,
    segmentation_eval_output,
    segmentation_frame,
)

NAMES = ("car", "truck", "road", "sidewalk")
TABLE = Segmentation3DClassTable.from_catalog(
    {
        "car": {"group": "grouped_vehicle"},
        "truck": {"group": "grouped_vehicle"},
        "road": {"group": "grouped_flat"},
        "sidewalk": {"group": "grouped_flat"},
    },
    NAMES,
)


def test_fold_labels_leaves_ignore_untouched() -> None:
    assert fold_labels(np.array([0, 1, 2, 3, -1]), TABLE.group_index).tolist() == [0, 0, 1, 1, -1]


def _confusion_suite(
    class_table, grouped: bool = False
) -> Segmentation3DConfusionMatrixMetricSuite:
    return Segmentation3DConfusionMatrixMetricSuite(
        components=[IoU(stages=["test"])],
        num_classes=4,
        class_names=NAMES,
        ranges=(),
        class_table=class_table,
        grouped=grouped,
    )


def _update_confusion(suite) -> None:
    # car/truck confused with each other, road/sidewalk confused with each other.
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    pred=torch.tensor([0, 1, 2, 3]),
                    target=torch.tensor([1, 0, 3, 2]),
                    coord=torch.zeros((4, 3)),
                )
            ]
        )
    )


def test_confusion_grouped_folds_intra_group_confusion_to_tp() -> None:
    suite = _confusion_suite(TABLE, grouped=True)
    _update_confusion(suite)
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="iou_grouped_vehicle")) == pytest.approx(
        1.0
    )  # car/truck confusion is a hit
    assert report.metric_value(MetricKey(name="iou_grouped_flat")) == pytest.approx(1.0)
    assert report.metric_value(MetricKey(name="mIoU")) == pytest.approx(1.0)
    assert (
        MetricKey(name="iou_car") not in report.metric_names()
    )  # trained classes are gone in the grouped suite


def test_confusion_per_class_still_penalizes_confusion() -> None:
    suite = _confusion_suite(None)
    _update_confusion(suite)
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="iou_car")) == pytest.approx(
        0.0
    )  # every car predicted as truck
    assert MetricKey(name="iou_grouped_vehicle") not in report.metric_names()


def test_point_suite_serves_both_taxonomies_from_one_update() -> None:
    # One suite, one accumulation: per-class components see the trained space,
    # grouped_components the folded view under the grouped/ key prefix.
    suite = Segmentation3DPointCloudMetricSuite(
        components=[ErrorClusters(stages=["test"])],
        grouped_components=[ErrorClusters(stages=["test"])],
        num_classes=4,
        class_names=NAMES,
        ranges=(),
        class_table=TABLE,
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.tensor([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0], [30.0, 0, 0]]),
                    target=torch.tensor([0, 1, 2, 3]),  # car, truck, road, sidewalk
                    pred=torch.tensor([1, 0, 3, 2]),  # all intra-group confusion
                    scores=torch.full((4, 4), 0.25),
                )
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    # Trained view: every point is wrong (intra-group confusion counts).
    assert report.metric_value(MetricKey(name="error_rate")) == pytest.approx(1.0)
    # Grouped view: the fold makes every point correct.
    assert report.metric_value(MetricKey(name="error_rate", view="grouped")) == pytest.approx(0.0)
    assert report.metric_value(
        MetricKey(name="error_rate_grouped_vehicle", view="grouped")
    ) == pytest.approx(0.0)
    assert report.metric_value(
        MetricKey(name="error_rate_grouped_flat", view="grouped")
    ) == pytest.approx(0.0)


def test_point_suite_requires_grouped_components_with_class_table() -> None:
    with pytest.raises(ValueError, match="come together"):
        Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"])],
            num_classes=4,
            class_names=NAMES,
            ranges=(),
            class_table=TABLE,
        )


def test_point_suite_grouped_confidence_is_the_predicted_groups_mass() -> None:
    # The raw points reader makes the suite cache the frame the state builders are read for.
    suite = Segmentation3DPointCloudMetricSuite(
        components=[ErrorClusters(stages=["test"]), RawPointsReader(stages=["test"])],
        grouped_components=[ErrorClusters(stages=["test"])],
        num_classes=4,
        class_names=NAMES,
        ranges=(),
        class_table=TABLE,
    )
    # Raw scores: car 0.4 (argmax), truck 0.0, road 0.35, sidewalk 0.25.
    # Folded: vehicle 0.4, flat 0.6, the reported group is vehicle, so the
    # grouped confidence must be 0.4, never the 0.6 max.
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.zeros((1, 3)),
                    pred=torch.tensor([0]),
                    target=torch.tensor([2]),
                    scores=torch.tensor([[0.4, 0.0, 0.35, 0.25]]),
                )
            ]
        )
    )
    trained = suite.state_for(None)
    # The grouped frame view is only reduced to scalars by compute(), so the per-point grouped
    # confidence is read from the state builder directly.
    grouped = suite._grouped_state_for(None)
    assert trained.frames[0].confidence[0] == pytest.approx(0.4)
    assert grouped.frames[0].pred[0] == 0  # grouped_vehicle
    assert grouped.frames[0].confidence[0] == pytest.approx(0.4)
    assert grouped.frames[0].target[0] == 1  # grouped_flat


class TestPointSuiteValidatesAtUpdate(unittest.TestCase):
    """Unit tests for the one validation of a frame the point cloud suite runs at update."""

    def test_frame_is_validated_at_update_before_anything_is_kept(self) -> None:
        """
        Input: a suite that caches the raw points, and a frame whose coordinates carry two
        columns, built unchecked because the typed eval output already rejects it.
        Expected: update validates the frame once and raises before anything is kept, since every
        bucket slices the frame unchecked.
        Check: ValueError naming coord, and no statistics, no cached array, no counted frame and
        no frame afterwards.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"]), RawPointsReader(stages=["test"])],
            num_classes=4,
            class_names=NAMES,
            ranges=(),
        )
        bad_frame = Segmentation3DEvalFrame.model_construct(
            coord=torch.zeros((1, 2)),
            pred=torch.tensor([0]),
            target=torch.tensor([0]),
            scores=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            key_frame=True,
            frame_meta=None,
            gt_boxes=None,
            gt_box_labels=None,
        )
        eval_output = EvalOutput.model_construct(
            detection3d=None,
            segmentation3d=Segmentation3DEvalOutput.model_construct(frames=[bad_frame]),
        )

        with self.assertRaisesRegex(ValueError, "coord needs x, y and z"):
            suite.update(eval_output)

        self.assertEqual(len(suite.coord), 0)
        self.assertEqual(len(suite.gt_boxes), 0)
        self.assertEqual(suite._statistics, {})
        self.assertEqual(suite.frame_count(IDENTITY), 0)
        self.assertEqual(len(suite.state_for(None).frames), 0)

    def test_grouped_view_is_validated_at_update_before_anything_is_kept(self) -> None:
        """
        Input: a grouped suite that caches the raw points and one valid frame of two points,
        with the score reduction patched to return the grouped confidence and entropy of one
        point only.
        Expected: update validates the grouped view next to the per-class one, so the frame
        raises before either view is kept.
        Check: ValueError naming confidence, and no statistics, no cached array of either view
        and no counted frame afterwards.
        """
        suite = Segmentation3DPointCloudMetricSuite(
            components=[ErrorClusters(stages=["test"]), RawPointsReader(stages=["test"])],
            grouped_components=[ErrorClusters(stages=["test"])],
            num_classes=4,
            class_names=NAMES,
            ranges=(),
            class_table=TABLE,
        )
        reduce_scores = point_cloud._reduce_scores

        def reduce_then_drop_a_grouped_point(scores, pred):
            confidence, entropy = reduce_scores(scores, pred)
            if scores.shape[1] == len(TABLE.group_names):
                return confidence[:1], entropy[:1]
            return confidence, entropy

        frame = segmentation_frame(
            coord=torch.zeros((2, 3)),
            pred=torch.tensor([0, 2]),
            target=torch.tensor([0, 2]),
            scores=torch.full((2, 4), 0.25),
        )
        with mock.patch.object(
            point_cloud, "_reduce_scores", side_effect=reduce_then_drop_a_grouped_point
        ):
            with self.assertRaisesRegex(ValueError, "confidence carries 1 rows for 2 points"):
                suite.update(segmentation_eval_output([frame]))

        self.assertEqual(len(suite.coord), 0)
        self.assertEqual(len(suite.confidence), 0)
        self.assertEqual(len(suite.grouped_confidence), 0)
        self.assertEqual(suite._statistics, {})
        self.assertEqual(suite.frame_count(IDENTITY), 0)


class TestConfusionSuiteGroupedFlag(unittest.TestCase):
    """Unit tests for the grouped flag of the confusion matrix suite."""

    def test_a_class_table_without_the_flag_reports_per_class(self) -> None:
        """
        Input: a suite given a class table but not ``grouped``, and a frame whose cars are all
        predicted as trucks.
        Expected: the report keeps the trained classes, a car IoU of 0 and no group key.
        """
        suite = _confusion_suite(TABLE)
        _update_confusion(suite)
        report = suite.result(EvalStage.TEST)

        self.assertEqual(report.metric_value(MetricKey(name="iou_car")), 0.0)
        self.assertNotIn(MetricKey(name="iou_grouped_vehicle"), report.metric_names())

    def test_the_flag_without_a_class_table_raises(self) -> None:
        """
        Input: a suite with ``grouped`` set and no class table.
        Expected: ValueError, the table carries the groups.
        """
        with self.assertRaisesRegex(ValueError, "grouped needs a class_table"):
            _confusion_suite(None, grouped=True)


class TestSegmentationSuitesClassTable(unittest.TestCase):
    """Unit tests for the class table check of the segmentation suites."""

    OTHER_ORDER = ("truck", "car", "road", "sidewalk")

    def test_confusion_suite_rejects_a_table_of_other_classes(self) -> None:
        """
        Input: a confusion suite whose class names are the table classes in another order.
        Expected: ValueError, the groups would be read at the wrong labels.
        """
        with self.assertRaisesRegex(ValueError, "class_table describes the classes"):
            Segmentation3DConfusionMatrixMetricSuite(
                components=[IoU(stages=["test"])],
                num_classes=4,
                class_names=self.OTHER_ORDER,
                ranges=(),
                class_table=TABLE,
                grouped=True,
            )

    def test_point_suite_rejects_a_table_of_other_classes(self) -> None:
        """
        Input: a point cloud suite whose class names are the table classes in another order.
        Expected: ValueError, the groups would be read at the wrong labels.
        """
        with self.assertRaisesRegex(ValueError, "class_table describes the classes"):
            Segmentation3DPointCloudMetricSuite(
                components=[ErrorClusters(stages=["test"])],
                grouped_components=[ErrorClusters(stages=["test"])],
                num_classes=4,
                class_names=self.OTHER_ORDER,
                ranges=(),
                class_table=TABLE,
            )
