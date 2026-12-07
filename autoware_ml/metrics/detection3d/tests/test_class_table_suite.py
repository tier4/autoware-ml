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

"""Unit tests for the class table settings the detection suite applies."""

import math
import unittest

import torch

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.matching import gt_keep_mask
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)

_CLASS_NAMES = ("car", "truck", "pedestrian")
_CLASS_TABLE = Detection3DClassTable.from_catalog(
    {
        "car": {"group": "grouped_vehicle", "max_distance": 100.0, "motion_model": "wheeled"},
        "truck": {"group": "grouped_vehicle", "max_distance": 100.0, "motion_model": "wheeled"},
        "pedestrian": {
            "group": "grouped_living",
            "max_distance": 50.0,
            "motion_model": "omnidirectional",
            "max_speed": 3.0,
        },
    },
    _CLASS_NAMES,
)


def _boxes(centers: list[tuple[float, float]]) -> torch.Tensor:
    """Unit boxes at the given ``(x, y)`` centers, in the 9-value box layout."""
    boxes = torch.zeros((len(centers), 9), dtype=torch.float32)
    boxes[:, 3:6] = 1.0
    if centers:
        boxes[:, :2] = torch.tensor(centers, dtype=torch.float32)
    return boxes


class TestGtKeepMask(unittest.TestCase):
    """Unit tests for the ground truth keep mask."""

    def test_every_box_is_capped_at_the_distance_of_its_class(self) -> None:
        """
        Input: a car and a pedestrian at 60 m, a pedestrian at exactly its 50 m cap, measured
        across both axes, and a car at 101 m as the last box.
        Expected: the car at 60 m and the pedestrian on its cap stay, the pedestrian at 60 m
        and the car beyond 100 m go.
        """
        keep = gt_keep_mask(
            _boxes([(60.0, 0.0), (60.0, 0.0), (30.0, 40.0), (0.0, -101.0)]),
            torch.tensor([0, 2, 2, 0]),
            None,
            _CLASS_TABLE.max_distances,
            0,
        )

        self.assertEqual(keep.tolist(), [True, False, True, False])

    def test_distance_and_point_filters_combine(self) -> None:
        """
        Input: three cars inside their cap with 5, 1 and 5 points, the last one beyond the
        cap, and a minimum of 2 points.
        Expected: only the first box passes both filters.
        """
        keep = gt_keep_mask(
            _boxes([(10.0, 0.0), (20.0, 0.0), (150.0, 0.0)]),
            torch.tensor([0, 0, 0]),
            torch.tensor([5, 1, 5]),
            _CLASS_TABLE.max_distances,
            2,
        )

        self.assertEqual(keep.tolist(), [True, False, False])

    def test_no_distances_keep_every_box(self) -> None:
        """
        Input: a pedestrian at 500 m and no max distances.
        Expected: the box is kept.
        """
        keep = gt_keep_mask(_boxes([(500.0, 0.0)]), torch.tensor([2]), None, None, 0)

        self.assertEqual(keep.tolist(), [True])

    def test_empty_frame(self) -> None:
        """
        Input: a frame without ground truth.
        Expected: an empty boolean mask.
        """
        keep = gt_keep_mask(
            _boxes([]),
            torch.zeros((0,), dtype=torch.long),
            torch.zeros((0,), dtype=torch.long),
            _CLASS_TABLE.max_distances,
            2,
        )

        self.assertEqual(keep.shape, (0,))
        self.assertEqual(keep.dtype, torch.bool)


class TestDetection3DSuiteClassTable(unittest.TestCase):
    """Unit tests for the detection suite built with a class table."""

    def test_max_distance_drops_ground_truth_only(self) -> None:
        """
        Input: a pedestrian ground truth box at 60 m, beyond its 50 m cap, a car box at 60 m
        and a prediction on each.
        Expected: the pedestrian ground truth is not counted while its prediction is, so its
        AP is undefined, and the car is untouched.
        """
        suite = Detection3DMetricSuite(
            components=[BoxCounts(), MeanAP(thresholds=(0.5,))],
            class_names=_CLASS_NAMES,
            class_table=_CLASS_TABLE,
            ranges=(MetricRange("0-200m", 0.0, 200.0),),
        )
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=prediction(
                            _boxes([(60.0, 0.0), (0.0, 60.0)]),
                            torch.tensor([0.9, 0.8]),
                            torch.tensor([0, 2]),
                        ),
                        gt_boxes=_boxes([(60.0, 0.0), (0.0, 60.0)]),
                        gt_labels=torch.tensor([0, 2]),
                    )
                ]
            )
        )

        report = suite.result(EvalStage.VAL)

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 1.0)
        self.assertEqual(report.metric_value(MetricKey(name="num_gts_pedestrian")), 0.0)
        self.assertEqual(report.metric_value(MetricKey(name="num_preds_pedestrian")), 1.0)
        self.assertAlmostEqual(report.metric_value(MetricKey(name="mAP_car")), 1.0)
        self.assertTrue(math.isnan(report.metric_value(MetricKey(name="mAP_pedestrian"))))

    def test_grouped_suite_matches_between_groups(self) -> None:
        """
        Input: a truck ground truth box predicted as a car, read per class and grouped.
        Expected: the per-class suite scores a miss for the truck, the grouped suite a hit for
        grouped_vehicle and reports no class key.
        """
        reports = []
        for grouped in (False, True):
            suite = Detection3DMetricSuite(
                components=[MeanAP(thresholds=(0.5,))],
                class_names=_CLASS_NAMES,
                class_table=_CLASS_TABLE,
                grouped=grouped,
                ranges=(),
            )
            suite.update(
                detection_eval_output(
                    [
                        detection_frame(
                            predictions=prediction(
                                _boxes([(10.0, 0.0)]), torch.tensor([0.9]), torch.tensor([0])
                            ),
                            gt_boxes=_boxes([(10.0, 0.0)]),
                            gt_labels=torch.tensor([1]),
                        )
                    ]
                )
            )
            reports.append(suite.result(EvalStage.VAL))
        per_class, grouped_report = reports

        self.assertAlmostEqual(per_class.metric_value(MetricKey(name="mAP_truck")), 0.0)
        self.assertAlmostEqual(
            grouped_report.metric_value(MetricKey(name="mAP_grouped_vehicle")), 1.0
        )
        self.assertNotIn(MetricKey(name="mAP_truck"), grouped_report.metric_names())

    def test_rejects_a_table_of_other_classes(self) -> None:
        """
        Input: a suite whose class names are the table classes in another order.
        Expected: ValueError, the settings would be read at the wrong labels.
        """
        with self.assertRaisesRegex(ValueError, "class_table describes the classes"):
            Detection3DMetricSuite(
                components=[BoxCounts()],
                class_names=("truck", "car", "pedestrian"),
                class_table=_CLASS_TABLE,
            )

    def test_grouped_needs_a_table(self) -> None:
        """
        Input: a grouped suite without a class table.
        Expected: ValueError, nothing names the groups.
        """
        with self.assertRaisesRegex(ValueError, "grouped needs a class_table"):
            Detection3DMetricSuite(components=[BoxCounts()], class_names=_CLASS_NAMES, grouped=True)


if __name__ == "__main__":
    unittest.main()
