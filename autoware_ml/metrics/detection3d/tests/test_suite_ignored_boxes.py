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

"""Unit tests for the ground truth boxes the detection suite ignores outside its point filter."""

import unittest

import numpy as np
import torch

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.matching import Detection3DState, GreedyMatcher
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.structures import Detection3DSample
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)

_CLASS_NAMES = ("car", "pedestrian")
_GROUPED_NAMES = ("car", "motorcycle", "bicycle")
_GROUPED_TABLE = Detection3DClassTable.from_catalog(
    {
        "car": {"group": "grouped_vehicle", "max_distance": 100.0, "motion_model": "wheeled"},
        "motorcycle": {
            "group": "grouped_two_wheeler",
            "max_distance": 100.0,
            "motion_model": "wheeled",
        },
        "bicycle": {
            "group": "grouped_two_wheeler",
            "max_distance": 100.0,
            "motion_model": "wheeled",
        },
    },
    _GROUPED_NAMES,
)


def _boxes(*xs: float) -> torch.Tensor:
    """Unit boxes on the x axis."""
    boxes = torch.zeros((len(xs), 9), dtype=torch.float32)
    boxes[:, 0] = torch.tensor(xs)
    boxes[:, 3:6] = 1.0
    return boxes


def _band_suite(
    min_num_points: int, max_num_points: int | None, thresholds: tuple[float, ...] = (2.0,)
) -> Detection3DMetricSuite:
    """A car suite that counts the boxes inside one band of lidar point counts."""
    return Detection3DMetricSuite(
        components=[BoxCounts(), MeanAP(stages=("val",), thresholds=thresholds)],
        class_names=_CLASS_NAMES,
        min_num_points=min_num_points,
        max_num_points=max_num_points,
        ranges=(MetricRange("0-100m", 0.0, 100.0),),
    )


def _band_report(
    suite: Detection3DMetricSuite,
    pred_xs: tuple[float, ...],
    gt_xs: tuple[float, ...],
    gt_points: list[int],
) -> MetricReport:
    """Score one frame of cars on the x axis, the predictions scored in falling order."""
    suite.update(
        detection_eval_output(
            [
                detection_frame(
                    prediction(
                        _boxes(*pred_xs),
                        torch.linspace(0.9, 0.5, len(pred_xs)),
                        torch.zeros(len(pred_xs), dtype=torch.long),
                    ),
                    _boxes(*gt_xs),
                    torch.zeros(len(gt_xs), dtype=torch.long),
                    torch.tensor(gt_points),
                )
            ]
        )
    )
    return suite.result(EvalStage.VAL)


def _report(
    pred_xs: tuple[float, ...],
    gt_xs: tuple[float, ...],
    gt_points: list[int],
    thresholds: tuple[float, ...] = (2.0,),
) -> MetricReport:
    """Score one frame of cars on the x axis with a point filter of 2."""
    return _band_report(_band_suite(2, None, thresholds), pred_xs, gt_xs, gt_points)


def _grouped_report(
    gt_xs: tuple[float, ...], gt_labels: list[int], gt_points: list[int], pred_label: int
) -> MetricReport:
    """Score one frame and one prediction at 30.3 m with the two wheelers grouped."""
    suite = Detection3DMetricSuite(
        components=[MeanAP(stages=("val",), thresholds=(2.0,))],
        class_names=_GROUPED_NAMES,
        min_num_points=2,
        class_table=_GROUPED_TABLE,
        grouped=True,
        ranges=(MetricRange("0-100m", 0.0, 100.0),),
    )
    suite.update(
        detection_eval_output(
            [
                detection_frame(
                    prediction(_boxes(30.3), torch.tensor([0.9]), torch.tensor([pred_label])),
                    _boxes(*gt_xs),
                    torch.tensor(gt_labels),
                    torch.tensor(gt_points),
                )
            ]
        )
    )
    return suite.result(EvalStage.VAL)


def _ap(report: MetricReport, name: str = "car") -> float:
    """AP of one class in the report."""
    return report.metric_value(MetricKey(name=f"mAP_{name}"))


class TestIgnoredBoxes(unittest.TestCase):
    """A prediction that claims a box below the point filter counts neither way."""

    def test_the_prediction_on_an_occluded_box_is_no_false_positive(self) -> None:
        """
        Input: a seen car at 10 m, an occluded car at 30 m, predictions on both.
        Expected: the occluded box leaves the ground truth and its prediction the curve.
        Check: one GT box and an AP of 1.
        """
        report = _report((10.5, 30.5), (10.0, 30.0), [5, 1])

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 1.0)
        self.assertAlmostEqual(_ap(report), 1.0)

    def test_a_prediction_on_empty_road_stays_a_false_positive(self) -> None:
        """
        Input: the frame of the previous test with the second prediction on empty road.
        Expected: a prediction that claims no box stays a false positive and ranks above the
          true positive.
        Check: the AP drops below 1.
        """
        report = _report((50.0, 10.5), (10.0, 30.0), [5, 1])

        self.assertLess(_ap(report), 1.0)

    def test_a_duplicate_on_an_occluded_box_stays_a_false_positive(self) -> None:
        """
        Input: the seen car, two predictions on the occluded car scored above the prediction on
          the seen car.
        Expected: one prediction claims the occluded box, the second is a false positive ranked
          above the true positive.
        Check: the AP drops below 1.
        """
        suite = Detection3DMetricSuite(
            components=[MeanAP(stages=("val",), thresholds=(2.0,))],
            class_names=_CLASS_NAMES,
            min_num_points=2,
            ranges=(MetricRange("0-100m", 0.0, 100.0),),
        )
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        prediction(
                            _boxes(30.5, 30.2, 10.5),
                            torch.tensor([0.9, 0.8, 0.7]),
                            torch.zeros(3, dtype=torch.long),
                        ),
                        _boxes(10.0, 30.0),
                        torch.zeros(2, dtype=torch.long),
                        torch.tensor([5, 1]),
                    )
                ]
            )
        )

        self.assertLess(_ap(suite.result(EvalStage.VAL)), 1.0)

    def test_the_claim_follows_the_threshold_of_the_match(self) -> None:
        """
        Input: an occluded car at 30 m and a prediction 1.5 m from it, ahead of the true positive
          on the seen car, matched at 1 m and at 2 m.
        Expected: at 2 m the prediction claims the ignored box, at 1 m it reaches no box and stays a
          false positive.
        Check: the AP is 1 at 2 m and below 1 at 1 m, so the mean lies between.
        """
        report = _report((31.5, 10.5), (10.0, 30.0), [5, 1], thresholds=(1.0, 2.0))

        self.assertLess(_ap(report), 1.0)
        self.assertGreater(_ap(report), _ap(_report((31.5, 10.5), (10.0, 30.0), [5, 1], (1.0,))))

    def test_a_seen_box_takes_its_prediction_before_an_occluded_one(self) -> None:
        """
        Input: a seen car at 10 m, an occluded car at 11 m and one prediction at 10.6 m.
        Expected: the prediction matches the seen box although the occluded box is in reach too.
        Check: an AP of 1.
        """
        self.assertAlmostEqual(_ap(_report((10.6,), (10.0, 11.0), [5, 1])), 1.0)

    def test_without_a_point_filter_nothing_is_ignored(self) -> None:
        """
        Input: a suite without a point filter and a box with one point.
        Expected: the box counts.
        Check: two GT boxes.
        """
        suite = Detection3DMetricSuite(
            components=[BoxCounts()],
            class_names=_CLASS_NAMES,
            ranges=(MetricRange("0-100m", 0.0, 100.0),),
        )
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        prediction(_boxes(), torch.zeros(0), torch.zeros(0, dtype=torch.long)),
                        _boxes(10.0, 30.0),
                        torch.zeros(2, dtype=torch.long),
                        torch.tensor([5, 1]),
                    )
                ]
            )
        )

        report = suite.result(EvalStage.VAL)

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 2.0)


class TestPointCountBand(unittest.TestCase):
    """A suite with both point bounds scores one band of point counts."""

    def test_a_band_counts_only_the_boxes_inside_it(self) -> None:
        """Test that a band of 2 to 9 points counts its boxes and ignores the boxes outside.

        Input: cars at 10 m with 5 points, at 30 m with 20 points and at 50 m with 1 point, and a
          prediction on each, those on the 30 m and the 50 m car scored above the one at 10 m.
        Expected: only the 10 m car counts. The predictions on the cars above and below the band
          claim ignored boxes, so they are no false positives.
        Check: one GT box and an AP of 1.
        """
        report = _band_report(_band_suite(2, 9), (30.5, 50.5, 10.5), (10.0, 30.0, 50.0), [5, 20, 1])

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 1.0)
        self.assertAlmostEqual(_ap(report), 1.0)

    def test_the_upper_bound_counts_a_box_that_holds_exactly_that_many_points(self) -> None:
        """Test that a box with exactly max_num_points points counts and one more point does not.

        Input: a band of 2 to 9 points, cars with 9 and with 10 points.
        Expected: the car with 9 points counts, the car with 10 is ignored.
        Check: one GT box.
        """
        report = _band_report(_band_suite(2, 9), (), (10.0, 30.0), [9, 10])

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 1.0)

    def test_adjacent_bands_split_the_boxes_between_them(self) -> None:
        """Test that the bands 0 to 1, 2 to 9 and 10 or more points count every box once.

        Input: cars with 0, 1, 2, 9, 10 and 300 points, scored by the three bands.
        Expected: the bands count two boxes each, six in all, as many as the frame holds.
        Check: two GT boxes in every band.
        """
        gt_xs = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        gt_points = [0, 1, 2, 9, 10, 300]
        for low, high in ((0, 1), (2, 9), (10, None)):
            with self.subTest(band=(low, high)):
                report = _band_report(_band_suite(low, high), (), gt_xs, gt_points)
                self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 2.0)

    def test_a_counted_box_claims_the_prediction_on_a_nearer_box_outside_the_band(self) -> None:
        """Test that a missed box in the band takes the prediction on a dense box next to it.

        Input: a car with 200 points at 10 m, a car with 5 points at 13 m and one prediction
          exactly on the first, scored by the band of 2 to 9 points at 2 m and at 4 m.
        Expected: the car in the band is 3 m away, so it claims the prediction at 4 m only.
        Check: an AP of 0 at 2 m and of 1 at 4 m.
        """
        for threshold, expected in ((2.0, 0.0), (4.0, 1.0)):
            with self.subTest(threshold=threshold):
                suite = _band_suite(2, 9, (threshold,))
                report = _band_report(suite, (10.0,), (10.0, 13.0), [200, 5])
                self.assertAlmostEqual(_ap(report), expected)

    def test_an_upper_bound_below_the_lower_bound_is_refused(self) -> None:
        """Test that a band whose upper bound lies below its lower bound fails at build.

        Input: min_num_points 10 and max_num_points 9.
        Expected: a ValueError naming both bounds.
        """
        with self.assertRaisesRegex(ValueError, r"max_num_points \(9\).*min_num_points \(10\)"):
            _band_suite(10, 9)

    def test_an_upper_bound_alone_needs_the_point_counts(self) -> None:
        """Test that a suite with only an upper bound asks for the point counts and fails without.

        Input: a suite with max_num_points 1 and no lower bound, then a frame without point
          counts.
        Expected: the suite requires the point counts and refuses the frame.
        Check: the requirement flag and a ValueError at update.
        """
        suite = _band_suite(0, 1)

        self.assertTrue(suite.requirements().gt_num_points)
        with self.assertRaisesRegex(ValueError, "carries no gt_num_points"):
            suite.update(
                detection_eval_output(
                    [
                        detection_frame(
                            prediction(_boxes(), torch.zeros(0), torch.zeros(0, dtype=torch.long)),
                            _boxes(10.0),
                            torch.zeros(1, dtype=torch.long),
                        )
                    ]
                )
            )


class TestGroupedIgnoredBoxes(unittest.TestCase):
    """With class groups the claims run between the grouped classes, as the matching does."""

    def test_a_prediction_of_a_group_member_claims_an_occluded_box(self) -> None:
        """
        Input: a seen motorcycle at 10 m, an occluded motorcycle at 30 m and a bicycle prediction
          on the occluded one, both two wheelers.
        Expected: the prediction claims the occluded box of its group.
        Check: an AP of 0, the seen box is missed and no false positive ranks.
        """
        report = _grouped_report((10.0, 30.0), [1, 1], [5, 1], 2)

        self.assertAlmostEqual(_ap(report, "grouped_two_wheeler"), 0.0)

    def test_a_prediction_of_another_group_claims_nothing(self) -> None:
        """
        Input: the frame of the previous test with a car prediction on the occluded box.
        Expected: the car prediction is a false positive of its own group.
        Check: the vehicle group has no ground truth and its AP is undefined.
        """
        report = _grouped_report((10.0, 30.0), [1, 1], [5, 1], 0)

        self.assertTrue(np.isnan(_ap(report, "grouped_vehicle")))


class TestGreedyMatcher(unittest.TestCase):
    """The claim pass every matching metric shares."""

    def test_a_prediction_without_a_counted_box_claims_an_ignored_one(self) -> None:
        """
        Input: one counted box, one ignored box and three predictions in score order, the first on
          the counted box and the others on the ignored box.
        Expected: the first matches, the second claims the ignored box, the third stays unmatched.
        """
        match = GreedyMatcher(
            [np.array([[0.1], [5.0], [5.0]])],
            [np.array([[5.0], [0.2], [0.3]])],
            np.array([0.9, 0.8, 0.7]),
        ).match(1.0)

        self.assertEqual(match.is_tp.tolist(), [True, False, False])
        self.assertEqual(match.ignored.tolist(), [False, True, False])
        self.assertEqual(match.matched_gt_index.tolist(), [0, -1, -1])

    def test_every_threshold_starts_with_all_boxes_unclaimed(self) -> None:
        """
        Input: one counted box and two predictions, the more confident one 2.0 away and the other
          0.5 away, matched at the threshold 3.0 and then at 1.0 by the same matcher.
        Expected: the confident prediction takes the box at 3.0, the near one takes it at 1.0.
        """
        matcher = GreedyMatcher(
            [np.array([[2.0], [0.5]])], [np.zeros((2, 0))], np.array([0.9, 0.8])
        )

        self.assertEqual(matcher.match(3.0).is_tp.tolist(), [True, False])
        self.assertEqual(matcher.match(1.0).is_tp.tolist(), [False, True])

    def test_a_prediction_claims_only_a_box_of_its_frame(self) -> None:
        """
        Input: two frames. The first has one prediction on its one counted box. The second has
          two counted boxes and one ignored box, a prediction next to the ignored box and a
          prediction next to the second counted box.
        Expected: the first prediction matches box 0, the second claims the ignored box of its
          frame, the third matches box 2, counted through the frames.
        """
        match = GreedyMatcher(
            [np.array([[0.1]]), np.array([[5.0, 5.0], [5.0, 0.2]])],
            [np.zeros((1, 0)), np.array([[0.3], [5.0]])],
            np.array([0.9, 0.8, 0.7]),
        ).match(1.0)

        self.assertEqual(match.is_tp.tolist(), [True, False, True])
        self.assertEqual(match.ignored.tolist(), [False, True, False])
        self.assertEqual(match.matched_gt_index.tolist(), [0, -1, 2])

    def test_no_prediction_gives_an_empty_match(self) -> None:
        """
        Input: a matcher without any frame.
        Expected: empty match arrays.
        """
        match = GreedyMatcher([], [], np.zeros(0)).match(1.0)

        self.assertEqual(match.is_tp.tolist(), [])
        self.assertEqual(match.matched_gt_index.tolist(), [])
        self.assertEqual(match.ignored.tolist(), [])


class TestIgnoredState(unittest.TestCase):
    """The match curve leaves out the predictions on ignored boxes."""

    def test_the_curve_drops_the_prediction_on_an_ignored_box(self) -> None:
        sample = Detection3DSample(
            pred_boxes=_boxes(10.2, 30.2),
            pred_scores=torch.tensor([0.9, 0.8]),
            pred_labels=torch.zeros(2, dtype=torch.long),
            gt_boxes=_boxes(10.0),
            gt_labels=torch.zeros(1, dtype=torch.long),
            ignored_gt_boxes=_boxes(30.0),
            ignored_gt_labels=torch.zeros(1, dtype=torch.long),
        )
        curve = Detection3DState(samples=[sample], class_names=("car",)).match_curve(0, 1.0)

        self.assertEqual(curve.scores.tolist(), [0.8999999761581421])
        self.assertEqual(curve.true_positive.tolist(), [True])


if __name__ == "__main__":
    unittest.main()
