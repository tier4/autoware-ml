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

"""Unit tests for the Pascal VOC mean average precision."""

from __future__ import annotations

import math
import unittest

from jaxtyping import Float32, Int64
import numpy as np

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection2d.suite import Detection2DState
from autoware_ml.metrics.detection2d.voc_map import VOCMeanAP
from autoware_ml.metrics.report import MetricReport

CLASS_NAMES = ("car", "truck", "pedestrian")


class TestVOCMeanAP(unittest.TestCase):
    """Unit tests for VOCMeanAP."""

    @staticmethod
    def _state(
        images: list[
            tuple[
                Float32[np.ndarray, "num_preds 4"],
                Float32[np.ndarray, " num_preds"],
                Int64[np.ndarray, " num_preds"],
                Float32[np.ndarray, "num_gts 4"],
                Int64[np.ndarray, " num_gts"],
            ]
        ],
    ) -> Detection2DState:
        """Build the state of the given images.

        Args:
            images: Predicted boxes, scores and labels, then ground truth boxes and labels, of
                every image.

        Returns:
            The state of the images, with the class names of the tests.
        """
        return Detection2DState(
            pred_bboxes=[image[0] for image in images],
            pred_scores=[image[1] for image in images],
            pred_labels=[image[2] for image in images],
            gt_bboxes=[image[3] for image in images],
            gt_labels=[image[4] for image in images],
            class_names=CLASS_NAMES,
        )

    @staticmethod
    def _random_state(seed: int) -> Detection2DState:
        """Build six seeded images of up to 5 ground truth boxes and 9 noisy predictions.

        Args:
            seed: Seed of the images.

        Returns:
            The state of the images.
        """
        generator = np.random.default_rng(seed)
        images = []
        for _ in range(6):
            num_gts, num_preds = int(generator.integers(0, 6)), int(generator.integers(0, 10))
            corner = generator.uniform(0.0, 300.0, (num_gts, 2))
            size = generator.uniform(4.0, 120.0, (num_gts, 2))
            gt_bboxes = np.concatenate([corner, corner + size], axis=1).astype(np.float32)
            if num_gts:
                source = gt_bboxes[generator.integers(0, num_gts, num_preds)]
            else:
                source = np.full((num_preds, 4), 50.0, np.float32)
            pred_bboxes = (source + generator.normal(0.0, 6.0, (num_preds, 4))).astype(np.float32)
            images.append(
                (
                    pred_bboxes,
                    generator.random(num_preds).astype(np.float32),
                    generator.integers(0, 3, num_preds).astype(np.int64),
                    gt_bboxes,
                    generator.integers(0, 3, num_gts).astype(np.int64),
                )
            )
        return TestVOCMeanAP._state(images)

    @staticmethod
    def _values(report: MetricReport) -> dict[str, float]:
        """Read a report by metric name.

        Args:
            report: Report of one metric.

        Returns:
            Every value by its name.
        """
        return {key.name: report.metric_value(key) for key in report.metric_names()}

    def test_matches_the_mmdet_voc_metric_on_seeded_images(self) -> None:
        """Test that the APs equal those of the VOC metric of mmdet on seeded images.

        Input: six seeded images of noisy predictions around ground truth boxes of three
        classes, seeds 0 and 1, IoU thresholds 0.5 and 0.75, with the 11-point and the exact
        averaging.
        Expected: the APs of the reference port of mmdet's ``VOCMetric`` and ``eval_map``,
        which gives the VOC mAP of the official RT-DETR evaluation on T4 val (0.5870 against
        0.5871).
        Check: ``mAP``, ``AP50``, ``AP75`` and every per-class AP, exactly.
        """
        expected = {
            (0, "eleven_points"): {
                "mAP": 0.1056397370994091,
                "AP50": 0.1430976539850235,
                "AP75": 0.06818182021379471,
                "AP50_car": 0.21212123334407806,
                "AP50_truck": 0.08080808073282242,
                "AP50_pedestrian": 0.13636364042758942,
                "AP75_car": 0.1818181872367859,
                "AP75_truck": 0.022727273404598236,
                "AP75_pedestrian": 0.0,
            },
            (0, "area"): {
                "mAP": 0.09683641791343689,
                "AP50": 0.13117283582687378,
                "AP75": 0.0625,
                "AP50_car": 0.1944444477558136,
                "AP50_truck": 0.07407407462596893,
                "AP50_pedestrian": 0.125,
                "AP75_car": 0.1666666716337204,
                "AP75_truck": 0.02083333395421505,
                "AP75_pedestrian": 0.0,
            },
            (1, "eleven_points"): {
                "mAP": 0.1746031790971756,
                "AP50": 0.19191919267177582,
                "AP75": 0.15728716552257538,
                "AP50_car": 0.1515151560306549,
                "AP50_truck": 0.3636363744735718,
                "AP50_pedestrian": 0.06060606241226196,
                "AP75_car": 0.1515151560306549,
                "AP75_truck": 0.25974026322364807,
                "AP75_pedestrian": 0.06060606241226196,
            },
            (1, "area"): {
                "mAP": 0.15996472537517548,
                "AP50": 0.18377424776554108,
                "AP75": 0.13615520298480988,
                "AP50_car": 0.13333334028720856,
                "AP50_truck": 0.380952388048172,
                "AP50_pedestrian": 0.03703703731298447,
                "AP75_car": 0.13333334028720856,
                "AP75_truck": 0.2380952388048172,
                "AP75_pedestrian": 0.03703703731298447,
            },
        }
        for (seed, averaging), expected_values in expected.items():
            metric = VOCMeanAP(iou_thresholds=(0.5, 0.75), averaging=averaging)
            values = self._values(metric.evaluate(self._random_state(seed), EvalStage.TEST))
            for name, value in expected_values.items():
                with self.subTest(seed=seed, averaging=averaging, name=name):
                    self.assertEqual(values[name], value)

    def test_ranks_by_score_and_counts_a_second_match_as_false(self) -> None:
        """Test the AP of one class on a case worked out by hand.

        Input: one image with two ground truth cars, and three car predictions: the first,
        scored 0.9, on the first box, the second, scored 0.8, on the first box again, the
        third, scored 0.7, on the second box. IoU threshold 0.5.
        Expected: by score the matches are true, false (the box is claimed), true, so the
        precisions are 1, 1/2, 2/3 at recalls 1/2, 1/2, 1. The 11-point AP is
        (6 * 1 + 5 * 2/3) / 11 = 0.8485, the exact AP 1/2 * 1 + 1/2 * 2/3 = 0.8333.
        Check: ``mAP`` and ``mAP_car`` of both averagings, to float32 precision.
        """
        gt_bboxes = np.array([[0.0, 0.0, 19.0, 19.0], [50.0, 50.0, 69.0, 69.0]], np.float32)
        state = self._state(
            [
                (
                    np.array(
                        [[0.0, 0.0, 19.0, 19.0], [1.0, 1.0, 19.0, 19.0], [50.0, 50.0, 69.0, 69.0]],
                        np.float32,
                    ),
                    np.array([0.9, 0.8, 0.7], np.float32),
                    np.array([0, 0, 0], np.int64),
                    gt_bboxes,
                    np.array([0, 0], np.int64),
                )
            ]
        )
        cases = (("eleven_points", (6.0 + 5.0 * 2.0 / 3.0) / 11.0), ("area", 0.5 + 0.5 * 2.0 / 3.0))
        for averaging, expected in cases:
            with self.subTest(averaging=averaging):
                values = self._values(VOCMeanAP(averaging=averaging).evaluate(state, EvalStage.VAL))
                self.assertAlmostEqual(values["mAP"], expected, places=6)
                self.assertAlmostEqual(values["mAP_car"], expected, places=6)

    def test_a_match_at_the_threshold_counts(self) -> None:
        """Test that a prediction whose IoU equals the threshold matches.

        Input: a car ``(0, 0, 9, 9)`` and its prediction ``(0, 0, 19, 9)``, which overlap by
        an IoU of exactly 0.5 with the last pixel counted (100 / 200).
        Expected: a true positive at the threshold 0.5, so the AP is 1.
        Check: ``mAP``.
        """
        state = self._state(
            [
                (
                    np.array([[0.0, 0.0, 19.0, 9.0]], np.float32),
                    np.array([0.9], np.float32),
                    np.array([0], np.int64),
                    np.array([[0.0, 0.0, 9.0, 9.0]], np.float32),
                    np.array([0], np.int64),
                )
            ]
        )

        values = self._values(VOCMeanAP().evaluate(state, EvalStage.VAL))

        self.assertEqual(values["mAP"], 1.0)

    def test_eleven_points_keep_the_recall_thresholds_of_mmdet(self) -> None:
        """Test that a recall of exactly 0.3 misses the 0.3 point, as it does in mmdet.

        Input: ten ground truth cars and three predictions, each on one of them, so the
        recalls rise to 0.1, 0.2 and 0.3 at a precision of 1.
        Expected: the float64 recall 0.3 stays below the threshold ``np.arange`` gives as
        0.30000000000000004, so only the points 0, 0.1 and 0.2 have a precision of 1 and the
        AP is 3/11. Exact thresholds, or float32 recalls, would give 4/11.
        Check: ``mAP``, to float32 precision.
        """
        corners = np.arange(10, dtype=np.float32)[:, None] * 30.0
        gt_bboxes = np.concatenate(
            [corners, corners * 0.0, corners + 19.0, corners * 0.0 + 19.0], 1
        )
        state = self._state(
            [
                (
                    gt_bboxes[:3],
                    np.array([0.9, 0.8, 0.7], np.float32),
                    np.zeros(3, np.int64),
                    gt_bboxes,
                    np.zeros(10, np.int64),
                )
            ]
        )

        values = self._values(VOCMeanAP().evaluate(state, EvalStage.VAL))

        self.assertAlmostEqual(values["mAP"], 3.0 / 11.0, places=6)

    def test_overlaps_count_the_last_pixel(self) -> None:
        """Test that the overlaps span ``x_max - x_min + 1`` pixels, as VOCMetric counts them.

        Input: a 10 x 10 box, ``(0, 0, 9, 9)``, against itself and against ``(5, 0, 14, 9)``.
        Expected: an IoU of 1, then 50 / 150 = 1/3. Spanning ``x_max - x_min`` pixels would
        give 36 / 126 instead.
        Check: the IoUs, to float32 precision.
        """
        box = np.array([[0.0, 0.0, 9.0, 9.0]], np.float32)
        ious = VOCMeanAP.legacy_overlaps(
            box, np.array([[0.0, 0.0, 9.0, 9.0], [5.0, 0.0, 14.0, 9.0]], np.float32)
        )

        np.testing.assert_allclose(ious, [[1.0, 1.0 / 3.0]], rtol=1e-6)

    def test_classes_without_ground_truth_are_left_out(self) -> None:
        """Test that a class without ground truth boxes stays out of the mean and the keys.

        Input: one image with a perfect car prediction and a truck prediction, but only a car
        ground truth box. Then the same image without any ground truth box.
        Expected: ``mAP`` is the car AP of 1, with no truck or pedestrian key. Without ground
        truth, ``mAP`` is NaN and alone, so the monitored key still exists.
        Check: the reported names and values.
        """
        car = np.array([[0.0, 0.0, 19.0, 19.0]], np.float32)
        predictions = (
            np.array([[0.0, 0.0, 19.0, 19.0], [40.0, 40.0, 59.0, 59.0]], np.float32),
            np.array([0.9, 0.8], np.float32),
            np.array([0, 1], np.int64),
        )
        with_car = self._state([(*predictions, car, np.array([0], np.int64))])
        without_gt = self._state(
            [(*predictions, np.zeros((0, 4), np.float32), np.zeros(0, np.int64))]
        )

        values = self._values(VOCMeanAP().evaluate(with_car, EvalStage.TEST))
        self.assertEqual(
            values, {"mAP": 1.0, "mAP_car": 1.0, "AP50": 1.0, "AP50_car": 1.0, "gt_count_car": 1.0}
        )
        values = self._values(VOCMeanAP().evaluate(without_gt, EvalStage.TEST))
        self.assertEqual(list(values), ["mAP"])
        self.assertTrue(math.isnan(values["mAP"]))

    def test_validation_reports_only_the_means(self) -> None:
        """Test that validation reports the means and test the per-threshold details.

        Input: the seeded images of seed 0, thresholds 0.5 and 0.75, at both stages.
        Expected: validation reports ``mAP`` and ``mAP_<class>``. Test adds ``AP50``,
        ``AP75``, their per-class keys and ``gt_count_<class>``.
        Check: the reported names of each stage.
        """
        metric = VOCMeanAP(iou_thresholds=(0.5, 0.75))
        state = self._random_state(0)

        val_names = set(self._values(metric.evaluate(state, EvalStage.VAL)))
        test_names = set(self._values(metric.evaluate(state, EvalStage.TEST)))

        per_class = {f"mAP_{name}" for name in CLASS_NAMES}
        self.assertEqual(val_names, {"mAP"} | per_class)
        details = {"AP50", "AP75"} | {
            f"{prefix}_{name}" for prefix in ("AP50", "AP75", "gt_count") for name in CLASS_NAMES
        }
        self.assertEqual(test_names, val_names | details)

    def test_rejects_thresholds_outside_the_unit_interval(self) -> None:
        """Test that IoU thresholds outside (0, 1], or none, are refused when built.

        Input: no threshold, a threshold of 0 and one of 1.5. Then the bound 1.
        Expected: the first three refused, the bound accepted.
        Check: the ValueError of each refused setting, a metric for the bound.
        """
        for thresholds in ((), (0.0,), (1.5,)):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                VOCMeanAP(iou_thresholds=thresholds)
        with self.subTest(thresholds=(1.0,)):
            VOCMeanAP(iou_thresholds=(1.0,))


if __name__ == "__main__":
    unittest.main()
