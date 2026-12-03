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

"""Unit tests for the 2D detection metric suite and its eval output."""

from __future__ import annotations

import math
import unittest

from jaxtyping import Float32, Int64
from pydantic import ValidationError
import torch

from autoware_ml.dataclasses.models.detection2d.predictions import Detection2DSamplePredictions
from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection2d.suite import Detection2DMetricSuite
from autoware_ml.metrics.detection2d.voc_map import VOCMeanAP
from autoware_ml.metrics.eval_output import (
    Detection2DEvalFrame,
    Detection2DEvalOutput,
    EvalOutput,
    MetricRequirements,
)
from autoware_ml.metrics.filters import CorridorFilter

CLASS_NAMES = ("car", "pedestrian")


class TestDetection2DMetricSuite(unittest.TestCase):
    """Unit tests for Detection2DMetricSuite and the 2D detection eval output."""

    @staticmethod
    def _frame(
        pred_bboxes: Float32[torch.Tensor, "num_preds 4"],
        pred_labels: Int64[torch.Tensor, " num_preds"],
        gt_bboxes: Float32[torch.Tensor, "num_gts 4"],
        gt_labels: Int64[torch.Tensor, " num_gts"],
    ) -> Detection2DEvalFrame:
        """Build one image, every prediction scored 0.9.

        Args:
            pred_bboxes: Predicted boxes.
            pred_labels: Class index of every predicted box.
            gt_bboxes: Ground truth boxes.
            gt_labels: Class index of every ground truth box.

        Returns:
            The eval frame of the image.
        """
        return Detection2DEvalFrame(
            predictions=Detection2DSamplePredictions(
                bboxes_2d=pred_bboxes,
                scores_2d=torch.full((pred_bboxes.shape[0],), 0.9),
                labels_2d=pred_labels,
            ),
            gt_bboxes=gt_bboxes,
            gt_labels=gt_labels,
        )

    def test_accumulates_the_images_of_every_batch(self) -> None:
        """Test that the suite keeps every image of every batch and scores them together.

        Input: two batches, the first with a car image whose car is found and a pedestrian
        image whose pedestrian is missed, the second with an image of a car found once and
        a false pedestrian.
        Expected: the state holds the three images in order, the frame count is 3, and the
        test report gives the car an AP of 1 and the pedestrian 0, so ``mAP`` 0.5.
        Check: the state arrays, the frame count, the report and the ``det2d`` prefix the eval
        mixin logs it under.
        """
        car, pedestrian = (
            torch.tensor([[0.0, 0.0, 19.0, 19.0]]),
            torch.tensor([[30.0, 0.0, 39.0, 29.0]]),
        )
        empty_bboxes, empty_labels = torch.zeros((0, 4)), torch.zeros(0, dtype=torch.int64)
        first = EvalOutput(
            detection2d=Detection2DEvalOutput(
                frames=[
                    self._frame(car, torch.tensor([0]), car, torch.tensor([0])),
                    self._frame(empty_bboxes, empty_labels, pedestrian, torch.tensor([1])),
                ]
            )
        )
        second = EvalOutput(
            detection2d=Detection2DEvalOutput(
                frames=[
                    self._frame(
                        torch.cat([car, pedestrian + 100.0]),
                        torch.tensor([0, 1]),
                        car,
                        torch.tensor([0]),
                    )
                ]
            )
        )
        suite = Detection2DMetricSuite(components=[VOCMeanAP()], class_names=CLASS_NAMES)
        suite.bind_stage(EvalStage.TEST)

        suite.update(first)
        suite.update(second)
        state = suite.state_for(None, suite.components[0].filter)
        report = suite.result(EvalStage.TEST)

        self.assertEqual([len(boxes) for boxes in state.pred_bboxes], [1, 0, 2])
        self.assertEqual([labels.tolist() for labels in state.gt_labels], [[0], [1], [0]])
        self.assertEqual(state.class_names, CLASS_NAMES)
        self.assertEqual(suite.frame_count(suite.components[0].filter), 3)
        values = report.to_log_dict("test")
        self.assertEqual(values["test/mAP_car"], 1.0)
        self.assertEqual(values["test/mAP_pedestrian"], 0.0)
        self.assertEqual(values["test/mAP"], 0.5)
        self.assertEqual(suite.prefix, "det2d")

    def test_reports_nan_without_any_image(self) -> None:
        """Test that a suite without images reports a NaN mAP and warns.

        Input: a suite computed before any update, as an empty evaluation dataset leaves it.
        Expected: ``mAP`` alone, NaN, so the monitored key exists, and a warning naming the
        empty dataset.
        Check: the reported values and the warning.
        """
        suite = Detection2DMetricSuite(components=[VOCMeanAP()], class_names=CLASS_NAMES)

        with self.assertLogs("autoware_ml.metrics.detection2d.suite", level="WARNING") as logs:
            report = suite.result(EvalStage.VAL)

        values = report.to_log_dict("val")
        self.assertEqual(list(values), ["val/mAP"])
        self.assertTrue(math.isnan(values["val/mAP"]))
        self.assertIn("accumulated no image", logs.output[0])

    def test_refuses_labels_outside_the_classes_and_non_finite_values(self) -> None:
        """Test that an image the metrics would score silently wrong is refused at update.

        Input: images of two classes with, in turn, a ground truth label 2, a ground truth
        label -1, a predicted label 5, a NaN ground truth box, an infinite predicted box and a
        NaN score.
        Expected: each refused, instead of a box left out of every class or every match.
        Check: the ValueError of each.
        """
        box = torch.tensor([[0.0, 0.0, 19.0, 19.0]])
        nan_box = torch.tensor([[0.0, float("nan"), 19.0, 19.0]])
        infinite_box = torch.tensor([[0.0, 0.0, float("inf"), 19.0]])
        cases = (
            ("ground truth label 2", box, torch.tensor([0]), box, torch.tensor([2]), 0.9),
            ("ground truth label -1", box, torch.tensor([0]), box, torch.tensor([-1]), 0.9),
            ("predicted label 5", box, torch.tensor([5]), box, torch.tensor([0]), 0.9),
            ("NaN ground truth box", box, torch.tensor([0]), nan_box, torch.tensor([0]), 0.9),
            (
                "infinite predicted box",
                infinite_box,
                torch.tensor([0]),
                box,
                torch.tensor([0]),
                0.9,
            ),
            ("NaN score", box, torch.tensor([0]), box, torch.tensor([0]), float("nan")),
        )
        for name, pred_bboxes, pred_labels, gt_bboxes, gt_labels, score in cases:
            frame = Detection2DEvalFrame(
                predictions=Detection2DSamplePredictions(
                    bboxes_2d=pred_bboxes, scores_2d=torch.tensor([score]), labels_2d=pred_labels
                ),
                gt_bboxes=gt_bboxes,
                gt_labels=gt_labels,
            )
            suite = Detection2DMetricSuite(components=[VOCMeanAP()], class_names=CLASS_NAMES)
            with self.subTest(case=name), self.assertRaises(ValueError):
                suite.update(EvalOutput(detection2d=Detection2DEvalOutput(frames=[frame])))

    def test_requires_the_2d_detection_images(self) -> None:
        """Test that the suite asks for the 2D detection images and refuses an output without.

        Input: the requirements of the suite, checked against an empty eval output, and an
        update with that output.
        Expected: the requirements name the missing ``detection2d frames``, and the update
        raises instead of counting nothing.
        Check: the missing parts and the ValueError.
        """
        suite = Detection2DMetricSuite(components=[VOCMeanAP()], class_names=CLASS_NAMES)

        self.assertEqual(suite.requirements(), MetricRequirements(detection2d=True))
        self.assertEqual(
            list(suite.requirements().check_requirements(EvalOutput())), ["detection2d frames"]
        )
        with self.assertRaises(ValueError):
            suite.update(EvalOutput())

    def test_refuses_ranges_and_filters(self) -> None:
        """Test that the distance ranges and the filters of 3D detection are refused.

        Input: a suite given a range, and one whose metric has a corridor filter.
        Expected: refused, as images have no distance and no map to slice them by.
        Check: the TypeError of the range and the ValueError of the filter.
        """
        with self.assertRaises(TypeError):
            Detection2DMetricSuite(
                components=[VOCMeanAP()],
                class_names=CLASS_NAMES,
                ranges=(MetricRange("0-50m", 0.0, 50.0),),
            )
        with self.assertRaises(ValueError):
            Detection2DMetricSuite(
                components=[VOCMeanAP(filter=CorridorFilter(width_m=3.0))],
                class_names=CLASS_NAMES,
            )

    def test_eval_frame_refuses_inconsistent_ground_truth(self) -> None:
        """Test that an image whose ground truth columns disagree is refused when built.

        Input: ground truth boxes of 5 values, labels for 2 of 1 box, and predictions with
        2 boxes and 1 score.
        Expected: each refused by its validator, instead of a metric reading the wrong box.
        Check: the ValidationError of each.
        """
        prediction = Detection2DSamplePredictions(
            bboxes_2d=torch.zeros((1, 4)),
            scores_2d=torch.zeros(1),
            labels_2d=torch.zeros(1, dtype=torch.int64),
        )
        cases = (
            ("five values per box", torch.zeros((1, 5)), torch.zeros(1, dtype=torch.int64)),
            ("labels of another count", torch.zeros((1, 4)), torch.zeros(2, dtype=torch.int64)),
        )
        for name, gt_bboxes, gt_labels in cases:
            with self.subTest(case=name), self.assertRaises(ValidationError):
                Detection2DEvalFrame(
                    predictions=prediction, gt_bboxes=gt_bboxes, gt_labels=gt_labels
                )
        with self.subTest(case="scores of another count"), self.assertRaises(ValidationError):
            Detection2DSamplePredictions(
                bboxes_2d=torch.zeros((2, 4)),
                scores_2d=torch.zeros(1),
                labels_2d=torch.zeros(2, dtype=torch.int64),
            )


if __name__ == "__main__":
    unittest.main()
