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

"""Unit tests for the checks and the merged report the users of the metric suites share."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_output import EvalOutput, Segmentation3DEvalOutput
from autoware_ml.metrics.reporting import collect_suite_results, raise_on_missing_requirements
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
    segmentation_frame,
)


class TestReporting(unittest.TestCase):
    """A detection and a segmentation suite, checked and reported together."""

    def setUp(self) -> None:
        """Build the two suites and the eval output of one frame with one matched car."""
        self.detection = Detection3DMetricSuite(components=[MeanAP()], class_names=("car",))
        self.segmentation = Segmentation3DConfusionMatrixMetricSuite(
            components=[IoU()], num_classes=2, class_names=("road", "car")
        )
        box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]])
        detection = detection_eval_output(
            [
                detection_frame(
                    prediction(box, torch.tensor([0.9]), torch.tensor([0])),
                    gt_boxes=box,
                    gt_labels=torch.tensor([0]),
                )
            ]
        )
        self.detection_only = detection
        self.eval_output = EvalOutput(
            detection3d=detection.detection3d,
            segmentation3d=Segmentation3DEvalOutput(
                frames=[
                    segmentation_frame(
                        pred=torch.tensor([0, 1]),
                        target=torch.tensor([0, 1]),
                        coord=torch.zeros((2, 3)),
                    )
                ]
            ),
        )

    def test_an_eval_output_with_every_required_part_passes(self) -> None:
        """Test that an eval output holding what both suites read is accepted.

        Input: the two suites and an eval output with detection and segmentation frames.
        Expected: no error.
        Check: the call returns.
        """
        raise_on_missing_requirements(
            [self.detection, self.segmentation], self.eval_output, model_name="Model"
        )

    def test_a_missing_part_names_the_suite_the_part_and_the_model(self) -> None:
        """Test that every suite is checked, and the one with a missing part is named.

        Input: the two suites in both orders and an eval output with detection frames only.
        Expected: ValueError naming the segmentation suite, its frames and the model.
        Check: the error message, for the segmentation suite in the first and the last place.
        """
        for suites in (
            [self.detection, self.segmentation],
            [self.segmentation, self.detection],
        ):
            with (
                self.subTest(first=type(suites[0]).__name__),
                self.assertRaisesRegex(
                    ValueError,
                    r"'Segmentation3DConfusionMatrixMetricSuite' needs "
                    r"\['segmentation3d frames'\], found neither in the predictions of Model "
                    r"nor in the batch\.",
                ),
            ):
                raise_on_missing_requirements(suites, self.detection_only, model_name="Model")

    def test_the_results_of_every_suite_are_reported_under_its_prefix(self) -> None:
        """Test that one report holds the values of both suites, each under its prefix.

        Input: the two suites after one update with the same eval output.
        Expected: keys under ``det3d/`` and under ``seg3d/``; the matched car gives mAP 1 and
            the two correct points mIoU 1.
        Check: the prefixes of the keys and the two values.
        """
        for suite in (self.detection, self.segmentation):
            suite.update(self.eval_output)
        report = collect_suite_results([self.detection, self.segmentation], EvalStage.TEST)
        values = {str(key): report.metric_value(key) for key in report.metric_names()}
        self.assertEqual({name.split("/")[0] for name in values}, {"det3d", "seg3d"})
        self.assertAlmostEqual(values["det3d/mAP"], 1.0)
        self.assertAlmostEqual(values["seg3d/mIoU"], 1.0)

    def test_no_suites_report_nothing(self) -> None:
        """Test that no suites give an empty report, the case the mixin skips logging on.

        Input: an empty suite list.
        Expected: a report with no values.
        Check: the length of the report.
        """
        self.assertEqual(len(collect_suite_results([], EvalStage.TEST)), 0)

    def test_a_stage_no_component_reports_at_gives_an_empty_report(self) -> None:
        """Test that the stage is passed to every suite, not assumed.

        Input: two suites whose only component runs at test, one reported for val and one for
            test.
        Expected: no values for val, the mAP for test.
        Check: the length of the two reports.
        """
        lengths = {}
        for stage in (EvalStage.VAL, EvalStage.TEST):
            suite = Detection3DMetricSuite(
                components=[MeanAP(stages=["test"])], class_names=("car",)
            )
            suite.update(self.eval_output)
            lengths[stage] = len(collect_suite_results([suite], stage))
        self.assertEqual(lengths[EvalStage.VAL], 0)
        self.assertGreater(lengths[EvalStage.TEST], 0)


if __name__ == "__main__":
    unittest.main()
