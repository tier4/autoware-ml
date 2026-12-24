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

"""Unit tests for how a model hands its metric suites to the eval mixin, checks what they read
and merges their results."""

import unittest

import torch

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.eval_output import EvalOutput, Segmentation3DEvalOutput
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
    segmentation_frame,
)


_LOGGER = "autoware_ml.metrics.eval_mixin"


class _Host(MetricEvalMixin):
    """The mixin on its own, without a Lightning module around it."""


def _suites() -> list[Detection3DMetricSuite]:
    return [Detection3DMetricSuite(components=[MeanAP(thresholds=(0.5,))])]


class _DetectionHost(MetricEvalMixin):
    """A host that takes the raw outputs of a batch as its predicted boxes.

    It records what it decoded.
    """

    def __init__(self) -> None:
        """Attach one detection suite and start the record."""
        super().__init__(
            metric_suites=[Detection3DMetricSuite(components=[MeanAP()], class_names=("car",))]
        )
        self.decoded: list[torch.Tensor] = []

    def decode_outputs(self, batch: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        """Record the raw outputs and give them as the predictions.

        Args:
            batch: The ground truth boxes of the batch, unused.
            outputs: The raw outputs.

        Returns:
            The raw outputs.
        """
        self.decoded.append(outputs)
        return outputs

    def build_eval_output(self, batch: torch.Tensor, predictions: torch.Tensor) -> EvalOutput:
        """Pair the predicted boxes with the ground truth boxes.

        Args:
            batch: The ground truth boxes of the batch.
            predictions: The predicted boxes.

        Returns:
            The eval output of one frame of cars.
        """
        labels = torch.zeros(1, dtype=torch.long)
        return detection_eval_output(
            [
                detection_frame(
                    prediction(predictions, torch.tensor([0.9]), labels),
                    gt_boxes=batch,
                    gt_labels=labels,
                )
            ]
        )


class TestMetricSuitesArgument(unittest.TestCase):
    """The metric_suites argument, and metrics as its deprecated name."""

    def test_suites_attach_without_a_warning(self) -> None:
        """Test that suites passed as metric_suites attach without a warning.

        Input: one detection suite passed as ``metric_suites``.
        Expected: the suite is attached for validation and test, and nothing is logged.
        Check: one suite with the det3d prefix at each stage, no log record.
        """
        with self.assertNoLogs(_LOGGER):
            host = _Host(metric_suites=_suites())

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual([suite.prefix for suite in host._stage_suites(stage)], ["det3d"])

    def test_metrics_still_attach_with_a_logged_warning(self) -> None:
        """Test that suites under the deprecated name metrics attach with a warning.

        Input: the same suite passed under the deprecated name ``metrics``.
        Expected: it is attached exactly as under ``metric_suites``, and a logged warning names
        the new key, so a config that still uses the old one shows up in the run's output.
        Check: one suite with the det3d prefix at each stage, and the warning record.
        """
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            host = _Host(metrics=_suites())

        self.assertEqual(len(logs.records), 1)
        self.assertIn("`metric_suites`", logs.records[0].getMessage())

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual([suite.prefix for suite in host._stage_suites(stage)], ["det3d"])

    def test_both_names_at_once_are_refused(self) -> None:
        """Test that passing both metric_suites and metrics is refused.

        Input: suites passed as both ``metric_suites`` and ``metrics``.
        Expected: the model refuses to pick one, so a config cannot silently drop a list.
        Check: ValueError naming both arguments.
        """
        with self.assertRaisesRegex(ValueError, r"`metric_suites` and `metrics`"):
            _Host(metric_suites=_suites(), metrics=_suites())

    def test_no_suites_attach_nothing(self) -> None:
        """Test that a model without suites attaches none and logs nothing.

        Input: neither name given.
        Expected: no suite is attached at any stage, and nothing is logged.
        Check: empty suite lists at validation and test, no log record.
        """
        with self.assertNoLogs(_LOGGER):
            host = _Host()

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual(len(host._stage_suites(stage)), 0)


class TestSuiteSteps(unittest.TestCase):
    """The check and the merge the Lightning loop and the evaluation of an export share."""

    def setUp(self) -> None:
        """Build two suites and the eval output of one frame with one matched car."""
        self.detection = Detection3DMetricSuite(components=[MeanAP()], class_names=("car",))
        self.segmentation = Segmentation3DConfusionMatrixMetricSuite(
            components=[IoU()], num_classes=2, class_names=("road", "car")
        )
        box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]])
        self.detection_only = detection_eval_output(
            [
                detection_frame(
                    prediction(box, torch.tensor([0.9]), torch.tensor([0])),
                    gt_boxes=box,
                    gt_labels=torch.tensor([0]),
                )
            ]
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
                    r"\['segmentation3d frames'\], found neither in the predictions of _Host "
                    r"nor in the batch\.",
                ),
            ):
                _Host().raise_on_missing_requirements(suites, self.detection_only)

    def test_the_results_of_every_suite_are_reported_under_its_prefix(self) -> None:
        """Test that one report holds the values of both suites, each under its prefix.

        Input: the two suites after one update with the same eval output.
        Expected: keys under ``det3d/`` and under ``seg3d/``; the matched car gives mAP 1 and
            the two correct points mIoU 1.
        Check: the prefixes of the keys and the two values.
        """
        points = segmentation_frame(
            pred=torch.tensor([0, 1]), target=torch.tensor([0, 1]), coord=torch.zeros((2, 3))
        )
        eval_output = EvalOutput(
            detection3d=self.detection_only.detection3d,
            segmentation3d=Segmentation3DEvalOutput(frames=[points]),
        )
        for suite in (self.detection, self.segmentation):
            suite.update(eval_output)
        report = _Host.collect_suite_results([self.detection, self.segmentation], EvalStage.TEST)
        values = {str(key): report.metric_value(key) for key in report.metric_names()}
        self.assertEqual({name.split("/")[0] for name in values}, {"det3d", "seg3d"})
        self.assertAlmostEqual(values["det3d/mAP"], 1.0)
        self.assertAlmostEqual(values["seg3d/mIoU"], 1.0)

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
            suite.update(self.detection_only)
            lengths[stage] = len(_Host.collect_suite_results([suite], stage))
        self.assertEqual(lengths[EvalStage.VAL], 0)
        self.assertGreater(lengths[EvalStage.TEST], 0)


class TestTestBatchOutputs(unittest.TestCase):
    """What the test step returned is decoded once, by the step or by the mixin."""

    def test_predictions_of_the_step_are_not_decoded_again(self) -> None:
        """Test that a step can hand over raw outputs or predictions.

        Input: one matched car, given as the raw outputs, as the ``"model_outputs"`` and as the
            ``"predictions"`` of the step.
        Expected: the first two are decoded, the predictions are not; each scores an mAP of 1.
        Check: the number of decoded batches and the mAP, for each form.
        """
        box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]])
        for outputs, num_decoded in (
            (box, 1),
            ({"loss": torch.zeros(()), "model_outputs": box}, 1),
            ({"predictions": box}, 0),
        ):
            with self.subTest(outputs=outputs):
                host = _DetectionHost()
                host.on_test_batch_end(outputs, box, batch_idx=0)
                suites = host._stage_suites(EvalStage.TEST)
                report = host.collect_suite_results(suites, EvalStage.TEST)
                values = {str(key): report.metric_value(key) for key in report.metric_names()}
                self.assertEqual(len(host.decoded), num_decoded)
                self.assertAlmostEqual(values["det3d/mAP"], 1.0)


if __name__ == "__main__":
    unittest.main()
