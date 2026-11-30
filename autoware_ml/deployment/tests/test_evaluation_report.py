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

"""Unit tests for the result of scoring an export and its reports."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import tempfile
import unittest

import torch

from autoware_ml.deployment.evaluation.latency import LatencyStats
from autoware_ml.deployment.evaluation.report import (
    PYTORCH,
    RESULTS_FILE_NAME,
    TENSORRT,
    EvaluationResult,
    flatten_results,
    headline_keys,
    log_comparison,
    log_result,
    write_results_json,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.metrics.reporting import collect_suite_results
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
    segmentation_eval_output,
    segmentation_frame,
)

_LOGGER = "autoware_ml.deployment.evaluation.report"

#: The detection mAP of the whole range and of the far range, the headlines of the reports.
_MAP = MetricKey(name="mAP", range_suffix="0m_121m", prefix="det3d")
_FAR_MAP = MetricKey(name="mAP", range_suffix="90m_121m", prefix="det3d")


def _result(backend: str, mean_latency_ms: float = 5.0, mean_ap: float = 0.45) -> EvaluationResult:
    """Build the result of one backend with segmentation and detection metrics.

    Args:
        backend: The backend of the result.
        mean_latency_ms: Every latency sample of the result.
        mean_ap: The mAP of the whole range.

    Returns:
        The result on ten test samples, with the two mAP keys as its headlines; the mAP of
        the far range has no value.
    """
    report = MetricReport()
    report.add(MetricKey(name="mIoU", prefix="seg3d"), 0.61)
    report.add(MetricKey(name="iou_car", prefix="seg3d"), 0.9)
    report.add(_MAP, mean_ap)
    report.add(_FAR_MAP, math.nan)
    report.add(MetricKey(name="mAP_car", range_suffix="0m_121m", prefix="det3d"), 0.5)
    report.add(MetricKey(name="mAPH", range_suffix="0m_121m", prefix="det3d"), 0.4)
    return EvaluationResult(
        backend=backend,
        split="test",
        num_samples=10,
        metrics=report,
        latency=LatencyStats.from_samples([mean_latency_ms]),
        headline_keys=(_MAP, _FAR_MAP),
    )


def _colliding_result() -> EvaluationResult:
    """Build a result whose two metric keys render to one log name.

    Returns:
        A TensorRT result with ``mAP`` in the window ``0m_50m`` and a metric named
        ``mAP_0m_50m``, both ``det3d/mAP_0m_50m``.
    """
    report = MetricReport()
    report.add(MetricKey(name="mAP", range_suffix="0m_50m", prefix="det3d"), 0.1)
    report.add(MetricKey(name="mAP_0m_50m", prefix="det3d"), 0.9)
    return EvaluationResult(
        backend=TENSORRT,
        split="test",
        num_samples=1,
        metrics=report,
        latency=LatencyStats.from_samples([1.0]),
        headline_keys=(),
    )


class _Suite:
    """Stands in for a metric suite: its prefix and the headline names it declares."""

    def __init__(self, prefix: str, headline_metrics: tuple[str, ...]) -> None:
        """Hold the prefix and the headline names.

        Args:
            prefix: The log namespace of the suite.
            headline_metrics: The metric names the suite declares as headlines.
        """
        self.prefix = prefix
        self.headline_metrics = headline_metrics


class TestHeadlineKeys(unittest.TestCase):
    """The metric keys a report leads with are the names the suites declare."""

    def test_a_headline_name_selects_its_suites_values_in_every_window_slice_and_view(
        self,
    ) -> None:
        """Test that a headline name covers every level of its metric, not other metrics.

        Input: a report with ``mAP`` bare, in two range windows (one rendered with an
            exponent), in a filter slice and in a view, ``mAP_car``, ``mAPH``,
            ``map_based_nds`` and a segmentation ``mAP``; a detection suite declaring
            ``mAP`` and ``map_based_nds`` and a segmentation suite declaring ``mIoU``.
        Expected: the five ``mAP`` keys and ``map_based_nds`` of the detection suite, in
            report order.
        Check: the selected keys.
        """
        report = MetricReport()
        selected = [
            MetricKey(name="mAP", prefix="det3d"),
            MetricKey(name="mAP", range_suffix="0m_121m", prefix="det3d"),
            MetricKey(name="mAP", range_suffix="0m_1e+06m", prefix="det3d"),
            MetricKey(name="mAP", filter_name="visible", prefix="det3d"),
            MetricKey(name="mAP", view="grouped", prefix="det3d"),
            MetricKey(name="map_based_nds", prefix="det3d"),
        ]
        others = [
            MetricKey(name="mAP_car", prefix="det3d"),
            MetricKey(name="mAPH", range_suffix="0m_121m", prefix="det3d"),
            MetricKey(name="mAP", prefix="seg3d"),
        ]
        for key in selected + others:
            report.add(key, 0.5)
        suites = [_Suite("det3d", ("mAP", "map_based_nds")), _Suite("seg3d", ("mIoU",))]
        self.assertEqual(headline_keys(report, suites), tuple(selected))

    def test_the_suites_report_the_headline_metrics_they_declare(self) -> None:
        """Test that every headline name of the two suites selects a value they report.

        Input: a detection suite with mAP and NDS and a segmentation suite with IoU, each
            updated with one frame.
        Expected: every declared headline name is the name of a selected key.
        Check: ``headline_keys()`` over the merged report of each suite, per declared name.
        """
        box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]])
        detection = Detection3DMetricSuite(components=[MeanAP(), Nds()], class_names=("car",))
        detection.update(
            detection_eval_output(
                [
                    detection_frame(
                        prediction(box, torch.tensor([0.9]), torch.tensor([0])),
                        gt_boxes=box,
                        gt_labels=torch.tensor([0]),
                    )
                ]
            )
        )
        segmentation = Segmentation3DConfusionMatrixMetricSuite(
            components=[IoU()], num_classes=2, class_names=("road", "car")
        )
        segmentation.update(
            segmentation_eval_output(
                [
                    segmentation_frame(
                        pred=torch.tensor([0, 1]),
                        target=torch.tensor([0, 1]),
                        coord=torch.zeros((2, 3)),
                    )
                ]
            )
        )
        for suite in (detection, segmentation):
            report = collect_suite_results([suite], EvalStage.TEST)
            names = {key.name for key in headline_keys(report, [suite])}
            for name in suite.headline_metrics:
                with self.subTest(suite=type(suite).__name__, name=name):
                    self.assertIn(name, names)


class TestReports(unittest.TestCase):
    """The log lines, the flat mapping and the file of the evaluated backends."""

    def test_the_log_names_carry_the_split_and_the_backend(self) -> None:
        """Test that the flat mapping names every value by split, backend and metric.

        Input: the results of the two backends, with mean latencies of 5 and 2 ms.
        Expected: every metric under ``test/<backend>/`` and the mean latency under
            ``latency/<backend>/run_mean_ms``.
        Check: the number of entries and four of them.
        """
        flat = flatten_results([_result(PYTORCH), _result(TENSORRT, 2.0)])
        self.assertEqual(len(flat), 14)
        self.assertEqual(flat["test/pytorch/seg3d/mIoU"], 0.61)
        self.assertEqual(flat["test/tensorrt/det3d/mAP_0m_121m"], 0.45)
        self.assertEqual(flat["latency/pytorch/run_mean_ms"], 5.0)
        self.assertEqual(flat["latency/tensorrt/run_mean_ms"], 2.0)

    def test_the_result_log_gives_the_sample_count_and_the_latency(self) -> None:
        """Test that the log of one backend names it, its samples and its latency statistics.

        Input: a TensorRT result on ten test samples with a latency of 5 ms.
        Expected: two lines: the backend with the sample count and split, and the latency
            statistics.
        Check: the logged lines.
        """
        with self.assertLogs(_LOGGER, logging.INFO) as logs:
            log_result(_result(TENSORRT))
        first, second = logs.output
        self.assertIn("Backend 'tensorrt' evaluated on 10 test sample(s).", first)
        self.assertIn(
            "run latency [ms]: mean=5.000 std=0.000 min=5.000 max=5.000 median=5.000", second
        )

    def test_the_comparison_has_one_column_per_backend(self) -> None:
        """Test that the comparison shows the headline metrics and the mean latency only.

        Input: the results of the two backends with the two mAP windows as headlines, the
            TensorRT mAP lower, the far window without a value on either backend, and mean
            latencies of 5 and 2 ms.
        Expected: a header with both backends, the mAP row with both values and the latency
            row with both means; no row for the window without a value, the per-class mAP,
            ``mAPH`` or the segmentation metrics.
        Check: the logged lines.
        """
        results = [_result(PYTORCH), _result(TENSORRT, 2.0, mean_ap=0.44)]
        with self.assertLogs(_LOGGER, logging.INFO) as logs:
            log_comparison(results)
        header, metric_row, latency_row = (line.split() for line in logs.output)
        self.assertEqual(header[-2:], ["pytorch", "tensorrt"])
        self.assertEqual(metric_row[-3:], ["det3d/mAP_0m_121m", "0.4500", "0.4400"])
        self.assertEqual(latency_row[-2:], ["5.000", "2.000"])

    def test_the_results_file_holds_the_settings_and_every_metric_as_strict_json(self) -> None:
        """Test that the file keeps the settings and every metric, a non-finite one as null.

        Input: one TensorRT result with a finite and a NaN metric and latencies of 2 and 4 ms,
            and two settings.
        Expected: a JSON file without NaN constants holding the settings, the backend, the
            split, the sample count, both metrics under their log names (the NaN as null)
            and the latency statistics.
        Check: the parsed file.
        """
        report = MetricReport()
        report.add(MetricKey(name="mAP_car", prefix="det3d"), 0.5)
        report.add(MetricKey(name="mAP_bus", prefix="det3d"), float("nan"))
        result = EvaluationResult(
            backend=TENSORRT,
            split="test",
            num_samples=2,
            metrics=report,
            latency=LatencyStats.from_samples([2.0, 4.0]),
            headline_keys=(),
        )
        settings = {"num_warmup": 3, "device": "NVIDIA RTX"}
        with tempfile.TemporaryDirectory() as directory:
            path = write_results_json([result], settings, Path(directory) / RESULTS_FILE_NAME)
            written = json.loads(path.read_text(), parse_constant=self.fail)
        latency = {"mean": 3.0, "std": 1.0, "min": 2.0, "max": 4.0, "median": 3.0}
        self.assertEqual(
            written,
            {
                "settings": {"num_warmup": 3, "device": "NVIDIA RTX"},
                "results": [
                    {
                        "backend": "tensorrt",
                        "split": "test",
                        "num_samples": 2,
                        "metrics": {
                            "test/tensorrt/det3d/mAP_bus": None,
                            "test/tensorrt/det3d/mAP_car": 0.5,
                        },
                        "run_latency_ms": latency,
                    }
                ],
            },
        )

    def test_two_keys_with_one_log_name_are_refused_by_both_reports(self) -> None:
        """Test that a metric cannot silently take the place of another one in a report.

        Input: a result whose ``mAP`` of the window ``0m_50m`` and whose metric
            ``mAP_0m_50m`` both render to ``det3d/mAP_0m_50m``.
        Expected: the flat mapping and the results file each raise and name the log name;
            no file is written.
        Check: the error messages and that the file does not exist.
        """
        message = "render to the same log name 'test/tensorrt/det3d/mAP_0m_50m'"
        with self.assertRaisesRegex(ValueError, message):
            flatten_results([_colliding_result()])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / RESULTS_FILE_NAME
            with self.assertRaisesRegex(ValueError, message):
                write_results_json([_colliding_result()], {}, path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
