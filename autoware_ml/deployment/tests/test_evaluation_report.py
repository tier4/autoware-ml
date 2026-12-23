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

from autoware_ml.deployment.evaluation.report import (
    RESULTS_FILE_NAME,
    EvaluationBackend,
    EvaluationResult,
    flatten_results,
    headline_keys,
    log_comparison,
    write_results_json,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.metrics.reporting import collect_suite_results
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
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


def _result(backend: EvaluationBackend, mean_ap: float = 0.45) -> EvaluationResult:
    """Build the result of one backend with segmentation and detection metrics.

    Args:
        backend: The backend of the result.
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
        split=EvalStage.TEST,
        num_samples=10,
        metrics=report,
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
        backend=EvaluationBackend.TENSORRT,
        split=EvalStage.TEST,
        num_samples=1,
        metrics=report,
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
    """The metric keys the comparison shows are those of the names the suites declare."""

    def test_a_headline_name_selects_its_suites_values_in_every_window_slice_and_view(
        self,
    ) -> None:
        """Test that a headline name covers every level of its metric, not other metrics.

        Input: a report with ``mAP`` bare, in two range windows (one rendered with an
            exponent), in a filter slice and in a view, ``mAP_car``, ``mAPH``,
            ``map_based_nds``, a segmentation ``mIoU`` and a segmentation ``mAP``; a
            detection suite declaring ``mAP`` and ``map_based_nds`` and a segmentation suite
            declaring ``mIoU``.
        Expected: the five ``mAP`` keys and ``map_based_nds`` of the detection suite and the
            ``mIoU`` of the segmentation suite, in report order.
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
            MetricKey(name="mIoU", prefix="seg3d"),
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
        """Test that the two suites declare their headline names and report a value for each.

        Input: a detection suite with mAP and NDS and a segmentation suite with IoU, each
            updated with one frame.
        Expected: ``mAP`` and ``map_based_nds`` for detection, ``mIoU`` and ``fwIoU`` for
            segmentation, declared and reported.
        Check: ``headline_metrics`` of each suite, and the names ``headline_keys()`` selects
            from its report.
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
        for suite, expected in (
            (detection, ("mAP", "map_based_nds")),
            (segmentation, ("mIoU", "fwIoU")),
        ):
            with self.subTest(suite=type(suite).__name__):
                self.assertEqual(suite.headline_metrics, expected)
                report = collect_suite_results([suite], EvalStage.TEST)
                names = {key.name for key in headline_keys(report, [suite])}
                self.assertEqual(names, set(expected))

    def test_a_suite_that_declares_no_headline_metrics_adds_no_key(self) -> None:
        """Test that a suite without a declaration keeps the empty default.

        Input: the point cloud suite, which declares no headline names, and a report with one
            value under its prefix.
        Expected: no headline key.
        Check: the selected keys.
        """
        suite = Segmentation3DPointCloudMetricSuite(components=[], num_classes=2)
        report = MetricReport()
        report.add(MetricKey(name="mIoU", prefix=suite.prefix), 0.5)
        self.assertEqual(headline_keys(report, [suite]), ())


class TestReports(unittest.TestCase):
    """The log lines, the flat mapping and the file of the evaluated backends."""

    def test_the_log_names_carry_the_split_and_the_backend(self) -> None:
        """Test that the flat mapping names every value by split, backend and metric.

        Input: the results of the two backends, six metrics each.
        Expected: every metric under ``test/<backend>/``.
        Check: the number of entries and two of them.
        """
        flat = flatten_results(
            [_result(EvaluationBackend.DEPLOYED_TORCH), _result(EvaluationBackend.TENSORRT)]
        )
        self.assertEqual(len(flat), 12)
        self.assertEqual(flat["test/deployed_torch/seg3d/mIoU"], 0.61)
        self.assertEqual(flat["test/tensorrt/det3d/mAP_0m_121m"], 0.45)

    def test_the_comparison_has_one_column_per_backend(self) -> None:
        """Test that the comparison shows the headline metrics only.

        Input: the results of the two backends with the two mAP windows as headlines, the
            TensorRT mAP lower and the far window without a value on either backend.
        Expected: a header with both backends and the mAP row with both values; no row for
            the window without a value, the per-class mAP, ``mAPH`` or the segmentation
            metrics.
        Check: the logged lines.
        """
        results = [
            _result(EvaluationBackend.DEPLOYED_TORCH),
            _result(EvaluationBackend.TENSORRT, mean_ap=0.44),
        ]
        with self.assertLogs(_LOGGER, logging.INFO) as logs:
            log_comparison(results)
        header, metric_row = (line.split() for line in logs.output)
        self.assertEqual(header[-2:], ["deployed_torch", "tensorrt"])
        self.assertEqual(metric_row[-3:], ["det3d/mAP_0m_121m", "0.4500", "0.4400"])

    def test_the_results_file_holds_the_settings_and_every_metric_as_strict_json(self) -> None:
        """Test that the file keeps the settings and every metric, a non-finite one as null.

        Input: one TensorRT result with a finite, a NaN and an infinite metric, a PyTorch
            result on one sample with the finite metric only, and two settings.
        Expected: a JSON file without NaN or Infinity constants holding the settings and, per
            result in order, the backend, the split, the sample count and the metrics under
            their log names (the NaN and the infinite one as null).
        Check: the parsed file.
        """
        report = MetricReport()
        report.add(MetricKey(name="mAP_car", prefix="det3d"), 0.5)
        report.add(MetricKey(name="mAP_bus", prefix="det3d"), math.nan)
        report.add(MetricKey(name="tp_error_velocity_car", prefix="det3d"), math.inf)
        result = EvaluationResult(
            backend=EvaluationBackend.TENSORRT,
            split=EvalStage.TEST,
            num_samples=2,
            metrics=report,
            headline_keys=(),
        )
        reference_report = MetricReport()
        reference_report.add(MetricKey(name="mAP_car", prefix="det3d"), 0.6)
        reference = EvaluationResult(
            backend=EvaluationBackend.DEPLOYED_TORCH,
            split=EvalStage.TEST,
            num_samples=1,
            metrics=reference_report,
            headline_keys=(),
        )
        settings = {"num_samples": 2, "device": "NVIDIA RTX"}
        with tempfile.TemporaryDirectory() as directory:
            path = write_results_json([result, reference], settings, Path(directory))
            self.assertEqual(path, Path(directory) / RESULTS_FILE_NAME)
            written = json.loads(path.read_text(), parse_constant=self.fail)
        self.assertEqual(
            written,
            {
                "settings": {"num_samples": 2, "device": "NVIDIA RTX"},
                "results": [
                    {
                        "backend": "tensorrt",
                        "split": "test",
                        "num_samples": 2,
                        "metrics": {
                            "test/tensorrt/det3d/mAP_bus": None,
                            "test/tensorrt/det3d/mAP_car": 0.5,
                            "test/tensorrt/det3d/tp_error_velocity_car": None,
                        },
                    },
                    {
                        "backend": "deployed_torch",
                        "split": "test",
                        "num_samples": 1,
                        "metrics": {"test/deployed_torch/det3d/mAP_car": 0.6},
                    },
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
            with self.assertRaisesRegex(ValueError, message):
                write_results_json([_colliding_result()], {}, Path(directory))
            self.assertFalse((Path(directory) / RESULTS_FILE_NAME).exists())

    def test_two_results_of_one_backend_and_split_are_refused_by_the_flat_mapping(self) -> None:
        """Test that a second result of a backend on a split cannot overwrite the first one.

        Input: two PyTorch results of the test split, then a PyTorch result of the val split
            next to one of the test split.
        Expected: ValueError naming the backend, the split, the six repeated log names and
            one of them; the results of two splits are both kept.
        Check: the error message, and the number of entries of the two splits.
        """
        deployed_torch = _result(EvaluationBackend.DEPLOYED_TORCH)
        with self.assertRaisesRegex(
            ValueError,
            r"second result of backend 'deployed_torch' \(split 'test'\) repeats 6 log name\(s\), "
            r"such as 'test/deployed_torch/",
        ):
            flatten_results([deployed_torch, deployed_torch])
        validation = EvaluationResult(
            backend=EvaluationBackend.DEPLOYED_TORCH,
            split=EvalStage.VAL,
            num_samples=10,
            metrics=deployed_torch.metrics,
            headline_keys=deployed_torch.headline_keys,
        )
        self.assertEqual(len(flatten_results([validation, deployed_torch])), 12)

    def test_no_results_give_an_empty_mapping_and_a_file_without_results(self) -> None:
        """Test that the flat mapping and the file of no results are empty, not an error.

        Input: an empty list of results and one setting.
        Expected: an empty mapping, and a file with the setting and no result.
        Check: the mapping and the parsed file.
        """
        self.assertEqual(flatten_results([]), {})
        with tempfile.TemporaryDirectory() as directory:
            written = json.loads(
                write_results_json([], {"num_samples": 0}, Path(directory)).read_text()
            )
        self.assertEqual(written, {"settings": {"num_samples": 0}, "results": []})

    def test_a_comparison_of_no_results_is_refused(self) -> None:
        """Test that a comparison without a column is refused by name.

        Input: an empty list of results.
        Expected: ValueError saying a comparison needs a result; nothing is logged.
        Check: the error message and the absence of log lines.
        """
        with self.assertNoLogs(_LOGGER, logging.INFO):
            with self.assertRaisesRegex(ValueError, "A comparison needs at least one result"):
                log_comparison([])

    def test_an_unreported_headline_key_fails_before_the_table_starts(self) -> None:
        """Test that a headline metric one result lacks is an error, not a missing row.

        Input: the results of the two backends, equal but for one headline metric more on
            TensorRT, in both orders.
        Expected: KeyError naming the metric, and no logged line.
        Check: the error and the absence of log lines, for each order of the results.
        """
        extra = MetricKey(name="mAP", prefix="det2d")
        less = _result(EvaluationBackend.DEPLOYED_TORCH)
        report = _result(EvaluationBackend.TENSORRT).metrics
        report.add(extra, 0.5)
        more = EvaluationResult(
            backend=EvaluationBackend.TENSORRT,
            split=EvalStage.TEST,
            num_samples=10,
            metrics=report,
            headline_keys=(*less.headline_keys, extra),
        )
        for results in ([less, more], [more, less]):
            with self.subTest(first=results[0].backend.value):
                with self.assertNoLogs(_LOGGER, logging.INFO):
                    with self.assertRaisesRegex(KeyError, "det2d/mAP is not reported"):
                        log_comparison(results)

    def test_the_rows_keep_the_report_order_and_line_up(self) -> None:
        """Test that the rows follow the report and long names do not shift the values.

        Input: a result with two headline metrics, the second with a name of 51 characters
            that sorts before the first.
        Expected: the rows in the order of the report, every line equally long.
        Check: the names and the length of the logged messages.
        """
        keys = (
            _MAP,
            MetricKey(
                name="map_based_nds",
                range_suffix="90m_121m",
                filter_name="region_walkway",
                view="grouped",
                prefix="det3d",
            ),
        )
        report = MetricReport()
        for key in keys:
            report.add(key, 0.5)
        result = EvaluationResult(
            backend=EvaluationBackend.TENSORRT,
            split=EvalStage.TEST,
            num_samples=10,
            metrics=report,
            headline_keys=keys,
        )
        with self.assertLogs(_LOGGER, logging.INFO) as logs:
            log_comparison([result])
        lines = [record.getMessage() for record in logs.records]
        self.assertEqual([line.split()[0] for line in lines], ["metric", *map(str, keys)])
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_a_metric_with_a_value_on_one_backend_keeps_its_row(self) -> None:
        """Test that a row is kept when any backend has a value, the others shown as nan.

        Input: the results of the two backends, the PyTorch mAP without a value and the
            TensorRT mAP 0.44.
        Expected: the mAP row with ``nan`` and ``0.4400``.
        Check: the logged metric row.
        """
        results = [
            _result(EvaluationBackend.DEPLOYED_TORCH, mean_ap=math.nan),
            _result(EvaluationBackend.TENSORRT, mean_ap=0.44),
        ]
        with self.assertLogs(_LOGGER, logging.INFO) as logs:
            log_comparison(results)
        _, metric_row = (line.split() for line in logs.output)
        self.assertEqual(metric_row[-3:], ["det3d/mAP_0m_121m", "nan", "0.4400"])


if __name__ == "__main__":
    unittest.main()
