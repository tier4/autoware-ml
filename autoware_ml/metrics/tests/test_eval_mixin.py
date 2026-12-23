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

"""Unit tests for how the eval mixin takes the metric suites of a model and reports them."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lightning as L
from lightning.pytorch.loggers.logger import DummyLogger
import torch
from torch.utils.data import DataLoader

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import TEST_METRICS_FILENAME, MetricEvalMixin
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)


_LOGGER = "autoware_ml.metrics.eval_mixin"


class _Host(MetricEvalMixin):
    """The mixin on its own, without a Lightning module around it."""


def _suites() -> list[Detection3DMetricSuite]:
    return [Detection3DMetricSuite(components=[MeanAP(thresholds=(0.5,))])]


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


class _OneBoxModel(MetricEvalMixin, L.LightningModule):
    """A model that detects the one ground truth box of every frame."""

    def test_step(self, batch: torch.Tensor, batch_idx: int) -> dict[str, torch.Tensor]:
        """Give the batch back as the raw outputs."""
        return {"model_outputs": batch}

    validation_step = test_step

    def decode_outputs(self, batch: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        """Give the outputs back, the eval output does not read them."""
        return outputs

    def build_eval_output(self, batch: torch.Tensor, predictions: torch.Tensor) -> EvalOutput:
        """One frame whose prediction is its ground truth box, 10 m ahead of ego."""
        boxes = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]])
        labels = torch.tensor([0])
        return detection_eval_output(
            [detection_frame(prediction(boxes, torch.tensor([0.9]), labels), boxes, labels)]
        )


class TestReportedMetrics(unittest.TestCase):
    """What a validation and a test epoch log, and the file a test epoch writes."""

    def setUp(self) -> None:
        """Build a model with a whole-scene and a corridor mAP over one range window."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root_dir = Path(directory.name)
        self.results_path = self.root_dir / TEST_METRICS_FILENAME
        self.model = _OneBoxModel(
            metric_suites=[
                Detection3DMetricSuite(
                    components=[
                        MeanAP(thresholds=(0.5,)),
                        MeanAP(thresholds=(0.5,), filter=CorridorFilter(width_m=3.0)),
                    ],
                    class_names=["car"],
                    ranges=(MetricRange("0-50m", 0.0, 50.0),),
                )
            ]
        )
        self.trainer = L.Trainer(
            accelerator="cpu",
            logger=DummyLogger(),
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            default_root_dir=self.root_dir,
        )
        self.dataloader = DataLoader(torch.zeros(1, 1))

    def test_a_test_epoch_writes_every_value_and_logs_the_headline(self) -> None:
        """
        Input: a test epoch of a suite with a corridor slice and a range window.
        Expected: the results file in the root directory of the trainer holds the whole-scene,
        slice and window values, and only the whole-scene values over every range are logged,
        with the values of the file.
        """
        (logged,) = self.trainer.test(self.model, self.dataloader, verbose=False)

        with self.results_path.open(encoding="utf-8", newline="") as file:
            written = {row["log_name"]: row for row in csv.DictReader(file)}
        for name in (
            "test/det3d/mAP",
            "test/det3d/mAP_0m_50m",
            "test/det3d/corridor/mAP",
            "test/det3d/corridor/mAP_0m_50m",
        ):
            self.assertAlmostEqual(float(written[name]["value"]), 1.0)
        headline = {
            name
            for name, row in written.items()
            if not row["filter_name"] and not row["range_suffix"]
        }
        self.assertEqual(set(logged), headline)
        self.assertAlmostEqual(logged["test/det3d/mAP"], 1.0)

    def test_a_validation_epoch_logs_every_value(self) -> None:
        """
        Input: a validation epoch of the same suite.
        Expected: the slice and window values are logged too, a checkpoint may monitor them, and
        no results file is written.
        """
        (logged,) = self.trainer.validate(self.model, self.dataloader, verbose=False)

        self.assertIn("val/det3d/mAP", logged)
        self.assertIn("val/det3d/corridor/mAP_0m_50m", logged)
        self.assertFalse(self.results_path.exists())

    def test_only_rank_zero_writes_the_results(self) -> None:
        """
        Input: a test epoch on a rank other than zero.
        Expected: it logs the headline values and leaves the file to rank zero.
        """
        with mock.patch.object(
            L.Trainer, "is_global_zero", new_callable=mock.PropertyMock, return_value=False
        ):
            self.trainer.test(self.model, self.dataloader, verbose=False)

        self.assertIn("test/det3d/mAP", self.trainer.callback_metrics)
        self.assertFalse(self.results_path.exists())


if __name__ == "__main__":
    unittest.main()
