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

"""Unit tests for reading run scores back from MLflow."""

import math
import os
import re
import tempfile
import unittest
from pathlib import Path

from mlflow.tracking import MlflowClient

from autoware_ml.metrics.fusion.mlflow_runs import load_run_scores


class TestLoadRunScores(unittest.TestCase):
    """Unit tests for load_run_scores."""

    def setUp(self) -> None:
        """Create an empty SQLite tracking store in a temporary directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.tracking_uri = f"sqlite:///{Path(self._tmp.name) / 'mlflow.db'}"
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        self.experiment_id = self.client.create_experiment("fusion")

    def tearDown(self) -> None:
        """Remove the temporary tracking store."""
        self._tmp.cleanup()

    def _run(self, metrics: list[tuple[str, float, int]], status: str = "FINISHED") -> str:
        """Log ``(name, value, step)`` metrics to a new run and end it with ``status``."""
        run_id = self.client.create_run(self.experiment_id).info.run_id
        for name, value, step in metrics:
            self.client.log_metric(run_id, name, value, step=step)
        if status != "RUNNING":
            self.client.set_terminated(run_id, status=status)
        return run_id

    def test_latest_value_of_every_metric_is_read(self) -> None:
        """Test that each metric enters with the value of its highest step.

        Input: a finished run logging ``val/mAP`` at steps 0 and 1 and ``test/det3d/mAP`` once.
        Expected: ``val/mAP`` 0.5 (step 1) and ``test/det3d/mAP`` 0.625.
        Check: the returned mapping.
        """
        run_id = self._run(
            [("val/mAP", 0.25, 0), ("val/mAP", 0.5, 1), ("test/det3d/mAP", 0.625, 0)]
        )

        self.assertEqual(
            load_run_scores(run_id, self.tracking_uri, prefix=""),
            {"val/mAP": 0.5, "test/det3d/mAP": 0.625},
        )

    def test_prefix_selects_the_metrics_of_one_stage(self) -> None:
        """Test that only the metrics whose name starts with the prefix are read.

        Input: a finished run with one validation and one test metric, prefix ``test/``.
        Expected: the test metric only.
        Check: the returned mapping.
        """
        run_id = self._run([("val/mAP", 0.5, 0), ("test/det3d/mAP", 0.625, 0)])

        self.assertEqual(
            load_run_scores(run_id, self.tracking_uri, prefix="test/"), {"test/det3d/mAP": 0.625}
        )

    def test_nan_stays_nan(self) -> None:
        """Test that a metric stored as NaN is read as NaN, not as the stored placeholder.

        Input: a finished run logging NaN for ``test/det3d/mAP_bus_90m_121m``.
        Expected: a NaN value under that name.
        Check: ``math.isnan`` of the value.
        """
        run_id = self._run([("test/det3d/mAP_bus_90m_121m", math.nan, 0)])

        self.assertTrue(
            math.isnan(
                load_run_scores(run_id, self.tracking_uri, prefix="")["test/det3d/mAP_bus_90m_121m"]
            )
        )

    def test_unfinished_run_raises(self) -> None:
        """Test that a failed or still running run is refused.

        Input: one run ended as FAILED and one left RUNNING, each with one metric.
        Expected: a ValueError naming the status for each.
        Check: the exception and its message.
        """
        for status in ("FAILED", "RUNNING"):
            with self.subTest(status=status):
                run_id = self._run([("test/det3d/mAP", 0.5, 0)], status=status)
                with self.assertRaisesRegex(ValueError, status):
                    load_run_scores(run_id, self.tracking_uri, prefix="")

    def test_prefix_matching_no_metric_raises(self) -> None:
        """Test that a prefix no metric starts with is refused.

        Input: a finished run with one validation metric, prefix ``test/``.
        Expected: a ValueError naming the prefix.
        Check: the exception and its message.
        """
        run_id = self._run([("val/mAP", 0.5, 0)])

        with self.assertRaisesRegex(ValueError, "test/"):
            load_run_scores(run_id, self.tracking_uri, prefix="test/")

    def test_infinite_values_are_read_as_infinite(self) -> None:
        """Test that a metric logged as infinite is read as infinite, not as the stored float.

        Input: a finished run logging ``test/loss`` as +inf and ``test/score`` as -inf, which
        MLflow's SQL store saves as the largest float of each sign, and ``test/det3d/mAP`` as 0.5.
        Expected: +inf, -inf and 0.5.
        Check: the returned mapping.
        """
        run_id = self._run(
            [("test/loss", math.inf, 0), ("test/score", -math.inf, 0), ("test/det3d/mAP", 0.5, 0)]
        )

        self.assertEqual(
            load_run_scores(run_id, self.tracking_uri, prefix="test/"),
            {"test/loss": math.inf, "test/score": -math.inf, "test/det3d/mAP": 0.5},
        )

    def test_missing_sqlite_database_raises_and_creates_nothing(self) -> None:
        """Test that a SQLite URI naming a missing file is refused before MLflow opens it.

        Input: a URI naming ``missing/mlflow.db`` inside the temporary directory.
        Expected: a FileNotFoundError naming the path, and neither the file nor its directory
        created.
        Check: the exception, its message and the file system.
        """
        missing = Path(self._tmp.name) / "missing" / "mlflow.db"

        with self.assertRaisesRegex(FileNotFoundError, re.escape(str(missing.resolve()))):
            load_run_scores("0" * 32, f"sqlite:///{missing}", prefix="test/")
        self.assertFalse(missing.parent.exists())

    def test_sqlite_uri_with_a_query_is_opened(self) -> None:
        """Test that a SQLite URI with query parameters reads the database it names.

        Input: the test store's URI with ``?timeout=30`` appended, one finished run.
        Expected: the run's metric, not a FileNotFoundError for a file named with the query.
        Check: the returned mapping.
        """
        run_id = self._run([("test/det3d/mAP", 0.5, 0)])

        scores = load_run_scores(run_id, f"{self.tracking_uri}?timeout=30", prefix="test/")

        self.assertEqual(scores, {"test/det3d/mAP": 0.5})

    def test_missing_relative_sqlite_database_names_the_absolute_path(self) -> None:
        """Test that a relative SQLite URI naming a missing file names the file it resolved to.

        Input: ``sqlite:///missing/mlflow.db`` with the temporary directory as working directory.
        Expected: a FileNotFoundError naming ``<temporary directory>/missing/mlflow.db``.
        Check: the exception message.
        """
        expected = Path(self._tmp.name).resolve() / "missing" / "mlflow.db"
        working_directory = os.getcwd()
        os.chdir(self._tmp.name)
        try:
            with self.assertRaisesRegex(FileNotFoundError, re.escape(str(expected))):
                load_run_scores("0" * 32, "sqlite:///missing/mlflow.db", prefix="test/")
        finally:
            os.chdir(working_directory)

    def test_empty_run_with_empty_prefix_names_no_prefix(self) -> None:
        """Test that a run without metrics read with an empty prefix names no prefix.

        Input: a finished run with no metric, prefix ``""``.
        Expected: a ValueError ending "logged no metric." with no prefix quoted.
        Check: the exception message.
        """
        run_id = self._run([])

        with self.assertRaisesRegex(ValueError, r"logged no metric\.$"):
            load_run_scores(run_id, self.tracking_uri, prefix="")
