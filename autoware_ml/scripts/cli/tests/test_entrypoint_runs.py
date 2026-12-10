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

"""Tests for the run status of a train or test run started from its entrypoint, without the
CLI, on an MLflow store in a temporary directory."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf

from autoware_ml.builders.tests.conftest import clear_hydra_runtime, seed_hydra_runtime
from autoware_ml.loggers.run import resolve_experiment_name
from autoware_ml.scripts.cli import test as test_script
from autoware_ml.scripts.cli import train as train_script

UNSET_VARIABLE = "AUTOWARE_ML_TEST_UNSET_VARIABLE"


class EntrypointRunTestCase(unittest.TestCase):
    """Shared fixtures: the Hydra runtime of the entrypoint and a config with an MLflow logger."""

    def setUp(self) -> None:
        """Create the temporary directory, seed the Hydra runtime and unset the variable."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        seed_hydra_runtime(self.tmp_path)
        self.addCleanup(clear_hydra_runtime)
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop(UNSET_VARIABLE, None)

    def unresolvable_cfg(self) -> DictConfig:
        """A task config whose ``unused`` node interpolates an unset environment variable."""
        return OmegaConf.create(
            {
                "experiment_group_name": "centerpoint/t4_v2",
                "experiment_name": "base",
                "experiment_uid": "2026.10.15.12.00.00",
                "seed": 0,
                "logger": {
                    "_target_": "autoware_ml.loggers.mlflow_logger.MlflowExperimentLogger",
                    "trainer_logger": {
                        "tracking_uri": f"sqlite:///{self.tmp_path / 'mlruns' / 'mlflow.db'}"
                    },
                    "tags": {},
                },
                "unused": "${oc.env:" + UNSET_VARIABLE + "}",
            }
        )

    def only_run_status(self, cfg: DictConfig) -> str:
        """Status of the only run of the experiment of the config."""
        client = MlflowClient(tracking_uri=cfg.logger.trainer_logger.tracking_uri)
        experiment = client.get_experiment_by_name(resolve_experiment_name(cfg))
        self.assertIsNotNone(experiment)
        runs = client.search_runs([experiment.experiment_id])
        self.assertEqual(len(runs), 1)
        return runs[0].info.status


class TestEntrypointHoldsItsRun(EntrypointRunTestCase):
    """A train or test run is closed as failed from its creation on."""

    def test_train_config_that_does_not_resolve_fails_the_run(self) -> None:
        """
        Input: a train run directly from the entrypoint, with a config node that interpolates
            an unset environment variable and that the stage does not read.
        Expected: the run is created, the config fails to resolve before the session and the
            run ends FAILED instead of staying RUNNING.
        Check: the raised error, that the stage never ran and the status of the only run.
        """
        cfg = self.unresolvable_cfg()

        with (
            patch.object(train_script, "configure_torch_runtime"),
            patch.object(train_script, "run_training") as run_training_mock,
        ):
            with self.assertRaisesRegex(Exception, UNSET_VARIABLE):
                train_script.main(cfg)

        run_training_mock.assert_not_called()
        self.assertEqual(self.only_run_status(cfg), RunStatus.to_string(RunStatus.FAILED))

    def test_test_config_that_does_not_resolve_fails_the_run(self) -> None:
        """
        Input: a test run directly from the entrypoint, with a config node that interpolates
            an unset environment variable and that the stage does not read.
        Expected: the run is created, the config fails to resolve before the session and the
            run ends FAILED instead of staying RUNNING.
        Check: the raised error, that the stage never ran and the status of the only run.
        """
        cfg = self.unresolvable_cfg()
        checkpoint_path = self.tmp_path / "best.ckpt"

        with (
            patch.object(
                test_script,
                "build_weight_checkpoint_paths",
                return_value=([checkpoint_path], checkpoint_path),
            ),
            patch.object(test_script, "configure_torch_runtime"),
            patch.object(test_script, "run_evaluation") as run_evaluation_mock,
        ):
            with self.assertRaisesRegex(Exception, UNSET_VARIABLE):
                test_script.main(cfg)

        run_evaluation_mock.assert_not_called()
        self.assertEqual(self.only_run_status(cfg), RunStatus.to_string(RunStatus.FAILED))
