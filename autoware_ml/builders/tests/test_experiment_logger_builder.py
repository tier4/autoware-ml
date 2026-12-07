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

"""Unit tests for the experiment logger builders: the logger a config instantiates and the run a
stage creates, or loads when the CLI created it, on an MLflow store in a temporary directory."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from omegaconf import DictConfig, OmegaConf

from autoware_ml.builders.experiment_logger_builder import (
    build_experiment_logger,
    build_run_context,
)
from autoware_ml.builders.tests.conftest import clear_hydra_runtime, seed_hydra_runtime
from autoware_ml.loggers.mlflow_logger import MlflowExperimentLogger
from autoware_ml.loggers.run import (
    AUTOWARE_ML_HYDRA_RUN_DIR_ENV,
    AUTOWARE_ML_RUN_ID_ENV,
    AUTOWARE_ML_RUN_REOPENED_ENV,
    RunSpec,
    generate_experiment_name,
    generate_scratch_hydra_dir,
)
from autoware_ml.utils.config.tests.config_roots import compose_task

CONFIG_NAME = "detection3d/tiny/tiny_b1_1e_corpus"
EXPERIMENT_GROUP_NAME = "centerpoint/t4_v2"
EXPERIMENT_NAME = "base"
EXPERIMENT_UID = "2026.10.15.12.00.00"
FULL_EXPERIMENT_NAME = f"{EXPERIMENT_GROUP_NAME}/{EXPERIMENT_NAME}"


class ExperimentLoggerBuilderTestCase(unittest.TestCase):
    """Shared fixtures: a temporary MLflow store and the run nodes of ``default_task.yaml``."""

    def setUp(self) -> None:
        """Create the temporary directory and clear the run handoff variables of the CLI."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop(AUTOWARE_ML_RUN_ID_ENV, None)
        os.environ.pop(AUTOWARE_ML_RUN_REOPENED_ENV, None)

    def seed_hydra_runtime(self) -> Path:
        """Seed the Hydra runtime the builders read, cleared after the test.

        Returns:
            The Hydra work directory of the run.
        """
        runtime = seed_hydra_runtime(self.tmp_path)
        self.addCleanup(clear_hydra_runtime)
        return runtime.work_dir

    def run_cfg(self) -> DictConfig:
        """The experiment bookkeeping and logger nodes of ``default_task.yaml``."""
        return OmegaConf.create(
            {
                "experiment_group_name": EXPERIMENT_GROUP_NAME,
                "experiment_name": EXPERIMENT_NAME,
                "experiment_uid": EXPERIMENT_UID,
                "logger": {
                    "_target_": "autoware_ml.loggers.mlflow_logger.MlflowExperimentLogger",
                    "trainer_logger": {
                        "tracking_uri": f"sqlite:///{self.tmp_path / 'mlruns' / 'mlflow.db'}"
                    },
                    "tags": {"owner": "alice"},
                },
            }
        )

    def experiment_logger(self, cfg: DictConfig) -> MlflowExperimentLogger:
        """Build the experiment logger of the config, which must be the MLflow one."""
        experiment_logger = build_experiment_logger(cfg)
        self.assertIsInstance(experiment_logger, MlflowExperimentLogger)
        return experiment_logger

    def prepare_run(
        self, experiment_logger: MlflowExperimentLogger, run_name: str, hydra_dir: Path | None
    ) -> str:
        """Create a train run as the CLI does before it starts the entrypoint.

        Returns:
            The id of the run.
        """
        return experiment_logger.create_run(
            RunSpec(
                experiment_name=FULL_EXPERIMENT_NAME,
                run_name=run_name,
                config_name=CONFIG_NAME,
                stage="train",
                hydra_dir=hydra_dir,
            )
        ).run_id

    def store_exists(self) -> bool:
        """Whether the MLflow store was created."""
        return (self.tmp_path / "mlruns" / "mlflow.db").exists()


class TestBuildExperimentLogger(ExperimentLoggerBuilderTestCase):
    """The ``logger`` node of the config decides the experiment logger."""

    def test_logger_node_instantiates_the_experiment_logger(self) -> None:
        """
        Input: a config whose ``logger`` node targets the MLflow logger with one tag.
        Expected: the MLflow experiment logger is built with the tags of the node.
        Check: the type and the tags of the built logger.
        """
        experiment_logger = self.experiment_logger(self.run_cfg())

        self.assertEqual(experiment_logger.tags, {"owner": "alice"})

    def test_config_without_logger_node_has_no_experiment_logger(self) -> None:
        """
        Input: a config without a ``logger`` node, as ``~logger`` leaves it.
        Expected: no experiment logger, so the stage runs without a run.
        Check: the builder returns None.
        """
        cfg = self.run_cfg()
        del cfg["logger"]

        self.assertIsNone(build_experiment_logger(cfg))

    def test_bundled_default_logger_builds_the_mlflow_logger(self) -> None:
        """
        Input: ``default_task.yaml`` composed from the bundled configs, its MLflow store moved
            to the temporary directory.
        Expected: the ``logger`` group selects ``mlflow``, which extends ``base`` into a node
            the MLflow experiment logger takes.
        Check: the type and the empty tags of the built logger.
        """
        tracking_uri = f"sqlite:///{self.tmp_path / 'mlruns' / 'mlflow.db'}"
        cfg = compose_task(
            "tasks/default_task", [f"logger.trainer_logger.tracking_uri={tracking_uri}"]
        )
        self.addCleanup(clear_hydra_runtime)

        experiment_logger = self.experiment_logger(cfg)

        self.assertEqual(experiment_logger.tags, {})

    def test_bundled_config_without_logger_has_no_experiment_logger(self) -> None:
        """
        Input: ``default_task.yaml`` composed from the bundled configs with ``~logger``.
        Expected: no experiment logger.
        Check: the builder returns None.
        """
        cfg = compose_task("tasks/default_task", ["~logger"])
        self.addCleanup(clear_hydra_runtime)

        self.assertIsNone(build_experiment_logger(cfg))

    def test_bundled_scratch_hydra_dir_matches_the_cli_one(self) -> None:
        """
        Input: ``default_task.yaml`` composed from the bundled configs with ``~logger``, an
            experiment and a working directory, without the Hydra directory the CLI sets.
        Expected: the Hydra directory the config falls back to sits where the CLI puts the
            Hydra directory of a run without an experiment logger.
        Check: both directories without their date and time parts.
        """
        os.environ.pop(AUTOWARE_ML_HYDRA_RUN_DIR_ENV, None)
        cfg = compose_task(
            "tasks/default_task",
            [
                "~logger",
                f"working_dir={self.tmp_path}",
                f"experiment_group_name={EXPERIMENT_GROUP_NAME}",
                f"experiment_name={EXPERIMENT_NAME}",
            ],
        )
        self.addCleanup(clear_hydra_runtime)
        cli_hydra_dir = generate_scratch_hydra_dir(
            self.tmp_path,
            generate_experiment_name(EXPERIMENT_GROUP_NAME, EXPERIMENT_NAME),
            datetime(2026, 3, 17, 9),
        )

        self.assertEqual(Path(cfg.hydra.run.dir).parent.parent, cli_hydra_dir.parent.parent)


class TestBuildRunContext(ExperimentLoggerBuilderTestCase):
    """A stage creates its run, or loads the run the CLI created for it."""

    def test_run_is_named_from_the_config_keys_on_the_hydra_work_dir(self) -> None:
        """
        Input: a config with ``experiment_group_name``, ``experiment_name`` and
            ``experiment_uid`` and a test stage without a pre-created run.
        Expected: the experiment is ``<experiment_group_name>/<experiment_name>``, the run is
            ``<stage>_<experiment_name>_<uid>`` and its Hydra directory is the running Hydra
            job's.
        Check: the fields of the created run.
        """
        work_dir = self.seed_hydra_runtime()
        cfg = self.run_cfg()

        run = build_run_context(
            cfg, self.experiment_logger(cfg), stage="test", config_name=CONFIG_NAME
        )

        self.assertEqual(run.experiment_name, FULL_EXPERIMENT_NAME)
        self.assertEqual(run.run_name, f"test_base_{EXPERIMENT_UID}")
        self.assertEqual(run.hydra_dir, work_dir)
        self.assertEqual(run.tags["stage"], "test")
        self.assertFalse(run.reopened)

    def test_builder_requires_the_experiment_keys(self) -> None:
        """
        Input: a config without ``experiment_group_name``.
        Expected: the experiment cannot be named, so the builder fails before touching the
            store.
        Check: a ValueError naming the key is raised and no store is created.
        """
        self.seed_hydra_runtime()
        cfg = self.run_cfg()
        del cfg["experiment_group_name"]

        with self.assertRaisesRegex(ValueError, "experiment_group_name"):
            build_run_context(
                cfg, self.experiment_logger(cfg), stage="train", config_name=CONFIG_NAME
            )
        self.assertFalse(self.store_exists())

    def test_builder_requires_the_hydra_runtime(self) -> None:
        """
        Input: a train stage built outside a running Hydra job.
        Expected: the run has no Hydra directory, so the builder fails before touching the
            store.
        Check: a ValueError is raised and no store is created.
        """
        cfg = self.run_cfg()

        with self.assertRaises(ValueError):
            build_run_context(
                cfg, self.experiment_logger(cfg), stage="train", config_name=CONFIG_NAME
            )
        self.assertFalse(self.store_exists())

    def test_pre_created_run_is_loaded_instead_of_creating_a_new_one(self) -> None:
        """
        Input: ``AUTOWARE_ML_RUN_ID`` naming a run prepared on the seeded Hydra directory and
            ``AUTOWARE_ML_RUN_REOPENED`` set to false and to true, as the CLI hands them over.
        Expected: that run is loaded with the reopened flag of the handoff.
        Check: the run id, the run name and the reopened flag.
        """
        work_dir = self.seed_hydra_runtime()
        cfg = self.run_cfg()
        experiment_logger = self.experiment_logger(cfg)
        run_id = self.prepare_run(experiment_logger, "train_base_prepared", work_dir)
        os.environ[AUTOWARE_ML_RUN_ID_ENV] = run_id

        for reopened in (False, True):
            with self.subTest(reopened=reopened):
                os.environ[AUTOWARE_ML_RUN_REOPENED_ENV] = str(reopened).lower()

                run = build_run_context(
                    cfg, experiment_logger, stage="train", config_name=CONFIG_NAME
                )

                self.assertEqual(run.run_id, run_id)
                self.assertEqual(run.run_name, "train_base_prepared")
                self.assertIs(run.reopened, reopened)

    def test_pre_created_run_requires_the_reopened_flag(self) -> None:
        """
        Input: ``AUTOWARE_ML_RUN_ID`` without ``AUTOWARE_ML_RUN_REOPENED``.
        Expected: the handoff is incomplete, so the builder refuses it.
        Check: a ValueError naming ``AUTOWARE_ML_RUN_REOPENED`` is raised.
        """
        self.seed_hydra_runtime()
        cfg = self.run_cfg()
        os.environ[AUTOWARE_ML_RUN_ID_ENV] = "run-1"

        with self.assertRaisesRegex(ValueError, AUTOWARE_ML_RUN_REOPENED_ENV):
            build_run_context(
                cfg, self.experiment_logger(cfg), stage="train", config_name=CONFIG_NAME
            )

    def test_pre_created_run_on_another_hydra_dir_is_rejected(self) -> None:
        """
        Input: ``AUTOWARE_ML_RUN_ID`` naming a run prepared on a different Hydra directory.
        Expected: the builder refuses to write the run from a directory it was not prepared
            for.
        Check: a RuntimeError mentioning the mismatch is raised.
        """
        self.seed_hydra_runtime()
        cfg = self.run_cfg()
        experiment_logger = self.experiment_logger(cfg)
        os.environ[AUTOWARE_ML_RUN_ID_ENV] = self.prepare_run(
            experiment_logger, "train_base_other", hydra_dir=None
        )
        os.environ[AUTOWARE_ML_RUN_REOPENED_ENV] = "false"

        with self.assertRaisesRegex(RuntimeError, "does not match"):
            build_run_context(cfg, experiment_logger, stage="train", config_name=CONFIG_NAME)
