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

"""Tests for the MLflow experiment logger against a SQLite store in a temporary directory."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient

from autoware_ml.loggers.mlflow_logger import (
    MLFLOW_PARENT_RUN_ID,
    MLFLOW_RUN_NAME,
    MlflowExperimentLogger,
    generate_artifact_location,
    resolve_tracking_uri,
    sanitize_mlflow_param_key,
    sanitize_mlflow_param_keys,
)
from autoware_ml.loggers.run import RunSpec

CONFIG_NAME = "calibration_status/calibration_status_classifier/resnet18_t4dataset"
EXPERIMENT_NAME = "calibration_status/T4Dataset-base-v1.0.0/t4dataset/resnet18_t4dataset"
RUN_NAME = "train_resnet18_t4dataset_2026.03.17.09.00.00"
FINISHED = RunStatus.to_string(RunStatus.FINISHED)
FAILED = RunStatus.to_string(RunStatus.FAILED)
RUNNING = RunStatus.to_string(RunStatus.RUNNING)


def _spec(**overrides) -> RunSpec:
    fields = {
        "experiment_name": EXPERIMENT_NAME,
        "run_name": RUN_NAME,
        "config_name": CONFIG_NAME,
        "stage": "train",
    }
    fields.update(overrides)
    return RunSpec(**fields)


class MlflowLoggerTestCase(unittest.TestCase):
    """Shared fixtures: a temporary directory holding the MLflow store."""

    def setUp(self) -> None:
        """Create the temporary directory of the store."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)

    def tracking_uri(self) -> str:
        """SQLite URI of the store in the temporary directory."""
        return f"sqlite:///{self.tmp_path / 'mlruns' / 'mlflow.db'}"

    def logger(self, tags: dict[str, str] | None = None) -> MlflowExperimentLogger:
        """An MLflow experiment logger on the temporary store."""
        return MlflowExperimentLogger(
            tags=tags or {}, trainer_logger={"tracking_uri": self.tracking_uri()}
        )

    def status(self, experiment_logger: MlflowExperimentLogger, run_id: str) -> str:
        """Status of a run read back from the store."""
        client = MlflowClient(tracking_uri=experiment_logger.tracking_uri)
        return client.get_run(run_id).info.status

    def set_rank(self, rank: int) -> None:
        """Run the rest of the test as the process of a distributed rank."""
        rank_patch = patch.object(rank_zero_only, "rank", rank)
        rank_patch.start()
        self.addCleanup(rank_patch.stop)


class TestInit(MlflowLoggerTestCase):
    """The logger checks its config when it is built."""

    def test_trainer_logger_arguments_reach_the_lightning_logger(self) -> None:
        """
        Input: a logger config whose trainer_logger sets an MLFlowLogger argument next to the
            tracking URI.
        Expected: the Lightning logger of a run gets the argument and the resolved tracking
            URI.
        Check: the attributes of the built MLFlowLogger.
        """
        experiment_logger = MlflowExperimentLogger(
            tags={},
            trainer_logger={"tracking_uri": self.tracking_uri(), "prefix": "stage"},
        )
        run = experiment_logger.create_run(_spec())

        trainer_logger = experiment_logger.build_trainer_logger(run)

        self.assertEqual(trainer_logger._prefix, "stage")
        self.assertEqual(trainer_logger._tracking_uri, experiment_logger.tracking_uri)
        self.assertEqual(trainer_logger.run_id, run.run_id)

    def test_arguments_set_for_every_run_are_rejected(self) -> None:
        """
        Input: a trainer_logger that sets an argument the logger sets for every run.
        Expected: the logger refuses the config before any run is created.
        Check: a ValueError naming the argument, for each reserved argument.
        """
        for argument in ("experiment_name", "run_name", "run_id", "tags", "artifact_location"):
            with self.subTest(argument=argument):
                with self.assertRaisesRegex(ValueError, argument):
                    MlflowExperimentLogger(
                        tags={},
                        trainer_logger={"tracking_uri": self.tracking_uri(), argument: "x"},
                    )

    def test_tags_set_on_every_run_are_rejected(self) -> None:
        """
        Input: config tags that reuse a tag Autoware-ML sets on every run or an MLflow system
            tag.
        Expected: the logger refuses the config, so a config tag never replaces a tag the
            stages read back, such as ``hydra_dir``.
        Check: a ValueError naming the tag, for each reserved tag.
        """
        for tag in ("hydra_dir", "stage", "mlflow.runName"):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(ValueError, f"logger.tags must not set.*{tag}"):
                    self.logger(tags={tag: "x"})

    def test_trainer_logger_without_tracking_uri_is_rejected(self) -> None:
        """
        Input: a trainer_logger without ``tracking_uri``.
        Expected: the logger has no store, so it refuses the config.
        Check: a ValueError naming ``tracking_uri``.
        """
        with self.assertRaisesRegex(ValueError, "tracking_uri"):
            MlflowExperimentLogger(tags={}, trainer_logger={})


class TestCreateRun(MlflowLoggerTestCase):
    """A new run gets its directory, its tags and its parent."""

    def test_run_lives_in_the_artifact_directory_of_its_experiment(self) -> None:
        """
        Input: a train run without a Hydra directory, as the CLI creates it.
        Expected: the experiment root is ``<store>/<experiment_name>``, the run directory is
            the MLflow artifact directory of the run and the Hydra directory sits inside it.
        Check: the run context and the experiment read back from the store.
        """
        experiment_logger = self.logger()

        run = experiment_logger.create_run(_spec())

        expected_root = self.tmp_path / "mlruns" / EXPERIMENT_NAME
        self.assertEqual(run.logger, "mlflow")
        self.assertEqual(run.artifact_dir, expected_root / run.run_id / "artifacts")
        self.assertTrue(run.artifact_dir.is_dir())
        self.assertEqual(run.hydra_dir, run.artifact_dir / "hydra")
        self.assertFalse(run.reopened)
        client = MlflowClient(tracking_uri=experiment_logger.tracking_uri)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        self.assertIsNotNone(experiment)
        self.assertEqual(experiment.artifact_location, expected_root.resolve().as_uri())

    def test_run_records_its_name_tags_and_parent(self) -> None:
        """
        Input: a deploy run with a Hydra directory, a parent run, extra tags and config tags.
        Expected: MLflow holds the run name, the default tags, the extra tags, the config tags
            and the parent tag that nests the run.
        Check: the tags of the run read back from the store.
        """
        experiment_logger = self.logger(tags={"owner": "alice"})
        hydra_dir = self.tmp_path / "hydra_run"

        run = experiment_logger.create_run(
            _spec(
                stage="deploy",
                parent_run_id="train-run",
                extra_tags={"checkpoint_path": "/ckpt/best.ckpt"},
                hydra_dir=hydra_dir,
            )
        )

        tags = (
            MlflowClient(tracking_uri=experiment_logger.tracking_uri).get_run(run.run_id).data.tags
        )
        self.assertEqual(tags[MLFLOW_RUN_NAME], RUN_NAME)
        self.assertEqual(tags[MLFLOW_PARENT_RUN_ID], "train-run")
        self.assertEqual(tags["stage"], "deploy")
        self.assertEqual(tags["config_name"], CONFIG_NAME)
        self.assertEqual(tags["hydra_dir"], str(hydra_dir))
        self.assertEqual(tags["artifact_dir"], str(run.artifact_dir))
        self.assertEqual(tags["checkpoint_path"], "/ckpt/best.ckpt")
        self.assertEqual(tags["owner"], "alice")
        self.assertEqual(run.hydra_dir, hydra_dir)
        self.assertEqual(run.tags["owner"], "alice")

    def test_config_tag_set_by_the_stage_is_rejected(self) -> None:
        """
        Input: a config tag ``checkpoint_path`` and a deploy run that sets the same extra tag.
        Expected: the run is not created, so the config does not replace the lineage of the
            deploy.
        Check: a ValueError naming the tag, and the store holds no run.
        """
        experiment_logger = self.logger(tags={"checkpoint_path": "x"})

        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            experiment_logger.create_run(
                _spec(stage="deploy", extra_tags={"checkpoint_path": "/ckpt/best.ckpt"})
            )
        self.assertFalse((self.tmp_path / "mlruns").exists())

    def test_two_configs_with_the_same_experiment_share_one_experiment_and_root(self) -> None:
        """
        Input: two config files that set the same experiment_group_name and experiment_name.
        Expected: both runs land in one experiment with one artifact root, so the second
            config does not fail with "already exists with artifact root".
        Check: the experiment roots and the config_name tags of both runs.
        """
        experiment_logger = self.logger()

        first = experiment_logger.create_run(_spec(config_name="calibration_status/a/variant_a"))
        second = experiment_logger.create_run(_spec(config_name="calibration_status/a/variant_b"))

        self.assertEqual(first.artifact_dir.parent.parent, second.artifact_dir.parent.parent)
        self.assertNotEqual(first.tags["config_name"], second.tags["config_name"])

    def test_experiment_with_another_artifact_root_is_rejected(self) -> None:
        """
        Input: the experiment already exists in the store with an artifact root that is not
            keyed on its name.
        Expected: no run is created in the foreign layout.
        Check: a RuntimeError naming the experiment and the existing root is raised.
        """
        experiment_logger = self.logger()
        client = MlflowClient(tracking_uri=experiment_logger.tracking_uri)
        legacy_root = (self.tmp_path / "mlruns" / "1").resolve()
        client.create_experiment(EXPERIMENT_NAME, artifact_location=legacy_root.as_uri())

        with self.assertRaisesRegex(RuntimeError, str(legacy_root)):
            experiment_logger.create_run(_spec())


class TestLoadRun(MlflowLoggerTestCase):
    """A stage loads the run the CLI created or reopened for it."""

    def test_loaded_run_matches_the_created_run(self) -> None:
        """
        Input: a run created by one logger and loaded by another on the same store, as the CLI
            and the entrypoint do.
        Expected: the same run id, name, directories and tags, without the MLflow system tags.
        Check: the fields of both run contexts.
        """
        created = self.logger(tags={"owner": "alice"}).create_run(_spec())

        loaded = self.logger().load_run(EXPERIMENT_NAME, created.run_id, reopened=False)

        self.assertEqual(loaded, created)

    def test_run_of_another_experiment_is_rejected(self) -> None:
        """
        Input: a run id loaded under an experiment it does not belong to.
        Expected: the logger refuses to continue a run of another experiment.
        Check: a ValueError saying which experiment the run belongs to.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())

        with self.assertRaisesRegex(ValueError, "belongs to experiment"):
            experiment_logger.load_run("other/experiment", run.run_id, reopened=False)

    def test_run_without_a_hydra_dir_tag_is_rejected(self) -> None:
        """
        Input: a run whose ``hydra_dir`` tag was deleted.
        Expected: the run has no Hydra directory to continue in, so loading it fails.
        Check: a RuntimeError naming ``hydra_dir``.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())
        MlflowClient(tracking_uri=experiment_logger.tracking_uri).delete_tag(
            run.run_id, "hydra_dir"
        )

        with self.assertRaisesRegex(RuntimeError, "hydra_dir"):
            experiment_logger.load_run(EXPERIMENT_NAME, run.run_id, reopened=False)

    def test_reopened_run_is_running_again(self) -> None:
        """
        Input: a finished run reopened for a resumed training.
        Expected: the run is RUNNING again and marked as reopened.
        Check: the run status and the reopened flag.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())
        MlflowClient(tracking_uri=experiment_logger.tracking_uri).set_terminated(run.run_id)

        reopened = experiment_logger.reopen_run(EXPERIMENT_NAME, run.run_id)

        self.assertTrue(reopened.reopened)
        self.assertEqual(self.status(experiment_logger, run.run_id), RUNNING)


class TestSession(MlflowLoggerTestCase):
    """A session records a stage that has a trainer."""

    def setUp(self) -> None:
        """Replace the MLflow system metrics monitor with a mock."""
        super().setUp()
        monitor_patch = patch("autoware_ml.loggers.mlflow_logger.SystemMetricsMonitor")
        self.monitor_mock = monitor_patch.start()
        self.addCleanup(monitor_patch.stop)

    def test_successful_stage_logs_params_and_finishes_the_run(self) -> None:
        """
        Input: a session around a stage that returns.
        Expected: the trainer logger is bound to the run, the config is logged as sanitized
            parameters, the system metrics are monitored and the run ends FINISHED.
        Check: the logger, the parameters, the monitor calls and the run status.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())

        with experiment_logger.session(run, {"trainer": {"max_epochs": 2}, "a&b": 1}) as logger:
            self.assertIsInstance(logger, MLFlowLogger)
            self.assertEqual(logger.run_id, run.run_id)

        params = (
            MlflowClient(tracking_uri=experiment_logger.tracking_uri)
            .get_run(run.run_id)
            .data.params
        )
        self.assertEqual(params, {"trainer/max_epochs": "2", "aandb": "1"})  # cspell:ignore aandb
        self.monitor_mock.return_value.start.assert_called_once_with()
        self.monitor_mock.return_value.finish.assert_called_once_with()
        self.assertEqual(self.status(experiment_logger, run.run_id), FINISHED)

    def test_failed_stage_fails_the_run_and_raises(self) -> None:
        """
        Input: a session around a stage that raises.
        Expected: the system metrics monitor stops, the run ends FAILED and the error
            propagates.
        Check: the raised error, the monitor call and the run status.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())

        with self.assertRaisesRegex(RuntimeError, "stage broke"):
            with experiment_logger.session(run, {}):
                raise RuntimeError("stage broke")

        self.monitor_mock.return_value.finish.assert_called_once_with()
        self.assertEqual(self.status(experiment_logger, run.run_id), FAILED)

    def test_non_zero_rank_monitors_no_system_metrics(self) -> None:
        """
        Input: the system metrics monitor entered on rank 1.
        Expected: only rank zero monitors, so no monitor is started.
        Check: the monitor is never built.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())
        self.set_rank(1)

        with experiment_logger.monitor_system_metrics(run):
            pass

        self.monitor_mock.assert_not_called()


class TestHold(MlflowLoggerTestCase):
    """A command holds its run until the stage records it."""

    def test_command_raising_before_its_stage_fails_the_held_run(self) -> None:
        """
        Input: a run held by a command that exits with an error before its stage starts.
        Expected: the run ends FAILED and the exit propagates.
        Check: the exit code and the run status.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())

        with self.assertRaises(SystemExit) as exit_info:
            with experiment_logger.hold(run):
                raise SystemExit(1)

        self.assertEqual(exit_info.exception.code, 1)
        self.assertEqual(self.status(experiment_logger, run.run_id), FAILED)

    def test_command_returning_leaves_the_held_run_to_its_stage(self) -> None:
        """
        Input: a run held by a command that returns.
        Expected: the hold does not close the run, the stage does.
        Check: the run is still RUNNING.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())

        with experiment_logger.hold(run):
            pass

        self.assertEqual(self.status(experiment_logger, run.run_id), RUNNING)


class TestEndRun(MlflowLoggerTestCase):
    """Rank zero alone closes a run."""

    def test_non_zero_rank_leaves_the_status_to_rank_zero(self) -> None:
        """
        Input: a running run ended as failed on rank 1 of a distributed run.
        Expected: only rank zero writes the status, so the run stays RUNNING.
        Check: the run status read back from the store.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec())
        self.set_rank(1)

        experiment_logger.end_run(run, succeeded=False)

        self.assertEqual(self.status(experiment_logger, run.run_id), RUNNING)


class TestRecord(MlflowLoggerTestCase):
    """A record context records a stage without a trainer."""

    def test_successful_stage_logs_the_config_with_dotted_keys_and_finishes_the_run(
        self,
    ) -> None:
        """
        Input: a record context around a stage without a trainer that returns, as deploy runs.
        Expected: the config is logged with sanitized dotted keys and lists as JSON, and the
            run ends FINISHED.
        Check: the parameters and the status read back from the store.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec(stage="deploy"))

        with experiment_logger.record(
            run,
            {
                "name_mapping": {"vehicle.emergency (ambulance & police)": "car"},
                "deploy": {"opset": 17, "input_names": ["points", "coors"]},
            },
        ):
            pass

        params = (
            MlflowClient(tracking_uri=experiment_logger.tracking_uri)
            .get_run(run.run_id)
            .data.params
        )
        self.assertEqual(
            params,
            {
                "name_mapping.vehicle.emergency ambulance and police": "car",
                "deploy.opset": "17",
                "deploy.input_names": '["points", "coors"]',
            },
        )
        self.assertEqual(self.status(experiment_logger, run.run_id), FINISHED)

    def test_failed_stage_fails_the_run_and_raises(self) -> None:
        """
        Input: a record context around a stage that raises.
        Expected: the run ends FAILED and the error propagates.
        Check: the raised error and the run status.
        """
        experiment_logger = self.logger()
        run = experiment_logger.create_run(_spec(stage="deploy"))

        with self.assertRaisesRegex(RuntimeError, "export broke"):
            with experiment_logger.record(run, {}):
                raise RuntimeError("export broke")

        self.assertEqual(self.status(experiment_logger, run.run_id), FAILED)


class TestReopenedParams(MlflowLoggerTestCase):
    """A reopened run logs only the parameters it has not logged yet."""

    def trainer_logger_with_params(self, params: dict[str, str]) -> MagicMock:
        """A Lightning logger stand-in whose run already holds ``params``."""
        trainer_logger = MagicMock(spec=MLFlowLogger)
        trainer_logger.run_id = "run-1"
        trainer_logger.experiment.get_run.return_value.data.params = params
        return trainer_logger

    def test_fresh_run_logs_all_params(self) -> None:
        """
        Input: a run without parameters.
        Expected: every parameter of the config is logged.
        Check: the parameters passed to the Lightning logger.
        """
        trainer_logger = self.trainer_logger_with_params({})

        self.logger().log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.log_hyperparams.assert_called_once_with({"trainer": {"max_epochs": 50}})

    def test_reopened_run_logs_only_new_keys_and_tags_drift(self) -> None:
        """
        Input: a reopened run that logged a patience of 15, resumed with 40 and a new seed.
        Expected: only the new key is logged, the changed value is warned about and recorded
            in the ``param_drift`` tag, since MLflow parameters are immutable.
        Check: the logged parameters, the warning and the tag.
        """
        trainer_logger = self.trainer_logger_with_params(
            {"callbacks/early_stopping/patience": "15", "trainer/max_epochs": "50"}
        )
        params = {
            "callbacks": {"early_stopping": {"patience": 40}},
            "trainer": {"max_epochs": 50},
            "seed": 42,
        }

        with self.assertLogs("autoware_ml.loggers.mlflow_logger", level="WARNING") as logs:
            self.logger().log_hyperparameters(trainer_logger, params)

        trainer_logger.log_hyperparams.assert_called_once_with({"seed": 42})
        self.assertIn("callbacks/early_stopping/patience: 15 -> 40", "\n".join(logs.output))
        trainer_logger.experiment.set_tag.assert_called_once_with(
            "run-1", "param_drift", "callbacks/early_stopping/patience: 15 -> 40"
        )

    def test_reopened_run_without_changes_logs_nothing(self) -> None:
        """
        Input: a reopened run resumed with the parameters it already logged.
        Expected: nothing new is logged and no drift is recorded.
        Check: the logged parameters and the tag calls.
        """
        trainer_logger = self.trainer_logger_with_params({"trainer/max_epochs": "50"})

        self.logger().log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.log_hyperparams.assert_called_once_with({})
        trainer_logger.experiment.set_tag.assert_not_called()

    def test_non_zero_rank_skips_param_reconciliation(self) -> None:
        """
        Input: the parameters logged on rank 1, where the MLflow experiment property returns a
            dummy whose ``get_run()`` yields None.
        Expected: the logger does not read the run back, which would crash every DDP launch,
            and hands the parameters to the Lightning logger.
        Check: ``get_run`` is not called and the parameters are passed through.
        """
        self.set_rank(1)
        trainer_logger = self.trainer_logger_with_params({"trainer/max_epochs": "50"})

        self.logger().log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.experiment.get_run.assert_not_called()
        trainer_logger.log_hyperparams.assert_called_once_with({"trainer": {"max_epochs": 50}})


class TestParamKeys(unittest.TestCase):
    """Parameter keys are made valid for MLflow."""

    def test_sanitize_mlflow_param_key_replaces_unsupported_label_characters(self) -> None:
        """
        Input: a key with parentheses and an ampersand from a class name mapping.
        Expected: the parentheses are dropped and the ampersand becomes ``and``.
        Check: the sanitized key.
        """
        key = "name_mapping/vehicle.emergency (ambulance & police)"

        self.assertEqual(
            sanitize_mlflow_param_key(key), "name_mapping/vehicle.emergency ambulance and police"
        )

    def test_sanitize_mlflow_param_keys_sanitizes_nested_mapping_keys(self) -> None:
        """
        Input: a nested mapping with an unsupported key.
        Expected: the nested key is sanitized and the value kept.
        Check: the sanitized mapping.
        """
        params = {"name_mapping": {"vehicle.emergency (ambulance & police)": "car"}}

        self.assertEqual(
            sanitize_mlflow_param_keys(params),
            {"name_mapping": {"vehicle.emergency ambulance and police": "car"}},
        )

    def test_sanitize_mlflow_param_keys_rejects_key_collisions(self) -> None:
        """
        Input: two keys that sanitize to the same key.
        Expected: one parameter would overwrite the other, so the keys are refused.
        Check: a ValueError about the collision.
        """
        with self.assertRaisesRegex(ValueError, "collision after sanitization"):
            sanitize_mlflow_param_keys({"a&b": 1, "aandb": 2})  # cspell:ignore aandb

    def test_sanitize_mlflow_param_key_rejects_remaining_invalid_characters(self) -> None:
        """
        Input: a key with a character the sanitizer does not replace.
        Expected: the key stays invalid, so it is refused.
        Check: a ValueError naming the original key.
        """
        with self.assertRaisesRegex(ValueError, "original: bad@key"):
            sanitize_mlflow_param_key("bad@key")


class TestStoreLayout(MlflowLoggerTestCase):
    """The store and the experiment roots sit where the tracking URI says."""

    def test_resolve_tracking_uri_expands_relative_sqlite_path_from_cwd(self) -> None:
        """
        Input: a relative ``sqlite:///`` URI resolved in the temporary directory.
        Expected: the path is made absolute against the current working directory.
        Check: the resolved URI.
        """
        cwd = Path.cwd()
        os.chdir(self.tmp_path)
        self.addCleanup(os.chdir, cwd)

        resolved = resolve_tracking_uri("sqlite:///mlruns/mlflow.db")

        self.assertEqual(
            resolved, f"sqlite:///{(self.tmp_path / 'mlruns' / 'mlflow.db').resolve()}"
        )

    def test_generate_artifact_location_is_keyed_on_the_experiment_name(self) -> None:
        """
        Input: an experiment name and the tracking URI of the store.
        Expected: the artifact root is ``<store>/<experiment_name>``.
        Check: the artifact location URI.
        """
        artifact_location = generate_artifact_location(EXPERIMENT_NAME, self.tracking_uri())

        self.assertEqual(
            artifact_location, (self.tmp_path / "mlruns" / EXPERIMENT_NAME).resolve().as_uri()
        )
