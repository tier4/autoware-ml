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

"""Tests for the MLflow experiment logger against a SQLite store under ``tmp_path``."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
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


def _tracking_uri(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"


def _logger(tmp_path: Path, tags: dict[str, str] | None = None) -> MlflowExperimentLogger:
    return MlflowExperimentLogger(
        tags=tags or {}, trainer_logger={"tracking_uri": _tracking_uri(tmp_path)}
    )


def _spec(**overrides) -> RunSpec:
    fields = {
        "experiment_name": EXPERIMENT_NAME,
        "run_name": RUN_NAME,
        "config_name": CONFIG_NAME,
        "stage": "train",
    }
    fields.update(overrides)
    return RunSpec(**fields)


def _status(experiment_logger: MlflowExperimentLogger, run_id: str) -> str:
    return MlflowClient(tracking_uri=experiment_logger.tracking_uri).get_run(run_id).info.status


class TestInit:
    def test_trainer_logger_arguments_reach_the_lightning_logger(self, tmp_path: Path) -> None:
        """
        Input: a logger config whose trainer_logger sets an MLFlowLogger argument next to the
            tracking URI.
        Expected: the Lightning logger of a run gets the argument and the resolved tracking URI.
        Check: the attributes of the built MLFlowLogger.
        """
        experiment_logger = MlflowExperimentLogger(
            tags={},
            trainer_logger={"tracking_uri": _tracking_uri(tmp_path), "prefix": "stage"},
        )
        run = experiment_logger.create_run(_spec())

        trainer_logger = experiment_logger.build_trainer_logger(run)

        assert trainer_logger._prefix == "stage"
        assert trainer_logger._tracking_uri == experiment_logger.tracking_uri
        assert trainer_logger.run_id == run.run_id

    @pytest.mark.parametrize("argument", ["experiment_name", "run_name", "run_id", "tags"])
    def test_arguments_set_for_every_run_are_rejected(self, tmp_path: Path, argument: str) -> None:
        with pytest.raises(ValueError, match=argument):
            MlflowExperimentLogger(
                tags={},
                trainer_logger={"tracking_uri": _tracking_uri(tmp_path), argument: "x"},
            )

    def test_trainer_logger_without_tracking_uri_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="tracking_uri"):
            MlflowExperimentLogger(tags={}, trainer_logger={})


class TestCreateRun:
    def test_run_lives_in_the_artifact_directory_of_its_experiment(self, tmp_path: Path) -> None:
        """
        Input: a train run without a Hydra directory, as the CLI creates it.
        Expected: the experiment root is ``<store>/<experiment_name>``, the run directory is the
            MLflow artifact directory of the run and the Hydra directory sits inside it.
        Check: the run context and the experiment read back from the store.
        """
        experiment_logger = _logger(tmp_path)

        run = experiment_logger.create_run(_spec())

        expected_root = tmp_path / "mlruns" / EXPERIMENT_NAME
        assert run.logger == "mlflow"
        assert run.artifact_dir == expected_root / run.run_id / "artifacts"
        assert run.artifact_dir.is_dir()
        assert run.hydra_dir == run.artifact_dir / "hydra"
        assert not run.reopened
        client = MlflowClient(tracking_uri=experiment_logger.tracking_uri)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        assert experiment is not None
        assert experiment.artifact_location == expected_root.resolve().as_uri()

    def test_run_records_its_name_tags_and_parent(self, tmp_path: Path) -> None:
        """
        Input: a deploy run with a Hydra directory, a parent run, extra tags and config tags.
        Expected: MLflow holds the run name, the default tags, the extra tags, the config tags
            and the parent tag that nests the run.
        Check: the tags of the run read back from the store.
        """
        experiment_logger = _logger(tmp_path, tags={"owner": "alice"})
        hydra_dir = tmp_path / "hydra_run"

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
        assert tags[MLFLOW_RUN_NAME] == RUN_NAME
        assert tags[MLFLOW_PARENT_RUN_ID] == "train-run"
        assert tags["stage"] == "deploy"
        assert tags["config_name"] == CONFIG_NAME
        assert tags["hydra_dir"] == str(hydra_dir)
        assert tags["artifact_dir"] == str(run.artifact_dir)
        assert tags["checkpoint_path"] == "/ckpt/best.ckpt"
        assert tags["owner"] == "alice"
        assert run.hydra_dir == hydra_dir
        assert run.tags["owner"] == "alice"

    def test_two_configs_with_the_same_experiment_share_one_experiment_and_root(
        self, tmp_path: Path
    ) -> None:
        """
        Two config files that set the same experiment_group_name and experiment_name are one
        experiment. Keying the artifact root on the config path used to make the second config
        fail with "already exists with artifact root".
        """
        experiment_logger = _logger(tmp_path)

        first = experiment_logger.create_run(_spec(config_name="calibration_status/a/variant_a"))
        second = experiment_logger.create_run(_spec(config_name="calibration_status/a/variant_b"))

        assert first.artifact_dir.parent.parent == second.artifact_dir.parent.parent
        assert first.tags["config_name"] != second.tags["config_name"]

    def test_experiment_with_another_artifact_root_is_rejected(self, tmp_path: Path) -> None:
        """
        Input: the experiment already exists in the store with an artifact root that is not
            keyed on its name.
        Expected: no run is created in the foreign layout.
        Check: a RuntimeError naming the experiment and the existing root is raised.
        """
        experiment_logger = _logger(tmp_path)
        client = MlflowClient(tracking_uri=experiment_logger.tracking_uri)
        legacy_root = (tmp_path / "mlruns" / "1").resolve()
        client.create_experiment(EXPERIMENT_NAME, artifact_location=legacy_root.as_uri())

        with pytest.raises(RuntimeError, match=str(legacy_root)):
            experiment_logger.create_run(_spec())


class TestLoadRun:
    def test_loaded_run_matches_the_created_run(self, tmp_path: Path) -> None:
        """
        Input: a run created by one logger and loaded by another on the same store, as the CLI
            and the entrypoint do.
        Expected: the same run id, name, directories and tags, without the MLflow system tags.
        Check: the fields of both run contexts.
        """
        created = _logger(tmp_path, tags={"owner": "alice"}).create_run(_spec())

        loaded = _logger(tmp_path).load_run(EXPERIMENT_NAME, created.run_id, reopened=False)

        assert loaded == created

    def test_run_of_another_experiment_is_rejected(self, tmp_path: Path) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())

        with pytest.raises(ValueError, match="belongs to experiment"):
            experiment_logger.load_run("other/experiment", run.run_id, reopened=False)

    def test_run_without_a_hydra_dir_tag_is_rejected(self, tmp_path: Path) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())
        MlflowClient(tracking_uri=experiment_logger.tracking_uri).delete_tag(
            run.run_id, "hydra_dir"
        )

        with pytest.raises(RuntimeError, match="hydra_dir"):
            experiment_logger.load_run(EXPERIMENT_NAME, run.run_id, reopened=False)

    def test_reopened_run_is_running_again(self, tmp_path: Path) -> None:
        """
        Input: a finished run reopened for a resumed training.
        Expected: the run is RUNNING again and marked as reopened.
        Check: the run status and the reopened flag.
        """
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())
        MlflowClient(tracking_uri=experiment_logger.tracking_uri).set_terminated(run.run_id)

        reopened = experiment_logger.reopen_run(EXPERIMENT_NAME, run.run_id)

        assert reopened.reopened
        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.RUNNING)


@patch("autoware_ml.loggers.mlflow_logger.SystemMetricsMonitor")
class TestSession:
    def test_successful_stage_logs_params_and_finishes_the_run(
        self, monitor_mock: MagicMock, tmp_path: Path
    ) -> None:
        """
        Input: a session around a stage that returns.
        Expected: the trainer logger is bound to the run, the config is logged as sanitized
            parameters, the system metrics are monitored and the run ends FINISHED.
        Check: the logger, the parameters, the monitor calls and the run status.
        """
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())

        with experiment_logger.session(run, {"trainer": {"max_epochs": 2}, "a&b": 1}) as logger:
            assert isinstance(logger, MLFlowLogger)
            assert logger.run_id == run.run_id

        params = (
            MlflowClient(tracking_uri=experiment_logger.tracking_uri)
            .get_run(run.run_id)
            .data.params
        )
        assert params == {"trainer/max_epochs": "2", "aandb": "1"}  # cspell:ignore aandb
        monitor_mock.return_value.start.assert_called_once_with()
        monitor_mock.return_value.finish.assert_called_once_with()
        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.FINISHED)

    def test_failed_stage_fails_the_run_and_raises(
        self, monitor_mock: MagicMock, tmp_path: Path
    ) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())

        with pytest.raises(RuntimeError, match="stage broke"):
            with experiment_logger.session(run, {}):
                raise RuntimeError("stage broke")

        monitor_mock.return_value.finish.assert_called_once_with()
        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.FAILED)

    def test_non_zero_rank_monitors_no_system_metrics(
        self, monitor_mock: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())
        monkeypatch.setattr(rank_zero_only, "rank", 1)

        with experiment_logger.monitor_system_metrics(run):
            pass

        monitor_mock.assert_not_called()


class TestHold:
    def test_command_raising_before_its_stage_fails_the_held_run(self, tmp_path: Path) -> None:
        """
        Input: a run held by a command that exits with an error before its stage starts.
        Expected: the run ends FAILED and the exit propagates.
        Check: the exit code and the run status.
        """
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())

        with pytest.raises(SystemExit) as exit_info:
            with experiment_logger.hold(run):
                raise SystemExit(1)

        assert exit_info.value.code == 1
        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.FAILED)

    def test_command_returning_leaves_the_held_run_to_its_stage(self, tmp_path: Path) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec())

        with experiment_logger.hold(run):
            pass

        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.RUNNING)


class TestRecord:
    def test_successful_stage_logs_the_config_with_dotted_keys_and_finishes_the_run(
        self, tmp_path: Path
    ) -> None:
        """
        Input: a record context around a stage without a trainer that returns, as deploy runs.
        Expected: the config is logged with sanitized dotted keys and lists as JSON, and the run
            ends FINISHED.
        Check: the parameters and the status read back from the store.
        """
        experiment_logger = _logger(tmp_path)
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
        assert params == {
            "name_mapping.vehicle.emergency ambulance and police": "car",
            "deploy.opset": "17",
            "deploy.input_names": '["points", "coors"]',
        }
        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.FINISHED)

    def test_failed_stage_fails_the_run_and_raises(self, tmp_path: Path) -> None:
        experiment_logger = _logger(tmp_path)
        run = experiment_logger.create_run(_spec(stage="deploy"))

        with pytest.raises(RuntimeError, match="export broke"):
            with experiment_logger.record(run, {}):
                raise RuntimeError("export broke")

        assert _status(experiment_logger, run.run_id) == RunStatus.to_string(RunStatus.FAILED)


class TestReopenedParams:
    def _logger_with_params(self, params: dict[str, str]) -> MagicMock:
        trainer_logger = MagicMock(spec=MLFlowLogger)
        trainer_logger.run_id = "run-1"
        trainer_logger.experiment.get_run.return_value.data.params = params
        return trainer_logger

    def test_fresh_run_logs_all_params(self, tmp_path: Path) -> None:
        trainer_logger = self._logger_with_params({})

        _logger(tmp_path).log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.log_hyperparams.assert_called_once_with({"trainer": {"max_epochs": 50}})

    def test_reopened_run_logs_only_new_keys_and_tags_drift(self, tmp_path: Path, caplog) -> None:
        trainer_logger = self._logger_with_params(
            {"callbacks/early_stopping/patience": "15", "trainer/max_epochs": "50"}
        )
        params = {
            "callbacks": {"early_stopping": {"patience": 40}},
            "trainer": {"max_epochs": 50},
            "seed": 42,
        }

        with caplog.at_level("WARNING"):
            _logger(tmp_path).log_hyperparameters(trainer_logger, params)

        trainer_logger.log_hyperparams.assert_called_once_with({"seed": 42})
        assert "callbacks/early_stopping/patience: 15 -> 40" in caplog.text
        trainer_logger.experiment.set_tag.assert_called_once_with(
            "run-1", "param_drift", "callbacks/early_stopping/patience: 15 -> 40"
        )

    def test_reopened_run_without_changes_logs_nothing(self, tmp_path: Path) -> None:
        trainer_logger = self._logger_with_params({"trainer/max_epochs": "50"})

        _logger(tmp_path).log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.log_hyperparams.assert_called_once_with({})
        trainer_logger.experiment.set_tag.assert_not_called()

    def test_non_zero_rank_skips_param_reconciliation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Off rank zero the MLflow experiment property returns a dummy whose
        # get_run() yields None; touching it would crash every DDP launch.
        monkeypatch.setattr(rank_zero_only, "rank", 1)
        trainer_logger = self._logger_with_params({"trainer/max_epochs": "50"})

        _logger(tmp_path).log_hyperparameters(trainer_logger, {"trainer": {"max_epochs": 50}})

        trainer_logger.experiment.get_run.assert_not_called()
        trainer_logger.log_hyperparams.assert_called_once_with({"trainer": {"max_epochs": 50}})


class TestParamKeys:
    def test_sanitize_mlflow_param_key_replaces_unsupported_label_characters(self) -> None:
        key = "name_mapping/vehicle.emergency (ambulance & police)"

        assert (
            sanitize_mlflow_param_key(key) == "name_mapping/vehicle.emergency ambulance and police"
        )

    def test_sanitize_mlflow_param_keys_sanitizes_nested_mapping_keys(self) -> None:
        params = {"name_mapping": {"vehicle.emergency (ambulance & police)": "car"}}

        assert sanitize_mlflow_param_keys(params) == {
            "name_mapping": {"vehicle.emergency ambulance and police": "car"}
        }

    def test_sanitize_mlflow_param_keys_rejects_key_collisions(self) -> None:
        with pytest.raises(ValueError, match="collision after sanitization"):
            sanitize_mlflow_param_keys({"a&b": 1, "aandb": 2})  # cspell:ignore aandb

    def test_sanitize_mlflow_param_key_rejects_remaining_invalid_characters(self) -> None:
        with pytest.raises(ValueError, match="original: bad@key"):
            sanitize_mlflow_param_key("bad@key")


class TestStoreLayout:
    def test_resolve_tracking_uri_expands_relative_sqlite_path_from_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        resolved = resolve_tracking_uri("sqlite:///mlruns/mlflow.db")

        assert resolved == f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').resolve()}"

    def test_generate_artifact_location_is_keyed_on_the_experiment_name(
        self, tmp_path: Path
    ) -> None:
        artifact_location = generate_artifact_location(EXPERIMENT_NAME, _tracking_uri(tmp_path))

        assert artifact_location == (tmp_path / "mlruns" / EXPERIMENT_NAME).resolve().as_uri()
