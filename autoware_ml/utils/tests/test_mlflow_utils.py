# Copyright 2025 TIER IV, Inc.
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

"""Tests for shared MLflow helpers."""

from datetime import datetime
from pathlib import Path

from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

from autoware_ml.loggers.run import generate_run_name
from autoware_ml.utils.mlflow_helpers import (
    configure_logger,
    generate_artifact_location,
    generate_hydra_run_dir,
    load_run_context,
    log_config_params,
    prepare_run_context,
    resolve_tracking_uri,
    sanitize_mlflow_param_key,
    sanitize_mlflow_param_keys,
)

SAMPLE_CONFIG_NAME = "calibration_status/calibration_status_classifier/resnet18_t4dataset"
SAMPLE_EXPERIMENT_GROUP_NAME = "calibration_status/T4Dataset-base-v1.0.0/t4dataset"
SAMPLE_EXPERIMENT_LEAF = "resnet18_t4dataset"
SAMPLE_EXPERIMENT_NAME = f"{SAMPLE_EXPERIMENT_GROUP_NAME}/{SAMPLE_EXPERIMENT_LEAF}"
SAMPLE_EXPERIMENT_UID = "2026.03.17.09.00.00"
SAMPLE_RUN_NAME = f"train_{SAMPLE_EXPERIMENT_LEAF}_{SAMPLE_EXPERIMENT_UID}"


def _prepare(tracking_uri: str, config_name: str = SAMPLE_CONFIG_NAME, stage: str = "train"):
    """Prepare a run the way the CLI and the builder do, with the shared naming functions."""
    return prepare_run_context(
        tracking_uri,
        config_name,
        hydra_dir=None,
        stage=stage,
        experiment_name=SAMPLE_EXPERIMENT_NAME,
        run_name=generate_run_name(stage, SAMPLE_EXPERIMENT_NAME, SAMPLE_EXPERIMENT_UID),
        started_at=datetime(2026, 3, 17, 9, 0, 0),
    )


class TestConfigureLogger:
    """Tests for the MLflow logger configuration node."""

    def test_configure_logger_merges_custom_tags(self) -> None:
        logger_cfg = OmegaConf.create(
            {"tracking_uri": "sqlite:///mlruns/mlflow.db", "tags": {"owner": "alice"}}
        )

        configure_logger(
            logger_cfg,
            experiment_name=SAMPLE_EXPERIMENT_NAME,
            run_name=SAMPLE_RUN_NAME,
            tags={"stage": "train"},
        )

        assert logger_cfg.experiment_name == SAMPLE_EXPERIMENT_NAME
        assert logger_cfg.run_name == SAMPLE_RUN_NAME
        assert logger_cfg.tags == {"stage": "train", "owner": "alice"}
        assert logger_cfg.tracking_uri.startswith("sqlite:///")


class TestMlflowParamKeys:
    """Tests for MLflow parameter key sanitization."""

    def test_sanitize_mlflow_param_key_replaces_unsupported_label_characters(self) -> None:
        key = "name_mapping/vehicle.emergency (ambulance & police)"

        sanitized_key = sanitize_mlflow_param_key(key)

        assert sanitized_key == "name_mapping/vehicle.emergency ambulance and police"

    def test_sanitize_mlflow_param_keys_sanitizes_nested_mapping_keys(self) -> None:
        params = {
            "name_mapping": {
                "vehicle.emergency (ambulance & police)": "car",
            },
        }

        sanitized_params = sanitize_mlflow_param_keys(params)

        assert sanitized_params == {
            "name_mapping": {
                "vehicle.emergency ambulance and police": "car",
            },
        }

    def test_sanitize_mlflow_param_keys_rejects_key_collisions(self) -> None:
        params = {"a&b": 1, "aandb": 2}  # cspell:ignore aandb

        try:
            sanitize_mlflow_param_keys(params)
        except ValueError as exc:
            assert "MLflow parameter key collision after sanitization" in str(exc)
        else:
            raise AssertionError("Expected ValueError for MLflow parameter key collision.")

    def test_sanitize_mlflow_param_key_rejects_remaining_invalid_characters(self) -> None:
        try:
            sanitize_mlflow_param_key("bad@key")
        except ValueError as exc:
            assert "Invalid MLflow parameter key after sanitization" in str(exc)
            assert "bad@key" in str(exc)
            assert "original: bad@key" in str(exc)
        else:
            raise AssertionError("Expected ValueError for invalid MLflow parameter key.")

    def test_log_config_params_logs_sanitized_keys(self, tmp_path: Path) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment_id = client.create_experiment("sanitize_keys")
        run_id = client.create_run(experiment_id=experiment_id).info.run_id

        log_config_params(
            client,
            run_id,
            {"name_mapping": {"vehicle.emergency (ambulance & police)": "car"}},
        )

        run = client.get_run(run_id)
        assert run.data.params["name_mapping.vehicle.emergency ambulance and police"] == "car"


class TestArtifactLayout:
    """Tests for semantic MLflow artifact layout helpers."""

    def test_resolve_tracking_uri_expands_relative_sqlite_path_from_cwd(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "workspace"
        work_dir.mkdir()
        monkeypatch.chdir(work_dir)
        resolved = resolve_tracking_uri("sqlite:///mlruns/mlflow.db")
        assert resolved == f"sqlite:///{(work_dir / 'mlruns' / 'mlflow.db').resolve()}"

    def test_generate_artifact_location_is_keyed_on_the_experiment_name(
        self, tmp_path: Path
    ) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        artifact_location = generate_artifact_location(SAMPLE_EXPERIMENT_NAME, tracking_uri)
        assert artifact_location == (
            (tmp_path / "mlruns" / SAMPLE_EXPERIMENT_NAME).resolve().as_uri()
        )

    def test_generate_hydra_run_dir_uses_run_id_when_available(self, tmp_path: Path) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        hydra_dir = generate_hydra_run_dir(
            SAMPLE_EXPERIMENT_NAME,
            tracking_uri=tracking_uri,
            run_id="abc123",
        )
        assert hydra_dir == (
            tmp_path / "mlruns" / SAMPLE_EXPERIMENT_NAME / "abc123" / "artifacts" / "hydra"
        )

    def test_generate_hydra_run_dir_without_a_run_is_dated_under_the_experiment(
        self, tmp_path: Path
    ) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        hydra_dir = generate_hydra_run_dir(
            SAMPLE_EXPERIMENT_NAME,
            tracking_uri=tracking_uri,
            started_at=datetime(2026, 3, 17, 9, 0, 0),
        )
        assert hydra_dir == (
            tmp_path
            / "mlruns"
            / SAMPLE_EXPERIMENT_NAME
            / "artifacts"
            / "_hydra"
            / "2026-03-17"
            / "09-00-00"
        )

    def test_prepare_run_context_keys_experiment_and_artifact_root_on_the_experiment_name(
        self, tmp_path: Path
    ) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        run_context = _prepare(tracking_uri)

        expected_root = tmp_path / "mlruns" / SAMPLE_EXPERIMENT_NAME
        assert run_context.experiment_name == SAMPLE_EXPERIMENT_NAME
        assert run_context.run_name == SAMPLE_RUN_NAME
        assert run_context.artifact_dir == expected_root / run_context.run_id / "artifacts"
        assert run_context.hydra_dir == expected_root / run_context.run_id / "artifacts" / "hydra"
        assert run_context.tags["artifact_dir"] == str(run_context.artifact_dir)
        assert run_context.tags["hydra_dir"] == str(run_context.hydra_dir)
        assert run_context.tags["config_name"] == SAMPLE_CONFIG_NAME

        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(SAMPLE_EXPERIMENT_NAME)
        assert experiment is not None
        assert experiment.artifact_location == expected_root.resolve().as_uri()
        loaded_context = load_run_context(tracking_uri, run_context.run_id)
        assert loaded_context.hydra_dir == run_context.hydra_dir

    def test_two_configs_with_the_same_experiment_share_one_experiment_and_root(
        self, tmp_path: Path
    ) -> None:
        """
        Two config files that set the same experiment_group_name and experiment_name are one
        experiment. Keying the artifact root on the config path used to make the second config
        fail with "already exists with artifact root".
        """
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"

        first = _prepare(tracking_uri, config_name="calibration_status/classifier/variant_a")
        second = _prepare(tracking_uri, config_name="calibration_status/classifier/variant_b")

        assert first.experiment_id == second.experiment_id
        assert first.artifact_dir.parent.parent == second.artifact_dir.parent.parent
        assert first.tags["config_name"] != second.tags["config_name"]

    def test_prepare_run_context_rejects_legacy_artifact_root(self, tmp_path: Path) -> None:
        tracking_uri = f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
        client = MlflowClient(tracking_uri=tracking_uri)
        legacy_root = (tmp_path / "mlruns" / "1").resolve()
        experiment_id = client.create_experiment(
            SAMPLE_EXPERIMENT_NAME,
            artifact_location=legacy_root.as_uri(),
        )
        legacy_run = client.create_run(experiment_id=experiment_id, run_name="legacy")
        legacy_artifact_dir = legacy_root / legacy_run.info.run_id / "artifacts"
        legacy_artifact_dir.mkdir(parents=True)
        (legacy_artifact_dir / "note.txt").write_text("legacy", encoding="utf-8")

        try:
            _prepare(tracking_uri)
        except RuntimeError as exc:
            assert SAMPLE_EXPERIMENT_NAME in str(exc)
            assert str(legacy_root) in str(exc)
        else:
            raise AssertionError("Expected RuntimeError for legacy experiment artifact root.")
