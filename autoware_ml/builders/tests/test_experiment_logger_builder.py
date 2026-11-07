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
stage creates, or loads when the CLI created it, on an MLflow store under ``tmp_path``."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf
import pytest

from autoware_ml.builders.experiment_logger_builder import (
    build_experiment_logger,
    build_run_context,
)
from autoware_ml.builders.tests.conftest import HydraRuntime
from autoware_ml.loggers.mlflow_logger import MlflowExperimentLogger
from autoware_ml.loggers.run import (
    AUTOWARE_ML_RUN_ID_ENV,
    AUTOWARE_ML_RUN_REOPENED_ENV,
    RunSpec,
)

CONFIG_NAME = "detection3d/tiny/tiny_b1_1e_corpus"
EXPERIMENT_GROUP_NAME = "centerpoint/t4_v2"
EXPERIMENT_NAME = "base"
EXPERIMENT_UID = "2026.10.15.12.00.00"
FULL_EXPERIMENT_NAME = f"{EXPERIMENT_GROUP_NAME}/{EXPERIMENT_NAME}"


def _run_cfg(tmp_path: Path) -> DictConfig:
    """The experiment bookkeeping and logger nodes of ``default_task.yaml``."""
    return OmegaConf.create(
        {
            "experiment_group_name": EXPERIMENT_GROUP_NAME,
            "experiment_name": EXPERIMENT_NAME,
            "experiment_uid": EXPERIMENT_UID,
            "logger": {
                "_target_": "autoware_ml.loggers.mlflow_logger.MlflowExperimentLogger",
                "trainer_logger": {
                    "tracking_uri": f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
                },
                "tags": {"owner": "alice"},
            },
        }
    )


def _experiment_logger(cfg: DictConfig) -> MlflowExperimentLogger:
    experiment_logger = build_experiment_logger(cfg)
    assert isinstance(experiment_logger, MlflowExperimentLogger)
    return experiment_logger


def test_logger_node_instantiates_the_experiment_logger(tmp_path: Path) -> None:
    experiment_logger = _experiment_logger(_run_cfg(tmp_path))

    assert experiment_logger.tags == {"owner": "alice"}


def test_config_without_logger_node_has_no_experiment_logger(tmp_path: Path) -> None:
    cfg = _run_cfg(tmp_path)
    del cfg["logger"]

    assert build_experiment_logger(cfg) is None


def test_run_is_named_from_the_config_keys_on_the_hydra_work_dir(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: a config with ``experiment_group_name``, ``experiment_name`` and ``experiment_uid``
        and a test stage without a pre-created run.
    Expected: the experiment is ``<experiment_group_name>/<experiment_name>``, the run is
        ``<stage>_<experiment_name>_<uid>`` and its Hydra directory is the running Hydra job's.
    Check: the fields of the created run.
    """
    cfg = _run_cfg(tmp_path)

    run = build_run_context(cfg, _experiment_logger(cfg), stage="test", config_name=CONFIG_NAME)

    assert run.experiment_name == FULL_EXPERIMENT_NAME
    assert run.run_name == f"test_base_{EXPERIMENT_UID}"
    assert run.hydra_dir == hydra_runtime.work_dir
    assert run.tags["stage"] == "test"
    assert not run.reopened


def test_builder_requires_the_experiment_keys(tmp_path: Path, hydra_runtime: HydraRuntime) -> None:
    """
    Input: a config without ``experiment_group_name``.
    Expected: the experiment cannot be named, so the builder fails before touching the store.
    Check: a ValueError naming the key is raised and no store is created.
    """
    cfg = _run_cfg(tmp_path)
    del cfg["experiment_group_name"]

    with pytest.raises(ValueError, match="experiment_group_name"):
        build_run_context(cfg, _experiment_logger(cfg), stage="train", config_name=CONFIG_NAME)
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_builder_requires_the_hydra_runtime(tmp_path: Path) -> None:
    cfg = _run_cfg(tmp_path)

    with pytest.raises(ValueError):
        build_run_context(cfg, _experiment_logger(cfg), stage="train", config_name=CONFIG_NAME)
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


@pytest.mark.parametrize("reopened", [False, True])
def test_pre_created_run_is_loaded_instead_of_creating_a_new_one(
    tmp_path: Path,
    hydra_runtime: HydraRuntime,
    monkeypatch: pytest.MonkeyPatch,
    reopened: bool,
) -> None:
    """
    Input: ``AUTOWARE_ML_RUN_ID`` naming a run prepared on the seeded Hydra directory and
        ``AUTOWARE_ML_RUN_REOPENED``, as the CLI hands them over.
    Expected: that run is loaded with the reopened flag of the handoff.
    Check: the run id, the run name and the reopened flag.
    """
    cfg = _run_cfg(tmp_path)
    experiment_logger = _experiment_logger(cfg)
    prepared = experiment_logger.create_run(
        RunSpec(
            experiment_name=FULL_EXPERIMENT_NAME,
            run_name="train_base_prepared",
            config_name=CONFIG_NAME,
            stage="train",
            hydra_dir=hydra_runtime.work_dir,
        )
    )
    monkeypatch.setenv(AUTOWARE_ML_RUN_ID_ENV, prepared.run_id)
    monkeypatch.setenv(AUTOWARE_ML_RUN_REOPENED_ENV, str(reopened).lower())

    run = build_run_context(cfg, experiment_logger, stage="train", config_name=CONFIG_NAME)

    assert run.run_id == prepared.run_id
    assert run.run_name == "train_base_prepared"
    assert run.reopened is reopened


def test_pre_created_run_requires_the_reopened_flag(
    tmp_path: Path, hydra_runtime: HydraRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _run_cfg(tmp_path)
    monkeypatch.setenv(AUTOWARE_ML_RUN_ID_ENV, "run-1")
    monkeypatch.delenv(AUTOWARE_ML_RUN_REOPENED_ENV, raising=False)

    with pytest.raises(ValueError, match=AUTOWARE_ML_RUN_REOPENED_ENV):
        build_run_context(cfg, _experiment_logger(cfg), stage="train", config_name=CONFIG_NAME)


def test_pre_created_run_on_another_hydra_dir_is_rejected(
    tmp_path: Path, hydra_runtime: HydraRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Input: ``AUTOWARE_ML_RUN_ID`` naming a run prepared on a different Hydra directory.
    Expected: the builder refuses to write the run from a directory it was not prepared for.
    Check: a RuntimeError mentioning the mismatch is raised.
    """
    cfg = _run_cfg(tmp_path)
    experiment_logger = _experiment_logger(cfg)
    prepared = experiment_logger.create_run(
        RunSpec(
            experiment_name=FULL_EXPERIMENT_NAME,
            run_name="train_base_other",
            config_name=CONFIG_NAME,
            stage="train",
        )
    )
    monkeypatch.setenv(AUTOWARE_ML_RUN_ID_ENV, prepared.run_id)
    monkeypatch.setenv(AUTOWARE_ML_RUN_REOPENED_ENV, "false")

    with pytest.raises(RuntimeError, match="does not match"):
        build_run_context(cfg, experiment_logger, stage="train", config_name=CONFIG_NAME)
