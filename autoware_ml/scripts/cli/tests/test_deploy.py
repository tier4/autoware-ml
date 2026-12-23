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

"""Tests for the deploy script: source lineage, the run records and the run status."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from mlflow.entities import Run, RunStatus
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
import pytest

from autoware_ml.builders.tests.conftest import (
    HYDRA_CONFIG_NAME,
    HydraRuntime,
    clear_hydra_runtime,
    seed_hydra_runtime,
)
from autoware_ml.deployment.deployment_export import DeploymentExportOutputs
from autoware_ml.deployment.evaluation.report import EvaluationBackend, EvaluationResult
from autoware_ml.loggers.mlflow_logger import MLFLOW_PARENT_RUN_ID
from autoware_ml.loggers.run import (
    CONFIG_ARTIFACTS_DIRNAME,
    RUN_METADATA_FILENAME,
    resolve_deploy_lineage,
    resolve_experiment_name,
)
from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.scripts.cli import deploy as deploy_script

CONFIG_NAME = "detection3d/tiny/tiny_b1_1e_corpus"


def _write_checkpoint_metadata(
    tmp_path: Path,
    name: str,
    *,
    run_id: str,
    experiment_name: str,
    config_name: str,
) -> Path:
    run_dir = tmp_path / name
    checkpoint_path = run_dir / "artifacts" / "checkpoints" / "best.ckpt"
    checkpoint_path.parent.mkdir(parents=True)
    (run_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_name": experiment_name,
                "config_name": config_name,
                "stage": "train",
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_path


def test_resolve_deploy_lineage_has_no_parent_for_a_multi_checkpoint_export(
    tmp_path: Path,
) -> None:
    detection3d_checkpoint = _write_checkpoint_metadata(
        tmp_path,
        "detection",
        run_id="det-run",
        experiment_name="ptv3/t4_v2/base/voxel012",
        config_name="detection3d/ptv3/voxel012",
    )
    segmentation3d_checkpoint = _write_checkpoint_metadata(
        tmp_path,
        "segmentation",
        run_id="seg-run",
        experiment_name="ptv3_seg3d/t4_v2/base/voxel012",
        config_name="segmentation3d/ptv3/voxel012",
    )

    parent_run_id, source_checkpoints = resolve_deploy_lineage(
        [detection3d_checkpoint, segmentation3d_checkpoint]
    )

    assert parent_run_id is None
    assert [source["run_id"] for source in source_checkpoints] == ["det-run", "seg-run"]
    assert [source["checkpoint_path"] for source in source_checkpoints] == [
        str(detection3d_checkpoint),
        str(segmentation3d_checkpoint),
    ]


def test_resolve_deploy_lineage_keeps_single_checkpoint_parent(tmp_path: Path) -> None:
    config_name = "detection3d/ptv3/voxel012"
    checkpoint = _write_checkpoint_metadata(
        tmp_path,
        "detection",
        run_id="det-run",
        experiment_name="ptv3/t4_v2/base/voxel012",
        config_name=config_name,
    )

    parent_run_id, source_checkpoints = resolve_deploy_lineage([checkpoint])

    assert parent_run_id == "det-run"
    assert source_checkpoints[0]["experiment_name"] == "ptv3/t4_v2/base/voxel012"


def _deploy_cfg(tmp_path: Path, logger_enabled: bool = True) -> DictConfig:
    """The nodes of a task config that ``run_deploy`` reads before building anything."""
    return OmegaConf.create(
        {
            "experiment_group_name": "centerpoint/t4_v2",
            "experiment_name": "base",
            "experiment_uid": "2026.10.15.12.00.00",
            "experiment_run_dir": str(tmp_path / "work" / "base"),
            "seed": 0,
            "deploy": {"onnx": {"modules": {"head": {}}}},
            "logger": (
                {
                    "_target_": "autoware_ml.loggers.mlflow_logger.MlflowExperimentLogger",
                    "trainer_logger": {
                        "tracking_uri": f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
                    },
                    "tags": {},
                }
                if logger_enabled
                else None
            ),
        }
    )


def _checkpoint(tmp_path: Path) -> Path:
    checkpoint_path = tmp_path / "source" / "artifacts" / "checkpoints" / "best.ckpt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("", encoding="utf-8")
    return checkpoint_path


def _only_run(cfg: DictConfig) -> Run:
    client = MlflowClient(tracking_uri=cfg.logger.trainer_logger.tracking_uri)
    experiment = client.get_experiment_by_name(resolve_experiment_name(cfg))
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    return runs[0]


def _built(module_names: tuple[str, ...] = ("head",)) -> tuple[MagicMock, MagicMock, dict]:
    """What ``_build`` returns, with the model exporting the named modules."""
    return MagicMock(), MagicMock(), {name: MagicMock() for name in module_names}


def test_run_deploy_records_the_config_overrides_metadata_and_params(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow enabled, one source checkpoint of the training run ``train-run`` and a
        stubbed export.
    Expected: the deploy run holds ``config/resolved.yaml``, ``config/overrides.txt`` with the
        Hydra task overrides and ``run_metadata.json`` with the deploy stage, the source run
        and the source checkpoints, the run nests under the training run and the config is
        logged as run parameters.
    Check: the files, their content, the lineage tags and the run parameters read back.
    """
    cfg = _deploy_cfg(tmp_path)
    checkpoint_path = _write_checkpoint_metadata(
        tmp_path,
        "source",
        run_id="train-run",
        experiment_name=resolve_experiment_name(cfg),
        config_name=CONFIG_NAME,
    )
    checkpoint_path.write_text("", encoding="utf-8")

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built()),
        patch.object(deploy_script, "_export"),
    ):
        deploy_script.run_deploy(cfg)

    mlflow_run = _only_run(cfg)
    artifact_dir = Path(mlflow_run.data.tags["artifact_dir"])
    config_dir = artifact_dir / CONFIG_ARTIFACTS_DIRNAME
    assert OmegaConf.load(config_dir / "resolved.yaml").experiment_name == "base"
    assert (config_dir / "overrides.txt").read_text(encoding="utf-8").splitlines() == list(
        hydra_runtime.overrides
    )
    metadata = json.loads((artifact_dir / RUN_METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["logger"] == "mlflow"
    assert metadata["stage"] == "deploy"
    assert metadata["run_id"] == mlflow_run.info.run_id
    assert metadata["config_name"] == HYDRA_CONFIG_NAME.removeprefix("tasks/")
    assert metadata["source_run_id"] == "train-run"
    assert metadata["checkpoint_path"] == str(checkpoint_path)
    assert metadata["source_checkpoints"][0]["checkpoint_path"] == str(checkpoint_path)
    assert metadata["source_checkpoints"][0]["run_id"] == "train-run"
    assert mlflow_run.data.tags[MLFLOW_PARENT_RUN_ID] == "train-run"
    assert mlflow_run.data.tags["source_run_id"] == "train-run"
    assert mlflow_run.data.params["experiment_name"] == "base"


def test_run_deploy_refuses_configured_tensor_names_before_the_run_exists(
    tmp_path: Path,
) -> None:
    """
    Input: MLflow enabled and a deploy config whose module entry names the outputs.
    Expected: the deploy fails naming the entry before the checkpoints are resolved, the
        deploy run is created or the model is built.
    Check: the raised error, that nothing after the config checks ran, and the absence of the
        SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.onnx.modules.head = {"output_names": ["feat"]}

    with (
        patch.object(deploy_script, "build_weight_checkpoint_paths") as checkpoint_paths_mock,
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match="deploy.onnx.modules.head.output_names"),
    ):
        deploy_script.run_deploy(cfg)

    checkpoint_paths_mock.assert_not_called()
    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_run_deploy_refuses_a_module_without_an_entry_before_the_run_exists(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow enabled, a model exporting ``head`` and a config whose ``modules`` has an
        entry of ``misspelled_head`` only.
    Expected: the deploy fails naming the missing entry after the model is built but before
        the MLflow run is created, so no FAILED run is left behind.
    Check: the raised error, the export not running and the absence of the SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.onnx.modules = {"misspelled_head": {}}
    checkpoint_path = _checkpoint(tmp_path)

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built(("head",))),
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match=r"\['head'\].*entries are \['misspelled_head'\]"),
    ):
        deploy_script.run_deploy(cfg)

    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_run_deploy_checks_the_plugin_libraries_of_an_enabled_build_before_the_run_exists(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """Test that the listed plugin libraries are checked before anything runs, if TensorRT builds.

    Input: MLflow enabled and a ``deploy.tensorrt`` listing a library that was never built,
        enabled, then disabled.
    Expected: enabled, FileNotFoundError naming the library before the checkpoints are
        resolved or the MLflow run is created; disabled, the deploy goes on to the checkpoints.
    Check: the raised errors, the checkpoint lookup and the absence of the SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": True, "plugin_libraries": [str(tmp_path / "missing.so")]}

    with (
        patch.object(deploy_script, "build_weight_checkpoint_paths") as checkpoint_paths_mock,
        pytest.raises(FileNotFoundError, match="plugin library not found: .*missing.so"),
    ):
        deploy_script.run_deploy(cfg)
    checkpoint_paths_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()

    cfg.deploy.tensorrt.enabled = False
    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            side_effect=RuntimeError("checkpoints resolved"),
        ),
        pytest.raises(RuntimeError, match="checkpoints resolved"),
    ):
        deploy_script.run_deploy(cfg)


def test_run_deploy_marks_the_run_failed_when_the_export_raises(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow enabled and an export that raises after the deploy run was created.
    Expected: the records are already written, the error propagates and the run is FAILED
        rather than left RUNNING.
    Check: the raised error, the run status and the metadata file.
    """
    cfg = _deploy_cfg(tmp_path)
    checkpoint_path = _checkpoint(tmp_path)

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built()),
        patch.object(deploy_script, "_export", side_effect=RuntimeError("onnx export broke")),
        pytest.raises(RuntimeError, match="onnx export broke"),
    ):
        deploy_script.run_deploy(cfg)

    mlflow_run = _only_run(cfg)
    assert mlflow_run.info.status == RunStatus.to_string(RunStatus.FAILED)
    assert (Path(mlflow_run.data.tags["artifact_dir"]) / RUN_METADATA_FILENAME).is_file()


class TestRunDeployHoldsItsRun(unittest.TestCase):
    """A deploy run started without the CLI is closed as failed from its creation on."""

    def setUp(self) -> None:
        """Create the temporary directory and seed the Hydra runtime of the deploy."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        seed_hydra_runtime(self.tmp_path)
        self.addCleanup(clear_hydra_runtime)

    def test_config_that_does_not_resolve_fails_the_run(self) -> None:
        """
        Input: a deploy run directly from the entrypoint, with a config node that interpolates
            an unset environment variable and that the model build does not read.
        Expected: the run is created, the config fails to resolve and the run ends FAILED
            instead of staying RUNNING.
        Check: the raised error and the status of the only run.
        """
        cfg = _deploy_cfg(self.tmp_path)
        cfg.unused = "${oc.env:AUTOWARE_ML_TEST_UNSET_VARIABLE}"
        checkpoint_path = _checkpoint(self.tmp_path)

        with (
            patch.dict(os.environ),
            patch.object(
                deploy_script,
                "build_weight_checkpoint_paths",
                return_value=([checkpoint_path], checkpoint_path),
            ),
            patch.object(deploy_script, "_build", return_value=_built()),
            patch.object(deploy_script, "_export") as export_mock,
        ):
            os.environ.pop("AUTOWARE_ML_TEST_UNSET_VARIABLE", None)
            with self.assertRaisesRegex(Exception, "AUTOWARE_ML_TEST_UNSET_VARIABLE"):
                deploy_script.run_deploy(cfg)

        export_mock.assert_not_called()
        self.assertEqual(_only_run(cfg).info.status, RunStatus.to_string(RunStatus.FAILED))


def test_run_deploy_marks_the_run_finished_and_exports_into_the_run(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow enabled and an export that succeeds.
    Expected: the export receives the deploy run, whose ``exports`` directory lies in the run
        directory, and the run ends FINISHED.
    Check: the export call and the run status.
    """
    cfg = _deploy_cfg(tmp_path)
    checkpoint_path = _checkpoint(tmp_path)

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built()),
        patch.object(deploy_script, "_export") as export_mock,
    ):
        deploy_script.run_deploy(cfg)

    run = export_mock.call_args.kwargs["run"]
    assert run.exports_dir == run.artifact_dir / "exports"
    assert _only_run(cfg).info.status == RunStatus.to_string(RunStatus.FINISHED)


def test_run_deploy_without_logger_exports_into_the_experiment_run_dir(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: no experiment logger, with the model build and the export stubbed.
    Expected: no store is touched and the export writes the built model to the config's
        ``experiment_run_dir`` without a tracker or run id.
    Check: the ``deploy`` call and the absence of the SQLite file.
    """
    cfg = _deploy_cfg(tmp_path, logger_enabled=False)
    checkpoint_path = _checkpoint(tmp_path)

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built()) as build_mock,
        patch.object(deploy_script, "deploy") as deploy_mock,
    ):
        deploy_script.run_deploy(cfg)

    _, model, export_specs = build_mock.return_value
    kwargs = deploy_mock.call_args.kwargs
    assert kwargs["output_dir"] == Path(cfg.experiment_run_dir)
    assert kwargs["model"] is model
    assert kwargs["export_specs"] is export_specs
    assert kwargs["tracker"] is None
    assert kwargs["run_id"] is None
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def _evaluation_results(num_class_metrics: int) -> list[EvaluationResult]:
    """Build the results of an evaluation: the mAP and per-class values of the two backends.

    Args:
        num_class_metrics: How many per-class values each backend reports besides the mAP.

    Returns:
        The result of the graphs in PyTorch, mAP 0.5, then the TensorRT result, mAP 0.25.
    """
    results = []
    for backend, value in (
        (EvaluationBackend.DEPLOYED_TORCH, 0.5),
        (EvaluationBackend.TENSORRT, 0.25),
    ):
        metrics = MetricReport()
        headline = MetricKey(name="mAP", prefix="det3d")
        metrics.add(headline, value)
        for index in range(num_class_metrics):
            metrics.add(MetricKey(name=f"mAP_class{index}", prefix="det3d"), value)
        results.append(
            EvaluationResult(
                backend=backend,
                split=EvalStage.TEST,
                num_samples=4,
                metrics=metrics,
                headline_keys=(headline,),
            )
        )
    return results


class TestDeployEvaluation(unittest.TestCase):
    """The deploy command evaluates the export as its last step, when enabled."""

    def setUp(self) -> None:
        """Create the temporary directory and seed the Hydra runtime of the deploy."""
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        seed_hydra_runtime(self.tmp_path)
        self.addCleanup(clear_hydra_runtime)
        self.cfg = _deploy_cfg(self.tmp_path)
        self.cfg.deploy.tensorrt = {"enabled": True}
        self.cfg.deploy.evaluation = {"enabled": True}
        self.checkpoint_path = _checkpoint(self.tmp_path)
        self.built = _built()
        self.engine = self.tmp_path / "head.engine"
        self.engine.touch()

    def _run_deploy(self, evaluation: list[EvaluationResult] | Exception) -> MagicMock:
        """Run the deploy of a built model whose export wrote one engine.

        Args:
            evaluation: The results of the evaluation, or the error it raises.

        Returns:
            The mock that stood for ``evaluate_export()``.
        """
        with (
            patch.object(
                deploy_script,
                "build_weight_checkpoint_paths",
                return_value=([self.checkpoint_path], self.checkpoint_path),
            ),
            patch.object(deploy_script, "_build", return_value=self.built),
            patch.object(deploy_script, "check_export_can_be_evaluated"),
            patch.object(deploy_script, "DeploymentExport") as exporter_mock,
            patch.object(deploy_script, "evaluate_export", side_effect=[evaluation]) as mock,
        ):
            exporter_mock.return_value.export.return_value = DeploymentExportOutputs(
                onnx_exported_paths=[], tensorrt_exported_paths=[self.engine]
            )
            deploy_script.run_deploy(self.cfg)
        return mock

    def test_evaluation_without_engines_is_refused_before_the_run_exists(self) -> None:
        """Test that the evaluation enabled without the TensorRT export stops the deploy early.

        Input: MLflow enabled, ``deploy.evaluation.enabled`` with ``deploy.tensorrt`` disabled.
        Expected: the deploy fails before the checkpoints are resolved, the model is built or
            the MLflow run is created.
        Check: the raised error, that nothing after the config checks ran, and the absence of
            the SQLite store.
        """
        self.cfg.deploy.tensorrt = {"enabled": False}
        with (
            patch.object(deploy_script, "build_weight_checkpoint_paths") as checkpoint_paths_mock,
            patch.object(deploy_script, "_export") as export_mock,
            self.assertRaisesRegex(ValueError, "deploy.evaluation.*deploy.tensorrt is disabled"),
        ):
            deploy_script.run_deploy(self.cfg)

        checkpoint_paths_mock.assert_not_called()
        export_mock.assert_not_called()
        self.assertFalse((self.tmp_path / "mlruns" / "mlflow.db").exists())

    def test_a_model_without_graphs_is_refused_before_the_run_exists(self) -> None:
        """Test that the evaluation of a model without deployment graphs stops the deploy early.

        Input: MLflow enabled, the evaluation enabled and a built model whose
            ``deployment_declaration()`` returns ``None``.
        Expected: the deploy fails after the model is built, before it creates its MLflow run
            and exports.
        Check: the raised error, the export not running and the absence of the SQLite store.
        """
        self.built[1].deployment_declaration.return_value = None
        with (
            patch.object(
                deploy_script,
                "build_weight_checkpoint_paths",
                return_value=([self.checkpoint_path], self.checkpoint_path),
            ),
            patch.object(deploy_script, "_build", return_value=self.built),
            patch.object(deploy_script, "_export") as export_mock,
            self.assertRaisesRegex(ValueError, "deploy.evaluation needs the deployment graphs"),
        ):
            deploy_script.run_deploy(self.cfg)

        export_mock.assert_not_called()
        self.assertFalse((self.tmp_path / "mlruns" / "mlflow.db").exists())

    def test_the_export_is_evaluated_only_when_enabled(self) -> None:
        """Test that the deploy evaluates the artifacts it exported, when enabled only.

        Input: no experiment logger, a configured plugin library, and the evaluation enabled
            and then disabled.
        Expected: the enabled deploy evaluates the output directory with the model, the data
            module and the plugin library; the disabled one evaluates nothing.
        Check: the arguments of the evaluation, and that the second deploy did not call it.
        """
        plugin_library = self.tmp_path / "plugins.so"
        plugin_library.touch()
        self.cfg.logger = None
        self.cfg.deploy.tensorrt.plugin_libraries = [str(plugin_library)]
        datamodule, model, _ = self.built

        evaluate_mock = self._run_deploy(_evaluation_results(num_class_metrics=0))
        evaluate_mock.assert_called_once_with(
            deploy_script.EvaluationConfig(enabled=True),
            model,
            datamodule,
            Path(self.cfg.experiment_run_dir),
            (str(plugin_library),),
        )

        self.cfg.deploy.evaluation.enabled = False
        evaluate_mock = self._run_deploy(_evaluation_results(num_class_metrics=0))
        evaluate_mock.assert_not_called()

    def test_the_evaluation_is_logged_to_the_deploy_run(self) -> None:
        """Test that every metric of the evaluation lands in the deploy run.

        Input: MLflow enabled, and an evaluation that gives the results of the two backends
            with 1201 metrics each, more than one MLflow request takes.
        Expected: the engines of the run's ``exports`` directory are evaluated with the model
            and the data module; the run holds every metric under ``test/<backend>/`` and ends
            FINISHED.
        Check: the arguments of the evaluation, the number of metrics of the run read back from
            the store, four of them, and the run status.
        """
        evaluate_mock = self._run_deploy(_evaluation_results(num_class_metrics=1200))

        run = _only_run(self.cfg)
        exports_dir = Path(run.data.tags["artifact_dir"]) / "exports"
        datamodule, model, _ = self.built
        evaluate_mock.assert_called_once_with(
            deploy_script.EvaluationConfig(enabled=True), model, datamodule, exports_dir, ()
        )
        self.assertEqual(len(run.data.metrics), 2 * 1201)
        expected = {
            "test/deployed_torch/det3d/mAP": 0.5,
            "test/tensorrt/det3d/mAP": 0.25,
            "test/deployed_torch/det3d/mAP_class1199": 0.5,
            "test/tensorrt/det3d/mAP_class0": 0.25,
        }
        self.assertEqual({name: run.data.metrics[name] for name in expected}, expected)
        self.assertEqual(run.info.status, RunStatus.to_string(RunStatus.FINISHED))

    def test_a_failed_evaluation_fails_the_run_after_the_export_is_logged(self) -> None:
        """Test that an evaluation that raises does not hide what was exported.

        Input: MLflow enabled, an export that wrote one engine and an evaluation that raises.
        Expected: the error propagates, the path of the engine is logged and the run ends
            FAILED.
        Check: the raised error, the log and the run status.
        """
        with (
            self.assertLogs(deploy_script.logger, level="INFO") as logs,
            self.assertRaisesRegex(ValueError, "scored no sample"),
        ):
            self._run_deploy(ValueError("The evaluation scored no sample."))

        self.assertIn(f"TensorRT engine: {self.engine}", [r.getMessage() for r in logs.records])
        status = _only_run(self.cfg).info.status
        self.assertEqual(status, RunStatus.to_string(RunStatus.FAILED))


def test_module_entrypoint_runs_hydra_main() -> None:
    """
    Input: ``python -m autoware_ml.scripts.cli.deploy --help``.
    Expected: the module guard calls the Hydra entrypoint, which prints its help instead of
        doing nothing.
    Check: the exit code and the Hydra help banner.
    """
    result = subprocess.run(
        [sys.executable, "-m", "autoware_ml.scripts.cli.deploy", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Powered by Hydra" in result.stdout
