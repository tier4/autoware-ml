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
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
import pytest

from autoware_ml.builders.tests.conftest import HydraRuntime
from autoware_ml.deployment.deployment_export import DeploymentExportOutputs
from autoware_ml.deployment.evaluation.latency import LatencyStats
from autoware_ml.deployment.evaluation.report import EvaluationResult
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.scripts.cli import deploy as deploy_script
from autoware_ml.utils.mlflow_helpers import (
    CONFIG_ARTIFACTS_DIRNAME,
    RUN_METADATA_FILENAME,
    generate_run_name,
    prepare_run_context,
    resolve_deploy_lineage,
    resolve_experiment_name,
)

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
    store_dir = tmp_path / "mlruns"
    store_dir.mkdir(exist_ok=True)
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
                    "_target_": "lightning.pytorch.loggers.MLFlowLogger",
                    "tracking_uri": f"sqlite:///{store_dir / 'mlflow.db'}",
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


def _run_status(cfg: DictConfig, run_id: str) -> str:
    return MlflowClient(tracking_uri=cfg.logger.tracking_uri).get_run(run_id).info.status


def _only_run_id(cfg: DictConfig) -> str:
    client = MlflowClient(tracking_uri=cfg.logger.tracking_uri)
    experiment = client.get_experiment_by_name(resolve_experiment_name(cfg))
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    return runs[0].info.run_id


def _built(module_names: tuple[str, ...] = ("head",)) -> tuple[MagicMock, MagicMock, dict]:
    """What ``_build`` returns, with the model exporting the named modules."""
    return MagicMock(), MagicMock(), {name: MagicMock() for name in module_names}


def test_record_deploy_run_writes_config_overrides_metadata_and_params(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: a deploy run prepared in a SQLite store under the seeded Hydra runtime, with one
        source checkpoint.
    Expected: the run's artifacts hold ``config/resolved.yaml``, ``config/overrides.txt`` with
        the Hydra task overrides and ``run_metadata.json`` with the deploy stage and the source
        checkpoints, and the config is logged as run parameters.
    Check: the files, their content and the run parameters read back.
    """
    cfg = _deploy_cfg(tmp_path)
    experiment_name = resolve_experiment_name(cfg)
    run_context = prepare_run_context(
        cfg.logger.tracking_uri,
        config_name=CONFIG_NAME,
        hydra_dir=hydra_runtime.work_dir,
        stage="deploy",
        experiment_name=experiment_name,
        run_name=generate_run_name("deploy", experiment_name, cfg.experiment_uid),
    )
    checkpoint_path = _checkpoint(tmp_path)
    source_checkpoints = [{"checkpoint_path": str(checkpoint_path), "run_id": "train-run"}]

    deploy_script.record_deploy_run(
        cfg,
        run_context,
        CONFIG_NAME,
        parent_run_id="train-run",
        checkpoint_path=checkpoint_path,
        source_checkpoints=source_checkpoints,
    )

    config_dir = run_context.artifact_dir / CONFIG_ARTIFACTS_DIRNAME
    assert OmegaConf.load(config_dir / "resolved.yaml").experiment_name == "base"
    assert (config_dir / "overrides.txt").read_text(encoding="utf-8").splitlines() == list(
        hydra_runtime.overrides
    )
    metadata = json.loads(
        (run_context.artifact_dir / RUN_METADATA_FILENAME).read_text(encoding="utf-8")
    )
    assert metadata["stage"] == "deploy"
    assert metadata["run_id"] == run_context.run_id
    assert metadata["config_name"] == CONFIG_NAME
    assert metadata["source_run_id"] == "train-run"
    assert metadata["checkpoint_path"] == str(checkpoint_path)
    assert metadata["source_checkpoints"] == source_checkpoints
    run = MlflowClient(tracking_uri=cfg.logger.tracking_uri).get_run(run_context.run_id)
    assert run.data.params["experiment_name"] == "base"


def test_run_deploy_refuses_configured_tensor_names_before_the_run_exists(
    tmp_path: Path,
) -> None:
    """
    Input: MLflow enabled and a deploy config whose module entry names the outputs.
    Expected: the deploy fails naming the entry before the checkpoints are resolved, the
        MLflow run is created or the model is built.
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

    run_id = _only_run_id(cfg)
    assert _run_status(cfg, run_id) == RunStatus.to_string(RunStatus.FAILED)
    artifact_dir = Path(
        MlflowClient(tracking_uri=cfg.logger.tracking_uri).get_run(run_id).data.tags["artifact_dir"]
    )
    assert (artifact_dir / RUN_METADATA_FILENAME).is_file()


def test_run_deploy_marks_the_run_finished_and_exports_into_the_run(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow enabled and an export that succeeds.
    Expected: the export receives the deploy run, whose ``exports`` directory lies in the run's
        artifacts, and the run ends FINISHED.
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

    run_context = export_mock.call_args.kwargs["run_context"]
    assert run_context is not None
    assert run_context.exports_dir == run_context.artifact_dir / "exports"
    assert _run_status(cfg, run_context.run_id) == RunStatus.to_string(RunStatus.FINISHED)


def test_run_deploy_without_logger_exports_into_the_experiment_run_dir(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """
    Input: MLflow disabled, with the model build and the export stubbed.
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


def test_run_deploy_refuses_verification_without_engines_before_the_run_exists(
    tmp_path: Path,
) -> None:
    """Test that the verification enabled without the TensorRT stage stops the deploy early.

    Input: MLflow enabled, ``deploy.verification.enabled`` with ``deploy.tensorrt`` disabled.
    Expected: the deploy fails before the checkpoints are resolved, the model is built or
        the MLflow run is created.
    Check: the raised error, that nothing after the config checks ran, and the absence of the
        SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": False}
    cfg.deploy.verification = {"enabled": True}

    with (
        patch.object(deploy_script, "build_weight_checkpoint_paths") as checkpoint_paths_mock,
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match="deploy.tensorrt is disabled"),
    ):
        deploy_script.run_deploy(cfg)

    checkpoint_paths_mock.assert_not_called()
    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_run_deploy_refuses_verifying_a_model_without_graphs_before_the_run_exists(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """Test that the verification of a model without deployment graphs stops the deploy early.

    Input: MLflow enabled, the verification enabled and a built model whose
        ``deployment_declaration()`` returns ``None``.
    Expected: the deploy fails after the model is built but before the MLflow run is
        created, so no FAILED run is left behind.
    Check: the raised error, the export not running and the absence of the SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": True}
    cfg.deploy.verification = {"enabled": True}
    checkpoint_path = _checkpoint(tmp_path)
    built = _built()
    built[1].deployment_declaration.return_value = None

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=built),
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match="deploy.verification needs the deployment graphs"),
    ):
        deploy_script.run_deploy(cfg)

    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_deploy_verifies_the_export_only_when_enabled(tmp_path: Path) -> None:
    """Test that the verification runs after the export, and only when enabled.

    Input: ``deploy()`` with the export stubbed, once with the verification enabled and
        once disabled.
    Expected: the enabled deploy verifies the output directory with the model, the data
        module and the configured plugin libraries after the export; the disabled one does
        not verify.
    Check: the order of the two calls and the arguments of the verification.
    """
    datamodule, model, export_specs = _built()
    enabled = deploy_script.VerificationConfig(enabled=True, tolerance=0.5)
    plugin_library = tmp_path / "plugins.so"
    plugin_library.touch()
    calls: list[str] = []

    def export() -> DeploymentExportOutputs:
        calls.append("export")
        return DeploymentExportOutputs(onnx_exported_paths=[], tensorrt_exported_paths=[])

    for verification_cfg in (enabled, deploy_script.VerificationConfig()):
        with (
            patch.object(deploy_script, "DeploymentExport") as exporter_mock,
            patch.object(deploy_script, "verify_export") as verify_mock,
        ):
            exporter_mock.return_value.export.side_effect = export
            verify_mock.side_effect = lambda *args: calls.append("verify")
            deploy_script.deploy(
                deploy_cfg=OmegaConf.create(
                    {"tensorrt": {"plugin_libraries": [str(plugin_library)]}}
                ),
                output_dir=tmp_path,
                model=model,
                export_specs=export_specs,
                datamodule=datamodule,
                verification_cfg=verification_cfg,
                evaluation_cfg=deploy_script.EvaluationConfig(),
                config_name=CONFIG_NAME,
                release=None,
            )
        if verification_cfg.enabled:
            verify_mock.assert_called_once_with(
                enabled, model, datamodule, tmp_path, (str(plugin_library),)
            )

    assert calls == ["export", "verify", "export"]


def _evaluation_results(num_class_metrics: int = 0) -> list[EvaluationResult]:
    """The results of an evaluation: the mAP, per-class values and one latency sample per backend."""
    results = []
    for backend, value, latency_ms in (("pytorch", 0.5, 8.0), ("tensorrt", 0.25, 2.0)):
        metrics = MetricReport()
        headline = MetricKey(name="mAP", prefix="det3d")
        metrics.add(headline, value)
        for index in range(num_class_metrics):
            metrics.add(MetricKey(name=f"mAP_class{index}", prefix="det3d"), value)
        results.append(
            EvaluationResult(
                backend=backend,
                split="test",
                num_samples=4,
                metrics=metrics,
                latency=LatencyStats.from_samples([latency_ms]),
                headline_keys=(headline,),
            )
        )
    return results


def test_run_deploy_refuses_evaluation_without_engines_before_the_run_exists(
    tmp_path: Path,
) -> None:
    """Test that the evaluation enabled without the TensorRT export stops the deploy early.

    Input: MLflow enabled, ``deploy.evaluation.enabled`` with ``deploy.tensorrt`` disabled.
    Expected: the deploy fails before the checkpoints are resolved, the model is built or
        the MLflow run is created.
    Check: the raised error, that nothing after the config checks ran, and the absence of the
        SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": False}
    cfg.deploy.evaluation = {"enabled": True}

    with (
        patch.object(deploy_script, "build_weight_checkpoint_paths") as checkpoint_paths_mock,
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match="deploy.evaluation.*deploy.tensorrt is disabled"),
    ):
        deploy_script.run_deploy(cfg)

    checkpoint_paths_mock.assert_not_called()
    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_run_deploy_refuses_evaluating_a_model_without_graphs_before_the_run_exists(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """Test that the evaluation of a model without deployment graphs stops the deploy early.

    Input: MLflow enabled, the evaluation enabled and a built model whose
        ``deployment_declaration()`` returns ``None``.
    Expected: the deploy fails after the model is built but before the MLflow run is
        created, so no FAILED run is left behind.
    Check: the raised error, the export not running and the absence of the SQLite store.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": True}
    cfg.deploy.evaluation = {"enabled": True}
    checkpoint_path = _checkpoint(tmp_path)
    built = _built()
    built[1].deployment_declaration.return_value = None

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=built),
        patch.object(deploy_script, "_export") as export_mock,
        pytest.raises(ValueError, match="deploy.evaluation needs the deployment graphs"),
    ):
        deploy_script.run_deploy(cfg)

    export_mock.assert_not_called()
    assert not (tmp_path / "mlruns" / "mlflow.db").exists()


def test_deploy_evaluates_the_export_after_the_verification_only_when_enabled(
    tmp_path: Path,
) -> None:
    """Test that the evaluation runs last, only when enabled, and its results are returned.

    Input: ``deploy()`` with the export, the verification and the evaluation stubbed, once
        with the evaluation enabled and once disabled; the verification is enabled in both.
    Expected: the enabled deploy evaluates the output directory with the model, the data
        module and the configured plugin libraries after the verification and returns the
        results; the disabled one returns none.
    Check: the order of the calls, the arguments of the evaluation and the returned lists.
    """
    datamodule, model, export_specs = _built()
    enabled = deploy_script.EvaluationConfig(enabled=True, num_samples=4)
    plugin_library = tmp_path / "plugins.so"
    plugin_library.touch()
    results = _evaluation_results()
    calls: list[str] = []
    returned = []

    def export() -> DeploymentExportOutputs:
        calls.append("export")
        return DeploymentExportOutputs(onnx_exported_paths=[], tensorrt_exported_paths=[])

    def evaluate(*args: object) -> list[EvaluationResult]:
        calls.append("evaluate")
        return results

    for evaluation_cfg in (enabled, deploy_script.EvaluationConfig()):
        with (
            patch.object(deploy_script, "DeploymentExport") as exporter_mock,
            patch.object(deploy_script, "verify_export") as verify_mock,
            patch.object(deploy_script, "evaluate_export", side_effect=evaluate) as evaluate_mock,
        ):
            exporter_mock.return_value.export.side_effect = export
            verify_mock.side_effect = lambda *args: calls.append("verify")
            returned.append(
                deploy_script.deploy(
                    deploy_cfg=OmegaConf.create(
                        {"tensorrt": {"plugin_libraries": [str(plugin_library)]}}
                    ),
                    output_dir=tmp_path,
                    model=model,
                    export_specs=export_specs,
                    datamodule=datamodule,
                    verification_cfg=deploy_script.VerificationConfig(enabled=True),
                    evaluation_cfg=evaluation_cfg,
                    config_name=CONFIG_NAME,
                    release=None,
                )
            )
        if evaluation_cfg.enabled:
            evaluate_mock.assert_called_once_with(
                enabled, model, datamodule, tmp_path, (str(plugin_library),)
            )

    assert calls == ["export", "verify", "evaluate", "export", "verify"]
    assert returned == [results, []]


def test_run_deploy_logs_the_evaluation_to_the_deploy_run(
    tmp_path: Path, hydra_runtime: HydraRuntime
) -> None:
    """Test that the metrics and the mean latencies of the evaluation land in the deploy run.

    Input: MLflow enabled, the evaluation enabled, and a deploy that returns the results of
        the two backends with 1201 metrics each, more than one MLflow batch takes.
    Expected: the run holds every metric under ``test/<backend>/`` and the mean latency
        under ``latency/<backend>/``, and ends FINISHED.
    Check: the number of metrics of the run read back from the store, six of them, and the
        run status.
    """
    cfg = _deploy_cfg(tmp_path)
    cfg.deploy.tensorrt = {"enabled": True}
    cfg.deploy.evaluation = {"enabled": True}
    checkpoint_path = _checkpoint(tmp_path)

    with (
        patch.object(
            deploy_script,
            "build_weight_checkpoint_paths",
            return_value=([checkpoint_path], checkpoint_path),
        ),
        patch.object(deploy_script, "_build", return_value=_built()),
        patch.object(deploy_script, "check_export_can_be_evaluated") as check_mock,
        patch.object(deploy_script, "deploy", return_value=_evaluation_results(1200)),
    ):
        deploy_script.run_deploy(cfg)

    check_mock.assert_called_once()
    run_id = _only_run_id(cfg)
    metrics = MlflowClient(tracking_uri=cfg.logger.tracking_uri).get_run(run_id).data.metrics
    assert len(metrics) == 2 * (1201 + 1)
    expected = {
        "test/pytorch/det3d/mAP": 0.5,
        "test/tensorrt/det3d/mAP": 0.25,
        "test/pytorch/det3d/mAP_class1199": 0.5,
        "test/tensorrt/det3d/mAP_class0": 0.25,
        "latency/pytorch/run_mean_ms": 8.0,
        "latency/tensorrt/run_mean_ms": 2.0,
    }
    assert {name: metrics[name] for name in expected} == expected
    assert _run_status(cfg, run_id) == RunStatus.to_string(RunStatus.FINISHED)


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
