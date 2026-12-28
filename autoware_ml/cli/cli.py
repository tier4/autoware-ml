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

"""Main CLI entry point for Autoware-ML commands.

This module defines the Typer application, command groups, and shell
completion helpers used by the ``autoware-ml`` executable.
"""

import logging
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import click
import typer
from click.core import ParameterSource
from click.shell_completion import CompletionItem
from typer.core import TyperCommand, TyperGroup
from typing import Annotated

from autoware_ml.types.deployment import DeploymentBackend
from autoware_ml.utils.cli.helpers import (
    complete_config_value,
    complete_path_value,
    complete_session_command_value,
    complete_session_name_value,
    run_lazy_script,
)


class ResumeChoice(NamedTuple):
    """Checkpoint and weights a training launch starts from.

    Attributes:
        checkpoint: Full checkpoint to resume from, ``None`` for a fresh start.
        weights: Checkpoints initializing a fresh start, ``None`` when resuming.
    """

    checkpoint: str | None
    weights: list[str] | None


class CompletableGroup(TyperGroup, click.Group):
    """Typer group that click recognizes as a group.

    Click walks the command tree for shell completion only through instances of
    ``click.Group``, and ``TyperGroup`` alone does not inherit from it, so completion
    would stop at the top level and offer the subcommand names instead of the options
    of the subcommand being typed.

    ``TyperGroup`` does not run ``click.Group.__init__``, so the flag that walker reads
    is declared here. These groups dispatch one command at a time, never a chain.
    """

    chain = False


app = typer.Typer(
    name="autoware-ml",
    cls=CompletableGroup,
    help="Autoware-ML - Machine learning framework for Autoware",
    no_args_is_help=True,
    add_completion=True,
)
mlflow_app = typer.Typer(
    name="mlflow",
    cls=CompletableGroup,
    help="MLflow utilities",
    no_args_is_help=True,
)
session_app = typer.Typer(
    name="session",
    cls=CompletableGroup,
    help="Managed background task sessions",
    no_args_is_help=True,
)

TASK_CONFIG_PREFIX = "tasks"
TRAIN_ENTRYPOINT_MODULE = "autoware_ml.scripts.cli.train"
DEPLOY_ENTRYPOINT_MODULE = "autoware_ml.scripts.cli.deploy"
TEST_ENTRYPOINT_MODULE = "autoware_ml.scripts.cli.test"
VISUALIZE_ENTRYPOINT_MODULE = "autoware_ml.scripts.cli.visualize"
CLI_RUNTIME_MODULE = "autoware_ml.cli.runtime"
DEPLOYED_INFERENCE_CALLBACK = "autoware_ml.callbacks.deployed_inference.DeployedInference"


class OptionFirstTyperCommand(TyperCommand):
    """Suggest command options even when completion starts on an empty token."""

    def shell_complete(self, ctx: click.Context, incomplete: str) -> list[CompletionItem]:
        """Return shell completions with options prioritized for empty tokens.

        Args:
            ctx: Active Click command context.
            incomplete: Current incomplete shell token.

        Returns:
            Completion candidates for the current command line.
        """
        results = super().shell_complete(ctx, incomplete)
        if incomplete:
            return results

        seen = {item.value for item in results}
        for param in self.get_params(ctx):
            if (
                not isinstance(param, click.Option)
                or param.hidden
                or (
                    not param.multiple
                    and ctx.get_parameter_source(param.name) is ParameterSource.COMMANDLINE
                )
            ):
                continue
            for option_name in [*param.opts, *param.secondary_opts]:
                if option_name in seen:
                    continue
                results.append(CompletionItem(option_name, help=param.help))
                seen.add(option_name)
        return results


def setup_logging(level: str = "INFO") -> None:
    """Configure process-wide logging for CLI execution.

    Args:
        level: Root logging level name.
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )


@app.callback(invoke_without_command=True)
def main_callback(
    version_flag: Annotated[
        bool,
        typer.Option("--version", "-v", help="Show version and exit"),
    ] = False,
) -> None:
    """Handle top-level CLI options before subcommand execution.

    Args:
        version_flag: Whether to print the installed package version and exit.
    """
    setup_logging()
    if version_flag:
        typer.echo(f"autoware-ml {version('autoware-ml')}")
        raise typer.Exit()


def complete_task_config(incomplete: str) -> list[str]:
    """Complete task config names and config file paths.

    Args:
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates for bundled task configs and YAML config paths.
    """
    return complete_config_value(incomplete, TASK_CONFIG_PREFIX)


def complete_checkpoint_path(incomplete: str) -> list[str]:
    """Complete checkpoint file paths.

    Args:
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates limited to checkpoint files.
    """
    return complete_path_value(incomplete, file_suffixes=(".ckpt",))


def complete_directory_path(incomplete: str) -> list[str]:
    """Complete directory paths.

    Args:
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates limited to directories.
    """
    return complete_path_value(incomplete, directories_only=True)


def complete_any_path(incomplete: str) -> list[str]:
    """Complete generic filesystem paths.

    Args:
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates for files and directories.
    """
    return complete_path_value(incomplete)


def complete_session_command(ctx: click.Context, incomplete: str) -> list[str]:
    """Complete commands forwarded through ``session start``.

    Args:
        ctx: Typer shell-completion context with parsed parameters.
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates for the forwarded command line.
    """
    command_args = list(ctx.params.get("command_args", ()))
    return complete_session_command_value(command_args, incomplete)


def complete_session_name(incomplete: str) -> list[str]:
    """Complete managed session names.

    Args:
        incomplete: Current completion prefix entered by the user.

    Returns:
        Completion candidates for managed session names.
    """
    return complete_session_name_value(incomplete)


def _resolve_resume_latest(checkpoints_dir: Path, weights: list[str] | None) -> ResumeChoice:
    """Choose between resuming the newest checkpoint of a directory and a fresh start.

    A fresh start happens only when the directory does not exist or holds no checkpoint
    file at all; checkpoint files of which none loads fail the launch instead of orphaning
    the run they belong to.

    Args:
        checkpoints_dir: Checkpoint directory of an earlier launch of the job.
        weights: ``--weights`` of the command line, kept only for a fresh start.

    Returns:
        The checkpoint to resume from and the weights to initialize with.

    Raises:
        typer.BadParameter: Raised when the directory holds checkpoint files and none loads.
    """
    # Imports torch, which the rest of the CLI does not need to start
    from autoware_ml.resume.checkpoint_locator import (  # noqa: PLC0415
        CheckpointLocator,
        NoLoadableCheckpointError,
    )

    try:
        latest = CheckpointLocator(checkpoints_dir.expanduser()).find_latest()
    except NoLoadableCheckpointError as error:
        raise typer.BadParameter(str(error), param_hint="--resume-latest") from error
    if latest is None:
        typer.echo(f"No checkpoint under '{checkpoints_dir}', starting a fresh run.", err=True)
        return ResumeChoice(checkpoint=None, weights=weights)
    typer.echo(f"Resuming from the latest checkpoint '{latest}'.", err=True)
    if weights:
        typer.echo("Ignoring --weights: the resumed checkpoint carries the weights.", err=True)
    return ResumeChoice(checkpoint=str(latest), weights=None)


@app.command(
    name="train",
    cls=OptionFirstTyperCommand,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def train(
    ctx: typer.Context,
    config_name: Annotated[
        str,
        typer.Option(
            "--config-name",
            help="Config name or YAML config path",
            autocompletion=complete_task_config,
        ),
    ],
    weights: Annotated[
        list[str] | None,
        typer.Option(
            "--weights",
            help="One or more checkpoint paths for pretrained weight initialization "
            "(repeatable; later checkpoints overwrite earlier ones). "
            "Mutually exclusive with --resume-checkpoint.",
            autocompletion=complete_checkpoint_path,
        ),
    ] = None,
    resume_checkpoint: Annotated[
        str | None,
        typer.Option(
            "--resume-checkpoint",
            help="Full Lightning checkpoint path to resume training from "
            "(restores model weights, optimizer state, and epoch, and continues "
            "the checkpoint's source MLflow run). Mutually exclusive with --weights.",
            autocompletion=complete_checkpoint_path,
        ),
    ] = None,
    new_run: Annotated[
        bool,
        typer.Option(
            "--new-run",
            help="With --resume-checkpoint: continue the training state in a new "
            "MLflow run instead of the checkpoint's source run.",
        ),
    ] = False,
    skip_mismatched_weights: Annotated[
        bool,
        typer.Option(
            "--skip-mismatched-weights",
            help="With --weights: skip, with a warning, checkpoint tensors whose name "
            "matches a model tensor of a different shape instead of failing. The model "
            "keeps its own initialization for them.",
        ),
    ] = False,
    resume_latest: Annotated[
        Path | None,
        typer.Option(
            "--resume-latest",
            help="Checkpoint directory of an earlier launch of this job: resume from its "
            "newest loadable checkpoint (last.ckpt first) and continue the source MLflow run, "
            "or start a fresh run when the directory does not exist or holds no checkpoint "
            "file; checkpoint files of which none loads fail the launch. Made for "
            "relaunches after a slurm requeue; --weights then only applies to the fresh start.",
        ),
    ] = None,
) -> None:
    """Run model training through the Hydra-backed training entrypoint.

    Pass ``--weights`` to initialize model parameters from one or more pretrained
    checkpoints before training starts (e.g. transfer learning from a seg3d backbone
    into a det3d model). Pass ``--resume-checkpoint`` to resume an interrupted training
    run from its full saved state; it continues inside the checkpoint's source MLflow
    run unless ``--new-run`` forks it. The two options are mutually exclusive.
    ``--skip-mismatched-weights`` lets ``--weights`` initialize a model whose
    architecture drifted from the checkpoint, e.g. a first layer with more input
    channels. The tensors that no longer fit are skipped with a warning.

    Args:
        ctx: Typer context containing additional Hydra overrides.
        config_name: Config name or config file path to train.
        weights: One or more checkpoint paths for pretrained weight initialization.
        resume_checkpoint: Full Lightning checkpoint path to resume training from.
        new_run: Whether to fork the resumed training into a new MLflow run.
        skip_mismatched_weights: Whether to skip shape-mismatched weight tensors instead
            of failing.
        resume_latest: Checkpoint directory whose newest loadable checkpoint is resumed.
    """
    if weights and resume_checkpoint:
        raise typer.BadParameter("--weights and --resume-checkpoint are mutually exclusive.")
    if resume_latest is not None and resume_checkpoint:
        raise typer.BadParameter("--resume-latest and --resume-checkpoint are mutually exclusive.")
    if new_run and not (resume_checkpoint or resume_latest is not None):
        raise typer.BadParameter("--new-run requires --resume-checkpoint or --resume-latest.")
    if skip_mismatched_weights and not weights:
        raise typer.BadParameter("--skip-mismatched-weights requires --weights.")
    if resume_latest is not None:
        resume_checkpoint, weights = _resolve_resume_latest(resume_latest, weights)

    hydra_overrides: list[str] = []
    if weights:
        weights_list = "[" + ",".join(weights) + "]"
        hydra_overrides.append(f"+weights={weights_list}")
    if skip_mismatched_weights:
        hydra_overrides.append("+skip_mismatched_weights=true")
    if resume_checkpoint:
        resume_path = Path(resume_checkpoint).expanduser().resolve()
        if not resume_path.is_file():
            raise typer.BadParameter(f"Resume checkpoint '{resume_checkpoint}' does not exist.")
        resume_checkpoint = str(resume_path)
        hydra_overrides.append(f"+resume_checkpoint={resume_checkpoint}")

    run_lazy_script(
        CLI_RUNTIME_MODULE,
        "run_hydra_entrypoint",
        entrypoint_module=TRAIN_ENTRYPOINT_MODULE,
        config_name=config_name,
        stage="train",
        extra_args=ctx.args,
        hydra_overrides=hydra_overrides,
        resume_checkpoint=resume_checkpoint,
        new_run=new_run,
        config_prefix=TASK_CONFIG_PREFIX,
    )


@app.command(
    name="deploy",
    cls=OptionFirstTyperCommand,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def deploy(
    ctx: typer.Context,
    config_name: Annotated[
        str,
        typer.Option(
            "--config-name",
            help="Config name or YAML config path",
            autocompletion=complete_task_config,
        ),
    ],
    weights: Annotated[
        list[str] | None,
        typer.Option(
            "--weights",
            help="One or more checkpoint paths to merge into the export model "
            "(repeatable; later checkpoints overwrite earlier ones)",
            autocompletion=complete_checkpoint_path,
        ),
    ] = None,
    release: Annotated[
        str | None,
        typer.Option(
            "--release",
            help="Release stamped into the ONNX metadata (vMAJOR.MINOR.PATCH, e.g. "
            "v0.0.1). Omitting it marks the artifacts 'unversioned' — fine for quick "
            "tests, never for production.",
        ),
    ] = None,
) -> None:
    """Export a trained model through the deployment entrypoint.

    Pass ``--weights`` once per checkpoint that should contribute parameters to
    the exported model. Every parameter in the export model must be covered by
    at least one of the supplied checkpoints. Single-task exports use one
    ``--weights``; multi-task exports stack multiple ``--weights`` to merge
    independently trained heads into one model.

    Every exported ONNX module is stamped with its identity and provenance
    (producer, release, config, commits, class lists). Pass ``--release`` for
    anything that may reach production; without it the artifacts are stamped
    ``unversioned`` and the deploy logs a warning.

    Args:
        ctx: Typer context containing additional Hydra overrides.
        config_name: Config name or config file path to deploy.
        weights: One or more checkpoint paths to merge into the export model.
        release: Release stamped into the ONNX metadata; None marks the export unversioned.
    """
    if not weights:
        raise typer.BadParameter("--weights <path> (repeatable) must be specified.")

    weights_list = "[" + ",".join(weights) + "]"
    hydra_overrides = [f"+weights={weights_list}"]
    if release is not None:
        hydra_overrides.append(f"+release={release}")

    run_lazy_script(
        CLI_RUNTIME_MODULE,
        "run_hydra_entrypoint",
        entrypoint_module=DEPLOY_ENTRYPOINT_MODULE,
        config_name=config_name,
        stage="deploy",
        extra_args=ctx.args,
        hydra_overrides=hydra_overrides,
        checkpoints=weights,
        config_prefix=TASK_CONFIG_PREFIX,
    )


@app.command(
    name="test",
    cls=OptionFirstTyperCommand,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def test(
    ctx: typer.Context,
    config_name: Annotated[
        str,
        typer.Option(
            "--config-name",
            help="Config name or YAML config path",
            autocompletion=complete_task_config,
        ),
    ],
    weights: Annotated[
        list[str] | None,
        typer.Option(
            "--weights",
            help="One or more checkpoint paths to load into the model for evaluation "
            "(repeatable; later checkpoints overwrite earlier ones)",
            autocompletion=complete_checkpoint_path,
        ),
    ] = None,
    use_config_devices: Annotated[
        bool,
        typer.Option(
            "--use-config-devices",
            help="Evaluate on the trainer.devices from the config. By default test forces a "
            "single device for deterministic evaluation that avoids distributed-sampler padding.",
        ),
    ] = False,
    deployed: Annotated[
        DeploymentBackend | None,
        typer.Option(
            "--deployed",
            help="Evaluate the deployed function of the model instead of its forward pass, with "
            "its graphs on: tensorrt (the engines in --artifacts-dir) or torch (PyTorch)",
        ),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option(
            "--artifacts-dir",
            help="Directory of the TensorRT engines for --deployed tensorrt",
            resolve_path=True,
            autocompletion=complete_directory_path,
        ),
    ] = None,
) -> None:
    """Run model evaluation through the Hydra-backed test entrypoint.

    Pass ``--weights`` once per checkpoint that should contribute parameters to
    the evaluated model. Every parameter must be covered by at least one checkpoint.
    Single-task evaluation uses one ``--weights``; multi-task evaluation stacks
    multiple ``--weights`` to merge independently trained heads.

    By default evaluation runs on a single device, which is deterministic and free of
    the distributed-sampler padding that slightly skews multi-GPU metrics. Pass
    ``--use-config-devices`` to honor ``trainer.devices`` from the config instead.

    Pass ``--deployed`` to evaluate the deployed function of the model, on engines a deploy built
    or in PyTorch, with the same data and metrics.

    Args:
        ctx: Typer context containing additional Hydra overrides.
        config_name: Config name or config file path to evaluate.
        weights: One or more checkpoint paths to load into the model for evaluation.
        use_config_devices: Keep the config's ``trainer.devices`` instead of forcing one device.
        deployed: What runs the graphs of the deployed function, ``None`` to evaluate the
            model's forward pass.
        artifacts_dir: Directory of the engines, for the ``tensorrt`` backend only.
    """
    if not weights:
        raise typer.BadParameter("--weights <path> (repeatable) must be specified.")
    if (deployed is DeploymentBackend.TENSORRT) != (artifacts_dir is not None):
        raise typer.BadParameter("--deployed tensorrt and --artifacts-dir require each other.")
    if artifacts_dir is not None and not any(artifacts_dir.glob("*.engine")):
        raise typer.BadParameter(f"--artifacts-dir '{artifacts_dir}' holds no .engine file.")

    weights_list = "[" + ",".join(weights) + "]"
    hydra_overrides = [f"+weights={weights_list}"]
    if not use_config_devices:
        # Applied after the user's extra args, so it wins: test defaults to one device.
        hydra_overrides.append("++trainer.devices=1")
    if deployed is not None:
        hydra_overrides += [
            f"+callbacks.deployed_inference._target_={DEPLOYED_INFERENCE_CALLBACK}",
            f"+callbacks.deployed_inference.backend={deployed}",
            # As the Autoware nodes run: one sample at a time, without autocast.
            "++datamodule.test_dataloader.batch_size=1",
            "++trainer.precision=32-true",
        ]
    if artifacts_dir is not None:
        # Quoted, as a path may hold characters of Hydra's override grammar.
        quoted_dir = str(artifacts_dir).replace("'", "\\'")
        hydra_overrides += [
            f"+callbacks.deployed_inference.artifacts_dir='{quoted_dir}'",
            "+callbacks.deployed_inference.plugin_libraries=${deploy.tensorrt.plugin_libraries}",
        ]
    primary_checkpoint = weights[-1]

    run_lazy_script(
        CLI_RUNTIME_MODULE,
        "run_hydra_entrypoint",
        entrypoint_module=TEST_ENTRYPOINT_MODULE,
        config_name=config_name,
        stage="test",
        extra_args=ctx.args,
        hydra_overrides=hydra_overrides,
        checkpoint=primary_checkpoint,
        config_prefix=TASK_CONFIG_PREFIX,
    )


class VisualizationBackendChoice(StrEnum):
    """Supported CLI visualization backends."""

    RERUN = "rerun"
    NOOP = "noop"


@app.command(
    name="visualize",
    cls=OptionFirstTyperCommand,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def visualize(
    ctx: typer.Context,
    config_name: Annotated[
        str,
        typer.Option(
            "--config-name",
            help="Config name or YAML config path",
            autocompletion=complete_task_config,
        ),
    ],
    weights: Annotated[
        list[str] | None,
        typer.Option(
            "--weights",
            help="One or more checkpoint paths to load for a prediction preview "
            "(repeatable; later checkpoints overwrite earlier ones). Omit to preview the data",
            autocompletion=complete_checkpoint_path,
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Visualization mode: auto, predictions, or data"),
    ] = "auto",
    split: Annotated[
        str,
        typer.Option("--split", help="Dataset split to preview: train, val, test, or predict"),
    ] = "test",
    sample_index: Annotated[
        int,
        typer.Option("--sample-index", help="First dataset sample index to preview"),
    ] = 0,
    max_samples: Annotated[
        int,
        typer.Option("--max-samples", help="Number of consecutive samples to preview"),
    ] = 1,
    prediction_frequency_hz: Annotated[
        float | None,
        typer.Option(
            "--prediction-frequency-hz",
            help="Also predict the stored lidar frames between two samples at this rate",
        ),
    ] = None,
    backend: Annotated[
        VisualizationBackendChoice,
        typer.Option("--backend", help="Visualization backend: rerun or noop"),
    ] = VisualizationBackendChoice.RERUN,
    device: Annotated[
        str,
        typer.Option("--device", help="Preview execution device: cpu, cuda, or auto"),
    ] = "auto",
    point_labels: Annotated[
        bool,
        typer.Option("--point-labels/--no-point-labels", help="Log per-point label text"),
    ] = False,
    point_color_mode: Annotated[
        str,
        typer.Option("--point-color-mode", help="Point colors: semantic, intensity, or solid"),
    ] = "semantic",
    camera_frustums_visible: Annotated[
        bool,
        typer.Option(
            "--camera-frustums/--no-camera-frustums",
            help="Show camera frustums and image planes initially in 3D views",
        ),
    ] = False,
    web_port: Annotated[
        int,
        typer.Option("--web-port", help="Rerun web viewer HTTP port"),
    ] = 9090,
    grpc_port: Annotated[
        int,
        typer.Option("--grpc-port", help="Rerun SDK gRPC port"),
    ] = 9876,
    wait: Annotated[
        bool,
        typer.Option("--wait/--no-wait", help="Keep the Rerun web server alive after logging"),
    ] = True,
    recording_id: Annotated[
        str | None,
        typer.Option("--recording-id", help="Optional visualization recording ID"),
    ] = None,
    sync_views: Annotated[
        bool,
        typer.Option(
            "--sync-views/--no-sync-views",
            help="Also serve the synced comparison page, whose two 3D views share one eye",
        ),
    ] = False,
    sync_port: Annotated[
        int,
        typer.Option("--sync-port", help="HTTP port of the synced comparison page"),
    ] = 9091,
) -> None:
    """Preview a dataset split, and the predictions of a model, in the visualization backend.

    Args:
        ctx: Typer context containing additional Hydra overrides.
        config_name: Config name or config file path to visualize.
        weights: Checkpoint paths loaded for a prediction preview, None to preview the data.
        mode: Whether to preview transformed data, model predictions, or infer the mode
            automatically from checkpoint availability.
        split: Dataset split to preview.
        sample_index: First dataset sample index to visualize.
        max_samples: Number of consecutive samples to visualize.
        prediction_frequency_hz: Rate of the prediction-only frames rebuilt from the stored
            lidar frames between two samples, None to show the samples only.
        backend: Visualization backend name.
        device: Preview execution device.
        point_labels: Whether to log per-point label text.
        point_color_mode: Point coloring that is initially active.
        camera_frustums_visible: Whether camera geometry starts visible in 3D views.
        web_port: HTTP port for the Rerun web viewer.
        grpc_port: gRPC port used by the Rerun SDK and web viewer proxy.
        wait: Whether to keep the web viewer server alive after logging.
        recording_id: Optional explicit recording ID for the preview session.
        sync_views: Whether to serve the synced comparison page as well.
        sync_port: HTTP port of the synced comparison page.
    """
    hydra_overrides = [
        f"+visualization.mode={mode}",
        f"+visualization.split={split}",
        f"+visualization.sample_index={sample_index}",
        f"+visualization.max_samples={max_samples}",
        f"+visualization.backend={backend}",
        f"+visualization.device={device}",
        f"+visualization.point_labels={str(point_labels).lower()}",
        f"+visualization.point_color_mode={point_color_mode}",
        f"+visualization.camera_frustums_visible={str(camera_frustums_visible).lower()}",
        f"+visualization.web_port={web_port}",
        f"+visualization.grpc_port={grpc_port}",
        f"+visualization.wait={str(wait).lower()}",
        f"+visualization.sync_views={str(sync_views).lower()}",
        f"+visualization.sync_port={sync_port}",
    ]
    if prediction_frequency_hz is not None:
        hydra_overrides.append(f"+visualization.prediction_frequency_hz={prediction_frequency_hz}")
    if weights:
        hydra_overrides.append("+weights=[" + ",".join(weights) + "]")
    if recording_id is not None:
        hydra_overrides.append(f"+visualization.recording_id={recording_id}")

    run_lazy_script(
        CLI_RUNTIME_MODULE,
        "run_hydra_entrypoint",
        entrypoint_module=VISUALIZE_ENTRYPOINT_MODULE,
        config_name=config_name,
        stage=None,
        extra_args=ctx.args,
        hydra_overrides=hydra_overrides,
        config_prefix=TASK_CONFIG_PREFIX,
    )


@mlflow_app.command(name="ui", cls=OptionFirstTyperCommand)
def mlflow_ui(
    host: Annotated[str, typer.Option("--host", "-h", help="Host to listen on")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port", "-p", help="Port to listen on")] = 5000,
    db_path: Annotated[
        str,
        typer.Option(
            "--db-path",
            help="Path to SQLite backend store file",
            autocompletion=complete_any_path,
        ),
    ] = "mlruns/mlflow.db",
) -> None:
    """Launch MLflow UI against a selected backend store.

    Args:
        host: Host interface used by the MLflow UI server.
        port: TCP port used by the MLflow UI server.
        db_path: Path to the SQLite backend store file.
    """
    run_lazy_script(
        "autoware_ml.scripts.cli.mlflow_wrapper",
        "run_mlflow_ui",
        host=host,
        port=port,
        db_path=db_path,
    )


@session_app.command(
    name="start",
    cls=OptionFirstTyperCommand,
)
def session_start(
    name: Annotated[str, typer.Option("--name", "-n", help="Session name")],
    cwd: Annotated[
        str | None,
        typer.Option(
            "--cwd",
            help="Working directory for the session command",
            autocompletion=complete_directory_path,
        ),
    ] = None,
    attach: Annotated[
        bool, typer.Option("--attach", help="Open the live viewer immediately after starting")
    ] = False,
    raw: Annotated[
        bool,
        typer.Option(
            "--raw",
            help="Run the forwarded command as-is instead of prefixing it with autoware-ml",
        ),
    ] = False,
    command_args: Annotated[
        list[str] | None,
        typer.Argument(
            help="Command to run in the managed background session. Pass it after '--', e.g. -- train --config-name ...",
            autocompletion=complete_session_command,
        ),
    ] = None,
) -> None:
    """Start a detached managed session for a background task.

    Args:
        name: Managed session name.
        cwd: Working directory used when launching the session command.
        attach: Whether to open the live viewer immediately after startup.
        raw: Whether to execute the forwarded command directly instead of
            prefixing it with ``autoware-ml``.
        command_args: Command tokens forwarded to the managed shell.
    """
    run_lazy_script(
        "autoware_ml.scripts.cli.session",
        "start_session",
        name=name,
        command_args=command_args or [],
        cwd=cwd,
        attach=attach,
        raw=raw,
    )
    if not attach:
        typer.echo(f"Started session '{name}'.")
        typer.echo(f"View live output with: autoware-ml session attach --name {name}")
        typer.echo("Press Ctrl+C in the viewer to return without stopping the task.")
        typer.echo(f"Stop the task with: autoware-ml session stop --name {name}")


@session_app.command(name="attach", cls=OptionFirstTyperCommand)
def session_attach(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Session name", autocompletion=complete_session_name),
    ],
) -> None:
    """Render a live terminal view of a managed session.

    Args:
        name: Name of the session to view.
    """
    run_lazy_script("autoware_ml.scripts.cli.session", "attach_session", name=name)


@session_app.command(name="detach", cls=OptionFirstTyperCommand)
def session_detach(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Session name", autocompletion=complete_session_name),
    ],
) -> None:
    """Disconnect raw tmux clients from a managed session.

    Args:
        name: Name of the session whose tmux clients should be detached.
    """
    run_lazy_script("autoware_ml.scripts.cli.session", "detach_session", name=name)


@session_app.command(name="ls", cls=OptionFirstTyperCommand)
def session_ls() -> None:
    """List background sessions managed by ``autoware-ml``.

    The command prints formatted session information and exits quietly when no
    managed sessions are currently running.
    """
    output = run_lazy_script("autoware_ml.scripts.cli.session", "list_sessions")
    if output:
        typer.echo(output)


@session_app.command(name="stop", cls=OptionFirstTyperCommand)
def session_stop(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Session name", autocompletion=complete_session_name),
    ],
) -> None:
    """Stop a managed background task and close its session.

    Args:
        name: Name of the session to stop.
    """
    run_lazy_script("autoware_ml.scripts.cli.session", "stop_session", name=name)


def main() -> None:
    """Run the top-level Typer application.

    This wrapper keeps the installed entrypoint and ``python -m`` execution
    path aligned on the same CLI startup logic. Typer lets a click exception
    raised inside a command escape, so the entrypoint reports it the way click
    reports its own errors and exits with the status carried by the exception.
    """
    try:
        app()
    except click.ClickException as error:
        error.show()
        raise SystemExit(error.exit_code) from error


app.add_typer(mlflow_app, name="mlflow")
app.add_typer(session_app, name="session")


if __name__ == "__main__":
    main()
