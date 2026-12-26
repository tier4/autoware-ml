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

"""Runtime helpers for Hydra-backed CLI commands.

This module is intentionally separate from ``autoware_ml.cli.cli`` so shell
completion can import the Typer app without pulling Hydra and the experiment
loggers into the startup path.
"""

from collections.abc import Iterator, Sequence
import __main__
import os
import sys
from contextlib import contextmanager, nullcontext
from datetime import datetime
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.override_parser.overrides_parser import OverridesParser

from autoware_ml.builders.experiment_logger_builder import build_experiment_logger
from autoware_ml.loggers.experiment_logger import ExperimentLogger
from autoware_ml.loggers.run import (
    AUTOWARE_ML_HYDRA_RUN_DIR_ENV,
    AUTOWARE_ML_RUN_ID_ENV,
    AUTOWARE_ML_RUN_REOPENED_ENV,
    RUN_METADATA_FILENAME,
    RunContext,
    RunSpec,
    generate_run_name,
    generate_scratch_hydra_dir,
    load_run_metadata,
    resolve_deploy_lineage,
    resolve_experiment_name,
    resolve_parent_run_id,
)
from autoware_ml.utils.cli.helpers import adjust_argv, resolve_config_reference, run_lazy_script

HYDRA_CONFIG_NAME_OPTION = "--config-name"
HYDRA_CONFIG_PATH_OPTION = "--config-path"
HYDRA_SEARCHPATH_PREFIX = "hydra.searchpath="
HYDRA_MULTIRUN_FLAGS = frozenset({"-m", "--multirun"})
HYDRA_MODE_KEY = "hydra.mode"
# The two spellings of the multirun mode that Hydra's RunMode field accepts.
HYDRA_MULTIRUN_MODE_VALUES = frozenset({"MULTIRUN", "RunMode.MULTIRUN"})
TASK_CONFIG_PREFIX = "tasks"


def is_multirun(hydra_args: Sequence[str]) -> bool:
    """Tell whether Hydra arguments start a multirun.

    Args:
        hydra_args: Hydra arguments of the command, flags and overrides.

    Returns:
        Whether they hold ``-m``, ``--multirun``, or a ``hydra.mode`` override whose last value is
        ``MULTIRUN`` with any override prefix or quoting, or ``RunMode.MULTIRUN``. A
        ``hydra.mode`` set in a config file is not read.
    """
    if any(arg in HYDRA_MULTIRUN_FLAGS for arg in hydra_args):
        return True
    mode_overrides = [
        arg for arg in hydra_args if not arg.startswith("-") and HYDRA_MODE_KEY in arg
    ]
    mode = None
    for override in OverridesParser.create().parse_overrides(mode_overrides):
        if override.key_or_group == HYDRA_MODE_KEY:
            mode = None if override.is_delete() else override.value()
    return mode in HYDRA_MULTIRUN_MODE_VALUES


def resolve_module_spec(module_name: str) -> ModuleSpec:
    """Resolve a module spec for a runtime entrypoint."""
    module_spec = find_spec(module_name)
    if module_spec is None:
        raise RuntimeError(f"Could not resolve Hydra entrypoint module '{module_name}'.")
    return module_spec


def resolve_hydra_argv(
    config_value: str,
    config_prefix: str,
    extra_args: Sequence[str] = (),
    hydra_overrides: Sequence[str] = (),
) -> list[str]:
    """Rewrite CLI arguments into the Hydra invocation expected by scripts.

    The multirun flags go before every override: Hydra's argument parser takes the overrides as
    one positional list, which a flag between them would split.
    """
    resolved_config_path, resolved_config_name, extra_config_overrides = resolve_config_reference(
        config_value, config_prefix
    )
    adjusted_args = adjust_argv(extra_args)
    multirun_flags = [arg for arg in adjusted_args if arg in HYDRA_MULTIRUN_FLAGS]
    hydra_argv = [
        HYDRA_CONFIG_NAME_OPTION,
        resolved_config_name,
        HYDRA_CONFIG_PATH_OPTION,
        resolved_config_path,
        *multirun_flags,
        *(arg for arg in adjusted_args if arg not in HYDRA_MULTIRUN_FLAGS),
    ]
    if not any(arg.startswith(HYDRA_SEARCHPATH_PREFIX) for arg in adjusted_args):
        hydra_argv.extend(extra_config_overrides)

    hydra_argv.extend(hydra_overrides)
    return hydra_argv


def resolve_hydra_entrypoint_argv(
    entrypoint_module: str,
    config_value: str,
    config_prefix: str,
    extra_args: Sequence[str] = (),
    hydra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build ``sys.argv`` for a Hydra-backed runtime entrypoint."""
    return [
        entrypoint_module,
        *resolve_hydra_argv(
            config_value,
            config_prefix,
            extra_args=extra_args,
            hydra_overrides=hydra_overrides,
        ),
    ]


@contextmanager
def temporary_main_module(module_spec: ModuleSpec):
    """Temporarily expose a runtime module through ``__main__.__spec__``."""
    previous_spec = getattr(__main__, "__spec__", None)
    previous_package = getattr(__main__, "__package__", None)
    try:
        __main__.__spec__ = module_spec
        __main__.__package__ = module_spec.parent or None
        yield
    finally:
        __main__.__spec__ = previous_spec
        __main__.__package__ = previous_package


@contextmanager
def temporary_environment(updates: dict[str, str | None]):
    """Temporarily apply environment variables for one command invocation."""
    previous = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def reopen_source_run(
    experiment_logger: ExperimentLogger,
    experiment_name: str,
    config_name: str,
    checkpoint_path: Path,
) -> RunContext:
    """Reopen the run that wrote the checkpoint a training resumes from.

    Args:
        experiment_logger: Experiment logger of the composed configuration.
        experiment_name: Experiment of the composed configuration.
        config_name: User-facing config name for the current command.
        checkpoint_path: Full Lightning checkpoint the training resumes from.

    Returns:
        The source run of the checkpoint, reopened.

    Raises:
        ValueError: If the checkpoint has no run metadata or belongs to a
            different config.
    """
    metadata = load_run_metadata(checkpoint_path)
    if metadata is None:
        raise ValueError(
            f"No '{RUN_METADATA_FILENAME}' found in the parent directories of "
            f"'{checkpoint_path}', so the source run cannot be reused. "
            "Pass --new-run to resume into a fresh run."
        )
    missing_keys = [key for key in ("run_id", "config_name") if key not in metadata]
    if missing_keys:
        raise ValueError(
            f"The '{RUN_METADATA_FILENAME}' next to '{checkpoint_path}' is missing "
            f"{missing_keys}, so the source run cannot be reused. "
            "Pass --new-run to resume into a fresh run."
        )
    if metadata["config_name"] != config_name:
        raise ValueError(
            f"Resume checkpoint belongs to config '{metadata['config_name']}', "
            f"but '{config_name}' was launched."
        )
    return experiment_logger.reopen_run(experiment_name, metadata["run_id"])


@contextmanager
def runtime_environment(
    config_value: str,
    config_prefix: str,
    stage: str,
    extra_args: Sequence[str] = (),
    hydra_overrides: Sequence[str] = (),
    checkpoint: str | None = None,
    checkpoints: Sequence[str] = (),
    resume_checkpoint: str | None = None,
    new_run: bool = False,
) -> Iterator[dict[str, str | None]]:
    """Prepare the environment variables of a Hydra-backed runtime command while it runs.

    The run is created here, before the entrypoint starts, with the experiment and run names the
    entrypoint would have chosen itself, so both paths name runs identically.

    The run is held while the command runs, so a command that raises closes it as failed, also
    when the stage fails before it starts recording the run.

    A multirun gets no run here: its sweep composes to one config per job, and each job creates
    its own run in its own Hydra sweep directory, as a run started from the entrypoint does.

    Yields:
        The environment variables binding the entrypoint to its run and Hydra directory.

    Raises:
        ValueError: If both checkpoint and checkpoints are given, a multirun would reopen the
            source run of the resume checkpoint, or checkpoints are given outside deploy.
    """
    if checkpoint is not None and checkpoints:
        raise ValueError("Use either checkpoint or checkpoints, not both.")

    adjusted_args = adjust_argv(extra_args)
    if is_multirun([*adjusted_args, *hydra_overrides]):
        if resume_checkpoint is not None and not new_run:
            raise ValueError(
                "A multirun cannot continue the source run of the resume checkpoint in every "
                "job. Pass --new-run to start every job from that checkpoint in a fresh run."
            )
        yield {
            AUTOWARE_ML_RUN_ID_ENV: None,
            AUTOWARE_ML_RUN_REOPENED_ENV: None,
            AUTOWARE_ML_HYDRA_RUN_DIR_ENV: None,
        }
        return

    resolved_config_path, resolved_config_name, extra_config_overrides = resolve_config_reference(
        config_value, config_prefix
    )
    config_name = resolved_config_name.removeprefix(f"{config_prefix}/")
    compose_overrides = list(adjusted_args)
    if not any(arg.startswith(HYDRA_SEARCHPATH_PREFIX) for arg in compose_overrides):
        compose_overrides.extend(extra_config_overrides)
    compose_overrides.extend(hydra_overrides)

    started_at = datetime.now().astimezone()
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=resolved_config_path):
        cfg = compose(config_name=resolved_config_name, overrides=compose_overrides)

    experiment_name = resolve_experiment_name(cfg)
    experiment_logger = build_experiment_logger(cfg)
    if experiment_logger is None:
        yield {
            AUTOWARE_ML_RUN_ID_ENV: None,
            AUTOWARE_ML_RUN_REOPENED_ENV: None,
            AUTOWARE_ML_HYDRA_RUN_DIR_ENV: str(
                generate_scratch_hydra_dir(Path(cfg.working_dir), experiment_name, started_at)
            ),
        }
        return

    if resume_checkpoint is not None and not new_run:
        run = reopen_source_run(
            experiment_logger, experiment_name, config_name, Path(resume_checkpoint)
        )
    else:
        checkpoint_path = Path(checkpoint) if checkpoint is not None else None
        checkpoint_paths = [Path(path) for path in checkpoints]
        parent_run_id = None
        extra_tags: dict[str, str] = {}
        if checkpoint_paths:
            if stage != "deploy":
                raise ValueError("Multi-checkpoint runtime lineage is only supported for deploy.")
            parent_run_id, source_checkpoints = resolve_deploy_lineage(checkpoint_paths)
            source_run_ids = [
                source["run_id"] for source in source_checkpoints if source["run_id"] is not None
            ]
            extra_tags = {
                "checkpoint_path": str(checkpoint_paths[-1]),
                "source_run_id": parent_run_id or "",
                "source_checkpoint_count": str(len(source_checkpoints)),
                "source_run_ids": ",".join(source_run_ids),
            }
        elif checkpoint_path is not None:
            parent_run_id = resolve_parent_run_id(checkpoint_path)
            extra_tags = {
                "checkpoint_path": str(checkpoint_path),
                "source_run_id": parent_run_id or "",
            }
        run = experiment_logger.create_run(
            RunSpec(
                experiment_name=experiment_name,
                run_name=generate_run_name(stage, experiment_name, str(cfg.experiment_uid)),
                config_name=config_name,
                stage=stage,
                parent_run_id=parent_run_id,
                extra_tags=extra_tags,
            )
        )
    with experiment_logger.hold(run):
        yield {
            AUTOWARE_ML_RUN_ID_ENV: run.run_id,
            AUTOWARE_ML_RUN_REOPENED_ENV: str(run.reopened).lower(),
            AUTOWARE_ML_HYDRA_RUN_DIR_ENV: str(run.hydra_dir),
        }


def run_hydra_entrypoint(
    entrypoint_module: str,
    config_name: str,
    stage: str | None,
    extra_args: Sequence[str] = (),
    hydra_overrides: Sequence[str] = (),
    checkpoint: str | None = None,
    checkpoints: Sequence[str] = (),
    resume_checkpoint: str | None = None,
    new_run: bool = False,
    config_prefix: str = TASK_CONFIG_PREFIX,
) -> None:
    """Execute one Hydra-backed runtime entrypoint through the CLI wrapper."""
    environment = (
        nullcontext({})
        if stage is None
        else runtime_environment(
            config_name,
            config_prefix,
            stage,
            extra_args=extra_args,
            hydra_overrides=hydra_overrides,
            checkpoint=checkpoint,
            checkpoints=checkpoints,
            resume_checkpoint=resume_checkpoint,
            new_run=new_run,
        )
    )
    with environment as env_updates:
        sys.argv = resolve_hydra_entrypoint_argv(
            entrypoint_module,
            config_name,
            config_prefix,
            extra_args=extra_args,
            hydra_overrides=hydra_overrides,
        )
        with (
            temporary_main_module(resolve_module_spec(entrypoint_module)),
            temporary_environment(env_updates),
        ):
            run_lazy_script(entrypoint_module, "main")
