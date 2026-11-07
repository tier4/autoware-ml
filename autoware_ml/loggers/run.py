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

"""Run bookkeeping shared by every experiment logger.

A run is one train, test or deploy invocation of a task config. The experiment logger that records
a run gives it its id and its directory. The names of its experiment and of the run, its tags, the
records written into its directory and the lineage between runs do not depend on that logger.
"""

import json
import logging
import os
import socket
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

RUN_METADATA_FILENAME = "run_metadata.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ARTIFACTS_DIRNAME = "config"
AUTOWARE_ML_RUN_ID_ENV = "AUTOWARE_ML_RUN_ID"
AUTOWARE_ML_RUN_REOPENED_ENV = "AUTOWARE_ML_RUN_REOPENED"
AUTOWARE_ML_HYDRA_RUN_DIR_ENV = "AUTOWARE_ML_HYDRA_RUN_DIR"
# Tags build_run_tags sets on every run, which the tags of the config must not replace.
RUN_TAG_KEYS = frozenset(
    {
        "config_name",
        "task",
        "model",
        "config_variant",
        "stage",
        "hydra_dir",
        "artifact_dir",
        "hostname",
        "git_sha",
    }
)
# Tags a test or deploy run adds to name the checkpoints and the runs it was made from.
LINEAGE_TAG_KEYS = frozenset(
    {"checkpoint_path", "source_run_id", "source_checkpoint_count", "source_run_ids"}
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSpec:
    """A run before its experiment logger creates it.

    Attributes:
        experiment_name: Experiment of the run, see :func:`generate_experiment_name`.
        run_name: Name of the run, see :func:`generate_run_name`.
        config_name: User-facing config name, recorded in the run tags.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        parent_run_id: Run this one nests under, if any.
        extra_tags: Tags added to the default run tags.
        hydra_dir: Hydra output directory of the run, or ``None`` to place it in the run
            directory.
    """

    experiment_name: str
    run_name: str
    config_name: str
    stage: str
    parent_run_id: str | None = None
    extra_tags: Mapping[str, str] = field(default_factory=dict)
    hydra_dir: Path | None = None


@dataclass(frozen=True)
class RunContext:
    """A run as its experiment logger records it.

    Attributes:
        logger: Name of the experiment logger that records the run, such as ``mlflow``.
        experiment_name: Experiment of the run, see :func:`generate_experiment_name`.
        run_id: Id of the run in its experiment logger.
        run_name: Name of the run, see :func:`generate_run_name`.
        tags: Tags of the run.
        artifact_dir: Directory holding the files of the run: checkpoints, exports, the persisted
            config and the run metadata.
        hydra_dir: Hydra output directory of the run.
        reopened: Whether the run continues an earlier invocation, as a resumed training does.
    """

    logger: str
    experiment_name: str
    run_id: str
    run_name: str
    tags: Mapping[str, str]
    artifact_dir: Path
    hydra_dir: Path
    reopened: bool

    @property
    def checkpoints_dir(self) -> Path:
        """Directory used for model checkpoints."""
        return self.artifact_dir / "checkpoints"

    @property
    def exports_dir(self) -> Path:
        """Directory used for deployment exports."""
        return self.artifact_dir / "exports"

    @property
    def config_dir(self) -> Path:
        """Directory used for persisted run configs."""
        return self.artifact_dir / CONFIG_ARTIFACTS_DIRNAME


def read_run_reopened_env() -> bool:
    """Read whether the run the CLI handed to the entrypoint continues an earlier invocation.

    Returns:
        ``True`` for a reopened run, ``False`` for a run the CLI created.

    Raises:
        ValueError: If ``AUTOWARE_ML_RUN_REOPENED`` is not ``true`` or ``false``.
    """
    value = os.environ.get(AUTOWARE_ML_RUN_REOPENED_ENV)
    if value not in ("true", "false"):
        raise ValueError(
            f"{AUTOWARE_ML_RUN_REOPENED_ENV} must be 'true' or 'false' next to "
            f"{AUTOWARE_ML_RUN_ID_ENV}, got {value!r}."
        )
    return value == "true"


def generate_scratch_hydra_dir(
    working_dir: Path, experiment_name: str, started_at: datetime
) -> Path:
    """Return the Hydra output directory of a command that records no run.

    Args:
        working_dir: Root of the experiment outputs, ``working_dir`` of the config.
        experiment_name: Experiment name from :func:`generate_experiment_name`.
        started_at: Start of the command.

    Returns:
        ``<working_dir>/tasks/<experiment_name>/_hydra/<date>/<time>``, the directory
        ``default_task.yaml`` falls back to.
    """
    return (
        working_dir
        / "tasks"
        / experiment_name
        / "_hydra"
        / started_at.strftime("%Y-%m-%d")
        / started_at.strftime("%H-%M-%S")
    )


def generate_experiment_name(experiment_group_name: str, experiment_name: str) -> str:
    """Generate the experiment name of a config.

    The experiment is ``<experiment_group_name>/<experiment_name>``, the two bookkeeping keys
    every task config defines. It is the single key of the runs of a config: the experiment, the
    root of its run directories and the Hydra run directories all derive from it, so two configs
    that share both keys share one experiment, and the CLI, the entrypoints and deploy all land in
    the same place.

    Args:
        experiment_group_name: ``experiment_group_name`` of the config, such as
            ``centerpoint/T4Dataset-base-v1.0.0/t4dataset``.
        experiment_name: ``experiment_name`` of the config, the leaf naming the variant.

    Returns:
        The ``<experiment_group_name>/<experiment_name>`` experiment name.

    Raises:
        ValueError: If either part is empty.
    """
    group = experiment_group_name.strip("/")
    name = experiment_name.strip("/")
    if not group or not name:
        raise ValueError(
            "Both experiment_group_name and experiment_name must be non-empty, got "
            f"{experiment_group_name!r} and {experiment_name!r}."
        )
    return f"{group}/{name}"


def resolve_experiment_name(cfg: DictConfig) -> str:
    """Resolve the experiment name from a composed config.

    Args:
        cfg: Composed task config carrying ``experiment_group_name`` and ``experiment_name``.

    Returns:
        The experiment name built by :func:`generate_experiment_name`.

    Raises:
        ValueError: If the config does not define both keys, which every task config must.
    """
    missing = [
        key
        for key in ("experiment_group_name", "experiment_name")
        if key not in cfg or OmegaConf.is_missing(cfg, key)
    ]
    if missing:
        raise ValueError(
            f"The config does not define {missing}, so its experiment cannot be named. "
            "Every task config must set experiment_group_name and experiment_name."
        )
    return generate_experiment_name(str(cfg.experiment_group_name), str(cfg.experiment_name))


def generate_run_name(stage: str, experiment_name: str, experiment_uid: str) -> str:
    """Generate the name of one stage run.

    Args:
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        experiment_name: Experiment name from :func:`generate_experiment_name`.
        experiment_uid: ``experiment_uid`` of the config, a timestamp by default.

    Returns:
        ``<stage>_<experiment_name leaf>_<experiment_uid>``. The run lives inside its
        experiment, so only the leaf of the experiment name is repeated.
    """
    experiment_leaf = experiment_name.rsplit("/", 1)[-1]
    return f"{stage}_{experiment_leaf}_{experiment_uid}"


def build_run_tags(
    config_name: str,
    hydra_dir: Path,
    stage: str,
    artifact_dir: Path,
    extra_tags: Mapping[str, str],
) -> dict[str, str]:
    """Build the default run tag set.

    Args:
        config_name: User-facing config name.
        hydra_dir: Hydra output directory for the run.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        artifact_dir: Directory holding the files of the run.
        extra_tags: Lineage tags merged into the defaults, keys of ``LINEAGE_TAG_KEYS``.

    Returns:
        Tag dictionary attached to the run.

    Raises:
        ValueError: If ``extra_tags`` has a key that is not a lineage tag.
    """
    unknown = sorted(extra_tags.keys() - LINEAGE_TAG_KEYS)
    if unknown:
        raise ValueError(f"Run tags {unknown} are not lineage tags {sorted(LINEAGE_TAG_KEYS)}.")
    parts = config_name.split("/")
    tags = {
        "config_name": config_name,
        "task": parts[0] if len(parts) > 0 else "",
        "model": parts[1] if len(parts) > 1 else "",
        "config_variant": parts[-1] if parts else "",
        "stage": stage,
        "hydra_dir": str(hydra_dir),
        "artifact_dir": str(artifact_dir),
        "hostname": socket.gethostname(),
        "git_sha": get_git_sha(),
    }
    tags.update({key: str(value) for key, value in extra_tags.items()})
    return tags


def get_git_sha() -> str:
    """Return the current Git revision.

    Returns:
        Short Git SHA for the current repository state, or ``unknown`` when it
        cannot be resolved.
    """
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return result.stdout.strip()
    _logger.warning(
        "Could not resolve git SHA: %s. Provenance will be recorded as 'unknown'.",
        result.stderr.strip(),
    )
    return "unknown"


def write_run_metadata(work_dir: Path, metadata: dict[str, Any]) -> Path:
    """Persist run metadata into the chosen run-owned directory.

    Args:
        work_dir: Run-owned directory receiving the metadata file.
        metadata: Metadata payload to persist.

    Returns:
        Path to the written metadata file.
    """
    metadata_path = work_dir / RUN_METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata_path


def load_run_metadata(checkpoint_path: Path) -> dict[str, Any] | None:
    """Load run metadata associated with a checkpoint path.

    Args:
        checkpoint_path: Checkpoint path whose parent directories should be
            searched for run metadata.

    Returns:
        Parsed run metadata when present, otherwise ``None``.
    """
    for parent in checkpoint_path.parents:
        metadata_path = parent / RUN_METADATA_FILENAME
        if metadata_path.exists():
            return json.loads(metadata_path.read_text(encoding="utf-8"))
    return None


def build_source_checkpoint_metadata(
    checkpoint_paths: Sequence[Path],
) -> list[dict[str, str | None]]:
    """Return lineage metadata for all source checkpoint paths."""
    source_checkpoints = []
    for checkpoint_path in checkpoint_paths:
        metadata = load_run_metadata(checkpoint_path)
        source_checkpoints.append(
            {
                "checkpoint_path": str(checkpoint_path),
                "run_id": metadata.get("run_id") if metadata is not None else None,
                "experiment_name": metadata.get("experiment_name")
                if metadata is not None
                else None,
                "config_name": metadata.get("config_name") if metadata is not None else None,
                "stage": metadata.get("stage") if metadata is not None else None,
            }
        )
    return source_checkpoints


def resolve_deploy_lineage(
    checkpoint_paths: Sequence[Path],
) -> tuple[str | None, list[dict[str, str | None]]]:
    """Resolve the source checkpoint lineage of a deploy run.

    The deploy run belongs to the experiment of its own config, like every other stage. This
    only decides which source run it nests under.

    Args:
        checkpoint_paths: Checkpoints the deploy exports from.

    Returns:
        The parent run id, which is the source run when exactly one checkpoint carries run
        metadata and ``None`` otherwise, and the lineage metadata of every checkpoint.
    """
    source_checkpoints = build_source_checkpoint_metadata(checkpoint_paths)
    source_run_ids = [
        source["run_id"] for source in source_checkpoints if source["run_id"] is not None
    ]
    parent_run_id = source_run_ids[0] if len(source_run_ids) == 1 else None
    return parent_run_id, source_checkpoints


def resolve_parent_run_id(checkpoint_path: Path | None) -> str | None:
    """Resolve the run a follow-up stage nests under.

    Args:
        checkpoint_path: Checkpoint used by the current stage, if any.

    Returns:
        The run id recorded next to the checkpoint, or ``None`` without a checkpoint or
        without run metadata.
    """
    if checkpoint_path is None:
        return None
    metadata = load_run_metadata(checkpoint_path)
    if metadata is None:
        return None
    return metadata.get("run_id")


def build_run_metadata(
    run: RunContext,
    config_name: str,
    stage: str,
    extra_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the metadata persisted next to the files of a run.

    Args:
        run: The run.
        config_name: User-facing config name.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        extra_metadata: Stage-specific entries, such as the checkpoints a test or deploy reads.

    Returns:
        The metadata a later stage reads to find the run of a checkpoint.
    """
    return {
        "logger": run.logger,
        "run_id": run.run_id,
        "experiment_name": run.experiment_name,
        "config_name": config_name,
        "hydra_dir": str(run.hydra_dir),
        "artifact_dir": str(run.artifact_dir),
        "stage": stage,
        **extra_metadata,
    }


def write_run_records(
    cfg: DictConfig,
    run: RunContext,
    config_name: str,
    stage: str,
    extra_metadata: Mapping[str, Any] = MappingProxyType({}),
) -> None:
    """Persist what a run was made from into its directory.

    Writes the resolved config and the CLI overrides under ``config/`` and the run metadata next
    to them.

    Args:
        cfg: Hydra configuration.
        run: The run.
        config_name: User-facing config name.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        extra_metadata: Stage-specific metadata entries.
    """
    write_run_config_artifacts(cfg, run.artifact_dir)
    write_run_metadata(
        run.artifact_dir, build_run_metadata(run, config_name, stage, extra_metadata)
    )


def write_run_config_artifacts(cfg: DictConfig, artifact_dir: Path) -> None:
    """Persist the resolved Hydra config and CLI overrides into the run directory."""
    config_dir = artifact_dir / CONFIG_ARTIFACTS_DIRNAME
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "resolved.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )
    overrides = HydraConfig.get().overrides.task
    overrides_text = "\n".join(overrides)
    if overrides_text:
        overrides_text += "\n"
    (config_dir / "overrides.txt").write_text(overrides_text, encoding="utf-8")
