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

A run is one train, test or deploy invocation of a task config. The names of its experiment and
of the run, its tags, the records written into its directory and the lineage between runs do not
depend on the experiment logger that records it.
"""

import json
import logging
import socket
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

RUN_METADATA_FILENAME = "run_metadata.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ARTIFACTS_DIRNAME = "config"
AUTOWARE_ML_RUN_ID_ENV = "AUTOWARE_ML_RUN_ID"
AUTOWARE_ML_HYDRA_RUN_DIR_ENV = "AUTOWARE_ML_HYDRA_RUN_DIR"

_logger = logging.getLogger(__name__)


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
    artifact_dir: Path | None = None,
    extra_tags: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build the default run tag set.

    Args:
        config_name: User-facing config name.
        hydra_dir: Hydra output directory for the run.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        artifact_dir: Optional artifact directory for the run.
        extra_tags: Additional user-provided tags merged into the defaults.

    Returns:
        Tag dictionary attached to the run.
    """
    parts = config_name.split("/")
    tags = {
        "config_name": config_name,
        "task": parts[0] if len(parts) > 0 else "",
        "model": parts[1] if len(parts) > 1 else "",
        "config_variant": parts[-1] if parts else "",
        "stage": stage,
        "hydra_dir": str(hydra_dir),
        "hostname": socket.gethostname(),
        "git_sha": get_git_sha(),
    }
    if artifact_dir is not None:
        tags["artifact_dir"] = str(artifact_dir)
    if extra_tags:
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
