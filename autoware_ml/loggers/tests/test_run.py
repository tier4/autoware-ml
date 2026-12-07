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

"""Tests for the run bookkeeping shared by every experiment logger."""

import json
import unittest
from datetime import datetime
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from autoware_ml.builders.tests.conftest import HydraRuntime
from autoware_ml.loggers.run import (
    LINEAGE_TAG_KEYS,
    RUN_METADATA_FILENAME,
    RUN_TAG_KEYS,
    RunContext,
    build_run_tags,
    generate_experiment_name,
    generate_run_name,
    generate_scratch_hydra_dir,
    load_run_metadata,
    resolve_experiment_name,
    resolve_parent_run_id,
    write_run_metadata,
    write_run_records,
)

SAMPLE_CONFIG_NAME = "calibration_status/calibration_status_classifier/resnet18_t4dataset"
SAMPLE_EXPERIMENT_GROUP_NAME = "calibration_status/T4Dataset-base-v1.0.0/t4dataset"
SAMPLE_EXPERIMENT_LEAF = "resnet18_t4dataset"
SAMPLE_EXPERIMENT_NAME = f"{SAMPLE_EXPERIMENT_GROUP_NAME}/{SAMPLE_EXPERIMENT_LEAF}"
SAMPLE_EXPERIMENT_UID = "2026.03.17.09.00.00"
SAMPLE_RUN_NAME = f"train_{SAMPLE_EXPERIMENT_LEAF}_{SAMPLE_EXPERIMENT_UID}"


class TestExperimentNaming:
    """Tests for the single experiment and run naming functions."""

    def test_generate_experiment_name_joins_group_and_name(self) -> None:
        name = generate_experiment_name(SAMPLE_EXPERIMENT_GROUP_NAME, SAMPLE_EXPERIMENT_LEAF)

        assert name == SAMPLE_EXPERIMENT_NAME

    def test_generate_experiment_name_keeps_slashes_and_trims_edges(self) -> None:
        name = generate_experiment_name("centerpoint/t4_v2/", "/base")

        assert name == "centerpoint/t4_v2/base"

    @pytest.mark.parametrize("group,name", [("", "base"), ("centerpoint/t4_v2", ""), ("/", "x")])
    def test_generate_experiment_name_rejects_empty_parts(self, group: str, name: str) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            generate_experiment_name(group, name)

    def test_resolve_experiment_name_reads_the_config_keys(self) -> None:
        cfg = OmegaConf.create(
            {
                "experiment_group_name": SAMPLE_EXPERIMENT_GROUP_NAME,
                "experiment_name": SAMPLE_EXPERIMENT_LEAF,
            }
        )

        assert resolve_experiment_name(cfg) == SAMPLE_EXPERIMENT_NAME

    @pytest.mark.parametrize(
        "cfg",
        [
            {"experiment_name": "base"},
            {"experiment_group_name": "???", "experiment_name": "base"},
            {"experiment_group_name": "centerpoint", "experiment_name": "???"},
        ],
    )
    def test_resolve_experiment_name_rejects_a_config_without_both_keys(self, cfg: dict) -> None:
        with pytest.raises(ValueError, match="experiment_group_name"):
            resolve_experiment_name(OmegaConf.create(cfg))

    def test_generate_run_name_uses_stage_leaf_and_uid(self) -> None:
        run_name = generate_run_name("train", SAMPLE_EXPERIMENT_NAME, SAMPLE_EXPERIMENT_UID)

        assert run_name == SAMPLE_RUN_NAME


class TestRunMetadata:
    """Tests for persisted run metadata."""

    def test_write_and_load_run_metadata(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "mlruns" / "task" / "model" / "config" / "run_id" / "artifacts"
        checkpoints_dir = work_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True)
        checkpoint_path = checkpoints_dir / "best.ckpt"
        checkpoint_path.write_text("", encoding="utf-8")

        metadata = {"run_id": "abc123", "experiment_name": "task_model_config"}
        write_run_metadata(work_dir, metadata)

        assert load_run_metadata(checkpoint_path) == metadata


class TestRunTags:
    """Tests for run tag generation."""

    def test_build_run_tags(self, tmp_path: Path) -> None:
        work_dir = (
            tmp_path
            / "mlruns"
            / "calibration_status"
            / "calibration_status_classifier"
            / "resnet18_t4dataset"
            / "2026-03-17"
            / "09-00-00"
        )
        work_dir.mkdir(parents=True)

        tags = build_run_tags(
            SAMPLE_CONFIG_NAME,
            work_dir,
            "deploy",
            artifact_dir=tmp_path / "run",
            extra_tags={"checkpoint_path": "/tmp/model.ckpt"},
        )

        assert tags["config_name"] == SAMPLE_CONFIG_NAME
        assert tags["task"] == "calibration_status"
        assert tags["model"] == "calibration_status_classifier"
        assert tags["config_variant"] == "resnet18_t4dataset"
        assert tags["stage"] == "deploy"
        assert tags["hydra_dir"] == str(work_dir)
        assert tags["artifact_dir"] == str(tmp_path / "run")
        assert tags["checkpoint_path"] == "/tmp/model.ckpt"
        assert "hostname" in tags
        assert "git_sha" in tags
        assert tags.keys() == RUN_TAG_KEYS | {"checkpoint_path"}


class TestLineageTags(unittest.TestCase):
    """The tags a stage adds are the lineage tags the config cannot set."""

    def test_tag_that_is_not_a_lineage_tag_is_refused(self) -> None:
        """
        Input: run tags built with the extra tag ``owner``, which is not in
            ``LINEAGE_TAG_KEYS``.
        Expected: the tag is refused, so the config is refused every tag a stage can add.
        Check: a ValueError naming the tag.
        """
        with self.assertRaisesRegex(ValueError, "owner"):
            build_run_tags(
                SAMPLE_CONFIG_NAME,
                Path("hydra"),
                "deploy",
                artifact_dir=Path("run"),
                extra_tags={"owner": "alice"},
            )

    def test_lineage_tags_are_accepted(self) -> None:
        """
        Input: run tags built with every lineage tag.
        Expected: the lineage tags join the default tags.
        Check: the keys of the built tags.
        """
        tags = build_run_tags(
            SAMPLE_CONFIG_NAME,
            Path("hydra"),
            "deploy",
            artifact_dir=Path("run"),
            extra_tags=dict.fromkeys(LINEAGE_TAG_KEYS, "x"),
        )

        self.assertEqual(tags.keys(), RUN_TAG_KEYS | LINEAGE_TAG_KEYS)


class TestRunRecords:
    """Tests for the records a stage writes into the directory of its run."""

    def test_config_overrides_and_metadata_are_persisted_in_the_artifact_dir(
        self, tmp_path: Path, hydra_runtime: HydraRuntime
    ) -> None:
        """
        Input: a test run with the extra metadata the test entrypoint passes.
        Expected: ``config/resolved.yaml`` holds the resolved config, ``config/overrides.txt``
            the Hydra task overrides one per line, and ``run_metadata.json`` the run identity,
            its logger, the stage and the extra metadata.
        Check: the three files.
        """
        run = RunContext(
            logger="mlflow",
            experiment_name=SAMPLE_EXPERIMENT_NAME,
            run_id="0123456789abcdef",
            run_name=SAMPLE_RUN_NAME,
            tags={},
            artifact_dir=tmp_path / "run",
            hydra_dir=hydra_runtime.work_dir,
            reopened=False,
        )
        cfg = OmegaConf.create({"trainer": {"max_epochs": 1}, "doubled": "${trainer.max_epochs}"})

        write_run_records(
            cfg,
            run,
            SAMPLE_CONFIG_NAME,
            stage="test",
            extra_metadata={"source_run_id": "parent-run", "checkpoint_path": "/ckpt/best.ckpt"},
        )

        assert OmegaConf.load(run.config_dir / "resolved.yaml").doubled == 1
        overrides = (run.config_dir / "overrides.txt").read_text(encoding="utf-8")
        assert overrides == "\n".join(hydra_runtime.overrides) + "\n"
        metadata = json.loads((run.artifact_dir / RUN_METADATA_FILENAME).read_text("utf-8"))
        assert metadata == {
            "logger": "mlflow",
            "run_id": "0123456789abcdef",
            "experiment_name": SAMPLE_EXPERIMENT_NAME,
            "config_name": SAMPLE_CONFIG_NAME,
            "hydra_dir": str(hydra_runtime.work_dir),
            "artifact_dir": str(run.artifact_dir),
            "stage": "test",
            "source_run_id": "parent-run",
            "checkpoint_path": "/ckpt/best.ckpt",
        }

    def test_scratch_hydra_dir_is_dated_under_the_experiment(self, tmp_path: Path) -> None:
        """
        Test that a command without a run keeps its Hydra output under the working directory.

        Input: A working directory, an experiment and a start time.
        Expected: A directory dated by the start time under the experiment in ``tasks``.
        Check: The full path of the directory.
        """
        hydra_dir = generate_scratch_hydra_dir(
            tmp_path, SAMPLE_EXPERIMENT_NAME, datetime(2026, 3, 17, 9)
        )

        assert hydra_dir == (
            tmp_path / "tasks" / SAMPLE_EXPERIMENT_NAME / "_hydra" / "2026-03-17" / "09-00-00"
        )


def _train_checkpoint(tmp_path: Path, config_name: str, with_metadata: bool = True) -> Path:
    run_dir = tmp_path / "run"
    checkpoint_path = run_dir / "artifacts" / "checkpoints" / "best.ckpt"
    checkpoint_path.parent.mkdir(parents=True)
    if with_metadata:
        (run_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "run_id": "train-run",
                    "experiment_name": "ptv3_det3d_seg3d/t4_v2/base/voxel012",
                    "config_name": config_name,
                    "stage": "train",
                }
            ),
            encoding="utf-8",
        )
    return checkpoint_path


class TestParentRun:
    """Tests for the parent run a follow-up stage nests under."""

    def test_resolve_parent_run_id_reads_the_run_next_to_the_checkpoint(
        self, tmp_path: Path
    ) -> None:
        checkpoint = _train_checkpoint(tmp_path, "multi/ptv3/voxel012")

        assert resolve_parent_run_id(checkpoint) == "train-run"

    def test_resolve_parent_run_id_is_none_without_checkpoint_or_metadata(
        self, tmp_path: Path
    ) -> None:
        checkpoint = _train_checkpoint(tmp_path, "multi/ptv3/voxel012", with_metadata=False)

        assert resolve_parent_run_id(None) is None
        assert resolve_parent_run_id(checkpoint) is None
