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
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from autoware_ml.loggers.run import (
    build_run_tags,
    generate_experiment_name,
    generate_run_name,
    load_run_metadata,
    resolve_experiment_name,
    resolve_parent_run_id,
    write_run_metadata,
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
            extra_tags={"checkpoint_path": "/tmp/model.ckpt"},
        )

        assert tags["config_name"] == SAMPLE_CONFIG_NAME
        assert tags["task"] == "calibration_status"
        assert tags["model"] == "calibration_status_classifier"
        assert tags["config_variant"] == "resnet18_t4dataset"
        assert tags["stage"] == "deploy"
        assert tags["hydra_dir"] == str(work_dir)
        assert tags["checkpoint_path"] == "/tmp/model.ckpt"
        assert "hostname" in tags
        assert "git_sha" in tags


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
