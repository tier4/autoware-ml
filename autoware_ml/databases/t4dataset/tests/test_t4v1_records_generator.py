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


"""Tests for what the T4dataset 1.0 records generator reads differently from the 0.x one.

The generator is built without loading a scene, as the t4pack lookup tests do: each test sets
the state the method under test reads. Its devkit is a stub of the 1.0 tables, so the tests run
with any t4-devkit installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyquaternion import Quaternion

from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDataModel
from autoware_ml.databases.t4channel.tests.channel_file_fixtures import (
    random_channel_frame,
    write_channel_file,
)
from autoware_ml.databases.t4dataset import t4dataset
from autoware_ml.databases.t4dataset.t4v1_records_generator import T4V1RecordsGenerator
from autoware_ml.databases.t4pack.tests.t4pack_fixtures import random_lidar_frame, write_test_pack
from autoware_ml.types.sensor import LidarChannel

_CHANNEL_FILE = "data/LIDAR_CONCAT/LIDAR_CONCAT.parquet"


@dataclass(frozen=True)
class _SampleData:
    """1.0 sample data record with the fields the generator reads."""

    token: str
    is_key_frame: bool = True
    filename: str = _CHANNEL_FILE
    frame_index: int | None = None
    sensor_token: str = "lidar"


@dataclass(frozen=True)
class _Sample:
    """1.0 sample record: one per frame of the recording."""

    token: str
    data: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Sensor:
    """1.0 sensor record, which carries its own calibration."""

    token: str
    channel: str
    modality: SimpleNamespace
    translation: np.ndarray = field(default_factory=lambda: np.array([1.0, 2.0, 3.0]))
    rotation: Quaternion = Quaternion()
    camera: SimpleNamespace | None = None


class _Devkit:
    """Devkit stub over the 1.0 tables of one scene."""

    def __init__(
        self,
        sample_data: list[_SampleData],
        sample: list[_Sample] | None = None,
        sensor: list[_Sensor] | None = None,
    ) -> None:
        self.sample_data = sample_data
        self.sample = sample or []
        self.sensor = sensor or []
        self._tables = {
            "sample_data": {record.token: record for record in sample_data},
            "sensor": {record.token: record for record in self.sensor},
        }

    def get(self, schema: str, token: str) -> _SampleData | _Sensor:
        return self._tables[schema][token]


def _generator(scene_root: Path, devkit: _Devkit) -> T4V1RecordsGenerator:
    """Generator over a scene directory and a devkit stub, without loading a scene."""
    scene_root.mkdir(parents=True, exist_ok=True)
    generator = T4V1RecordsGenerator.__new__(T4V1RecordsGenerator)
    generator.database_root_path = scene_root.parent
    generator.scene_root_path = scene_root
    generator.scenario_data = ScenarioData(
        dataset_params=DatasetParams(dataset_name="db", sample_steps=1),
        scenario_id="scene",
        scenario_version="1",
    )
    generator.lidar_channel = LidarChannel.LIDAR_CONCAT
    generator.lidar_pointcloud_num_features = 5
    generator.t4_devkit_dataset = devkit
    return generator


def _write_manifest(scene_root: Path, schema_version: str = "1.0.0") -> None:
    scene_root.mkdir(parents=True, exist_ok=True)
    (scene_root / "manifest.json").write_text(json.dumps({"schema_version": schema_version}))


@pytest.mark.parametrize("reads_v1", [True, False])
def test_the_installed_devkit_decides_the_generator(
    monkeypatch: pytest.MonkeyPatch, reads_v1: bool
) -> None:
    built = []

    def recorder(name: str) -> type:
        class _Generator:
            def __init__(self, **kwargs: object) -> None:
                built.append(name)

            def generate_dataset_records(self) -> list:
                return []

            def mask_category_names(self) -> frozenset[str]:
                return frozenset()

        return _Generator

    monkeypatch.setattr(t4dataset, "devkit_reads_t4dataset_v1", lambda: reads_v1)
    monkeypatch.setattr(t4dataset, "T4RecordsGenerator", recorder("0.x"))
    monkeypatch.setattr(t4dataset, "T4V1RecordsGenerator", recorder("1.0"))
    params = t4dataset.T4RecordsGeneratorWorkerParams(
        database_root_path="/data",
        scenario_data=ScenarioData(
            dataset_params=DatasetParams(dataset_name="db", sample_steps=1),
            scenario_id="scene",
            scenario_version="1",
        ),
        lidar_channel=LidarChannel.LIDAR_CONCAT,
        lidar_pointcloud_num_features=5,
        box_annotation_dir="annotation",
        box3d_pipelines=[],
    )

    assert t4dataset._apply_t4_records_generator(params).records == []
    assert built == ["1.0" if reads_v1 else "0.x"]


def test_only_the_samples_with_a_lidar_key_frame_are_annotated(tmp_path: Path) -> None:
    # Frames 0 and 2 are key frames, frame 1 is a sweep and frame 3 has no lidar frame at all
    devkit = _Devkit(
        sample_data=[_SampleData(f"sd{i}", is_key_frame=i != 1) for i in range(3)],
        sample=[_Sample(f"s{i}", {"LIDAR_CONCAT": f"sd{i}"}) for i in range(3)]
        + [_Sample("s3", {"CAM_FRONT": "cam"})],
    )
    generator = _generator(tmp_path / "scene", devkit)

    annotated = generator._annotated_samples()

    assert [sample.token for sample in annotated] == ["s0", "s2"]
    # The previous annotated sample skips the sweep between the two key frames
    assert generator._previous_annotated_sample(annotated[1]).token == "s0"
    assert generator._previous_annotated_sample(annotated[0]) is None


def test_the_labelled_frames_of_a_1_0_scene_come_from_the_label_column(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    _write_manifest(scene_root)
    rng = np.random.default_rng(0)
    write_channel_file(
        scene_root / _CHANNEL_FILE,
        [random_channel_frame(rng, 3) for _ in range(3)],
        labels=[None, [1, 2, 3], None],
    )
    devkit = _Devkit(
        sample_data=[_SampleData(f"sd{i}", frame_index=i) for i in range(3)]
        # A camera frame of the scene is not a lidar channel file
        + [_SampleData("cam", filename="data/CAM_FRONT/CAM_FRONT.mp4", frame_index=0)]
    )

    assert _generator(scene_root, devkit)._index_lidarseg() == {"sd1": _CHANNEL_FILE}


def test_the_labelled_frames_of_a_0_x_scene_come_from_the_lidarseg_table(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    (scene_root / "annotation").mkdir(parents=True)
    records = [{"sample_data_token": "sd1", "filename": "lidarseg/annotation/a.bin"}]
    (scene_root / "annotation" / "lidarseg.json").write_text(json.dumps(records))
    generator = _generator(scene_root, _Devkit(sample_data=[_SampleData("sd1")]))

    assert generator._index_lidarseg() == {"sd1": "lidarseg/annotation/a.bin"}

    (scene_root / "annotation" / "lidarseg.json").write_text(json.dumps(records * 2))
    with pytest.raises(ValueError, match="several lidarseg records"):
        _generator(scene_root, _Devkit(sample_data=[]))._index_lidarseg()


def test_a_0_x_scene_without_point_labels_has_no_labelled_frame(tmp_path: Path) -> None:
    generator = _generator(tmp_path / "scene", _Devkit(sample_data=[_SampleData("sd0")]))

    assert generator._index_lidarseg() == {}


def test_another_major_schema_version_is_rejected(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    _write_manifest(scene_root, schema_version="2.0.0")

    with pytest.raises(ValueError, match="unsupported T4dataset schema version '2.0.0'"):
        _generator(scene_root, _Devkit(sample_data=[])).manifest


def test_a_1_0_scene_without_boxes_has_no_instance_table(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    _write_manifest(scene_root)
    (scene_root / "annotation").mkdir()
    (scene_root / "annotation" / "category.json").write_text(
        json.dumps([{"token": "c0", "name": "car"}])
    )
    generator = _generator(scene_root, _Devkit(sample_data=[]))
    generator.box_annotation_dir = "annotation"

    assert generator._index_box_categories() == ({}, {"c0": "car"})


def test_a_0_x_scene_must_have_its_instance_table(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    (scene_root / "annotation").mkdir(parents=True)
    (scene_root / "annotation" / "category.json").write_text("[]")
    generator = _generator(scene_root, _Devkit(sample_data=[]))
    generator.box_annotation_dir = "annotation"

    with pytest.raises(FileNotFoundError):
        generator._index_box_categories()


def test_the_info_file_of_a_0_x_frame_is_read_from_its_table(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    (scene_root / "annotation").mkdir(parents=True)
    (scene_root / "annotation" / "sample_data.json").write_text(
        json.dumps(
            [
                {"token": "sd0", "info_filename": "data/LIDAR_CONCAT/0.json"},
                {"token": "sd1", "info_filename": ""},
                {"token": "sd2"},
            ]
        )
    )
    generator = _generator(scene_root, _Devkit(sample_data=[]))

    filenames = [generator._lidar_source_filename(_SampleData(f"sd{i}")) for i in range(3)]

    assert filenames == ["data/LIDAR_CONCAT/0.json", None, None]


def test_a_1_0_frame_names_no_info_file(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    _write_manifest(scene_root)
    generator = _generator(scene_root, _Devkit(sample_data=[]))

    assert generator._lidar_source_filename(_SampleData("sd0", frame_index=0)) is None


def test_the_sensor_record_is_its_own_calibration(tmp_path: Path) -> None:
    camera = SimpleNamespace(
        intrinsic=np.eye(3).tolist(), distortion=[0.1, 0.2], width=2880, height=1860
    )
    sensors = [
        _Sensor("lidar", "LIDAR_CONCAT", SimpleNamespace(value="lidar")),
        _Sensor("camera", "CAM_FRONT", SimpleNamespace(value="camera"), camera=camera),
    ]
    devkit = _Devkit(sample_data=[], sensor=sensors)
    generator = _generator(tmp_path / "scene", devkit)

    calibration = generator._calibration_record(_SampleData("cam", sensor_token="camera"))

    assert calibration is sensors[1] and generator._sensor_record(calibration) is sensors[1]
    assert generator._camera_parameters(_SampleData("cam"), calibration) == (
        camera.intrinsic,
        camera.distortion,
        2880,
        1860,
    )
    (lidar_source,) = generator._extract_lidar_sources()
    assert lidar_source.channel_name == "LIDAR_CONCAT"
    assert lidar_source.sensor_token == "lidar"
    assert np.array_equal(lidar_source.translation, [1.0, 2.0, 3.0])


def test_the_lidar_source_of_a_0_x_scene_keeps_its_0_x_sensor_token(tmp_path: Path) -> None:
    # The source index files of a 0.x scene are keyed by the 0.x sensor token, while the 1.0
    # sensor record the devkit hands out carries the 0.x calibrated sensor token
    scene_root = tmp_path / "scene"
    (scene_root / "annotation").mkdir(parents=True)
    (scene_root / "annotation" / "calibrated_sensor.json").write_text(
        json.dumps([{"token": "calibrated-lidar", "sensor_token": "sensor-lidar"}])
    )
    sensors = [_Sensor("calibrated-lidar", "LIDAR_FRONT", SimpleNamespace(value="lidar"))]
    generator = _generator(scene_root, _Devkit(sample_data=[], sensor=sensors))

    (lidar_source,) = generator._extract_lidar_sources()

    assert lidar_source.sensor_token == "sensor-lidar"


def test_a_pack_beside_a_channel_file_is_not_looked_up(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    (scene_root / "data").mkdir(parents=True)
    write_test_pack(
        scene_root / "data" / "LIDAR_CONCAT.pack",
        {"00000.pcd.bin": random_lidar_frame(np.random.default_rng(0), 7)},
    )
    generator = _generator(scene_root, _Devkit(sample_data=[]))
    generator._t4pack_indices = {}

    assert generator._find_t4pack_frame(str(scene_root / _CHANNEL_FILE)) is None
    # A 0.x frame of the same scene is still found in the pack
    packed = generator._find_t4pack_frame(str(scene_root / "data/LIDAR_CONCAT/00000.pcd.bin"))
    assert packed is not None and packed.num_points == 7


def test_the_box_names_are_read_through_the_instance_table(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    (scene_root / "annotation").mkdir(parents=True)
    (scene_root / "annotation" / "category.json").write_text(
        json.dumps([{"token": "c0", "name": "car"}, {"token": "c1", "name": "bus"}])
    )
    (scene_root / "annotation" / "instance.json").write_text(
        json.dumps([{"token": "i0", "category_token": "c1"}])
    )
    generator = _generator(scene_root, _Devkit(sample_data=[]))
    generator.box_annotation_dir = "annotation"
    generator.box_category_tokens, generator.box_category_names = generator._index_box_categories()

    assert generator._box_category_name("i0") == "bus"
    with pytest.raises(ValueError, match="does not list the instance i1"):
        generator._box_category_name("i1")


def test_the_points_of_a_frame_are_read_from_its_channel_file(tmp_path: Path) -> None:
    scene_root = tmp_path / "scene"
    rng = np.random.default_rng(0)
    frames = [random_channel_frame(rng, 4), random_channel_frame(rng, 6)]
    write_channel_file(scene_root / _CHANNEL_FILE, frames)
    generator = _generator(scene_root, _Devkit(sample_data=[]))
    lidar_frame = LidarFrameDataModel(
        lidar_frame_id="sd1",
        lidar_keyframe=True,
        lidar_sensor_id="lidar",
        lidar_sensor_channel_name="LIDAR_CONCAT",
        lidar_timestamp_seconds=0.0,
        lidar_pointcloud_relative_path=f"scene/{_CHANNEL_FILE}",
        lidar_pointcloud_source_relative_path=None,
        lidar_pointcloud_num_features=5,
        lidar_sensor_to_ego_pose_matrix=np.eye(4),
        lidar_frame_ego_pose_to_global_matrix=np.eye(4),
        lidar_sensor_to_lidar_sweep_matrix=np.eye(4),
        lidar_pointcloud_semantic_mask_relative_path=None,
        lidar_pointcloud_frame_index=1,
    )

    assert generator._read_points(lidar_frame).tobytes() == frames[1].tobytes()
    assert generator._frame_index(_SampleData("sd1", frame_index=1)) == 1
