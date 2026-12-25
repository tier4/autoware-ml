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
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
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
_LABEL_FILE = "annotation/lidarseg/LIDAR_CONCAT.parquet"


@dataclass(frozen=True)
class _SampleData:
    """1.0 sample data record with the fields the generator reads."""

    token: str
    is_key_frame: bool = True
    filename: str = _CHANNEL_FILE
    frame_index: int | None = None
    sensor_token: str = "lidar"


@dataclass(frozen=True)
class _LidarSeg:
    """1.0 lidarseg record: one per labelled lidar frame, naming the file of its labels."""

    sample_data_token: str
    filename: str = _LABEL_FILE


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
        lidarseg: list[_LidarSeg] | None = None,
    ) -> None:
        self.sample_data = sample_data
        self.sample = sample or []
        self.sensor = sensor or []
        self.lidarseg = lidarseg or []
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


class TestT4RecordsGeneratorSelection(unittest.TestCase):
    def test_the_installed_devkit_decides_the_generator(self) -> None:
        """
        Input: the worker parameters of one scene, with a devkit that reads T4dataset 1.0 and
          with one that does not, and both generator classes replaced by recorders.
        Expected: the worker builds the 1.0 generator with a devkit that reads 1.0 and the 0.x
          generator otherwise, and returns the records of the generator it built.
        Check: the records returned and the generator built, in both cases.
        """

        def recorder(name: str, built: list[str]) -> type:
            class _Generator:
                def __init__(self, **kwargs: object) -> None:
                    built.append(name)

                def generate_dataset_records(self) -> list:
                    return []

                def mask_category_names(self) -> frozenset[str]:
                    return frozenset()

            return _Generator

        for reads_v1 in (True, False):
            with self.subTest(reads_v1=reads_v1):
                built: list[str] = []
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

                with (
                    mock.patch.object(t4dataset, "devkit_reads_t4dataset_v1", lambda: reads_v1),
                    mock.patch.object(t4dataset, "T4RecordsGenerator", recorder("0.x", built)),
                    mock.patch.object(t4dataset, "T4V1RecordsGenerator", recorder("1.0", built)),
                ):
                    records = t4dataset._apply_t4_records_generator(params).records

                self.assertEqual(records, [])
                self.assertEqual(built, ["1.0" if reads_v1 else "0.x"])


class TestT4V1RecordsGenerator(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scene_root = Path(tmp.name) / "scene"

    def test_only_the_samples_with_a_lidar_key_frame_are_annotated(self) -> None:
        """
        Input: four samples: the lidar frames of samples 0 and 2 are key frames, the one of
          sample 1 is a sweep and sample 3 has a camera frame only.
        Expected: the annotated samples are samples 0 and 2; the annotated sample before sample 2
          is sample 0, and sample 0 has none before it.
        """
        # Frames 0 and 2 are key frames, frame 1 is a sweep and frame 3 has no lidar frame at all
        devkit = _Devkit(
            sample_data=[_SampleData(f"sd{i}", is_key_frame=i != 1) for i in range(3)],
            sample=[_Sample(f"s{i}", {"LIDAR_CONCAT": f"sd{i}"}) for i in range(3)]
            + [_Sample("s3", {"CAM_FRONT": "cam"})],
        )
        generator = _generator(self.scene_root, devkit)

        annotated = generator._annotated_samples()

        self.assertEqual([sample.token for sample in annotated], ["s0", "s2"])
        # The previous annotated sample skips the sweep between the two key frames
        self.assertEqual(generator._previous_annotated_sample(annotated[1]).token, "s0")
        self.assertIsNone(generator._previous_annotated_sample(annotated[0]))

    def test_the_labelled_frames_come_from_the_lidarseg_table(self) -> None:
        """
        Input: three lidar frames and a lidarseg table with a record of frame 1 that names the
          label file of the channel and a record of frame 2 that names a 0.x mask file.
        Expected: the index of the labelled frames maps frames 1 and 2 to the file their record
          names, and has no entry of frame 0.
        """
        # A 1.0 scene names the label file of the channel on every labelled frame, a 0.x scene the
        # mask file of the frame
        devkit = _Devkit(
            sample_data=[_SampleData(f"sd{i}", frame_index=i) for i in range(3)],
            lidarseg=[_LidarSeg("sd1"), _LidarSeg("sd2", "lidarseg/annotation/a.bin")],
        )

        self.assertEqual(
            _generator(self.scene_root, devkit)._index_lidarseg(),
            {"sd1": _LABEL_FILE, "sd2": "lidarseg/annotation/a.bin"},
        )

    def test_several_lidarseg_records_of_a_frame_are_rejected(self) -> None:
        """
        Input: a lidarseg table with two records of the same lidar frame.
        Expected: a ValueError that says the frame has several lidarseg records.
        """
        devkit = _Devkit(sample_data=[_SampleData("sd1")], lidarseg=[_LidarSeg("sd1")] * 2)

        with self.assertRaisesRegex(ValueError, "several lidarseg records"):
            _generator(self.scene_root, devkit)._index_lidarseg()

    def test_a_scene_without_point_labels_has_no_labelled_frame(self) -> None:
        """
        Input: a scene of one lidar frame with an empty lidarseg table.
        Expected: the index of the labelled frames is empty.
        """
        generator = _generator(self.scene_root, _Devkit(sample_data=[_SampleData("sd0")]))

        self.assertEqual(generator._index_lidarseg(), {})

    def test_another_major_schema_version_is_rejected(self) -> None:
        """
        Input: a scene whose manifest states the schema version 2.0.0.
        Expected: reading the manifest raises a ValueError that names the unsupported version.
        """
        _write_manifest(self.scene_root, schema_version="2.0.0")

        with self.assertRaisesRegex(ValueError, "unsupported T4dataset schema version '2.0.0'"):
            _generator(self.scene_root, _Devkit(sample_data=[])).manifest

    def test_a_1_0_scene_without_boxes_has_no_instance_table(self) -> None:
        """
        Input: a scene with a 1.0.0 manifest, a category table of one category and no instance
          table.
        Expected: the box category index has no instance and names the category of its token.
        """
        _write_manifest(self.scene_root)
        (self.scene_root / "annotation").mkdir()
        (self.scene_root / "annotation" / "category.json").write_text(
            json.dumps([{"token": "c0", "name": "car"}])
        )
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))
        generator.box_annotation_dir = "annotation"

        self.assertEqual(generator._index_box_categories(), ({}, {"c0": "car"}))

    def test_a_0_x_scene_must_have_its_instance_table(self) -> None:
        """
        Input: a scene without a manifest, with an empty category table and no instance table.
        Expected: indexing the box categories raises a FileNotFoundError.
        """
        (self.scene_root / "annotation").mkdir(parents=True)
        (self.scene_root / "annotation" / "category.json").write_text("[]")
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))
        generator.box_annotation_dir = "annotation"

        with self.assertRaises(FileNotFoundError):
            generator._index_box_categories()

    def test_the_info_file_of_a_0_x_frame_is_read_from_its_table(self) -> None:
        """
        Input: a scene without a manifest whose sample data table gives frame 0 an info file
          name, frame 1 an empty one and frame 2 none.
        Expected: the lidar source file of frame 0 is its info file, and frames 1 and 2 have none.
        """
        (self.scene_root / "annotation").mkdir(parents=True)
        (self.scene_root / "annotation" / "sample_data.json").write_text(
            json.dumps(
                [
                    {"token": "sd0", "info_filename": "data/LIDAR_CONCAT/0.json"},
                    {"token": "sd1", "info_filename": ""},
                    {"token": "sd2"},
                ]
            )
        )
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))

        filenames = [generator._lidar_source_filename(_SampleData(f"sd{i}")) for i in range(3)]

        self.assertEqual(filenames, ["data/LIDAR_CONCAT/0.json", None, None])

    def test_a_1_0_frame_names_no_info_file(self) -> None:
        """
        Input: a scene with a 1.0.0 manifest and a lidar frame with a frame index.
        Expected: the frame has no lidar source file.
        """
        _write_manifest(self.scene_root)
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))

        self.assertIsNone(generator._lidar_source_filename(_SampleData("sd0", frame_index=0)))

    def test_the_sensor_record_is_its_own_calibration(self) -> None:
        """
        Input: a sensor table of one lidar and one camera with its camera parameters, and a
          camera frame that names the camera by its sensor token.
        Expected: the calibration record of the frame and the sensor record of that calibration
          are the sensor record of the camera, the camera parameters are the ones of that record,
          and the only lidar source is the lidar.
        Check: the identity of the records, the intrinsic, distortion, width and height, and the
          channel name, sensor token and translation of the lidar source.
        """
        camera = SimpleNamespace(
            intrinsic=np.eye(3).tolist(), distortion=[0.1, 0.2], width=2880, height=1860
        )
        sensors = [
            _Sensor("lidar", "LIDAR_CONCAT", SimpleNamespace(value="lidar")),
            _Sensor("camera", "CAM_FRONT", SimpleNamespace(value="camera"), camera=camera),
        ]
        devkit = _Devkit(sample_data=[], sensor=sensors)
        generator = _generator(self.scene_root, devkit)

        calibration = generator._calibration_record(_SampleData("cam", sensor_token="camera"))

        self.assertIs(calibration, sensors[1])
        self.assertIs(generator._sensor_record(calibration), sensors[1])
        self.assertEqual(
            generator._camera_parameters(_SampleData("cam"), calibration),
            (camera.intrinsic, camera.distortion, 2880, 1860),
        )
        (lidar_source,) = generator._extract_lidar_sources()
        self.assertEqual(lidar_source.channel_name, "LIDAR_CONCAT")
        self.assertEqual(lidar_source.sensor_token, "lidar")
        np.testing.assert_array_equal(lidar_source.translation, [1.0, 2.0, 3.0])

    def test_the_lidar_source_of_a_0_x_scene_keeps_its_0_x_sensor_token(self) -> None:
        """
        Input: a scene without a manifest whose calibrated sensor table maps the token
          calibrated-lidar to the sensor token sensor-lidar, and a devkit sensor record of the
          token calibrated-lidar.
        Expected: the lidar source of the scene carries the sensor token sensor-lidar.
        """
        # The source index files of a 0.x scene are keyed by the 0.x sensor token, while the 1.0
        # sensor record the devkit hands out carries the 0.x calibrated sensor token
        (self.scene_root / "annotation").mkdir(parents=True)
        (self.scene_root / "annotation" / "calibrated_sensor.json").write_text(
            json.dumps([{"token": "calibrated-lidar", "sensor_token": "sensor-lidar"}])
        )
        sensors = [_Sensor("calibrated-lidar", "LIDAR_FRONT", SimpleNamespace(value="lidar"))]
        generator = _generator(self.scene_root, _Devkit(sample_data=[], sensor=sensors))

        (lidar_source,) = generator._extract_lidar_sources()

        self.assertEqual(lidar_source.sensor_token, "sensor-lidar")

    def test_a_pack_beside_a_channel_file_is_not_looked_up(self) -> None:
        """
        Input: a scene with a t4pack of the lidar channel that holds one frame of 7 points,
          looked up with the path of the channel file and with the path of that 0.x frame.
        Expected: the channel file has no pack location, the 0.x frame is found in the pack.
        Check: the location of each lookup and the point count of the one found.
        """
        (self.scene_root / "data").mkdir(parents=True)
        write_test_pack(
            self.scene_root / "data" / "LIDAR_CONCAT.pack",
            {"00000.pcd.bin": random_lidar_frame(np.random.default_rng(0), 7)},
        )
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))
        generator._t4pack_indices = {}

        self.assertIsNone(generator._find_t4pack_frame(str(self.scene_root / _CHANNEL_FILE)))
        # A 0.x frame of the same scene is still found in the pack
        packed = generator._find_t4pack_frame(
            str(self.scene_root / "data/LIDAR_CONCAT/00000.pcd.bin")
        )
        self.assertIsNotNone(packed)
        self.assertEqual(packed.num_points, 7)

    def test_the_box_names_are_read_through_the_instance_table(self) -> None:
        """
        Input: a category table of car and bus and an instance table whose only instance i0 is a
          bus.
        Expected: the box category of i0 is bus, and the instance i1 raises a ValueError that
          says the table does not list it.
        """
        (self.scene_root / "annotation").mkdir(parents=True)
        (self.scene_root / "annotation" / "category.json").write_text(
            json.dumps([{"token": "c0", "name": "car"}, {"token": "c1", "name": "bus"}])
        )
        (self.scene_root / "annotation" / "instance.json").write_text(
            json.dumps([{"token": "i0", "category_token": "c1"}])
        )
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))
        generator.box_annotation_dir = "annotation"
        generator.box_category_tokens, generator.box_category_names = (
            generator._index_box_categories()
        )

        self.assertEqual(generator._box_category_name("i0"), "bus")
        with self.assertRaisesRegex(ValueError, "does not list the instance i1"):
            generator._box_category_name("i1")

    def test_the_points_of_a_frame_are_read_from_its_channel_file(self) -> None:
        """
        Input: a channel file of two frames of 4 and 6 points, and a lidar frame record that
          names the file with the frame index 1.
        Expected: the points read of the record are the second frame of the file, and the frame
          index of a sample data record is the one it carries.
        Check: the bytes of the points read, and the frame index of a record with the index 1.
        """
        rng = np.random.default_rng(0)
        frames = [random_channel_frame(rng, 4), random_channel_frame(rng, 6)]
        write_channel_file(self.scene_root / _CHANNEL_FILE, frames)
        generator = _generator(self.scene_root, _Devkit(sample_data=[]))
        lidar_frame = LidarFrameDataModel(
            lidar_frame_id="sd1",
            lidar_keyframe=True,
            lidar_sensor_id="lidar",
            lidar_sensor_channel_name="LIDAR_CONCAT",
            lidar_timestamp_seconds=0.0,
            lidar_pointcloud_relative_path=f"scene/{_CHANNEL_FILE}",
            lidar_pointcloud_source_relative_path=None,
            lidar_pointcloud_num_features=5,
            box3d_coordinate_to_ego_pose_matrix=np.eye(4),
            lidar_frame_ego_pose_to_global_matrix=np.eye(4),
            lidar_sensor_to_lidar_sweep_matrix=np.eye(4),
            box3d_coordinate_to_lidar_sensor_matrix=np.eye(4),
            lidar_pointcloud_semantic_mask_relative_path=None,
            lidar_pointcloud_frame_index=1,
        )

        self.assertEqual(generator._read_points(lidar_frame).tobytes(), frames[1].tobytes())
        self.assertEqual(generator._frame_index(_SampleData("sd1", frame_index=1)), 1)
