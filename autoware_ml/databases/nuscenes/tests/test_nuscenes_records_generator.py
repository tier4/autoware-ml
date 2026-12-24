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

"""Unit tests for the nuScenes records generator, built over a one-scene devkit stub."""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from typing import Any
from unittest.mock import patch

import numpy as np
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

from autoware_ml.databases.nuscenes import nuscenes_records_generator
from autoware_ml.databases.nuscenes.nuscenes_records_generator import NuScenesRecordsGenerator
from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.frame_basic_metadata import FrameBasicMetadata
from autoware_ml.databases.t4dataset.t4sample_records import T4SampleRecord
from autoware_ml.types.spatial import CoordinateSystem

_DATASET_NAME = "nuscenes"
_VERSION = "v1.0-mini"
_SCENE_NAME = "scene-0061"
_SCENE_TOKEN = "scene_token"
_FIRST_SAMPLE_TOKEN = "sample0"
_SECOND_SAMPLE_TOKEN = "sample1"
_DATAROOT = "/data/nuscenes"


class _SceneDevkit:
    """Devkit stub with one scene of two chained samples, as the generator walks them."""

    def __init__(self) -> None:
        self.scene = [
            {"token": _SCENE_TOKEN, "name": _SCENE_NAME, "first_sample_token": _FIRST_SAMPLE_TOKEN}
        ]
        self._samples = {
            _FIRST_SAMPLE_TOKEN: {
                "token": _FIRST_SAMPLE_TOKEN,
                "timestamp": 1_500_000,
                "next": _SECOND_SAMPLE_TOKEN,
            },
            _SECOND_SAMPLE_TOKEN: {
                "token": _SECOND_SAMPLE_TOKEN,
                "timestamp": 2_000_000,
                "next": "",
            },
        }

        self.dataroot = _DATAROOT
        self.table_names = ["sample", "lidarseg"]
        self._lidarseg = {
            _FIRST_SAMPLE_TOKEN: {"filename": "lidarseg/v1.0-mini/first_lidar_token.bin"}
        }

    def get(self, table_name: str, token: str) -> Mapping[str, Any]:
        if table_name == "sample":
            return self._samples[token]
        if table_name == "lidarseg":
            return self._lidarseg[token]
        raise KeyError(table_name)

    def get_sample_data_path(self, token: str) -> str:
        """Resolve a file under the dataroot, as the devkit does."""
        return f"{self.dataroot}/samples/LIDAR_TOP/{token}.pcd.bin"


class TestNuScenesRecordsGenerator(unittest.TestCase):
    """The generator builds complete frame metadata for every nuScenes sample."""

    def setUp(self) -> None:
        """Replace the devkit with the one-scene stub and build the generator over it."""
        self.devkit = _SceneDevkit()
        devkit_patch = patch.object(
            nuscenes_records_generator,
            "NuScenes",
            lambda version, dataroot, verbose: self.devkit,
        )
        devkit_patch.start()
        self.addCleanup(devkit_patch.stop)
        self.generator = NuScenesRecordsGenerator(
            database_root_path="/data/nuscenes",
            scenario_data=ScenarioData(
                dataset_params=DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1),
                scenario_id=_SCENE_NAME,
                scenario_version=_VERSION,
            ),
            lidar_pointcloud_num_features=5,
            box3d_pipelines=[],
            box3d_coordinate=CoordinateSystem.LIDAR_FORWARD,
        )

    def test_walks_the_samples_of_the_scene_in_order(self) -> None:
        """Test that the scene record is found by name and its samples are chained by `next`."""
        self.assertEqual(self.generator.scene_record["name"], _SCENE_NAME)
        self.assertEqual(
            list(self.generator.sample_tokens), [_FIRST_SAMPLE_TOKEN, _SECOND_SAMPLE_TOKEN]
        )

    def test_basic_metadata_is_complete_and_flags_cones_and_barriers_as_annotated(self) -> None:
        """
        Test that the basic metadata validates under the strict, required-field schema, with the
        traffic cone / barrier flag set since nuScenes annotates both in every scene. The field
        has no default, so leaving it out would raise a ValidationError on every sample.
        """
        sample = self.devkit.get("sample", _SECOND_SAMPLE_TOKEN)

        metadata = self.generator._extract_sample_basic_metadata(sample, sample_index=1)

        self.assertIsInstance(metadata, FrameBasicMetadata)
        self.assertEqual(
            metadata,
            FrameBasicMetadata(
                scenario_id=_SCENE_NAME,
                sample_id=_SECOND_SAMPLE_TOKEN,
                sample_index=1,
                timestamp_seconds=2.0,
                scenario_name=_SCENE_NAME,
                location=None,
                vehicle_type=None,
                traffic_cone_barrier_bbox_status=True,
                box3d_coordinate=CoordinateSystem.LIDAR_FORWARD.name,
            ),
        )

    def test_stored_paths_are_relative_to_the_database_root(self) -> None:
        """
        Test that the paths the devkit resolves under the dataroot are stored relative to it,
        so the records stay valid when the database is mounted under another root and the
        datamodule joins them back onto its own root.
        """
        resolved = self.devkit.get_sample_data_path(_FIRST_SAMPLE_TOKEN)

        self.assertEqual(
            self.generator.relative_to_database_root(resolved),
            f"samples/LIDAR_TOP/{_FIRST_SAMPLE_TOKEN}.pcd.bin",
        )
        self.assertEqual(
            self.generator._extract_lidar_pointcloud_semantic_mask_path(_FIRST_SAMPLE_TOKEN),
            "lidarseg/v1.0-mini/first_lidar_token.bin",
        )

    def test_a_path_outside_the_database_root_is_rejected(self) -> None:
        """Test that a file the devkit resolves elsewhere cannot be stored relative to the root."""
        with self.assertRaisesRegex(ValueError, "does not lie under the database root"):
            self.generator.relative_to_database_root("/elsewhere/samples/LIDAR_TOP/x.pcd.bin")

    def test_unknown_scene_is_rejected(self) -> None:
        """Test that a scenario naming a scene the version does not hold is an error."""
        with self.assertRaisesRegex(ValueError, "not found"):
            NuScenesRecordsGenerator(
                database_root_path="/data/nuscenes",
                scenario_data=ScenarioData(
                    dataset_params=DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1),
                    scenario_id="scene-9999",
                    scenario_version=_VERSION,
                ),
                lidar_pointcloud_num_features=5,
                box3d_pipelines=[],
                box3d_coordinate=CoordinateSystem.LIDAR_FORWARD,
            )

    def test_a_frame_the_records_cannot_be_kept_in_is_rejected(self) -> None:
        """
        Input: a generator asked to keep its records in the sensor frame of the lidar files,
        with y forward, and one asked for the global frame.
        Expected: both raise, the records are kept with x forward, about the lidar or in the
        ego frame.
        """
        for box3d_coordinate in (CoordinateSystem.LIDAR_COMMON, CoordinateSystem.GLOBAL):
            with (
                self.subTest(box3d_coordinate=box3d_coordinate),
                self.assertRaisesRegex(ValueError, "kept in one of"),
            ):
                NuScenesRecordsGenerator(
                    database_root_path="/data/nuscenes",
                    scenario_data=ScenarioData(
                        dataset_params=DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1),
                        scenario_id=_SCENE_NAME,
                        scenario_version=_VERSION,
                    ),
                    lidar_pointcloud_num_features=5,
                    box3d_pipelines=[],
                    box3d_coordinate=box3d_coordinate,
                )


_LIDAR_TOKEN = "lidar_token"
_CAMERA_TOKEN = "camera_token"
_BOX_TOKEN = "box_token"
_PAST_SAMPLE_TOKEN = "past_sample"
_PAST_LIDAR_TOKEN = "past_lidar_token"
_PAST_CAMERA_TOKEN = "past_camera_token"
# The lidar is mounted 1 m ahead of and 2 m above the ego origin, turned by -90 degrees: its y
# axis points along the x axis of the ego frame, as LIDAR_TOP of nuScenes
_LIDAR_ROTATION = Quaternion(axis=[0.0, 0.0, 1.0], angle=-np.pi / 2)
_LIDAR_TRANSLATION = [1.0, 0.0, 2.0]
# The same mounting 0.05 rad off the quarter turn, about an axis leaning off the vertical, as no
# real lidar is mounted square
_TILTED_LIDAR_ROTATION = Quaternion(axis=[0.02, 0.03, 1.0], angle=-np.pi / 2 + 0.05)
# A camera looking along the x axis of the ego frame: its x axis points right, its y axis down
_CAMERA_ROTATION = Quaternion(
    matrix=np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
)
_CAMERA_TRANSLATION = [1.5, 0.0, 1.5]
_CAMERA_INTRINSIC = [[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]
# The ego vehicle heads 30 degrees off the x axis of the global frame
_EGO_ROTATION = Quaternion(axis=[0.0, 0.0, 1.0], angle=np.pi / 6)
_EGO_TRANSLATION = [100.0, 50.0, 0.0]
_SPEED = 5.0
# At the past sample the ego was 2 m behind along its heading
_PAST_EGO_DISTANCE = 2.0
_PAST_EGO_TRANSLATION = list(
    np.asarray(_EGO_TRANSLATION) - _EGO_ROTATION.rotate(np.array([_PAST_EGO_DISTANCE, 0.0, 0.0]))
)


class _SensorDevkit:
    """Devkit stub with one sample of one lidar, one camera and one box 10 m ahead.

    The box is 2 m to the right of the lidar and 1 m below it, heads forward and drives forward
    at 5 m/s, so in the ego frame it is at (11, -2, 1) with a zero yaw and the velocity (5, 0, 0).

    With a past sample, the lidar frame and the sample are chained to one more lidar frame and
    one more camera frame, taken when the ego was 2 m behind.
    """

    def __init__(
        self, lidar_rotation: Quaternion = _LIDAR_ROTATION, with_past_sample: bool = False
    ) -> None:
        """
        Args:
          lidar_rotation: Rotation of the mounting of the lidar.
          with_past_sample: Whether a sample precedes the one of the stub.
        """
        self.lidar_rotation = lidar_rotation
        self.dataroot = _DATAROOT
        self.table_names = ["sample"]
        self.scene = [
            {"token": _SCENE_TOKEN, "name": _SCENE_NAME, "first_sample_token": _FIRST_SAMPLE_TOKEN}
        ]
        self.category = [{"name": "vehicle.car", "index": 17}]
        self.calibrated_sensor = [self._calibrated_sensor("lidar")]
        self._tables = {
            "sample": {
                _FIRST_SAMPLE_TOKEN: {
                    "token": _FIRST_SAMPLE_TOKEN,
                    "timestamp": 1_500_000,
                    "prev": "",
                    "next": "",
                    "data": {"LIDAR_TOP": _LIDAR_TOKEN, "CAM_FRONT": _CAMERA_TOKEN},
                }
            },
            "sample_data": {
                _LIDAR_TOKEN: self._sample_data(_LIDAR_TOKEN, "lidar"),
                _CAMERA_TOKEN: {
                    **self._sample_data(_CAMERA_TOKEN, "camera"),
                    "height": 900,
                    "width": 1600,
                },
            },
            "calibrated_sensor": {
                "lidar": self._calibrated_sensor("lidar"),
                "camera": self._calibrated_sensor("camera"),
            },
            "sensor": {
                "lidar": {"token": "lidar", "modality": "lidar", "channel": "LIDAR_TOP"},
                "camera": {"token": "camera", "modality": "camera", "channel": "CAM_FRONT"},
            },
            "ego_pose": {
                "ego_pose": {
                    "rotation": list(_EGO_ROTATION.elements),
                    "translation": _EGO_TRANSLATION,
                },
                "past_ego_pose": {
                    "rotation": list(_EGO_ROTATION.elements),
                    "translation": _PAST_EGO_TRANSLATION,
                },
            },
            "sample_annotation": {
                _BOX_TOKEN: {
                    "instance_token": "instance",
                    "num_lidar_pts": 12,
                    "num_radar_pts": 0,
                    "attribute_tokens": [],
                }
            },
        }
        if with_past_sample:
            self._chain_past_sample()

    def _chain_past_sample(self) -> None:
        """Put a sample of one lidar frame and one camera frame before the one of the stub."""
        samples = self._tables["sample"]
        sample_data = self._tables["sample_data"]
        samples[_FIRST_SAMPLE_TOKEN]["prev"] = _PAST_SAMPLE_TOKEN
        samples[_PAST_SAMPLE_TOKEN] = {
            "token": _PAST_SAMPLE_TOKEN,
            "timestamp": 1_000_000,
            "prev": "",
            "next": _FIRST_SAMPLE_TOKEN,
            "data": {"LIDAR_TOP": _PAST_LIDAR_TOKEN, "CAM_FRONT": _PAST_CAMERA_TOKEN},
        }
        sample_data[_LIDAR_TOKEN]["prev"] = _PAST_LIDAR_TOKEN
        for token, sensor, next_token in (
            (_PAST_LIDAR_TOKEN, "lidar", _LIDAR_TOKEN),
            (_PAST_CAMERA_TOKEN, "camera", _CAMERA_TOKEN),
        ):
            past_sample_data = self._sample_data(token, sensor)
            past_sample_data["ego_pose_token"] = "past_ego_pose"
            past_sample_data["timestamp"] = 1_000_000
            past_sample_data["next"] = next_token
            past_sample_data["height"] = 900
            past_sample_data["width"] = 1600
            sample_data[token] = past_sample_data

    @staticmethod
    def _sample_data(token: str, sensor: str) -> dict[str, Any]:
        """Sample data row of a sensor, without a neighbour on either side."""
        return {
            "token": token,
            "calibrated_sensor_token": sensor,
            "ego_pose_token": "ego_pose",
            "is_key_frame": True,
            "timestamp": 1_500_000,
            "prev": "",
            "next": "",
        }

    def _calibrated_sensor(self, sensor: str) -> dict[str, Any]:
        """Mounting of a sensor."""
        rotation, translation = (
            (self.lidar_rotation, _LIDAR_TRANSLATION)
            if sensor == "lidar"
            else (_CAMERA_ROTATION, _CAMERA_TRANSLATION)
        )
        return {
            "token": sensor,
            "sensor_token": sensor,
            "rotation": list(rotation.elements),
            "translation": translation,
            "camera_intrinsic": _CAMERA_INTRINSIC if sensor == "camera" else [],
        }

    def get(self, table_name: str, token: str) -> Mapping[str, Any]:
        return self._tables[table_name][token]

    def get_sample_data_path(self, token: str) -> str:
        """Resolve a file under the dataroot, as the devkit does."""
        return f"{self.dataroot}/samples/{token}"

    def get_sample_data(self, token: str) -> tuple[str, list[Box], None]:
        """The boxes of the lidar frame in its sensor frame, as the devkit returns them."""
        box = Box(
            center=[2.0, 10.0, -1.0],
            size=[2.0, 4.0, 1.5],
            orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=np.pi / 2),
            name="vehicle.car",
            token=_BOX_TOKEN,
        )
        return self.get_sample_data_path(token), [box], None

    def box_velocity(self, token: str) -> np.ndarray:
        """Velocity of the box in the global frame: forward, along the heading of the ego."""
        return _EGO_ROTATION.rotate(np.array([_SPEED, 0.0, 0.0]))


class TestNuScenesRecordFrame(unittest.TestCase):
    """The generator keeps a record in the sensor frame of the lidar turned to x forward or in
    the ego frame."""

    def build_record(
        self, box3d_coordinate: CoordinateSystem, devkit: _SensorDevkit | None = None
    ) -> T4SampleRecord:
        """Record of the sample of the stub, kept in the given frame.

        Args:
          box3d_coordinate: Frame of the parquet.
          devkit: Devkit stub to read, the one sample with the square mounting by default.

        Returns:
          T4SampleRecord: Record of the sample.
        """
        devkit = _SensorDevkit() if devkit is None else devkit
        devkit_patch = patch.object(
            nuscenes_records_generator, "NuScenes", lambda version, dataroot, verbose: devkit
        )
        devkit_patch.start()
        self.addCleanup(devkit_patch.stop)
        generator = NuScenesRecordsGenerator(
            database_root_path=_DATAROOT,
            scenario_data=ScenarioData(
                dataset_params=DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1),
                scenario_id=_SCENE_NAME,
                scenario_version=_VERSION,
            ),
            lidar_pointcloud_num_features=5,
            box3d_pipelines=[],
            box3d_coordinate=box3d_coordinate,
        )
        return generator.extract_nuscenes_sample_record(
            devkit.get("sample", _FIRST_SAMPLE_TOKEN), sample_index=0
        )

    def test_the_forward_frame_turns_the_boxes_about_the_lidar(self) -> None:
        """
        Input: the sample of the stub, its record kept in the sensor frame turned to x forward.
        Expected: the box is 10 m ahead, 2 m to the right and 1 m below the lidar, heads and
        drives along the x axis and keeps its length and width. The frame of the parquet keeps
        the origin of the lidar with the axes of the ego frame, and the lidar frame carries the
        turn back to the sensor frame of the point file.
        """
        record = self.build_record(CoordinateSystem.LIDAR_FORWARD)

        box = record.boxes_3d_data_model[0]
        np.testing.assert_allclose(
            box.box3d_params, [10.0, -2.0, -1.0, 4.0, 2.0, 1.5, 0.0, _SPEED, 0.0, 0.0], atol=1e-9
        )
        self.assertEqual(box.box3d_coordinate, CoordinateSystem.LIDAR_FORWARD.name)
        self.assertEqual(
            record.to_dataset_record().box3d_coordinate, CoordinateSystem.LIDAR_FORWARD.name
        )
        lidar_frame = record.lidar_frame_data_models[0]
        forward_to_ego = np.eye(4)
        forward_to_ego[:3, 3] = _LIDAR_TRANSLATION
        np.testing.assert_allclose(
            lidar_frame.box3d_coordinate_to_ego_pose_matrix, forward_to_ego, atol=1e-9
        )
        np.testing.assert_array_equal(lidar_frame.lidar_sensor_to_lidar_sweep_matrix, np.eye(4))
        np.testing.assert_array_equal(
            lidar_frame.box3d_coordinate_to_lidar_sensor_matrix @ [10.0, -2.0, -1.0, 1.0],
            [2.0, 10.0, -1.0, 1.0],
        )

    def test_the_ego_frame_moves_the_boxes_by_the_mounting_of_the_lidar(self) -> None:
        """
        Input: the sample of the stub, its record kept in the ego frame.
        Expected: the box is 11 m ahead, 2 m to the right and 1 m above the ego origin, heads
        and drives along the x axis and keeps its size. The frame of the parquet is the ego
        pose, and the lidar frame carries the way from it to the sensor frame of the point file.
        """
        record = self.build_record(CoordinateSystem.EGO)

        box = record.boxes_3d_data_model[0]
        np.testing.assert_allclose(
            box.box3d_params, [11.0, -2.0, 1.0, 4.0, 2.0, 1.5, 0.0, _SPEED, 0.0, 0.0], atol=1e-9
        )
        self.assertEqual(box.box3d_coordinate, CoordinateSystem.EGO.name)
        self.assertEqual(record.to_dataset_record().box3d_coordinate, CoordinateSystem.EGO.name)
        lidar_frame = record.lidar_frame_data_models[0]
        np.testing.assert_array_equal(lidar_frame.box3d_coordinate_to_ego_pose_matrix, np.eye(4))
        np.testing.assert_array_equal(lidar_frame.lidar_sensor_to_lidar_sweep_matrix, np.eye(4))
        ego_to_sensor = lidar_frame.box3d_coordinate_to_lidar_sensor_matrix
        np.testing.assert_allclose(
            ego_to_sensor @ [11.0, -2.0, 1.0, 1.0], [2.0, 10.0, -1.0, 1.0], atol=1e-9
        )

    def test_the_box_projects_to_the_same_pixel_from_either_frame(self) -> None:
        """
        Input: the records of the stub sample in the sensor frame turned to x forward and in
        the ego frame.
        Expected: the lidar to image projection of each record puts the center of its box on
        the same pixel, 9.5 m in front of the camera, 2 m to its right and 0.5 m below it.
        """
        expected_pixel = [1000.0 * 2.0 / 9.5 + 800.0, 1000.0 * 0.5 / 9.5 + 450.0]
        for box3d_coordinate in nuscenes_records_generator.RECORD_COORDINATE_SYSTEMS:
            with self.subTest(box3d_coordinate=box3d_coordinate):
                record = self.build_record(box3d_coordinate)
                center = np.append(record.boxes_3d_data_model[0].box3d_params[:3], 1.0)

                projected = record.image_frame_data_models[0][0].lidar2img @ center

                np.testing.assert_allclose(projected[:2] / projected[2], expected_pixel, atol=1e-6)
                self.assertAlmostEqual(projected[2], 9.5)

    def test_the_forward_frame_keeps_the_turn_apart_from_a_tilted_mounting(self) -> None:
        """
        Input: the sample of the stub seen by a lidar mounted 0.05 rad off the quarter turn
        and tilted, its record kept in the sensor frame turned to x forward.
        Expected: the box is turned by the quarter only, whatever the mounting is: it stays
        10 m ahead, 2 m to the right and 1 m below the lidar with a zero yaw. Its velocity,
        (5, 0, 0) in the ego frame, is taken through the mounting into the sensor frame and
        then through the turn. The frame of the parquet reaches the ego pose through the turn
        back and the whole mounting, so the center of the box lands where the mounting puts
        its center of the sensor frame.
        """
        mounting = np.eye(4)
        mounting[:3, :3] = _TILTED_LIDAR_ROTATION.rotation_matrix
        mounting[:3, 3] = _LIDAR_TRANSLATION
        velocity_in_sensor = _TILTED_LIDAR_ROTATION.inverse.rotate(np.array([_SPEED, 0.0, 0.0]))
        velocity = [velocity_in_sensor[1], -velocity_in_sensor[0], velocity_in_sensor[2]]

        record = self.build_record(
            CoordinateSystem.LIDAR_FORWARD, _SensorDevkit(lidar_rotation=_TILTED_LIDAR_ROTATION)
        )

        box = record.boxes_3d_data_model[0]
        np.testing.assert_allclose(
            box.box3d_params[:7], [10.0, -2.0, -1.0, 4.0, 2.0, 1.5, 0.0], atol=1e-9
        )
        np.testing.assert_allclose(box.box3d_params[7:], velocity, atol=1e-9)
        # The tilt and the yaw of the mounting show in the velocity, 0.25 m/s sideways
        self.assertGreater(abs(velocity[1]), 0.2)
        lidar_frame = record.lidar_frame_data_models[0]
        np.testing.assert_allclose(
            lidar_frame.box3d_coordinate_to_ego_pose_matrix @ [10.0, -2.0, -1.0, 1.0],
            mounting @ [2.0, 10.0, -1.0, 1.0],
            atol=1e-9,
        )
        np.testing.assert_array_equal(
            lidar_frame.box3d_coordinate_to_lidar_sensor_matrix @ [10.0, -2.0, -1.0, 1.0],
            [2.0, 10.0, -1.0, 1.0],
        )

    def test_the_ego_frame_removes_a_tilted_mounting(self) -> None:
        """
        Input: the sample of the stub seen by a lidar mounted 0.05 rad off the quarter turn
        and tilted, its record kept in the ego frame.
        Expected: the center of the box is where the whole mounting puts its center of the
        sensor frame, its yaw is the direction its heading of the sensor frame, the y axis,
        takes in the ego frame, and its velocity is the one of the ego frame, (5, 0, 0). The
        lidar frame carries the way back to the sensor frame of the point file.
        """
        mounting = np.eye(4)
        mounting[:3, :3] = _TILTED_LIDAR_ROTATION.rotation_matrix
        mounting[:3, 3] = _LIDAR_TRANSLATION
        center = mounting @ [2.0, 10.0, -1.0, 1.0]
        heading = _TILTED_LIDAR_ROTATION.rotate(np.array([0.0, 1.0, 0.0]))
        yaw = np.arctan2(heading[1], heading[0])

        record = self.build_record(
            CoordinateSystem.EGO, _SensorDevkit(lidar_rotation=_TILTED_LIDAR_ROTATION)
        )

        box = record.boxes_3d_data_model[0]
        np.testing.assert_allclose(box.box3d_params[:3], center[:3], atol=1e-9)
        np.testing.assert_allclose(box.box3d_params[3:6], [4.0, 2.0, 1.5], atol=1e-9)
        # The box is tilted with the mounting, which moves the yaw read off it by a second order
        # term of the tilt, 6e-4 rad here
        np.testing.assert_allclose(box.box3d_params[6], yaw, atol=1e-3)
        # The mounting is off the quarter turn, so the box no longer heads along the x axis
        self.assertGreater(abs(yaw), 0.04)
        np.testing.assert_allclose(box.box3d_params[7:], [_SPEED, 0.0, 0.0], atol=1e-9)
        lidar_frame = record.lidar_frame_data_models[0]
        np.testing.assert_array_equal(lidar_frame.box3d_coordinate_to_ego_pose_matrix, np.eye(4))
        np.testing.assert_allclose(
            lidar_frame.box3d_coordinate_to_lidar_sensor_matrix @ center,
            [2.0, 10.0, -1.0, 1.0],
            atol=1e-9,
        )

    def test_a_lidar_sweep_is_reached_from_the_sensor_frame_of_the_current_point_file(self) -> None:
        """
        Input: the sample of the stub with one past lidar frame, taken when the ego was 2 m
        behind, its record kept in each frame.
        Expected: in either frame the sweep transform runs between the two point files: a
        point of the current file is 2 m further along y, the forward axis of the files, in
        the file of the sweep. The row of the sweep carries its own way from the frame of the
        parquet to the ego pose and to its point file, as the row of the current frame does.
        """
        current_to_sweep = np.eye(4)
        current_to_sweep[1, 3] = _PAST_EGO_DISTANCE
        forward_to_ego = np.eye(4)
        forward_to_ego[:3, 3] = _LIDAR_TRANSLATION
        for box3d_coordinate, frame_to_ego, frame_point in (
            (CoordinateSystem.LIDAR_FORWARD, forward_to_ego, [10.0, -2.0, -1.0, 1.0]),
            (CoordinateSystem.EGO, np.eye(4), [11.0, -2.0, 1.0, 1.0]),
        ):
            with self.subTest(box3d_coordinate=box3d_coordinate):
                record = self.build_record(box3d_coordinate, _SensorDevkit(with_past_sample=True))

                current, sweep = record.lidar_frame_data_models
                self.assertEqual(sweep.lidar_frame_id, _PAST_LIDAR_TOKEN)
                np.testing.assert_array_equal(current.lidar_sensor_to_lidar_sweep_matrix, np.eye(4))
                np.testing.assert_allclose(
                    sweep.lidar_sensor_to_lidar_sweep_matrix, current_to_sweep, atol=1e-9
                )
                np.testing.assert_allclose(
                    sweep.box3d_coordinate_to_ego_pose_matrix, frame_to_ego, atol=1e-9
                )
                np.testing.assert_allclose(
                    sweep.box3d_coordinate_to_lidar_sensor_matrix @ frame_point,
                    [2.0, 10.0, -1.0, 1.0],
                    atol=1e-9,
                )

    def test_a_camera_sweep_projects_from_the_frame_of_the_parquet(self) -> None:
        """
        Input: the sample of the stub with one past sample of one camera, its record kept in
        each frame.
        Expected: the lidar to image projection of the past camera frame starts from the frame
        of the parquet at the time of the past sample: the point 10 m ahead, 2 m to the right
        and 1 m below the lidar lands on the pixel it lands on in the current camera frame.
        """
        expected_pixel = [1000.0 * 2.0 / 9.5 + 800.0, 1000.0 * 0.5 / 9.5 + 450.0]
        for box3d_coordinate, frame_point in (
            (CoordinateSystem.LIDAR_FORWARD, [10.0, -2.0, -1.0, 1.0]),
            (CoordinateSystem.EGO, [11.0, -2.0, 1.0, 1.0]),
        ):
            with self.subTest(box3d_coordinate=box3d_coordinate):
                record = self.build_record(box3d_coordinate, _SensorDevkit(with_past_sample=True))

                current_cameras, past_cameras = record.image_frame_data_models
                self.assertEqual(past_cameras[0].image_frame_id, _PAST_CAMERA_TOKEN)
                projected = past_cameras[0].lidar2img @ frame_point

                np.testing.assert_allclose(projected[:2] / projected[2], expected_pixel, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
