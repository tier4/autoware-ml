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

"""Tests for the earlier camera frames the T4 records generator stores with a record."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
import polars as pl
from pyquaternion import Quaternion
from t4_devkit.schema import SchemaName

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.category_mapping import CategoryMappingDataModel
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.t4dataset import t4records_generator
from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.datamodule.t4dataset.dataset import T4Dataset
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.sensor import LidarChannel, Modality

_DATASET_NAME = "db_test_v1"
_SCENARIO_ID = "scene"
_SCENARIO_VERSION = "0"
_SCENE_DIR = f"{_DATASET_NAME}/{_SCENARIO_ID}/{_SCENARIO_VERSION}"
# 11 frames per sensor at 10 Hz, key frames at 0, 0.5 and 1 s
_NUM_FRAMES = 11
_KEY_FRAMES = (0, 5, 10)
_FRAME_PERIOD_US = 100_000
# The ego drives along x, so a frame's pose tells its capture time
_EGO_SPEED_M_PER_S = 10.0
# CAM_BACK starts recording at its third frame, so it has fewer earlier frames than CAM_FRONT
_FIRST_FRAME = {"LIDAR_TOP": 0, "CAM_FRONT": 0, "CAM_BACK": 2}


@dataclass(frozen=True)
class _SampleData:
    """Sample data record with the fields the generator reads."""

    token: str
    prev: str
    next: str
    timestamp: int
    is_key_frame: bool
    calibrated_sensor_token: str
    ego_pose_token: str
    height: int | None = None
    width: int | None = None
    info_filename: str | None = None
    is_valid: bool = True


@dataclass(frozen=True)
class _Pose:
    """Calibrated sensor or ego pose record."""

    token: str
    rotation: Quaternion = Quaternion()
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sensor_token: str = ""
    camera_intrinsic: list = field(default_factory=lambda: np.eye(3).tolist())
    camera_distortion: list = field(default_factory=list)


@dataclass(frozen=True)
class _Sample:
    """Sample record."""

    token: str
    prev: str
    data: dict[str, str]
    scene_token: str = "scene"
    timestamp: int = 0


def _frame_token(channel: str, index: int) -> str:
    return f"{channel}{index}"


class _Devkit:
    """Devkit stub with one lidar and two cameras at 10 Hz and a moving ego."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lidarseg = []
        sample_data = {}
        ego_poses = {}
        for channel, first in _FIRST_FRAME.items():
            for index in range(first, _NUM_FRAMES):
                token = _frame_token(channel, index)
                ego_poses[token] = _Pose(
                    token=token,
                    translation=np.array(
                        [_EGO_SPEED_M_PER_S * index * _FRAME_PERIOD_US * 1e-6, 0.0, 0.0]
                    ),
                )
                sample_data[token] = _SampleData(
                    token=token,
                    prev=_frame_token(channel, index - 1) if index > first else "",
                    next=_frame_token(channel, index + 1) if index < _NUM_FRAMES - 1 else "",
                    timestamp=index * _FRAME_PERIOD_US,
                    is_key_frame=index in _KEY_FRAMES,
                    calibrated_sensor_token=channel,
                    ego_pose_token=token,
                    height=None if channel == "LIDAR_TOP" else 1080,
                    width=None if channel == "LIDAR_TOP" else 1920,
                )
        samples = {}
        for position, index in enumerate(_KEY_FRAMES):
            samples[f"sample{index}"] = _Sample(
                token=f"sample{index}",
                prev=f"sample{_KEY_FRAMES[position - 1]}" if position > 0 else "",
                data={
                    channel: _frame_token(channel, index)
                    for channel, first in _FIRST_FRAME.items()
                    if index >= first
                },
                timestamp=index * _FRAME_PERIOD_US,
            )
        self.sample = list(samples.values())
        self._tables = {
            SchemaName.SAMPLE_DATA: sample_data,
            SchemaName.SAMPLE: samples,
            SchemaName.SCENE: {"scene": SimpleNamespace(token="scene", name="scene_name")},
            SchemaName.CALIBRATED_SENSOR: {
                channel: _Pose(token=channel, sensor_token=channel) for channel in _FIRST_FRAME
            },
            SchemaName.SENSOR: {
                channel: SimpleNamespace(
                    modality=SimpleNamespace(
                        value=Modality.LIDAR if channel == "LIDAR_TOP" else Modality.CAMERA
                    )
                )
                for channel in _FIRST_FRAME
            },
            SchemaName.EGO_POSE: ego_poses,
        }

    def get(self, schema: SchemaName, token: str) -> object:
        return self._tables[schema][token]

    def mark_invalid(self, token: str) -> None:
        """Mark one frame invalid, as the dataset marks a frame whose data is unusable."""
        sample_data = self._tables[SchemaName.SAMPLE_DATA]
        sample_data[token] = replace(sample_data[token], is_valid=False)

    def get_sample_data_path(self, sample_data_token: str) -> str:
        """Resolve a frame under the scene root, as the devkit does."""
        return str(self.root / _SCENE_DIR / "data" / f"{sample_data_token}.bin")


class TestCameraHistoryRecords(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / _SCENE_DIR / "annotation").mkdir(parents=True)
        self.devkit = _Devkit(self.root)
        self.enterContext(
            mock.patch.object(
                t4records_generator, "T4Devkit", lambda data_root, verbose: self.devkit
            )
        )
        self.enterContext(
            mock.patch.object(t4records_generator, "load_table", lambda path, schema: [])
        )

    def build_generator(self, camera_history_frames: int) -> T4RecordsGenerator:
        """
        Generator over the stub scene, with the parts a full devkit scene serves stubbed out.

        Args:
          camera_history_frames: Earlier frames of every camera stored with a record.

        Returns:
          T4RecordsGenerator: The generator.
        """
        generator = T4RecordsGenerator(
            database_root_path=str(self.root),
            scenario_data=ScenarioData(
                dataset_params=DatasetParams(
                    dataset_name=_DATASET_NAME,
                    sample_steps=1,
                    camera_history_frames=camera_history_frames,
                ),
                scenario_id=_SCENARIO_ID,
                scenario_version=_SCENARIO_VERSION,
            ),
            lidar_channel=LidarChannel.LIDAR_TOP,
            lidar_pointcloud_num_features=5,
            box_annotation_dir="annotation",
            box3d_pipelines=[],
        )
        for name, value in (
            (
                "_extract_sample_basic_metadata",
                lambda sample, sample_index: generator._extract_frame_basic_metadata(
                    sample.token, sample_index, sample.timestamp, sample.scene_token
                ),
            ),
            (
                "_extract_lidar_frame",
                lambda sample: (
                    generator._lidar_frame_data_model(
                        sample.data["LIDAR_TOP"],
                        self.devkit.get_sample_data_path(sample.data["LIDAR_TOP"]),
                    ),
                    [],
                ),
            ),
            ("_extract_boxes_3d_annotations", lambda **_: []),
            ("_extract_lidar_window", lambda lidar_frame: [lidar_frame]),
            ("_extract_lidar_sources", lambda: []),
            (
                "_extract_category_mapping",
                lambda: CategoryMappingDataModel(category_names=[], category_indices=[]),
            ),
        ):
            self.enterContext(mock.patch.object(generator, name, value))
        return generator

    def image_frames(self, camera_history_frames: int, sample_index: int) -> list[list[object]]:
        """Image frames of the record of one key frame, as the generator builds them."""
        generator = self.build_generator(camera_history_frames)
        sample = self.devkit.get(SchemaName.SAMPLE, f"sample{sample_index}")
        return generator.extract_t4_sample_record(sample, sample_index).image_frame_data_models

    def test_that_the_earlier_frames_of_every_camera_follow_the_frames_at_the_sample_time(
        self,
    ) -> None:
        """
        Test that the sweeps hold the earlier frames of every camera, key frames or not.

        Input: the key frame at 1 s, with 3 earlier frames asked for.
        Expected: the frames at 1 s, then one list per step back, nearest first, each with
          both cameras in the order of the frames at the sample time; the frames between key
          frames are stored as no key frames.
        Check: the frame tokens and key frame flags of every list.
        """
        frames = self.image_frames(camera_history_frames=3, sample_index=10)

        self.assertEqual(
            [[frame.image_frame_id for frame in step] for step in frames],
            [
                ["CAM_FRONT10", "CAM_BACK10"],
                ["CAM_FRONT9", "CAM_BACK9"],
                ["CAM_FRONT8", "CAM_BACK8"],
                ["CAM_FRONT7", "CAM_BACK7"],
            ],
        )
        self.assertEqual(
            [[frame.image_keyframe for frame in step] for step in frames[1:]],
            [[False, False]] * 3,
        )

    def test_that_the_earlier_frames_are_calibrated_against_the_lidar_frame_of_the_record(
        self,
    ) -> None:
        """
        Test that an earlier frame's lidar to camera transform uses its own ego pose.

        Input: the key frame at 1 s, with 3 earlier frames asked for; the ego drives 1 m along
          x per frame, every sensor sits at the ego origin.
        Expected: the frame k steps back sees the lidar of the record k metres ahead along x,
          the chain camera <- ego at capture time <- global <- ego at the sample time <- lidar.
        Check: lidar2cam and lidar2img of every earlier CAM_FRONT frame.
        """
        frames = self.image_frames(camera_history_frames=3, sample_index=10)

        for step in (1, 2, 3):
            expected = np.eye(4)
            expected[0, 3] = _EGO_SPEED_M_PER_S * step * _FRAME_PERIOD_US * 1e-6
            with self.subTest(step=step):
                front = frames[step][0]
                np.testing.assert_allclose(front.lidar2cam_fp32, expected, atol=1e-6)
                # Identity intrinsics, so the projection equals the extrinsics
                np.testing.assert_allclose(front.lidar2img_fp32, expected, atol=1e-6)

    def test_that_the_earlier_frames_stop_at_the_start_of_every_camera(self) -> None:
        """
        Test that a camera with fewer earlier frames than asked is left out of the later lists.

        Input: the key frame at 0.5 s, with 4 earlier frames asked for; CAM_BACK starts at 0.2 s.
        Expected: CAM_FRONT has 4 earlier frames, CAM_BACK 3, so the last list holds CAM_FRONT
          only; at the first key frame no camera has an earlier frame and no list follows.
        Check: the frame tokens of every list.
        """
        frames = self.image_frames(camera_history_frames=4, sample_index=5)
        first_frames = self.image_frames(camera_history_frames=4, sample_index=0)

        self.assertEqual(
            [[frame.image_frame_id for frame in step] for step in frames],
            [
                ["CAM_FRONT5", "CAM_BACK5"],
                ["CAM_FRONT4", "CAM_BACK4"],
                ["CAM_FRONT3", "CAM_BACK3"],
                ["CAM_FRONT2", "CAM_BACK2"],
                ["CAM_FRONT1"],
            ],
        )
        self.assertEqual(
            [[frame.image_frame_id for frame in step] for step in first_frames], [["CAM_FRONT0"]]
        )

    def test_that_the_earlier_frames_of_a_camera_stop_at_its_first_invalid_frame(self) -> None:
        """
        Test that a camera's history ends before a frame the dataset marks invalid.

        Input: the key frame at 1 s, with 3 earlier frames asked for; CAM_BACK's frame at 0.8 s
          is marked invalid, so its image may be missing.
        Expected: CAM_FRONT keeps its 3 earlier frames; CAM_BACK keeps only the frame at 0.9 s,
          not the invalid frame nor the valid one behind it, so every frame it keeps sits a
          whole number of frame periods back.
        Check: the frame tokens of every list.
        """
        self.devkit.mark_invalid("CAM_BACK8")

        frames = self.image_frames(camera_history_frames=3, sample_index=10)

        self.assertEqual(
            [[frame.image_frame_id for frame in step] for step in frames],
            [
                ["CAM_FRONT10", "CAM_BACK10"],
                ["CAM_FRONT9", "CAM_BACK9"],
                ["CAM_FRONT8"],
                ["CAM_FRONT7"],
            ],
        )

    def test_that_a_sample_without_a_camera_stores_no_earlier_frames(self) -> None:
        """
        Test that the history of a sample with no camera frame is empty.

        Input: no camera frame at the sample time, with 3 earlier frames asked for.
        Expected: no list of earlier frames, and no error.
        Check: the returned history.
        """
        generator = self.build_generator(camera_history_frames=3)

        history = generator._extract_image_channel_history([], SimpleNamespace())

        self.assertEqual(history, [])

    def test_that_without_the_option_the_sweeps_are_the_past_key_frames(self) -> None:
        """
        Test that the default keeps the past key frames, each against its own lidar frame.

        Input: the key frame at 1 s with the default of 0 earlier frames.
        Expected: the frames at 1 s, then those of the key frames at 0.5 s and 0 s, where
          CAM_BACK has no frame yet; the ego is at the same place at a key frame's lidar and
          camera times, so their calibration is the identity.
        Check: the frame tokens and the lidar2cam of the key frame at 0.5 s.
        """
        frames = self.image_frames(camera_history_frames=0, sample_index=10)

        self.assertEqual(
            [[frame.image_frame_id for frame in step] for step in frames],
            [["CAM_FRONT10", "CAM_BACK10"], ["CAM_FRONT5", "CAM_BACK5"], ["CAM_FRONT0"]],
        )
        np.testing.assert_allclose(frames[1][0].lidar2cam_fp32, np.eye(4), atol=1e-6)

    def test_that_the_dataset_serves_the_stored_frames_by_camera(self) -> None:
        """
        Test that the records fit the record table and the dataset serves their earlier frames.

        Input: the records of the key frames at 0.5 and 1 s with 3 earlier frames, written to
          the record table and served with 2 earlier frames per camera.
        Expected: each record serves the 2 nearest earlier frames of every camera by name, with
          their timestamps and calibration.
        Check: the frames served for the record at 1 s.
        """
        generator = self.build_generator(camera_history_frames=3)
        records = [
            generator.extract_t4_sample_record(
                self.devkit.get(SchemaName.SAMPLE, f"sample{index}"), index
            )
            .to_dataset_record()
            .to_dictionary()
            for index in (5, 10)
        ]
        table = pl.DataFrame(records, schema=DatasetTableSchema.to_polars_schema())
        dataset = T4Dataset(
            database_root_path=str(self.root),
            dataset_records_dataframe=table,
            transforms=None,
            dataset_tasks=MappingProxyType({}),
            lidar_intensity_scale=255.0,
            camera_history_frames=2,
        )

        history = dataset.get_image_history_samples(1, ["CAM_BACK", "CAM_FRONT"])

        self.assertEqual(list(history), ["CAM_BACK", "CAM_FRONT"])
        self.assertEqual(
            [Path(sample.image_path).name for sample in history["CAM_FRONT"]],
            ["CAM_FRONT9.bin", "CAM_FRONT8.bin"],
        )
        np.testing.assert_allclose(
            [sample.timestamp for sample in history["CAM_BACK"]], [0.9, 0.8], rtol=1e-9
        )
        self.assertAlmostEqual(float(history["CAM_FRONT"][1].lidar2cam[0, 3]), 2.0, places=5)


class TestCameraHistoryParams(unittest.TestCase):
    def test_that_the_option_enters_the_cache_hash_when_set(self) -> None:
        """
        Test that a dataset setting the option gets record tables of its own.

        Input: the parameters with the default and with 3 earlier frames.
        Expected: the hash representation names the option when it is set, and the two
          parameters differ in equality and string.
        Check: the representation and the comparison.
        """
        plain = DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1)
        history = DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1, camera_history_frames=3)

        self.assertTrue(history.hash_repr.endswith(", camera_history_frames=3)"))
        self.assertNotEqual(plain, history)
        self.assertIn("camera_history_frames=3", str(history))

    def test_that_a_negative_number_of_frames_is_refused(self) -> None:
        """
        Test that the option rejects a negative count.

        Input: the parameters with -1 earlier frames.
        Expected: a validation error.
        """
        with self.assertRaises(ValueError):
            DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1, camera_history_frames=-1)

    def test_that_a_split_stores_the_smallest_history_of_its_datasets(self) -> None:
        """
        Test that the database reports the history every record of a split holds.

        Input: a test split of datasets with 3 and 5 earlier frames, a validation split with a
          dataset keeping the past key frames, and an empty training split.
        Expected: 3 for the test split, 0 for the other two.
        Check: the number of every split.
        """

        def scenario(camera_history_frames: int) -> SimpleNamespace:
            return SimpleNamespace(
                dataset_params=DatasetParams(
                    dataset_name=_DATASET_NAME,
                    sample_steps=1,
                    camera_history_frames=camera_history_frames,
                )
            )

        database = SimpleNamespace(
            scenarios={
                "group": SimpleNamespace(
                    scenario_data={
                        SplitType.TEST: [scenario(5), scenario(3)],
                        SplitType.VAL: [scenario(0)],
                    }
                )
            }
        )

        self.assertEqual(BaseDatabase.camera_history_frames(database, SplitType.TEST), 3)
        self.assertEqual(BaseDatabase.camera_history_frames(database, SplitType.VAL), 0)
        self.assertEqual(BaseDatabase.camera_history_frames(database, SplitType.TRAIN), 0)


if __name__ == "__main__":
    unittest.main()
