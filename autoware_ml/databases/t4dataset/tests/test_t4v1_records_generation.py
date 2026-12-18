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

"""Tests for the records the T4dataset 1.0 records generator builds of a whole scene.

The generator is built as the database builds it, over a devkit stub of the 1.0 tables of one
migrated scene, so the tests run with any t4-devkit installed.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl
from pyquaternion import Quaternion

from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.t4dataset import t4records_generator
from autoware_ml.databases.t4dataset.t4v1_records_generator import (
    T4V1RecordsGenerator,
    devkit_reads_t4dataset_v1,
)
from autoware_ml.types.sensor import LidarChannel, Modality

_DATASET_NAME = "db_test_v1"
_SCENARIO_ID = "scene"
_SCENARIO_VERSION = "1"
_SCENE_DIR = f"{_DATASET_NAME}/{_SCENARIO_ID}/{_SCENARIO_VERSION}"
_LIDAR_FILE = "data/LIDAR_TOP/LIDAR_TOP.parquet"
_LABEL_FILE = "annotation/lidarseg/LIDAR_TOP.parquet"
_VIDEO_FILE = "data/CAM_FRONT/CAM_FRONT.mp4"
# Five frames at 10 Hz, a sample for each, the lidar key frames at 0, 0.2 and 0.4 s
_NUM_FRAMES = 5
_KEY_FRAMES = {0, 2, 4}
_LABELLED_FRAME = 2


@dataclass(frozen=True)
class _SampleData:
    """1.0 sample data record: a frame of the file of its channel."""

    token: str
    prev: str
    next: str
    timestamp: int
    is_key_frame: bool
    sample_token: str
    sensor_token: str
    filename: str
    frame_index: int
    ego_pose_token: str = "pose"


@dataclass(frozen=True)
class _Sample:
    """1.0 sample record: one per frame of the recording."""

    token: str
    timestamp: int
    data: dict[str, str]
    ann_3ds: list[str] = field(default_factory=list)
    scene_token: str = "scene"


@dataclass(frozen=True)
class _Sensor:
    """1.0 sensor record, which carries its own calibration."""

    token: str
    channel: str
    modality: SimpleNamespace
    camera: SimpleNamespace | None = None
    rotation: Quaternion = Quaternion()
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))


def _chain(
    name: str, sensor_token: str, filename: str, key_frames: set[int]
) -> dict[str, _SampleData]:
    """Frames of one channel named ``name0``, ``name1`` and so on."""
    tokens = [f"{name}{index}" for index in range(_NUM_FRAMES)]
    return {
        token: _SampleData(
            token=token,
            prev=tokens[index - 1] if index > 0 else "",
            next=tokens[index + 1] if index < _NUM_FRAMES - 1 else "",
            timestamp=index * 100_000,
            is_key_frame=index in key_frames,
            sample_token=f"sample{index}",
            sensor_token=sensor_token,
            filename=filename,
            frame_index=index,
        )
        for index, token in enumerate(tokens)
    }


class _Devkit:
    """Devkit stub over the 1.0 tables of a migrated scene with one lidar and one camera."""

    def __init__(self, root: Path, key_frames: set[int]) -> None:
        self.root = root
        self.lidarseg = [
            SimpleNamespace(sample_data_token=f"lidar{_LABELLED_FRAME}", filename=_LABEL_FILE)
        ]
        self.sample = [
            _Sample(
                token=f"sample{index}",
                timestamp=index * 100_000,
                data={"LIDAR_TOP": f"lidar{index}", "CAM_FRONT": f"cam{index}"},
                ann_3ds=["counted", "uncounted"] if index == _LABELLED_FRAME else [],
            )
            for index in range(_NUM_FRAMES)
        ]
        self.sensor = [
            _Sensor("lidar", "LIDAR_TOP", SimpleNamespace(value=Modality.LIDAR)),
            _Sensor(
                "cam",
                "CAM_FRONT",
                SimpleNamespace(value=Modality.CAMERA),
                camera=SimpleNamespace(
                    intrinsic=np.eye(3).tolist(), distortion=[0.0] * 5, width=4, height=2
                ),
            ),
        ]
        self._tables = {
            "sample_data": {
                **_chain("lidar", "lidar", _LIDAR_FILE, key_frames),
                **_chain("cam", "cam", _VIDEO_FILE, key_frames),
            },
            "sample": {sample.token: sample for sample in self.sample},
            "scene": {"scene": SimpleNamespace(token="scene", name="scene_name")},
            "sensor": {sensor.token: sensor for sensor in self.sensor},
            "ego_pose": {
                "pose": SimpleNamespace(
                    token="pose", rotation=Quaternion(), translation=np.zeros(3)
                )
            },
            # T4dataset 1.0 leaves a count that was never made null
            "sample_annotation": {
                "counted": SimpleNamespace(
                    num_lidar_pts=7, num_radar_pts=1, attribute_tokens=[], instance_token="car0"
                ),
                "uncounted": SimpleNamespace(
                    num_lidar_pts=None,
                    num_radar_pts=None,
                    attribute_tokens=[],
                    instance_token="car1",
                ),
            },
            "category": {"car": SimpleNamespace(token="car", name="car", index=1)},
        }

    def get(self, schema: str, token: str) -> object:
        return self._tables[schema][token]

    def get_table(self, schema: str) -> list[object]:
        return list(self._tables[schema].values())

    def get_sample_data_path(self, sample_data_token: str) -> str:
        """Resolve the file of the channel of a frame under the scene root, as the devkit does."""
        filename = self._tables["sample_data"][sample_data_token].filename
        return str(self.root / _SCENE_DIR / filename)

    def get_sample_data(self, sample_data_token: str, **_: object) -> tuple[str, list, None]:
        """Path of a frame and its boxes, two on the labelled lidar frame."""
        boxes = []
        if sample_data_token == f"lidar{_LABELLED_FRAME}":
            boxes = [
                SimpleNamespace(
                    position=np.zeros(3),
                    size=np.ones(3),
                    rotation=Quaternion(),
                    velocity=np.zeros(3),
                    uuid=uuid,
                    num_points=num_points,
                )
                for uuid, num_points in (("car0", 7), ("car1", None))
            ]
        return self.get_sample_data_path(sample_data_token), boxes, None


class TestT4V1RecordsGeneration(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.annotation_dir = self.root / _SCENE_DIR / "annotation"
        self.annotation_dir.mkdir(parents=True)
        (self.root / _SCENE_DIR / "manifest.json").write_text(
            json.dumps({"schema_version": "1.0.0"})
        )
        (self.annotation_dir / "category.json").write_text(
            json.dumps([{"token": "car", "name": "car"}])
        )
        (self.annotation_dir / "instance.json").write_text(
            json.dumps(
                [
                    {"token": "car0", "category_token": "car"},
                    {"token": "car1", "category_token": "car"},
                ]
            )
        )

    def _generator(
        self,
        non_key_frames: bool = False,
        lidar_channel: LidarChannel = LidarChannel.LIDAR_TOP,
        key_frames: set[int] = _KEY_FRAMES,
    ) -> T4V1RecordsGenerator:
        """Generator of the scene, built as the database builds it."""
        devkit = _Devkit(self.root, key_frames)
        with mock.patch.object(t4records_generator, "T4Devkit", lambda data_root, verbose: devkit):
            return T4V1RecordsGenerator(
                database_root_path=str(self.root),
                scenario_data=ScenarioData(
                    dataset_params=DatasetParams(
                        dataset_name=_DATASET_NAME, sample_steps=1, non_key_frames=non_key_frames
                    ),
                    scenario_id=_SCENARIO_ID,
                    scenario_version=_SCENARIO_VERSION,
                ),
                lidar_channel=lidar_channel,
                lidar_pointcloud_num_features=5,
                box_annotation_dir="annotation",
                box3d_pipelines=[],
            )

    @staticmethod
    def _rows(generator: T4V1RecordsGenerator) -> list[dict]:
        """Rows of the record table the database writes of the scene."""
        records = generator.generate_dataset_records()
        table = pl.DataFrame(
            [record.to_dictionary() for record in records],
            schema=DatasetTableSchema.to_polars_schema(),
        )
        return table.to_dicts()

    def test_a_record_is_built_of_every_lidar_key_frame(self) -> None:
        """
        Input: a migrated scene of 5 frames with a sample each, lidar key frames 0, 2 and 4.
        Expected: one record per key frame, which fits the table schema. Its lidar frame, its
          sweeps on both sides and its camera frames carry their index in the file of their
          channel, and the camera sweeps are the camera frames of the key frames before.
        Check: the sample ids and, of the record of frame 2, the indices, paths and sensor ids.
        """
        rows = self._rows(self._generator())

        self.assertEqual([row["sample_id"] for row in rows], ["sample0", "sample2", "sample4"])
        lidar_frames = rows[1]["lidar_frames"]
        self.assertEqual(
            [frame["lidar_pointcloud_frame_index"] for frame in lidar_frames], [2, 1, 0, 3, 4]
        )
        self.assertEqual(
            {frame["lidar_pointcloud_relative_path"] for frame in lidar_frames},
            {f"{_SCENE_DIR}/{_LIDAR_FILE}"},
        )
        self.assertEqual({frame["lidar_sensor_id"] for frame in lidar_frames}, {"lidar"})
        self.assertEqual({frame["lidar_pointcloud_t4pack_frame"] for frame in lidar_frames}, {None})
        image_frames = rows[1]["image_frames"]
        self.assertEqual(
            [[frame["image_frame_index"] for frame in sweep] for sweep in image_frames],
            [[2], [0]],
        )
        self.assertEqual(image_frames[0][0]["image_relative_path"], f"{_SCENE_DIR}/{_VIDEO_FILE}")
        self.assertEqual(image_frames[0][0]["image_sensor_id"], "cam")
        self.assertEqual(
            (image_frames[0][0]["image_width"], image_frames[0][0]["image_height"]), (4, 2)
        )
        self.assertEqual(
            [
                (source["channel_name"], source["sensor_token"])
                for source in rows[1]["lidar_sources"]
            ],
            [("LIDAR_TOP", "lidar")],
        )

    def test_the_labelled_frame_names_the_label_file_of_its_channel(self) -> None:
        """
        Input: the scene, whose lidarseg table has a record of lidar frame 2 only.
        Expected: the record of frame 2 names the label file as its semantic mask, the other
          records and every sweep name none.
        Check: the mask path of every lidar frame of every record.
        """
        rows = self._rows(self._generator())

        masks = [
            [frame["lidar_pointcloud_semantic_mask_relative_path"] for frame in row["lidar_frames"]]
            for row in rows
        ]
        self.assertEqual(masks[1][0], f"{_SCENE_DIR}/{_LABEL_FILE}")
        self.assertEqual({mask for mask in masks[0] + masks[1][1:] + masks[2]}, {None})

    def test_a_box_without_a_point_count_is_recorded_as_invalid(self) -> None:
        """
        Input: two boxes on frame 2, one with 7 lidar points and 1 radar point, one whose
          counts T4dataset 1.0 left null.
        Expected: the counted box keeps its counts and is valid, the other has no points and
          is invalid.
        Check: the counts and the valid flag of both boxes.
        """
        boxes = self._rows(self._generator())[1]["boxes_3d"]

        self.assertEqual(
            [
                (
                    box["box3d_instance_id"],
                    box["box3d_label_name"],
                    box["box3d_num_lidar_points"],
                    box["box3d_num_radar_points"],
                    box["box3d_valid"],
                )
                for box in boxes
            ],
            [("car0", "car", 7, 1, True), ("car1", "car", 0, 0, False)],
        )

    def test_the_non_key_frames_are_records_with_their_frame_index(self) -> None:
        """
        Input: the scene read with non_key_frames.
        Expected: one record per lidar frame in time order, a key frame as its sample and the
          frames between as lidar frames without boxes, each with its index in the lidar file.
        Check: the sample ids, the key frame flags, the frame indices and the box counts.
        """
        rows = self._rows(self._generator(non_key_frames=True))

        self.assertEqual(
            [row["sample_id"] for row in rows],
            ["sample0", "lidar1", "sample2", "lidar3", "sample4"],
        )
        frames = [row["lidar_frames"][0] for row in rows]
        self.assertEqual(
            [frame["lidar_keyframe"] for frame in frames], [True, False, True, False, True]
        )
        self.assertEqual(
            [frame["lidar_pointcloud_frame_index"] for frame in frames], [0, 1, 2, 3, 4]
        )
        self.assertEqual([len(row["boxes_3d"]) for row in rows], [0, 0, 2, 0, 0])

    def test_a_lidar_channel_the_scene_does_not_record_is_rejected(self) -> None:
        """
        Input: the scene, which records LIDAR_TOP, read for LIDAR_CONCAT, sample by sample and
          with non_key_frames.
        Expected: record generation fails and names the channel, where it would otherwise
          report a scene without samples or return no record.
        """
        for non_key_frames in (False, True):
            generator = self._generator(
                non_key_frames=non_key_frames, lidar_channel=LidarChannel.LIDAR_CONCAT
            )
            with self.assertRaisesRegex(ValueError, "5 samples, none with a LIDAR_CONCAT frame"):
                generator.generate_dataset_records()

    def test_a_scene_without_a_lidar_key_frame_names_the_cause(self) -> None:
        """
        Input: the scene with no lidar frame marked as a key frame, read sample by sample and
          with non_key_frames.
        Expected: record generation fails and says that no lidar frame is a key frame, not
          that the scene has no samples, and does not return no record.
        """
        for non_key_frames in (False, True):
            generator = self._generator(non_key_frames=non_key_frames, key_frames=set())
            with (
                self.subTest(non_key_frames=non_key_frames),
                self.assertRaisesRegex(
                    ValueError, "none of the LIDAR_TOP frames of its scene is a key frame"
                ),
            ):
                generator.generate_dataset_records()

    def test_a_scene_without_samples_is_not_blamed_on_its_key_frames(self) -> None:
        """
        Input: the scene with an empty sample table, read sample by sample and with
          non_key_frames.
        Expected: sample by sample the generation fails for a scene without samples; with
          non_key_frames it has no records, as for a 0.x scene.
        """
        generator = self._generator()
        generator.t4_devkit_dataset.sample = []
        with self.assertRaisesRegex(ValueError, "its scene has no samples"):
            generator.generate_dataset_records()

        generator = self._generator(non_key_frames=True)
        generator.t4_devkit_dataset.sample = []
        self.assertEqual(generator.generate_dataset_records(), [])

    def test_a_manifest_without_a_schema_version_is_rejected(self) -> None:
        """
        Input: the scene with a manifest that names no schema version.
        Expected: the generator is not built, since the format of the scene is unknown.
        """
        (self.root / _SCENE_DIR / "manifest.json").write_text(json.dumps({}))

        with self.assertRaisesRegex(ValueError, "unsupported T4dataset schema version ''"):
            self._generator()

    def test_a_box_table_record_without_its_key_is_named(self) -> None:
        """
        Input: the scene with an instance record that has no category token.
        Expected: the generator is not built, and the error names the scenario and the key.
        """
        (self.annotation_dir / "instance.json").write_text(json.dumps([{"token": "car0"}]))

        with self.assertRaisesRegex(
            ValueError, "instance.json in scenario scene has no 'category_token'"
        ):
            self._generator()


class TestDevkitReadsT4datasetV1(unittest.TestCase):
    def test_the_devkit_is_told_by_its_1_0_schema_package(self) -> None:
        """
        Input: a t4-devkit with and one without the package ``t4_devkit.schema.v1``.
        Expected: only the devkit that ships the package is taken as a 1.0 devkit.
        Check: the answer for both, and the package that is looked up.
        """
        for spec, reads_v1 in ((object(), True), (None, False)):
            with (
                self.subTest(reads_v1=reads_v1),
                mock.patch.object(importlib.util, "find_spec", return_value=spec) as find_spec,
            ):
                self.assertEqual(devkit_reads_t4dataset_v1(), reads_v1)
                find_spec.assert_called_once_with("t4_devkit.schema.v1")


if __name__ == "__main__":
    unittest.main()
