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

"""Tests for the records of a T4 scene, generated through t4-devkit from a scene on disk.

One small T4dataset 0.x scene is written, and migrated to T4dataset 1.0 with t4-devkit. The
generator is built as the database builds it, over each of the two.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import av
import polars as pl
from t4_devkit.schema.v1 import V0Migrator

from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDataModel
from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.databases.t4dataset.tests.t4scene_fixtures import (
    IMAGE_SIZE,
    NUM_POINTS_IN_CAR,
    lidar_frame,
    write_v0_scene,
)
from autoware_ml.types.sensor import LidarChannel

_V0 = "db_v0"
_V1 = "db_v1"
_SCENE = "scene/1"
_LIDAR_FILE = "data/LIDAR_TOP/LIDAR_TOP.parquet"
_LABEL_FILE = "annotation/lidarseg/LIDAR_TOP.parquet"
_VIDEO_FILE = "data/CAM_FRONT/CAM_FRONT.mp4"
# What the records of a scene say about where its files are, which the migration changes. The
# lidar source of a 0.x scene keeps its 0.x sensor token.
_FILE_LAYOUT_FIELDS = frozenset(
    {
        "lidar_pointcloud_relative_path",
        "lidar_pointcloud_frame_index",
        "lidar_pointcloud_semantic_mask_relative_path",
        "image_relative_path",
        "image_frame_index",
        "sensor_token",
    }
)


def _without_file_layout(value: Any) -> Any:
    """A record without the fields of the file layout, NaN replaced so that it compares equal."""
    if isinstance(value, dict):
        return {
            key: _without_file_layout(item)
            for key, item in value.items()
            if key not in _FILE_LAYOUT_FIELDS
        }
    if isinstance(value, list):
        return [_without_file_layout(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return value


class TestT4RecordsGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if "libsvtav1" not in av.codecs_available:
            raise unittest.SkipTest("This PyAV build has no AV1 encoder to migrate the scene.")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        # Five lidar frames at 10 Hz, the key frames 0, 2 and 4, boxes and labels on frame 2
        write_v0_scene(cls.root / _V0 / _SCENE)
        V0Migrator(cls.root / _V0 / _SCENE, cls.root / _V1 / _SCENE).migrate("scene", 1)

    def _generator(
        self,
        dataset_name: str,
        non_key_frames: bool = False,
        lidar_channel: LidarChannel = LidarChannel.LIDAR_TOP,
        root: Path | None = None,
    ) -> T4RecordsGenerator:
        """Generator of a scene, built as the database builds it."""
        return T4RecordsGenerator(
            database_root_path=str(root or self.root),
            scenario_data=ScenarioData(
                dataset_params=DatasetParams(
                    dataset_name=dataset_name, sample_steps=1, non_key_frames=non_key_frames
                ),
                scenario_id="scene",
                scenario_version="1",
            ),
            lidar_channel=lidar_channel,
            lidar_pointcloud_num_features=5,
            box_annotation_dir="annotation",
            box3d_pipelines=[],
        )

    @staticmethod
    def _rows(generator: T4RecordsGenerator) -> list[dict]:
        """Rows of the record table the database writes of the scene."""
        records = generator.generate_dataset_records()
        table = pl.DataFrame(
            [record.to_dictionary() for record in records],
            schema=DatasetTableSchema.to_polars_schema(),
        )
        return table.to_dicts()

    def test_a_0_x_scene_has_a_record_of_every_key_frame(self) -> None:
        """
        Input: the 0.x scene, which t4-devkit loads as 1.0 records with a sample per frame.
        Expected: one record per key frame. Its lidar frames are the files of the frames, with
          no frame index, and its lidar source keeps the 0.x sensor token. The record of frame
          2 has the two boxes with their counts and names the mask file of the frame.
        Check: the sample ids and, of the record of frame 2, the lidar paths in sweep order,
          the frame indices, the source, the boxes, the mask and the image.
        """
        rows = self._rows(self._generator(_V0))

        self.assertEqual([row["sample_id"] for row in rows], ["sample0", "sample2", "sample4"])
        lidar_frames = rows[1]["lidar_frames"]
        self.assertEqual(
            [frame["lidar_pointcloud_relative_path"] for frame in lidar_frames],
            [f"{_V0}/{_SCENE}/data/LIDAR_TOP/{frame:05d}.pcd.bin" for frame in (2, 1, 0, 3, 4)],
        )
        self.assertEqual({frame["lidar_pointcloud_frame_index"] for frame in lidar_frames}, {None})
        self.assertEqual(
            [
                (source["channel_name"], source["sensor_token"])
                for source in rows[1]["lidar_sources"]
            ],
            [("LIDAR_TOP", "lidar_sensor")],
        )
        self.assertEqual(
            [
                (
                    box["box3d_instance_id"],
                    box["box3d_label_name"],
                    box["box3d_num_lidar_points"],
                    box["box3d_num_radar_points"],
                    box["box3d_valid"],
                )
                for box in rows[1]["boxes_3d"]
            ],
            [("car0", "car", NUM_POINTS_IN_CAR, 1, True), ("ped0", "pedestrian", 3, 0, True)],
        )
        self.assertEqual(
            lidar_frames[0]["lidar_pointcloud_semantic_mask_relative_path"],
            f"{_V0}/{_SCENE}/lidarseg/annotation/00002.bin",
        )
        image = rows[1]["image_frames"][0][0]
        self.assertEqual(image["image_relative_path"], f"{_V0}/{_SCENE}/data/CAM_FRONT/00002.jpg")
        self.assertEqual((image["image_width"], image["image_height"]), IMAGE_SIZE)
        self.assertIsNone(image["image_frame_index"])

    def test_the_migrated_scene_has_the_records_of_the_0_x_scene(self) -> None:
        """
        Input: the 0.x scene and the same scene migrated to T4dataset 1.0, with sample records
          and with a record of every lidar frame (non_key_frames).
        Expected: the records of the two are equal in everything but the file layout: the
          paths, the frame indices and the sensor token of the lidar source.
        """
        for non_key_frames in (False, True):
            with self.subTest(non_key_frames=non_key_frames):
                v0_rows = self._rows(self._generator(_V0, non_key_frames))
                v1_rows = self._rows(self._generator(_V1, non_key_frames))

                self.assertEqual(_without_file_layout(v1_rows), _without_file_layout(v0_rows))

    def test_the_frames_of_a_migrated_scene_are_addressed_in_the_files_of_their_channels(
        self,
    ) -> None:
        """
        Input: the migrated scene.
        Expected: every lidar frame of the record of frame 2 names the Parquet file of the
          channel with its frame index and no pack location, the labelled frame names the
          label file of the channel as its mask, and the camera frames name the video with
          the index of their frame among the camera frames.
        Check: the paths, indices, pack locations and masks of the record of frame 2.
        """
        row = self._rows(self._generator(_V1))[1]

        lidar_frames = row["lidar_frames"]
        self.assertEqual(
            {frame["lidar_pointcloud_relative_path"] for frame in lidar_frames},
            {f"{_V1}/{_SCENE}/{_LIDAR_FILE}"},
        )
        self.assertEqual(
            [frame["lidar_pointcloud_frame_index"] for frame in lidar_frames], [2, 1, 0, 3, 4]
        )
        self.assertEqual({frame["lidar_pointcloud_t4pack_frame"] for frame in lidar_frames}, {None})
        self.assertEqual(
            [frame["lidar_pointcloud_semantic_mask_relative_path"] for frame in lidar_frames],
            [f"{_V1}/{_SCENE}/{_LABEL_FILE}", None, None, None, None],
        )
        self.assertEqual(
            [
                [(frame["image_relative_path"], frame["image_frame_index"]) for frame in sweep]
                for sweep in row["image_frames"]
            ],
            [[(f"{_V1}/{_SCENE}/{_VIDEO_FILE}", 1)], [(f"{_V1}/{_SCENE}/{_VIDEO_FILE}", 0)]],
        )

    def test_the_points_of_a_frame_are_the_same_from_both_scenes(self) -> None:
        """
        Input: the lidar frame of the record of frame 2 of the 0.x scene and of the migrated
          scene, read by the generator.
        Expected: both are the float32 matrix that was written for frame 2.
        """
        for dataset_name in (_V0, _V1):
            with self.subTest(dataset_name=dataset_name):
                generator = self._generator(dataset_name)
                row = self._rows(generator)[1]

                points = generator._read_points(
                    LidarFrameDataModel.load_from_dictionary(row["lidar_frames"][0])
                )

                self.assertEqual(points.tobytes(), lidar_frame(2).tobytes())

    def test_a_box_without_a_point_count_gets_its_points_counted(self) -> None:
        """
        Input: the migrated scene with the point counts of its two boxes set to null, which is
          how T4dataset 1.0 stores a count that was never made. One box holds 6 points of the
          frame, the other none.
        Expected: the box with points has its 6 points and is valid, the empty box has none
          and is invalid, both have no radar points, and the generator logs that it counted
          two boxes.
        """
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        scene_root = Path(copy.name) / _V1 / _SCENE
        V0Migrator(self.root / _V0 / _SCENE, scene_root).migrate("scene", 1)
        table_path = scene_root / "annotation" / "sample_annotation.json"
        annotations = json.loads(table_path.read_text())
        for annotation in annotations:
            annotation["num_lidar_pts"] = annotation["num_radar_pts"] = None
        table_path.write_text(json.dumps(annotations))

        with self.assertLogs(level="INFO") as logs:
            boxes = self._rows(self._generator(_V1, root=Path(copy.name)))[1]["boxes_3d"]

        self.assertEqual(
            [
                (
                    box["box3d_instance_id"],
                    box["box3d_num_lidar_points"],
                    box["box3d_num_radar_points"],
                    box["box3d_valid"],
                )
                for box in boxes
            ],
            [("car0", NUM_POINTS_IN_CAR, 0, True), ("ped0", 0, 0, False)],
        )
        self.assertTrue(
            any("counted the lidar points of 2 boxes" in message for message in logs.output)
        )

    def test_a_0_x_frame_names_its_source_index_file(self) -> None:
        """
        Input: a 0.x scene whose lidar frames name an info file, which the 1.0 records
          t4-devkit loads the scene as do not carry.
        Expected: the lidar frame of every record names the info file of its frame as its
          per-point source index, relative to the database root.
        """
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        scene_root = Path(copy.name) / _V0 / _SCENE
        write_v0_scene(scene_root)
        table_path = scene_root / "annotation" / "sample_data.json"
        sample_data = json.loads(table_path.read_text())
        for record in sample_data:
            if record["fileformat"] == "pcd.bin":
                record["info_filename"] = record["filename"] + ".info"
        table_path.write_text(json.dumps(sample_data))

        rows = self._rows(self._generator(_V0, root=Path(copy.name)))

        self.assertEqual(
            [row["lidar_frames"][0]["lidar_pointcloud_source_relative_path"] for row in rows],
            [f"{_V0}/{_SCENE}/data/LIDAR_TOP/{frame:05d}.pcd.bin.info" for frame in (0, 2, 4)],
        )

    def test_a_migrated_scene_without_boxes_has_no_instance_table(self) -> None:
        """
        Input: a scene without boxes and point labels, migrated to T4dataset 1.0, which writes
          no instance table for it.
        Expected: the scene has no instance table, and still a record per key frame, each
          without boxes.
        """
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        root = Path(copy.name)
        write_v0_scene(root / _V0 / _SCENE, labelled_frame=None)
        V0Migrator(root / _V0 / _SCENE, root / _V1 / _SCENE).migrate("scene", 1)

        rows = self._rows(self._generator(_V1, root=root))

        self.assertFalse((root / _V1 / _SCENE / "annotation" / "instance.json").exists())
        self.assertEqual([len(row["boxes_3d"]) for row in rows], [0, 0, 0])

    def test_a_labelled_sweep_of_a_0_x_scene_is_no_sample(self) -> None:
        """
        Input: a 0.x scene whose point labels are on frame 1, a sweep between the key frames 0
          and 2. t4-devkit loads a 0.x frame with point labels as a key frame.
        Expected: the records are the three key frames of the 0.x scene, the sweep is none of
          them, and with non_key_frames it is a record that is not a key frame.
        Check: the sample ids, and the key frame flag of every record with non_key_frames.
        """
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        scene_root = Path(copy.name) / _V0 / _SCENE
        write_v0_scene(scene_root)
        table_path = scene_root / "annotation" / "lidarseg.json"
        lidarseg = json.loads(table_path.read_text())
        lidarseg[0]["sample_data_token"] = "lidar1"
        table_path.write_text(json.dumps(lidarseg))

        rows = self._rows(self._generator(_V0, root=Path(copy.name)))
        frame_rows = self._rows(self._generator(_V0, non_key_frames=True, root=Path(copy.name)))

        self.assertEqual([row["sample_id"] for row in rows], ["sample0", "sample2", "sample4"])
        self.assertEqual(
            [row["lidar_frames"][0]["lidar_keyframe"] for row in frame_rows],
            [True, False, True, False, True],
        )

    def test_a_camera_frame_marked_invalid_is_left_out(self) -> None:
        """
        Input: a 0.x scene whose camera frame of sample 2 is marked invalid and is no key
          frame, as a camera that was not synchronized is recorded.
        Expected: the record of sample 2 has no image, the record of sample 4 has none in the
          sweep of sample 2, the other images are kept, and the frame left out is logged.
        Check: the image frame ids of the records of samples 2 and 4, and the log line.
        """
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        scene_root = Path(copy.name) / _V0 / _SCENE
        write_v0_scene(scene_root)
        table_path = scene_root / "annotation" / "sample_data.json"
        sample_data = json.loads(table_path.read_text())
        for record in sample_data:
            if record["token"] == "cam2":
                record.update(is_key_frame=False, is_valid=False)
        table_path.write_text(json.dumps(sample_data))

        generator = self._generator(_V0, root=Path(copy.name))
        with self.assertLogs(
            "autoware_ml.databases.t4dataset.t4records_generator", level="INFO"
        ) as logs:
            rows = self._rows(generator)

        image_ids = {
            row["sample_id"]: [
                [image["image_frame_id"] for image in frame] for frame in row["image_frames"]
            ]
            for row in rows
        }
        self.assertEqual(image_ids["sample2"], [[], ["cam0"]])
        self.assertEqual(image_ids["sample4"], [["cam4"], [], ["cam0"]])
        self.assertTrue(
            any("left out 1 camera frames marked invalid" in line for line in logs.output),
            logs.output,
        )

    def test_a_lidar_channel_the_scene_does_not_record_is_rejected(self) -> None:
        """
        Input: the 0.x scene, which records LIDAR_TOP, read as a database of LIDAR_CONCAT.
        Expected: a ValueError that names the channel no sample has a frame of.
        """
        generator = self._generator(_V0, lidar_channel=LidarChannel.LIDAR_CONCAT)

        with self.assertRaisesRegex(ValueError, "none with a LIDAR_CONCAT frame"):
            generator.generate_dataset_records()
