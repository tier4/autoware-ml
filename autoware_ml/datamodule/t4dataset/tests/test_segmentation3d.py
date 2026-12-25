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

"""Unit tests for the semantic labels the 3D segmentation task serves."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import polars as pl

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.t4channel.tests.channel_file_fixtures import write_point_label_file
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.datamodule.t4dataset.segmentation3d import T4Segmentation3DTask

VOCABULARY = LabelVocabulary(
    {"car": "car", "police_car": "car", "tree": "vegetation", "unpainted": None}
)
TAXONOMY = LabelTaxonomy(
    VOCABULARY, ("car", "vegetation"), {"car": "car", "vegetation": "vegetation"}, -1
)

# The record stores the mask path relative to the database root, the task joins it onto the root
MASK_RELATIVE_PATH = "db_v1/scene/dataset_v1/data/lidar_token/0.bin"
# A T4dataset 1.0 scene keeps the labels of a lidar channel in one Parquet file
LABEL_FILE_RELATIVE_PATH = "db_v1/scene/1/annotation/lidarseg/LIDAR_TOP.parquet"


def build_records_dataframe(
    mask_path: str | None, categories: dict[str, int], frame_index: int | None = None
) -> pl.DataFrame:
    """Build a one row record table holding a lidar frame and a category mapping."""
    lidar_frame = {
        "lidar_frame_id": "frame",
        "lidar_keyframe": True,
        "lidar_sensor_id": "lidar",
        "lidar_sensor_channel_name": "LIDAR_TOP",
        "lidar_timestamp_seconds": 0.0,
        "lidar_pointcloud_relative_path": "db_v1/scene/dataset_v1/data/lidar_token/0.pcd.bin",
        "lidar_pointcloud_source_relative_path": None,
        "lidar_pointcloud_num_features": 5,
        "box3d_coordinate_to_ego_pose_matrix": np.eye(4).tolist(),
        "lidar_frame_ego_pose_to_global_matrix": np.eye(4).tolist(),
        "lidar_sensor_to_lidar_sweep_matrix": np.eye(4).tolist(),
        "box3d_coordinate_to_lidar_sensor_matrix": np.eye(4).tolist(),
        "lidar_pointcloud_semantic_mask_relative_path": mask_path,
        "lidar_pointcloud_frame_index": frame_index,
    }
    return pl.DataFrame(
        {
            DatasetTableSchema.LIDAR_FRAMES.name: [[lidar_frame]],
            DatasetTableSchema.CATEGORY_MAPPING.name: [
                {
                    "category_names": list(categories),
                    "category_indices": list(categories.values()),
                }
            ],
        },
        schema={
            DatasetTableSchema.LIDAR_FRAMES.name: DatasetTableSchema.LIDAR_FRAMES.dtype,
            DatasetTableSchema.CATEGORY_MAPPING.name: DatasetTableSchema.CATEGORY_MAPPING.dtype,
        },
    )


class TestT4Segmentation3DTask(unittest.TestCase):
    """Resolution of the raw semantic mask into the class indices of the taxonomy."""

    def setUp(self) -> None:
        """Write a semantic mask holding one raw category index per point."""
        self.root = Path(tempfile.mkdtemp())
        mask_path = self.root / MASK_RELATIVE_PATH
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.array([0, 1, 2, 3], dtype=np.uint8).tofile(mask_path)

    def _build_task(
        self,
        mask_path: str | None = MASK_RELATIVE_PATH,
        frame_index: int | None = None,
        **categories: int,
    ) -> T4Segmentation3DTask:
        """Build the task over a one row record table."""
        return T4Segmentation3DTask(
            database_root_path=str(self.root),
            dataset_records_dataframe=build_records_dataframe(mask_path, categories, frame_index),
            taxonomy=TAXONOMY,
        )

    def _write_label_file(self) -> None:
        """Write a T4dataset 1.0 label file whose second frame carries the labels 2, 0, 1, 3."""
        write_point_label_file(self.root / LABEL_FILE_RELATIVE_PATH, [4, [2, 0, 1, 3]])

    def test_reads_the_labels_of_the_frame_from_the_label_file_of_a_channel(self) -> None:
        """
        Input: a label file whose second frame carries the raw labels 2, 0, 1, 3, and a record
        that names the file with the frame index 1 and maps car, police_car, tree and unpainted
        to the indices 0 to 3.
        Expected: the semantic mask of the sample is the labels of the second frame resolved
        through the taxonomy: 1, 0, 0, -1.
        """
        self._write_label_file()
        task = self._build_task(
            mask_path=LABEL_FILE_RELATIVE_PATH,
            frame_index=1,
            car=0,
            police_car=1,
            tree=2,
            unpainted=3,
        )

        sample = task.get_data_sample(0)

        assert sample.segmentation3d_gt_sample is not None
        self.assertEqual(sample.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [1, 0, 0, -1])

    def test_a_label_file_mask_without_a_frame_index_is_rejected(self) -> None:
        """
        Input: a record whose semantic mask path names a label file and that has no frame index.
        Expected: getting the sample raises a ValueError that says the mask has no frame index.
        """
        self._write_label_file()
        task = self._build_task(mask_path=LABEL_FILE_RELATIVE_PATH, car=0)

        with self.assertRaisesRegex(ValueError, "without a frame index"):
            task.get_data_sample(0)

    def test_resolves_every_category_through_the_taxonomy(self) -> None:
        task = self._build_task(car=0, police_car=1, tree=2, unpainted=3)

        sample = task.get_data_sample(0)

        assert sample.segmentation3d_gt_sample is not None
        self.assertEqual(sample.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [0, 0, 1, -1])
        self.assertEqual(sample.segmentation3d_gt_sample.ignore_index, -1)

    def test_rejects_a_raw_index_the_record_does_not_name(self) -> None:
        task = self._build_task(car=0, police_car=1, tree=2)

        with self.assertRaisesRegex(ValueError, "does not name"):
            task.get_data_sample(0)

    def test_a_frame_without_a_semantic_mask_is_rejected(self) -> None:
        task = self._build_task(mask_path=None, car=0)

        with self.assertRaisesRegex(ValueError, "carries no semantic mask"):
            task.get_data_sample(0)

    def test_keeps_only_the_columns_it_reads(self) -> None:
        task = self._build_task(car=0, police_car=1, tree=2, unpainted=3)

        assert task.dataset_records_dataframe is not None
        self.assertEqual(
            task.dataset_records_dataframe.columns,
            [DatasetTableSchema.LIDAR_FRAMES.name, DatasetTableSchema.CATEGORY_MAPPING.name],
        )
