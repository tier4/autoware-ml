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

"""Tests for the 2D boxes the detection task reads out of a record."""

from __future__ import annotations

from collections.abc import Sequence

import unittest

import numpy as np
import polars as pl
import torch

from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.datamodule.common.detection2d import Detection2DTask
from autoware_ml.types.geometry import Box2DFieldIndex

_ROOT = "/data/t4dataset"
_IGNORE = -1
# Taxonomy that trains car and pedestrian and leaves bicycle out
_TAXONOMY = LabelTaxonomy(
    LabelVocabulary({name: name for name in ("car", "pedestrian", "bicycle")}),
    ("car", "pedestrian"),
    {"car": "car", "pedestrian": "pedestrian", "bicycle": None},
    _IGNORE,
)


def frame(channel: str) -> dict:
    """
    Record table row of the keyframe of one camera, its id named after the camera.

    Args:
      channel: Camera channel name.

    Returns:
      dict: Image frame as the record table stores it.
    """
    return ImageFrameDataModel(
        image_frame_id=f"{channel}-token",
        image_keyframe=True,
        image_sensor_id=f"{channel}-sensor",
        image_sensor_channel_name=channel,
        image_timestamp_seconds=0.0,
        image_relative_path=f"data/{channel}/00000.jpg",
        image_height=1080,
        image_width=1920,
        cam2img=np.eye(3),
        image_distortion_coefficients=[],
        image_distortion_model="",
        image_sensor_to_ego_pose_matrix=np.eye(4),
        image_frame_ego_pose_to_global_matrix=np.eye(4),
        lidar2cam=np.eye(4),
        lidar2img=np.eye(4),
    ).to_dictionary()


def box(channel: str, label: str, extent: Sequence[float]) -> dict:
    """
    Record table entry of one 2D box on the keyframe of a camera.

    Args:
      channel: Camera of the frame the box is drawn on.
      label: Fine label name of the box.
      extent: (x_min, y_min, x_max, y_max) of the box, in pixels.

    Returns:
      dict: Box as the record table stores it.
    """
    return Box2DDataModel(
        box2d_params=np.asarray(extent, dtype=np.float64),
        box2d_image_frame_id=f"{channel}-token",
        box2d_annotation_id=f"{channel}-{label}-{extent[0]}",
        box2d_instance_id="instance",
        box2d_dataset_label_name=label,
        box2d_label_name=label,
        box2d_attributes=set(),
    ).to_dictionary()


def records(rows: Sequence[list[dict] | None]) -> pl.DataFrame:
    """
    Record table of records with the keyframes of CAM_FRONT, CAM_BACK and CAM_LEFT.

    Args:
      rows: 2D boxes of every record, None for a scene without 2D boxes.

    Returns:
      pl.DataFrame: The records, with the columns the task reads.
    """
    columns = (DatasetTableSchema.BOXES_2D, DatasetTableSchema.IMAGE_FRAMES)
    cameras = [[frame("CAM_FRONT"), frame("CAM_BACK"), frame("CAM_LEFT")]]
    return pl.DataFrame(
        {
            DatasetTableSchema.BOXES_2D.name: list(rows),
            DatasetTableSchema.IMAGE_FRAMES.name: [cameras for _ in rows],
        },
        schema={column.name: column.dtype for column in columns},
    )


def build_task(rows: Sequence[list[dict] | None]) -> Detection2DTask:
    """
    2D detection task over the given records.

    Args:
      rows: 2D boxes of every record.

    Returns:
      Detection2DTask: Task serving those records.
    """
    return Detection2DTask(
        database_root_path=_ROOT,
        dataset_records_dataframe=records(rows),
        taxonomy=_TAXONOMY,
    )


class TestDetection2DTask(unittest.TestCase):
    """Tests for the 2D boxes Detection2DTask serves per camera."""

    def test_boxes_follow_the_given_frames_with_the_box_middle_as_center(self) -> None:
        """
        Test that the boxes are served per given frame, in the given order.

        Input: one record with two boxes on CAM_FRONT and one on CAM_BACK, read on the frames
            of CAM_BACK, CAM_LEFT and CAM_FRONT in that order.
        Expected: one entry per frame in that order; CAM_LEFT, without boxes, is an empty
            (0, 6) entry. The center fields hold the middle of each box, since the records
            store no object center. The untrained bicycle gets the ignore index.
        Check: the box rows, the labels, the shape of the empty entry and the dtypes.
        """
        task = build_task(
            [
                [
                    box("CAM_FRONT", "car", (10.0, 20.0, 30.0, 60.0)),
                    box("CAM_BACK", "pedestrian", (0.0, 0.0, 4.0, 8.0)),
                    box("CAM_FRONT", "bicycle", (100.0, 100.0, 110.0, 130.0)),
                ]
            ]
        )

        sample = task.get_camera_boxes(0, ["CAM_BACK-token", "CAM_LEFT-token", "CAM_FRONT-token"])

        self.assertEqual(
            [boxes.tolist() for boxes in sample.gt_bboxes_2d],
            [
                [[0.0, 0.0, 4.0, 8.0, 2.0, 4.0]],
                [],
                [
                    [10.0, 20.0, 30.0, 60.0, 20.0, 40.0],
                    [100.0, 100.0, 110.0, 130.0, 105.0, 115.0],
                ],
            ],
        )
        self.assertEqual(
            [labels.tolist() for labels in sample.gt_labels_2d], [[1], [], [0, _IGNORE]]
        )
        self.assertEqual(sample.gt_bboxes_2d[1].shape, (0, len(Box2DFieldIndex)))
        self.assertEqual({boxes.dtype for boxes in sample.gt_bboxes_2d}, {torch.float32})
        self.assertEqual({labels.dtype for labels in sample.gt_labels_2d}, {torch.int32})

    def test_the_data_sample_holds_every_camera_in_record_order(self) -> None:
        """
        Test that get_data_sample serves every camera of the sample time in record order.

        Input: one record whose frames are CAM_FRONT, CAM_BACK, CAM_LEFT, with one box on
            CAM_LEFT.
        Expected: three entries in record order, the box in the last one.
        Check: the number of boxes of every entry.
        """
        task = build_task([[box("CAM_LEFT", "car", (1.0, 2.0, 3.0, 4.0))]])

        sample = task.get_data_sample(0).detection2d_gt_sample

        self.assertIsNotNone(sample)
        self.assertEqual([len(boxes) for boxes in sample.gt_bboxes_2d], [0, 0, 1])

    def test_refuses_records_of_a_scene_without_2d_boxes(self) -> None:
        """
        Test that binding fails on a record whose box list is null.

        Input: two records, the first with an empty box list, the second with a null one.
        Expected: a ValueError counting the null record, since its images would otherwise
            train as images without objects. It names both causes of a null box list: a
            database built without box2d_pipelines and a scene without 2D annotations. The
            empty list is an annotated image without objects and passes.
        Check: the count and the two causes in the error message.
        """
        with self.assertRaises(ValueError) as raised:
            build_task([[], None])

        message = str(raised.exception)
        self.assertIn("null in 1 of 2 records", message)
        self.assertIn("sets box2d_pipelines", message)
        self.assertIn("scenarios without 2D annotations", message)

    def test_refuses_a_record_table_without_the_2d_box_columns(self) -> None:
        """
        Test that a record table built before the 2D boxes is refused.

        Input: records without the 2D box column.
        Expected: a ValueError asking to rebuild the database cache.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "Rebuild the database cache"):
            Detection2DTask(
                database_root_path=_ROOT,
                dataset_records_dataframe=records([[]]).drop(DatasetTableSchema.BOXES_2D.name),
                taxonomy=_TAXONOMY,
            )

    def test_an_untrained_name_maps_to_the_ignore_index(self) -> None:
        """
        Test that a fine name the taxonomy leaves untrained maps to the ignore index.

        Input: one bicycle box, which the taxonomy maps to None.
        Expected: the class index of bicycle is the ignore index.
        Check: class_indices.
        """
        task = build_task([[box("CAM_FRONT", "bicycle", (0.0, 0.0, 1.0, 1.0))]])

        self.assertEqual(task.class_indices, {"bicycle": _IGNORE})

    def test_an_unknown_name_raises(self) -> None:
        """
        Test that a fine name outside the taxonomy fails binding.

        Input: one truck box, a name the vocabulary does not hold.
        Expected: a KeyError when the task is built.
        Check: the raised error.
        """
        with self.assertRaises(KeyError):
            build_task([[box("CAM_FRONT", "truck", (0.0, 0.0, 1.0, 1.0))]])

    def test_select_columns_keeps_the_2d_boxes_and_the_image_frames_only(self) -> None:
        """
        Test that the task keeps only the columns it reads.

        Input: records with the task columns and an unrelated timestamp column.
        Expected: the task holds the 2D boxes and the image frames, nothing else.
        Check: the columns of the bound records.
        """
        task = Detection2DTask(
            database_root_path=_ROOT,
            dataset_records_dataframe=records([[]]).with_columns(timestamp=pl.lit(1.0)),
            taxonomy=_TAXONOMY,
        )

        self.assertEqual(task.dataset_records_dataframe.columns, list(Detection2DTask.COLUMNS))

    def test_log_dataset_info_counts_across_records_and_skips_the_empty_ones(self) -> None:
        """
        Test that the logged counts span the records, the most frequent label first.

        Input: three records over six labels, the middle one without boxes. Label "l1" has one
            box, "l2" two, up to "l6" with six, and the labels first appear in the reverse of
            their frequency order. Six labels make an unsorted count match the expected order
            by chance once in 720 runs.
        Expected: l6 6, l5 5, ..., l1 1 in that order, and the empty record adds no null class.
        Check: the logged record count and class counts.
        """
        labels = tuple(f"l{count}" for count in range(1, 7))
        taxonomy = LabelTaxonomy(
            LabelVocabulary({label: label for label in labels}),
            labels,
            {label: label for label in labels},
            _IGNORE,
        )
        boxes = [
            box("CAM_FRONT", label, (float(index), 0.0, float(index) + 1.0, 1.0))
            for count, label in enumerate(labels, start=1)
            for index in range(count)
        ]
        task = Detection2DTask(
            database_root_path=_ROOT,
            # l1 to l4 in the first record, l5 and l6 in the last one
            dataset_records_dataframe=records([boxes[:10], [], boxes[10:]]),
            taxonomy=taxonomy,
        )

        with self.assertLogs("autoware_ml.datamodule.common.detection2d", level="INFO") as logs:
            task.log_dataset_info()

        self.assertEqual(
            logs.output,
            [
                "INFO:autoware_ml.datamodule.common.detection2d:Detection2DTask: 3 records.",
                "INFO:autoware_ml.datamodule.common.detection2d:Number of 2D boxes per class in "
                "the dataset: {'l6': 6, 'l5': 5, 'l4': 4, 'l3': 3, 'l2': 2, 'l1': 1}",
            ],
        )

    def test_log_dataset_info_on_records_without_any_box(self) -> None:
        """
        Test that a corpus without any 2D box logs empty counts.

        Input: two annotated records, both with an empty box list.
        Expected: the class counts are an empty dict.
        Check: the logged class counts.
        """
        task = build_task([[], []])

        with self.assertLogs("autoware_ml.datamodule.common.detection2d", level="INFO") as logs:
            task.log_dataset_info()

        self.assertEqual(
            logs.output[-1],
            "INFO:autoware_ml.datamodule.common.detection2d:Number of 2D boxes per class in "
            "the dataset: {}",
        )
