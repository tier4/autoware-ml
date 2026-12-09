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

import numpy as np
import polars as pl
import pytest
import torch

from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.datamodule.common.detection2d import Detection2DTask
from autoware_ml.types.dataset import Box2DSource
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


def records(rows: Sequence[tuple[list[dict] | None, str | None]]) -> pl.DataFrame:
    """
    Record table of records with the keyframes of CAM_FRONT, CAM_BACK and CAM_LEFT.

    Args:
      rows: 2D boxes and their source of every record.

    Returns:
      pl.DataFrame: The records, with the columns the task reads.
    """
    columns = (
        DatasetTableSchema.BOXES_2D,
        DatasetTableSchema.BOXES_2D_SOURCE,
        DatasetTableSchema.IMAGE_FRAMES,
    )
    cameras = [[frame("CAM_FRONT"), frame("CAM_BACK"), frame("CAM_LEFT")]]
    return pl.DataFrame(
        {
            DatasetTableSchema.BOXES_2D.name: [boxes for boxes, _ in rows],
            DatasetTableSchema.BOXES_2D_SOURCE.name: [source for _, source in rows],
            DatasetTableSchema.IMAGE_FRAMES.name: [cameras for _ in rows],
        },
        schema={column.name: column.dtype for column in columns},
    )


def build_task(
    rows: Sequence[tuple[list[dict] | None, str | None]],
    box2d_sources: Sequence[str] = ("object_ann",),
) -> Detection2DTask:
    """
    2D detection task over the given records.

    Args:
      rows: 2D boxes and their source of every record.
      box2d_sources: Sources the task serves.

    Returns:
      Detection2DTask: Task serving those records.
    """
    return Detection2DTask(
        database_root_path=_ROOT,
        dataset_records_dataframe=records(rows),
        taxonomy=_TAXONOMY,
        box2d_sources=box2d_sources,
    )


def test_boxes_follow_the_given_cameras_with_the_box_middle_as_center() -> None:
    # A box of the records has no object center, so the center fields hold its middle; a
    # camera without boxes is an image without objects
    task = build_task(
        [
            (
                [
                    box("CAM_FRONT", "car", (10.0, 20.0, 30.0, 60.0)),
                    box("CAM_BACK", "pedestrian", (0.0, 0.0, 4.0, 8.0)),
                    box("CAM_FRONT", "bicycle", (100.0, 100.0, 110.0, 130.0)),
                ],
                "object_ann",
            )
        ]
    )

    sample = task.get_camera_boxes(0, ["CAM_BACK", "CAM_LEFT", "CAM_FRONT"])

    assert [boxes.tolist() for boxes in sample.gt_bboxes_2d] == [
        [[0.0, 0.0, 4.0, 8.0, 2.0, 4.0]],
        [],
        [[10.0, 20.0, 30.0, 60.0, 20.0, 40.0], [100.0, 100.0, 110.0, 130.0, 105.0, 115.0]],
    ]
    assert [labels.tolist() for labels in sample.gt_labels_2d] == [[1], [], [0, _IGNORE]]
    assert sample.gt_bboxes_2d[1].shape == (0, len(Box2DFieldIndex))
    assert {boxes.dtype for boxes in sample.gt_bboxes_2d} == {torch.float32}
    assert {labels.dtype for labels in sample.gt_labels_2d} == {torch.int32}


def test_the_data_sample_holds_every_camera_in_record_order() -> None:
    task = build_task([([box("CAM_LEFT", "car", (1.0, 2.0, 3.0, 4.0))], "object_ann")])

    sample = task.get_data_sample(0).detection2d_gt_sample

    assert sample is not None
    assert [len(boxes) for boxes in sample.gt_bboxes_2d] == [0, 0, 1]
    assert task.sample_camera_names(0) == ("CAM_FRONT", "CAM_BACK", "CAM_LEFT")


def test_refuses_a_camera_the_record_lacks() -> None:
    task = build_task([([], "object_ann")])

    with pytest.raises(ValueError, match="CAM_RIGHT"):
        task.get_camera_boxes(0, ["CAM_FRONT", "CAM_RIGHT"])


@pytest.mark.parametrize(
    ("rows", "box2d_sources"),
    [
        # A scene without 2D boxes would train its images as images without objects
        ([([], "object_ann"), (None, None)], ("object_ann",)),
        # Refined projections are not served unless asked for
        ([([], "projected_3d_refined")], ("object_ann",)),
    ],
)
def test_refuses_records_of_a_source_it_does_not_serve(
    rows: Sequence[tuple[list[dict] | None, str | None]], box2d_sources: Sequence[str]
) -> None:
    with pytest.raises(ValueError, match="source"):
        build_task(rows, box2d_sources)


def test_refuses_an_empty_choice_of_sources() -> None:
    # Even over no records, a task serving no source is a config mistake
    with pytest.raises(ValueError, match="at least one source"):
        build_task([], box2d_sources=())


def test_serves_every_source_it_is_given() -> None:
    task = build_task(
        [([], "object_ann"), ([], "projected_3d_refined")],
        box2d_sources=(Box2DSource.OBJECT_ANN, "projected_3d_refined"),
    )

    assert task.box2d_sources == frozenset(Box2DSource)


def test_refuses_a_record_table_without_the_2d_box_columns() -> None:
    with pytest.raises(ValueError, match="Rebuild the database cache"):
        Detection2DTask(
            database_root_path=_ROOT,
            dataset_records_dataframe=records([([], "object_ann")]).drop(
                DatasetTableSchema.BOXES_2D_SOURCE.name
            ),
            taxonomy=_TAXONOMY,
            box2d_sources=("object_ann",),
        )


def test_an_untrained_name_maps_to_the_ignore_index_and_an_unknown_name_raises() -> None:
    task = build_task([([box("CAM_FRONT", "bicycle", (0.0, 0.0, 1.0, 1.0))], "object_ann")])
    assert task.class_indices == {"bicycle": _IGNORE}

    with pytest.raises(KeyError):
        build_task([([box("CAM_FRONT", "truck", (0.0, 0.0, 1.0, 1.0))], "object_ann")])
