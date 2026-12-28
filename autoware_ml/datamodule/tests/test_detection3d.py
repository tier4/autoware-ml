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

"""Tests for the boxes the T4 detection task reads out of a record."""

from __future__ import annotations

import logging
import unittest

import numpy as np
import torch
import polars as pl
import pytest

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.datamodule.common.detection3d import Detection3DTask, box_instance_ids
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.types.geometry import Box3DFieldIndex

_ROOT = "/data/t4dataset"
_LABELS = ("a", "b", "c", "d", "car", "pedestrian", "bicycle")
# Taxonomy that trains every label of the test boxes as its own class
_TAXONOMY = LabelTaxonomy(
    LabelVocabulary({name: name for name in _LABELS}),
    _LABELS,
    {name: name for name in _LABELS},
    -1,
)


def box(
    instance: str,
    label_name: str,
    valid: bool = True,
    attributes: list[str] | None = None,
    fields: dict[Box3DFieldIndex, float] | None = None,
) -> dict:
    """
    Record table entry of one box.

    Args:
      instance: Instance id of the box.
      label_name: Trained label name of the box.
      valid: Validity flag of the box.
      attributes: Attribute names of the box.
      fields: Box parameters overriding the unit box at the origin.

    Returns:
      dict: Box as the record table stores it.
    """
    params = np.zeros(len(Box3DFieldIndex), dtype=np.float64)
    params[Box3DFieldIndex.LENGTH : Box3DFieldIndex.YAW] = 1.0
    for index, value in (fields or {}).items():
        params[index] = value
    return {
        "box3d_params": params.tolist(),
        "box3d_instance_id": instance,
        "box3d_dataset_label_name": label_name,
        "box3d_label_name": label_name,
        "box3d_num_lidar_points": 8,
        "box3d_num_radar_points": 0,
        "box3d_valid": valid,
        "box3d_attributes": attributes or [],
        "box3d_coordinate": "gravity_center",
    }


def build_task(boxes: list[dict]) -> Detection3DTask:
    """
    Detection task over a single record carrying the given boxes.

    Args:
      boxes: Boxes of the record, as the record table stores them.

    Returns:
      Detection3DTask: Task serving that one record.
    """
    return build_task_with_status(boxes, status=None)


def test_every_box_keeps_its_attributes_and_an_unseen_box_stays() -> None:
    # A box with no lidar points is still a valid target. The training filters and the
    # metrics apply the point count, so the dataset serves it
    task = build_task(
        [
            box("a", "bicycle", True, ["vehicle_state.parked"]),
            box("b", "car", False, ["vehicle_state.moving"]),
            box("c", "pedestrian", True, []),
        ]
    )

    boxes = task.get_data_sample(0).detection3d_gt_bboxes_3d

    assert boxes.bbox_label_names == ["bicycle", "car", "pedestrian"]
    assert boxes.bbox_attributes == [["vehicle_state.parked"], ["vehicle_state.moving"], []]


def test_the_served_boxes_do_not_share_memory_with_the_record_table() -> None:
    """
    Input: a record with one box, read twice, with the boxes of the first sample moved in
        place as the global augmentations do.
    Expected: the record table keeps the boxes as stored. The task hands the box constructor
        a view into the table, and a tensor sharing it would write every augmentation back,
        so a persistent worker would serve boxes that no longer match the reloaded points.
    Check: the stored row and the boxes of the second sample.
    """
    task = build_task([box("a", "car", fields={Box3DFieldIndex.X: 10.0, Box3DFieldIndex.Y: 2.0})])

    first = task.get_data_sample(0)
    assert first.detection3d_gt_bboxes_3d is not None
    first.detection3d_gt_bboxes_3d.bbox_params[:, : Box3DFieldIndex.Z] = torch.tensor([7.82, -6.55])

    stored = (
        task.dataset_records_dataframe.item(0, DatasetTableSchema.BOXES_3D.name)
        .struct.field("box3d_params")
        .to_numpy()
    )
    np.testing.assert_array_equal(stored[0, : Box3DFieldIndex.Z], [10.0, 2.0])
    second = task.get_data_sample(0)
    assert second.detection3d_gt_bboxes_3d is not None
    assert torch.equal(
        second.detection3d_gt_bboxes_3d.bbox_params[0, : Box3DFieldIndex.Z],
        torch.tensor([10.0, 2.0]),
    )


def test_a_record_without_boxes_carries_no_attributes() -> None:
    boxes = build_task([]).get_data_sample(0).detection3d_gt_bboxes_3d

    assert len(boxes) == 0
    assert boxes.bbox_attributes == []


def test_a_box_without_a_velocity_is_served_as_stored() -> None:
    # The task serves the records as they are. BBoxesPhysicalFilter in the pipeline turns the
    # non finite velocity of an unannotated box into a standstill.
    task = build_task(
        [
            box(
                "a",
                "car",
                fields={Box3DFieldIndex.VELOCITY_X: np.nan, Box3DFieldIndex.VELOCITY_Y: np.nan},
            ),
            box(
                "b",
                "car",
                fields={Box3DFieldIndex.VELOCITY_X: 3.0, Box3DFieldIndex.VELOCITY_Y: -1.0},
            ),
        ]
    )

    params = task.get_data_sample(0).detection3d_gt_bboxes_3d.bbox_params

    velocities = params[:, Box3DFieldIndex.VELOCITY_X : Box3DFieldIndex.VELOCITY_Z]
    assert torch.isnan(velocities[0]).all()
    assert velocities[1].tolist() == [3.0, -1.0]


def test_a_box_with_a_non_finite_geometry_is_served_for_the_pipeline_to_drop() -> None:
    # Dropping the boxes that cannot become a target is the job of BBoxesPhysicalFilter in the
    # pipeline, so the task keeps every stored box, geometry garbage included.
    task = build_task(
        [
            box("a", "car", fields={Box3DFieldIndex.WIDTH: 0.0}),
            box("b", "car", fields={Box3DFieldIndex.X: np.inf}),
            box("c", "car", fields={Box3DFieldIndex.YAW: np.nan}),
            box("d", "car", fields={Box3DFieldIndex.X: 5.0}),
        ]
    )

    boxes = task.get_data_sample(0).detection3d_gt_bboxes_3d

    assert len(boxes) == 4
    assert boxes.bbox_params[3, Box3DFieldIndex.X] == 5.0


def build_task_with_status(boxes: list[dict], status: bool | None) -> Detection3DTask:
    """
    Detection task over a single record carrying the cone and barrier annotation flag.

    Args:
      boxes: Boxes of the record, as the record table stores them.
      status: Whether cones and barriers are annotated in the record, None when unknown.

    Returns:
      Detection3DTask: Task serving that one record.
    """
    schema = DatasetTableSchema.to_polars_schema()
    columns = [
        DatasetTableSchema.BOXES_3D.name,
        DatasetTableSchema.TRAFFIC_CONE_BARRIER_BBOX_STATUS.name,
    ]
    records = pl.DataFrame(
        {columns[0]: [boxes], columns[1]: [status]},
        schema={column: schema[column] for column in columns},
    )
    return Detection3DTask(
        database_root_path=_ROOT, dataset_records_dataframe=records, taxonomy=_TAXONOMY
    )


def build_task_over_records(records_boxes: list[list[dict] | None]) -> Detection3DTask:
    """
    Detection task over several records.

    Args:
      records_boxes: Boxes of every record, as the record table stores them, None for a null
        box list.

    Returns:
      Detection3DTask: Task serving those records.
    """
    schema = DatasetTableSchema.to_polars_schema()
    columns = list(Detection3DTask.COLUMNS)
    records = pl.DataFrame(
        {columns[0]: records_boxes, columns[1]: [True] * len(records_boxes)},
        schema={column: schema[column] for column in columns},
    )
    return Detection3DTask(
        database_root_path=_ROOT, dataset_records_dataframe=records, taxonomy=_TAXONOMY
    )


class TestBoxInstanceIds(unittest.TestCase):
    """The object identity the task serves with every box."""

    def test_every_record_serves_the_ids_of_its_own_boxes(self) -> None:
        """
        Input: four records, two boxes, none, one box of the first record's instance, one box.
        Expected: every served box carries the hash of its own token, the empty record serves
          none, and an instance keeps its id across records.
        """
        task = build_task_over_records(
            [
                [box("x", "car"), box("y", "pedestrian")],
                [],
                [box("x", "car")],
                [box("z", "bicycle")],
            ]
        )

        served = [
            task.get_data_sample(index).detection3d_gt_bboxes_3d.bbox_instance_ids.tolist()
            for index in range(4)
        ]

        self.assertEqual(
            served,
            [
                BaseBBoxes3D.hash_instance_ids(["x", "y"]).tolist(),
                [],
                BaseBBoxes3D.hash_instance_ids(["x"]).tolist(),
                BaseBBoxes3D.hash_instance_ids(["z"]).tolist(),
            ],
        )

    def test_a_record_with_two_boxes_of_one_instance_is_refused(self) -> None:
        """
        Input: a record whose two boxes share an instance token, after a valid record.
        Expected: ValueError naming the second record, the tracking matching would read the two
          boxes as one object.
        """
        with self.assertRaisesRegex(ValueError, "Record 1 holds two boxes of one instance"):
            build_task_over_records([[box("x", "car")], [box("y", "car"), box("y", "pedestrian")]])

    def test_one_instance_in_two_records_is_accepted(self) -> None:
        """
        Input: one instance token in two records, once each.
        Expected: the task builds, an object repeats its token in every frame.
        """
        task = build_task_over_records([[box("x", "car")], [box("x", "car")]])

        self.assertEqual(len(task.box_instance_ids), 2)

    def test_a_box_without_an_instance_token_is_refused(self) -> None:
        """
        Input: a record of two boxes, one without an instance token.
        Expected: ValueError naming the empty field when the task is built, a box missing a
          field would shift the boxes of every later record.
        """
        broken = box("b", "pedestrian") | {"box3d_instance_id": None}

        with self.assertRaisesRegex(
            ValueError, r"1 boxes of the records leave \['box3d_instance_id'\]"
        ):
            build_task_with_status([box("a", "car"), broken], True)

    def test_the_instance_ids_of_a_table_without_boxes_are_int64(self) -> None:
        """
        Input: the instance tokens of a record table without a single box.
        Expected: an empty int64 array, as for a table with boxes.
        """
        instance_ids = box_instance_ids(pl.Series([], dtype=pl.String))

        self.assertEqual((instance_ids.dtype, instance_ids.shape), (np.int64, (0,)))


def test_records_without_the_cone_and_barrier_flag_column_are_rejected() -> None:
    """
    Every record table built by this version carries the flag column, so a table without it is
    a stale cache and is refused rather than read as "no flag".
    """
    schema = DatasetTableSchema.to_polars_schema()
    records = pl.DataFrame(
        {DatasetTableSchema.BOXES_3D.name: [[box("a", "car")]]},
        schema={DatasetTableSchema.BOXES_3D.name: schema[DatasetTableSchema.BOXES_3D.name]},
    )

    with pytest.raises(ValueError, match=DatasetTableSchema.TRAFFIC_CONE_BARRIER_BBOX_STATUS.name):
        Detection3DTask(
            database_root_path=_ROOT, dataset_records_dataframe=records, taxonomy=_TAXONOMY
        )


def test_select_columns_keeps_the_boxes_and_the_flag_only() -> None:
    task = build_task_with_status([box("a", "car")], True)

    assert task.dataset_records_dataframe.columns == list(Detection3DTask.COLUMNS)


@pytest.mark.parametrize("status", [True, False])
def test_the_cone_and_barrier_flag_is_read_from_the_record(status: bool) -> None:
    task = build_task_with_status([box("a", "car")], status)

    assert task.get_data_sample(0).detection3d_traffic_cone_barrier_bbox_status is status


def test_a_record_without_the_cone_and_barrier_flag_counts_as_annotated() -> None:
    """
    Input: a record whose scenario has no cone and barrier status.
    Expected: its sample carries True, as a record flagged as annotated.
    """
    task = build_task_with_status([box("a", "car")], None)

    assert task.get_data_sample(0).detection3d_traffic_cone_barrier_bbox_status is True


def test_str_names_the_task() -> None:
    assert str(build_task([])) == "Detection3DTask"


def test_log_dataset_info_reports_total_and_lidar_point_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    task = build_task(
        [
            box("a", "car"),
            {**box("b", "car"), "box3d_num_lidar_points": 0},
            box("c", "pedestrian"),
        ]
    )

    with caplog.at_level(logging.INFO, logger="autoware_ml.datamodule.common.detection3d"):
        task.log_dataset_info()

    assert "Number of bboxes per class in the dataset: " in caplog.text
    assert "Number of bboxes after filtering num_lidar_points > 0 per class: " in caplog.text
    assert "'car': 2" in caplog.text
    assert "'car': 1" in caplog.text
    assert "'pedestrian': 1" in caplog.text


def test_log_dataset_info_counts_across_records_and_skips_the_empty_ones(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Input: three records, the middle one without boxes.
    Expected: the counts span the records and the empty record adds no phantom class, since
        exploding an empty box list yields a null row rather than a box.
    Check: the logged counts.
    """
    schema = DatasetTableSchema.to_polars_schema()
    columns = list(Detection3DTask.COLUMNS)
    records = pl.DataFrame(
        {columns[0]: [[box("a", "car")], [], [box("b", "car")]], columns[1]: [True, None, False]},
        schema={column: schema[column] for column in columns},
    )
    task = Detection3DTask(
        database_root_path=_ROOT, dataset_records_dataframe=records, taxonomy=_TAXONOMY
    )

    with caplog.at_level(logging.INFO, logger="autoware_ml.datamodule.common.detection3d"):
        task.log_dataset_info()

    assert "Detection3DTask: 3 records." in caplog.text
    assert "Number of bboxes per class in the dataset: {'car': 2}" in caplog.text
    assert "per class: {'car': 2}" in caplog.text
    assert "None" not in caplog.text


def test_log_dataset_info_on_records_without_any_box(caplog: pytest.LogCaptureFixture) -> None:
    task = build_task([])

    with caplog.at_level(logging.INFO, logger="autoware_ml.datamodule.common.detection3d"):
        task.log_dataset_info()

    assert "Number of bboxes per class in the dataset: {}" in caplog.text
