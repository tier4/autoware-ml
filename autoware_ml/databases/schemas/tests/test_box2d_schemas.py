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

"""Unit tests for the 2D box schema of the records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import EllipsisType
import tempfile
import unittest

import numpy as np
import polars as pl
from pydantic import ValidationError

from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel, Box2DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetRecord, DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.types.dataset import Box2DSource


class TestBox2DSchema(unittest.TestCase):
    """Unit tests for Box2DDataModel and the boxes_2d columns of the records."""

    # More attributes than a set keeps sorted by chance, so the stored order shows the sorting
    _ATTRIBUTES = (
        "vehicle_state.driving",
        "occlusion_state.none",
        "truncation_state.non-truncated",
        "extremities_state.none",
        "pedestrian_state.standing",
        "cycle_state.with_rider",
        "emergency_state.none",
        "vehicle_state.parked",
    )

    @classmethod
    def _box(
        cls, params: Sequence[float], annotation_id: str = "annotation", channel: str = "CAM_FRONT"
    ) -> Box2DDataModel:
        """Build a car box of the given extent.

        Args:
            params: ``(x_min, y_min, x_max, y_max)`` of the box, in pixels.
            annotation_id: ID of the annotation.
            channel: Camera of the image the box is drawn on.

        Returns:
            The data model of the box.
        """
        return Box2DDataModel(
            box2d_params=np.asarray(params, dtype=np.float64),
            box2d_image_frame_id=f"frame_{channel}",
            box2d_annotation_id=annotation_id,
            box2d_instance_id="instance",
            box2d_dataset_label_name="vehicle.car",
            box2d_label_name="car",
            box2d_attributes=set(cls._ATTRIBUTES),
        )

    @staticmethod
    def _frame(channel: str) -> ImageFrameDataModel:
        """Build the frame of the sample time of one camera, the frame ``_box`` names.

        Args:
            channel: Camera of the frame.

        Returns:
            The image frame.
        """
        return ImageFrameDataModel(
            image_frame_id=f"frame_{channel}",
            image_keyframe=True,
            image_sensor_id=f"sensor_{channel}",
            image_sensor_channel_name=channel,
            image_timestamp_seconds=1.0,
            image_relative_path=f"samples/{channel}/a.jpg",
            image_height=1080,
            image_width=1440,
            cam2img=np.eye(3, dtype=np.float64),
            image_distortion_coefficients=[],
            image_distortion_model="",
            image_sensor_to_ego_pose_matrix=np.eye(4, dtype=np.float64),
            image_frame_ego_pose_to_global_matrix=np.eye(4, dtype=np.float64),
            lidar2cam=None,
            lidar2img=None,
        )

    @classmethod
    def _record(
        cls,
        sample_id: str,
        boxes_2d: Sequence[Box2DDataModel] | None,
        boxes_2d_source: Box2DSource | None,
        image_frames: Sequence[Sequence[ImageFrameDataModel]] | None | EllipsisType = ...,
    ) -> DatasetRecord:
        """Build a record without lidar frames that carries the given 2D boxes.

        Args:
            sample_id: ID of the sample.
            boxes_2d: 2D boxes of the record, None for a scene without 2D boxes.
            boxes_2d_source: Source of the boxes, None with them.
            image_frames: Image frames of the record, the frames of CAM_FRONT and CAM_BACK at
                the sample time when not given.

        Returns:
            The record.
        """
        if image_frames is ...:
            image_frames = [[cls._frame("CAM_FRONT"), cls._frame("CAM_BACK")]]
        return DatasetRecord(
            scenario_id="scene",
            sample_id=sample_id,
            sample_index=0,
            timestamp_seconds=1.0,
            location=None,
            vehicle_type=None,
            scenario_name="scene",
            lidar_frames=[],
            lidar_sources=None,
            image_frames=image_frames,
            category_mapping=None,
            boxes_3d=None,
            boxes_2d=boxes_2d,
            boxes_2d_source=boxes_2d_source,
        )

    def test_round_trips_through_a_parquet_table(self) -> None:
        """Test that the 2D boxes and their source survive a parquet file of the records table.

        Input: four records written to parquet with the table schema and read back: annotated
        boxes on two cameras, an annotated sample without boxes, a sample of refined projected
        boxes without boxes, and a scene without 2D boxes.
        Expected: the boxes of the first with every field and the attributes stored sorted so a
        cache is the same from run to run, an empty list with the source of each of the next
        two, and None for both columns of the last.
        Check: every field of every box, the stored attributes, and the boxes and source of each
        record.
        """
        boxes = [
            self._box([10.0, 20.0, 110.5, 220.25], "front", "CAM_FRONT"),
            self._box([0.0, 0.0, 1440.0, 1080.0], "back", "CAM_BACK"),
        ]
        records = [
            self._record("annotated", boxes, Box2DSource.OBJECT_ANN),
            self._record("annotated_without_boxes", [], Box2DSource.OBJECT_ANN),
            self._record("refined_without_boxes", [], Box2DSource.PROJECTED_3D_REFINED),
            self._record("without_2d_boxes", None, None),
        ]
        frame = pl.DataFrame(
            [record.to_dictionary() for record in records],
            schema=DatasetTableSchema.to_polars_schema(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.parquet"
            frame.write_parquet(path)
            restored = pl.read_parquet(path, schema=DatasetTableSchema.to_polars_schema())

        loaded = [DatasetRecord.load_from_dictionary(row) for row in restored.to_dicts()]

        self.assertIsNotNone(loaded[0].boxes_2d)
        for box, expected in zip(loaded[0].boxes_2d, boxes, strict=True):
            with self.subTest(box=expected.box2d_annotation_id):
                np.testing.assert_array_equal(box.box2d_params, expected.box2d_params)
                self.assertEqual(box.box2d_params.dtype, np.float64)
                self.assertEqual(
                    box.model_dump(exclude={"box2d_params"}),
                    expected.model_dump(exclude={"box2d_params"}),
                )
        self.assertEqual([record.boxes_2d for record in loaded[1:]], [[], [], None])
        for record, expected in zip(loaded, records, strict=True):
            with self.subTest(record=expected.sample_id):
                self.assertIs(record.boxes_2d_source, expected.boxes_2d_source)
        stored = restored.get_column(DatasetTableSchema.BOXES_2D.name)[0][0]["box2d_attributes"]
        self.assertEqual(stored, sorted(self._ATTRIBUTES))

    def test_struct_fields_match_the_data_model(self) -> None:
        """Test that the struct names the fields of the data model, in the same order.

        Input: the Polars field schema of the 2D box struct and the fields of the model.
        Expected: the same names in the same order, and the dictionary of a box holds exactly
        those names, so a record writes every field it declares.
        Check: the field name lists and the dictionary keys.
        """
        field_names = [field.name for field in Box2DDatasetSchema.to_polars_field_schema()]

        self.assertEqual(field_names, list(Box2DDataModel.model_fields))
        self.assertEqual(set(self._box([0.0, 0.0, 1.0, 1.0]).to_dictionary()), set(field_names))

    def test_keeps_a_box_of_zero_width_or_height(self) -> None:
        """Test that a box of zero width or height is kept as annotated.

        Input: a box of zero width and one of zero height.
        Expected: both accepted, as dropping them is the decision of the task.
        Check: the extent of each.
        """
        for params in ([10.0, 20.0, 10.0, 30.0], [10.0, 20.0, 30.0, 20.0]):
            with self.subTest(params=params):
                np.testing.assert_array_equal(self._box(params).box2d_params, params)

    def test_refuses_boxes_and_source_apart(self) -> None:
        """Test that a record refuses 2D boxes without their source and a source without boxes.

        Input: a record with boxes and no source, and one with a source and no boxes.
        Expected: both refused naming the sample, as a task could not tell what an empty list
        of the first means, nor read the boxes of the second.
        Check: the ValidationError and its message.
        """
        cases = (
            ("boxes without source", [], None),
            ("source without boxes", None, Box2DSource.OBJECT_ANN),
        )
        for name, boxes_2d, boxes_2d_source in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValidationError, "bad_sample"):
                self._record("bad_sample", boxes_2d, boxes_2d_source)

    def test_refuses_boxes_on_a_frame_the_record_does_not_hold(self) -> None:
        """Test that a record refuses 2D boxes on an image frame it does not hold at its time.

        Input: a box on a frame no image frame of the record has, a box on a sweep frame (in
        ``image_frames[1]``, not ``image_frames[0]``), and an empty list of boxes in a record
        without image frames of the sample time, given as None, as no list or as an empty one.
        Expected: each refused naming the sample, instead of boxes a task would serve over the
        wrong image or over none.
        Check: the ValidationError and its message.
        """
        sweep = self._frame("CAM_LEFT")
        cases = (
            ("unknown frame", [self._box([0.0, 0.0, 1.0, 1.0], channel="CAM_RIGHT")], ...),
            (
                "sweep frame",
                [self._box([0.0, 0.0, 1.0, 1.0], channel="CAM_LEFT")],
                [[self._frame("CAM_FRONT")], [sweep]],
            ),
            ("image frames None", [], None),
            ("no image frame lists", [], []),
            ("empty frames of the sample time", [], [[]]),
        )
        for name, boxes_2d, image_frames in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValidationError, "bad_sample"):
                self._record("bad_sample", boxes_2d, Box2DSource.OBJECT_ANN, image_frames)

    def test_refuses_a_source_it_does_not_know(self) -> None:
        """Test that a source outside Box2DSource is refused, given or read back.

        Input: a record given the source as a plain string, and a stored record whose source
        names no member.
        Expected: the plain string refused by the strict model and the unknown name refused
        when the record is read, instead of boxes no task can place.
        Check: the ValidationError and the ValueError naming the source.
        """
        with self.assertRaises(ValidationError):
            self._record("sample", [], "object_ann")  # type: ignore[arg-type]

        stored = dict(self._record("sample", [], Box2DSource.OBJECT_ANN).to_dictionary())
        stored[DatasetTableSchema.BOXES_2D_SOURCE.name] = "projected_3d"
        with self.assertRaisesRegex(ValueError, "projected_3d"):
            DatasetRecord.load_from_dictionary(stored)

    def test_refuses_an_extent_it_cannot_hold(self) -> None:
        """Test that a non-finite, inverted or misshaped extent is refused, naming the box.

        Input: extents with a NaN, an infinity, a value past float32 either way that the
        records would store as inf, x_min above x_max, y_min above y_max, and five values.
        Expected: each refused with the annotation id in the message, instead of a box the
        tasks would read wrong.
        Check: the ValidationError and its message.
        """
        cases = (
            ("NaN", [10.0, float("nan"), 20.0, 30.0]),
            ("infinity", [10.0, 20.0, float("inf"), 30.0]),
            ("past float32", [10.0, 20.0, 1e39, 30.0]),
            ("past float32, negative", [-1e39, 20.0, 10.0, 30.0]),
            ("x_min above x_max", [20.0, 20.0, 10.0, 30.0]),
            ("y_min above y_max", [10.0, 30.0, 20.0, 20.0]),
            ("five values", [10.0, 20.0, 30.0, 40.0, 50.0]),
        )
        for name, params in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValidationError, "bad_box"):
                self._box(params, annotation_id="bad_box")


if __name__ == "__main__":
    unittest.main()
