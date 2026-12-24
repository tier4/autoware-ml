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

"""Tests of the record table and the dataset record of one of its rows."""

import unittest

import polars as pl

from autoware_ml.databases.schemas.dataset_schemas import DatasetRecord, DatasetTableSchema
from autoware_ml.types.spatial import CoordinateSystem


def _record(box3d_coordinate: str | None) -> DatasetRecord:
    """Build a record without sensor frames that names the given frame of the parquet."""
    return DatasetRecord(
        scenario_id="abc",
        sample_id="abc",
        sample_index=0,
        timestamp_seconds=4.9,
        location=None,
        vehicle_type=None,
        scenario_name="abc",
        box3d_coordinate=box3d_coordinate,
        lidar_frames=[],
        lidar_sources=None,
        image_frames=None,
        category_mapping=None,
        boxes_3d=None,
    )


class TestBox3DCoordinateColumn(unittest.TestCase):
    """The record table names the frame of the parquet on every record."""

    def test_the_name_of_the_frame_survives_the_record_table(self) -> None:
        """
        Input: one record per frame of the parquet a database writes, and one record without a
        frame, written into a table of the dataset schema and read back.
        Expected: the column is a string column, and every record reads back the name it was
        written with, None included.
        """
        names = [
            CoordinateSystem.LIDAR_COMMON.name,
            CoordinateSystem.LIDAR_FORWARD.name,
            CoordinateSystem.EGO.name,
            None,
        ]
        frame = pl.DataFrame(
            [_record(name).to_dictionary() for name in names],
            schema=DatasetTableSchema.to_polars_schema(),
        )

        self.assertEqual(frame.schema[DatasetTableSchema.BOX3D_COORDINATE.name], pl.String)
        self.assertEqual(
            [DatasetRecord.load_from_dictionary(row).box3d_coordinate for row in frame.to_dicts()],
            names,
        )
