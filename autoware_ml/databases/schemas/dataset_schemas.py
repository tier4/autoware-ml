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

"""Record table schema and the dataset record of one of its rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Sequence, Mapping

import numpy as np
import polars as pl
from jaxtyping import Float64
from pydantic import BaseModel, ConfigDict

from autoware_ml.databases.schemas.base_schemas import DatasetTableColumn, DataModelInterface
from autoware_ml.databases.schemas.box3d_schemas import Box3DDataModel, Box3DDatasetSchema
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDatasetSchema, LidarFrameDataModel
from autoware_ml.databases.schemas.image_frames import ImageFrameDatasetSchema, ImageFrameDataModel
from autoware_ml.databases.schemas.category_mapping import (
    CategoryMappingDataModel,
    CategoryMappingDatasetSchema,
)
from autoware_ml.databases.schemas.lidar_sources import (
    LidarSourceDatasetSchema,
    LidarSourceDataModel,
)
from autoware_ml.databases.schemas.motion import (
    MotionDataModel,
    MotionDatasetSchema,
)


@dataclass(frozen=True)
class DatasetTableSchema:
    """
    Annotation table schema.

    Attributes:
      SCENARIO_ID: Scenario ID column.
      SAMPLE_ID: Sample ID column.
      SAMPLE_INDEX: Sample index column.
      LOCATION: Location column.
      VEHICLE_TYPE: Vehicle type column.
      SCENARIO_NAME: Scenario name column.

      # LiDAR Schema
      LIDAR_FRAMES: Lidar frames column, which is a list of dictionaries to save metadata of a lidar
        frame. It also saves lidar sweeps as each item here.

      # Lidar Sources Schema
      LIDAR_SOURCES: Lidar sources column, which is a list of dictionaries to save metadata about
        each lidar sensor.

      # Category Schema
      CATEGORY_MAPPING: Category mapping column, which is a dictionary to save the mapping between
        category names and category indices.

      # Motion Schema
      MOTION: Motion column, which is a dictionary naming the source of the agent tracks
        and the vector map of a motion forecasting scenario and the shape of its time window.
    """

    # Basic Schema
    SCENARIO_ID = DatasetTableColumn("scenario_id", pl.String)
    SAMPLE_ID = DatasetTableColumn("sample_id", pl.String)
    SAMPLE_INDEX = DatasetTableColumn("sample_index", pl.Int32)
    TIMESTAMP_SECONDS = DatasetTableColumn("timestamp_seconds", pl.Float64)
    LOCATION = DatasetTableColumn("location", pl.String)
    VEHICLE_TYPE = DatasetTableColumn("vehicle_type", pl.String)
    SCENARIO_NAME = DatasetTableColumn("scenario_name", pl.String)
    TRAFFIC_CONE_BARRIER_BBOX_STATUS = DatasetTableColumn(
        "traffic_cone_barrier_bbox_status", pl.Boolean
    )

    # LiDAR Frames Schema
    LIDAR_FRAMES = DatasetTableColumn(
        "lidar_frames", pl.List(pl.Struct(LidarFrameDatasetSchema.to_polars_field_schema()))
    )

    # LiDAR Sources Schema
    LIDAR_SOURCES = DatasetTableColumn(
        "lidar_sources", pl.List(pl.Struct(LidarSourceDatasetSchema.to_polars_field_schema()))
    )

    # Image Frames Schema
    IMAGE_FRAMES = DatasetTableColumn(
        "image_frames",
        pl.List(pl.List(pl.Struct(ImageFrameDatasetSchema.to_polars_field_schema()))),
    )

    # Category Schema
    CATEGORY_MAPPING = DatasetTableColumn(
        "category_mapping",
        pl.Struct(CategoryMappingDatasetSchema.to_polars_field_schema()),
    )

    # Boxes3D annotation Schema
    BOXES_3D = DatasetTableColumn(
        "boxes_3d", pl.List(pl.Struct(Box3DDatasetSchema.to_polars_field_schema()))
    )

    # Motion Schema
    MOTION = DatasetTableColumn("motion", pl.Struct(MotionDatasetSchema.to_polars_field_schema()))

    @classmethod
    def to_polars_schema(cls) -> pl.Schema:
        """
        Convert the dataset table schema to a Polars schema.

        Returns:
          pl.Schema: Polars schema.
        """

        return pl.Schema(
            {
                v.name: v.dtype
                for k, v in cls.__dict__.items()
                if not k.startswith("__") and isinstance(v, DatasetTableColumn)
            }
        )

    @classmethod
    def key_frame_flags(cls, records: pl.DataFrame) -> pl.Series:
        """
        Whether the lidar frame of every record is a key frame of its scene.

        Args:
          records: Records with their lidar frames.

        Returns:
          pl.Series: The key frame flag of the first lidar frame of every record.
        """

        return records.select(
            pl.col(cls.LIDAR_FRAMES.name)
            .list.first()
            .struct.field(LidarFrameDatasetSchema.lidar_keyframe.name)
        ).to_series()

    @classmethod
    def record_poses(cls, records: pl.DataFrame) -> Float64[np.ndarray, "num_records 4 4"]:
        """
        Transform of every record from the frame of its point cloud to the global frame.

        Args:
          records: Records with their lidar frames.

        Returns:
          The ego pose composed with the lidar mounting of the first lidar frame of every
            record, in float64.
        """

        first_frame = pl.col(cls.LIDAR_FRAMES.name).list.first().struct
        poses = records.select(
            first_frame.field(LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix.name),
            first_frame.field(LidarFrameDatasetSchema.lidar_sensor_to_ego_pose_matrix.name),
        )
        # The points and the boxes of a record live in the frame of its lidar sensor, so the
        # sensor mounting comes first, then the ego pose of the frame
        ego_pose_to_global = poses.to_series(0).to_numpy().astype(np.float64)
        sensor_to_ego = poses.to_series(1).to_numpy().astype(np.float64)
        return ego_pose_to_global @ sensor_to_ego


class DatasetRecord(BaseModel, DataModelInterface):
    """
    Data class to save a record for each column in the annotation table.

    Attributes:
      # Basic Metadata
      scenario_id: Scenario ID.
      sample_id: Sample ID.
      sample_index: Sample index.
      location: Location of the vehicle.
      vehicle_type: Type of the vehicle.
      traffic_cone_barrier_bbox_status: Temporary boolean to indicate if traffic cones/barriers are
        annotated in the frame. None when unknown.

      # LiDAR frame data
      lidar_frames: List of lidar frame data models, including multi-sweep lidar frames.

      # Image frame data
      image_frames: Image frames of the sample, the frames of every camera at the sample time
        first and one list per camera sweep after it.

      # Lidar sources data
      lidar_sources: List of lidar source data models.

      # Category data
      category_mapping: Category mapping data model.

      # Motion data
      motion: Motion data model of a motion forecasting scenario, None for a record of
        a perception database.
    """

    # Set model config to frozen
    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    # Basic Dataset Record
    scenario_id: str
    sample_id: str
    sample_index: int
    timestamp_seconds: float
    location: str | None
    vehicle_type: str | None
    scenario_name: str
    traffic_cone_barrier_bbox_status: bool | None = None

    lidar_frames: Sequence[LidarFrameDataModel]
    lidar_sources: Sequence[LidarSourceDataModel] | None
    image_frames: Sequence[Sequence[ImageFrameDataModel]] | None
    category_mapping: CategoryMappingDataModel | None
    boxes_3d: Sequence[Box3DDataModel] | None
    motion: MotionDataModel | None = None

    def to_dictionary(self) -> Mapping[str, Any]:
        """
        Convert the dataset record to a dictionary.

        Returns:
          Mapping[str, Any]: Dictionary representation of the dataset record.
        """
        data_model = {
            DatasetTableSchema.SCENARIO_ID.name: self.scenario_id,
            DatasetTableSchema.SAMPLE_ID.name: self.sample_id,
            DatasetTableSchema.SAMPLE_INDEX.name: self.sample_index,
            DatasetTableSchema.TIMESTAMP_SECONDS.name: self.timestamp_seconds,
            DatasetTableSchema.LOCATION.name: self.location,
            DatasetTableSchema.VEHICLE_TYPE.name: self.vehicle_type,
            DatasetTableSchema.SCENARIO_NAME.name: self.scenario_name,
            DatasetTableSchema.TRAFFIC_CONE_BARRIER_BBOX_STATUS.name: self.traffic_cone_barrier_bbox_status,
        }
        data_model[DatasetTableSchema.LIDAR_FRAMES.name] = [
            lidar_frame.to_dictionary() for lidar_frame in self.lidar_frames
        ]

        # None marks an absent annotation kind and survives the round trip as a null value,
        # while an empty list means annotated with zero entries
        data_model[DatasetTableSchema.IMAGE_FRAMES.name] = (
            [
                [image_frame.to_dictionary() for image_frame in image_channel_frames]
                for image_channel_frames in self.image_frames
            ]
            if self.image_frames is not None
            else None
        )
        data_model[DatasetTableSchema.LIDAR_SOURCES.name] = (
            [lidar_source.to_dictionary() for lidar_source in self.lidar_sources]
            if self.lidar_sources is not None
            else None
        )
        data_model[DatasetTableSchema.CATEGORY_MAPPING.name] = (
            self.category_mapping.to_dictionary() if self.category_mapping is not None else None
        )
        data_model[DatasetTableSchema.BOXES_3D.name] = (
            [box3d.to_dictionary() for box3d in self.boxes_3d]
            if self.boxes_3d is not None
            else None
        )
        data_model[DatasetTableSchema.MOTION.name] = (
            self.motion.to_dictionary() if self.motion is not None else None
        )

        return data_model

    @classmethod
    def load_from_dictionary(cls, data_model: Mapping[str, Any]) -> DatasetRecord:
        """
        Load the dataset record from a Polars dataframe.

        Args:
          data_model: Dictionary representation of the dataset record, which is
            deserialized from a Polars dataframe.

        Returns:
          DatasetRecord: Data model of the dataset record.
        """
        lidar_frames = data_model[DatasetTableSchema.LIDAR_FRAMES.name]
        lidar_frames = [
            LidarFrameDataModel.load_from_dictionary(lidar_frame) for lidar_frame in lidar_frames
        ]

        lidar_sources = data_model[DatasetTableSchema.LIDAR_SOURCES.name]
        if lidar_sources is not None:
            lidar_sources = [
                LidarSourceDataModel.load_from_dictionary(lidar_source)
                for lidar_source in lidar_sources
            ]
        else:
            lidar_sources = None

        image_frames = data_model[DatasetTableSchema.IMAGE_FRAMES.name]
        if image_frames is not None:
            image_frames = [
                [
                    ImageFrameDataModel.load_from_dictionary(image_frame)
                    for image_frame in image_channel_frames
                ]
                for image_channel_frames in image_frames
            ]
        else:
            image_frames = None

        # Polars materializes a null struct as a dictionary of null fields, treat both forms
        # as an absent mapping
        category_mapping = data_model[DatasetTableSchema.CATEGORY_MAPPING.name]
        if category_mapping is not None and any(
            value is not None for value in category_mapping.values()
        ):
            category_mapping = CategoryMappingDataModel.load_from_dictionary(category_mapping)
        else:
            category_mapping = None

        boxes_3d = data_model[DatasetTableSchema.BOXES_3D.name]
        if boxes_3d is not None:
            boxes_3d = [Box3DDataModel.load_from_dictionary(box) for box in boxes_3d]
        else:
            boxes_3d = None

        # The same null struct guard as for the category mapping
        motion = data_model[DatasetTableSchema.MOTION.name]
        if motion is not None and any(value is not None for value in motion.values()):
            motion = MotionDataModel.load_from_dictionary(motion)
        else:
            motion = None

        return cls(
            scenario_id=data_model[DatasetTableSchema.SCENARIO_ID.name],
            sample_id=data_model[DatasetTableSchema.SAMPLE_ID.name],
            sample_index=data_model[DatasetTableSchema.SAMPLE_INDEX.name],
            timestamp_seconds=data_model[DatasetTableSchema.TIMESTAMP_SECONDS.name],
            location=data_model[DatasetTableSchema.LOCATION.name],
            vehicle_type=data_model[DatasetTableSchema.VEHICLE_TYPE.name],
            scenario_name=data_model[DatasetTableSchema.SCENARIO_NAME.name],
            traffic_cone_barrier_bbox_status=data_model[
                DatasetTableSchema.TRAFFIC_CONE_BARRIER_BBOX_STATUS.name
            ],
            lidar_frames=lidar_frames,
            lidar_sources=lidar_sources,
            image_frames=image_frames,
            category_mapping=category_mapping,
            boxes_3d=boxes_3d,
            motion=motion,
        )
