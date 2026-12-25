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

"""Record table schema and data model of lidar frames and sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

import numpy as np
import polars as pl
from jaxtyping import Float32, Float64
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from autoware_ml.databases.schemas.base_schemas import (
    BaseFieldSchema,
    DatasetTableColumn,
    DataModelInterface,
)
from autoware_ml.databases.schemas.utils import check_relative_path
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame, T4PackFrameDatasetSchema


@dataclass(frozen=True)
class LidarFrameDatasetSchema(BaseFieldSchema):
    """
    Dataclass to define polars schema for columns related to lidar.
    """

    lidar_frame_id = DatasetTableColumn("lidar_frame_id", pl.String)
    lidar_keyframe = DatasetTableColumn("lidar_keyframe", pl.Boolean)
    lidar_sensor_id = DatasetTableColumn("lidar_sensor_id", pl.String)
    lidar_timestamp_seconds = DatasetTableColumn("lidar_timestamp_seconds", pl.Float64)
    lidar_sensor_channel_name = DatasetTableColumn("lidar_sensor_channel_name", pl.String)
    lidar_pointcloud_relative_path = DatasetTableColumn("lidar_pointcloud_relative_path", pl.String)
    lidar_pointcloud_source_relative_path = DatasetTableColumn(
        "lidar_pointcloud_source_relative_path", pl.String
    )
    lidar_pointcloud_num_features = DatasetTableColumn("lidar_pointcloud_num_features", pl.Int32)
    box3d_coordinate_to_ego_pose_matrix = DatasetTableColumn(
        "box3d_coordinate_to_ego_pose_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    lidar_frame_ego_pose_to_global_matrix = DatasetTableColumn(
        "lidar_frame_ego_pose_to_global_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    lidar_sensor_to_lidar_sweep_matrix = DatasetTableColumn(
        "lidar_sensor_to_lidar_sweep_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    box3d_coordinate_to_lidar_sensor_matrix = DatasetTableColumn(
        "box3d_coordinate_to_lidar_sensor_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    lidar_pointcloud_semantic_mask_relative_path = DatasetTableColumn(
        "lidar_pointcloud_semantic_mask_relative_path", pl.String
    )
    lidar_pointcloud_t4pack_frame = DatasetTableColumn(
        "lidar_pointcloud_t4pack_frame",
        pl.Struct(T4PackFrameDatasetSchema.to_polars_field_schema()),
    )
    lidar_pointcloud_frame_index = DatasetTableColumn("lidar_pointcloud_frame_index", pl.Int32)


class LidarFrameDataModel(BaseModel, DataModelInterface):
    """
    Lidar frame data model that can be shared by multiple datasets. It saves the metadata of a lidar
    frame. Note that lidar sweeps also use this data model.

    Attributes:
      lidar_frame_id: Lidar frame ID.
      lidar_keyframe: Whether the dataset annotates this lidar frame. The first frame of a
        record is the frame of the sample and the following frames are its sweeps, captured
        before or after it, which carry the flag too when the dataset annotates every frame The
        first frame of a record between key frames, or of a key frame off the sampling steps,
        carries False.
      lidar_sensor_id: Lidar sensor ID.
      lidar_sensor_channel_name: Lidar sensor channel name.
      lidar_timestamp_seconds: Lidar timestamp in seconds.
      lidar_pointcloud_relative_path: Lidar pointcloud path, relative to the root of the
        database. Every blob path of a record is stored relative to that root and joined
        onto the root of the dataset reading it.
      lidar_pointcloud_source_relative_path: Path of the index file naming the points each
        lidar source contributes to the pointcloud, relative to the root of the database.
        Set to None if it's not available.
      lidar_pointcloud_num_features: Lidar pointcloud num features.
      box3d_coordinate_to_ego_pose_matrix: Transformation matrix from the frame of the parquet,
        at the time of this lidar frame, to the ego pose of this lidar frame.
      lidar_frame_ego_pose_to_global_matrix: Transformation matrix from the ego pose of this lidar
        frame to the global frame.
      lidar_sensor_to_lidar_sweep_matrix: Transformation matrix from the frame the pointcloud of
        the current lidar frame is stored in to the frame the pointcloud of this lidar frame is
        stored in. The identity for the current lidar frame.
      box3d_coordinate_to_lidar_sensor_matrix: Transformation matrix from the frame of the
        parquet, at the time of this lidar frame, to the frame the pointcloud file of this lidar
        frame stores its points in. For the current lidar frame it starts at the frame of the 3D
        boxes and the camera projections of the record, and the point loader applies its inverse
        to the points of the file to bring them into that frame. A sweep is brought there by the
        inverse of the product of its ``lidar_sensor_to_lidar_sweep_matrix`` and this matrix of
        the current lidar frame, not by its own. The identity when the file already stores its
        points in the frame of the parquet.
      lidar_pointcloud_semantic_mask_relative_path: Lidar pointcloud semantic mask path,
        relative to the root of the database. Set to None if it's not available.
      lidar_pointcloud_t4pack_frame: Location of the frame in the t4pack file of its channel,
        ``data/<channel>.pack``. Set to None if the scene has no pack.
      lidar_pointcloud_frame_index: Index of the frame in the file of its channel, for a
        T4dataset 1.0 scene, where ``lidar_pointcloud_relative_path`` names one Parquet file
        holding every frame of the channel. The same index addresses the labels of the frame
        in the label file ``lidar_pointcloud_semantic_mask_relative_path`` names. Set to None
        if the frame is a file of its own.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    lidar_frame_id: str
    lidar_keyframe: bool
    lidar_sensor_id: str
    lidar_sensor_channel_name: str
    lidar_timestamp_seconds: float
    lidar_pointcloud_relative_path: str
    lidar_pointcloud_source_relative_path: str | None
    lidar_pointcloud_num_features: int
    box3d_coordinate_to_ego_pose_matrix: Float64[np.ndarray, "4 4"]
    # Transformation matrix from the ego pose of this lidar frame to the global frame.
    lidar_frame_ego_pose_to_global_matrix: Float64[np.ndarray, "4 4"]
    # Transformation matrices from the main lidar sensor to other lidar sweeps at this frame.
    lidar_sensor_to_lidar_sweep_matrix: Float64[np.ndarray, "4 4"]
    box3d_coordinate_to_lidar_sensor_matrix: Float64[np.ndarray, "4 4"]
    lidar_pointcloud_semantic_mask_relative_path: str | None
    lidar_pointcloud_t4pack_frame: T4PackFrame | None = None
    lidar_pointcloud_frame_index: int | None = None

    @field_validator(
        "lidar_pointcloud_relative_path",
        "lidar_pointcloud_source_relative_path",
        "lidar_pointcloud_semantic_mask_relative_path",
    )
    @classmethod
    def _check_relative_path(cls, path: str | None, info: ValidationInfo) -> str | None:
        """
        Reject a blob path stored with a root, so a record never binds to one machine.

        Args:
          path: Stored blob path, None when the frame has none.
          info: Validation context naming the field.

        Returns:
          str | None: The path, unchanged.
        """

        if path is None:
            return None
        return check_relative_path(path, info.field_name)

    @property
    def box3d_coordinate_to_ego_pose_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the matrix from the frame of the parquet to the ego pose to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Matrix from the frame of the parquet to the ego pose.
        """

        return self.box3d_coordinate_to_ego_pose_matrix.astype(np.float32)

    @property
    def lidar_frame_ego_pose_to_global_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the lidar frame ego pose to global matrix to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Lidar frame ego pose to global matrix.
        """

        return self.lidar_frame_ego_pose_to_global_matrix.astype(np.float32)

    @property
    def lidar_sensor_to_lidar_sweep_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the lidar sensor to lidar sweep matrix to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Lidar sensor to lidar sweep matrix.
        """

        return self.lidar_sensor_to_lidar_sweep_matrix.astype(np.float32)

    @property
    def box3d_coordinate_to_lidar_sensor_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the box3d coordinate to lidar sensor matrix to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Box3d coordinate to lidar sensor matrix.
        """

        return self.box3d_coordinate_to_lidar_sensor_matrix.astype(np.float32)

    def to_dictionary(self) -> Mapping[str, Any]:
        """
        Convert the lidar frame data model to a dictionary.

        Args:
          to_fp32: Whether to convert the lidar frame data model to float32.

        Returns:
          Mapping[str, Any]: Dictionary representation of the lidar frame data model.
        """

        return {
            LidarFrameDatasetSchema.lidar_frame_id.name: self.lidar_frame_id,
            LidarFrameDatasetSchema.lidar_keyframe.name: self.lidar_keyframe,
            LidarFrameDatasetSchema.lidar_sensor_id.name: self.lidar_sensor_id,
            LidarFrameDatasetSchema.lidar_timestamp_seconds.name: self.lidar_timestamp_seconds,
            LidarFrameDatasetSchema.lidar_sensor_channel_name.name: self.lidar_sensor_channel_name,
            LidarFrameDatasetSchema.lidar_pointcloud_relative_path.name: self.lidar_pointcloud_relative_path,
            LidarFrameDatasetSchema.lidar_pointcloud_source_relative_path.name: self.lidar_pointcloud_source_relative_path,
            LidarFrameDatasetSchema.lidar_pointcloud_num_features.name: self.lidar_pointcloud_num_features,
            LidarFrameDatasetSchema.box3d_coordinate_to_ego_pose_matrix.name: self.box3d_coordinate_to_ego_pose_matrix_fp32,
            LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix.name: self.lidar_frame_ego_pose_to_global_matrix_fp32,
            LidarFrameDatasetSchema.lidar_sensor_to_lidar_sweep_matrix.name: self.lidar_sensor_to_lidar_sweep_matrix_fp32,
            LidarFrameDatasetSchema.box3d_coordinate_to_lidar_sensor_matrix.name: self.box3d_coordinate_to_lidar_sensor_matrix_fp32,
            LidarFrameDatasetSchema.lidar_pointcloud_semantic_mask_relative_path.name: self.lidar_pointcloud_semantic_mask_relative_path,
            LidarFrameDatasetSchema.lidar_pointcloud_t4pack_frame.name: (
                None
                if self.lidar_pointcloud_t4pack_frame is None
                else self.lidar_pointcloud_t4pack_frame.to_dictionary()
            ),
            LidarFrameDatasetSchema.lidar_pointcloud_frame_index.name: self.lidar_pointcloud_frame_index,
        }

    @classmethod
    def load_from_dictionary(cls, data_model: Mapping[str, Any]) -> LidarFrameDataModel:
        """
        Load the lidar frame data model and decode it to the corresponding LidarFrameDataModel
        from a dictionary, which is deserialized from a Polars dataframe.

        Args:
          data_model: Dictionary representation of the lidar frame data model, which is
          deserialized from a Polars dataframe.

        Returns:
          LidarFrameDataModel: LidarFrameDataModel object.
        """

        return cls(
            lidar_frame_id=data_model[LidarFrameDatasetSchema.lidar_frame_id.name],
            lidar_keyframe=data_model[LidarFrameDatasetSchema.lidar_keyframe.name],
            lidar_sensor_id=data_model[LidarFrameDatasetSchema.lidar_sensor_id.name],
            lidar_timestamp_seconds=data_model[
                LidarFrameDatasetSchema.lidar_timestamp_seconds.name
            ],
            lidar_sensor_channel_name=data_model[
                LidarFrameDatasetSchema.lidar_sensor_channel_name.name
            ],
            lidar_pointcloud_relative_path=data_model[
                LidarFrameDatasetSchema.lidar_pointcloud_relative_path.name
            ],
            lidar_pointcloud_source_relative_path=data_model[
                LidarFrameDatasetSchema.lidar_pointcloud_source_relative_path.name
            ],
            lidar_pointcloud_num_features=data_model[
                LidarFrameDatasetSchema.lidar_pointcloud_num_features.name
            ],
            box3d_coordinate_to_ego_pose_matrix=np.asarray(
                data_model[LidarFrameDatasetSchema.box3d_coordinate_to_ego_pose_matrix.name],
                dtype=np.float64,
            ),
            lidar_frame_ego_pose_to_global_matrix=np.asarray(
                data_model[LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix.name],
                dtype=np.float64,
            ),
            lidar_sensor_to_lidar_sweep_matrix=np.asarray(
                data_model[LidarFrameDatasetSchema.lidar_sensor_to_lidar_sweep_matrix.name],
                dtype=np.float64,
            ),
            box3d_coordinate_to_lidar_sensor_matrix=np.asarray(
                data_model[LidarFrameDatasetSchema.box3d_coordinate_to_lidar_sensor_matrix.name],
                dtype=np.float64,
            ),
            lidar_pointcloud_semantic_mask_relative_path=data_model[
                LidarFrameDatasetSchema.lidar_pointcloud_semantic_mask_relative_path.name
            ],
            lidar_pointcloud_t4pack_frame=cls.load_t4pack_frame(
                data_model.get(LidarFrameDatasetSchema.lidar_pointcloud_t4pack_frame.name)
            ),
            lidar_pointcloud_frame_index=data_model[
                LidarFrameDatasetSchema.lidar_pointcloud_frame_index.name
            ],
        )

    @staticmethod
    def load_t4pack_frame(t4pack_frame: Mapping[str, Any] | None) -> T4PackFrame | None:
        """
        Load the location of a lidar frame in its t4pack file from its record table struct.

        Args:
          t4pack_frame: The ``lidar_pointcloud_t4pack_frame`` struct of the frame, None when the
            scene has no pack.

        Returns:
          T4PackFrame | None: Location of the frame in its pack, None when the scene has no pack.
        """

        if t4pack_frame is None:
            return None
        return T4PackFrame.load_from_dictionary(t4pack_frame)
