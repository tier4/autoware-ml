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

"""Record table schema and data model of camera frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
from jaxtyping import Float32, Float64
from pydantic import BaseModel, ConfigDict, field_validator

from autoware_ml.databases.schemas.base_schemas import (
    BaseFieldSchema,
    DatasetTableColumn,
    DataModelInterface,
)
from autoware_ml.databases.schemas.utils import check_relative_path


@dataclass(frozen=True)
class ImageFrameDatasetSchema(BaseFieldSchema):
    """
    Dataclass to define polars schema for columns related to image frames.
    """

    image_frame_id = DatasetTableColumn("image_frame_id", pl.String)
    image_keyframe = DatasetTableColumn("image_keyframe", pl.Boolean)
    image_sensor_id = DatasetTableColumn("image_sensor_id", pl.String)
    image_sensor_channel_name = DatasetTableColumn("image_sensor_channel_name", pl.String)
    image_timestamp_seconds = DatasetTableColumn("image_timestamp_seconds", pl.Float64)
    image_relative_path = DatasetTableColumn("image_relative_path", pl.String)
    image_height = DatasetTableColumn("image_height", pl.Int32)
    image_width = DatasetTableColumn("image_width", pl.Int32)
    cam2img = DatasetTableColumn("cam2img", pl.Array(pl.Float32, shape=(3, 3)))
    image_distortion_coefficients = DatasetTableColumn(
        "image_distortion_coefficients", pl.List(pl.Float64)
    )
    image_distortion_model = DatasetTableColumn("image_distortion_model", pl.String)
    image_sensor_to_ego_pose_matrix = DatasetTableColumn(
        "image_sensor_to_ego_pose_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    image_frame_ego_pose_to_global_matrix = DatasetTableColumn(
        "image_frame_ego_pose_to_global_matrix", pl.Array(pl.Float32, shape=(4, 4))
    )
    lidar2cam = DatasetTableColumn("lidar2cam", pl.Array(pl.Float32, shape=(4, 4)))
    lidar2img = DatasetTableColumn("lidar2img", pl.Array(pl.Float32, shape=(4, 4)))
    image_frame_index = DatasetTableColumn("image_frame_index", pl.Int32)


def distortion_model_from_coefficients(coefficients: Sequence[float]) -> str:
    """Name the OpenCV distortion model a coefficient vector belongs to.

    The T4 calibration stores only the coefficients
    ``(k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, tx, ty]]]])`` and leaves the model
    implicit in their count, so it is recovered here. Models with a ``sensor_msgs/CameraInfo``
    name keep it: ``plumb_bob`` for the 4 and 5 coefficient radial and tangential model,
    ``rational_polynomial`` for the 8 coefficient one. ROS has no name for the 12 coefficient
    thin prism model or its 14 coefficient tilted variant, so they take the names of their
    OpenCV flags, ``thin_prism`` and ``tilted``. Images that ship already rectified carry no
    coefficients and get the empty string. The name records the model of the frame; whether a
    camera still has to be undistorted is decided by the loading transforms from the
    coefficients themselves.

    Args:
      coefficients: Lens distortion coefficients in OpenCV order, possibly empty.

    Returns:
      str: Distortion model name, empty when there are no coefficients.

    Raises:
      ValueError: If the count matches no model, so a truncated or padded calibration is not
        silently written under a wrong name.
    """
    count = len(coefficients)
    if count == 0:
        return ""
    if count in (4, 5):
        return "plumb_bob"
    if count == 8:
        return "rational_polynomial"
    if count == 12:
        return "thin_prism"
    if count == 14:
        return "tilted"
    raise ValueError(
        f"No OpenCV distortion model has {count} coefficients, expected 4 or 5 (plumb_bob), "
        "8 (rational_polynomial), 12 (thin_prism) or 14 (tilted)."
    )


class ImageFrameDataModel(BaseModel, DataModelInterface):
    """
    Image frame data model that can be shared by multiple datasets. It saves the metadata of a
    single camera keyframe.

    Attributes:
      image_frame_id: Image frame ID (sample data token).
      image_keyframe: Whether this sample_data record is a keyframe in the original T4Dataset
        annotation.
      image_sensor_id: Image sensor ID (calibrated sensor token).
      image_sensor_channel_name: Image sensor channel name, e.g. CAM_FRONT.
      image_timestamp_seconds: Image timestamp in seconds.
      image_relative_path: Image path, relative to the root of the database. Every blob path
        of a record is stored relative to that root and joined onto the root of the dataset
        reading it.
      image_height: Image height in pixels. Set to None if it's not available.
      image_width: Image width in pixels. Set to None if it's not available.
      cam2img: Camera intrinsic matrix (3, 3).
      image_distortion_coefficients: Lens distortion coefficients. The length depends on the
        distortion model.
      image_distortion_model: Lens distortion model name.
      image_sensor_to_ego_pose_matrix: Transformation matrix from the image sensor of this frame
        to the ego pose of this image frame.
      image_frame_ego_pose_to_global_matrix: Transformation matrix from the ego pose of this
        image frame to the global frame.
      lidar2cam: Transformation matrix from LiDAR frame to camera frame (4, 4). Set to None if
        unavailable.
      lidar2img: Projection matrix from LiDAR frame to image plane (4, 4). Set to None if unavailable.
      image_frame_index: Index of the frame in the video of its channel, for a T4dataset 1.0
        scene, where ``image_relative_path`` names one video holding every frame of the
        channel. Set to None if the frame is an image file of its own.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    image_frame_id: str
    image_keyframe: bool
    image_sensor_id: str
    image_sensor_channel_name: str
    image_timestamp_seconds: float
    image_relative_path: str
    image_height: int | None
    image_width: int | None
    cam2img: Float64[np.ndarray, "3 3"]
    image_distortion_coefficients: Sequence[float]
    image_distortion_model: str
    image_sensor_to_ego_pose_matrix: Float64[np.ndarray, "4 4"]
    image_frame_ego_pose_to_global_matrix: Float64[np.ndarray, "4 4"]
    lidar2cam: Float64[np.ndarray, "4 4"] | None
    lidar2img: Float64[np.ndarray, "4 4"] | None
    image_frame_index: int | None = None

    @field_validator("image_relative_path")
    @classmethod
    def _check_relative_path(cls, path: str) -> str:
        """
        Reject an image path stored with a root, so a record never binds to one machine.

        Args:
          path: Stored image path.

        Returns:
          str: The path, unchanged.
        """

        return check_relative_path(path, "image_relative_path")

    @property
    def cam2img_fp32(self) -> Float32[np.ndarray, "3 3"]:
        """
        Convert the camera intrinsic matrix to float32.

        Returns:
          Float32[np.ndarray, "3 3"]: Camera intrinsic matrix.
        """

        return self.cam2img.astype(np.float32)

    @property
    def image_sensor_to_ego_pose_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the image sensor to ego pose matrix to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Image sensor to ego pose matrix.
        """

        return self.image_sensor_to_ego_pose_matrix.astype(np.float32)

    @property
    def image_frame_ego_pose_to_global_matrix_fp32(self) -> Float32[np.ndarray, "4 4"]:
        """
        Convert the image frame ego pose to global matrix to float32.

        Returns:
          Float32[np.ndarray, "4 4"]: Image frame ego pose to global matrix.
        """

        return self.image_frame_ego_pose_to_global_matrix.astype(np.float32)

    @property
    def lidar2cam_fp32(self) -> Float32[np.ndarray, "4 4"] | None:
        """
        Convert the lidar2cam matrix to float32 if available.

        Returns:
          Float32[np.ndarray, "4 4"] | None: Lidar to camera transformation matrix.
        """

        if self.lidar2cam is None:
            return None
        return self.lidar2cam.astype(np.float32)

    @property
    def lidar2img_fp32(self) -> Float32[np.ndarray, "4 4"] | None:
        """
        Convert the lidar2img projection matrix to float32 if available.

        Returns:
          Float32[np.ndarray, "4 4"] | None: Lidar to image projection matrix.
        """

        if self.lidar2img is None:
            return None
        return self.lidar2img.astype(np.float32)

    def to_dictionary(self) -> Mapping[str, Any]:
        """
        Convert the image frame data model to a dictionary.

        Returns:
          Mapping[str, Any]: Dictionary representation of the image frame data model.
        """

        return {
            ImageFrameDatasetSchema.image_frame_id.name: self.image_frame_id,
            ImageFrameDatasetSchema.image_keyframe.name: self.image_keyframe,
            ImageFrameDatasetSchema.image_sensor_id.name: self.image_sensor_id,
            ImageFrameDatasetSchema.image_sensor_channel_name.name: self.image_sensor_channel_name,
            ImageFrameDatasetSchema.image_timestamp_seconds.name: self.image_timestamp_seconds,
            ImageFrameDatasetSchema.image_relative_path.name: self.image_relative_path,
            ImageFrameDatasetSchema.image_height.name: self.image_height,
            ImageFrameDatasetSchema.image_width.name: self.image_width,
            ImageFrameDatasetSchema.cam2img.name: self.cam2img_fp32,
            ImageFrameDatasetSchema.image_distortion_coefficients.name: list(
                self.image_distortion_coefficients
            ),
            ImageFrameDatasetSchema.image_distortion_model.name: self.image_distortion_model,
            ImageFrameDatasetSchema.image_sensor_to_ego_pose_matrix.name: self.image_sensor_to_ego_pose_matrix_fp32,
            ImageFrameDatasetSchema.image_frame_ego_pose_to_global_matrix.name: self.image_frame_ego_pose_to_global_matrix_fp32,
            ImageFrameDatasetSchema.lidar2cam.name: self.lidar2cam_fp32,
            ImageFrameDatasetSchema.lidar2img.name: self.lidar2img_fp32,
            ImageFrameDatasetSchema.image_frame_index.name: self.image_frame_index,
        }

    @classmethod
    def load_from_dictionary(cls, data_model: Mapping[str, Any]) -> ImageFrameDataModel:
        """
        Load the image frame data model and decode it to the corresponding ImageFrameDataModel
        from a dictionary, which is deserialized from a Polars dataframe.

        Args:
          data_model: Dictionary representation of the image frame data model, which is
          deserialized from a Polars dataframe.

        Returns:
          ImageFrameDataModel: ImageFrameDataModel object.
        """

        raw_lidar2cam = data_model.get(ImageFrameDatasetSchema.lidar2cam.name)
        raw_lidar2img = data_model.get(ImageFrameDatasetSchema.lidar2img.name)

        return cls(
            image_frame_id=data_model[ImageFrameDatasetSchema.image_frame_id.name],
            image_keyframe=data_model[ImageFrameDatasetSchema.image_keyframe.name],
            image_sensor_id=data_model[ImageFrameDatasetSchema.image_sensor_id.name],
            image_sensor_channel_name=data_model[
                ImageFrameDatasetSchema.image_sensor_channel_name.name
            ],
            image_timestamp_seconds=data_model[
                ImageFrameDatasetSchema.image_timestamp_seconds.name
            ],
            image_relative_path=data_model[ImageFrameDatasetSchema.image_relative_path.name],
            image_height=data_model[ImageFrameDatasetSchema.image_height.name],
            image_width=data_model[ImageFrameDatasetSchema.image_width.name],
            cam2img=np.asarray(data_model[ImageFrameDatasetSchema.cam2img.name], dtype=np.float64),
            image_distortion_coefficients=list(
                data_model[ImageFrameDatasetSchema.image_distortion_coefficients.name]
            ),
            image_distortion_model=data_model[ImageFrameDatasetSchema.image_distortion_model.name],
            image_sensor_to_ego_pose_matrix=np.asarray(
                data_model[ImageFrameDatasetSchema.image_sensor_to_ego_pose_matrix.name],
                dtype=np.float64,
            ),
            image_frame_ego_pose_to_global_matrix=np.asarray(
                data_model[ImageFrameDatasetSchema.image_frame_ego_pose_to_global_matrix.name],
                dtype=np.float64,
            ),
            lidar2cam=(
                np.asarray(raw_lidar2cam, dtype=np.float64) if raw_lidar2cam is not None else None
            ),
            lidar2img=(
                np.asarray(raw_lidar2img, dtype=np.float64) if raw_lidar2img is not None else None
            ),
            image_frame_index=data_model.get(ImageFrameDatasetSchema.image_frame_index.name),
        )
