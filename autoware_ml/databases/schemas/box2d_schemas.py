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

"""Record table schema and data model of 2D bounding box annotations on camera images."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from jaxtyping import Float32, Float64
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from autoware_ml.databases.schemas.base_schemas import (
    BaseFieldSchema,
    DataModelInterface,
    DatasetTableColumn,
)
from autoware_ml.types.geometry import Box2DFieldIndex

# A box of the records has its extent only, the leading fields of Box2DFieldIndex: neither
# source gives the object center the 2D ground truth also holds.
NUM_BOX2D_EXTENT_FIELDS = Box2DFieldIndex.Y_MAX + 1


@dataclass(frozen=True)
class Box2DDatasetSchema(BaseFieldSchema):
    """
    Dataclass to define polars schema for columns related to 2D bounding boxes.
    """

    BOX2D_PARAMS = DatasetTableColumn(
        "box2d_params", pl.Array(pl.Float32, shape=(NUM_BOX2D_EXTENT_FIELDS,))
    )
    BOX2D_IMAGE_FRAME_ID = DatasetTableColumn("box2d_image_frame_id", pl.String)
    BOX2D_SENSOR_CHANNEL_NAME = DatasetTableColumn("box2d_sensor_channel_name", pl.String)
    BOX2D_ANNOTATION_ID = DatasetTableColumn("box2d_annotation_id", pl.String)
    BOX2D_INSTANCE_ID = DatasetTableColumn("box2d_instance_id", pl.String)
    BOX2D_DATASET_LABEL_NAME = DatasetTableColumn("box2d_dataset_label_name", pl.String)
    BOX2D_LABEL_NAME = DatasetTableColumn("box2d_label_name", pl.String)
    BOX2D_ATTRIBUTES = DatasetTableColumn("box2d_attributes", pl.List(pl.String))


class Box2DDataModel(BaseModel, DataModelInterface):
    """
    Data model to represent a 2D bounding box on one camera image.

    Attributes:
      box2d_params: Box extent ``(x_min, y_min, x_max, y_max)`` in pixels of the image the frame
        names, as the dataset stores it, the leading fields of Box2DFieldIndex. The record
        stores no object center, which neither source gives.
      box2d_image_frame_id: ID of the image frame the box is drawn on, the ``image_frame_id``
        of that frame in the record.
      box2d_sensor_channel_name: Name of the camera of that frame, for example ``CAM_FRONT``.
      box2d_annotation_id: ID of the annotation in the dataset the box comes from, the 2D one or
        the 3D one a refined box was projected from, to trace a box back to it.
      box2d_instance_id: ID of the object instance as the dataset gives it. It is never looked
        up, as a dataset may name instances it does not list.
      box2d_dataset_label_name: Label name of the box in the dataset.
      box2d_label_name: Fine label name of the box, for a task to resolve to its class index.
      box2d_attributes: Attributes of the box.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    box2d_params: Float64[np.ndarray, " num_box2d_extent_fields"]
    box2d_image_frame_id: str
    box2d_sensor_channel_name: str
    box2d_annotation_id: str
    box2d_instance_id: str
    box2d_dataset_label_name: str
    box2d_label_name: str
    box2d_attributes: set[str]

    @model_validator(mode="after")
    def _check_extent(self) -> Box2DDataModel:
        """
        Refuse an extent that is not four values, is not finite, also once stored in float32,
        or is inverted.

        A box of zero width or height is kept as given: whether to train or evaluate on
        it is the decision of the task. The image bounds are the generator's to check, as it
        knows the size of the image.

        Returns:
          Box2DDataModel: The validated data model.
        """
        params = self.box2d_params
        if params.shape != (NUM_BOX2D_EXTENT_FIELDS,):
            raise ValueError(
                f"Box {self.box2d_annotation_id} needs (x_min, y_min, x_max, y_max), got shape "
                f"{params.shape}."
            )
        # The records store float32, which holds no value past its range
        if not np.isfinite(params).all() or np.abs(params).max() > np.finfo(np.float32).max:
            raise ValueError(
                f"Box {self.box2d_annotation_id} has a non-finite extent {params.tolist()}."
            )
        if (
            params[Box2DFieldIndex.X_MIN] > params[Box2DFieldIndex.X_MAX]
            or params[Box2DFieldIndex.Y_MIN] > params[Box2DFieldIndex.Y_MAX]
        ):
            raise ValueError(
                f"Box {self.box2d_annotation_id} has an inverted extent {params.tolist()}, "
                "(x_min, y_min, x_max, y_max) needs x_min <= x_max and y_min <= y_max."
            )
        return self

    def to_dictionary(self) -> Mapping[str, Any]:
        """
        Convert the 2D bounding box data model to a dictionary.

        Returns:
          Mapping[str, Any]: Dictionary representation of the 2D bounding box data model.
        """
        return {
            Box2DDatasetSchema.BOX2D_PARAMS.name: self.box2d_params_fp32,
            Box2DDatasetSchema.BOX2D_IMAGE_FRAME_ID.name: self.box2d_image_frame_id,
            Box2DDatasetSchema.BOX2D_SENSOR_CHANNEL_NAME.name: self.box2d_sensor_channel_name,
            Box2DDatasetSchema.BOX2D_ANNOTATION_ID.name: self.box2d_annotation_id,
            Box2DDatasetSchema.BOX2D_INSTANCE_ID.name: self.box2d_instance_id,
            Box2DDatasetSchema.BOX2D_DATASET_LABEL_NAME.name: self.box2d_dataset_label_name,
            Box2DDatasetSchema.BOX2D_LABEL_NAME.name: self.box2d_label_name,
            Box2DDatasetSchema.BOX2D_ATTRIBUTES.name: sorted(self.box2d_attributes),
        }

    @property
    def box2d_params_fp32(self) -> Float32[np.ndarray, " num_box2d_extent_fields"]:
        """
        Convert the box2d_params to float32, the type the records store.

        Returns:
          Float32[np.ndarray, " num_box2d_extent_fields"]: Box extent in float32.
        """
        return self.box2d_params.astype(np.float32)

    @classmethod
    def load_from_dictionary(cls, data_model: Mapping[str, Any]) -> Box2DDataModel:
        """
        Load the 2D bounding box data model from a dictionary, deserialized from a Polars
        dataframe.

        Args:
          data_model: Dictionary representation of the 2D bounding box data model, which is
            deserialized from a Polars dataframe.

        Returns:
          Box2DDataModel: Data model of the 2D bounding box.
        """
        return cls(
            box2d_params=np.asarray(
                data_model[Box2DDatasetSchema.BOX2D_PARAMS.name], dtype=np.float64
            ),
            box2d_image_frame_id=data_model[Box2DDatasetSchema.BOX2D_IMAGE_FRAME_ID.name],
            box2d_sensor_channel_name=data_model[Box2DDatasetSchema.BOX2D_SENSOR_CHANNEL_NAME.name],
            box2d_annotation_id=data_model[Box2DDatasetSchema.BOX2D_ANNOTATION_ID.name],
            box2d_instance_id=data_model[Box2DDatasetSchema.BOX2D_INSTANCE_ID.name],
            box2d_dataset_label_name=data_model[Box2DDatasetSchema.BOX2D_DATASET_LABEL_NAME.name],
            box2d_label_name=data_model[Box2DDatasetSchema.BOX2D_LABEL_NAME.name],
            box2d_attributes=set(data_model[Box2DDatasetSchema.BOX2D_ATTRIBUTES.name]),
        )
