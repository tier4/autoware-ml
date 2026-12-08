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

"""Intermediate T4 sample record and its conversion to a dataset record."""

from collections.abc import Sequence
from pydantic import BaseModel, ConfigDict

from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel
from autoware_ml.databases.schemas.box3d_schemas import Box3DDataModel
from autoware_ml.databases.schemas.frame_basic_metadata import FrameBasicMetadata
from autoware_ml.databases.schemas.dataset_schemas import DatasetRecord
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDataModel
from autoware_ml.databases.schemas.lidar_sources import LidarSourceDataModel
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.databases.schemas.category_mapping import CategoryMappingDataModel
from autoware_ml.types.dataset import Box2DSource


class T4SampleRecord(BaseModel):
    """Temporary T4 sample record."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    frame_basic_metadata: FrameBasicMetadata
    lidar_frame_data_models: Sequence[LidarFrameDataModel]
    lidar_source_data_models: Sequence[LidarSourceDataModel]
    image_frame_data_models: Sequence[Sequence[ImageFrameDataModel]]
    category_mapping_data_model: CategoryMappingDataModel
    boxes_3d_data_model: Sequence[Box3DDataModel]
    boxes_2d_data_model: Sequence[Box2DDataModel] | None
    boxes_2d_source: Box2DSource | None

    def to_dataset_record(self) -> DatasetRecord:
        """
        Convert this T4SampleRecord to DatasetRecord.

        Returns:
          DatasetRecord: Dataset record.
        """

        return DatasetRecord(
            scenario_id=self.frame_basic_metadata.scenario_id,
            sample_id=self.frame_basic_metadata.sample_id,
            sample_index=self.frame_basic_metadata.sample_index,
            timestamp_seconds=self.frame_basic_metadata.timestamp_seconds,
            scenario_name=self.frame_basic_metadata.scenario_name,
            location=self.frame_basic_metadata.location,
            vehicle_type=self.frame_basic_metadata.vehicle_type,
            traffic_cone_barrier_bbox_status=self.frame_basic_metadata.traffic_cone_barrier_bbox_status,
            lidar_frames=self.lidar_frame_data_models,
            lidar_sources=self.lidar_source_data_models,
            image_frames=self.image_frame_data_models,
            category_mapping=self.category_mapping_data_model,
            boxes_3d=self.boxes_3d_data_model,
            boxes_2d=self.boxes_2d_data_model,
            boxes_2d_source=self.boxes_2d_source,
        )
