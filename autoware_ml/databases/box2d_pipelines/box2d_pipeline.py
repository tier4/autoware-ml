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

"""Base class for the 2D bounding box pipelines."""

from collections.abc import Sequence

from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel


class Box2DPipeline:
    """Base class for the pipelines a database runs over the 2D boxes of a sample."""

    def __call__(self, boxes2d_data_model: Sequence[Box2DDataModel]) -> Sequence[Box2DDataModel]:
        """
        Process the 2D boxes of a sample.

        Args:
          boxes2d_data_model: 2D boxes of the sample.

        Returns:
          Sequence[Box2DDataModel]: The processed boxes.
        """
        raise NotImplementedError("Subclass must implement this method")

    def __str__(self) -> str:
        """
        String representation of the pipeline, used for logging and the database hash.

        Returns:
          str: String representation of the pipeline.
        """
        return self.__class__.__name__
