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

"""Pipeline resolving raw 2D box label names to the fine vocabulary names."""

from collections.abc import Sequence

from autoware_ml.databases.box2d_pipelines.box2d_pipeline import Box2DPipeline
from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel
from autoware_ml.databases.taxonomy import LabelVocabulary


class Box2DLabelResolver(Box2DPipeline):
    """
    Pipeline to turn the raw dataset label names of the 2D bounding boxes into the fine names of
    the vocabulary. A raw name the vocabulary maps to null drops its box, and a raw name the
    vocabulary does not list raises.

    It mirrors Box3DLabelResolver: the 2D boxes resolve with the vocabulary the 3D boxes of the
    database use, and the pipeline renders into the database hash, so a later 2D pipeline slots
    in after it.
    """

    def __init__(self, vocabulary: LabelVocabulary) -> None:
        """
        Initialize Box2DLabelResolver.

        Args:
          vocabulary: Vocabulary that maps the raw names of the dataset to fine names.
        """
        super().__init__()
        self.vocabulary = vocabulary

    def __str__(self) -> str:
        """
        String representation of the pipeline, used for logging and the database hash.

        Returns:
          str: String representation of the pipeline.
        """
        return f"{self.__class__.__name__}(vocabulary={self.vocabulary})"

    def __call__(self, boxes2d_data_model: Sequence[Box2DDataModel]) -> Sequence[Box2DDataModel]:
        """
        Resolve the raw label names of the 2D bounding boxes into fine names.

        Args:
          boxes2d_data_model: 2D boxes of a sample, their label names the raw dataset names.

        Returns:
          Sequence[Box2DDataModel]: The boxes the vocabulary keeps, with their fine names.
        """
        resolved = []
        for box2d_data_model in boxes2d_data_model:
            fine_name = self.vocabulary.fine_name(box2d_data_model.box2d_label_name)
            if fine_name is None:
                continue
            resolved.append(box2d_data_model.model_copy(update={"box2d_label_name": fine_name}))
        return resolved
