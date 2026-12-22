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
"""
Modules to save the decoded elements of an online map model.
"""

from __future__ import annotations

import torch
from jaxtyping import Float32, Int64
from pydantic import BaseModel, ConfigDict, model_validator


class OnlineMapSamplePredictions(BaseModel):
    """
    Dataclass to save the decoded map elements of one sample, best first.

    Attributes:
      points: BEV points of every element in meters, in the frame of the sample.
      scores: Class score of every element.
      labels: Class of every element.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    points: Float32[torch.Tensor, "num_elements num_points 2"]
    scores: Float32[torch.Tensor, " num_elements"]
    labels: Int64[torch.Tensor, " num_elements"]

    @model_validator(mode="after")
    def _check_num_elements(self) -> OnlineMapSamplePredictions:
        """Check that points, scores and labels describe the same elements."""
        num_elements = self.points.shape[0]
        if self.scores.shape[0] != num_elements or self.labels.shape[0] != num_elements:
            raise ValueError(
                "points, scores and labels must describe the same elements, got "
                f"{num_elements}, {self.scores.shape[0]} and {self.labels.shape[0]}."
            )
        return self
