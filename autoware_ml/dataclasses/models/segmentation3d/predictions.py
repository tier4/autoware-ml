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
Modules to save decoded predictions from a segmentation3d model.
"""

from __future__ import annotations

from jaxtyping import Bool, Float32, Int64
from pydantic import BaseModel, ConfigDict, model_validator

import torch


class Segmentation3DPredictions(BaseModel):
    """
    Dataclass to save the decoded predictions of a 3D segmentation model for the points it
    scored.

    Attributes:
      pred_labels: Predicted class of every point ``point_mask`` selects.
      pred_probs: Class probabilities of every point ``point_mask`` selects.
      point_mask: The points of the batch the predictions are for, in batch order: one row of
        ``pred_labels`` and ``pred_probs`` per selected point. It has one entry per point of
        the batch, on the device of the batch the model decoded.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    pred_labels: Int64[torch.Tensor, " num_points"]
    pred_probs: Float32[torch.Tensor, "num_points num_classes"]
    point_mask: Bool[torch.Tensor, " num_batch_points"]

    @model_validator(mode="after")
    def _check_num_points(self) -> Segmentation3DPredictions:
        """Check that the labels, the probabilities and the mask describe the same points."""
        if self.pred_labels.shape[0] != self.pred_probs.shape[0]:
            raise ValueError(
                "pred_labels and pred_probs must describe the same points, got "
                f"{self.pred_labels.shape[0]} and {self.pred_probs.shape[0]}."
            )
        num_selected = int(self.point_mask.sum())
        if num_selected != self.pred_labels.shape[0]:
            raise ValueError(
                f"point_mask selects {num_selected} points, pred_labels describe "
                f"{self.pred_labels.shape[0]}."
            )
        return self
