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
Modules to save the decoded trajectories of a motion model.
"""

from __future__ import annotations

import torch
from jaxtyping import Float32
from pydantic import BaseModel, ConfigDict, model_validator

from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions


class MotionSamplePredictions(BaseModel):
    """
    Dataclass to save the decoded trajectories of the predicted agents of one sample, positions
    in the frame of the sample.

    Attributes:
      agents: Boxes, scores and labels of the predicted agents.
      trajectories: Position of every mode of every agent at every future step.
      mode_scores: Probability of every mode of every agent, summing to one.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    agents: Detection3DSamplePredictions
    trajectories: Float32[torch.Tensor, "num_agents num_modes num_steps 2"]
    mode_scores: Float32[torch.Tensor, "num_agents num_modes"]

    @model_validator(mode="after")
    def _check_agents(self) -> MotionSamplePredictions:
        """Check that the trajectories and the mode scores describe the agents and modes."""
        num_agents = self.agents.bboxes_3d.shape[0]
        if tuple(self.mode_scores.shape) != tuple(self.trajectories.shape[:2]):
            raise ValueError(
                "mode_scores must score every mode of trajectories, got "
                f"{tuple(self.mode_scores.shape)} and {tuple(self.trajectories.shape)}."
            )
        if self.trajectories.shape[0] != num_agents:
            raise ValueError(
                f"trajectories describe {self.trajectories.shape[0]} agents, agents {num_agents}."
            )
        return self
