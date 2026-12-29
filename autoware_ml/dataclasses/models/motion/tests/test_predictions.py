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
"""Unit tests for the decoded motion predictions."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.motion.predictions import MotionSamplePredictions


def _agents(num_agents: int) -> Detection3DSamplePredictions:
    return Detection3DSamplePredictions(
        bboxes_3d=torch.zeros(num_agents, 9),
        scores_3d=torch.zeros(num_agents),
        labels_3d=torch.zeros(num_agents, dtype=torch.int64),
    )


class TestMotionSamplePredictions(unittest.TestCase):
    def test_trajectories_of_other_agents_or_modes_are_refused(self) -> None:
        """
        Input: two agents with trajectories of three, and mode scores of other modes.
        Expected: ValueError for both, every agent needs one trajectory per scored mode.
        """
        with self.assertRaisesRegex(ValueError, "trajectories describe 3 agents, agents 2"):
            MotionSamplePredictions(
                agents=_agents(2),
                trajectories=torch.zeros(3, 6, 4, 2),
                mode_scores=torch.zeros(3, 6),
            )
        with self.assertRaisesRegex(ValueError, r"\(2, 5\) and \(2, 6, 4, 2\)"):
            MotionSamplePredictions(
                agents=_agents(2),
                trajectories=torch.zeros(2, 6, 4, 2),
                mode_scores=torch.zeros(2, 5),
            )
