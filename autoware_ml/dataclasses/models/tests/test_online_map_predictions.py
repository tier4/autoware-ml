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
"""Unit tests for the decoded online map predictions."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.online_map.predictions import OnlineMapSamplePredictions


class TestOnlineMapSamplePredictions(unittest.TestCase):
    def test_scores_or_labels_of_other_elements_are_refused(self) -> None:
        """
        Input: two elements with three scores.
        Expected: ValueError naming the three counts.
        """
        with self.assertRaisesRegex(ValueError, "got 2, 3 and 2"):
            OnlineMapSamplePredictions(
                points=torch.zeros(2, 20, 2),
                scores=torch.zeros(3),
                labels=torch.zeros(2, dtype=torch.int64),
            )
