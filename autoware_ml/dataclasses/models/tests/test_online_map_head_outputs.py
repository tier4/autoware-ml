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

"""Unit tests for the online map head outputs."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.online_map.head_outputs import OnlineMapHeadOutputs


class TestOnlineMapHeadOutputs(unittest.TestCase):
    def test_select_samples_keeps_the_selected_sample_in_every_field(self) -> None:
        """
        Input: outputs of three samples whose values name their sample, the mask [F, T, F].
        Expected: the logits, the polylines and the features of sample 1 only.
        """
        sample = torch.arange(3, dtype=torch.float32)
        outputs = OnlineMapHeadOutputs(
            classification=sample.view(-1, 1, 1, 1).expand(3, 2, 5, 4).clone(),
            prediction=sample.view(-1, 1, 1, 1).expand(3, 2, 5, 8).clone(),
            instance_feature=sample.view(-1, 1, 1).expand(3, 5, 16).clone(),
        )

        selected = outputs.select_samples(torch.tensor([False, True, False]))

        for tensor in (selected.classification, selected.prediction, selected.instance_feature):
            self.assertEqual(tensor.shape[0], 1)
            self.assertTrue((tensor == 1).all())

    def test_outputs_of_other_queries_are_refused(self) -> None:
        """
        Input: polylines of 4 queries next to logits of 5, then features of 4 queries next to
          logits and polylines of 5.
        Expected: ValueError naming the mismatched fields, both times.
        """
        with self.assertRaisesRegex(ValueError, "classification and prediction must share"):
            OnlineMapHeadOutputs(
                classification=torch.zeros(1, 2, 5, 4),
                prediction=torch.zeros(1, 2, 4, 8),
                instance_feature=torch.zeros(1, 5, 16),
            )
        with self.assertRaisesRegex(ValueError, "instance_feature must share"):
            OnlineMapHeadOutputs(
                classification=torch.zeros(1, 2, 5, 4),
                prediction=torch.zeros(1, 2, 5, 8),
                instance_feature=torch.zeros(1, 4, 16),
            )
