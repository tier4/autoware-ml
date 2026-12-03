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

"""Unit tests for the decoded 2D detection predictions."""

from __future__ import annotations

import unittest

from pydantic import ValidationError
import torch

from autoware_ml.dataclasses.models.detection2d.predictions import Detection2DSamplePredictions


class TestDetection2DSamplePredictions(unittest.TestCase):
    """Unit tests for Detection2DSamplePredictions."""

    def test_refuses_columns_of_other_box_counts(self) -> None:
        """Test that boxes, scores and labels of different counts are refused when built.

        Input: two boxes with one score, and two boxes with three labels. Then two boxes with
        two scores and two labels.
        Expected: the first two refused, instead of a metric pairing a box with another's
        score. The last accepted.
        Check: the ValidationError of each refused set, the box count of the last.
        """
        boxes = torch.zeros((2, 4))
        cases = (
            ("one score", torch.zeros(1), torch.zeros(2, dtype=torch.int64)),
            ("three labels", torch.zeros(2), torch.zeros(3, dtype=torch.int64)),
        )
        for name, scores, labels in cases:
            with self.subTest(case=name), self.assertRaises(ValidationError):
                Detection2DSamplePredictions(bboxes_2d=boxes, scores_2d=scores, labels_2d=labels)
        predictions = Detection2DSamplePredictions(
            bboxes_2d=boxes, scores_2d=torch.zeros(2), labels_2d=torch.zeros(2, dtype=torch.int64)
        )
        self.assertEqual(predictions.bboxes_2d.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
