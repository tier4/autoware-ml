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

"""Unit tests for the 2D detection part of the typed eval output."""

from __future__ import annotations

import unittest

from pydantic import ValidationError
import torch

from autoware_ml.dataclasses.models.detection2d.predictions import Detection2DSamplePredictions
from autoware_ml.metrics.eval_output import (
    Detection2DEvalFrame,
    Detection2DEvalOutput,
    EvalOutput,
    MetricRequirements,
)


class TestDetection2DEvalOutput(unittest.TestCase):
    """Unit tests for Detection2DEvalFrame and the detection2d requirement."""

    def test_frame_refuses_inconsistent_ground_truth(self) -> None:
        """Test that an image whose ground truth columns disagree is refused when built.

        Input: ground truth boxes of 5 values, and labels for 2 of 1 box.
        Expected: each refused, instead of a metric reading the wrong box.
        Check: the ValidationError of each.
        """
        predictions = Detection2DSamplePredictions(
            bboxes_2d=torch.zeros((1, 4)),
            scores_2d=torch.zeros(1),
            labels_2d=torch.zeros(1, dtype=torch.int64),
        )
        cases = (
            ("five values per box", torch.zeros((1, 5)), torch.zeros(1, dtype=torch.int64)),
            ("labels of another count", torch.zeros((1, 4)), torch.zeros(2, dtype=torch.int64)),
        )
        for name, gt_bboxes, gt_labels in cases:
            with self.subTest(case=name), self.assertRaises(ValidationError):
                Detection2DEvalFrame(
                    predictions=predictions, gt_bboxes=gt_bboxes, gt_labels=gt_labels
                )

    def test_requirements_name_the_missing_images(self) -> None:
        """Test that a requirement on the 2D images names them when the output lacks them.

        Input: the requirement ``detection2d``, checked against an empty output and an output
        with one empty batch of images.
        Expected: ``detection2d frames`` missing from the first, nothing from the second.
        Check: the missing parts.
        """
        requirements = MetricRequirements(detection2d=True)

        self.assertEqual(
            list(requirements.check_requirements(EvalOutput())), ["detection2d frames"]
        )
        output = EvalOutput(detection2d=Detection2DEvalOutput(frames=[]))
        self.assertEqual(list(requirements.check_requirements(output)), [])


if __name__ == "__main__":
    unittest.main()
