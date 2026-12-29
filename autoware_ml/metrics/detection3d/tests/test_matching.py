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

"""Unit tests for the claim of ignored ground truth boxes by the predictions."""

import unittest

import torch

from autoware_ml.metrics.detection3d.matching import ignored_prediction_mask


def _centers(xy: list[tuple[float, float]]) -> torch.Tensor:
    return torch.tensor(xy, dtype=torch.float32).reshape(-1, 2)


def _labels(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


class TestIgnoredPredictionMask(unittest.TestCase):
    def test_a_prediction_claims_an_ignored_box_of_its_class_within_the_threshold(self) -> None:
        """
        Input: one prediction at the origin of class 0, one ignored box of class 0 at 0.4 m,
          the threshold 0.5 m, then the same with the ignored box of class 1.
        Expected: the prediction claims the ignored box, and only of its own class.
        """
        mask = ignored_prediction_mask(
            _centers([(0.0, 0.0)]),
            torch.tensor([0.9]),
            _labels([0]),
            _centers([]),
            _labels([]),
            _centers([(0.4, 0.0)]),
            _labels([0]),
            0.5,
        )
        other_class = ignored_prediction_mask(
            _centers([(0.0, 0.0)]),
            torch.tensor([0.9]),
            _labels([0]),
            _centers([]),
            _labels([]),
            _centers([(0.4, 0.0)]),
            _labels([1]),
            0.5,
        )

        self.assertEqual(mask.tolist(), [True])
        self.assertEqual(other_class.tolist(), [False])

    def test_a_prediction_beyond_the_threshold_claims_nothing(self) -> None:
        """
        Input: one prediction at the origin, one ignored box of its class at 0.6 m, the
          threshold 0.5 m.
        Expected: the prediction claims no box.
        """
        mask = ignored_prediction_mask(
            _centers([(0.0, 0.0)]),
            torch.tensor([0.9]),
            _labels([0]),
            _centers([]),
            _labels([]),
            _centers([(0.6, 0.0)]),
            _labels([0]),
            0.5,
        )

        self.assertEqual(mask.tolist(), [False])

    def test_a_counted_box_takes_its_prediction_before_an_ignored_box(self) -> None:
        """
        Input: a counted box at the origin and an ignored box at 0.1 m, both of class 0, and a
          prediction with score 0.9 at the origin and one with score 0.8 at 0.1 m.
        Expected: the first prediction matches the counted box, so only the second claims the
          ignored box.
        """
        mask = ignored_prediction_mask(
            _centers([(0.0, 0.0), (0.1, 0.0)]),
            torch.tensor([0.9, 0.8]),
            _labels([0, 0]),
            _centers([(0.0, 0.0)]),
            _labels([0]),
            _centers([(0.1, 0.0)]),
            _labels([0]),
            0.5,
        )

        self.assertEqual(mask.tolist(), [False, True])

    def test_an_ignored_box_is_claimed_by_one_prediction_in_score_order(self) -> None:
        """
        Input: one ignored box at the origin of class 0, a prediction with score 0.5 at the
          origin listed first and one with score 0.9 at 0.1 m listed second.
        Expected: the higher score prediction claims the box, the other one claims nothing.
        """
        mask = ignored_prediction_mask(
            _centers([(0.0, 0.0), (0.1, 0.0)]),
            torch.tensor([0.5, 0.9]),
            _labels([0, 0]),
            _centers([]),
            _labels([]),
            _centers([(0.0, 0.0)]),
            _labels([0]),
            0.5,
        )

        self.assertEqual(mask.tolist(), [False, True])

    def test_a_box_at_exactly_the_threshold_is_claimed(self) -> None:
        """
        Input: one prediction at the origin, one ignored box of its class at 0.5 m, the
          threshold 0.5 m.
        Expected: the prediction claims the box, the threshold includes its own distance.
        """
        mask = ignored_prediction_mask(
            _centers([(0.0, 0.0)]),
            torch.tensor([0.9]),
            _labels([0]),
            _centers([]),
            _labels([]),
            _centers([(0.5, 0.0)]),
            _labels([0]),
            0.5,
        )

        self.assertEqual(mask.tolist(), [True])

    def test_no_prediction_or_no_ignored_box_claims_nothing(self) -> None:
        """
        Input: first no prediction, then one prediction and no ignored box.
        Expected: an empty mask, and a mask of False.
        """
        no_prediction = ignored_prediction_mask(
            _centers([]),
            torch.zeros(0),
            _labels([]),
            _centers([]),
            _labels([]),
            _centers([(0.0, 0.0)]),
            _labels([0]),
            0.5,
        )
        no_ignored = ignored_prediction_mask(
            _centers([(0.0, 0.0)]),
            torch.tensor([0.9]),
            _labels([0]),
            _centers([(0.0, 0.0)]),
            _labels([0]),
            _centers([]),
            _labels([]),
            0.5,
        )

        self.assertEqual(no_prediction.tolist(), [])
        self.assertEqual(no_ignored.tolist(), [False])
