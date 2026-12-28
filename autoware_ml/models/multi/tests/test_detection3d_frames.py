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

"""Detection ground truth and frame supervision shared by the joint models."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.models.multi.detection3d_frames import (
    detection3d_frame_mask,
    detection3d_gt_batch,
    empty_unsupervised_predictions,
)
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_detection3d_gt_batch,
    build_point_cloud_batch,
)


def _predictions(num_boxes: int, track: bool) -> Detection3DSamplePredictions:
    """Build predictions of ``num_boxes`` boxes, with track ids when ``track`` is set."""
    return Detection3DSamplePredictions(
        bboxes_3d=torch.ones((num_boxes, 9)),
        scores_3d=torch.full((num_boxes,), 0.5),
        labels_3d=torch.zeros(num_boxes, dtype=torch.long),
        instance_ids=torch.arange(num_boxes, dtype=torch.long) if track else None,
    )


class TestDetection3DGTBatch(unittest.TestCase):
    """The detection ground truth of a batch is read, and refused when it is missing."""

    def test_returns_the_detection_ground_truth_of_the_batch(self) -> None:
        """
        Input: a batch carrying detection ground truth.
        Expected: the detection ground truth of the batch, the same object.
        Check: identity of the returned batch.
        """
        gt = build_detection3d_gt_batch([torch.ones((1, 9))], [torch.zeros(1, dtype=torch.long)])
        batch = build_batch_inputs(detection=gt)

        self.assertIs(detection3d_gt_batch(batch), gt)

    def test_refuses_a_batch_without_detection_ground_truth(self) -> None:
        """
        Input: a batch of points without detection ground truth.
        Expected: a ValueError, the detection loss and metrics cannot run without it.
        Check: the raised error.
        """
        batch = build_batch_inputs(point_cloud=build_point_cloud_batch([torch.zeros((1, 5))]))

        with self.assertRaisesRegex(ValueError, "3D detection ground truth"):
            detection3d_gt_batch(batch)


class TestDetection3DFrameMask(unittest.TestCase):
    """A frame is supervised when its ground truth holds at least one box."""

    def test_flags_only_the_frames_with_boxes(self) -> None:
        """
        Input: an empty first frame, a frame with two boxes, and an empty last frame.
        Expected: the mask is false, true, false, in batch order.
        Check: the boolean mask of the three frames.
        """
        gt = build_detection3d_gt_batch(
            [torch.zeros((0, 9)), torch.ones((2, 9)), torch.zeros((0, 9))],
            [
                torch.zeros(0, dtype=torch.long),
                torch.zeros(2, dtype=torch.long),
                torch.zeros(0, dtype=torch.long),
            ],
        )

        self.assertEqual(detection3d_frame_mask(gt).tolist(), [False, True, False])


class TestEmptyUnsupervisedPredictions(unittest.TestCase):
    """Unsupervised frames keep one empty entry each, flagged frames are kept as they are."""

    def test_keeps_flagged_frames_and_empties_the_others_in_order(self) -> None:
        """
        Input: predictions of three frames, the first and last unflagged.
        Expected: the unflagged frames hold no boxes, the flagged middle frame is the same object.
        Check: the box counts and the identity of the flagged prediction.
        """
        predictions = [
            _predictions(2, track=False),
            _predictions(3, track=False),
            _predictions(1, track=False),
        ]
        mask = torch.tensor([False, True, False])

        result = empty_unsupervised_predictions(predictions, mask)

        self.assertEqual([len(frame.scores_3d) for frame in result], [0, 3, 0])
        self.assertIs(result[1], predictions[1])
        self.assertEqual(result[0].bboxes_3d.shape, (0, 9))

    def test_keeps_the_track_ids_of_emptied_frames_as_empty_arrays(self) -> None:
        """
        Input: a tracking frame that is unflagged.
        Expected: the emptied frame still carries track ids, with no entries.
        Check: the shape of the track ids, and that a frame without track ids keeps None.
        """
        tracked = _predictions(2, track=True)
        untracked = _predictions(2, track=False)

        result = empty_unsupervised_predictions([tracked, untracked], torch.tensor([False, False]))

        assert result[0].instance_ids is not None
        self.assertEqual(result[0].instance_ids.shape, (0,))
        self.assertIsNone(result[1].instance_ids)

    def test_empty_input_gives_empty_output(self) -> None:
        """
        Input: no frames.
        Expected: no predictions.
        Check: the length of the result.
        """
        self.assertEqual(empty_unsupervised_predictions([], torch.zeros(0, dtype=torch.bool)), [])

    def test_refuses_a_mask_of_another_length(self) -> None:
        """
        Input: two predictions and a mask of three frames.
        Expected: a ValueError, a frame without a flag must not pass silently.
        Check: the raised error.
        """
        with self.assertRaises(ValueError):
            empty_unsupervised_predictions(
                [_predictions(1, track=False), _predictions(1, track=False)],
                torch.tensor([True, False, True]),
            )


if __name__ == "__main__":
    unittest.main()
