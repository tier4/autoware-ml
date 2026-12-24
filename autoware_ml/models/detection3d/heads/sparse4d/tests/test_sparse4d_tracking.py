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

"""Tracks, observed targets and tracklet-aware assignment of the Sparse4D head."""

from __future__ import annotations

import unittest
from typing import NamedTuple

import numpy as np
import torch

from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.ground_truth_encoder import (
    encode_ground_truth,
    pad_ground_truth,
)
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DAssigner
from autoware_ml.models.detection3d.heads.sparse4d.trackers.instance_tracker import (
    SlotLayout,
    TargetFollower,
    TrackIdAssigner,
)


def _continue(batch_size: int) -> torch.Tensor:
    return torch.ones(batch_size, dtype=torch.bool)


class _Trackers(NamedTuple):
    """The target follower and the track id assigner of a head, advanced together."""

    follower: TargetFollower
    track_ids: TrackIdAssigner

    @staticmethod
    def build(
        num_temp_instances: int, min_observed_points: int, track_birth_score: float
    ) -> _Trackers:
        layout = SlotLayout(num_temp_instances)
        return _Trackers(
            TargetFollower(layout, min_observed_points, track_birth_score),
            TrackIdAssigner(layout, track_birth_score),
        )

    def begin_frame(
        self,
        lane_continues: torch.Tensor,
        query_index: torch.Tensor | None,
        num_query: int,
    ) -> None:
        self.follower.begin_frame(lane_continues, query_index, num_query)
        self.track_ids.begin_frame(lane_continues, query_index)


class TestSparse4DTracking(unittest.TestCase):
    def test_an_instance_stays_a_target_once_observed(self) -> None:
        """
        Input: five frames in which instance 7 gets 0, 0, 3, 0 and 0 points and instance 8 gets
          5, 5, 5, 0 and 1 points, with a point threshold of 2.
        Expected: instance 7 becomes a target in its first frame with at least 2 points and stays
          one afterwards, and instance 8 is a target from its first frame.
        """
        tracker = _Trackers.build(2, 2, 0.5)
        ids = [torch.tensor([7, 8])]
        point_counts = [[0, 5], [0, 5], [3, 5], [0, 0], [0, 1]]
        observed = []
        for frame_index, counts in enumerate(point_counts):
            tracker.begin_frame(
                _continue(1), None if frame_index == 0 else torch.zeros((1, 2), dtype=torch.long), 3
            )
            observed.append(tracker.follower.observe(ids, [torch.tensor(counts)])[0].tolist())
            tracker.track_ids(torch.zeros((1, 3)))

        # Instance 7 is a target from its first frame with 2 points on, also without points later
        self.assertEqual([mask[0] for mask in observed], [False, False, True, True, True])
        self.assertEqual([mask[1] for mask in observed], [True] * 5)

    def test_a_lane_starting_a_stream_forgets_its_instances_and_tracks(self) -> None:
        """
        Input: two lanes that observe instances 1 and 2 and get tracks, then lane 1 starting a new
          stream while lane 0 continues.
        Expected: lane 0 keeps instance 1 and its track, lane 1 forgets instance 2 and its tracks.
        """
        tracker = _Trackers.build(2, 1, 0.5)
        tracker.begin_frame(_continue(2), None, 3)
        tracker.follower.observe(
            [torch.tensor([1]), torch.tensor([2])], [torch.tensor([4]), torch.tensor([4])]
        )
        tracker.track_ids(torch.tensor([[0.9, 0.1, 0.9], [0.9, 0.1, 0.1]]))

        tracker.begin_frame(torch.tensor([True, False]), torch.tensor([[0, 2], [0, 1]]), 3)
        masks = tracker.follower.observe(
            [torch.tensor([1]), torch.tensor([2])], [torch.tensor([0]), torch.tensor([0])]
        )

        self.assertEqual([mask.tolist() for mask in masks], [[True], [False]])
        self.assertEqual(tracker.track_ids._slot_track_id.tolist(), [[0, 1], [-1, -1]])

    def test_a_state_made_in_inference_mode_restarts_a_stream_outside_it(self) -> None:
        """
        Input: two lanes tracked in inference mode, as trainer.validate does, then a frame in which
          lane 1 starts a stream outside it.
        Expected: lane 1 starts with no owner in its slots.
        """
        tracker = _Trackers.build(2, 1, 0.5)
        with torch.inference_mode():
            tracker.begin_frame(_continue(2), None, 3)
            tracker.track_ids(torch.zeros((2, 3)))

        tracker.begin_frame(torch.tensor([True, False]), torch.zeros((2, 2), dtype=torch.long), 3)

        self.assertEqual(tracker.follower._slot_owner[1].tolist(), [-1, -1])

    def test_slots_carry_the_owner_and_the_track_of_their_query(self) -> None:
        """
        Input: a frame whose queries 1 and 3 get tracks, then a frame whose slots cache queries 3
          and 1 with their owners set.
        Expected: each slot carries the owner and the track of the query it was cached from, and a
          new confident query starts the next track.
        """
        tracker = _Trackers.build(2, 1, 0.5)
        tracker.begin_frame(_continue(1), None, 4)
        first = tracker.track_ids(torch.tensor([[0.2, 0.9, 0.1, 0.8]]))
        self.assertEqual(first.tolist(), [[-1, 0, -1, 1]])
        tracker.follower.set_query_owners(
            [0], torch.tensor([[-1, 30, -1, 31]]), torch.tensor([[0.0, 0.9, 0.0, 0.8]])
        )

        # The bank cached query 3 into slot 0 and query 1 into slot 1
        tracker.begin_frame(_continue(1), torch.tensor([[3, 1]]), 4)
        self.assertEqual(tracker.follower.slot_owners([0]).tolist(), [[31, 30]])
        second = tracker.track_ids(torch.tensor([[0.1, 0.1, 0.7, 0.2]]))
        # Slots keep their tracks whatever their score, a new confident query starts track 2
        self.assertEqual(second.tolist(), [[1, 0, 2, -1]])

    def test_assignment_keeps_the_followed_instance_and_frees_the_rest(self) -> None:
        """
        Input: two boxes, slot 0 following instance 10 in the frame, slot 1 following instance 99
          that left the scene, and queries on both boxes.
        Expected: slot 0 keeps instance 10 on its query, the query on the other box takes instance
          11, and slot 1 is background.
        """
        boxes = torch.tensor(
            [
                [5.0, -2.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0],
                [-5.0, 3.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0],
            ]
        )
        ground_truth = encode_ground_truth([boxes], [torch.tensor([1, 1])], torch.device("cpu"))[0]
        pred_anchor = torch.randn(1, 8, NORMALIZED_BOX3D_DIM) * 20.0
        # Query 0 (a slot) sits far off, queries 4 and 5 sit exactly on the two boxes
        pred_anchor[0, 4] = ground_truth.anchor[0]
        pred_anchor[0, 5] = ground_truth.anchor[1]
        cls_logits = torch.full((1, 8, 2), -6.0)
        cls_logits[0, 4:6, 1] = 6.0
        instance_ids = [torch.tensor([10, 11])]

        # Slot 0 follows instance 10, slot 1 follows instance 99 that left the scene
        targets = Sparse4DAssigner()(
            cls_logits,
            pred_anchor,
            pad_ground_truth([ground_truth], instance_ids, torch.device("cpu")),
            np.array([[10, 99]]),
        )

        self.assertEqual(targets.assigned_instance[0].tolist(), [10, -1, -1, -1, -1, 11, -1, -1])
        self.assertFalse(targets.matched[0, 1])
        self.assertEqual(targets.num_pos, 2)

    def test_pad_ground_truth_keeps_the_instance_ids_of_every_sample(self) -> None:
        """
        Input: two samples with two boxes of instances 7 and 8 and one box of instance 5.
        Expected: every sample keeps its own boxes and instance ids in order, and the padding of
          the shorter sample holds the label -1.
        """
        boxes = [
            torch.tensor([[5.0, -2.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]] * 2),
            torch.tensor([[-5.0, 3.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]]),
        ]
        encoded = encode_ground_truth(
            boxes, [torch.tensor([0, 1]), torch.tensor([2])], torch.device("cpu")
        )

        padded = pad_ground_truth(
            encoded, [torch.tensor([7, 8]), torch.tensor([5])], torch.device("cpu")
        )

        self.assertEqual(padded.num_boxes, [2, 1])
        self.assertEqual([ids.tolist() for ids in padded.instance_ids], [[7, 8], [5]])
        self.assertEqual(padded.labels.tolist(), [[0, 1], [2, -1]])

    def test_a_free_slot_does_not_follow_a_box_of_instance_minus_one(self) -> None:
        """
        Input: two free slots, owner -1, and one box whose instance id is -1, the id of a query
          without a track, with a query on the box.
        Expected: the box is matched once, to the query on it, and no slot takes it.
        """
        box = torch.tensor([[5.0, -2.0, 0.5, 4.5, 1.9, 1.7, 0.4, 0.0, 0.0]])
        ground_truth = encode_ground_truth([box], [torch.tensor([1])], torch.device("cpu"))[0]
        pred_anchor = torch.randn(1, 8, NORMALIZED_BOX3D_DIM) * 20.0
        pred_anchor[0, 4] = ground_truth.anchor[0]
        cls_logits = torch.full((1, 8, 2), -6.0)
        cls_logits[0, 4, 1] = 6.0

        targets = Sparse4DAssigner()(
            cls_logits,
            pred_anchor,
            pad_ground_truth([ground_truth], [torch.tensor([-1])], torch.device("cpu")),
            np.array([[-1, -1]]),
        )

        self.assertEqual(targets.num_pos, 1)
        self.assertTrue(targets.matched[0, 4])

    def test_assignment_without_ground_truth_sends_followed_slots_to_background(self) -> None:
        """
        Input: a frame without boxes and a slot following instance 10.
        Expected: no query is matched and every slot is background.
        """
        ground_truth = encode_ground_truth(
            [torch.zeros((0, 9))],
            [torch.zeros((0,), dtype=torch.long)],
            torch.device("cpu"),
        )[0]

        targets = Sparse4DAssigner()(
            torch.zeros((1, 8, 2)),
            torch.zeros((1, 8, NORMALIZED_BOX3D_DIM)),
            pad_ground_truth(
                [ground_truth], [torch.zeros((0,), dtype=torch.long)], torch.device("cpu")
            ),
            np.array([[10, -1]]),
        )

        self.assertEqual(targets.num_pos, 0)
        self.assertTrue((targets.assigned_instance == -1).all())

    def test_an_unconfident_match_takes_no_instance(self) -> None:
        """
        Input: query 0 scored above the birth score and matched to instance 30, and query 1 scored
          below it and matched to instance 31.
        Expected: the slot of query 0 follows instance 30, and the slot of query 1 stays free.
        """
        tracker = _Trackers.build(2, 1, 0.5)
        tracker.begin_frame(_continue(1), None, 3)
        tracker.track_ids(torch.zeros((1, 3)))
        tracker.follower.set_query_owners(
            [0], torch.tensor([[30, 31, -1]]), torch.tensor([[0.9, 0.1, 0.0]])
        )

        tracker.begin_frame(_continue(1), torch.tensor([[0, 1]]), 3)

        # Query 1 matched instance 31 below the birth score, so its slot stays free
        self.assertEqual(tracker.follower.slot_owners([0]).tolist(), [[30, -1]])

    def test_slots_keep_their_owner_through_frames_without_assignment(self) -> None:
        """
        Input: two lanes whose slots follow instances, then a frame where lane 0 is assigned no box
          while lane 1, between its key frames, gets no assignment, then frames without any.
        Expected: lane 0 frees its slots, lane 1 keeps its owners in the slots the bank moves them
          to, until it starts a new stream.
        Check: the slot owners of every frame.
        """
        tracker = _Trackers.build(2, 0, 0.3)
        confident = torch.full((2, 5), 0.9)
        tracker.begin_frame(torch.tensor([False, False]), None, 5)
        tracker.track_ids(confident)
        owners = torch.tensor([[-1, -1, -1, 30, 31], [-1, -1, -1, 40, 41]])
        tracker.follower.set_query_owners([0, 1], owners, confident)
        # The bank caches queries 3 and 4 into the two slots of both lanes
        tracker.begin_frame(_continue(2), torch.tensor([[3, 4], [3, 4]]), 5)
        tracker.track_ids(confident)
        self.assertEqual(tracker.follower.slot_owners([0, 1]).tolist(), [[30, 31], [40, 41]])

        tracker.follower.set_query_owners([0], torch.full((1, 5), -1), confident[:1])
        # Slot 1 moves to slot 0 and a fresh query takes slot 1
        tracker.begin_frame(_continue(2), torch.tensor([[1, 4], [1, 4]]), 5)
        tracker.track_ids(confident)
        self.assertEqual(tracker.follower.slot_owners([0, 1]).tolist(), [[-1, -1], [41, -1]])

        tracker.begin_frame(torch.tensor([False, True]), torch.tensor([[0, 1], [0, 1]]), 5)
        self.assertEqual(tracker.follower.slot_owners([0, 1]).tolist(), [[-1, -1], [41, -1]])
        tracker.track_ids(confident)
        tracker.begin_frame(torch.tensor([True, False]), torch.tensor([[0, 1], [0, 1]]), 5)
        self.assertEqual(tracker.follower.slot_owners([0, 1]).tolist(), [[-1, -1], [-1, -1]])
