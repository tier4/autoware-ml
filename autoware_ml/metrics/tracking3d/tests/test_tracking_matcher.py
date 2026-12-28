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

"""Gating, CLEAR MOT match and ignored box claims of the tracking matcher."""

from __future__ import annotations

import unittest

import numpy as np

from autoware_ml.metrics.tracking3d.tracking_matcher import (
    ClearMotStreamMatcher,
    TrackingMatcher,
    stream_positions,
)
from autoware_ml.metrics.tracking3d.tests.tracking_frame_fixtures import tracking_frame


class TestGating(unittest.TestCase):
    """The boxes of the class and the pairs within reach."""

    def test_the_matcher_holds_the_boxes_of_its_class_alone(self) -> None:
        """
        Input: a ground truth and a tracked box of class 0 and of class 1, matched for class 1.
        Expected: the ids and the one distance of the class 1 boxes.
        """
        frame = tracking_frame(
            [0.0, 10.0], [1, 2], [0.5, 11.5], [7, 8], gt_labels=[0, 1], pred_labels=[0, 1]
        )
        matcher = TrackingMatcher(frame, 1, 2.0)

        self.assertEqual(matcher.gt_ids.tolist(), [2])
        self.assertEqual(matcher.pred_ids.tolist(), [8])
        self.assertEqual(matcher.distance.tolist(), [[1.5]])

    def test_the_distance_is_the_norm_of_both_bev_axes(self) -> None:
        """
        Input: a ground truth box at the origin and a tracked box 3 m along x and 4 m along y.
        Expected: a distance of 5 m.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [3.0], [7], pred_y=[4.0]), 0, 5.0)

        self.assertEqual(matcher.distance.tolist(), [[5.0]])

    def test_a_pair_at_the_match_distance_is_within_reach_and_one_beyond_is_not(self) -> None:
        """
        Input: one ground truth box, tracked boxes 2.0 m and 2.5 m from it, a 2.0 m match distance.
        Expected: the first pair is reachable, the second is not.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [2.0, 2.5], [7, 8]), 0, 2.0)

        self.assertEqual(matcher.reachable.tolist(), [[True, False]])

    def test_the_similarity_falls_from_one_to_zero_at_the_match_distance(self) -> None:
        """
        Input: one ground truth box, tracked boxes 0 m, 0.5 m, 2.0 m and 2.5 m from it, a 2.0 m
          match distance.
        Expected: similarities of 1, 0.75, 0 and 0, a box beyond the match distance is no less
          similar than one at it.
        """
        matcher = TrackingMatcher(
            tracking_frame([0.0], [1], [0.0, 0.5, 2.0, 2.5], [6, 7, 8, 9]), 0, 2.0
        )

        self.assertEqual(matcher.similarity.tolist(), [[1.0, 0.75, 0.0, 0.0]])

    def test_a_class_without_boxes_gives_empty_pairs(self) -> None:
        """
        Input: a frame without a box, matched for class 0.
        Expected: an empty distance matrix and no pair.
        """
        matcher = TrackingMatcher(tracking_frame([], [], [], []), 0, 2.0)

        self.assertEqual(matcher.distance.shape, (0, 0))
        self.assertEqual(matcher.clear_mot_match({}), {})


class TestClearMotPairing(unittest.TestCase):
    """The one to one pairs of CLEAR MOT."""

    def test_the_previous_track_keeps_its_object_over_a_nearer_track(self) -> None:
        """
        Input: one object, track 8 at 0.1 m, then track 7 at 1.5 m that held the object in the
          previous frame.
        Expected: the object stays with track 7, and takes track 8 without a previous pair.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [0.1, 1.5], [8, 7]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({1: 7}), {0: 1})
        self.assertEqual(matcher.clear_mot_match({}), {0: 0})

    def test_a_previous_track_out_of_reach_gives_way(self) -> None:
        """
        Input: one object, its previous track 7 at 2.5 m and track 8 at 0.5 m.
        Expected: the object is paired with track 8.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [2.5, 0.5], [7, 8]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({1: 7}), {0: 1})

    def test_the_free_boxes_pair_by_the_smallest_total_distance(self) -> None:
        """
        Input: objects at 0 and 3, a track at 1 within reach of both and a track at -2 within
          reach of the first alone.
        Expected: both objects are paired, the first with the far track, where pairing every
          object with its nearest track would leave the second without one.
        """
        matcher = TrackingMatcher(tracking_frame([0.0, 3.0], [1, 2], [1.0, -2.0], [7, 8]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({}), {0: 1, 1: 0})

    def test_a_free_object_takes_the_nearest_of_the_tracks_within_reach(self) -> None:
        """
        Input: one object, tracks 0.1 m and 1.5 m from it, in either order.
        Expected: the object is paired with the track at 0.1 m in both orders.
        """
        near_first = TrackingMatcher(tracking_frame([0.0], [1], [0.1, 1.5], [7, 8]), 0, 2.0)
        near_last = TrackingMatcher(tracking_frame([0.0], [1], [1.5, 0.1], [7, 8]), 0, 2.0)

        self.assertEqual(near_first.clear_mot_match({}), {0: 0})
        self.assertEqual(near_last.clear_mot_match({}), {0: 1})

    def test_boxes_out_of_reach_stay_without_a_pair(self) -> None:
        """
        Input: one object and one track 5 m from it.
        Expected: no pair.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [5.0], [7]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({}), {})

    def test_a_carried_over_track_is_taken_from_the_free_boxes(self) -> None:
        """
        Input: objects at 0 and 1, track 7 at 0.9 that held the first in the previous frame.
        Expected: track 7 stays with the first object, the second, though nearer, gets no pair.
        """
        matcher = TrackingMatcher(tracking_frame([0.0, 1.0], [1, 2], [0.9], [7]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({1: 7}), {0: 0})

    def test_a_track_two_objects_held_carries_over_to_the_first_alone(self) -> None:
        """
        Input: objects at 0 and 1, track 7 at 0.5 given as the previous track of both.
        Expected: track 7 is paired with the first object alone.
        """
        matcher = TrackingMatcher(tracking_frame([0.0, 1.0], [1, 2], [0.5], [7]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({1: 7, 2: 7}), {0: 0})

    def test_an_object_without_a_previous_track_carries_no_track_over(self) -> None:
        """
        Input: one object without a previous pair, a box of track id -1 at 1.5 m and track 8 at
          0.1 m.
        Expected: the object takes the nearer track 8.
        """
        matcher = TrackingMatcher(tracking_frame([0.0], [1], [1.5, 0.1], [-1, 8]), 0, 2.0)

        self.assertEqual(matcher.clear_mot_match({}), {0: 1})


class TestClaimsIgnored(unittest.TestCase):
    """The tracked boxes that claim an ignored box."""

    def test_the_claims_follow_the_order_of_the_selected_boxes(self) -> None:
        """
        Input: tracked boxes at 0, 20 and 40, ignored boxes at 0 and 40, the boxes at 40 and 20
          selected in this order.
        Expected: the box at 40 claims, the box at 20 does not, and the unselected box at 0 is
          left out.
        """
        frame = tracking_frame([], [], [0.0, 20.0, 40.0], [7, 8, 9], ignored_x=[0.0, 40.0])
        matcher = TrackingMatcher(frame, 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([2, 1])).tolist(), [True, False])

    def test_one_ignored_box_goes_to_the_best_scored_track(self) -> None:
        """
        Input: two tracked boxes within reach of one ignored box, scored 0.6 and 0.9.
        Expected: the box scored 0.9 claims it, the other does not.
        """
        frame = tracking_frame([], [], [0.1, 0.5], [7, 8], pred_scores=[0.6, 0.9], ignored_x=[0.0])
        matcher = TrackingMatcher(frame, 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([0, 1])).tolist(), [False, True])

    def test_the_scores_follow_the_selected_boxes(self) -> None:
        """
        Input: tracked boxes scored 0.6, 0.5 and 0.9, the first and the last within reach of one
          ignored box and selected last first.
        Expected: the box scored 0.9 claims it, the box scored 0.6 does not.
        """
        frame = tracking_frame(
            [], [], [0.1, 20.0, 0.5], [7, 8, 9], pred_scores=[0.6, 0.5, 0.9], ignored_x=[0.0]
        )
        matcher = TrackingMatcher(frame, 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([2, 0])).tolist(), [True, False])

    def test_an_ignored_box_of_another_class_is_not_claimed(self) -> None:
        """
        Input: a tracked box of class 0 on an ignored box of class 1.
        Expected: no claim.
        """
        frame = tracking_frame([], [], [0.0], [7], ignored_x=[0.0], ignored_labels=[1])
        matcher = TrackingMatcher(frame, 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([0])).tolist(), [False])

    def test_a_class_without_an_ignored_box_gives_no_claim(self) -> None:
        """
        Input: two tracked boxes and no ignored box.
        Expected: no claim.
        """
        matcher = TrackingMatcher(tracking_frame([], [], [0.0, 1.0], [7, 8]), 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([0, 1])).tolist(), [False, False])

    def test_no_selected_box_gives_an_empty_mask(self) -> None:
        """
        Input: an ignored box and an empty selection of tracked boxes.
        Expected: an empty mask.
        """
        frame = tracking_frame([], [], [0.0], [7], ignored_x=[0.0])
        matcher = TrackingMatcher(frame, 0, 2.0)

        self.assertEqual(matcher.claims_ignored(np.array([], dtype=np.int64)).tolist(), [])


class TestClearMotStreamMatcher(unittest.TestCase):
    """The CLEAR MOT match over the frames of a stream."""

    def test_the_pair_of_the_previous_frame_carries_over(self) -> None:
        """
        Input: one object on track 7 in the first frame, then track 8 at 0.1 m and track 7 at
          1.5 m in the second.
        Expected: the object is paired with track 7 in both frames.
        """
        stream_matcher = ClearMotStreamMatcher(2.0)
        first = stream_matcher.match(tracking_frame([0.0], [1], [0.0], [7]))
        second = stream_matcher.match(tracking_frame([0.0], [1], [0.1, 1.5], [8, 7]))

        self.assertEqual(first[0].pairs, {0: 0})
        self.assertEqual(second[0].pairs, {0: 1})

    def test_a_pair_older_than_the_previous_frame_does_not_carry_over(self) -> None:
        """
        Input: one object on track 7, a frame without a tracked box, then track 8 at 0.1 m and
          track 7 at 1.5 m.
        Expected: the object takes the nearer track 8 in the last frame.
        """
        stream_matcher = ClearMotStreamMatcher(2.0)
        stream_matcher.match(tracking_frame([0.0], [1], [0.0], [7]))
        stream_matcher.match(tracking_frame([0.0], [1], [], []))
        last = stream_matcher.match(tracking_frame([0.0], [1], [0.1, 1.5], [8, 7]))

        self.assertEqual(last[0].pairs, {0: 0})

    def test_a_new_matcher_carries_no_pair_of_another_stream(self) -> None:
        """
        Input: one object on track 7 matched by one matcher, then track 8 at 0.1 m and track 7 at
          1.5 m matched by a new matcher.
        Expected: the object takes the nearer track 8.
        """
        ClearMotStreamMatcher(2.0).match(tracking_frame([0.0], [1], [0.0], [7]))
        matches = ClearMotStreamMatcher(2.0).match(tracking_frame([0.0], [1], [0.1, 1.5], [8, 7]))

        self.assertEqual(matches[0].pairs, {0: 0})

    def test_an_unpaired_box_on_an_ignored_box_is_left_out(self) -> None:
        """
        Input: one object with a tracked box on it, a tracked box on an ignored box and a tracked
          box on nothing.
        Expected: the last two are unpaired, the one on the ignored box alone is left out.
        """
        frame = tracking_frame([0.0], [1], [0.0, 20.0, 40.0], [7, 8, 9], ignored_x=[20.0])
        match = ClearMotStreamMatcher(2.0).match(frame)[0]

        self.assertEqual(match.pairs, {0: 0})
        self.assertEqual(match.unpaired.tolist(), [1, 2])
        self.assertEqual(match.left_out.tolist(), [1])

    def test_every_class_with_a_box_is_matched_apart(self) -> None:
        """
        Input: a ground truth box of class 0 and a tracked box of class 2 at one place, and an
          ignored box of class 1.
        Expected: a match of class 0 and of class 2 in class order, neither with a pair, and none
          of class 1.
        """
        frame = tracking_frame(
            [0.0],
            [1],
            [0.0],
            [7],
            gt_labels=[0],
            pred_labels=[2],
            ignored_x=[10.0],
            ignored_labels=[1],
        )
        matches = ClearMotStreamMatcher(2.0).match(frame)

        self.assertEqual(list(matches), [0, 2])
        self.assertEqual(matches[0].pairs, {})
        self.assertEqual(matches[2].unpaired.tolist(), [0])

    def test_the_pairs_of_every_class_carry_over(self) -> None:
        """
        Input: an object of class 0 on track 7 and one of class 1 on track 9, then track 8 at
          0.1 m and track 7 at 1.5 m from the first object, with the second still on track 9.
        Expected: the first object stays with track 7, though its class is not the last matched.
        """
        stream_matcher = ClearMotStreamMatcher(2.0)
        stream_matcher.match(
            tracking_frame(
                [0.0, 50.0], [1, 2], [0.0, 50.0], [7, 9], gt_labels=[0, 1], pred_labels=[0, 1]
            )
        )
        second = stream_matcher.match(
            tracking_frame(
                [0.0, 50.0],
                [1, 2],
                [0.1, 1.5, 50.0],
                [8, 7, 9],
                gt_labels=[0, 1],
                pred_labels=[0, 0, 1],
            )
        )

        self.assertEqual(second[0].pairs, {0: 1})

    def test_a_frame_without_boxes_gives_no_match(self) -> None:
        """
        Input: a frame without a box.
        Expected: no class is matched.
        """
        self.assertEqual(ClearMotStreamMatcher(2.0).match(tracking_frame([], [], [], [])), {})

    def test_a_stream_is_matched_in_turn_from_the_score_threshold_on(self) -> None:
        """
        Input: a stream of one object on track 7, then with track 8 at 0.1 m, track 7 at 1.5 m and
          a track scored 0.4 on nothing, matched from a 0.5 score on.
        Expected: one match per frame, the object stays with track 7 in the second, and track 8
          alone is unpaired there.
        """
        stream = [
            tracking_frame([0.0], [1], [0.0], [7]),
            tracking_frame([0.0], [1], [0.1, 1.5, 40.0], [8, 7, 9], pred_scores=[0.9, 0.9, 0.4]),
        ]
        matches = list(ClearMotStreamMatcher.match_stream(stream, 2.0, 0.5))

        self.assertEqual(len(matches), 2)
        self.assertEqual(matches[1][0].pairs, {0: 1})
        self.assertEqual(matches[1][0].unpaired.tolist(), [0])

    def test_the_matches_of_a_stream_are_gathered_by_class_in_time_order(self) -> None:
        """
        Input: a stream of a car on its only track, then on the second of two tracks, with a bus
          in the second frame alone.
        Expected: two matches of the cars in the order of the frames and one of the buses, the
          bus has none in the frame without a box of its class, and no entry for another class.
        """
        stream = [
            tracking_frame([0.0], [1], [0.0], [7]),
            tracking_frame([0.0, 50.0], [1, 2], [40.0, 0.0], [8, 7], gt_labels=[0, 1]),
        ]
        class_matches = ClearMotStreamMatcher.match_classes(stream, 2.0, 0.5)

        self.assertEqual(sorted(class_matches), [0, 1])
        self.assertEqual([match.pairs for match in class_matches[0]], [{0: 0}, {0: 1}])
        self.assertEqual([match.pairs for match in class_matches[1]], [{}])
        self.assertNotIn(2, class_matches)
        with self.assertRaises(KeyError):
            class_matches[2]

    def test_a_stream_without_frames_gives_no_match(self) -> None:
        """
        Input: a stream without a frame.
        Expected: no match.
        """
        self.assertEqual(list(ClearMotStreamMatcher.match_stream([], 2.0, 0.5)), [])


class TestStreamPositions(unittest.TestCase):
    """The position of the boxes of every frame among the identities of a stream."""

    def test_every_box_gets_the_position_of_its_id_in_id_order(self) -> None:
        """
        Input: frames with the ids 7 and 3, then 9 and 7, then none.
        Expected: three identities, 3, 7 and 9 at the positions 0, 1 and 2, and no position for
          the frame without a box. A stream without a frame has no ids to index and is refused.
        """
        with self.assertRaises(ValueError):
            stream_positions([])
        num_ids, positions = stream_positions(
            [
                np.array([7, 3], dtype=np.int64),
                np.array([9, 7], dtype=np.int64),
                np.array([], dtype=np.int64),
            ]
        )

        self.assertEqual(num_ids, 3)
        self.assertEqual([position.tolist() for position in positions], [[1, 0], [2, 1], []])


if __name__ == "__main__":
    unittest.main()
