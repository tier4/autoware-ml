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

"""Identity pairing and identity counts of the IDF1 metric."""

from __future__ import annotations

import math
import unittest

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.tracking3d.idf1 import Idf1
from autoware_ml.metrics.tracking3d.structures import TrackingFrame, TrackingState
from autoware_ml.metrics.tracking3d.tests.tracking_frame_fixtures import tracking_frame


def _report(
    streams: list[list[TrackingFrame]], class_names: tuple[str, ...] = ("car",)
) -> dict[str, float]:
    """Report the identity metrics of the streams, matched up to 2 m from a 0.5 score on."""
    report = Idf1().evaluate(
        TrackingState(
            streams=streams,
            class_names=class_names,
            match_distance=2.0,
            score_threshold=0.5,
            sweep_score_thresholds=(),
        ),
        EvalStage.VAL,
    )
    return {str(key): report.metric_value(key) for key in report.metric_names()}


class TestIdentityPairing(unittest.TestCase):
    """The one to one pairing of the objects and the tracks of a stream."""

    def test_one_track_on_one_object_scores_one(self) -> None:
        """
        Input: one object followed by track 5 over two frames.
        Expected: IDF1, ID precision and ID recall of 1.
        """
        frames = [tracking_frame([0.0], [1], [0.0], [5]), tracking_frame([0.1], [1], [0.1], [5])]
        report = _report([frames])

        self.assertEqual(report["idf1"], 1.0)
        self.assertEqual(report["idp"], 1.0)
        self.assertEqual(report["idr"], 1.0)

    def test_an_object_keeps_its_longest_track_not_its_first(self) -> None:
        """
        Input: one object followed by track 5 over one frame, then by track 6 over three.
        Expected: the three boxes of track 6 match, the frame on track 5 costs a miss and a false
          positive, so every metric is 3/4.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [5]),
            tracking_frame([0.1], [1], [0.1], [6]),
            tracking_frame([0.2], [1], [0.2], [6]),
            tracking_frame([0.3], [1], [0.3], [6]),
        ]
        report = _report([frames])

        self.assertEqual(report["idf1"], 0.75)
        self.assertEqual(report["idp"], 0.75)
        self.assertEqual(report["idr"], 0.75)

    def test_a_track_matches_one_object_alone(self) -> None:
        """
        Input: two objects 50 m apart over five frames, track 5 on the first over three frames
          and on the second over the last two.
        Expected: the three boxes on the first object match, 3 of 5 tracked boxes and of 10
          ground truth boxes.
        """
        frames = [tracking_frame([0.0, 50.0], [1, 2], [0.0], [5]) for _ in range(3)]
        frames += [tracking_frame([0.0, 50.0], [1, 2], [50.0], [5]) for _ in range(2)]
        report = _report([frames])

        self.assertEqual(report["idp"], 0.6)
        self.assertEqual(report["idr"], 0.3)
        self.assertEqual(report["idf1"], 0.4)

    def test_the_pairing_takes_the_largest_total_overlap(self) -> None:
        """
        Input: track 5 between objects 1 and 2 over three frames, within reach of both, then
          track 6 on object 1 over two frames with object 2 alone.
        Expected: object 2 takes track 5 and object 1 track 6, five matches, where giving track 5
          to object 1 leaves three.
        """
        frames = [tracking_frame([0.0, 2.0], [1, 2], [1.0], [5]) for _ in range(3)]
        frames += [tracking_frame([0.0, 50.0], [1, 2], [0.0], [6]) for _ in range(2)]
        report = _report([frames])

        self.assertEqual(report["idp"], 1.0)
        self.assertEqual(report["idr"], 0.5)
        self.assertEqual(report["idf1"], 2 / 3)

    def test_a_box_out_of_reach_of_its_object_is_no_match(self) -> None:
        """
        Input: one object followed by track 5 over two frames, 3 m away in the second.
        Expected: the box of the first frame alone matches.
        """
        frames = [tracking_frame([0.0], [1], [0.0], [5]), tracking_frame([0.0], [1], [3.0], [5])]
        report = _report([frames])

        self.assertEqual(report["idf1"], 0.5)

    def test_every_stream_pairs_its_own_objects_and_tracks(self) -> None:
        """
        Input: two streams of two frames with an object of id 1, on track 5 in the first stream
          and on track 6 in the second.
        Expected: an IDF1 of 1, the object of one stream is not the object of the other.
        """
        streams = [
            [tracking_frame([0.0], [1], [0.0], [track_id]) for _ in range(2)] for track_id in (5, 6)
        ]
        report = _report(streams)

        self.assertEqual(report["idf1"], 1.0)

    def test_the_counts_of_every_stream_add_up(self) -> None:
        """
        Input: a stream with an object on track 5 and a stream with an object and a track 50 m
          from it.
        Expected: one match, one miss and one false positive over both streams, an IDF1 of 1/2.
        """
        streams = [
            [tracking_frame([0.0], [1], [0.0], [5])],
            [tracking_frame([0.0], [1], [50.0], [5])],
        ]
        report = _report(streams)

        self.assertEqual(report["idf1"], 0.5)

    def test_a_stream_without_frames_adds_nothing(self) -> None:
        """
        Input: a stream without a frame next to a stream with an object on track 5.
        Expected: an IDF1 of 1, and every metric NaN for the empty stream alone.
        """
        self.assertEqual(_report([[], [tracking_frame([0.0], [1], [0.0], [5])]])["idf1"], 1.0)
        self.assertTrue(math.isnan(_report([[]])["idf1"]))


class TestIdentityCounts(unittest.TestCase):
    """The boxes the identity counts hold."""

    def test_every_class_pairs_and_reports_on_its_own(self) -> None:
        """
        Input: a car on track 5 over two frames, a bus under a track of class car in the first
          frame and of class bus in the second.
        Expected: an IDF1 of 4/5 for the cars, 2 matches and a false positive, of 2/3 for the
          buses, 1 match and a miss, and of 3/4 overall.
        """
        frames = [
            tracking_frame(
                [0.0, 50.0], [1, 2], [0.0, 50.0], [5, 6], gt_labels=[0, 1], pred_labels=[0, 0]
            ),
            tracking_frame(
                [0.0, 50.0], [1, 2], [0.0, 50.0], [5, 6], gt_labels=[0, 1], pred_labels=[0, 1]
            ),
        ]
        report = _report([frames], class_names=("car", "bus"))

        self.assertEqual(report["idf1_car"], 0.8)
        self.assertEqual(report["idf1_bus"], 2 / 3)
        self.assertEqual(report["idf1"], 0.75)

    def test_a_class_without_ground_truth_reports_no_value_of_its_own(self) -> None:
        """
        Input: a car on track 5 and a track of class bus without a ground truth box.
        Expected: no bus IDF1, and the bus track as a false positive in the overall precision.
        """
        frame = tracking_frame([0.0], [1], [0.0, 50.0], [5, 6], pred_labels=[0, 1])
        report = _report([[frame]], class_names=("car", "bus"))

        self.assertNotIn("idf1_bus", report)
        self.assertEqual(report["idp"], 0.5)

    def test_a_track_on_an_ignored_box_counts_neither_way(self) -> None:
        """
        Input: an object on track 5 and track 6 on an ignored box over two frames.
        Expected: track 6 is no false positive, every metric is 1.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0, 30.5], [5, 6], ignored_x=[30.0]) for _ in range(2)
        ]
        report = _report([frames])

        self.assertEqual(report["idp"], 1.0)
        self.assertEqual(report["idf1"], 1.0)

    def test_a_paired_track_is_spared_on_an_ignored_box_too(self) -> None:
        """
        Input: track 5 on an object in the first frame and on an ignored box in the second, where
          the object is missed.
        Expected: the box on the ignored box is no false positive, the miss still lowers recall.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [5], ignored_x=[30.0]),
            tracking_frame([0.0], [1], [30.0], [5], ignored_x=[30.0]),
        ]
        report = _report([frames])

        self.assertEqual(report["idp"], 1.0)
        self.assertEqual(report["idr"], 0.5)

    def test_a_box_on_an_object_under_another_track_claims_no_ignored_box(self) -> None:
        """
        Input: an object with an ignored box 1 m from it, on track 5 over three frames and on
          track 6 in the fourth.
        Expected: the box of track 6 is on the object, so it stays a false positive next to the
          ignored box, and every metric is 3/4 as without the ignored box.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [track_id], ignored_x=[1.0])
            for track_id in (5, 5, 5, 6)
        ]
        report = _report([frames])

        self.assertEqual(report["idp"], 0.75)
        self.assertEqual(report["idr"], 0.75)
        self.assertEqual(report["idf1"], 0.75)

    def test_a_second_track_on_an_object_is_left_out_on_an_ignored_box(self) -> None:
        """
        Input: an object on track 5 over two frames, in the second with track 6 at 0.5 m from it
          and an ignored box at 1 m.
        Expected: track 6 gets no ground truth box in its frame and claims the ignored box, so
          ID precision is 1, and 2/3 without the ignored box.
        """
        first = tracking_frame([0.0], [1], [0.0], [5])
        report = _report([[first, tracking_frame([0.0], [1], [0.0, 0.5], [5, 6], ignored_x=[1.0])]])
        report_without = _report([[first, tracking_frame([0.0], [1], [0.0, 0.5], [5, 6])]])

        self.assertEqual(report["idp"], 1.0)
        self.assertEqual(report_without["idp"], 2 / 3)

    def test_a_left_out_box_that_is_an_identity_match_spares_no_other_box(self) -> None:
        """
        Input: an object on track 6 over two frames, in the second with track 5 at 1.5 m on an
          ignored box, then on track 5 over three frames.
        Expected: the object pairs with track 5, whose left out box of the second frame is a
          match, so both boxes of track 6 stay false positives: ID precision 4/6, ID recall 4/5.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [6]),
            tracking_frame([0.0], [1], [0.0, 1.5], [6, 5], ignored_x=[2.0]),
        ]
        frames += [tracking_frame([0.0], [1], [0.0], [5]) for _ in range(3)]
        report = _report([frames])

        self.assertEqual(report["idp"], 2 / 3)
        self.assertEqual(report["idr"], 0.8)

    def test_the_left_out_boxes_follow_the_pair_carried_over(self) -> None:
        """
        Input: an object on track 5 over two frames, in the second with track 5 at 1.5 m, track 6
          at 0.1 m and an ignored box at 0.2 m.
        Expected: track 5 keeps the object in the second frame, so the nearer track 6 is left out
          on the ignored box and ID precision is 1.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [5]),
            tracking_frame([0.0], [1], [1.5, 0.1], [5, 6], ignored_x=[0.2]),
        ]
        report = _report([frames])

        self.assertEqual(report["idp"], 1.0)

    def test_no_pair_carries_over_from_another_stream(self) -> None:
        """
        Input: a stream with an object on track 5, then a stream that starts with track 5 at
          1.5 m, track 6 at 0.1 m and an ignored box at 0.2 m, and goes on with track 5.
        Expected: the second stream starts without a pair, so the nearer track 6 takes the object
          and is a false positive of the identity pairing with track 5: ID precision 3/4.
        """
        streams = [
            [tracking_frame([0.0], [1], [0.0], [5])],
            [
                tracking_frame([0.0], [1], [1.5, 0.1], [5, 6], ignored_x=[0.2]),
                tracking_frame([0.0], [1], [0.0], [5]),
            ],
        ]
        report = _report(streams)

        self.assertEqual(report["idp"], 0.75)

    def test_a_box_below_the_score_threshold_leaves(self) -> None:
        """
        Input: an object on track 5 and a track scored 0.4 without an object.
        Expected: the weak track is no false positive.
        """
        frame = tracking_frame([0.0], [1], [0.0, 50.0], [5, 6], pred_scores=[0.9, 0.4])
        report = _report([[frame]])

        self.assertEqual(report["idp"], 1.0)

    def test_tracks_without_ground_truth_score_zero_and_no_recall(self) -> None:
        """
        Input: one frame with a track and no ground truth box.
        Expected: an IDF1 and an ID precision of 0, an undefined ID recall.
        """
        report = _report([[tracking_frame([], [], [0.0], [5])]])

        self.assertEqual(report["idf1"], 0.0)
        self.assertEqual(report["idp"], 0.0)
        self.assertTrue(math.isnan(report["idr"]))

    def test_ground_truth_without_a_track_scores_zero_and_no_precision(self) -> None:
        """
        Input: one frame with a ground truth box and no track.
        Expected: an IDF1 and an ID recall of 0, an undefined ID precision.
        """
        report = _report([[tracking_frame([0.0], [1], [], [])]])

        self.assertEqual(report["idf1"], 0.0)
        self.assertEqual(report["idr"], 0.0)
        self.assertTrue(math.isnan(report["idp"]))

    def test_frames_without_boxes_are_undefined(self) -> None:
        """
        Input: one frame without a ground truth or a tracked box.
        Expected: every metric is NaN.
        """
        report = _report([[tracking_frame([], [], [], [])]])

        for name in ("idf1", "idp", "idr"):
            self.assertTrue(math.isnan(report[name]))


if __name__ == "__main__":
    unittest.main()
