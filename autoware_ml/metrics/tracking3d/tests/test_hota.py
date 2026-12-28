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

"""Matching, detection and association counts of the HOTA metric."""

from __future__ import annotations

import math
import unittest

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.tracking3d.hota import Hota
from autoware_ml.metrics.tracking3d.structures import TrackingFrame, TrackingState
from autoware_ml.metrics.tracking3d.tests.tracking_frame_fixtures import tracking_frame

_METRIC_NAMES = ("hota", "deta", "assa", "detre", "detpr", "assre", "asspr", "loca")


def _report(
    streams: list[list[TrackingFrame]], class_names: tuple[str, ...] = ("car",)
) -> dict[str, float]:
    """Report the HOTA metrics of the streams, matched up to 2 m from a 0.5 score on."""
    report = Hota().evaluate(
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


def _one_object(track_ids: list[int | None]) -> list[TrackingFrame]:
    """One object with the given track on it in every frame, ``None`` for a miss."""
    return [
        tracking_frame([0.0], [1], [], [])
        if track_id is None
        else tracking_frame([0.0], [1], [0.0], [track_id])
        for track_id in track_ids
    ]


class TestDetectionAndAssociation(unittest.TestCase):
    """What a miss and a second track cost."""

    def test_one_track_on_one_object_scores_one(self) -> None:
        """
        Input: one object followed by track 5 at no distance over two frames.
        Expected: every metric is 1.
        """
        report = _report([_one_object([5, 5])])

        for name in _METRIC_NAMES:
            self.assertEqual(report[name], 1.0)

    def test_a_miss_costs_detection_and_association(self) -> None:
        """
        Input: one object over four frames, followed by track 5 in the first two.
        Expected: 2 of 4 boxes are matched, and each match shares 2 of the 4 boxes of its object
          and its track, so the detection and the association accuracy and HOTA are 1/2. No
          tracked box is wrong, so both precisions are 1.
        """
        report = _report([_one_object([5, 5, None, None])])

        self.assertAlmostEqual(report["deta"], 0.5)
        self.assertAlmostEqual(report["detre"], 0.5)
        self.assertAlmostEqual(report["detpr"], 1.0)
        self.assertAlmostEqual(report["assa"], 0.5)
        self.assertAlmostEqual(report["assre"], 0.5)
        self.assertAlmostEqual(report["asspr"], 1.0)
        self.assertAlmostEqual(report["hota"], 0.5)

    def test_a_second_track_costs_association_alone(self) -> None:
        """
        Input: one object followed by track 5 over two frames, then by track 6 over two.
        Expected: every box is matched, a detection accuracy of 1. Each match shares 2 of the 4
          boxes of its object, an association accuracy of 1/2 and a HOTA of sqrt(1/2).
        """
        report = _report([_one_object([5, 5, 6, 6])])

        self.assertAlmostEqual(report["deta"], 1.0)
        self.assertAlmostEqual(report["assa"], 0.5)
        self.assertAlmostEqual(report["assre"], 0.5)
        self.assertAlmostEqual(report["asspr"], 1.0)
        self.assertAlmostEqual(report["hota"], math.sqrt(0.5))

    def test_association_falls_with_the_time_off_the_longest_track(self) -> None:
        """
        Input: one object over eight frames, on track 5 in the first and on track 6 after, then
          on track 5 over four frames and on track 6 over four.
        Expected: an association accuracy of 50/64 for the short wrong track, the one match
          sharing 1 of 8 boxes and the seven sharing 7 of 8, and of 1/2 for the even split.
        """
        short = _report([_one_object([5, 6, 6, 6, 6, 6, 6, 6])])
        even = _report([_one_object([5, 5, 5, 5, 6, 6, 6, 6])])

        self.assertAlmostEqual(short["assa"], 50 / 64)
        self.assertAlmostEqual(even["assa"], 0.5)

    def test_every_metric_is_the_mean_of_its_value_at_every_threshold(self) -> None:
        """
        Input: one object over four frames, on track 5 at no distance over two and on track 6 at
          1 m over two, a similarity of 1/2.
        Expected: all four boxes match at the 10 thresholds up to 0.5, a HOTA of sqrt(1/2) there,
          and the two boxes of track 5 at the other 9, a HOTA of sqrt(1/6). HOTA is the mean of
          the 19 values, not the root of the mean detection accuracy of 13/19 times the mean
          association accuracy of 1/2. The matches have a similarity of 3/4 at the first 10
          thresholds and of 1 at the other 9.
        """
        frames = [tracking_frame([0.0], [1], [0.0], [5]) for _ in range(2)]
        frames += [tracking_frame([0.0], [1], [1.0], [6]) for _ in range(2)]
        report = _report([frames])
        hota = (10 / math.sqrt(2) + 9 / math.sqrt(6)) / 19

        self.assertAlmostEqual(report["hota"], hota)
        self.assertAlmostEqual(report["hota_car"], hota)
        self.assertAlmostEqual(report["deta"], 13 / 19)
        self.assertAlmostEqual(report["assa"], 0.5)
        self.assertAlmostEqual(report["loca"], (7.5 + 9.0) / 19)

    def test_one_track_on_two_objects_costs_association_precision(self) -> None:
        """
        Input: two objects 50 m apart over four frames, track 5 on the first over two frames and
          on the second over two.
        Expected: 4 of 8 ground truth boxes are matched. Each match shares 2 of the 4 boxes of
          its track and 2 of the 4 boxes of its object, 2 of the 6 boxes of either: an
          association precision and recall of 1/2 and an association accuracy of 1/3.
        """
        frames = [tracking_frame([0.0, 50.0], [1, 2], [0.0], [5]) for _ in range(2)]
        frames += [tracking_frame([0.0, 50.0], [1, 2], [50.0], [5]) for _ in range(2)]
        report = _report([frames])

        self.assertAlmostEqual(report["detre"], 0.5)
        self.assertAlmostEqual(report["asspr"], 0.5)
        self.assertAlmostEqual(report["assre"], 0.5)
        self.assertAlmostEqual(report["assa"], 1 / 3)


class TestLocalization(unittest.TestCase):
    """The localization thresholds and the pairing of a frame."""

    def test_a_box_matches_at_the_thresholds_its_similarity_reaches(self) -> None:
        """
        Input: one object followed by track 5 at 1 m over two frames, a similarity of 1/2.
        Expected: the boxes match at the 10 thresholds up to 0.5 of the 19, so HOTA and its
          detection and association parts are 10/19, and the matches have a similarity of 1/2.
        """
        frames = [tracking_frame([0.0], [1], [1.0], [5]) for _ in range(2)]
        report = _report([frames])

        for name in ("hota", "deta", "assa", "detre", "detpr", "assre", "asspr"):
            self.assertAlmostEqual(report[name], 10 / 19)
        self.assertAlmostEqual(report["loca"], 0.5)

    def test_a_box_just_below_a_threshold_does_not_reach_it(self) -> None:
        """
        Input: one object followed by track 5 at 1.001 m, a similarity of 0.4995.
        Expected: the box matches at the 9 thresholds up to 0.45 and misses 0.5, a HOTA of 9/19.
        """
        report = _report([[tracking_frame([0.0], [1], [1.001], [5])]])

        self.assertAlmostEqual(report["hota"], 9 / 19)

    def test_a_box_out_of_reach_matches_at_no_threshold(self) -> None:
        """
        Input: one object and track 5 at 3 m from it, beyond the 2 m match distance.
        Expected: a HOTA of 0, and no similarity of the matches for want of a match.
        """
        report = _report([[tracking_frame([0.0], [1], [3.0], [5])]])

        self.assertEqual(report["hota"], 0.0)
        self.assertEqual(report["assa"], 0.0)
        self.assertTrue(math.isnan(report["loca"]))

    def test_a_frame_pairs_a_track_with_its_object_of_the_stream(self) -> None:
        """
        Input: objects 1 and 2 at 0 m and 1 m with track 5 at 0.6 m and track 6 at 0.4 m, each
          nearer to the other object, then three frames with track 5 on object 1 and track 6 on
          object 2.
        Expected: the first frame pairs track 5 with object 1 and track 6 with object 2 at a
          similarity of 0.7. HOTA is 1 at the 14 thresholds up to 0.7 and 3/5 at the other 5,
          where 6 of 10 boxes match and a match shares 3 of the 5 boxes of its pair: 17/19.
        """
        frames = [tracking_frame([0.0, 1.0], [1, 2], [0.6, 0.4], [5, 6])]
        frames += [tracking_frame([0.0, 50.0], [1, 2], [0.0, 50.0], [5, 6]) for _ in range(3)]
        report = _report([frames])

        self.assertAlmostEqual(report["hota"], 17 / 19)

    def test_the_boxes_of_a_track_off_its_object_lower_its_alignment(self) -> None:
        """
        Input: one object with tracks 6 and 5 at 0.5 m on either side of it, then two frames
          with track 6 at 50 m from it.
        Expected: both tracks share as much with the object, but track 6 holds three boxes and
          track 5 one, so the first frame pairs track 5. Its one box matches at the 15 thresholds
          up to 0.75, an association precision of 15/19, where a match of track 6 shares 1 of
          its 3 boxes.
        """
        frames = [tracking_frame([0.0], [1], [-0.5, 0.5], [6, 5])]
        frames += [tracking_frame([0.0], [1], [50.0], [6]) for _ in range(2)]
        report = _report([frames])

        self.assertAlmostEqual(report["asspr"], 15 / 19)

    def test_the_boxes_of_an_object_off_its_track_lower_its_alignment(self) -> None:
        """
        Input: objects 2 and 1 at 1 m and 0 m with track 5 between them, 0.5 m from both, then
          two frames with object 2 alone.
        Expected: both objects share as much with the track, but object 2 holds three boxes and
          object 1 one, so the first frame pairs object 1. Its one box matches at the 15
          thresholds up to 0.75, an association recall of 15/19, where a match of object 2 shares
          1 of its 3 boxes.
        """
        frames = [tracking_frame([1.0, 0.0], [2, 1], [0.5], [5])]
        frames += [tracking_frame([1.0], [2], [], []) for _ in range(2)]
        report = _report([frames])

        self.assertAlmostEqual(report["assre"], 15 / 19)

    def test_a_track_shares_more_with_the_object_it_lies_nearer_to(self) -> None:
        """
        Input: objects 1 and 2 at 0 m and 1 m with track 5 at 0.2 m over two frames, within reach
          of both, then at 0.55 m, nearer to object 2.
        Expected: track 5 shares more with object 1 over the stream, so the last frame pairs it
          with object 1 at a similarity of 0.725. Its three matches share every box of their pair
          at the 14 thresholds up to 0.7, and its two matches 2 of 4 at the 4 thresholds up to
          0.9: an association accuracy of 16/19.
        """
        frames = [tracking_frame([0.0, 1.0], [1, 2], [0.2], [5]) for _ in range(2)]
        frames += [tracking_frame([0.0, 1.0], [1, 2], [0.55], [5])]
        report = _report([frames])

        self.assertAlmostEqual(report["assa"], 16 / 19)


class TestHotaCounts(unittest.TestCase):
    """The boxes the HOTA counts hold."""

    def test_every_stream_matches_its_own_objects_and_tracks(self) -> None:
        """
        Input: two streams of two frames with an object of id 1, on track 5 in the first stream
          and on track 6 in the second.
        Expected: a HOTA of 1, the object of one stream is not the object of the other.
        """
        report = _report([_one_object([5, 5]), _one_object([6, 6])])

        self.assertEqual(report["hota"], 1.0)

    def test_the_counts_of_every_stream_add_up(self) -> None:
        """
        Input: a stream with an object on track 5 and a stream with an object and a track 50 m
          from it.
        Expected: one match of four boxes, a detection accuracy of 1/3 and an association
          accuracy of 1, a HOTA of sqrt(1/3).
        """
        streams = [
            [tracking_frame([0.0], [1], [0.0], [5])],
            [tracking_frame([0.0], [1], [50.0], [5])],
        ]
        report = _report(streams)

        self.assertAlmostEqual(report["deta"], 1 / 3)
        self.assertAlmostEqual(report["assa"], 1.0)
        self.assertAlmostEqual(report["hota"], math.sqrt(1 / 3))

    def test_a_stream_without_frames_adds_nothing(self) -> None:
        """
        Input: a stream without a frame next to a stream with an object on track 5.
        Expected: a HOTA of 1, and NaN for the empty stream alone.
        """
        self.assertEqual(_report([[], _one_object([5])])["hota"], 1.0)
        self.assertTrue(math.isnan(_report([[]])["hota"]))

    def test_every_class_matches_and_reports_on_its_own(self) -> None:
        """
        Input: a car on track 5 over two frames, a bus under a track of class car in the first
          frame and of class bus in the second.
        Expected: the cars match 2 of 3 boxes, a HOTA of sqrt(2/3), the buses 1 of 2 with the
          match sharing 1 of the 2 boxes of its object, a HOTA of 1/2. Overall 3 of 5 boxes match
          with a mean association of 5/6, a HOTA of sqrt(1/2).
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

        self.assertAlmostEqual(report["hota_car"], math.sqrt(2 / 3))
        self.assertAlmostEqual(report["hota_bus"], 0.5)
        self.assertAlmostEqual(report["deta"], 0.6)
        self.assertAlmostEqual(report["assa"], 5 / 6)
        self.assertAlmostEqual(report["hota"], math.sqrt(0.5))

    def test_a_class_without_ground_truth_reports_no_value_of_its_own(self) -> None:
        """
        Input: a car on track 5 and a track of class bus without a ground truth box.
        Expected: no bus HOTA, and the bus track as a false positive in the overall precision.
        """
        frame = tracking_frame([0.0], [1], [0.0, 50.0], [5, 6], pred_labels=[0, 1])
        report = _report([[frame]], class_names=("car", "bus"))

        self.assertNotIn("hota_bus", report)
        self.assertAlmostEqual(report["detpr"], 0.5)

    def test_a_class_with_ground_truth_and_no_match_scores_zero(self) -> None:
        """
        Input: a car on track 5 and a bus without a track.
        Expected: a bus HOTA of 0 and a car HOTA of 1.
        """
        frame = tracking_frame([0.0, 50.0], [1, 2], [0.0], [5], gt_labels=[0, 1])
        report = _report([[frame]], class_names=("car", "bus"))

        self.assertEqual(report["hota_bus"], 0.0)
        self.assertEqual(report["hota_car"], 1.0)

    def test_a_track_on_an_ignored_box_counts_neither_way(self) -> None:
        """
        Input: an object on track 5 and track 6 on an ignored box over two frames.
        Expected: track 6 is no false positive, every metric is 1.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0, 30.5], [5, 6], ignored_x=[30.0]) for _ in range(2)
        ]
        report = _report([frames])

        for name in _METRIC_NAMES:
            self.assertEqual(report[name], 1.0)

    def test_a_box_left_out_on_an_ignored_box_lowers_no_association(self) -> None:
        """
        Input: an object on track 5 over two frames, in the first with an ignored box 30 m away
          and in the second on the ignored box, where the object is missed.
        Expected: the box on the ignored box leaves, so the match shares the one box of its
          track: precisions of 1, and a recall of 1/2 for the miss.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [5], ignored_x=[30.0]),
            tracking_frame([0.0], [1], [30.0], [5], ignored_x=[30.0]),
        ]
        report = _report([frames])

        self.assertEqual(report["detpr"], 1.0)
        self.assertEqual(report["asspr"], 1.0)
        self.assertEqual(report["detre"], 0.5)
        self.assertEqual(report["assre"], 0.5)

    def test_a_second_track_on_an_object_is_left_out_on_an_ignored_box(self) -> None:
        """
        Input: an object on track 5 over two frames, in the second with track 6 at 0.5 m from it
          and an ignored box at 1 m.
        Expected: track 6 gets no ground truth box in its frame and claims the ignored box, so
          the detection precision is 1, and 2/3 without the ignored box.
        """
        first = tracking_frame([0.0], [1], [0.0], [5])
        report = _report([[first, tracking_frame([0.0], [1], [0.0, 0.5], [5, 6], ignored_x=[1.0])]])
        report_without = _report([[first, tracking_frame([0.0], [1], [0.0, 0.5], [5, 6])]])

        self.assertAlmostEqual(report["detpr"], 1.0)
        self.assertAlmostEqual(report_without["detpr"], 2 / 3)

    def test_a_left_out_box_keeps_the_match_the_pairing_gives_it(self) -> None:
        """
        Input: an object with track 5 at 1.5 m, then with track 5 at 1.5 m, track 6 on it and an
          ignored box at 0.5 m, then on track 6 over four frames.
        Expected: CLEAR MOT carries track 5 over in the second frame and leaves track 6 out on
          the ignored box, but the pairing of the stream gives track 6 the object there. Every
          metric is as without the ignored box.
        """
        first = [tracking_frame([0.0], [1], [1.5], [5])]
        last = [tracking_frame([0.0], [1], [0.0], [6]) for _ in range(4)]
        second = tracking_frame([0.0], [1], [1.5, 0.0], [5, 6], ignored_x=[0.5])
        second_without = tracking_frame([0.0], [1], [1.5, 0.0], [5, 6])
        report = _report([first + [second] + last])
        report_without = _report([first + [second_without] + last])

        self.assertEqual(report, report_without)

    def test_a_left_out_box_counts_at_the_thresholds_it_matches_alone(self) -> None:
        """
        Input: an object with track 5 at 1.5 m, then with track 5 at 1.5 m, track 6 at 1 m and an
          ignored box at 1.5 m, then on track 6 over four frames.
        Expected: track 6 is left out on the ignored box in the second frame, where the pairing
          of the stream gives it the object at a similarity of 1/2. It is a match up to that
          threshold and no tracked box above it: 6 and 5 matches of 7 tracked boxes over five
          thresholds each, then 4 of 6 over nine, where 4 of 7 counts it as a false positive.
        """
        frames = [
            tracking_frame([0.0], [1], [1.5], [5]),
            tracking_frame([0.0], [1], [1.5, 1.0], [5, 6], ignored_x=[1.5]),
        ]
        frames += [tracking_frame([0.0], [1], [0.0], [6]) for _ in range(4)]
        report = _report([frames])

        self.assertAlmostEqual(report["detpr"], (55 / 7 + 6) / 19)
        self.assertAlmostEqual(report["asspr"], (27.5 / 6 + 14) / 19)

    def test_a_left_out_box_out_of_reach_changes_no_pairing(self) -> None:
        """
        Input: an object with track 6 at 0.5 m on one side and track 5 at 0.5 m on the other,
          then the object on track 7 over two frames with track 6 at 50 m in the first, and with
          track 5 on an ignored box, 1.99 m from the object or 2.01 m.
        Expected: track 5 is left out in both frames and matches at no threshold there, so every
          metric is the same on either side of the match distance. Its boxes still weigh its
          alignment, so the first frame pairs track 6 as without the ignored boxes: that match
          shares 1 of the 2 boxes of track 6 at the 15 thresholds up to 0.75, next to the two
          matches of track 7, an association precision of (12.5 + 4) / 19.
        """

        def frames(ignored_x: float) -> list[TrackingFrame]:
            return [
                tracking_frame([0.0], [1], [-0.5, 0.5], [6, 5]),
                tracking_frame(
                    [0.0], [1], [0.0, 50.0, ignored_x], [7, 6, 5], ignored_x=[ignored_x]
                ),
                tracking_frame([0.0], [1], [0.0, ignored_x], [7, 5], ignored_x=[ignored_x]),
            ]

        report = _report([frames(1.99)])

        self.assertEqual(report, _report([frames(2.01)]))
        self.assertAlmostEqual(report["asspr"], (12.5 + 4) / 19)

    def test_a_left_out_box_that_gets_the_object_holds_it_at_every_threshold(self) -> None:
        """
        Input: an object on track 5, then with track 5 at 0.2 m, track 6 at 1.4 m and an ignored
          box at 1.5 m, then on track 6 over six frames.
        Expected: the second frame pairs the left out track 6 with the object at a similarity of
          0.3. All 8 ground truth boxes match up to that threshold, with the box of track 5 as a
          false positive, 8 of 9. Above it the object of the second frame is a miss and the box
          of track 6 no tracked box, 7 of 9 over the other 13 thresholds, as without the ignored
          box.
        """
        frames = [
            tracking_frame([0.0], [1], [0.0], [5]),
            tracking_frame([0.0], [1], [0.2, 1.4], [5, 6], ignored_x=[1.5]),
        ]
        frames += [tracking_frame([0.0], [1], [0.0], [6]) for _ in range(6)]
        report = _report([frames])

        self.assertAlmostEqual(report["deta"], 139 / 171)

    def test_a_box_below_the_score_threshold_leaves(self) -> None:
        """
        Input: an object on track 5 and a track scored 0.4 without an object.
        Expected: the weak track is no false positive.
        """
        frame = tracking_frame([0.0], [1], [0.0, 50.0], [5, 6], pred_scores=[0.9, 0.4])
        report = _report([[frame]])

        self.assertEqual(report["detpr"], 1.0)

    def test_tracks_without_ground_truth_score_zero_and_no_recall(self) -> None:
        """
        Input: one frame with a track and no ground truth box.
        Expected: a HOTA, a detection precision and an association accuracy of 0, an undefined
          detection recall.
        """
        report = _report([[tracking_frame([], [], [0.0], [5])]])

        self.assertEqual(report["hota"], 0.0)
        self.assertEqual(report["detpr"], 0.0)
        self.assertEqual(report["assa"], 0.0)
        self.assertTrue(math.isnan(report["detre"]))

    def test_ground_truth_without_a_track_scores_zero_and_no_precision(self) -> None:
        """
        Input: one frame with a ground truth box and no track.
        Expected: a HOTA and a detection recall of 0, an undefined detection precision.
        """
        report = _report([[tracking_frame([0.0], [1], [], [])]])

        self.assertEqual(report["hota"], 0.0)
        self.assertEqual(report["detre"], 0.0)
        self.assertTrue(math.isnan(report["detpr"]))

    def test_frames_without_boxes_are_undefined(self) -> None:
        """
        Input: one frame without a ground truth or a tracked box.
        Expected: every metric is NaN.
        """
        report = _report([[tracking_frame([], [], [], [])]])

        for name in _METRIC_NAMES:
            self.assertTrue(math.isnan(report[name]))


if __name__ == "__main__":
    unittest.main()
