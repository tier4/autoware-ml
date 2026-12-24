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

"""CLEAR MOT counts of the tracking metric suite."""

from __future__ import annotations

import math
import unittest

import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.base import EvalStage, Metric, MetricRange
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.tracking3d.hota import Hota
from autoware_ml.metrics.tracking3d.idf1 import Idf1
from autoware_ml.metrics.tracking3d.mota import Mota
from autoware_ml.metrics.tracking3d.suite import TrackingMetricSuite
from autoware_ml.metrics.eval_output import (
    Detection3DEvalFrame,
    Detection3DEvalOutput,
    EvalOutput,
    MetricRequirements,
)


_CARS_UP_TO_50M = Detection3DClassTable.from_catalog(
    {"car": {"group": "grouped_vehicle", "max_distance": 50.0, "motion_model": "wheeled"}},
    ("car",),
)


def _frame(
    gt_x: list[float],
    gt_ids: list[int],
    pred_x: list[float],
    pred_ids: list[int],
    pred_scores: list[float] | None = None,
    gt_points: list[int] | None = None,
    gt_labels: list[int] | None = None,
    pred_labels: list[int] | None = None,
) -> dict:
    """One frame of boxes on the x axis, class 0, 5 lidar points and a 0.9 score by default."""

    def boxes(xs: list[float]) -> torch.Tensor:
        out = torch.zeros((len(xs), 9))
        out[:, 0] = torch.tensor(xs)
        out[:, 3:6] = 1.0
        return out

    return {
        "prediction": {
            "bboxes_3d": boxes(pred_x),
            "scores_3d": torch.tensor(pred_scores or [0.9] * len(pred_x)),
            "labels_3d": torch.tensor(pred_labels or [0] * len(pred_x), dtype=torch.long),
            "instance_ids": torch.tensor(pred_ids, dtype=torch.long),
        },
        "gt_boxes": boxes(gt_x),
        "gt_labels": torch.tensor(gt_labels or [0] * len(gt_x), dtype=torch.long),
        "gt_instance_ids": torch.tensor(gt_ids, dtype=torch.long),
        "gt_num_points": torch.tensor(gt_points or [5] * len(gt_x), dtype=torch.long),
    }


def _suite(
    sweep_score_thresholds: tuple[float, ...] = (),
    class_table: Detection3DClassTable | None = None,
    class_names: tuple[str, ...] = ("car",),
    components: list[Metric] | None = None,
) -> TrackingMetricSuite:
    """Tracking suite counting the tracked boxes from 0.5 and the objects from one point on.

    It holds ``Mota`` alone unless ``components`` is given.
    """
    return TrackingMetricSuite(
        components=components or [Mota()],
        class_names=class_names,
        score_threshold=0.5,
        sweep_score_thresholds=sweep_score_thresholds,
        min_observed_points=1,
        class_table=class_table,
    )


def _update(suite: TrackingMetricSuite, frames: list[dict]) -> None:
    """Feed one batch, the frame of every lane in lane order."""
    suite.update(
        EvalOutput(
            detection3d=Detection3DEvalOutput(
                frames=[
                    Detection3DEvalFrame(
                        predictions=Detection3DSamplePredictions(**frame["prediction"]),
                        gt_boxes=frame["gt_boxes"],
                        gt_labels=frame["gt_labels"],
                        gt_instance_ids=frame["gt_instance_ids"],
                        gt_num_points=frame["gt_num_points"],
                        is_padding=frame.get("is_padding", False),
                        key_frame=frame.get("key_frame", True),
                        frame_meta=FrameMetaSample(
                            ego2global=torch.eye(4),
                            scene_token=frame.get("scene", "scene"),
                            timestamp=frame["time"],
                            key_frame=frame.get("key_frame", True),
                        ),
                    )
                    for frame in frames
                ]
            )
        )
    )


def _report_lanes(lanes: list[list[dict]], **suite_kwargs) -> dict[str, float]:
    """Stream the frames of every lane in time order, one batch per step, and report.

    Args:
        lanes: Frames of every lane in time order, every lane as long as the others. A frame
            is timed by its step unless it sets ``time``.
        **suite_kwargs: Forwarded to :func:`_suite`.

    Returns:
        Every reported metric by name.
    """
    suite = _suite(**suite_kwargs)
    for step in range(len(lanes[0])):
        _update(suite, [{"time": float(step)} | lane[step] for lane in lanes])
    report = suite.result(EvalStage.VAL)
    return {str(key): report.metric_value(key) for key in report.metric_names()}


def _report(frames: list[dict], **suite_kwargs) -> dict[str, float]:
    """Stream the frames of one lane in time order and report, see :func:`_report_lanes`."""
    return _report_lanes([frames], **suite_kwargs)


class TestStreams(unittest.TestCase):
    """What the suite treats as one stream."""

    def test_scenes_on_two_lanes_sharing_an_instance_id_never_switch_into_each_other(
        self,
    ) -> None:
        """
        Input: scene a on lane 0 and scene b on lane 1, both objects with instance id 1, one
          followed by track 5 and the other by track 6.
        Expected: every stream is matched on its own, so no ID switch and full recall.
        """
        report = _report_lanes(
            [
                [{**_frame([0.3], [1], [0.3], [5]), "scene": "a"}] * 2,
                [{**_frame([0.3], [1], [0.3], [6]), "scene": "b"}] * 2,
            ]
        )

        self.assertEqual(report["id_switches"], 0.0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["mota"], 1.0)

    def test_a_scene_split_between_two_lanes_is_two_streams(self) -> None:
        """
        Input: the first two frames of scene a on lane 0 with track 5 and its last two on lane 1,
          where the model starts over with track 6.
        Expected: the two halves are two streams, the new track id is no ID switch.
        """
        report = _report_lanes(
            [
                [{**_frame([0.3], [1], [0.3], [5]), "time": time} for time in (0.0, 1.0)],
                [{**_frame([0.3], [1], [0.3], [6]), "time": time} for time in (2.0, 3.0)],
            ]
        )

        self.assertEqual(report["id_switches"], 0.0)
        self.assertEqual(report["num_gt"], 4.0)
        self.assertEqual(report["mota"], 1.0)

    def test_frames_between_key_frames_and_padding_leave_the_counts_unchanged(self) -> None:
        """
        Input: a stream of two key frames followed by track 5, with a frame between key frames
          and a padding frame in between whose track 9 on the object would be an ID switch if
          they were scored.
        Expected: the unscored frames are skipped, the pair of the first key frame carries over
          to the second, and the counts equal those of the stream without them.
        """
        key_frames = [_frame([0.3], [1], [0.3], [5]), _frame([0.0], [1], [0.0], [5])]
        non_key = {**_frame([0.2], [1], [0.2], [9]), "key_frame": False}
        padding = {**_frame([0.1], [1], [0.1], [9]), "is_padding": True}
        report = _report([key_frames[0], non_key, padding, key_frames[1]])

        self.assertEqual(report, _report(key_frames))
        self.assertEqual(report["id_switches"], 0.0)
        self.assertEqual(report["num_gt"], 2.0)

    def test_two_frames_of_one_time_in_a_stream_are_refused(self) -> None:
        """
        Input: one lane serving two frames of its scene at the same timestamp.
        Expected: ValueError, the order of the two frames would be arbitrary.
        """
        frame = {**_frame([0.3], [1], [0.3], [5]), "time": 1.0}

        with self.assertRaisesRegex(ValueError, "two frames of one timestamp"):
            _report([frame, frame])

    def test_a_fresh_epoch_forgets_what_the_streams_observed(self) -> None:
        """
        Input: an object observed with points, a reset, then the object without points.
        Expected: after the reset the object is unobserved again and counts as no ground truth.
        """
        suite = _suite()
        _update(suite, [{**_frame([0.3], [1], [0.3], [5]), "time": 0.0}])
        suite.reset()
        _update(suite, [{**_frame([0.3], [1], [0.3], [5], gt_points=[0]), "time": 1.0}])

        report = suite.result(EvalStage.VAL)

        self.assertEqual(
            [report.metric_value(key) for key in report.metric_names() if str(key) == "num_gt"],
            [0.0],
        )


class TestClearMotCounts(unittest.TestCase):
    """The CLEAR MOT events of the matched tracks."""

    def test_a_track_switch_counts_once_and_lowers_mota(self) -> None:
        """
        Input: one object followed by track 5 over two frames, then by track 6 over two.
        Expected: one ID switch over four ground truth boxes, no fragmentation.
        """
        frames = [
            _frame([0.0], [1], [0.0], [5]),
            _frame([0.1], [1], [0.1], [5]),
            _frame([0.2], [1], [0.2], [6]),
            _frame([0.3], [1], [0.3], [6]),
        ]
        report = _report(frames)

        self.assertEqual(report["id_switches"], 1.0)
        self.assertEqual(report["mota"], 0.75)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["fragmentations"], 0.0)

    def test_a_missed_frame_counts_a_fragmentation_and_a_miss(self) -> None:
        """
        Input: one object followed by track 5, whose box is far off in the middle frame.
        Expected: one fragmentation, one miss and one false positive over three boxes.
        """
        frames = [
            _frame([0.3], [1], [0.3], [5]),
            _frame([0.2], [1], [9.0], [5]),
            _frame([0.1], [1], [0.1], [5]),
        ]
        report = _report(frames)

        self.assertEqual(report["id_switches"], 0.0)
        self.assertEqual(report["fragmentations"], 1.0)
        self.assertAlmostEqual(report["mota"], 1.0 - 2.0 / 3.0, delta=1e-6)

    def test_an_object_missed_in_its_first_frame_is_no_fragmentation(self) -> None:
        """
        Input: one object whose track is far off in its first frame and on it in the next two.
        Expected: no fragmentation, the object was never matched before, one miss and one false
          positive over three boxes.
        """
        frames = [
            _frame([0.3], [1], [9.0], [5]),
            _frame([0.2], [1], [0.2], [5]),
            _frame([0.1], [1], [0.1], [5]),
        ]
        report = _report(frames)

        self.assertEqual(report["fragmentations"], 0.0)
        self.assertEqual(report["id_switches"], 0.0)
        self.assertAlmostEqual(report["mota"], 1.0 - 2.0 / 3.0, delta=1e-6)

    def test_a_track_continues_only_the_pair_of_the_previous_frame(self) -> None:
        """
        Input: object A matched to track T, then A gone while B takes T, then both back within
          reach of T.
        Expected: T continues with B alone, A is a miss instead of a second pair of T.
        """
        frames = [
            _frame([0.0], [1], [0.0], [7]),
            _frame([1.0], [2], [1.0], [7]),
            _frame([0.5, 1.5], [1, 2], [1.0], [7]),
        ]
        report = _report(frames)

        self.assertEqual(report["num_gt"], 4.0)
        self.assertEqual(report["recall"], 0.75)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["mota"], 0.75)
        self.assertEqual(report["id_switches"], 0.0)

    def test_a_pair_lost_in_the_previous_frame_does_not_carry_over(self) -> None:
        """
        Input: object A matched to track T, then out of reach while B takes T, then both within
          reach of T.
        Expected: T stays with B, A is missed twice over five boxes.
        """
        frames = [
            _frame([0.0], [1], [0.0], [7]),
            _frame([0.0, 3.0], [1, 2], [2.6], [7]),
            _frame([0.8, 2.2], [1, 2], [1.5], [7]),
        ]
        report = _report(frames)

        self.assertEqual(report["num_gt"], 5.0)
        self.assertEqual(report["recall"], 0.6)
        self.assertEqual(report["precision"], 1.0)
        self.assertAlmostEqual(report["mota"], 0.6, delta=1e-9)

    def test_every_class_reports_its_own_counts(self) -> None:
        """
        Input: a car followed by track 5 and a pedestrian followed by track 6, then by track 7,
          over two frames.
        Expected: the car is clean, the pedestrian has one ID switch, the totals hold both.
        """
        frames = [
            _frame([0.0, 10.0], [1, 2], [0.0, 10.0], [5, 6], gt_labels=[0, 1], pred_labels=[0, 1]),
            _frame([0.1, 10.1], [1, 2], [0.1, 10.1], [5, 7], gt_labels=[0, 1], pred_labels=[0, 1]),
        ]
        report = _report(frames, class_names=("car", "pedestrian"))

        self.assertEqual(report["mota_car"], 1.0)
        self.assertEqual(report["id_switches_car"], 0.0)
        self.assertEqual(report["mota_pedestrian"], 0.5)
        self.assertEqual(report["id_switches_pedestrian"], 1.0)
        self.assertEqual(report["id_switches"], 1.0)
        self.assertEqual(report["id_switches_per_gt_track"], 0.5)
        self.assertEqual(report["num_gt"], 4.0)


class TestIdf1InTheSuite(unittest.TestCase):
    """The identity metrics next to the CLEAR MOT metrics of one suite."""

    def test_the_suite_reports_idf1_next_to_mota(self) -> None:
        """
        Input: one object on track 5 over two frames and on track 6 over two, in a suite of
          ``Mota`` and ``Idf1``.
        Expected: a MOTA of 3/4 for the one ID switch and an IDF1 of 1/2 for the two frames off
          the track the object keeps.
        """
        frames = [
            _frame([0.0], [1], [0.0], [5]),
            _frame([0.1], [1], [0.1], [5]),
            _frame([0.2], [1], [0.2], [6]),
            _frame([0.3], [1], [0.3], [6]),
        ]
        report = _report(frames, components=[Mota(), Idf1()])

        self.assertEqual(report["mota"], 0.75)
        self.assertEqual(report["idf1"], 0.5)
        self.assertEqual(report["idf1_car"], 0.5)


class TestHotaInTheSuite(unittest.TestCase):
    """HOTA next to the CLEAR MOT metrics of one suite."""

    def test_the_suite_reports_hota_next_to_mota(self) -> None:
        """
        Input: one object on track 5 over two frames and on track 6 over two, in a suite of
          ``Mota`` and ``Hota``.
        Expected: a MOTA of 3/4 for the one ID switch and a HOTA of sqrt(1/2), every box matched
          and every match sharing half the boxes of its object.
        """
        frames = [
            _frame([0.0], [1], [0.0], [5]),
            _frame([0.1], [1], [0.1], [5]),
            _frame([0.2], [1], [0.2], [6]),
            _frame([0.3], [1], [0.3], [6]),
        ]
        report = _report(frames, components=[Mota(), Hota()])

        self.assertEqual(report["mota"], 0.75)
        self.assertAlmostEqual(report["hota"], math.sqrt(0.5), delta=1e-6)
        self.assertAlmostEqual(report["hota_car"], math.sqrt(0.5), delta=1e-6)

    def test_a_box_on_a_threshold_reaches_it_off_the_origin(self) -> None:
        """
        Input: one object at 100 m followed by track 5 at 101.8 m, a similarity of 0.1 that the
          float32 boxes of the suite round by more than 1e-6, and at 100.1 m.
        Expected: the box matches at the two thresholds 0.05 and 0.1, a HOTA of 2/19, and at all
          19 with the track 0.1 m from the object.
        """
        on_low = _report([_frame([100.0], [1], [101.8], [5])], components=[Hota()])
        on_high = _report([_frame([100.0], [1], [100.1], [5])], components=[Hota()])

        self.assertAlmostEqual(on_low["hota"], 2 / 19, delta=1e-6)
        self.assertAlmostEqual(on_high["hota"], 1.0, delta=1e-6)


class TestMotp(unittest.TestCase):
    """The mean BEV center distance of the matches."""

    def test_motp_is_the_mean_distance_of_the_matches_alone(self) -> None:
        """
        Input: one object followed by track 5 at 0.5 m, then at 1.0 m, then far off at 9 m.
        Expected: the two matches average 0.75 m, the miss and the false positive of the last
          frame add no distance.
        """
        frames = [
            _frame([0.0], [1], [0.5], [5]),
            _frame([0.0], [1], [1.0], [5]),
            _frame([0.0], [1], [9.0], [5]),
        ]
        report = _report(frames)

        self.assertAlmostEqual(report["motp"], 0.75, delta=1e-6)
        self.assertAlmostEqual(report["recall"], 2.0 / 3.0, delta=1e-6)

    def test_motp_weighs_every_class_by_its_matches(self) -> None:
        """
        Input: a car tracked at 0.2 m over two frames and a pedestrian tracked at 0.8 m in the
          first frame and missed in the second.
        Expected: every class reports its own mean, the total is the mean over the three matches
          instead of the mean of the two classes.
        """
        frames = [
            _frame([0.0, 10.0], [1, 2], [0.2, 10.8], [5, 6], gt_labels=[0, 1], pred_labels=[0, 1]),
            _frame([0.0, 10.0], [1, 2], [0.2], [5], gt_labels=[0, 1], pred_labels=[0]),
        ]
        report = _report(frames, class_names=("car", "pedestrian"))

        self.assertAlmostEqual(report["motp_car"], 0.2, delta=1e-6)
        self.assertAlmostEqual(report["motp_pedestrian"], 0.8, delta=1e-6)
        self.assertAlmostEqual(report["motp"], 0.4, delta=1e-6)

    def test_motp_takes_the_distance_of_the_matched_track_not_the_nearest(self) -> None:
        """
        Input: one object matched to track 5 at 0.0 m, then track 5 at 1.5 m while a new track 6
          sits at 0.1 m.
        Expected: track 5 keeps the object without an ID switch, the two matches average 0.75 m,
          the nearer track 6 adds no distance.
        """
        frames = [
            _frame([0.0], [1], [0.0], [5]),
            _frame([0.0], [1], [1.5, 0.1], [5, 6]),
        ]
        report = _report(frames)

        self.assertAlmostEqual(report["motp"], 0.75, delta=1e-6)
        self.assertEqual(report["id_switches"], 0.0)

    def test_motp_without_a_match_is_undefined(self) -> None:
        """
        Input: one object whose only track is far off.
        Expected: MOTP is NaN overall and for the class, there is no match to average.
        """
        report = _report([_frame([0.0], [1], [9.0], [5])])

        self.assertTrue(math.isnan(report["motp"]))
        self.assertTrue(math.isnan(report["motp_car"]))


class TestScoreThresholds(unittest.TestCase):
    """The score from which a tracked box counts."""

    def test_the_sweep_finds_the_threshold_that_drops_weak_false_positives(self) -> None:
        """
        Input: an object with a strong track and a weak far track scored 0.6, sweep 0.3 and 0.7.
        Expected: the far track counts at the threshold 0.5 and vanishes from 0.7 on.
        """
        frames = [
            _frame([0.2], [1], [0.2, 9.0], [5, 7], [0.9, 0.6]),
            _frame([0.1], [1], [0.1, 9.0], [5, 7], [0.9, 0.6]),
        ]
        report = _report(frames, sweep_score_thresholds=(0.3, 0.7))

        self.assertEqual(report["mota"], 0.0)
        self.assertEqual(report["mota_best"], 1.0)
        self.assertEqual(report["mota_best_score_threshold"], 0.7)

    def test_the_sweep_reaches_below_the_score_threshold(self) -> None:
        """
        Input: an object followed by a track scored 0.4, below the threshold 0.5, sweep 0.3.
        Expected: the track counts only in the sweep, which finds the clean MOTA at 0.3.
        """
        frames = [_frame([0.2], [1], [0.2], [5], [0.4]), _frame([0.1], [1], [0.1], [5], [0.4])]
        report = _report(frames, sweep_score_thresholds=(0.3,))

        self.assertEqual(report["mota"], 0.0)
        self.assertEqual(report["mota_best"], 1.0)
        self.assertEqual(report["mota_best_score_threshold"], 0.3)

    def test_tracking_without_observed_ground_truth_is_undefined(self) -> None:
        """
        Input: one frame with a tracked box and no ground truth box.
        Expected: MOTA and recall have no ground truth to divide by, the false positive stays
          counted, and the sweep names no threshold.
        """
        report = _report([_frame([], [], [10.0], [5])], sweep_score_thresholds=(0.3,))

        self.assertTrue(math.isnan(report["mota"]))
        self.assertTrue(math.isnan(report["recall"]))
        self.assertTrue(math.isnan(report["mota_best"]))
        self.assertTrue(math.isnan(report["mota_best_score_threshold"]))
        self.assertEqual(report["precision"], 0.0)


class TestIgnoredBoxes(unittest.TestCase):
    """The boxes and the tracks the suite leaves out."""

    def test_a_track_on_an_unobserved_box_counts_neither_way(self) -> None:
        """
        Input: an observed object at 10 m and one at 30 m without points, both tracked.
        Expected: the track on the unobserved object claims it and counts neither as a match
          nor as a false positive.
        """
        frame = _frame([10.0, 30.0], [1, 2], [10.5, 30.5], [5, 6], [0.8, 0.9], gt_points=[5, 0])
        report = _report([frame])

        self.assertEqual(report["num_gt"], 1.0)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["mota"], 1.0)

    def test_a_carried_over_track_keeps_its_object_next_to_an_ignored_box(self) -> None:
        """
        Input: an object followed by track 5, then the object at 1.5 m next to an unobserved
          object at 1.2 m, with track 5 on the unobserved one.
        Expected: the pair carries over before any claim of an ignored box, the track stays a
          match of its object.
        """
        frames = [
            _frame([0.0], [1], [0.0], [5]),
            _frame([1.5, 1.2], [1, 2], [1.2], [5], gt_points=[5, 0]),
        ]
        report = _report(frames)

        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["mota"], 1.0)

    def test_a_far_box_is_ignored_with_the_track_on_it(self) -> None:
        """
        Input: a car at 10 m and a car at 50.8 m, cars evaluated up to 50 m, tracked at 10.5 m
          and at 49.5 m.
        Expected: the far car is ignored, the track at 49.5 m claims it and counts neither way.
        """
        frame = _frame([10.0, 50.8], [1, 2], [10.5, 49.5], [5, 6], [0.8, 0.9])
        report = _report([frame], class_table=_CARS_UP_TO_50M)

        self.assertEqual(report["num_gt"], 1.0)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["mota"], 1.0)

    def test_a_far_tracked_box_without_ground_truth_leaves(self) -> None:
        """
        Input: a car at 10 m with its track and a track at 140 m with no box, cars up to 50 m.
        Expected: the far track leaves the evaluation, the class distance bounds the predictions.
        """
        frame = _frame([10.0], [1], [10.5, 140.0], [5, 6])
        report = _report([frame], class_table=_CARS_UP_TO_50M)

        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["mota"], 1.0)

    def test_untracked_boxes_leave_the_evaluation(self) -> None:
        """
        Input: an object and two boxes on it with the negative track id of an untracked query.
        Expected: the boxes leave, the object is a miss and nothing counts as a false positive.
        """
        frame = _frame([0.0], [1], [0.0, 0.1], [-1, -1])
        report = _report([frame])

        self.assertEqual(report["recall"], 0.0)
        self.assertEqual(report["mota"], 0.0)
        self.assertTrue(math.isnan(report["precision"]))


class TestRefusals(unittest.TestCase):
    """The inputs and settings the suite refuses."""

    def test_a_track_with_two_boxes_in_a_frame_is_refused(self) -> None:
        """
        Input: one track on two boxes in a frame, which a decoding of one box per query never gives.
        Expected: the suite refuses the frame.
        """
        frame = _frame([10.0], [1], [10.5, 10.6], [5, 5], [0.9, 0.6])

        with self.assertRaisesRegex(ValueError, "more than one box"):
            _report([frame])

    def test_frames_without_the_tracking_fields_are_refused(self) -> None:
        """
        Input: an eval output without detection frames, a frame without track ids on its
          predictions and a frame without the identities of its boxes.
        Expected: ValueError naming the missing part each time.
        """
        with self.assertRaisesRegex(ValueError, "needs the detection3d frames"):
            _suite().update(EvalOutput())

        untracked = _frame([10.0], [1], [10.0], [5])
        untracked["prediction"]["instance_ids"] = None
        without_identities = {**_frame([10.0], [1], [10.0], [5]), "gt_instance_ids": None}
        for frame, message in (
            (untracked, "track id of every predicted box"),
            (without_identities, "lacks its object identities"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _report([frame])

    def test_labels_outside_the_classes_are_refused(self) -> None:
        """
        Input: a ground truth box, then a tracked box, of the class after the last class.
        Expected: ValueError naming the labels, no box is left out of the counts silently.
        """
        gt_outside = _frame([10.0], [1], [10.0], [5], gt_labels=[1])
        tracked_outside = _frame([10.0], [1], [10.0], [5], pred_labels=[1])
        for frame, name in ((gt_outside, "ground truth"), (tracked_outside, "tracked")):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"{name} labels outside the 1 classes"):
                    _report([frame])

    def test_a_component_with_a_filter_is_refused(self) -> None:
        """
        Input: a tracking summary configured with a corridor filter.
        Expected: ValueError, the suite reports no filtered slice and would label the whole scene.
        """
        with self.assertRaisesRegex(ValueError, "reports no filtered slices"):
            TrackingMetricSuite(
                components=[Mota(filter=CorridorFilter())],
                class_names=("car",),
                score_threshold=0.5,
                min_observed_points=1,
            )

    def test_range_windows_are_refused(self) -> None:
        """
        Input: a tracking suite configured with a range window.
        Expected: ValueError, a stream is matched whole and the window would label all of it.
        """
        with self.assertRaisesRegex(ValueError, "reports no range windows"):
            TrackingMetricSuite(
                components=[Mota()],
                class_names=("car",),
                score_threshold=0.5,
                min_observed_points=1,
                ranges=(MetricRange("0-50m", 0.0, 50.0),),
            )

    def test_the_suite_asks_for_the_identities_points_and_scenes(self) -> None:
        """
        Input: a tracking suite.
        Expected: it requires the detection frames with their identities, point counts and
          frame metadata.
        """
        self.assertEqual(
            _suite().requirements(),
            MetricRequirements(
                detection3d=True, frame_meta=True, gt_num_points=True, gt_instance_ids=True
            ),
        )


if __name__ == "__main__":
    unittest.main()
