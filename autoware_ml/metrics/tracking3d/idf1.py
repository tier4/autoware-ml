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

"""Identity F1, precision and recall of a temporal 3D detector (ID measures)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from jaxtyping import Int64
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.structures import IdentityCounts, TrackingState
from autoware_ml.metrics.tracking3d.tracking_matcher import TrackingMatcher


class Idf1(Metric[TrackingState]):
    """IDF1, ID precision and ID recall overall, IDF1 per class.

    Every stream pairs its objects with its tracks one to one over all its frames, where CLEAR
    MOT pairs the boxes frame by frame. A track that follows one object from its first frame to
    its last scores 1, and every frame an object spends on another track than its own costs a
    miss and a false positive. A tracked box ``Mota`` counts as neither a match nor a false
    positive is no false positive here either. A metric is NaN where the count it divides by is
    zero.

    Example:
        One object over eight frames, with the track id on it in every frame and ``-`` for a
        miss. MOTA counts an ID switch once, IDF1 counts every frame off the track the object
        keeps::

            frame    1  2  3  4  5  6  7  8
            track    5  6  6  6  6  6  6  6      mota 0.875   idf1 0.875
            track    5  5  5  5  6  6  6  6      mota 0.875   idf1 0.500
            track    5  6  5  6  5  6  5  6      mota 0.125   idf1 0.500
            track    5  5  5  -  -  5  5  5      mota 0.750   idf1 0.857
            track    5  5  5  -  -  6  6  6      mota 0.625   idf1 0.429

        In the last row the object pairs with track 5, three shared frames as with track 6. Its
        3 boxes on track 5 match (IDTP), its 5 other boxes are misses (IDFN) and the 3 boxes of
        track 6 false positives (IDFP), so IDF1 is 2 * 3 / (2 * 3 + 3 + 5) = 0.429.
    """

    def evaluate(self, state: TrackingState, stage: EvalStage) -> MetricReport:
        """Pair the objects and the tracks of every stream and count the identity matches.

        Args:
            state: Frames of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The identity report.
        """
        counts: dict[int, IdentityCounts] = defaultdict(IdentityCounts)
        for stream in state.streams:
            frames = [frame.filter(state.score_threshold) for frame in stream]
            if not frames:
                continue
            labels = np.unique(
                np.concatenate(
                    [
                        frame_labels
                        for frame in frames
                        for frame_labels in (frame.gt_labels, frame.pred_labels)
                    ]
                )
            ).tolist()
            matchers = [
                {label: TrackingMatcher(frame, label, state.match_distance) for label in labels}
                for frame in frames
            ]
            left_out = self._left_out_boxes(matchers)
            for label in labels:
                counts[label] += self._identity_counts(
                    [frame_matchers[label] for frame_matchers in matchers],
                    [frame_left_out[label] for frame_left_out in left_out],
                )
        report = MetricReport()
        for label, label_counts in counts.items():
            if label_counts.num_gt > 0:
                report.record(f"idf1_{state.class_names[label]}", label_counts.idf1)
        totals = IdentityCounts.total(counts.values())
        report.record("idf1", totals.idf1)
        report.record("idp", totals.idp)
        report.record("idr", totals.idr)
        return report

    @staticmethod
    def _left_out_boxes(
        matchers: list[dict[int, TrackingMatcher]],
    ) -> list[dict[int, Int64[np.ndarray, " num_left_out"]]]:
        """Find the tracked boxes that ``Mota`` counts as neither a match nor a false positive.

        The CLEAR MOT match runs over the frames as in ``Mota``, the pair of an object in the
        previous frame carrying over. A tracked box it leaves without a ground truth box and that
        claims an ignored box of its class is left out.

        Args:
            matchers: Matcher of every class in every frame of the stream, in time order.

        Returns:
            Per frame and class, the indices of the left out boxes among the tracked boxes of the
            class.
        """
        left_out: list[dict[int, Int64[np.ndarray, " num_left_out"]]] = []
        previous_tracks: dict[int, int] = {}
        for frame_matchers in matchers:
            tracks: dict[int, int] = {}
            frame_left_out: dict[int, Int64[np.ndarray, " num_left_out"]] = {}
            for label, matcher in frame_matchers.items():
                pairs = matcher.clear_mot_match(previous_tracks)
                for gt_index, pred_index in pairs.items():
                    tracks[int(matcher.gt_ids[gt_index])] = int(matcher.pred_ids[pred_index])
                unpaired = np.setdiff1d(
                    np.arange(matcher.pred_ids.shape[0]),
                    np.fromiter(pairs.values(), dtype=np.int64, count=len(pairs)),
                )
                frame_left_out[label] = unpaired[matcher.claims_ignored(unpaired)]
            left_out.append(frame_left_out)
            previous_tracks = tracks
        return left_out

    @staticmethod
    def _identity_counts(
        matchers: list[TrackingMatcher],
        left_out: list[Int64[np.ndarray, " num_left_out"]],
    ) -> IdentityCounts:
        """Pair the objects and the tracks of one class in one stream and count the matches.

        An object and a track overlap in every frame that holds a box of both within reach. The
        pairing gives every object at most one track and every track at most one object, with the
        largest total overlap. A tracked box outside the overlap of its pair is a false positive,
        unless it is left out.

        Args:
            matchers: Matcher of the class in every frame of the stream, in time order.
            left_out: Per frame, the indices of the tracked boxes of the class that
                :meth:`_left_out_boxes` leaves out.

        Returns:
            Identity counts of the class in the stream.
        """
        gt_ids = np.unique(np.concatenate([matcher.gt_ids for matcher in matchers]))
        pred_ids = np.unique(np.concatenate([matcher.pred_ids for matcher in matchers]))
        # Position of the boxes of every frame among the objects and the tracks of the stream
        positions = [
            np.ix_(
                np.searchsorted(gt_ids, matcher.gt_ids),
                np.searchsorted(pred_ids, matcher.pred_ids),
            )
            for matcher in matchers
        ]
        overlap = np.zeros((gt_ids.shape[0], pred_ids.shape[0]), dtype=np.int64)
        for matcher, position in zip(matchers, positions, strict=True):
            overlap[position] += matcher.reachable
        # The ground truth boxes are fixed, so the largest overlap is the fewest misses. The left
        # out boxes do not weigh in.
        paired = np.zeros(overlap.shape, dtype=bool)
        paired[linear_sum_assignment(overlap, maximize=True)] = True

        counts = IdentityCounts()
        for matcher, position, frame_left_out in zip(matchers, positions, left_out, strict=True):
            matches = paired[position] & matcher.reachable
            unmatched = np.flatnonzero(~matches.any(axis=0))
            num_matches = int(matches.sum())
            counts.idtp += num_matches
            counts.idfn += int(matcher.gt_ids.shape[0]) - num_matches
            counts.idfp += int(np.setdiff1d(unmatched, frame_left_out).size)
        return counts
