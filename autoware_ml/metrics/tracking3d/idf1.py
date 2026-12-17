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
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.structures import IdentityCounts, TrackingState
from autoware_ml.metrics.tracking3d.tracking_matcher import ClearMotMatch, ClearMotStreamMatcher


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
            stream_matcher = ClearMotStreamMatcher(state.match_distance)
            # A class takes part in the frames that hold a box of it, the others add no count
            class_matches: dict[int, list[ClearMotMatch]] = defaultdict(list)
            for frame in stream:
                matches = stream_matcher.match(frame.filter(state.score_threshold))
                for label, match in matches.items():
                    class_matches[label].append(match)
            for label, label_matches in class_matches.items():
                counts[label] += self._identity_counts(label_matches)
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
    def _identity_counts(matches: list[ClearMotMatch]) -> IdentityCounts:
        """Pair the objects and the tracks of one class in one stream and count the matches.

        An object and a track overlap in every frame that holds a box of both within reach. The
        pairing gives every object at most one track and every track at most one object, with the
        largest total overlap. A tracked box outside the overlap of its pair is a false positive,
        unless the CLEAR MOT match of its frame leaves it out as ``Mota`` does.

        Args:
            matches: CLEAR MOT match of the class in every frame of the stream that holds a box
                of it, in time order.

        Returns:
            Identity counts of the class in the stream.
        """
        matchers = [match.matcher for match in matches]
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
        for match, position in zip(matches, positions, strict=True):
            identity_matches = paired[position] & match.matcher.reachable
            unmatched = np.flatnonzero(~identity_matches.any(axis=0))
            num_matches = int(identity_matches.sum())
            counts.idtp += num_matches
            counts.idfn += int(match.matcher.gt_ids.shape[0]) - num_matches
            counts.idfp += int(np.setdiff1d(unmatched, match.left_out).size)
        return counts
