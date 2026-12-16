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
from autoware_ml.metrics.tracking3d.structures import IdentityCounts, TrackingFrame, TrackingState
from autoware_ml.metrics.tracking3d.tracking_matcher import TrackingMatcher


class Idf1(Metric[TrackingState]):
    """IDF1, ID precision and ID recall overall, IDF1 per class.

    Every stream pairs its objects with its tracks one to one over all its frames, where CLEAR
    MOT pairs the boxes frame by frame. A track that follows one object from its first frame to
    its last scores 1, and every frame an object spends on another track than its own costs a
    miss and a false positive. A metric is NaN where the count it divides by is zero.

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
            labels = np.unique(
                np.concatenate(
                    [labels for frame in frames for labels in (frame.gt_labels, frame.pred_labels)]
                )
            )
            for label in labels.tolist():
                counts[label] += self._identity_counts(frames, label, state.match_distance)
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
    def _identity_counts(
        frames: list[TrackingFrame], label: int, match_distance: float
    ) -> IdentityCounts:
        """Pair the objects and the tracks of one class in one stream and count the matches.

        An object and a track overlap in every frame that holds a box of both within reach. The
        pairing gives every object at most one track and every track at most one object, with the
        largest total overlap. A tracked box outside the overlap of its pair that claims an
        ignored box of its class counts as neither a match nor a false positive.

        Args:
            frames: Frames of the stream in time order, without the boxes below the score
                threshold.
            label: Class to pair.
            match_distance: Largest BEV center distance of a match in meters.

        Returns:
            Identity counts of the class in the stream.
        """
        matchers = [TrackingMatcher(frame, label, match_distance) for frame in frames]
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
        # The boxes of the stream are fixed, so the largest overlap is the fewest identity errors
        paired = np.zeros(overlap.shape, dtype=bool)
        paired[linear_sum_assignment(overlap, maximize=True)] = True

        counts = IdentityCounts()
        for matcher, position in zip(matchers, positions, strict=True):
            matches = paired[position] & matcher.reachable
            unmatched = np.flatnonzero(~matches.any(axis=0))
            num_matches = int(matches.sum())
            counts.idtp += num_matches
            counts.idfn += int(matcher.gt_ids.shape[0]) - num_matches
            counts.idfp += int(unmatched.size) - int(matcher.claims_ignored(unmatched).sum())
        return counts
