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

"""Higher order tracking accuracy of a temporal 3D detector (HOTA)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.structures import HotaCounts, TrackingState
from autoware_ml.metrics.tracking3d.tracking_matcher import (
    ClearMotMatch,
    ClearMotStreamMatcher,
    stream_positions,
)

# Localization thresholds of HOTA, 0.05 to 0.95 in steps of 0.05 as its paper sets them
_LOCALIZATION_THRESHOLDS = np.arange(1, 20) / 20.0
# A similarity this far below a threshold still reaches it, 0.2 mm at a match distance of 2 m.
# The suite hands over float32 centers, which round the distance of a box on a threshold by up
# to 1e-5 m at 100 m from the origin, a similarity of 5e-6 there.
_THRESHOLD_SLACK = 1e-4


class Hota(Metric[TrackingState]):
    """HOTA with its detection, association and localization parts overall, HOTA per class.

    The similarity of a ground truth and a tracked box is one minus their BEV center distance
    over the match distance, 1 at no distance and 0 from the match distance on. At a
    localization threshold a pair of boxes matches from that similarity on. The detection
    accuracy is the matches over the boxes of both sides, the association accuracy of a match is
    the matches of its object and its track over the boxes of either, and HOTA is the geometric
    mean of the detection accuracy and the mean association accuracy of the matches. Every
    metric is the mean over the thresholds 0.05 to 0.95 in steps of 0.05, ``loca`` over the
    thresholds with a match alone. The overall values sum the counts of every class and stream
    at a threshold, they are not the mean of the values per class.

    A frame pairs its boxes one to one with the largest total similarity, each weighed by how
    much its object and its track share over the whole stream, so a track keeps its object where
    another box lies nearer. A tracked box that ``Mota`` leaves out is paired as any other box
    and counts as neither a false positive nor a box of its track at the thresholds where it has
    no match. A metric is NaN where the count it divides by is zero.

    How HOTA differs from MOTA and MOTP of ``Mota``:

    - Errors: MOTA subtracts the misses, the false positives and the ID switches from one, over
      the ground truth boxes. Misses and false positives outnumber ID switches, so MOTA follows
      detection and falls below zero with many false positives. HOTA is the geometric mean of a
      detection and an association accuracy, both between 0 and 1, so each weighs as much.
    - Association: MOTA counts an ID switch once, however long the object stays on the wrong
      track, and counts every switch back and forth. HOTA scores every match by the share of
      the boxes of its object and its track that match each other, so it falls with the time
      off the main track and not with the number of switches.
    - Localization: MOTA matches at the match distance alone, a box at 1.9 m counts as one at
      0 m, and MOTP reports the mean distance of those matches apart, in meters and lower is
      better. HOTA matches at every threshold, so a box off its object lowers HOTA itself.
      ``loca`` is its counterpart of MOTP, a similarity where higher is better.
    - Matching: CLEAR MOT keeps the pair of the previous frame and looks at no other frame.
      HOTA pairs every frame by what the objects and the tracks share over the whole stream.

    Example:
        One object over eight frames, with the track id on it in every frame at no distance and
        ``-`` for a miss. A miss costs the detection accuracy, a second track costs the
        association accuracy, and HOTA weighs both alike. MOTA scores one ID switch the same
        early or in the middle, and seven switches far below one::

            frame    1  2  3  4  5  6  7  8
            track    5  5  5  5  5  5  5  5      mota 1.000   deta 1.000   assa 1.000   hota 1.000
            track    5  5  5  5  -  -  -  -      mota 0.500   deta 0.500   assa 0.500   hota 0.500
            track    5  6  6  6  6  6  6  6      mota 0.875   deta 1.000   assa 0.781   hota 0.884
            track    5  5  5  5  6  6  6  6      mota 0.875   deta 1.000   assa 0.500   hota 0.707
            track    5  6  5  6  5  6  5  6      mota 0.125   deta 1.000   assa 0.500   hota 0.707

        In the third row the match of track 5 shares 1 of the 8 boxes of its object and its
        track, every match of track 6 shares 7 of 8, so the association accuracy is
        (1 / 8 + 7 * 7 / 8) / 8 = 0.781 and HOTA is sqrt(1 * 0.781) = 0.884.
    """

    def evaluate(self, state: TrackingState, stage: EvalStage) -> MetricReport:
        """Match the boxes of every stream at every localization threshold and count.

        Args:
            state: Frames of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The HOTA report.
        """
        counts: dict[int, list[HotaCounts]] = defaultdict(
            lambda: [HotaCounts() for _ in _LOCALIZATION_THRESHOLDS]
        )
        for stream in state.streams:
            # A class takes part in the frames that hold a box of it, the others add no count
            for label, matches in ClearMotStreamMatcher.match_classes(
                stream, state.match_distance, state.score_threshold
            ).items():
                counts[label] = [
                    total + added
                    for total, added in zip(counts[label], self._hota_counts(matches), strict=True)
                ]
        report = MetricReport()
        for label, label_counts in counts.items():
            if label_counts[0].num_gt > 0:
                report.record(
                    f"hota_{state.class_names[label]}",
                    self._threshold_mean(
                        label_counts, lambda threshold_counts: threshold_counts.hota
                    ),
                )
        totals = [
            HotaCounts.total(label_counts[index] for label_counts in counts.values())
            for index in range(_LOCALIZATION_THRESHOLDS.shape[0])
        ]
        report.record("hota", self._threshold_mean(totals, lambda count: count.hota))
        report.record("deta", self._threshold_mean(totals, lambda count: count.det_a))
        report.record("assa", self._threshold_mean(totals, lambda count: count.ass_a))
        report.record("detre", self._threshold_mean(totals, lambda count: count.det_re))
        report.record("detpr", self._threshold_mean(totals, lambda count: count.det_pr))
        report.record("assre", self._threshold_mean(totals, lambda count: count.ass_re))
        report.record("asspr", self._threshold_mean(totals, lambda count: count.ass_pr))
        # The similarity of the matches has no value at a threshold without one
        report.record(
            "loca",
            self._threshold_mean(
                [count for count in totals if count.tp > 0], lambda count: count.loc_a
            ),
        )
        return report

    @staticmethod
    def _threshold_mean(counts: list[HotaCounts], metric: Callable[[HotaCounts], float]) -> float:
        """Mean of one metric over the localization thresholds.

        Args:
            counts: Counts at every threshold to average over.
            metric: Metric of the counts at one threshold.

        Returns:
            The mean, NaN without a threshold or where the metric is NaN.
        """
        if not counts:
            return float("nan")
        return float(np.mean([metric(threshold_counts) for threshold_counts in counts]))

    @staticmethod
    def _hota_counts(matches: list[ClearMotMatch]) -> list[HotaCounts]:
        """Match the boxes of one class in one stream and count at every threshold.

        An object and a track share, in every frame that holds a box of both, the similarity of
        the two boxes over the similarity either has with any box. Their alignment is what they
        share over the frames that hold a box of either. A frame pairs its boxes one to one with
        the largest total of alignment times similarity, and a pair matches at the thresholds its
        similarity reaches.

        A tracked box the CLEAR MOT match of its frame leaves out, as ``Mota`` does, is paired as
        any other box, so the pairing is that of the stream without its ignored boxes. At a
        threshold where the box has no match it counts as neither a false positive nor a box of
        its track. A frame has one pairing for every threshold: where a left out box gets the
        object, the object is a miss at the thresholds above the similarity of the two, and the
        box CLEAR MOT paired with it is a false positive there.

        Args:
            matches: CLEAR MOT match of the class in every frame of the stream that holds a box
                of it, in time order.

        Returns:
            Counts of the class in the stream at every localization threshold.
        """
        # Position of the boxes of every frame among the objects and the tracks of the stream
        num_gt_ids, gt_positions = stream_positions([match.matcher.gt_ids for match in matches])
        num_pred_ids, pred_positions = stream_positions(
            [match.matcher.pred_ids for match in matches]
        )
        frames = [
            (
                gt_position,
                pred_position,
                match.matcher.similarity,
                np.isin(np.arange(pred_position.shape[0]), match.left_out),
            )
            for gt_position, pred_position, match in zip(
                gt_positions, pred_positions, matches, strict=True
            )
        ]

        num_thresholds = _LOCALIZATION_THRESHOLDS.shape[0]
        gt_boxes = np.zeros(num_gt_ids, dtype=np.int64)
        # Every box of a track, left out or not: these weigh the alignment alone, so the pairing
        # does not depend on the ignored boxes
        pred_boxes = np.zeros(num_pred_ids, dtype=np.int64)
        # Boxes of every track that count at a threshold: a left out box counts where it matches
        track_boxes = np.zeros((num_thresholds, num_pred_ids), dtype=np.int64)
        shared = np.zeros((num_gt_ids, num_pred_ids))
        for gt_position, pred_position, similarity, left_out in frames:
            gt_boxes[gt_position] += 1
            pred_boxes[pred_position] += 1
            track_boxes[:, pred_position[~left_out]] += 1
            either = (
                similarity.sum(axis=0, keepdims=True)
                + similarity.sum(axis=1, keepdims=True)
                - similarity
            )
            shared[np.ix_(gt_position, pred_position)] += np.divide(
                similarity, either, out=np.zeros_like(similarity), where=either > 0
            )
        # Every object and track holds a box and shares at most one per frame, so the frames of
        # either are never zero
        alignment = shared / (gt_boxes[:, None] + pred_boxes[None] - shared)

        similarity_sum = np.zeros(num_thresholds)
        # Threshold, object and track of every match
        matched: list[np.ndarray] = [np.zeros((0, 3), dtype=np.int64)]
        for gt_position, pred_position, similarity, left_out in frames:
            gt_indices, pred_indices = linear_sum_assignment(
                alignment[np.ix_(gt_position, pred_position)] * similarity, maximize=True
            )
            pair_similarity = similarity[gt_indices, pred_indices]
            reached = pair_similarity[None] >= _LOCALIZATION_THRESHOLDS[:, None] - _THRESHOLD_SLACK
            threshold_indices, pair_indices = np.nonzero(reached)
            match_tracks = pred_position[pred_indices[pair_indices]]
            matched.append(
                np.stack(
                    [threshold_indices, gt_position[gt_indices[pair_indices]], match_tracks],
                    axis=1,
                )
            )
            # A track has one box per frame, so no entry repeats
            match_left_out = left_out[pred_indices[pair_indices]]
            track_boxes[threshold_indices[match_left_out], match_tracks[match_left_out]] += 1
            similarity_sum += (reached * pair_similarity).sum(axis=1)
        matched_pairs = np.concatenate(matched)
        tp = np.bincount(matched_pairs[:, 0], minlength=num_thresholds)
        # An object and a track match in several frames: the matches of every pair at a threshold
        pairs, pair_matches = np.unique(matched_pairs, axis=0, return_counts=True)
        pair_gt_boxes = gt_boxes[pairs[:, 1]]
        pair_pred_boxes = track_boxes[pairs[:, 0], pairs[:, 2]]
        # Every match of a pair has the association scores of the pair
        squared = pair_matches * pair_matches
        association_sum, association_recall_sum, association_precision_sum = (
            np.bincount(pairs[:, 0], weights=weights, minlength=num_thresholds)
            for weights in (
                squared / (pair_gt_boxes + pair_pred_boxes - pair_matches),
                squared / pair_gt_boxes,
                squared / pair_pred_boxes,
            )
        )
        fn = gt_boxes.sum() - tp
        fp = track_boxes.sum(axis=1) - tp
        return [
            HotaCounts(
                tp=int(tp[index]),
                fp=int(fp[index]),
                fn=int(fn[index]),
                association_sum=float(association_sum[index]),
                association_recall_sum=float(association_recall_sum[index]),
                association_precision_sum=float(association_precision_sum[index]),
                similarity_sum=float(similarity_sum[index]),
            )
            for index in range(num_thresholds)
        ]
