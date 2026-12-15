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

"""Multi-object tracking accuracy and precision of a temporal 3D detector (CLEAR MOT)."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.detection3d.matching import GreedyMatcher
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.structures import ClearMotCounts, TrackingFrame, TrackingState
from autoware_ml.utils.arithmetic import safe_division


class Mota(Metric[TrackingState]):
    """MOTA, MOTP and ID switches overall and per class, fragmentations overall.

    MOTP is the mean BEV center distance of the matches in meters. A metric is NaN where the count
    it divides by is zero.
    """

    def evaluate(self, state: TrackingState, stage: EvalStage) -> MetricReport:
        """Run the CLEAR MOT matching over every stream.

        Args:
            state: Frames of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The tracking report.
        """
        counts = self._clear_mot_counts(state, state.score_threshold)
        report = MetricReport()
        totals = ClearMotCounts.total(counts.values())
        for label, label_counts in counts.items():
            if label_counts.num_gt > 0:
                name = state.class_names[label]
                report.record(f"mota_{name}", label_counts.mota)
                report.record(f"motp_{name}", label_counts.motp)
                report.record(f"id_switches_{name}", float(label_counts.id_switches))
        mota = totals.mota
        report.record("mota", mota)
        report.record("motp", totals.motp)
        report.record("recall", totals.recall)
        report.record("precision", totals.precision)
        report.record("id_switches", float(totals.id_switches))
        report.record("fragmentations", float(totals.fragmentations))
        report.record(
            "id_switches_per_gt_track", safe_division(totals.id_switches, totals.num_gt_tracks)
        )
        report.record("num_gt", float(totals.num_gt))
        # Best MOTA over the sweep, independent of the score calibration
        sweep = {
            threshold: ClearMotCounts.total(self._clear_mot_counts(state, threshold).values()).mota
            for threshold in state.sweep_score_thresholds
        }
        sweep[state.score_threshold] = mota
        best_threshold = max(
            sweep, key=lambda threshold: np.nan_to_num(sweep[threshold], nan=-np.inf)
        )
        report.record("mota_best", sweep[best_threshold])
        report.record(
            "mota_best_score_threshold",
            math.nan if math.isnan(sweep[best_threshold]) else best_threshold,
        )
        return report

    def _clear_mot_counts(
        self, state: TrackingState, score_threshold: float
    ) -> dict[int, ClearMotCounts]:
        """Match the tracked boxes from ``score_threshold`` on and count the events per class.

        Args:
            state: Frames of every stream.
            score_threshold: Score from which a tracked box counts.

        Returns:
            Event counts of every class.
        """
        counts: dict[int, ClearMotCounts] = defaultdict(ClearMotCounts)
        for stream in state.streams:
            last_match: dict[int, int] = {}
            tracked: dict[int, bool] = {}
            previous_pairs: dict[int, int] = {}
            for full_frame in stream:
                frame = full_frame.filter(score_threshold)
                pairs: dict[int, int] = {}
                for label in np.union1d(frame.gt_labels, frame.pred_labels).tolist():
                    pairs |= self._match_class(
                        frame,
                        int(label),
                        state.match_distance,
                        previous_pairs,
                        last_match,
                        tracked,
                        counts[int(label)],
                    )
                previous_pairs = pairs
        return counts

    @staticmethod
    def _match_class(
        frame: TrackingFrame,
        label: int,
        match_distance: float,
        previous_pairs: dict[int, int],
        last_match: dict[int, int],
        tracked: dict[int, bool],
        counts: ClearMotCounts,
    ) -> dict[int, int]:
        """Match the boxes of one class in one frame and update the counts.

        The pair of an object in the previous frame carries over, the other boxes are matched one
        to one by the smallest total distance. A tracked box left unmatched that claims an ignored
        box of its class, nearest first and in score order as the detection suites claim, counts as
        neither a match nor a false positive.

        Args:
            frame: Boxes of the frame.
            label: Class to match.
            match_distance: Largest BEV center distance of a match in meters.
            previous_pairs: Track every ground truth instance was matched to in the previous frame
                of the stream, the only pairs that carry over.
            last_match: Track every ground truth instance was last matched to, updated in place.
            tracked: Whether every ground truth instance was matched in its previous frame, updated
                in place.
            counts: Event counts of the class, updated in place.

        Returns:
            The track every matched ground truth instance of the class was paired with.
        """
        gt_mask = frame.gt_labels == label
        pred_mask = frame.pred_labels == label
        gt_xy, gt_ids = frame.gt_xy[gt_mask], frame.gt_ids[gt_mask]
        pred_xy, pred_ids = frame.pred_xy[pred_mask], frame.pred_ids[pred_mask]
        pred_scores = frame.pred_scores[pred_mask]
        distance = np.linalg.norm(gt_xy[:, None] - pred_xy[None], axis=-1)
        reachable = distance <= match_distance

        pairs: dict[int, int] = {}
        claimed: set[int] = set()
        for gt_index, gt_id in enumerate(gt_ids.tolist()):
            previous = np.flatnonzero(pred_ids == previous_pairs.get(gt_id, -1))
            if (
                previous.size
                and int(previous[0]) not in claimed
                and reachable[gt_index, previous[0]]
            ):
                pairs[gt_index] = int(previous[0])
                claimed.add(int(previous[0]))
        free_gt = [index for index in range(gt_ids.shape[0]) if index not in pairs]
        free_pred = [index for index in range(pred_ids.shape[0]) if index not in claimed]
        if free_gt and free_pred:
            cost = np.where(
                reachable[np.ix_(free_gt, free_pred)], distance[np.ix_(free_gt, free_pred)], 1e6
            )
            for row, col in zip(*linear_sum_assignment(cost), strict=True):
                if cost[row, col] < 1e6:
                    pairs[free_gt[row]] = free_pred[col]

        for gt_index, gt_id in enumerate(gt_ids.tolist()):
            if gt_id not in tracked:
                counts.num_gt_tracks += 1
            matched = gt_index in pairs
            if matched:
                track_id = int(pred_ids[pairs[gt_index]])
                if gt_id in last_match and last_match[gt_id] != track_id:
                    counts.id_switches += 1
                if gt_id in tracked and not tracked[gt_id] and gt_id in last_match:
                    counts.fragmentations += 1
                last_match[gt_id] = track_id
            tracked[gt_id] = matched
        matched_gt = np.fromiter(pairs.keys(), dtype=np.int64, count=len(pairs))
        matched_pred = np.fromiter(pairs.values(), dtype=np.int64, count=len(pairs))
        unmatched = np.setdiff1d(np.arange(pred_ids.shape[0]), matched_pred)
        ignored_xy = frame.ignored_xy[frame.ignored_labels == label]
        num_claimed = 0
        if unmatched.size and ignored_xy.shape[0]:
            claim = GreedyMatcher.from_centers(
                np.zeros((0, 2)), ignored_xy, pred_xy[unmatched], pred_scores[unmatched]
            ).match(match_distance)
            num_claimed = int(claim.ignored.sum())
        counts.num_gt += int(gt_ids.shape[0])
        counts.tp += len(pairs)
        counts.match_distance_sum += float(distance[matched_gt, matched_pred].sum())
        counts.fn += int(gt_ids.shape[0]) - len(pairs)
        counts.fp += int(unmatched.size) - num_claimed
        return {
            int(gt_ids[gt_index]): int(pred_ids[pred_index])
            for gt_index, pred_index in pairs.items()
        }
