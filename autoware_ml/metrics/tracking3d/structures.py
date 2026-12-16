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

"""Frames, states and event counts of the 3D tracking metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from jaxtyping import Float, Int64
from pydantic import BaseModel, ConfigDict

from autoware_ml.utils.arithmetic import safe_division


class TrackingFrame(BaseModel):
    """Ground truth and tracked boxes of one frame.

    Attributes:
        gt_xy: BEV centers of the ground truth boxes ``(G, 2)``.
        gt_labels: Classes of the ground truth boxes ``(G,)``.
        gt_ids: Instance ids of the ground truth boxes ``(G,)``.
        pred_xy: BEV centers of the tracked boxes ``(P, 2)``.
        pred_labels: Classes of the tracked boxes ``(P,)``.
        pred_ids: Track ids of the tracked boxes ``(P,)``.
        pred_scores: Scores of the tracked boxes ``(P,)``.
        ignored_xy: BEV centers of the ground truth boxes the stream has not observed yet or that
            lie beyond the distance of their class ``(I, 2)``.
        ignored_labels: Classes of the ignored boxes ``(I,)``.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    gt_xy: Float[np.ndarray, "num_gts 2"]
    gt_labels: Int64[np.ndarray, " num_gts"]
    gt_ids: Int64[np.ndarray, " num_gts"]
    pred_xy: Float[np.ndarray, "num_preds 2"]
    pred_labels: Int64[np.ndarray, " num_preds"]
    pred_ids: Int64[np.ndarray, " num_preds"]
    pred_scores: Float[np.ndarray, " num_preds"]
    ignored_xy: Float[np.ndarray, "num_ignored 2"]
    ignored_labels: Int64[np.ndarray, " num_ignored"]

    def filter(self, score_threshold: float) -> TrackingFrame:
        """Return the frame without the tracked boxes scored below ``score_threshold``."""
        keep = self.pred_scores >= score_threshold
        return self.model_copy(
            update={
                "pred_xy": self.pred_xy[keep],
                "pred_labels": self.pred_labels[keep],
                "pred_ids": self.pred_ids[keep],
                "pred_scores": self.pred_scores[keep],
            }
        )


class ClearMotCounts(BaseModel):
    """CLEAR MOT event counts, which the matching of every frame adds to in place.

    Attributes:
        tp: Ground truth boxes matched to a tracked box.
        fp: Tracked boxes matched to no ground truth box and claiming no ignored box.
        fn: Ground truth boxes matched to no tracked box.
        id_switches: Matches whose track differs from the last track of their object.
        fragmentations: Matches of an object that was matched before but not in its previous frame.
        num_gt: Ground truth boxes.
        num_gt_tracks: Ground truth objects.
        match_distance_sum: Sum of the BEV center distances of the matches in meters.
    """

    model_config = ConfigDict(strict=True)

    tp: int = 0
    fp: int = 0
    fn: int = 0
    id_switches: int = 0
    fragmentations: int = 0
    num_gt: int = 0
    num_gt_tracks: int = 0
    match_distance_sum: float = 0.0

    def __add__(self, other: ClearMotCounts) -> ClearMotCounts:
        """Sum of the counts of two sets of events."""
        return ClearMotCounts(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
            id_switches=self.id_switches + other.id_switches,
            fragmentations=self.fragmentations + other.fragmentations,
            num_gt=self.num_gt + other.num_gt,
            num_gt_tracks=self.num_gt_tracks + other.num_gt_tracks,
            match_distance_sum=self.match_distance_sum + other.match_distance_sum,
        )

    @classmethod
    def total(cls, counts: Iterable[ClearMotCounts]) -> ClearMotCounts:
        """Sum of the counts of every class."""
        return sum(counts, cls())

    @property
    def mota(self) -> float:
        """Multi-object tracking accuracy, NaN without ground truth."""
        return 1.0 - safe_division(self.fn + self.fp + self.id_switches, self.num_gt)

    @property
    def motp(self) -> float:
        """Multi-object tracking precision, the mean BEV center distance of the matches in meters.

        Lower is better. NaN without a match.
        """
        return safe_division(self.match_distance_sum, self.tp)

    @property
    def recall(self) -> float:
        """Share of the ground truth boxes that are matched, NaN without ground truth."""
        return safe_division(self.tp, self.num_gt)

    @property
    def precision(self) -> float:
        """Share of the tracked boxes that are matched, NaN without a tracked box."""
        return safe_division(self.tp, self.tp + self.fp)


class IdentityCounts(BaseModel):
    """Identity match counts, which every stream and class add to.

    Attributes:
        idtp: Ground truth boxes matched to a box of the track their object is paired with.
        idfp: Tracked boxes matched to no box of the object their track is paired with and
            claiming no ignored box.
        idfn: Ground truth boxes matched to no box of the track their object is paired with.
    """

    model_config = ConfigDict(strict=True)

    idtp: int = 0
    idfp: int = 0
    idfn: int = 0

    def __add__(self, other: IdentityCounts) -> IdentityCounts:
        """Sum of the counts of two sets of boxes."""
        return IdentityCounts(
            idtp=self.idtp + other.idtp,
            idfp=self.idfp + other.idfp,
            idfn=self.idfn + other.idfn,
        )

    @classmethod
    def total(cls, counts: Iterable[IdentityCounts]) -> IdentityCounts:
        """Sum of the counts of every class."""
        return sum(counts, cls())

    @property
    def num_gt(self) -> int:
        """Ground truth boxes."""
        return self.idtp + self.idfn

    @property
    def idf1(self) -> float:
        """Identity F1, NaN without a ground truth box and a tracked box."""
        return safe_division(2 * self.idtp, 2 * self.idtp + self.idfp + self.idfn)

    @property
    def idp(self) -> float:
        """Share of the tracked boxes that are identity matches, NaN without a tracked box."""
        return safe_division(self.idtp, self.idtp + self.idfp)

    @property
    def idr(self) -> float:
        """Share of the ground truth boxes that are identity matches, NaN without ground truth."""
        return safe_division(self.idtp, self.num_gt)


class TrackingState(BaseModel):
    """Frames of every stream, each stream in time order."""

    model_config = ConfigDict(frozen=True, strict=True)

    streams: list[list[TrackingFrame]]
    class_names: tuple[str, ...]
    match_distance: float
    score_threshold: float
    sweep_score_thresholds: tuple[float, ...]
