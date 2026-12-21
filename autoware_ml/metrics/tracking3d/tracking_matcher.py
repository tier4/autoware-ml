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

"""Matching of the tracked boxes to the ground truth boxes, shared by the tracking metrics.

Every tracking metric starts from the :class:`TrackingMatcher` of a class in a frame: the BEV
center distance of every ground truth and tracked box pair, and the pairs within the match
distance. The metrics differ in what they pair, over which frames, and by what they choose among
the pairs within reach:

```mermaid
flowchart TD
    frame["TrackingFrame<br/>tracked boxes from the score threshold on"]
    gate["TrackingMatcher, per class and frame<br/>distance, reachable, similarity"]
    clear["CLEAR MOT match, frame by frame<br/>previous pair first, then smallest total distance"]
    ignored["Unpaired tracked boxes claim ignored boxes<br/>greedy in score order, as in detection"]
    identity["One pairing per stream, object to track<br/>most frames with both boxes within reach"]
    alignment["One pairing per frame, box to box<br/>largest total of similarity times alignment"]
    mota["Mota<br/>counts the pairs of every frame"]
    idf1["Idf1<br/>counts the boxes within reach of a paired object and track"]
    hota["Hota<br/>counts the pairs at every similarity threshold they reach"]

    frame --> gate --> clear --> ignored
    clear --> mota
    gate --> identity --> idf1
    gate --> alignment --> hota
    ignored --> mota
    ignored --> idf1
    ignored --> hota
```

| Metric   | Pairs            | Looks at                     | Chooses by                          |
| -------- | ---------------- | ---------------------------- | ----------------------------------- |
| ``Mota`` | boxes, per frame | the frame and the one before | previous pair, then total distance  |
| ``Idf1`` | object and track | the whole stream             | most frames within reach            |
| ``Hota`` | boxes, per frame | the whole stream             | total of similarity times alignment |

- ``Mota``: an object keeps the track of the previous frame while it stays within reach, even
  where another tracked box lies nearer. The pairs of a frame depend on no later frame.
- ``Idf1``: every object gets at most one track for the whole stream. A box on another track
  is a miss and that tracked box a false positive, however near the two lie.
- ``Hota``: the alignment of an object and a track is what they share over the stream, so a
  track keeps its object where another box lies nearer. A frame has one pairing, and a pair
  matches at the localization thresholds its similarity reaches.

All three leave out the tracked boxes that claim an ignored box after the CLEAR MOT match, so a
box is left out of all of them or of none. ``Mota`` and ``Idf1`` match at the match distance
alone, ``Hota`` at 19 similarity thresholds within it.

How the matching differs from the detection metrics of
:mod:`autoware_ml.metrics.detection3d.matching`:

| Matching      | Detection                              | Tracking                            |
| ------------- | -------------------------------------- | ----------------------------------- |
| Assignment    | greedy, the highest score claims first | one to one with the best total      |
| Score         | orders the claims of every prediction  | keeps the boxes from a threshold on |
| Identity      | none                                   | track ids and instance ids          |
| Frames        | each on its own                        | in time order, per stream           |
| Cost          | center or corner distance              | center distance                     |
| Thresholds    | several distances, a match for each    | one match distance                  |
| Classes       | per class or class agnostic            | per class                           |
| Ignored boxes | claimed after the counted boxes        | claimed after the CLEAR MOT match   |
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from jaxtyping import Bool, Float, Int64
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.detection3d.matching import GreedyMatcher
from autoware_ml.metrics.tracking3d.structures import TrackingFrame

# Cost of a pair out of reach, far above every distance within reach
_UNREACHABLE_COST = 1e6


class TrackingMatcher:
    """Ground truth and tracked boxes of one class in one frame, gated by BEV center distance.

    The distances and the pairs within reach depend on no earlier frame, the identity metrics
    read them directly. On top of them the matcher runs the CLEAR MOT match and decides which
    tracked boxes claim an ignored box.

    Attributes:
        gt_ids: Instance ids of the ground truth boxes of the class.
        pred_ids: Track ids of the tracked boxes of the class.
        distance: BEV center distance of every ground truth and tracked box pair in meters.
        reachable: Whether the pair lies within the match distance.
        similarity: Similarity of every pair, 1 at no distance down to 0 from the match distance
            on.
    """

    def __init__(self, frame: TrackingFrame, label: int, match_distance: float) -> None:
        """Select the boxes of the class and gate every pair.

        Args:
            frame: Boxes of the frame.
            label: Class to match.
            match_distance: Largest BEV center distance of a match in meters.
        """
        gt_mask = frame.gt_labels == label
        pred_mask = frame.pred_labels == label
        gt_xy = frame.gt_xy[gt_mask]
        self.gt_ids: Int64[np.ndarray, " num_gts"] = frame.gt_ids[gt_mask]
        self.pred_ids: Int64[np.ndarray, " num_preds"] = frame.pred_ids[pred_mask]
        self._pred_xy: Float[np.ndarray, "num_preds 2"] = frame.pred_xy[pred_mask]
        self._pred_scores: Float[np.ndarray, " num_preds"] = frame.pred_scores[pred_mask]
        self._ignored_xy: Float[np.ndarray, "num_ignored 2"] = frame.ignored_xy[
            frame.ignored_labels == label
        ]
        self._match_distance = match_distance
        self.distance: Float[np.ndarray, "num_gts num_preds"] = np.linalg.norm(
            gt_xy[:, None] - self._pred_xy[None], axis=-1
        )
        self.reachable: Bool[np.ndarray, "num_gts num_preds"] = self.distance <= match_distance

    @cached_property
    def similarity(self) -> Float[np.ndarray, "num_gts num_preds"]:
        """Similarity of every pair: 1 at no distance, down to 0 from the match distance on."""
        return np.clip(1.0 - self.distance / self._match_distance, 0.0, 1.0)

    def clear_mot_match(self, previous_tracks: dict[int, int]) -> dict[int, int]:
        """Pair the boxes one to one as CLEAR MOT does.

        The pair of an object in the previous frame carries over while it stays within reach, the
        other boxes are paired by the smallest total distance.

        Args:
            previous_tracks: Track id every ground truth instance was paired with in the previous
                frame of the stream, the only pairs that carry over.

        Returns:
            Index of the tracked box every paired ground truth box got, by the index of the ground
            truth box. Both index the boxes of the class.
        """
        pairs: dict[int, int] = {}
        claimed: set[int] = set()
        for gt_index, gt_id in enumerate(self.gt_ids.tolist()):
            if gt_id not in previous_tracks:
                continue
            previous = np.flatnonzero(self.pred_ids == previous_tracks[gt_id])
            if (
                previous.size
                and int(previous[0]) not in claimed
                and self.reachable[gt_index, previous[0]]
            ):
                pairs[gt_index] = int(previous[0])
                claimed.add(int(previous[0]))
        free_gt = [index for index in range(self.gt_ids.shape[0]) if index not in pairs]
        free_pred = [index for index in range(self.pred_ids.shape[0]) if index not in claimed]
        free = np.ix_(free_gt, free_pred)
        cost = np.where(self.reachable[free], self.distance[free], _UNREACHABLE_COST)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[row, col] < _UNREACHABLE_COST:
                pairs[free_gt[row]] = free_pred[col]
        return pairs

    def claims_ignored(
        self, pred_indices: Int64[np.ndarray, " num_selected"]
    ) -> Bool[np.ndarray, " num_selected"]:
        """Tell which of the selected tracked boxes claim an ignored box of the class.

        The boxes claim nearest first and in score order, one tracked box per ignored box, as the
        detection suites claim.

        Args:
            pred_indices: Indices of the tracked boxes of the class left without a pair.

        Returns:
            Whether every selected tracked box claims an ignored box, in the order of
            ``pred_indices``.
        """
        return (
            GreedyMatcher.from_centers(
                np.zeros((0, 2)),
                self._ignored_xy,
                self._pred_xy[pred_indices],
                self._pred_scores[pred_indices],
            )
            .match(self._match_distance)
            .ignored
        )


@dataclass(frozen=True)
class ClearMotMatch:
    """CLEAR MOT match of the boxes of one class in one frame.

    Attributes:
        matcher: Boxes of the class in the frame, the indices below index them.
        pairs: Index of the tracked box every paired ground truth box got, by the index of the
            ground truth box.
        unpaired: Indices of the tracked boxes without a pair.
        left_out: Indices of the unpaired tracked boxes that claim an ignored box of the class,
            which are no false positive.
    """

    matcher: TrackingMatcher
    pairs: dict[int, int]
    unpaired: Int64[np.ndarray, " num_unpaired"]
    left_out: Int64[np.ndarray, " num_left_out"]


class ClearMotStreamMatcher:
    """CLEAR MOT match of one stream, frame by frame.

    Every class is matched apart. The matcher holds the track every object was paired with in
    the last frame it matched: those pairs alone carry over to the next frame, whatever the class
    of the object. One matcher serves one stream.
    """

    def __init__(self, match_distance: float) -> None:
        """Start a stream without a previous frame.

        Args:
            match_distance: Largest BEV center distance of a match in meters.
        """
        self._match_distance = match_distance
        self._previous_tracks: dict[int, int] = {}

    @classmethod
    def match_stream(
        cls, stream: list[TrackingFrame], match_distance: float, score_threshold: float
    ) -> Iterator[dict[int, ClearMotMatch]]:
        """Match the frames of one stream in turn, on a matcher of its own.

        Args:
            stream: Frames of the stream in time order.
            match_distance: Largest BEV center distance of a match in meters.
            score_threshold: Score from which a tracked box counts.

        Yields:
            The match of every class with a ground truth or a tracked box in the frame, by class
            and in class order, for every frame of the stream.
        """
        stream_matcher = cls(match_distance)
        for frame in stream:
            yield stream_matcher.match(frame.filter(score_threshold))

    @classmethod
    def match_classes(
        cls, stream: list[TrackingFrame], match_distance: float, score_threshold: float
    ) -> dict[int, list[ClearMotMatch]]:
        """Match the frames of one stream in turn and gather the matches of every class.

        Args:
            stream: Frames of the stream in time order.
            match_distance: Largest BEV center distance of a match in meters.
            score_threshold: Score from which a tracked box counts.

        Returns:
            The matches of every class by class, in time order. A class has a match in the frames
            that hold a ground truth or a tracked box of it.
        """
        class_matches: dict[int, list[ClearMotMatch]] = defaultdict(list)
        for matches in cls.match_stream(stream, match_distance, score_threshold):
            for label, match in matches.items():
                class_matches[label].append(match)
        return dict(class_matches)

    def match(self, frame: TrackingFrame) -> dict[int, ClearMotMatch]:
        """Match the next frame of the stream and keep its pairs for the frame after it.

        Args:
            frame: Boxes of the frame that follows the last matched frame of the stream.

        Returns:
            The match of every class with a ground truth or a tracked box in the frame, by class
            and in class order.
        """
        tracks: dict[int, int] = {}
        matches: dict[int, ClearMotMatch] = {}
        for label in np.union1d(frame.gt_labels, frame.pred_labels).tolist():
            matcher = TrackingMatcher(frame, int(label), self._match_distance)
            pairs = matcher.clear_mot_match(self._previous_tracks)
            for gt_index, pred_index in pairs.items():
                tracks[int(matcher.gt_ids[gt_index])] = int(matcher.pred_ids[pred_index])
            unpaired = np.setdiff1d(
                np.arange(matcher.pred_ids.shape[0]),
                np.fromiter(pairs.values(), dtype=np.int64, count=len(pairs)),
            )
            matches[int(label)] = ClearMotMatch(
                matcher=matcher,
                pairs=pairs,
                unpaired=unpaired,
                left_out=unpaired[matcher.claims_ignored(unpaired)],
            )
        self._previous_tracks = tracks
        return matches


def stream_positions(
    frame_ids: list[Int64[np.ndarray, " num_boxes"]],
) -> tuple[int, list[Int64[np.ndarray, " num_boxes"]]]:
    """Index the boxes of every frame by the identity they carry over a stream.

    Args:
        frame_ids: Instance or track ids of the boxes of every frame of the stream, of one frame
            at least.

    Returns:
        The number of identities of the stream, and for every frame the position of its boxes
        among those identities, in id order.
    """
    stream_ids = np.unique(np.concatenate(frame_ids))
    return int(stream_ids.shape[0]), [np.searchsorted(stream_ids, ids) for ids in frame_ids]
