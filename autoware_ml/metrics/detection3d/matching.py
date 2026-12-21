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

"""Matching math and the memoizing detection state shared by the metrics.

Metrics ask a :class:`Detection3DState` for match curves and turn them into AP,
APH, NDS, or TP errors. The state memoizes per class and threshold, so the
expensive matching runs once and is shared across every metric. Matching is
greedy and score-ordered with a configurable cost: nuScenes-style BEV center
distance by default, corner distance optionally.

Every detection metric matches with the claim pass of :class:`GreedyMatcher`: in score order a
prediction claims the nearest unclaimed ground truth box of its frame within the threshold. A
frame is matched on its own, no pair carries over to the next frame. The metrics differ in the
boxes that compete for a claim, in the cost and in the thresholds they read:

```mermaid
flowchart TD
    samples["Detection3DState.samples<br/>boxes of every frame"]
    per_class["Boxes of one class<br/>cost of the suite, center or corner"]
    weighted["Boxes of one class<br/>center distance"]
    agnostic["Boxes of every class together<br/>center distance"]
    curve["match_curve(label, threshold)<br/>memoized, shared by the metrics"]
    sweep["Every threshold of thresholds<br/>AP metrics"]
    point["tp_threshold alone<br/>error metrics"]
    risk["Every threshold of thresholds<br/>CollisionWeightedMeanAP"]
    floor["Predictions from min_score on, match_threshold alone<br/>ConfusionMatrix"]
    operating["Predictions from every confidence on, match_threshold alone<br/>CriticalFPFN"]

    samples --> per_class --> curve
    curve --> sweep
    curve --> point
    samples --> weighted --> risk
    samples --> agnostic
    agnostic --> floor
    agnostic --> operating
```

- Per class, AP metrics: ``MeanAP``, ``HeadingAP`` and the AP of ``Nds`` read the curve of
  every threshold and take the mean, the detail keys of ``TpErrors`` report every threshold.
- Per class, error metrics: the errors of ``Nds`` and ``TpErrors``, ``CornerError``,
  ``NearestSurfaceError``, ``HeadingFlipRate``, ``CalibrationError`` and ``ConfidentErrorRate``
  read the curve of ``tp_threshold`` alone, one operating point.
- Per class: a prediction claims a box of its own class alone, so a car on a truck is a false
  positive and the truck a miss. Every prediction takes part, whatever its score, and the curve
  keeps the score order, so one match serves every score of the precision and recall curve.
- Class agnostic: a prediction claims a box of any class. ``ConfusionMatrix`` reads the two
  labels of every pair, ``CriticalFPFN`` counts the boxes left without a pair. Both count at a
  score, so they match the predictions from that score on.
- Ignored boxes: in every path a prediction left without a counted box claims an ignored box
  the same way and leaves the evaluation.

The tracking metrics pair the boxes otherwise: one to one with the best total over a frame or a
stream, and with the identities the boxes carry over the stream, see
:mod:`autoware_ml.metrics.tracking3d.tracking_matcher`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import pi
from typing import NamedTuple

import numpy as np
import torch
from jaxtyping import Bool, Float, Float64, Int, Int64

from autoware_ml.metrics.base import MetricRange
from autoware_ml.metrics.detection3d.geometry import (
    corner_displacement_matrix,
    corner_displacements,
    nearest_surface_distances,
)
from autoware_ml.metrics.detection3d.structures import (
    CurveMetrics,
    Detection3DSample,
    MatchCurve,
    SelectedTpErrors,
    TpErrorSet,
)
from autoware_ml.types.metrics import MatchCost

# Cost of pairing every prediction with every ground truth box of one frame and class.
CostFunction = Callable[
    [
        Float64[np.ndarray, "num_predictions num_pred_box_params"],
        Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
    ],
    Float64[np.ndarray, "num_predictions num_gt_boxes"],
]


def cost_center(
    pred_boxes: Float64[np.ndarray, "num_predictions num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
) -> Float64[np.ndarray, "num_predictions num_gt_boxes"]:
    """BEV center distance for every prediction and ground-truth pair, ``(P, G)``.

    Args:
        pred_boxes: Prediction box rows ``(P, 7+)``.
        gt_boxes: Ground-truth box rows ``(G, 7+)``.

    Returns:
        The ``(P, G)`` cost matrix in meters.
    """
    return np.linalg.norm(pred_boxes[:, None, :2] - gt_boxes[None, :, :2], axis=2)


def cost_corner(
    pred_boxes: Float64[np.ndarray, "num_predictions num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
) -> Float64[np.ndarray, "num_predictions num_gt_boxes"]:
    """Mean BEV corner distance for every prediction and ground-truth pair, ``(P, G)``.

    Args:
        pred_boxes: Prediction box rows ``(P, 7+)``.
        gt_boxes: Ground-truth box rows ``(G, 7+)``.

    Returns:
        The ``(P, G)`` cost matrix in meters.
    """
    return corner_displacement_matrix(pred_boxes, gt_boxes)


def cost_function(match_cost: MatchCost) -> CostFunction:
    """Return the matching cost function of a cost.

    Args:
        match_cost: The configured matching cost.

    Returns:
        The cost function computing a ``(P, G)`` matrix.
    """
    if match_cost is MatchCost.CENTER:
        return cost_center
    if match_cost is MatchCost.CORNER:
        return cost_corner
    raise ValueError(f"Unknown match cost {match_cost!r}.")


def _distance_mask(
    boxes: Float[torch.Tensor, "num_boxes num_box_params"],
    min_distance: float,
    max_distance: float | None,
) -> Bool[torch.Tensor, " num_boxes"]:
    """Boolean mask selecting boxes within a radial distance window (XY norm)."""
    if boxes.numel() == 0:
        return torch.zeros((boxes.shape[0],), dtype=torch.bool, device=boxes.device)

    distances = torch.linalg.vector_norm(boxes[:, :2].to(dtype=torch.float32), dim=1)
    mask = distances >= min_distance
    if max_distance is not None:
        mask &= distances < max_distance
    return mask


def labels_outside_classes(labels: Int[torch.Tensor, " num_boxes"], num_classes: int) -> bool:
    """Whether a label lies outside the class indices of a suite.

    Args:
        labels: Class index of every box.
        num_classes: Number of classes of the suite.

    Returns:
        True if a label is negative or not below ``num_classes``.
    """
    return bool(((labels < 0) | (labels >= num_classes)).any())


def gt_keep_mask(
    gt_boxes: Float[torch.Tensor, "num_gt_boxes num_gt_box_params"],
    gt_labels: Int64[torch.Tensor, " num_gt_boxes"],
    gt_num_points: Int[torch.Tensor, " num_gt_boxes"] | None,
    max_distances: Float64[torch.Tensor, " num_classes"] | None,
    min_num_points: int,
) -> Bool[torch.Tensor, " num_gt_boxes"]:
    """Build the per-frame GT keep mask applied at accumulation time.

    Combines per-class distance caps and the minimum LiDAR point count into one
    boolean mask, so the suite stores only kept GT.

    Args:
        gt_boxes: Ground-truth box tensor ``(G, 7+)``.
        gt_labels: Integer class labels ``(G,)``, every one a class of ``max_distances``.
        gt_num_points: Lidar points per box, or ``None`` to skip the point-count filter.
        max_distances: Maximum evaluation distance of every class in meters, by label, or
            ``None`` to skip the distance filter.
        min_num_points: Minimum lidar points for a box to count.

    Returns:
        Boolean keep mask ``(G,)``.

    Raises:
        ValueError: If a label is negative while ``max_distances`` is set.
    """
    keep = torch.ones(gt_boxes.shape[0], dtype=torch.bool, device=gt_boxes.device)

    if max_distances is not None:
        # A negative label would index the caps from the end and take the cap of another
        # class without an error. A label beyond the last class raises on its own.
        if bool((gt_labels < 0).any()):
            raise ValueError(
                f"gt_labels must not be negative to read the max distances, got "
                f"{gt_labels[gt_labels < 0].unique().tolist()}."
            )
        distances = torch.linalg.vector_norm(gt_boxes[:, :2].to(dtype=torch.float32), dim=1)
        # Compared in float64, so a cap that float32 rounds up (50.2 to 50.2000008) does not
        # keep a box just beyond it. A box drops only when it is beyond its cap, so a NaN
        # distance stays in the ground truth instead of vanishing from the counts.
        caps = max_distances.to(gt_boxes.device)[gt_labels]
        keep &= ~(distances.to(dtype=torch.float64) > caps)

    if min_num_points > 0 and gt_num_points is not None:
        keep &= gt_num_points >= min_num_points

    return keep


def _slice_sample(
    sample: Detection3DSample,
    gt_keep: Bool[torch.Tensor, " num_gt_boxes"],
    ignored_keep: Bool[torch.Tensor, " num_ignored_boxes"],
    pred_keep: Bool[torch.Tensor, " num_predictions"],
) -> Detection3DSample:
    """Return a new sample with GT, ignored GT and predictions sliced by boolean masks.

    The sample is built without validation: masking a valid sample by masks of its own sides
    keeps every dtype, rank and row count, and this runs per frame of every range bucket.
    """
    return Detection3DSample.model_construct(
        pred_boxes=sample.pred_boxes[pred_keep],
        pred_scores=sample.pred_scores[pred_keep],
        pred_labels=sample.pred_labels[pred_keep],
        gt_boxes=sample.gt_boxes[gt_keep],
        gt_labels=sample.gt_labels[gt_keep],
        ignored_gt_boxes=sample.ignored_gt_boxes[ignored_keep],
        ignored_gt_labels=sample.ignored_gt_labels[ignored_keep],
        gt_ttc=None if sample.gt_ttc is None else sample.gt_ttc[gt_keep],
        pred_ttc=None if sample.pred_ttc is None else sample.pred_ttc[pred_keep],
        ttc_covered=sample.ttc_covered,
    )


def clip_to_range(
    samples: list[Detection3DSample],
    metric_range: MetricRange,
) -> list[Detection3DSample]:
    """Clip the GT, the ignored GT and the predictions to a radial distance window.

    Args:
        samples: Accumulated per-frame samples.
        metric_range: Radial window in meters.

    Returns:
        New samples with boxes outside the window removed.
    """
    return [
        _slice_sample(
            sample,
            gt_keep=_distance_mask(
                sample.gt_boxes, metric_range.min_distance, metric_range.max_distance
            ),
            ignored_keep=_distance_mask(
                sample.ignored_gt_boxes, metric_range.min_distance, metric_range.max_distance
            ),
            pred_keep=_distance_mask(
                sample.pred_boxes, metric_range.min_distance, metric_range.max_distance
            ),
        )
        for sample in samples
    ]


def labels_to_evaluate(
    samples: list[Detection3DSample],
    class_names: tuple[str, ...] | None,
) -> list[int]:
    """All class indices when ``class_names`` is given, else only present labels.

    Args:
        samples: Accumulated per-frame samples.
        class_names: Class names in label order, or ``None``.

    Returns:
        The class indices to evaluate.
    """
    if class_names is not None:
        return list(range(len(class_names)))
    if not samples:
        return []
    labels = torch.unique(torch.cat([sample.gt_labels.reshape(-1) for sample in samples]))
    return [int(label) for label in labels.tolist() if int(label) >= 0]


class GreedyMatch(NamedTuple):
    """Result of one claim pass, aligned to the predictions in the order the matcher got them.

    Attributes:
        is_tp: Whether the prediction claimed a ground truth box the metrics count.
        matched_gt_index: Index of the claimed counted box, -1 for a prediction without one. Over
            several frames the index runs through the counted boxes of the frames in order.
        ignored: Whether the prediction claimed an ignored ground truth box instead, which
            leaves it out of the evaluation as neither a true nor a false positive.
    """

    is_tp: Bool[np.ndarray, " num_predictions"]
    matched_gt_index: Int64[np.ndarray, " num_predictions"]
    ignored: Bool[np.ndarray, " num_predictions"]


class _ClaimPool:
    """Ground truth boxes of one kind that the predictions claim, one prediction per box.

    A prediction claims only a box of its own frame. The pool keeps for every prediction its
    costs to the boxes of its frame, these boxes in ascending cost order and the flat index of
    the first of them, so a claim walks one short row and returns a flat box index.
    """

    __slots__ = ("_cost_rows", "_candidate_rows", "_offsets", "_box_is_claimed")

    def __init__(
        self, frame_costs: Sequence[Float[np.ndarray, "frame_predictions frame_boxes"]]
    ) -> None:
        """Order the boxes of every frame by cost, once for every threshold.

        Args:
            frame_costs: Per frame, the match cost of every prediction and box pair.
        """
        self._cost_rows: list[Float[np.ndarray, " frame_boxes"]] = []
        self._candidate_rows: list[list[int]] = []
        self._offsets: list[int] = []
        num_boxes = 0
        for costs in frame_costs:
            self._cost_rows.extend(costs)
            # The stable sort keeps the lowest index first among equal costs, the argmin tie rule
            self._candidate_rows.extend(np.argsort(costs, axis=1, kind="stable").tolist())
            self._offsets.extend([num_boxes] * costs.shape[0])
            num_boxes += costs.shape[1]
        self._box_is_claimed = np.zeros(num_boxes, dtype=bool)

    def release(self) -> None:
        """Free every box for the next claim pass."""
        self._box_is_claimed[:] = False

    def claim(self, pred_index: int, threshold: float) -> int:
        """Claim the nearest unclaimed box of the frame of a prediction within the threshold.

        Args:
            pred_index: Index of the prediction.
            threshold: Largest match cost.

        Returns:
            Flat index of the claimed box, -1 when no unclaimed box lies within the threshold.
        """
        costs = self._cost_rows[pred_index]
        offset = self._offsets[pred_index]
        # Past the threshold nothing later in the ascending order can match either
        for candidate in self._candidate_rows[pred_index]:
            if costs[candidate] > threshold:
                return -1
            flat = offset + candidate
            if not self._box_is_claimed[flat]:
                self._box_is_claimed[flat] = True
                return flat
        return -1


class GreedyMatcher:
    """Score-ordered greedy matching of predictions to counted and ignored ground truth boxes.

    In score order every prediction claims its nearest unclaimed counted box of its frame
    within the threshold. A prediction left without one claims its nearest unclaimed ignored
    box within the threshold instead, one prediction per box, so a duplicate stays a false
    positive. The costs, the candidate order and the score order are threshold independent, so
    they are built once here and :meth:`match` runs only the claim pass of its threshold.

    Attributes:
        score_order: Indices of the predictions by descending score, the order they claim in.
    """

    __slots__ = ("score_order", "_counted", "_ignored")

    def __init__(
        self,
        frame_costs: Sequence[Float[np.ndarray, "frame_predictions frame_gt_boxes"]],
        frame_ignored_costs: Sequence[Float[np.ndarray, "frame_predictions frame_ignored_boxes"]],
        pred_scores: Float[np.ndarray, " num_predictions"],
    ) -> None:
        """Prepare the claim order of the predictions and of the boxes they can claim.

        Args:
            frame_costs: Per frame, the match cost of every prediction and counted box pair.
            frame_ignored_costs: Per frame, the match cost of every prediction and ignored box
                pair.
            pred_scores: Confidences of the predictions of all frames, in frame order.
        """
        self.score_order: Int64[np.ndarray, " num_predictions"] = np.argsort(
            -pred_scores, kind="stable"
        )
        self._counted = _ClaimPool(frame_costs)
        self._ignored = _ClaimPool(frame_ignored_costs)

    @classmethod
    def from_centers(
        cls,
        gt_centers: Float[np.ndarray, "num_gt_boxes center_params"],
        ignored_centers: Float[np.ndarray, "num_ignored_boxes center_params"],
        pred_centers: Float[np.ndarray, "num_predictions center_params"],
        pred_scores: Float[np.ndarray, " num_predictions"],
    ) -> GreedyMatcher:
        """Build the matcher of one frame by BEV center distance.

        Args:
            gt_centers: Counted ground truth BEV centers ``(G, 2+)``.
            ignored_centers: Ignored ground truth BEV centers ``(I, 2+)``.
            pred_centers: Prediction BEV centers ``(P, 2+)``.
            pred_scores: Prediction confidences ``(P,)``.

        Returns:
            The matcher, its thresholds are center distances in meters.
        """
        return cls(
            [cost_center(pred_centers, gt_centers)],
            [cost_center(pred_centers, ignored_centers)],
            pred_scores,
        )

    def match(self, threshold: float) -> GreedyMatch:
        """Run the claim pass at one threshold.

        Args:
            threshold: Largest match cost of a claim.

        Returns:
            The match of every prediction.
        """
        num_predictions = self.score_order.shape[0]
        is_tp = np.zeros(num_predictions, dtype=bool)
        matched_gt_index = np.full(num_predictions, -1, dtype=np.int64)
        ignored = np.zeros(num_predictions, dtype=bool)
        self._counted.release()
        self._ignored.release()
        for pred_index in self.score_order.tolist():
            box = self._counted.claim(pred_index, threshold)
            if box >= 0:
                is_tp[pred_index] = True
                matched_gt_index[pred_index] = box
                continue
            ignored[pred_index] = self._ignored.claim(pred_index, threshold) >= 0
        return GreedyMatch(is_tp, matched_gt_index, ignored)


class PreparedLabel:
    """One class's boxes across all frames, flattened in global score order.

    Everything threshold-independent is done once here (masking, tensor to
    NumPy conversion, the per-frame cost matrices, and the global score sort),
    so :class:`Detection3DState` builds this once per label and matches every
    threshold against it. Per-frame boxes are concatenated in frame order and
    stably sorted by descending score. Greedy claims never cross frames, so
    the flat order matches per-frame greedy matching exactly. The ignored ground truth
    boxes of every frame are costed alongside, see :class:`GreedyMatcher`.
    """

    __slots__ = ("total_gt", "pred_boxes", "scores", "gt_flat", "_matcher")

    def __init__(self, samples: list[Detection3DSample], label: int, cost_fn: CostFunction) -> None:
        """Mask, convert and cost the label's boxes across all frames, in score order.

        Args:
            samples: Per-frame detection samples.
            label: Class index this preparation is for.
            cost_fn: ``cost_fn(pred_boxes, gt_boxes)`` returning the ``(P, G)`` cost matrix.
        """
        pred_chunks: list[np.ndarray] = []
        score_chunks: list[np.ndarray] = []
        cost_frames: list[Float64[np.ndarray, "frame_predictions frame_gt_boxes"]] = []
        ignored_cost_frames: list[Float64[np.ndarray, "frame_predictions frame_ignored_boxes"]] = []
        gt_frames: list[np.ndarray] = []
        self.total_gt = 0
        for sample in samples:
            gt_boxes = sample.gt_boxes[sample.gt_labels == label].numpy().astype(np.float64)
            ignored_boxes = (
                sample.ignored_gt_boxes[sample.ignored_gt_labels == label]
                .numpy()
                .astype(np.float64)
            )
            self.total_gt += int(gt_boxes.shape[0])
            pred_mask = sample.pred_labels == label
            if not bool(pred_mask.any()):
                continue
            pred_boxes = sample.pred_boxes[pred_mask].numpy().astype(np.float64)
            pred_chunks.append(pred_boxes)
            score_chunks.append(sample.pred_scores[pred_mask].numpy().astype(np.float64))
            cost_frames.append(cost_fn(pred_boxes, gt_boxes))  # (P, G)
            ignored_cost_frames.append(cost_fn(pred_boxes, ignored_boxes))  # (P, I)
            gt_frames.append(gt_boxes)

        if not pred_chunks:
            self.pred_boxes = np.zeros((0, 7), dtype=np.float64)
            self.scores = np.zeros(0, dtype=np.float64)
            self.gt_flat = np.zeros((0, 7), dtype=np.float64)
            self._matcher = GreedyMatcher([], [], self.scores)
            return

        scores = np.concatenate(score_chunks)
        self._matcher = GreedyMatcher(cost_frames, ignored_cost_frames, scores)
        order = self._matcher.score_order
        self.pred_boxes = np.concatenate(pred_chunks)[order]
        self.scores = scores[order]
        # The matcher counts a claimed box through the frames in order, straight into gt_flat
        self.gt_flat = np.concatenate(gt_frames)

    def match(self, threshold: float) -> MatchCurve:
        """Greedy matching at one threshold over the prepared, score-ordered boxes.

        The claim pass of :class:`GreedyMatcher` does the inherently sequential part against
        precomputed cost rows, a prediction that claims an ignored box leaves the curve. Every
        error channel is then computed vectorized over all matched pairs at once.

        Args:
            threshold: Maximum match cost in meters.

        Returns:
            The score-ordered match curve at ``threshold``, without the predictions on ignored
            boxes.
        """
        num_pred = self.scores.shape[0]
        match = self._matcher.match(threshold)
        order = self._matcher.score_order
        true_positive = match.is_tp[order]
        ignored = match.ignored[order]
        matched_flat_gt = match.matched_gt_index[order]

        heading_score = np.zeros(num_pred, dtype=np.float64)
        translation_error = np.full(num_pred, np.nan, dtype=np.float64)
        orientation_error = np.full(num_pred, np.nan, dtype=np.float64)
        scale_error = np.full(num_pred, np.nan, dtype=np.float64)
        velocity_error = np.full(num_pred, np.nan, dtype=np.float64)
        attribute_error = np.full(num_pred, np.nan, dtype=np.float64)
        corner_error = np.full(num_pred, np.nan, dtype=np.float64)
        nearest_surface = np.full(num_pred, np.nan, dtype=np.float64)
        matched = matched_flat_gt >= 0
        if matched.any():
            pred_boxes = self.pred_boxes[matched]
            gt_boxes = self.gt_flat[matched_flat_gt[matched]]
            translation_error[matched] = np.linalg.norm(pred_boxes[:, :2] - gt_boxes[:, :2], axis=1)
            orientation_error[matched] = _orientation_errors(pred_boxes, gt_boxes)
            scale_error[matched] = _scale_errors(pred_boxes, gt_boxes)
            velocity_error[matched] = _velocity_errors(pred_boxes, gt_boxes)
            # TODO: attribute errors are not evaluated, every match carries the neutral 1.0.
            attribute_error[matched] = 1.0
            heading_score[matched] = _heading_scores(orientation_error[matched])
            corner_error[matched] = corner_displacements(pred_boxes, gt_boxes)
            nearest_surface[matched] = nearest_surface_distances(
                pred_boxes
            ) - nearest_surface_distances(gt_boxes)

        counted = ~ignored
        return MatchCurve(
            total_gt=self.total_gt,
            scores=self.scores[counted],
            true_positive=true_positive[counted],
            false_positive=~true_positive[counted],
            heading_score=heading_score[counted],
            translation_error=translation_error[counted],
            orientation_error=orientation_error[counted],
            scale_error=scale_error[counted],
            velocity_error=velocity_error[counted],
            attribute_error=attribute_error[counted],
            corner_error=corner_error[counted],
            nearest_surface_error=nearest_surface[counted],
        )


def match_by_cost(
    samples: list[Detection3DSample],
    label: int,
    threshold: float,
    cost_fn: CostFunction,
) -> MatchCurve:
    """Greedy score-ordered matching for one class and threshold under ``cost_fn``.

    ``cost_fn(pred_boxes, gt_boxes)`` returns the ``(P, G)`` match-cost matrix. A
    prediction matches its lowest-cost unclaimed GT in its frame when that cost is
    within ``threshold``. Center distance reproduces the nuScenes behaviour,
    corner distance couples size and yaw into the match itself. One-threshold
    form of :class:`PreparedLabel`, which callers matching several thresholds
    should build once and reuse.

    Args:
        samples: Accumulated per-frame samples.
        label: Class label to match.
        threshold: Maximum match cost in meters.
        cost_fn: Cost function computing the ``(P, G)`` matrix.

    Returns:
        The score-ordered match curve.
    """
    return PreparedLabel(samples, label, cost_fn).match(threshold)


def curve_metrics(curve: MatchCurve) -> CurveMetrics:
    """AP, APH, max-F1 and the optimal-confidence operating point for a curve.

    Callers holding a :class:`Detection3DState` should use its memoized
    ``curve_metrics(label, threshold)`` instead of calling this repeatedly.

    Args:
        curve: Score-ordered match curve.

    Returns:
        The curve summary.
    """
    cumulative_fp = curve.cumulative_fp  # cumsum once, both curves share it
    precision, recall = _precision_recall(curve.cumulative_tp, cumulative_fp, curve.total_gt)
    ap = _interpolated_ap(precision, recall, curve.total_gt)

    heading_precision, heading_recall = _precision_recall(
        curve.cumulative_heading_tp, cumulative_fp, curve.total_gt
    )
    f1_scores = _f1_scores(precision, recall)
    optimal_index = _max_f1_index(f1_scores)

    if optimal_index >= 0:
        max_f1 = float(f1_scores[optimal_index])
        optimal_conf = float(curve.scores[optimal_index])
        optimal_recall = float(recall[optimal_index])
        optimal_precision = float(precision[optimal_index])
    else:
        max_f1 = optimal_conf = optimal_recall = optimal_precision = np.nan

    return CurveMetrics(
        ap=ap,
        aph=_interpolated_ap(heading_precision, heading_recall, curve.total_gt),
        max_f1=max_f1,
        optimal_conf=optimal_conf,
        optimal_index=optimal_index,
        optimal_recall=optimal_recall,
        optimal_precision=optimal_precision,
    )


def _precision_recall(
    cumulative_tp: Int[np.ndarray, " num_predictions"] | Float64[np.ndarray, " num_predictions"],
    cumulative_fp: Int[np.ndarray, " num_predictions"],
    total_gt: int,
) -> tuple[
    Float64[np.ndarray, " num_predictions"],
    Float64[np.ndarray, " num_predictions"],
]:
    denominator = cumulative_tp + cumulative_fp
    precision = np.divide(
        cumulative_tp,
        denominator,
        out=np.zeros_like(cumulative_tp, dtype=np.float64),
        where=denominator != 0.0,
    )
    recall = (
        cumulative_tp / float(total_gt)
        if total_gt > 0
        else np.zeros_like(cumulative_tp, dtype=np.float64)
    )
    return precision, recall


def _interpolated_ap(
    precision: Float64[np.ndarray, " num_predictions"],
    recall: Float64[np.ndarray, " num_predictions"],
    total_gt: int,
    min_recall: float = 0.1,
    min_precision: float = 0.1,
) -> float:
    # Without ground truth there is no recall, so the AP is undefined whatever was predicted.
    if total_gt == 0:
        return np.nan
    if precision.shape[0] == 0:
        return 0.0

    precision_envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall_grid = np.linspace(0.0, 1.0, 101)
    precision_interp = np.interp(recall_grid, recall, precision_envelope, right=0.0)
    first_index = int(round(100 * min_recall)) + 1
    filtered_precision = precision_interp[first_index:] - min_precision
    filtered_precision[filtered_precision < 0.0] = 0.0
    return float(np.mean(filtered_precision)) / (1.0 - min_precision)


def _f1_scores(
    precision: Float64[np.ndarray, " num_predictions"],
    recall: Float64[np.ndarray, " num_predictions"],
) -> Float64[np.ndarray, " num_predictions"]:
    denominator = precision + recall
    return np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float64),
        where=denominator != 0.0,
    )


def _max_f1_index(f1_scores: Float64[np.ndarray, " num_predictions"]) -> int:
    if f1_scores.shape[0] == 0 or np.all(np.isnan(f1_scores)):
        return -1
    return int(np.nanargmax(f1_scores))


def select_recall_tp_errors(curve: MatchCurve, recall_target: float) -> SelectedTpErrors:
    """Mean TP errors over the matches up to a recall target.

    Args:
        curve: Score-ordered match curve.
        recall_target: Recall level up to which matches are pooled.

    Returns:
        The mean TP errors over the selected matches.
    """
    effective_recall = (int(round(100 * recall_target)) + 1) / 100.0
    target_matches = int(np.floor(curve.total_gt * effective_recall))
    tp_indices = np.flatnonzero(curve.true_positive)[:target_matches]
    return _selected_error_values(curve, tp_indices)


def select_optimal_tp_errors(curve: MatchCurve, optimal_index: int) -> SelectedTpErrors:
    """Mean TP errors over the matches up to the optimal-F1 operating point.

    Args:
        curve: Score-ordered match curve.
        optimal_index: Index of the optimal-F1 operating point.

    Returns:
        The mean TP errors over the selected matches.
    """
    if optimal_index < 0:
        return _selected_error_values(curve, np.asarray([], dtype=np.int64))
    prefix_true_positive = curve.true_positive[: optimal_index + 1]
    tp_indices = np.flatnonzero(prefix_true_positive)
    return _selected_error_values(curve, tp_indices)


def _selected_error_values(
    curve: MatchCurve, tp_indices: Int64[np.ndarray, " num_selected"]
) -> SelectedTpErrors:
    errors = TpErrorSet(
        ate=_mean_or_one(curve.translation_error[tp_indices]),
        aoe=_mean_or_one(curve.orientation_error[tp_indices]),
        ase=_mean_or_one(curve.scale_error[tp_indices]),
        ave=_mean_or_one(curve.velocity_error[tp_indices]),
        aae=_mean_or_one(curve.attribute_error[tp_indices]),
    )
    return SelectedTpErrors(count=int(tp_indices.shape[0]), errors=errors)


def mean_tp_errors(error_sets: Sequence[TpErrorSet]) -> TpErrorSet:
    """Mean of each error across the given per-class error sets.

    Args:
        error_sets: Error sets selected per class.

    Returns:
        The mean of every error, NaN where no set holds a valid value.
    """
    return TpErrorSet(
        ate=mean_valid([errors.ate for errors in error_sets]),
        aoe=mean_valid([errors.aoe for errors in error_sets]),
        ase=mean_valid([errors.ase for errors in error_sets]),
        ave=mean_valid([errors.ave for errors in error_sets]),
        aae=mean_valid([errors.aae for errors in error_sets]),
    )


def nds(mean_ap: float, errors: TpErrorSet) -> float:
    """nuScenes detection score from mean AP and the mean TP errors.

    Args:
        mean_ap: Mean AP over classes and thresholds.
        errors: Mean TP errors.

    Returns:
        The detection score in ``[0, 1]``.
    """
    error_score = sum(max(0.0, 1.0 - value) for _, value in errors.named())
    return (5.0 * mean_ap + error_score) / 10.0


def _orientation_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    """Absolute yaw error wrapped to ``[0, pi]``, per matched pair."""
    diff = np.abs(pred_boxes[:, 6] - gt_boxes[:, 6])
    return np.abs((diff + pi) % (2.0 * pi) - pi)


def _heading_scores(
    orientation_errors: Float64[np.ndarray, " num_matches"],
) -> Float64[np.ndarray, " num_matches"]:
    return np.round(np.clip(1.0 - orientation_errors / pi, 0.0, 1.0), 10)


def _scale_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    """``1 - IoU`` of the aligned (center- and yaw-matched) 3D dimensions."""
    pred_dims = np.maximum(pred_boxes[:, 3:6], 0.0)
    gt_dims = np.maximum(gt_boxes[:, 3:6], 0.0)
    intersection = np.prod(np.minimum(pred_dims, gt_dims), axis=1)
    union = np.prod(pred_dims, axis=1) + np.prod(gt_dims, axis=1) - intersection
    errors = np.ones(pred_boxes.shape[0], dtype=np.float64)
    positive = union > 0.0
    errors[positive] = 1.0 - intersection[positive] / union[positive]
    return errors


def _velocity_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    if pred_boxes.shape[1] < 9 or gt_boxes.shape[1] < 9:
        return np.ones(pred_boxes.shape[0], dtype=np.float64)
    return np.linalg.norm(pred_boxes[:, 7:9] - gt_boxes[:, 7:9], axis=1)


def _mean_or_one(values: Float64[np.ndarray, " num_selected"]) -> float:
    valid = values[~np.isnan(values)]
    if valid.shape[0] == 0:
        return 1.0
    return float(np.mean(valid))


def mean_valid(values: list[float] | tuple[float, ...]) -> float:
    """Mean of the non-NaN values, or NaN when none are valid.

    Args:
        values: Values that may contain NaN.

    Returns:
        The mean of the valid values.
    """
    valid_values = [float(value) for value in values if not np.isnan(float(value))]
    if not valid_values:
        return np.nan
    return float(sum(valid_values) / len(valid_values))


@dataclass
class Detection3DState:
    """Synced detection state the suite hands to each metric.

    Attributes:
        samples: Per-frame samples (already GT-filtered, optionally range-clipped).
        class_names: Ordered class names for metric keys, or ``None`` to fall
            back to ``class_{label}`` tokens in every metric key.
        match_cost: Cost the matching pairs boxes by. Each metric asks for the match
            curves at whatever thresholds it needs.
    """

    samples: list[Detection3DSample]
    class_names: tuple[str, ...] | None
    match_cost: MatchCost = MatchCost.CENTER
    _curve_cache: dict[tuple[int, float], MatchCurve] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Prepared per-label boxes (masking, NumPy conversion, cost matrices) are
    # threshold-independent, so they are built once per label (PreparedLabel)
    # and every threshold's matching reuses them.
    _label_cache: dict[int, PreparedLabel] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _labels_cache: dict[bool, list[int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _metrics_cache: dict[tuple[int, float], CurveMetrics] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def labels(self, full: bool) -> list[int]:
        """Class labels to report, memoized because every component asks.

        Args:
            full: Report every configured class when true, otherwise only
                classes that actually have ground truth.

        Returns:
            The class indices to report.
        """
        cached = self._labels_cache.get(bool(full))
        if cached is None:
            cached = labels_to_evaluate(self.samples, self.class_names if full else None)
            self._labels_cache[bool(full)] = cached
        return cached

    def curve_metrics(self, label: int, threshold: float) -> CurveMetrics:
        """AP/APH/F1 summary of a match curve, memoized like the curve itself.

        Several components read the same summary (mAP, APH, NDS, TP errors), so
        the cumulative passes over every prediction of the class run once here.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized curve summary.
        """
        key = (label, float(threshold))
        metrics = self._metrics_cache.get(key)
        if metrics is None:
            metrics = curve_metrics(self.match_curve(label, threshold))
            self._metrics_cache[key] = metrics
        return metrics

    def match_curve(self, label: int, threshold: float) -> MatchCurve:
        """Return the score-ordered match curve for a class and threshold.

        Memoized, so the matching runs once per ``(label, threshold)`` and is
        shared by every metric that asks for it.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized match curve.
        """
        key = (label, float(threshold))
        curve = self._curve_cache.get(key)
        if curve is None:
            prepared = self._label_cache.get(label)
            if prepared is None:
                prepared = PreparedLabel(self.samples, label, cost_function(self.match_cost))
                self._label_cache[label] = prepared
            curve = prepared.match(threshold)
            self._curve_cache[key] = curve
        return curve
