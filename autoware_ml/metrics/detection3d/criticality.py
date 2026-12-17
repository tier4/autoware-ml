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

"""Weighted average precision shared by the criticality metrics.

The reachability time-to-collision and its risk weight live in
:mod:`autoware_ml.metrics.geometry.reachability`, and the criticality metrics read a per-box
TTC the suite has already computed. The frame matching they share is
:class:`autoware_ml.metrics.detection3d.matching.GreedyMatcher`. This module holds only the
stateless weighted average precision, so it is tested without the suite.
"""

from __future__ import annotations

import numpy as np


def weighted_average_precision(
    weights: np.ndarray,
    is_tp: np.ndarray,
    scores: np.ndarray,
    total_gt_weight: float,
    min_recall: float = 0.1,
    min_precision: float = 0.1,
) -> float:
    """nuScenes-style interpolated AP with per-prediction weights.

    ``weights`` weighs each prediction's TP/FP contribution and ``total_gt_weight``
    is the summed weight of all ground truth (the recall denominator).

    Args:
        weights: Per-prediction weights, aligned with ``scores``.
        is_tp: Per-prediction TP flags.
        scores: Prediction confidences.
        total_gt_weight: Summed weight of all ground truth.
        min_recall: Recall region excluded from the AP integral.
        min_precision: Precision baseline subtracted before normalization.

    Returns:
        Normalized interpolated AP in ``[0, 1]``.
    """
    if total_gt_weight <= 0.0:
        return float("nan")
    if scores.shape[0] == 0:
        return 0.0
    order = np.argsort(-scores)
    tp_weight = np.where(is_tp[order], weights[order], 0.0)
    fp_weight = np.where(is_tp[order], 0.0, weights[order])
    cum_tp = np.cumsum(tp_weight)
    cum_fp = np.cumsum(fp_weight)
    denominator = cum_tp + cum_fp
    precision = np.divide(cum_tp, denominator, out=np.zeros_like(cum_tp), where=denominator != 0.0)
    recall = cum_tp / total_gt_weight
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall_grid = np.linspace(0.0, 1.0, 101)
    interpolated = np.interp(recall_grid, recall, envelope, right=0.0)
    first = int(round(100 * min_recall)) + 1
    filtered = interpolated[first:] - min_precision
    filtered[filtered < 0.0] = 0.0
    return float(np.mean(filtered)) / (1.0 - min_precision)
