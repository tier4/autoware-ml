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

"""Tracking frames of boxes on the x axis for the tests of the tracking metrics."""

from __future__ import annotations

import numpy as np

from autoware_ml.metrics.tracking3d.structures import TrackingFrame


def bev_centers(xs: list[float], ys: list[float] | None = None) -> np.ndarray:
    """BEV centers, on the x axis by default."""
    centers = np.zeros((len(xs), 2))
    centers[:, 0] = xs
    if ys is not None:
        centers[:, 1] = ys
    return centers


def tracking_frame(
    gt_x: list[float],
    gt_ids: list[int],
    pred_x: list[float],
    pred_ids: list[int],
    gt_labels: list[int] | None = None,
    pred_labels: list[int] | None = None,
    pred_scores: list[float] | None = None,
    ignored_x: list[float] | None = None,
    ignored_labels: list[int] | None = None,
    pred_y: list[float] | None = None,
) -> TrackingFrame:
    """One frame of boxes on the x axis, class 0, a 0.9 score and no ignored box by default."""
    ignored_x = ignored_x or []
    return TrackingFrame(
        gt_xy=bev_centers(gt_x),
        gt_labels=np.array(gt_labels or [0 for _ in gt_x], dtype=np.int64),
        gt_ids=np.array(gt_ids, dtype=np.int64),
        pred_xy=bev_centers(pred_x, pred_y),
        pred_labels=np.array(pred_labels or [0 for _ in pred_x], dtype=np.int64),
        pred_ids=np.array(pred_ids, dtype=np.int64),
        pred_scores=np.array(pred_scores or [0.9 for _ in pred_x], dtype=np.float64),
        ignored_xy=bev_centers(ignored_x),
        ignored_labels=np.array(ignored_labels or [0 for _ in ignored_x], dtype=np.int64),
    )
