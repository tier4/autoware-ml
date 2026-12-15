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

"""One to one matching of predicted polylines to map elements, invariant to the point order.

An open element matches in either direction, a closed ring from any start point in either
direction (Liao et al., MapTR, 2023). Coordinates are compared normalized to the mapped region.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64
from scipy.optimize import linear_sum_assignment

from autoware_ml.dataclasses.batch.online_map import OnlineMapGTBatch
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.utils.device_constant import device_constant


def normalize_polylines(
    points: Float[torch.Tensor, "*batch 2"], roi: Sequence[float]
) -> Float[torch.Tensor, "*batch 2"]:
    """Map points of the region ``(x_min, y_min, x_max, y_max)`` to the unit square.

    Args:
        points: Points ``(..., 2)``.
        roi: The mapped region.

    Returns:
        The normalized points.
    """
    x_min, y_min, x_max, y_max = roi
    origin = device_constant((x_min, y_min), points.dtype, points.device)
    extent = device_constant((x_max - x_min, y_max - y_min), points.dtype, points.device)
    return (points - origin) / extent


def point_orders(
    points: Float[torch.Tensor, "num_elements num_points 2"],
    closed: Bool[torch.Tensor, " num_elements"],
) -> tuple[
    Float[torch.Tensor, "num_elements num_orders num_points 2"],
    Bool[torch.Tensor, "num_elements num_orders"],
]:
    """Every point order an element matches in.

    Args:
        points: Points of every element ``(M, N, 2)``, a closed ring repeating its first point
            last.
        closed: Whether every element is a closed ring ``(M,)``.

    Returns:
        Orders ``(M, 2 * (N - 1), N, 2)`` and whether each order applies ``(M, 2 * (N - 1))``:
        both directions of an open element, every start of a ring in both directions.
    """
    num_elements, num_points = points.shape[:2]
    ring = points[:, :-1]
    starts = torch.arange(num_points - 1, device=points.device)
    index = (starts[:, None] + starts[None, :]) % (num_points - 1)
    forward = ring[:, index]
    backward = ring.flip(1)[:, index]
    rolled = torch.cat([forward, backward], dim=1)
    rolled = torch.cat([rolled, rolled[:, :, :1]], dim=2)
    open_orders = torch.cat([points[:, None], points.flip(1)[:, None], rolled[:, 2:]], dim=1)
    orders = torch.where(closed[:, None, None, None], rolled, open_orders)
    valid = closed[:, None] | (torch.arange(2 * (num_points - 1), device=points.device) < 2)
    return orders, valid.expand(num_elements, -1)


def polyline_cost(
    pred: Float[torch.Tensor, "*batch num_queries num_points 2"],
    orders: Float[torch.Tensor, "*batch num_elements num_orders num_points 2"],
    valid: Bool[torch.Tensor, "*batch num_elements num_orders"],
    beta: float,
) -> tuple[
    Float[torch.Tensor, "*batch num_queries num_elements"],
    Int64[torch.Tensor, "*batch num_queries num_elements"],
]:
    """Smooth L1 distance of every prediction to every element in its closest order.

    Args:
        pred: Normalized predicted points ``(..., Q, N, 2)``.
        orders: Normalized point orders of the elements ``(..., M, P, N, 2)``.
        valid: Whether each order applies ``(..., M, P)``.
        beta: Smooth L1 transition point.

    Returns:
        Mean per point distance ``(..., Q, M)`` and the closest order ``(..., Q, M)``.
    """
    pairs = (*pred.shape[:-2], *orders.shape[-4:])
    distance = (
        F.smooth_l1_loss(
            pred[..., None, None, :, :].expand(pairs),
            orders[..., None, :, :, :, :].expand(pairs),
            reduction="none",
            beta=beta,
        )
        .sum(dim=-1)
        .mean(dim=-1)
    )
    distance = distance.masked_fill(~valid[..., None, :, :], torch.finfo(distance.dtype).max)
    return distance.min(dim=-1)


@dataclass(frozen=True)
class PolylineTargets:
    """Targets of one decoder layer.

    Attributes:
        cls_targets: One hot class of every query, zeros for background ``(B, Q, C)``.
        point_targets: Normalized element points in the matched order ``(B, Q, N, 2)``.
        matched: Whether a query is matched ``(B, Q)``.
        num_pos: Number of matched queries.
    """

    cls_targets: Float[torch.Tensor, "batch_size num_queries num_classes"]
    point_targets: Float[torch.Tensor, "batch_size num_queries num_points 2"]
    matched: Bool[torch.Tensor, "batch_size num_queries"]
    num_pos: int


def assign_polylines(
    cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
    pred_points: Float[torch.Tensor, "batch_size num_queries num_points 2"],
    ground_truth: OnlineMapGTBatch,
    roi: Sequence[float],
    cls_cost: ClassificationCost,
    line_cost_weight: float,
    beta: float,
) -> PolylineTargets:
    """Hungarian match the queries of one layer to the elements of every sample.

    Args:
        cls_logits: Class logits ``(B, Q, C)``.
        pred_points: Predicted points ``(B, Q, N, 2)`` in meters.
        ground_truth: Elements of the batch in meters.
        roi: Mapped region the coordinates are normalized to.
        cls_cost: Focal classification cost.
        line_cost_weight: Weight of the line distance in the cost.
        beta: Smooth L1 transition point of the line distance.

    Returns:
        The targets of the layer.
    """
    batch_size, num_queries, num_classes = cls_logits.shape
    device = cls_logits.device
    pred = normalize_polylines(pred_points.detach().float(), roi)
    gt_points = normalize_polylines(ground_truth.points.float(), roi)
    valid_gt = ground_truth.labels >= 0
    class_cost = cls_cost(cls_logits.detach().float(), ground_truth.labels, valid_gt)
    # The cost of every padded element, so the GPU work needs no per sample element count
    orders, order_valid = point_orders(gt_points.flatten(0, 1), ground_truth.closed.flatten(0, 1))
    orders = orders.unflatten(0, gt_points.shape[:2])
    order_valid = order_valid.unflatten(0, gt_points.shape[:2])
    line_cost, best_order = polyline_cost(pred, orders, order_valid, beta)
    cost = class_cost + line_cost_weight * line_cost
    # The matching runs on the host. One copy per batch, not per sample, so the host waits for the
    # GPU once.
    host_cost = cost.cpu().numpy()
    host_valid = valid_gt.cpu().numpy()
    empty = np.zeros(0, dtype=np.int64)
    matched_samples, matched_queries, matched_elements = [empty], [empty], [empty]
    for sample in range(batch_size):
        elements = np.flatnonzero(host_valid[sample])
        sample_cost = host_cost[sample][:, elements]
        if not np.isfinite(sample_cost).all():
            raise ValueError("The map matching cost is not finite, the predictions diverged.")
        rows, columns = linear_sum_assignment(sample_cost)
        matched_samples.append(np.full(rows.shape[0], sample))
        matched_queries.append(rows)
        matched_elements.append(elements[columns])
    # One copy back, then the targets of the whole batch are written at once
    matches = (matched_samples, matched_queries, matched_elements)
    samples, queries, elements = torch.from_numpy(
        np.stack([np.concatenate(indices) for indices in matches])
    ).to(device)
    cls_targets = cls_logits.new_zeros((batch_size, num_queries, num_classes), dtype=torch.float32)
    cls_targets[samples, queries, ground_truth.labels[samples, elements]] = 1.0
    point_targets = pred.new_zeros(pred.shape)
    point_targets[samples, queries] = orders[
        samples, elements, best_order[samples, queries, elements]
    ]
    matched = torch.zeros((batch_size, num_queries), dtype=torch.bool, device=device)
    matched[samples, queries] = True
    num_pos = int(queries.shape[0])
    return PolylineTargets(
        cls_targets=cls_targets,
        point_targets=point_targets,
        matched=matched,
        num_pos=num_pos,
    )
