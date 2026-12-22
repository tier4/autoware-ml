# Copyright (c) Horizon Robotics. All rights reserved.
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

"""One to one matching of the Sparse4D queries to the ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Float32, Int64

from autoware_ml.models.detection3d.task_modules.assigners import hungarian_match_host
from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.ground_truth_encoder import (
    MatchingGroundTruth,
)


class Sparse4DTargets(NamedTuple):
    """Training targets of one decoder layer from Hungarian matching.

    Attributes:
        cls_targets: One-hot class targets.
        box_targets: Anchor state targets, read for the matched queries only.
        matched: Whether every query is matched to a box.
        assigned_instance: Instance id of the box every query is matched to, -1 for background.
        num_pos: Number of matched queries.
    """

    cls_targets: Float[torch.Tensor, "batch_size num_queries num_classes"]
    box_targets: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    matched: Bool[torch.Tensor, "batch_size num_queries"]
    assigned_instance: Int64[torch.Tensor, "batch_size num_queries"]
    num_pos: int


class SampleMatch(NamedTuple):
    """Matched query and box pairs of one sample.

    Attributes:
        queries: Index of every matched query.
        boxes: Index of the box every matched query is matched to.
    """

    queries: Int64[np.ndarray, " num_matches"]
    boxes: Int64[np.ndarray, " num_matches"]


class Sparse4DAssigner(nn.Module):
    """Match the queries of one decoder layer to the ground truth one to one.

    A leading temporal slot that follows an instance keeps that instance as its target, or gets
    background when the instance is gone. The other queries are Hungarian matched to the instances
    no slot follows, by the classification cost plus the weighted L1 distance of the anchors.
    """

    def __init__(
        self,
        cls_cost_weight: float = 2.0,
        box_cost_weight: float = 0.25,
        match_reg_weights: Sequence[float] = (2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Initialize the assigner.

        Args:
            cls_cost_weight: Classification cost weight.
            box_cost_weight: Regression cost weight.
            match_reg_weights: Weight of every anchor channel in the regression cost.

        Raises:
            ValueError: If the weights do not cover the anchor channels.
        """
        super().__init__()
        if len(match_reg_weights) != NORMALIZED_BOX3D_DIM:
            raise ValueError(
                f"match_reg_weights needs {NORMALIZED_BOX3D_DIM} entries, got "
                f"{len(match_reg_weights)}."
            )
        self.cls_cost = ClassificationCost(weight=cls_cost_weight)
        self.box_cost_weight = box_cost_weight
        self.match_reg_weights: Float[torch.Tensor, " anchor_dim"]
        self.register_buffer(
            "match_reg_weights",
            torch.tensor(list(match_reg_weights), dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def cost(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        ground_truth: MatchingGroundTruth,
    ) -> Float32[torch.Tensor, "batch_size num_queries max_num_gt_boxes"]:
        """Matching cost of every query against every ground truth box of its sample.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            ground_truth: Padded ground truth of the batch.

        Returns:
            Classification plus weighted box cost ``(B, N, M)``, padded boxes included, which the
            matching never reads.
        """
        cls_cost = self.cls_cost(cls_logits.float(), ground_truth.labels, ground_truth.labels >= 0)
        box_delta = pred_anchor.float()[:, :, None] - ground_truth.anchor[:, None]
        box_cost = (box_delta.abs() * self.match_reg_weights).sum(dim=-1)
        return cls_cost + self.box_cost_weight * box_cost

    @staticmethod
    def match_sample(
        cost: Float32[np.ndarray, "num_queries num_gt_boxes"],
        instance_ids: Int64[np.ndarray, " num_gt_boxes"],
        slot_owners: Int64[np.ndarray, " num_temp_instances"] | None,
    ) -> SampleMatch:
        """Match the queries of one sample, the followed slots first.

        Args:
            cost: Matching cost of every query against every box of the sample.
            instance_ids: Instance id of every box.
            slot_owners: Instance each leading temporal slot follows, -1 for a free slot, or None
                to match every query freely.

        Returns:
            The matched query and box pairs.

        Raises:
            ValueError: If the matching cost is not finite.
        """
        if not np.isfinite(cost).all():
            raise ValueError("The matching cost is not finite, the predictions diverged.")
        num_queries, num_gt = cost.shape
        free_query = np.ones(num_queries, dtype=bool)
        free_box = np.ones(num_gt, dtype=bool)
        followed_query = np.zeros(0, dtype=np.int64)
        followed_box = np.zeros(0, dtype=np.int64)
        if slot_owners is not None:
            # Instance ids are unique in a frame, so every slot follows at most one box. A free
            # slot, owner -1, follows none, even a box whose instance id is -1.
            follows = (slot_owners[:, None] == instance_ids[None, :]) & (slot_owners[:, None] >= 0)
            followed_query, followed_box = np.nonzero(follows)
            free_query[: slot_owners.shape[0]] = slot_owners < 0
            free_box[followed_box] = False
        free_queries = np.flatnonzero(free_query)
        free_boxes = np.flatnonzero(free_box)
        matched_query, matched_box = hungarian_match_host(cost[free_queries][:, free_boxes])
        return SampleMatch(
            queries=np.concatenate([followed_query, free_queries[matched_query]]),
            boxes=np.concatenate([followed_box, free_boxes[matched_box]]),
        )

    def forward(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        ground_truth: MatchingGroundTruth,
        slot_owners: Int64[np.ndarray, "batch_size num_temp_instances"] | None,
    ) -> Sparse4DTargets:
        """Match the predictions of one layer and write the targets of the batch.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            ground_truth: Padded ground truth of the batch.
            slot_owners: Instance each leading temporal slot follows ``(B, K)`` on the host, -1
                for free slots, or None to match every query freely.

        Returns:
            Stacked classification and regression targets.

        Raises:
            ValueError: If the matching cost is not finite.
        """
        # The matching runs on the host. One copy of the costs of the batch, so the host waits for
        # the GPU once per layer.
        host_cost = self.cost(cls_logits, pred_anchor, ground_truth).cpu().numpy()
        matches = [
            self.match_sample(
                host_cost[sample_index, :, :num_gt],
                sample_ids,
                None if slot_owners is None else slot_owners[sample_index],
            )
            for sample_index, (num_gt, sample_ids) in enumerate(
                zip(ground_truth.num_boxes, ground_truth.instance_ids, strict=True)
            )
        ]
        return self.write_targets(cls_logits, matches, ground_truth)

    @staticmethod
    def write_targets(
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        matches: Sequence[SampleMatch],
        ground_truth: MatchingGroundTruth,
    ) -> Sparse4DTargets:
        """Write the targets of the matched pairs of every sample at once.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``, they give the target shapes.
            matches: Matched pairs of every sample.
            ground_truth: Padded ground truth of the batch.

        Returns:
            Stacked classification and regression targets.
        """
        batch_size, num_queries, num_classes = cls_logits.shape
        device = cls_logits.device
        # One copy back of the pairs of every sample, then the targets of the batch in one write
        empty = np.zeros(0, dtype=np.int64)
        columns = (
            [
                np.full(match.queries.shape[0], index, dtype=np.int64)
                for index, match in enumerate(matches)
            ],
            [match.queries for match in matches],
            [match.boxes for match in matches],
            [
                sample_ids[match.boxes]
                for match, sample_ids in zip(matches, ground_truth.instance_ids, strict=True)
            ],
        )
        sample_indices, query_indices, box_indices, instance = torch.from_numpy(
            np.stack([np.concatenate([empty] + column) for column in columns])
        ).to(device)
        cls_targets = torch.zeros((batch_size, num_queries, num_classes), device=device)
        box_targets = torch.zeros((batch_size, num_queries, NORMALIZED_BOX3D_DIM), device=device)
        matched = torch.zeros((batch_size, num_queries), dtype=torch.bool, device=device)
        assigned_instance = torch.full(
            (batch_size, num_queries), -1, dtype=torch.long, device=device
        )
        labels = ground_truth.labels[sample_indices, box_indices]
        cls_targets[sample_indices, query_indices, labels] = 1.0
        box_targets[sample_indices, query_indices] = ground_truth.anchor[
            sample_indices, box_indices
        ]
        matched[sample_indices, query_indices] = True
        assigned_instance[sample_indices, query_indices] = instance
        return Sparse4DTargets(
            cls_targets=cls_targets,
            box_targets=box_targets,
            matched=matched,
            assigned_instance=assigned_instance,
            num_pos=int(query_indices.shape[0]),
        )
