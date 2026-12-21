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

"""Sparse4D feature sampling at the keypoints of the anchors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator

# Levels of one feature source, a subclass of KeypointAggregation samples exactly one type
LevelT = TypeVar("LevelT", SparseLevel, BEVLevel)


def _group_softmax(
    logits: Float[torch.Tensor, "batch_size num_queries num_weights"], num_samples: int
) -> Float[torch.Tensor, "batch_size num_queries num_samples num_groups"]:
    """Softmax over the samples of every feature group, ``(B, N, S * G)`` to ``(B, N, S, G)``."""
    batch_size, num_queries = logits.shape[:2]
    return logits.reshape(batch_size, num_queries, num_samples, -1).softmax(dim=-2)


def _keypoint_dropout(
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
    drop: float,
    training: bool,
) -> Float[torch.Tensor, "batch_size num_queries num_samples num_groups"]:
    """Drop whole samples of the aggregation weights in training and rescale the rest."""
    if not training or drop == 0.0:
        return weights
    mask = torch.rand_like(weights[..., :1]) > drop
    return weights * mask / (1.0 - drop)


class KeypointAggregation(nn.Module, ABC, Generic[LevelT]):
    """Sample one feature source at the keypoints with learned weights and project the sum.

    The weights normalize over the levels and the keypoints of every feature group, and whole
    samples drop in training. The weights, the keypoints and the sampled features are fp32.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        channels: int,
        num_groups: int,
        num_levels: int,
        num_points: int,
        attn_drop: float = 0.0,
    ) -> None:
        """Initialize the keypoint aggregation.

        Args:
            embed_dims: Instance feature dimension.
            channels: Feature dimension of the sampled levels.
            num_groups: Number of feature groups sharing one weight.
            num_levels: Number of sampled levels.
            num_points: Keypoints per instance.
            attn_drop: Probability of dropping whole samples in training.

        Raises:
            ValueError: If the channels do not split into the groups.
        """
        super().__init__()
        if channels % num_groups != 0:
            raise ValueError(f"channels {channels} not divisible by num_groups {num_groups}.")
        self.num_levels = num_levels
        self.num_samples: int = num_levels * num_points
        self.attn_drop = attn_drop
        self.weights_fc = nn.Linear(embed_dims, num_groups * self.num_samples)
        self.output_proj = nn.Linear(channels, embed_dims)
        nn.init.zeros_(self.weights_fc.weight)
        nn.init.zeros_(self.weights_fc.bias)

    def forward(
        self,
        query: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        levels: Sequence[LevelT],
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Aggregate the samples of the keypoints into instance features.

        Args:
            query: Instance features with the anchor embedding ``(B, N, C)``.
            key_points: Metric keypoints ``(B, N, P, 3)``.
            levels: Sampled levels, finest first.

        Returns:
            Sampled features of the instances ``(B, N, C)``.

        Raises:
            ValueError: If the number of levels does not match the aggregation.
        """
        if len(levels) != self.num_levels:
            raise ValueError(
                f"{type(self).__name__} samples {self.num_levels} levels, got {len(levels)}."
            )
        weights = _keypoint_dropout(
            _group_softmax(self.weights_fc(query).float(), self.num_samples),
            self.attn_drop,
            self.training,
        )
        return self.output_proj(self._aggregate(key_points, weights, levels))

    @abstractmethod
    def _aggregate(
        self,
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
        levels: Sequence[LevelT],
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Weighted sum of the samples of every keypoint over the levels."""


class KeypointFeatureAggregation(nn.Module):
    """Sample lidar features at the keypoints of the anchors and add them to the instances.

    Every aggregation samples one feature source at the same keypoints, the block adds their
    projected samples.
    """

    def __init__(
        self,
        *,
        kps_generator: SparseBox3DKeyPointsGenerator,
        aggregations: Sequence[KeypointAggregation],
        proj_drop: float = 0.0,
    ) -> None:
        """Initialize the keypoint feature aggregation.

        Args:
            kps_generator: Shared keypoint generator.
            aggregations: Sampling of every feature source at the keypoints.
            proj_drop: Dropout on the aggregated features.

        Raises:
            ValueError: If the block samples no feature source.
        """
        super().__init__()
        if not aggregations:
            raise ValueError("The block samples at least one feature source.")
        self.kps_generator = kps_generator
        self.aggregations = nn.ModuleList(aggregations)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        sources: Sequence[Sequence[SparseLevel] | Sequence[BEVLevel]],
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Aggregate lidar features into the instance features.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            sources: Levels of every feature source, in the order of the aggregations.

        Returns:
            Updated instance features ``(B, N, C)``.
        """
        key_points = self.kps_generator(anchor, instance_feature)
        query = instance_feature + anchor_embed
        samples = [
            aggregation(query, key_points, levels)
            for aggregation, levels in zip(self.aggregations, sources, strict=True)
        ]
        return instance_feature + self.proj_drop(sum(samples[1:], samples[0]))
