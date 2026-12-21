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

"""Decoder blocks of the Sparse4D head."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from jaxtyping import Bool, Float
from pydantic import BaseModel, ConfigDict, Field

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.models.detection3d.heads.sparse4d.instance_attention import (
    DecoupledInstanceAttention,
)
from autoware_ml.models.detection3d.heads.sparse4d.refinement import Refinement


class Sparse4DDecoderConfig(BaseModel):
    """Settings of the decoder blocks of a Sparse4D head.

    Attributes:
        num_decoder: Number of decoder blocks, at least two. The temporal instances join the
            queries after block 0, which reorders them, and the outputs and the cached state
            follow the order of the last block.
        num_heads: Attention heads of the instance attention.
        num_groups: Feature groups of the deformable aggregation.
        feedforward_channels: Hidden width of the FFN blocks.
        dropout: Dropout probability in the attention and FFN blocks.
        fix_scale: Fixed keypoint offsets as fractions of the box size.
        num_learnable_pts: Keypoints per anchor that the instance feature places.
        attn_drop: Keypoint dropout of the aggregation in training.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_decoder: int = Field(default=6, ge=2)
    num_heads: int = 8
    num_groups: int = 8
    feedforward_channels: int = 512
    dropout: float = 0.1
    fix_scale: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.45, 0.0, 0.0),
        (-0.45, 0.0, 0.0),
        (0.0, 0.45, 0.0),
        (0.0, -0.45, 0.0),
        (0.0, 0.0, 0.45),
        (0.0, 0.0, -0.45),
    )
    num_learnable_pts: int = 6
    attn_drop: float = 0.15


class Sparse4DDecoderBlock(nn.Module):
    """One decoder block of a Sparse4D head.

    A block after the first attends to the temporal memory and to the other queries. Every block
    then samples the encoder at keypoints of its anchors, runs an FFN and refines the anchors.
    """

    def __init__(
        self,
        embed_dims: int,
        config: Sparse4DDecoderConfig,
        deformable: nn.Module,
        refine: nn.Module,
        attends: bool,
    ) -> None:
        """Initialize the block.

        Args:
            embed_dims: Instance feature dimension.
            config: Settings of the decoder blocks.
            deformable: Keypoint sampling of the block.
            refine: Refinement of the block.
            attends: Whether the block attends to the temporal memory and the other queries, every
                block but the first.
        """
        super().__init__()
        self.temp_gnn = (
            DecoupledInstanceAttention(embed_dims, config.num_heads, config.dropout)
            if attends
            else None
        )
        self.temp_gnn_norm = nn.LayerNorm(embed_dims) if attends else None
        self.gnn = (
            DecoupledInstanceAttention(embed_dims, config.num_heads, config.dropout)
            if attends
            else None
        )
        self.gnn_norm = nn.LayerNorm(embed_dims) if attends else None
        self.deformable = deformable
        self.deformable_norm = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, config.feedforward_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_channels, embed_dims),
            nn.Dropout(config.dropout),
        )
        self.ffn_norm = nn.LayerNorm(embed_dims)
        self.refine = refine

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        temp_feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"],
        temp_anchor_embed: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"],
        levels: Sequence[SparseLevel],
        bev_levels: Sequence[BEVLevel],
        time_interval: Float[torch.Tensor, " batch_size"],
        attn_mask: Bool[torch.Tensor, "num_queries num_queries"] | None = None,
        key_padding_mask: Bool[torch.Tensor, "batch_size num_queries"] | None = None,
    ) -> tuple[Float[torch.Tensor, "batch_size num_queries embed_dims"], Refinement]:
        """Update the instance features and refine the anchors.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchors ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            temp_feature: Features of the temporal memory ``(B, K, C)``.
            temp_anchor_embed: Anchor embeddings of the temporal memory ``(B, K, C)``.
            levels: Sampled stages with their voxel lookup.
            bev_levels: BEV maps of a head with a BEV branch.
            time_interval: Frame gaps ``(B,)`` in seconds.
            attn_mask: Mask of the query attention, True blocks.
            key_padding_mask: Queries no query attends to ``(B, N)``.

        Returns:
            The updated instance features and the refinement of the anchors.
        """
        if self.temp_gnn is not None:
            instance_feature = self.temp_gnn_norm(
                self.temp_gnn(instance_feature, anchor_embed, temp_feature, temp_anchor_embed)
            )
            instance_feature = self.gnn_norm(
                self.gnn(
                    instance_feature,
                    anchor_embed,
                    attn_mask=attn_mask,
                    key_padding_mask=key_padding_mask,
                )
            )
        instance_feature = self.deformable_norm(
            self.deformable(instance_feature, anchor, anchor_embed, levels, bev_levels)
        )
        instance_feature = self.ffn_norm(instance_feature + self.ffn(instance_feature))
        return instance_feature, self.refine(instance_feature, anchor, anchor_embed, time_interval)
