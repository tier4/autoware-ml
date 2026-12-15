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

"""Attention between the Sparse4D instances."""

from __future__ import annotations


import torch
import torch.nn as nn
from jaxtyping import Bool, Float

from autoware_ml.models.common.layers.input_dtype import Linear, MultiheadAttention


class DecoupledInstanceAttention(nn.Module):
    """Instance attention with decoupled (concatenated) anchor embeddings.

    With key inputs it reads the temporal memory. It computes in the dtype of the instance
    features, the keys cast to it.
    """

    def __init__(self, embed_dims: int, num_heads: int, dropout: float) -> None:
        """Initialize the decoupled attention block.

        Args:
            embed_dims: Instance feature dimension.
            num_heads: Number of attention heads.
            dropout: Attention and residual dropout probability.
        """
        super().__init__()
        self.attn = MultiheadAttention(embed_dims * 2, num_heads, dropout=dropout)
        self.fc_value = Linear(embed_dims, embed_dims * 2, bias=False)
        self.fc_out = Linear(embed_dims * 2, embed_dims, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        key_feature: Float[torch.Tensor, "batch_size num_keys embed_dims"] | None = None,
        key_embed: Float[torch.Tensor, "batch_size num_keys embed_dims"] | None = None,
        attn_mask: Bool[torch.Tensor, "num_queries num_keys"] | None = None,
        key_padding_mask: Bool[torch.Tensor, "batch_size num_keys"] | None = None,
    ) -> Float[torch.Tensor, "batch_size num_queries embed_dims"]:
        """Attend with anchor position aware queries and keys.

        Args:
            instance_feature: Query instance features ``(B, N, C)``.
            anchor_embed: Query anchor embeddings ``(B, N, C)``.
            key_feature: Optional key and value instance features ``(B, K, C)``.
            key_embed: Optional key anchor embeddings ``(B, K, C)``.
            attn_mask: Optional boolean mask ``(N, K)`` where ``True`` blocks
                attention, the denoising isolation mask of training steps.
            key_padding_mask: Optional boolean mask ``(B, K)`` where ``True`` hides a key from
                every query of its row.

        Returns:
            Updated instance features ``(B, N, C)``.
        """
        dtype = instance_feature.dtype
        tokens = torch.cat([instance_feature, anchor_embed.to(dtype)], dim=-1)
        if key_feature is None:
            key_tokens = tokens
            value = self.fc_value(instance_feature)
        else:
            key_feature = key_feature.to(dtype)
            key_tokens = torch.cat([key_feature, key_embed.to(dtype)], dim=-1)
            value = self.fc_value(key_feature)
        attended = self.attn(
            tokens, key_tokens, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        return self.fc_out(tokens + self.dropout(attended))
