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

"""Encoder of the Sparse4D anchor boxes into instance embeddings."""

from __future__ import annotations


import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.common.layers.input_dtype import resolve_dtype
from autoware_ml.models.detection3d.task_modules.bbox_coders import NormalizedBox3DChannel
from autoware_ml.models.detection3d.heads.sparse4d.layers import linear_relu_ln


class SparseBox3DEncoder(nn.Module):
    """Embed anchor states into positional features.

    The positions embed in fp32, bf16 steps 0.5 m beyond 64 m. The other fields and the output
    run in the compute dtype.
    """

    def __init__(self, embed_dims: int, compute_dtype: str = "bfloat16") -> None:
        """Initialize the anchor encoder.

        Args:
            embed_dims: Output embedding dimension.
            compute_dtype: Dtype of the embedding, a torch dtype name.
        """
        super().__init__()
        self.compute_dtype = resolve_dtype(compute_dtype)
        self.pos_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 3))
        self.size_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 3))
        self.yaw_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 2))
        self.vel_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 2))
        self.output_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, embed_dims))

    def forward(
        self, anchor: Float[torch.Tensor, "*batch anchor_dim"]
    ) -> Float[torch.Tensor, "*batch embed_dims"]:
        """Encode anchors ``(..., 10)`` into embeddings ``(..., C)``."""
        pos_feat = self.pos_fc(
            anchor[..., NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1].float()
        )
        fields = anchor.to(self.compute_dtype)
        size_feat = self.size_fc(
            fields[..., NormalizedBox3DChannel.LOG_LENGTH : NormalizedBox3DChannel.LOG_HEIGHT + 1]
        )
        yaw_feat = self.yaw_fc(
            fields[..., NormalizedBox3DChannel.SIN_YAW : NormalizedBox3DChannel.COS_YAW + 1]
        )
        vel_feat = self.vel_fc(
            fields[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
        )
        return self.output_fc((pos_feat + size_feat + yaw_feat + vel_feat).to(self.compute_dtype))
