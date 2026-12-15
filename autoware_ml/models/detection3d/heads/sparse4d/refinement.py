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

"""Refinement of the Sparse4D anchors with their classification and quality."""

from __future__ import annotations

import math
from enum import IntEnum
from typing import NamedTuple

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.common.layers.input_dtype import Linear
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.models.detection3d.heads.sparse4d.layers import linear_relu_ln


class QualityChannel(IntEnum):
    """Channel of the quality estimate of a query.

    Attributes:
        CENTERNESS: Logit of how close the box center lies to its ground truth.
        YAWNESS: Logit of the heading pointing the way of its ground truth.
    """

    CENTERNESS = 0
    YAWNESS = 1


class Refinement(NamedTuple):
    """Outputs of one refinement block.

    Attributes:
        anchor: Refined anchors.
        cls_logits: Class logits.
        quality: Centerness and yawness logits.
    """

    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"]
    quality: Float[torch.Tensor, "batch_size num_queries 2"]


class SparseBox3DRefinementModule(nn.Module):
    """Refine anchor states, classify instances and estimate the box quality.

    The layers run in the dtype of the instance features, the anchors and every output are fp32.
    """

    def __init__(self, *, embed_dims: int, num_classes: int) -> None:
        """Initialize the refinement module.

        Args:
            embed_dims: Instance feature dimension.
            num_classes: Number of detection classes.
        """
        super().__init__()
        self.refine_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2, embed_dims),
            Linear(embed_dims, NORMALIZED_BOX3D_DIM),
        )
        self.cls_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2, embed_dims),
            Linear(embed_dims, num_classes),
        )
        self.quality_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2, embed_dims),
            Linear(embed_dims, len(QualityChannel)),
        )
        cls_bias = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.cls_layers[-1].bias, cls_bias)

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        anchor_embed: Float[torch.Tensor, "batch_size num_queries embed_dims"],
        time_interval: Float[torch.Tensor, " batch_size"],
    ) -> Refinement:
        """Refine anchors, classify instances and estimate their quality.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            time_interval: Time intervals of the samples ``(B,)`` in seconds.

        Returns:
            The refined anchors, the class logits and the centerness and yawness logits.
        """
        feature = instance_feature + anchor_embed
        delta = self.refine_layers(feature).float()
        refined = anchor + delta
        velocity = (
            delta[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
            / time_interval[:, None, None]
            + anchor[..., NormalizedBox3DChannel.VELOCITY_X : NormalizedBox3DChannel.VELOCITY_Y + 1]
        )
        return Refinement(
            anchor=torch.cat([refined[..., : NormalizedBox3DChannel.VELOCITY_X], velocity], dim=-1),
            cls_logits=self.cls_layers(instance_feature).float(),
            quality=self.quality_layers(feature).float(),
        )
