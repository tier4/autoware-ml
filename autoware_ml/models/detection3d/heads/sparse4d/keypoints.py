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

"""Keypoints of the Sparse4D anchors the aggregation samples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.detection3d.task_modules.bbox_coders import NormalizedBox3DChannel


class KeyPointsGenerator(Protocol):
    """Keypoints a decoder block samples around the anchors of its queries."""

    num_pts: int

    def __call__(
        self,
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
    ) -> Float[torch.Tensor, "batch_size num_queries num_points 3"]:
        """Metric keypoints of every query."""
        ...


# Keypoints of a box: its center and the centers of its six faces
BOX3D_FIX_SCALE = (
    (0.0, 0.0, 0.0),
    (0.45, 0.0, 0.0),
    (-0.45, 0.0, 0.0),
    (0.0, 0.45, 0.0),
    (0.0, -0.45, 0.0),
    (0.0, 0.0, 0.45),
    (0.0, 0.0, -0.45),
)


class SparseBox3DKeyPointsGenerator(nn.Module):
    """Generate 3D keypoints from anchors in the shared metric frame.

    The keypoints are fp32, 16-bit metres would blur far keypoints.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        num_learnable_pts: int,
        fix_scale: Sequence[Sequence[float]] = BOX3D_FIX_SCALE,
    ) -> None:
        """Initialize the keypoint generator.

        Args:
            embed_dims: Instance feature dimension driving the learnable offsets.
            num_learnable_pts: Number of keypoints the instance feature places.
            fix_scale: Fixed keypoint offsets as fractions of the box size.

        Raises:
            ValueError: If the fixed offsets are not 3D points.
        """
        super().__init__()
        fix_scale_tensor = torch.tensor(fix_scale, dtype=torch.float32)
        if fix_scale_tensor.ndim != 2 or fix_scale_tensor.shape[1] != 3:
            raise ValueError(f"fix_scale must be (P, 3), got {tuple(fix_scale_tensor.shape)}.")
        self.fix_scale: Float[torch.Tensor, "num_fixed_points 3"]
        self.register_buffer("fix_scale", fix_scale_tensor, persistent=False)
        self.num_learnable_pts = num_learnable_pts
        self.num_pts: int = fix_scale_tensor.shape[0] + num_learnable_pts
        if num_learnable_pts > 0:
            self.learnable_fc = nn.Linear(embed_dims, num_learnable_pts * 3)

    def forward(
        self,
        anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"],
    ) -> Float[torch.Tensor, "batch_size num_queries num_points 3"]:
        """Generate keypoints ``(B, N, P, 3)`` from anchors ``(B, N, 10)``."""
        anchor = anchor.float()
        batch_size, num_queries = anchor.shape[:2]
        size = anchor[
            ..., None, NormalizedBox3DChannel.LOG_LENGTH : NormalizedBox3DChannel.LOG_HEIGHT + 1
        ].exp()
        key_points = self.fix_scale * size
        if self.num_learnable_pts > 0:
            learnable_scale = (
                self.learnable_fc(instance_feature)
                .float()
                .reshape(batch_size, num_queries, self.num_learnable_pts, 3)
                .sigmoid()
                - 0.5
            )
            key_points = torch.cat([key_points, learnable_scale * size], dim=-2)

        sin_yaw = anchor[..., NormalizedBox3DChannel.SIN_YAW, None]
        cos_yaw = anchor[..., NormalizedBox3DChannel.COS_YAW, None]
        x, y, z = key_points.unbind(dim=-1)
        key_points = torch.stack([cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y, z], dim=-1)
        return (
            key_points + anchor[..., None, NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1]
        )
