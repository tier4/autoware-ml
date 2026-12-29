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

"""Query blocks of a polyline map head: anchor embedding, keypoints and refinement.

A polyline anchor holds the BEV points of one element in meters, flattened to
``(x_0, y_0, x_1, y_1, ...)`` (Sun et al., SparseDrive, 2024).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.refinement import Refinement
from autoware_ml.models.detection3d.heads.sparse4d.layers import rotate_2d, linear_relu_ln


class SparsePolylineEncoder(nn.Module):
    """Embed polyline anchors into positional features, in fp32 with autocast off as the boxes."""

    def __init__(self, embed_dims: int, num_points: int) -> None:
        """Initialize the encoder.

        Args:
            embed_dims: Output embedding dimension.
            num_points: Points of every polyline.
        """
        super().__init__()
        self.pos_fc = nn.Sequential(*linear_relu_ln(embed_dims, 1, 2, 2 * num_points))

    def forward(
        self, anchor: Float[torch.Tensor, "*batch polyline_dims"]
    ) -> Float[torch.Tensor, "*batch embed_dims"]:
        """Encode anchors ``(..., 2 * num_points)`` into embeddings ``(..., C)``."""
        with torch.autocast(anchor.device.type, enabled=False):
            return self.pos_fc(anchor.float())


class SparsePolylineKeyPointsGenerator(nn.Module):
    """Place learned keypoints around every polyline point at fixed heights above the ground.

    The keypoints are fp32, as those of the detection head.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        num_points: int,
        fix_heights: Sequence[float],
        num_learnable_pts: int,
    ) -> None:
        """Initialize the generator.

        Args:
            embed_dims: Instance feature dimension driving the offsets.
            num_points: Points of every polyline.
            fix_heights: Heights of the keypoint layers in the frame.
            num_learnable_pts: Keypoints per polyline point and height.

        Raises:
            ValueError: If there is no height or no keypoint per point.
        """
        super().__init__()
        if not fix_heights or num_learnable_pts < 1:
            raise ValueError(
                f"Polyline keypoints need heights and learnable points, got {fix_heights} and "
                f"{num_learnable_pts}."
            )
        self.num_points = num_points
        self.num_learnable_pts = num_learnable_pts
        self.register_buffer(
            "fix_heights", torch.tensor(list(fix_heights), dtype=torch.float32), persistent=False
        )
        self.num_pts = num_points * len(fix_heights) * num_learnable_pts
        self.learnable_fc = nn.Linear(embed_dims, self.num_pts * 2)
        nn.init.xavier_uniform_(self.learnable_fc.weight)
        nn.init.zeros_(self.learnable_fc.bias)

    def forward(
        self,
        anchor: Float[torch.Tensor, "batch_size num_anchor polyline_dims"],
        instance_feature: Float[torch.Tensor, "batch_size num_anchor embed_dims"],
    ) -> Float[torch.Tensor, "batch_size num_anchor num_pts 3"]:
        """Generate keypoints ``(B, N, P, 3)`` from anchors ``(B, N, 2 * num_points)``."""
        batch_size, num_anchor = anchor.shape[:2]
        num_heights = self.fix_heights.shape[0]
        # The offsets are metric, bf16 would round them to decimeters at the edge of the map
        with torch.autocast(anchor.device.type, enabled=False):
            offsets = self.learnable_fc(instance_feature.float()).reshape(
                batch_size, num_anchor, self.num_points, num_heights, self.num_learnable_pts, 2
            )
        points = anchor.float().reshape(batch_size, num_anchor, self.num_points, 1, 1, 2) + offsets
        heights = self.fix_heights[:, None, None].expand(num_heights, self.num_learnable_pts, 1)
        key_points = torch.cat([points, heights.expand(*points.shape[:-1], 1)], dim=-1)
        return key_points.flatten(2, 4)


# Region units let 100 m lines grow from 8 m anchors, an eighth keeps a unit step near an anchor
OFFSET_REGION_SHARE = 1.0 / 8.0


class SparsePolylineRefinementModule(nn.Module):
    """Refine polyline anchors and classify them.

    The layers run in the dtype of the instance features, the polylines and the logits are fp32.
    """

    def __init__(
        self, *, embed_dims: int, num_points: int, num_classes: int, roi: Sequence[float]
    ) -> None:
        """Initialize the module.

        Args:
            embed_dims: Instance feature dimension.
            num_points: Points of every polyline.
            num_classes: Number of map classes.
            roi: Mapped region ``(x_min, y_min, x_max, y_max)`` the offsets scale to, so a line
                stretches across the region in steps the optimizer takes as fast as box offsets.
        """
        super().__init__()
        x_min, y_min, x_max, y_max = (float(value) for value in roi)
        self.offset_scale: Float[torch.Tensor, " polyline_dims"]
        self.register_buffer(
            "offset_scale",
            torch.tensor([x_max - x_min, y_max - y_min]).repeat(num_points) * OFFSET_REGION_SHARE,
            persistent=False,
        )
        self.refine_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2, embed_dims),
            nn.Linear(embed_dims, 2 * num_points),
        )
        self.cls_layers = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2, embed_dims),
            nn.Linear(embed_dims, num_classes),
        )
        nn.init.constant_(self.cls_layers[-1].bias, -math.log((1.0 - 0.01) / 0.01))

    def forward(
        self,
        instance_feature: Float[torch.Tensor, "batch_size num_anchor embed_dims"],
        anchor: Float[torch.Tensor, "batch_size num_anchor polyline_dims"],
        anchor_embed: Float[torch.Tensor, "batch_size num_anchor embed_dims"],
        time_interval: Float[torch.Tensor, " batch_size"],
    ) -> Refinement:
        """Refine anchors and classify the instances.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Polyline anchors ``(B, N, 2 * num_points)``.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            time_interval: Frame gaps ``(B,)`` in seconds, unused, map elements stand still.

        Returns:
            Refined anchors ``(B, N, 2 * num_points)``, class logits ``(B, N, num_classes)`` and
            no quality.
        """
        delta = self.refine_layers(instance_feature + anchor_embed).float()
        return Refinement(
            anchor=anchor + delta * self.offset_scale,
            cls_logits=self.cls_layers(instance_feature).float(),
            quality=None,
        )


class PolylineInstanceBank(InstanceBank):
    """Instance bank of polyline anchors, which move between frames with the frame alone."""

    def __init__(self, *, num_points: int, **kwargs: object) -> None:
        """Initialize the bank.

        Args:
            num_points: Points of every polyline, the anchors are ``(num_anchor, 2 * num_points)``.
            **kwargs: Remaining arguments of :class:`InstanceBank`.
        """
        super().__init__(anchor_dim=2 * num_points, **kwargs)
        self.num_points = num_points

    @staticmethod
    def project_anchor(
        anchor: Float[torch.Tensor, "batch_size num_instances polyline_dims"],
        time_interval: Float[torch.Tensor, " batch_size"],
        transform: Float[torch.Tensor, "batch_size 4 4"],
    ) -> Float[torch.Tensor, "batch_size num_instances polyline_dims"]:
        """Move cached polylines into the current frame, map elements stand still.

        Args:
            anchor: Cached polylines ``(B, K, 2 * num_points)``.
            time_interval: Frame gaps ``(B,)`` in seconds, unused.
            transform: Frame to frame transforms ``(B, 4, 4)``.

        Returns:
            The polylines in the current frame.
        """
        # Products and sums keep the warp exact under TF32, a 16-bit warp drifts by decimetres
        # at 50 m
        points = anchor.unflatten(-1, (-1, 2))
        moved = rotate_2d(points.flatten(1, 2), transform[:, :2, :2]).unflatten(
            1, points.shape[1:3]
        )
        return (moved + transform[:, None, None, :2, 3]).flatten(-2)
