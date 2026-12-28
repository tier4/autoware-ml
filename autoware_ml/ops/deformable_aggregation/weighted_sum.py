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

"""Weighted sum of the level samples per feature group, shared by the deformable aggregations."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float


def group_weighted_sum(
    features: Sequence[Float[torch.Tensor, "batch_size num_queries num_points channels"]],
    weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
) -> Float[torch.Tensor, "batch_size num_queries num_groups group_channels"]:
    """Sum the samples of every level and keypoint with their weights, per feature group.

    A group weights its own contiguous block of ``C / G`` channels.

    Args:
        features: Samples of every level at the keypoints ``(B, N, P, C)``, in the level order of
            ``weights``.
        weights: Sampling weights ``(B, N, L * P, G)``, level major.

    Returns:
        Weighted sum of every group ``(B, N, G, C / G)``.
    """
    batch_size, num_queries, num_samples, num_groups = weights.shape
    channels = features[0].shape[-1]
    grouped = torch.cat(list(features), dim=2).reshape(
        batch_size, num_queries, num_samples, num_groups, channels // num_groups
    )
    return (grouped * weights[..., None]).sum(dim=2)
