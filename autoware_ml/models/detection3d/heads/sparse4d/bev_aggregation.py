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

"""Sparse4D feature sampling at the keypoints from the BEV maps."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import (
    bev_deformable_aggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import KeypointAggregation


# TODO(amadeuszsz): Move the BEV aggregation op from ops into this module.
class BEVKeypointAggregation(KeypointAggregation[BEVLevel]):
    """Sample dense BEV maps at the keypoints' (x, y), the height of a keypoint is not read."""

    def _aggregate(
        self,
        key_points: Float[torch.Tensor, "batch_size num_queries num_points 3"],
        weights: Float[torch.Tensor, "batch_size num_queries num_samples num_groups"],
        levels: Sequence[BEVLevel],
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Weighted sum of the bilinear BEV samples."""
        return bev_deformable_aggregation(key_points, weights, levels)
