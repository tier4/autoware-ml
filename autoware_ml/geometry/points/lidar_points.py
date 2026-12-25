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

"""
This class provides a class for LiDAR point cloud data structures.

Note that the code is modified from:
https://github.com/open-mmlab/mmdetection3d/blob/main/mmdet3d/structures/points/lidar_points.py
"""

from __future__ import annotations

from collections.abc import Sequence

from jaxtyping import Float32, Int64
from torch import Tensor

from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.types.geometry import PointFieldIndex, PointFeatureName
from autoware_ml.types.spatial import BEVDirection


class LiDARPoints(BasePoints):
    """
    LiDAR point cloud data structure that extends the BasePoints class to support LiDAR-specific
    functionalities.
    """

    def __init__(
        self,
        points: Float32[Tensor, "num_points num_point_features"],
        point_feature_names: Sequence[PointFeatureName],
        timestamp: float,
        timestamp_difference_dim: int = -1,
        source_indices: Int64[Tensor, " num_points"] | None = None,
        source_names: Sequence[str] = (),
    ) -> None:
        """
        Initialize the LiDARPoints instance.

        Args:
            points: A tensor of shape (num_points, num_point_features) representing the point cloud data.
            point_feature_names: A sequence of PointFeatureName representing the names of the features for each point.
            timestamp: A float representing the timestamp of the point cloud data in seconds.
            timestamp_difference_dim: Dimension index of the timestamp difference feature, ``-1``
                when the points carry none.
            source_indices: Index into ``source_names`` of the lidar of each point, None when
                the points carry no source, see ``BasePoints``.
            source_names: Channel names of the lidar sources the indices refer to.
        """
        super().__init__(
            points=points,
            point_feature_names=point_feature_names,
            timestamp=timestamp,
            timestamp_difference_dim=timestamp_difference_dim,
            source_indices=source_indices,
            source_names=source_names,
        )

    def flip_bev(self, bev_direction: BEVDirection) -> None:
        """Flip the points along given BEV direction.

        Args:
            bev_direction (BEVDirection): Flip direction (horizontal or vertical).
        """
        if bev_direction == BEVDirection.HORIZONTAL:
            self._points[:, PointFieldIndex.Y.value] = -self._points[:, PointFieldIndex.Y.value]
        elif bev_direction == BEVDirection.VERTICAL:
            self._points[:, PointFieldIndex.X.value] = -self._points[:, PointFieldIndex.X.value]
        else:
            raise ValueError(f"Invalid BEV direction: {bev_direction}")
