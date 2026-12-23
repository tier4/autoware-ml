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

"""LiDAR point cloud sample, its lidar sources and its batch."""

from __future__ import annotations

from typing import NamedTuple
from collections.abc import Sequence

from jaxtyping import Float32, Int32, Int64
import torch
from torch import Tensor

from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame


class PointCloudGTBatch(NamedTuple):
    """Named tuple to represent pointcloud features in a batch size with their batch indices."""

    points: Float32[
        Tensor, "batch_size*num_points num_features"
    ]  # (B*P, number of features for each point)
    # (B*P, ), batch indices for each point
    batch_indices: Int32[Tensor, " batch_size*num_points"]
    # Number of samples collated into this batch. Fixed by the number of collated samples, so it
    # stays correct even when the trailing samples carry zero points and are absent from
    # batch_indices.
    batch_size: int
    # Column of the time lag feature, -1 when the points carry none
    timestamp_difference_dim: int

    @staticmethod
    def collate_gt_samples(
        point_gt_samples: Sequence[BasePoints],
    ) -> PointCloudGTBatch | None:
        """
        Collate a sequence of points (BasePoints) into a single PointCloudGTBatch.

        Args:
          point_gt_samples: Sequence of points (BasePoints) to be collated.

        Returns:
          PointCloudGTBatch: Collated point cloud GT batch.

        Raises:
          ValueError: If the samples carry the time lag in different columns.
        """
        if len(point_gt_samples) == 0:
            return None
        timestamp_difference_dims = {sample.timestamp_difference_dim for sample in point_gt_samples}
        if len(timestamp_difference_dims) != 1:
            raise ValueError(
                "All samples of a batch must have the time lag in the same column, got "
                f"{sorted(timestamp_difference_dims)}."
            )

        # Concatenate all points from the sequence of point_gt_samples
        points = torch.cat([sample.points for sample in point_gt_samples], dim=0)

        # Convert it to (0, 0, 0, 1, 1, 1, 2, 2, 2, ...) for each point in the batch
        batch_indices = torch.cat(
            [
                torch.full(
                    (point.points.shape[0],), i, dtype=torch.int32, device=point.points.device
                )
                for i, point in enumerate(point_gt_samples)
            ],
            dim=0,
        )

        if points.shape[0] != batch_indices.shape[0]:
            raise ValueError(
                "Mismatch between number of points and batch indices. "
                f"Points shape: {points.shape}, Batch indices shape: {batch_indices.shape}"
            )

        return PointCloudGTBatch(
            points=points,
            batch_indices=batch_indices,
            batch_size=len(point_gt_samples),
            timestamp_difference_dim=point_gt_samples[0].timestamp_difference_dim,
        )

    def sample_point_counts(self) -> Int64[Tensor, " batch_size"]:
        """
        Count the points of every sample of the batch.

        Returns:
          Int64[Tensor, " batch_size"]: Number of points of every sample, zero for a sample
            without points.
        """
        return torch.bincount(self.batch_indices.long(), minlength=self.batch_size)

    def split_points(self) -> list[Float32[Tensor, "num_points num_features"]]:
        """
        Split the concatenated points into the points of every sample.

        Returns:
          list: Points of every sample of the batch.
        """
        return list(torch.split(self.points, self.sample_point_counts().tolist()))

    def to_device(self, device: torch.device) -> PointCloudGTBatch:
        """
        Move the PointCloudGTBatch to the specified device.

        Args:
          device: The target device to move the batch to.

        Returns:
          PointCloudGTBatch: The batch moved to the specified device.
        """
        return PointCloudGTBatch(
            points=self.points.to(device),
            batch_indices=self.batch_indices.to(device),
            batch_size=self.batch_size,
            timestamp_difference_dim=self.timestamp_difference_dim,
        )


class LidarSourceView(NamedTuple):
    """
    One lidar source inside a point cloud that merges several lidars.

    Attributes:
      point_index_begin: Index of the first point of the source in the merged cloud.
      num_points: Number of consecutive points the source contributes.
      sensor_to_frame_matrix: Transformation matrix from the source sensor to the frame of the
        merged cloud.
    """

    point_index_begin: int
    num_points: int
    sensor_to_frame_matrix: Float32[Tensor, "4 4"]


class LiDARPointCloudSample(NamedTuple):
    """
    Named tuple to represent a single row of LiDAR point cloud data,
    which contains the dataset record for the LiDAR point cloud task.
    """

    point_cloud_path: str
    timestamp: float
    # Number of float32 features stored per point in the file, declared by the database
    num_features: int
    # Intensity of the strongest return in the file, declared by the database
    intensity_scale: float
    # Transformation matrix from LiDAR sensor frame to ego pose of this LiDAR sensor frame
    sensor_to_ego_pose_matrix: Float32[Tensor, "4 4"]  # (4, 4)
    # Transformation matrix from ego pose of this LiDAR sensor frame to global frame
    lidar_to_ego_pose_to_global_matrix: Float32[Tensor, "4 4"]  # (4, 4)
    # Transformation matrix from the main lidar sensor to other lidar sweeps at this frame
    lidar_sensor_to_lidar_sweep_matrix: Float32[Tensor, "4 4"]  # (4, 4)
    # Location of the frame in the t4pack file of its channel, None when the scene has no pack
    t4pack_frame: T4PackFrame | None = None
    # Lidar source to serve from a merged cloud, None to serve the whole file
    source_view: LidarSourceView | None = None


def reanchor_lidar_frames(
    frames: Sequence[LiDARPointCloudSample], anchor_index: int
) -> list[LiDARPointCloudSample]:
    """Make one stored lidar frame of a record its current frame.

    Every stored frame carries its transform from the record's own frame, ``M_j``, so each is
    re-expressed from the new current frame ``k`` as ``M_j @ inv(M_k)``, computed in float64.
    The new current frame gets the exact identity, which ``LoadPointsFromFile`` leaves alone.
    Timestamps are kept.

    Args:
      frames: Stored lidar frames of a record, the record's own frame first.
      anchor_index: Position of the frame that becomes the current frame.

    Returns:
      list[LiDARPointCloudSample]: The new current frame first, then the other frames in their
        order, each with its transform from the new current frame.
    """
    anchor = frames[anchor_index]
    from_anchor = torch.linalg.inv(anchor.lidar_sensor_to_lidar_sweep_matrix.to(torch.float64))
    return [
        anchor._replace(
            lidar_sensor_to_lidar_sweep_matrix=torch.eye(
                4, dtype=anchor.lidar_sensor_to_lidar_sweep_matrix.dtype
            )
        )
    ] + [
        frame._replace(
            lidar_sensor_to_lidar_sweep_matrix=(
                frame.lidar_sensor_to_lidar_sweep_matrix.to(torch.float64) @ from_anchor
            ).to(frame.lidar_sensor_to_lidar_sweep_matrix.dtype)
        )
        for index, frame in enumerate(frames)
        if index != anchor_index
    ]
