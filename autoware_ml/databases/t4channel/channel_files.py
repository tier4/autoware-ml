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

"""Readers of the lidar and camera frames of a T4 scene, on the readers of t4-devkit.

T4dataset 1.0 stores every frame of a sensor channel in one file, which a dataset record
addresses by the path of the file and the index of the frame: a Parquet file per lidar
channel, a Parquet file for its point labels and a video per camera channel. t4-devkit reads
them. What is added here is the float32 point matrix of the 0.x point file, which everything
downstream of loading expects, and the t4pack file of a 0.x channel.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float32, UInt8
from t4_devkit.common.io import V0_BIN_FIELDS, load_image, load_point_labels, load_pointcloud

from autoware_ml.databases.t4pack.t4pack import T4Pack
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame

# T4dataset 1.0 names the ring of a point its channel. The 0.x converter writes -1 on every
# point when the lidar driver records no ring; the migration to 1.0 drops such a column, and
# the matrix gets it back.
RING_COLUMN = "channel"
RING_NOT_RECORDED = -1.0


def is_channel_file(path: str) -> bool:
    """
    Whether a path names the Parquet file of a lidar channel, not the file of one frame.

    Args:
      path: Path of the points or of the point labels of a lidar frame.

    Returns:
      bool: True for the file holding every frame of the channel.
    """

    return path.endswith(".parquet")


def read_channel_frame(
    path: str, frame_index: int, num_features: int
) -> Float32[np.ndarray, "num_points num_features"]:
    """
    Read one frame of a lidar channel file as the float32 point matrix of the 0.x layout.

    Args:
      path: Absolute path of the channel file.
      frame_index: Index of the frame.
      num_features: Number of leading columns of the 0.x layout to return.

    Returns:
      Float32[np.ndarray, "num_points num_features"]: Raw point matrix.

    Raises:
      ValueError: If the 0.x layout has no matrix of that many features, or the frame lacks
        one of its columns. Only an absent ring is filled, with the value the 0.x files carry
        for a ring that was not recorded.
    """

    if not 0 < num_features <= len(V0_BIN_FIELDS):
        raise ValueError(f"A point matrix has 1 to {len(V0_BIN_FIELDS)} features.")
    wanted = V0_BIN_FIELDS[:num_features]
    columns = load_pointcloud(path, frame_index=frame_index, columns=wanted)
    missing = [name for name in wanted if name not in columns and name != RING_COLUMN]
    if missing:
        raise ValueError(
            f"{path}: frame {frame_index} has no column {missing} for a {num_features} feature "
            "matrix."
        )
    points = np.empty((len(columns[wanted[0]]), num_features), np.float32)
    for position, name in enumerate(wanted):
        points[:, position] = columns.get(name, RING_NOT_RECORDED)
    return points


def read_lidar_points(
    path: str,
    num_features: int,
    frame_index: int | None = None,
    t4pack_frame: T4PackFrame | None = None,
) -> Float32[np.ndarray, "num_points num_features"]:
    """
    Read the points of one lidar frame from wherever its record places them.

    Args:
      path: Absolute path of the ``.pcd.bin`` file of the frame, which need not exist when
        the frame is in a pack, or of the Parquet file of its channel.
      num_features: Number of features of the point matrix.
      frame_index: Index of the frame in the Parquet file of its channel, None for a frame
        stored on its own.
      t4pack_frame: Location of the frame in the t4pack file of its channel, None to read the
        ``.pcd.bin`` file.

    Returns:
      Float32[np.ndarray, "num_points num_features"]: The points with every stored feature.
    """

    if frame_index is not None:
        return read_channel_frame(path, frame_index, num_features)
    if t4pack_frame is not None:
        return T4Pack.from_point_cloud_path(path).read_frame(t4pack_frame, num_features)
    return np.fromfile(path, dtype=np.float32).reshape(-1, num_features)


def read_point_labels(path: str, frame_index: int) -> UInt8[np.ndarray, " num_points"]:
    """
    Read the semantic label of every point of one frame from the point label file of a channel.

    Args:
      path: Absolute path of the point label file.
      frame_index: Index of the frame, which the lidar file and the label file share.

    Returns:
      UInt8[np.ndarray, " num_points"]: Category index per point, in the order of the points.

    Raises:
      ValueError: If the frame has no labels.
    """

    labels = load_point_labels(path, frame_index=frame_index)
    if labels is None:
        raise ValueError(f"{path}: frame {frame_index} has no point labels.")
    return labels["label"]


def read_video_frame(path: str, frame_index: int) -> UInt8[np.ndarray, "height width 3"]:
    """
    Read one frame of a camera channel video as an 8 bit RGB image.

    Args:
      path: Absolute path of the channel video.
      frame_index: Index of the frame.

    Returns:
      UInt8[np.ndarray, "height width 3"]: RGB image in height, width, channels layout.

    Raises:
      ValueError: If the video stores more than 8 bits per channel.
    """

    image = load_image(path, frame_index=frame_index)
    if image.dtype != np.uint8:
        raise ValueError(f"{path}: only 8 bit video is supported.")
    return image


__all__ = [
    "is_channel_file",
    "read_channel_frame",
    "read_lidar_points",
    "read_point_labels",
    "read_video_frame",
]
