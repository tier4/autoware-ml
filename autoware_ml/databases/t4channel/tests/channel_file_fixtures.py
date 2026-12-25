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

"""Writers of small T4dataset 1.0 channel files for the tests, on the writers of t4-devkit."""

from pathlib import Path

import numpy as np
from t4_devkit.common.io import save_point_labels, save_pointcloud, save_video

# Columns the T4dataset 1.0 migration writes for a 0.x frame of five features
_LIDAR_FIELDS = (
    ("x", "float32"),
    ("y", "float32"),
    ("z", "float32"),
    ("intensity", "uint8"),
    ("channel", "uint16"),
)


def random_channel_frame(rng: np.random.Generator, num_points: int) -> np.ndarray:
    """
    Build a lidar frame as the 0.x float32 matrix (x, y, z, intensity, ring).

    Args:
      rng: Random generator.
      num_points: Number of points of the frame.

    Returns:
      np.ndarray: float32 (num_points, 5) points, intensity and ring holding whole numbers.
    """

    points = np.empty((num_points, 5), dtype=np.float32)
    points[:, :3] = rng.uniform(-120, 120, (num_points, 3)).astype(np.float32)
    points[:, 3] = rng.integers(0, 256, num_points)
    points[:, 4] = rng.integers(0, 128, num_points)
    return points


def write_channel_file(path: Path, frames: list[np.ndarray], with_ring: bool = True) -> None:
    """
    Write lidar frames the way the T4dataset 1.0 migration does: one row group per frame,
    intensity as uint8, the ring as the ``channel`` column.

    Args:
      path: Path of the Parquet file to write.
      frames: Frames as float32 (num_points, 5) matrices.
      with_ring: Whether to write the ring column, which the migration drops when the lidar
        driver recorded none.
    """

    fields = _LIDAR_FIELDS if with_ring else _LIDAR_FIELDS[:4]
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pointcloud(
        path,
        [
            {name: frame[:, column].astype(dtype) for column, (name, dtype) in enumerate(fields)}
            for frame in frames
        ],
        fields,
    )


def write_point_label_file(path: Path, labels: list[list[int] | int]) -> None:
    """
    Write the point labels of a lidar channel the way the T4dataset 1.0 migration does: one row
    group per frame of the channel, null on every point of a frame without labels.

    Args:
      path: Path of the Parquet file to write.
      labels: Per frame, the semantic label of every point, or the number of points of a frame
        without labels.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    save_point_labels(
        path,
        [
            frame if isinstance(frame, int) else {"label": np.asarray(frame, dtype=np.uint8)}
            for frame in labels
        ],
    )


def write_channel_video(
    path: Path, colors_rgb: list[tuple[int, int, int]], width: int = 64, height: int = 48
) -> None:
    """
    Write a camera channel video the way the T4dataset 1.0 migration does: AV1 at a constant
    frame rate, every frame a keyframe. Each frame is one flat color.

    Args:
      path: Path of the video to write.
      colors_rgb: Color of every frame.
      width: Frame width in pixels.
      height: Frame height in pixels.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    save_video(
        path,
        [np.full((height, width, 3), color, dtype=np.uint8) for color in colors_rgb],
        frame_rate=10,
    )
