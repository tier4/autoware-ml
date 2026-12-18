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


"""Writers of small T4dataset 1.0 channel files for the tests."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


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

    fields = [
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("z", pa.float32()),
        ("intensity", pa.uint8()),
    ]
    if with_ring:
        fields.append(("channel", pa.uint16()))
    schema = pa.schema(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(path, schema) as writer:
        for frame in frames:
            columns = [pa.array(frame[:, column], schema.field(column).type) for column in range(4)]
            if with_ring:
                columns.append(pa.array(frame[:, 4].astype(np.uint16), pa.uint16()))
            writer.write_table(pa.table(columns, schema=schema), row_group_size=max(len(frame), 1))


def write_point_label_file(path: Path, labels: list[list[int] | int]) -> None:
    """
    Write the point labels of a lidar channel the way the T4dataset 1.0 migration does: one row
    group per frame of the channel, the columns ``label`` and ``instance`` null on every point
    of a frame without labels.

    Args:
      path: Path of the Parquet file to write.
      labels: Per frame, the semantic label of every point, or the number of points of a frame
        without labels.
    """

    schema = pa.schema([("label", pa.uint8()), ("instance", pa.int16())])
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(path, schema) as writer:
        for frame_labels in labels:
            if isinstance(frame_labels, int):
                columns = [pa.nulls(frame_labels, field.type) for field in schema]
            else:
                # The migration of a 0.x scene, whose labels are semantic only, writes no object
                columns = [
                    pa.array(frame_labels, pa.uint8()),
                    pa.array([-1] * len(frame_labels), pa.int16()),
                ]
            writer.write_table(
                pa.table(columns, schema=schema), row_group_size=max(len(columns[0]), 1)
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

    import av  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", options={"video_track_timescale": "10"}) as container:
        stream = container.add_stream("libsvtav1", rate=10)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.time_base = Fraction(1, 10)
        stream.codec_context.gop_size = 1
        stream.codec_context.options = {
            "preset": "8",
            "crf": "20",
            "svtav1-params": "pred-struct=0",
        }
        for index, color in enumerate(colors_rgb):
            image = np.full((height, width, 3), color, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(format="yuv420p")
            frame.pts = index
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
