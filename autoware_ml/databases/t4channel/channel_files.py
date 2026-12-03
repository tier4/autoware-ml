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

"""Readers of the T4dataset 1.0 channel files.

T4dataset 1.0 stores every frame of a sensor channel in one file: a Parquet file with one row
group per lidar frame, and an AV1 video with one keyframe per camera frame. A dataset record
addresses a frame by the path of the channel file and the index of the frame inside it.

The lidar file names its columns, where the 0.x point file is a headerless float32 matrix.
The readers here rebuild that matrix, so everything downstream of loading sees the same
points whichever format the scene is stored in.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
from jaxtyping import Float32, UInt8

if TYPE_CHECKING:
    import av.container

PARQUET_SUFFIX = ".parquet"

# Columns of the 0.x point matrix in storage order, under their T4dataset 1.0 names. The ring
# of a point is the "channel" column.
POINT_MATRIX_COLUMNS = ("x", "y", "z", "intensity", "channel", "return_type", "time_stamp")
RING_COLUMN = "channel"
# The 0.x converter writes -1 on every point when the lidar driver records no ring. The
# migration to 1.0 drops such a column, and the matrix gets it back.
RING_NOT_RECORDED = -1.0

SEMANTIC_LABEL_COLUMN = "label"


def _file_version(path: str) -> tuple[int, int]:
    """
    Modification time and size of a file, which change when the file is rewritten.

    The modification time alone is too coarse: the kernel stamps it at the timer tick, so two
    writes a few milliseconds apart carry the same time.
    """
    status = os.stat(path)
    return status.st_mtime_ns, status.st_size


def is_channel_file(path: str) -> bool:
    """Whether a lidar path is the Parquet file of a channel, not the file of one frame."""
    return path.endswith(PARQUET_SUFFIX)


@lru_cache(maxsize=32)
def _open_parquet(path: str, version: tuple[int, int], process_id: int) -> pq.ParquetFile:
    """
    Open a channel file once per process and file version.

    Reopening per frame would read the footer again, which lists every row group. The file
    version and the process id only key the cache, so a rewritten file and a forked
    dataloader worker get a handle of their own.
    """

    return pq.ParquetFile(path, memory_map=True)


def open_channel_file(path: str) -> pq.ParquetFile:
    """
    Open the Parquet file of a lidar channel, cached per process.

    Args:
      path: Absolute path of the channel file.

    Returns:
      pq.ParquetFile: The opened file.
    """

    return _open_parquet(path, _file_version(path), os.getpid())


def channel_frame_count(path: str) -> int:
    """Number of frames (row groups) of a lidar channel file."""
    return open_channel_file(path).metadata.num_row_groups


def channel_frame_columns(path: str) -> tuple[str, ...]:
    """Column names of a lidar channel file, in storage order."""
    return tuple(open_channel_file(path).schema_arrow.names)


def _row_group(path: str, frame_index: int):
    """Footer metadata of one frame, with the frame index checked."""
    metadata = open_channel_file(path).metadata
    if not 0 <= frame_index < metadata.num_row_groups:
        raise IndexError(f"{path}: frame {frame_index} of {metadata.num_row_groups}")
    return metadata.row_group(frame_index)


def channel_frame_point_count(path: str, frame_index: int) -> int:
    """
    Number of points of one frame of a lidar channel file, read from the footer.

    Args:
      path: Absolute path of the channel file.
      frame_index: Index of the frame.

    Returns:
      int: Number of points.
    """

    return _row_group(path, frame_index).num_rows


def channel_frame_has_column(path: str, frame_index: int, column: str) -> bool:
    """
    Whether one frame of a lidar channel file carries values in a column.

    A Parquet file has the same columns in every frame, so a frame without labels stores the
    label columns as null on every point. The footer statistics tell the two apart without
    reading the frame.

    Args:
      path: Absolute path of the channel file.
      frame_index: Index of the frame.
      column: Column name.

    Returns:
      bool: True when the frame holds a value in the column on every point. False when the
        file has no such column, the frame holds only nulls in it, or the frame has no points.

    Raises:
      IndexError: If the file holds no frame at the index.
      ValueError: If the footer carries no null count of the column, or the frame holds a
        value on some of its points only.
    """

    names = channel_frame_columns(path)
    if column not in names:
        return False
    row_group = _row_group(path, frame_index)
    # A frame without points has no statistics, and nothing to read values for
    if row_group.num_rows == 0:
        return False
    statistics = row_group.column(names.index(column)).statistics
    if statistics is None or not statistics.has_null_count:
        raise ValueError(f"{path}: column {column} carries no null count statistics.")
    if 0 < statistics.null_count < row_group.num_rows:
        raise ValueError(
            f"{path}: frame {frame_index} holds column {column} on "
            f"{row_group.num_rows - statistics.null_count} of {row_group.num_rows} points."
        )
    return statistics.null_count == 0


def read_channel_frame_columns(
    path: str, frame_index: int, columns: Sequence[str]
) -> dict[str, np.ndarray]:
    """
    Read columns of one frame of a lidar channel file in their stored dtype.

    Args:
      path: Absolute path of the channel file.
      frame_index: Index of the frame.
      columns: Names of the columns to read.

    Returns:
      dict[str, np.ndarray]: One array of shape (num_points,) per column.

    Raises:
      ValueError: If a column holds nulls in the frame, for example the labels of a frame
        the dataset does not annotate.
    """

    _row_group(path, frame_index)
    table = open_channel_file(path).read_row_group(frame_index, columns=list(columns))
    arrays = {}
    for column in columns:
        values = table[column]
        if values.null_count:
            raise ValueError(f"{path}: frame {frame_index} holds nulls in column {column}.")
        arrays[column] = values.to_numpy()
    return arrays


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
      IndexError: If the file holds no frame at the index.
      ValueError: If the file lacks one of the requested columns. Only an absent ring is
        filled, with the value the 0.x files carry for a ring that was not recorded.
    """

    if not 0 < num_features <= len(POINT_MATRIX_COLUMNS):
        raise ValueError(f"A point matrix has 1 to {len(POINT_MATRIX_COLUMNS)} features.")
    wanted = POINT_MATRIX_COLUMNS[:num_features]
    stored = set(channel_frame_columns(path))
    missing = [name for name in wanted if name not in stored and name != RING_COLUMN]
    if missing:
        raise ValueError(f"{path}: no column {missing} for a {num_features} feature matrix.")
    columns = read_channel_frame_columns(
        path, frame_index, [name for name in wanted if name in stored]
    )
    points = np.empty((channel_frame_point_count(path, frame_index), num_features), np.float32)
    for position, name in enumerate(wanted):
        points[:, position] = columns[name] if name in columns else RING_NOT_RECORDED
    return points


@lru_cache(maxsize=32)
def _open_video(
    path: str, version: tuple[int, int], process_id: int, thread_id: int
) -> av.container.InputContainer:
    """
    Open a channel video once per process, thread and file version.

    A container keeps decoding state, so threads do not share one. Random access decodes one
    frame after each seek, where the frame threading of FFmpeg only adds latency.
    """

    # PyAV is needed for the camera videos of T4dataset 1.0 only, so it is imported on first use
    import av  # noqa: PLC0415

    container = av.open(path)
    container.streams.video[0].codec_context.thread_count = 1
    return container


def read_video_frame(path: str, frame_index: int) -> UInt8[np.ndarray, "height width 3"]:
    """
    Read one frame of a camera channel video as an RGB image.

    The video is constant frame rate with every frame a keyframe, so frame i is presented
    i / rate seconds after the first frame and decodes on its own.

    Args:
      path: Absolute path of the channel video.
      frame_index: Index of the frame.

    Returns:
      UInt8[np.ndarray, "height width 3"]: RGB image in height, width, channels layout.

    Raises:
      IndexError: If the video holds no frame at the index.
      ValueError: If the video stores more than 8 bits per channel.
    """

    container = _open_video(path, _file_version(path), os.getpid(), threading.get_ident())
    stream = container.streams.video[0]
    presentation_time = (stream.start_time or 0) + round(
        frame_index / (stream.average_rate * stream.time_base)
    )
    container.seek(presentation_time, stream=stream)
    for frame in container.decode(stream):
        if frame.pts == presentation_time:
            if frame.format.components[0].bits > 8:
                raise ValueError(f"{path}: only 8 bit video is supported.")
            return frame.reformat(
                format="rgb24",
                src_colorspace=frame.colorspace,
                src_color_range=frame.color_range,
            ).to_ndarray()
        if frame.pts > presentation_time:
            break
    raise IndexError(f"{path}: no frame {frame_index}.")


__all__ = [
    "POINT_MATRIX_COLUMNS",
    "RING_NOT_RECORDED",
    "SEMANTIC_LABEL_COLUMN",
    "channel_frame_columns",
    "channel_frame_count",
    "channel_frame_has_column",
    "channel_frame_point_count",
    "is_channel_file",
    "open_channel_file",
    "read_channel_frame",
    "read_channel_frame_columns",
    "read_video_frame",
]
