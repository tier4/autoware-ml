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


"""Tests for the readers of the T4dataset 1.0 channel files."""

from pathlib import Path

import numpy as np
import pytest

from autoware_ml.databases.t4channel import channel_files
from autoware_ml.databases.t4channel.tests.channel_file_fixtures import (
    random_channel_frame,
    write_channel_file,
    write_channel_video,
)


def _frames(*num_points: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [random_channel_frame(rng, count) for count in num_points]


def test_a_frame_reads_as_the_point_matrix_of_the_0x_layout(tmp_path: Path) -> None:
    frames = _frames(7, 0, 11)
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, frames)

    assert channel_files.channel_frame_count(str(path)) == 3
    for index, frame in enumerate(frames):
        loaded = channel_files.read_channel_frame(str(path), index, num_features=5)
        assert loaded.dtype == np.float32
        assert loaded.tobytes() == frame.tobytes()
        assert channel_files.channel_frame_point_count(str(path), index) == len(frame)
    assert channel_files.read_channel_frame(str(path), 2, num_features=4).tobytes() == (
        np.ascontiguousarray(frames[2][:, :4]).tobytes()
    )


def test_a_ring_the_migration_dropped_reads_as_not_recorded(tmp_path: Path) -> None:
    (frame,) = _frames(5)
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, [frame], with_ring=False)

    loaded = channel_files.read_channel_frame(str(path), 0, num_features=5)

    assert np.array_equal(loaded[:, :4], frame[:, :4])
    assert np.array_equal(loaded[:, 4], np.full(5, -1.0, dtype=np.float32))


def test_a_column_the_file_lacks_is_not_made_up(tmp_path: Path) -> None:
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, _frames(5))

    with pytest.raises(ValueError, match="return_type"):
        channel_files.read_channel_frame(str(path), 0, num_features=6)


def test_a_frame_index_past_the_last_frame_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, _frames(5))

    with pytest.raises(IndexError):
        channel_files.read_channel_frame(str(path), 1, num_features=5)
    with pytest.raises(IndexError):
        channel_files.read_channel_frame(str(path), -1, num_features=5)


def test_a_frame_without_labels_is_told_apart_from_the_footer(tmp_path: Path) -> None:
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, _frames(3, 3), labels=[[4, 0, 9], None])

    assert channel_files.channel_frame_has_column(str(path), 0, "label")
    assert not channel_files.channel_frame_has_column(str(path), 1, "label")
    assert not channel_files.channel_frame_has_column(str(path), 0, "instance")
    labels = channel_files.read_channel_frame_columns(str(path), 0, ["label"])["label"]
    assert labels.tolist() == [4, 0, 9]
    with pytest.raises(ValueError, match="nulls"):
        channel_files.read_channel_frame_columns(str(path), 1, ["label"])


def test_a_frame_without_points_carries_no_labels(tmp_path: Path) -> None:
    # A row group without rows has no footer statistics to tell labels from nulls
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, _frames(0, 3), labels=[[], [1, 2, 3]])

    assert not channel_files.channel_frame_has_column(str(path), 0, "label")
    assert channel_files.channel_frame_has_column(str(path), 1, "label")


def test_a_frame_labelled_on_some_points_only_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "LIDAR_CONCAT.parquet"
    write_channel_file(path, _frames(3), labels=[[1, None, 3]])

    with pytest.raises(ValueError, match="on 2 of 3 points"):
        channel_files.channel_frame_has_column(str(path), 0, "label")


def test_a_rewritten_file_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "LIDAR_CONCAT.parquet"
    first, second = _frames(4, 9)
    write_channel_file(path, [first])
    assert channel_files.channel_frame_point_count(str(path), 0) == 4

    write_channel_file(path, [second])

    assert channel_files.read_channel_frame(str(path), 0, num_features=5).tobytes() == (
        second.tobytes()
    )


def test_a_video_frame_reads_as_the_rgb_image_of_its_index(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    if "libsvtav1" not in av.codecs_available:
        pytest.skip("This PyAV build has no AV1 encoder.")
    path = tmp_path / "CAM_FRONT.mp4"
    colors_rgb = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
    write_channel_video(path, colors_rgb)

    # Out of order, so every read seeks
    for index in (2, 0, 1):
        image = channel_files.read_video_frame(str(path), index)
        assert image.shape == (48, 64, 3) and image.dtype == np.uint8
        assert np.abs(image.reshape(-1, 3).mean(axis=0) - colors_rgb[index]).max() < 12
    with pytest.raises(IndexError):
        channel_files.read_video_frame(str(path), 3)
