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

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from autoware_ml.databases.t4channel import channel_files
from autoware_ml.databases.t4channel.tests.channel_file_fixtures import (
    random_channel_frame,
    write_channel_file,
    write_channel_video,
    write_point_label_file,
)


def _frames(*num_points: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [random_channel_frame(rng, count) for count in num_points]


class TestLidarChannelFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "LIDAR_CONCAT.parquet"

    def test_a_frame_reads_as_the_point_matrix_of_the_0x_layout(self) -> None:
        """
        Input: a channel file of three frames of 7, 0 and 11 points.
        Expected: every frame reads as the float32 matrix that was written, with its point
          count; read with four features, a frame is the four leading columns of that matrix.
        Check: the dtype, bytes and point count of every frame, and the bytes of the last frame
          read with four features.
        """
        frames = _frames(7, 0, 11)
        write_channel_file(self.path, frames)

        for index, frame in enumerate(frames):
            loaded = channel_files.read_channel_frame(str(self.path), index, num_features=5)
            self.assertEqual(loaded.dtype, np.float32)
            self.assertEqual(loaded.tobytes(), frame.tobytes())
            self.assertEqual(
                channel_files.channel_frame_point_count(str(self.path), index), len(frame)
            )
        self.assertEqual(
            channel_files.read_channel_frame(str(self.path), 2, num_features=4).tobytes(),
            np.ascontiguousarray(frames[2][:, :4]).tobytes(),
        )

    def test_a_ring_the_migration_dropped_reads_as_not_recorded(self) -> None:
        """
        Input: a channel file of one frame of 5 points, written without its ring column.
        Expected: the frame read with five features keeps its four leading columns, and its ring
          column is -1 for every point.
        Check: the four leading columns and the fifth column of the loaded matrix.
        """
        (frame,) = _frames(5)
        write_channel_file(self.path, [frame], with_ring=False)

        loaded = channel_files.read_channel_frame(str(self.path), 0, num_features=5)

        np.testing.assert_array_equal(loaded[:, :4], frame[:, :4])
        np.testing.assert_array_equal(loaded[:, 4], np.full(5, -1.0, dtype=np.float32))

    def test_a_column_the_file_lacks_is_not_made_up(self) -> None:
        """
        Input: a channel file of one frame, read with six features.
        Expected: a ValueError that names the return_type column the file lacks.
        """
        write_channel_file(self.path, _frames(5))

        with self.assertRaisesRegex(ValueError, "return_type"):
            channel_files.read_channel_frame(str(self.path), 0, num_features=6)

    def test_a_frame_index_past_the_last_frame_is_rejected(self) -> None:
        """
        Input: a channel file of one frame, read at the frame indices 1 and -1.
        Expected: an IndexError for each of the two indices.
        """
        write_channel_file(self.path, _frames(5))

        with self.assertRaises(IndexError):
            channel_files.read_channel_frame(str(self.path), 1, num_features=5)
        with self.assertRaises(IndexError):
            channel_files.read_channel_frame(str(self.path), -1, num_features=5)

    def test_the_labels_of_a_frame_are_read_from_the_label_file_of_the_channel(self) -> None:
        """
        Input: a label file of three frames: the labels 4, 0, 9, a frame of 2 points without
          labels and a frame without points.
        Expected: the first frame reads as its uint8 labels, the frame without points as no
          label, and the frame index 3 raises an IndexError.
        Check: the dtype and values of the labels of frame 0, the labels of frame 2, the error.
        """
        write_point_label_file(self.path, [[4, 0, 9], 2, []])

        labels = channel_files.read_point_labels(str(self.path), 0)

        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(labels.tolist(), [4, 0, 9])
        # A frame without points has no label to miss
        self.assertEqual(channel_files.read_point_labels(str(self.path), 2).tolist(), [])
        with self.assertRaises(IndexError):
            channel_files.read_point_labels(str(self.path), 3)

    def test_a_frame_without_labels_is_rejected(self) -> None:
        """
        Input: a label file whose second frame has 2 points and no labels, read at that frame.
        Expected: a ValueError that names the nulls of the frame.
        """
        write_point_label_file(self.path, [[4, 0, 9], 2])

        with self.assertRaisesRegex(ValueError, "nulls"):
            channel_files.read_point_labels(str(self.path), 1)

    def test_the_point_matrix_takes_the_leading_columns_of_the_0_x_layout(self) -> None:
        """
        Input: the point matrix columns of 5, 8 and 0 features.
        Expected: five features are x, y, z, intensity and channel; 8 and 0 features raise a
          ValueError that names the range of 1 to 7 features.
        """
        columns = channel_files.LidarColumn.point_matrix(5)

        self.assertEqual(columns, ("x", "y", "z", "intensity", "channel"))
        with self.assertRaisesRegex(ValueError, "1 to 7 features"):
            channel_files.LidarColumn.point_matrix(8)
        with self.assertRaisesRegex(ValueError, "1 to 7 features"):
            channel_files.LidarColumn.point_matrix(0)

    def test_a_rewritten_file_is_read_again(self) -> None:
        """
        Input: a channel file of one frame of 4 points that is read, then written again at the
          same path with a frame of 9 points.
        Expected: the first read counts 4 points, the read after the rewrite returns the second
          frame.
        Check: the point count before the rewrite and the bytes of frame 0 after it.
        """
        first, second = _frames(4, 9)
        write_channel_file(self.path, [first])
        self.assertEqual(channel_files.channel_frame_point_count(str(self.path), 0), 4)

        write_channel_file(self.path, [second])

        self.assertEqual(
            channel_files.read_channel_frame(str(self.path), 0, num_features=5).tobytes(),
            second.tobytes(),
        )


class TestCameraChannelVideo(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "CAM_FRONT.mp4"

    @unittest.skipUnless(importlib.util.find_spec("av"), "PyAV is not installed.")
    def test_a_video_frame_reads_as_the_rgb_image_of_its_index(self) -> None:
        """
        Input: an AV1 video of three frames, one red, one green and one blue, read in the order
          2, 0, 1 and at the frame index 3. Skipped without PyAV or without its AV1 encoder.
        Expected: every frame reads as a 48 x 64 uint8 RGB image of the colour of its index, and
          the frame index 3 raises an IndexError.
        Check: the shape, dtype and mean colour of every image, within 12 of the colour written.
        """
        av = importlib.import_module("av")
        if "libsvtav1" not in av.codecs_available:
            self.skipTest("This PyAV build has no AV1 encoder.")
        colors_rgb = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
        write_channel_video(self.path, colors_rgb)

        # Out of order, so every read seeks
        for index in (2, 0, 1):
            image = channel_files.read_video_frame(str(self.path), index)
            self.assertEqual(image.shape, (48, 64, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertLess(np.abs(image.reshape(-1, 3).mean(axis=0) - colors_rgb[index]).max(), 12)
        with self.assertRaises(IndexError):
            channel_files.read_video_frame(str(self.path), 3)
