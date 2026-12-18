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


"""Unit tests for loading the frames of T4dataset 1.0 channel files."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from autoware_ml.databases.t4channel.tests.channel_file_fixtures import (
    random_channel_frame,
    write_channel_file,
    write_channel_video,
)
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample
from autoware_ml.transforms.camera import loading as camera_loading
from autoware_ml.transforms.camera.loading import LoadImagesFromFile
from autoware_ml.transforms.point_cloud.loading import (
    LoadMultiSweepPointsFromFile,
    LoadPointsFromFile,
    SweepWindow,
)
from autoware_ml.types.dataset import PCDFileFormat

_NUM_FRAMES = 3


def _record(path: Path, i: int, frame_index: int | None) -> LiDARPointCloudSample:
    """Point cloud record of the ``i``-th frame, 0.1 s older than the previous one."""
    return LiDARPointCloudSample(
        point_cloud_path=str(path),
        timestamp=10.0 - 0.1 * i,
        num_features=5,
        intensity_scale=1.0,
        sensor_to_ego_pose_matrix=torch.eye(4),
        lidar_to_ego_pose_to_global_matrix=torch.eye(4),
        lidar_sensor_to_lidar_sweep_matrix=torch.eye(4),
        frame_index=frame_index,
    )


def _model_gt_sample(
    lidar_point_cloud_samples: list[LiDARPointCloudSample] | None = None,
    image_samples: list[ImageSample] | None = None,
) -> ModelGTSample:
    return ModelGTSample(
        lidar_point_cloud_samples=lidar_point_cloud_samples,
        image_samples=image_samples,
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )


def _image_sample(video_path: str, frame_index: int) -> ImageSample:
    """Image record of one frame of a camera channel video."""
    return ImageSample(
        image_path=video_path,
        camera_name="CAM_FRONT",
        timestamp=0.1 * frame_index,
        camera_intrinsic=torch.eye(3),
        lidar2cam=torch.eye(4),
        lidar2image=torch.eye(4),
        distortion_model="plumb_bob",
        distortion_coefficients=torch.zeros(5),
        frame_index=frame_index,
    )


def _load(
    records: list[LiDARPointCloudSample], pcd_file_format: PCDFileFormat, sweeps_num: int = 0
) -> torch.Tensor:
    """Load the current frame, and its sweeps when ``sweeps_num`` is set."""
    sample = LoadPointsFromFile(
        use_dim=[0, 1, 2, 3], bev_remove_radius=1.0, pcd_file_format=pcd_file_format
    )(_model_gt_sample(lidar_point_cloud_samples=records))
    if sweeps_num:
        sample = LoadMultiSweepPointsFromFile(
            past=SweepWindow(num=sweeps_num, time_lag_range=(0.05, 0.25), selection="nearest"),
            use_dim=[0, 1, 2, 3],
            pcd_file_format=pcd_file_format,
        )(sample)
    return sample.point_cloud_data.points


def _records(tmp_path: Path) -> dict[str, list[LiDARPointCloudSample]]:
    """Records of the same three frames as loose 0.x files and as one 1.0 channel file."""
    rng = np.random.default_rng(0)
    frames = [random_channel_frame(rng, 50 + 10 * i) for i in range(_NUM_FRAMES)]
    loose_dir = tmp_path / "loose" / "data" / "LIDAR_CONCAT"
    loose_dir.mkdir(parents=True)
    for i, frame in enumerate(frames):
        frame.tofile(loose_dir / f"{i:05d}.pcd.bin")
    # The frames are stored newest last, as a recording is, so frame i has index 2 - i
    channel_file = tmp_path / "v1" / "data" / "LIDAR_CONCAT" / "LIDAR_CONCAT.parquet"
    write_channel_file(channel_file, frames[::-1])
    return {
        "loose": [_record(loose_dir / f"{i:05d}.pcd.bin", i, None) for i in range(_NUM_FRAMES)],
        "channel_file": [_record(channel_file, i, _NUM_FRAMES - 1 - i) for i in range(_NUM_FRAMES)],
    }


class TestChannelFilePointLoading(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.records = _records(Path(tmp.name))

    def test_a_channel_file_loads_the_same_points_as_the_bin_files(self) -> None:
        """
        Input: the records of the same three frames as loose .pcd.bin files and as one channel
          file, loaded without sweeps and with two sweeps, the channel file in the formats
          PARQUET and AUTO.
        Expected: in each of the four cases the channel file loads the points the loose files
          load in the format BIN.
        """
        for pcd_file_format in (PCDFileFormat.PARQUET, PCDFileFormat.AUTO):
            for sweeps_num in (0, 2):
                with self.subTest(pcd_file_format=pcd_file_format, sweeps_num=sweeps_num):
                    expected = _load(self.records["loose"], PCDFileFormat.BIN, sweeps_num)

                    actual = _load(self.records["channel_file"], pcd_file_format, sweeps_num)

                    self.assertTrue(torch.equal(actual, expected))

    def test_parquet_rejects_a_record_without_a_frame_index(self) -> None:
        """
        Input: the records of the loose .pcd.bin files, which carry no frame index, loaded in
          the format PARQUET.
        Expected: a ValueError that says the record has no frame index.
        """
        with self.assertRaisesRegex(ValueError, "has no frame index"):
            _load(self.records["loose"], PCDFileFormat.PARQUET)

    def test_bin_rejects_a_record_with_a_frame_index(self) -> None:
        """
        Input: the records of the channel file, which carry a frame index, loaded in the format
          BIN.
        Expected: a ValueError that says the record has no .pcd.bin file.
        """
        # The path of such a record names a Parquet file, whose bytes are not a point matrix
        with self.assertRaisesRegex(ValueError, "has no .pcd.bin file"):
            _load(self.records["channel_file"], PCDFileFormat.BIN)

    def test_auto_reads_the_channel_file_of_a_record_that_also_has_a_pack_location(self) -> None:
        """
        Input: the records of the channel file, each also given a t4pack location, loaded in the
          format AUTO.
        Expected: the points of the channel file, which are the points the loose files load in
          the format BIN.
        """
        pack_location = T4PackFrame(offset=8, size=1, num_points=1, dtypes=("f4s",) * 5)
        both = [
            record._replace(t4pack_frame=pack_location) for record in self.records["channel_file"]
        ]

        self.assertTrue(
            torch.equal(
                _load(both, PCDFileFormat.AUTO), _load(self.records["loose"], PCDFileFormat.BIN)
            )
        )


class TestVideoFrameLoading(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    def test_the_image_loader_reads_the_indexed_frame_of_a_video(self) -> None:
        """
        Input: two image samples of one camera video with the frame indices 5 and 0, and a video
          reader replaced by one that returns a 2 x 4 image whose red value is the frame index.
        Expected: the loader reads frame 5 then frame 0 of the video, and returns the two images
          channel first, in unit range, in sample order.
        Check: the reads made, the shape of the images and the colour of their first pixel.
        """
        # Runs without PyAV: the video reader is replaced, the transform is what is checked
        frames = {index: np.full((2, 4, 3), (index, 10, 20), dtype=np.uint8) for index in (0, 5)}
        read = []

        def read_video_frame(path: str, frame_index: int) -> np.ndarray:
            read.append((path, frame_index))
            return frames[frame_index]

        self.enterContext(mock.patch.object(camera_loading, "read_video_frame", read_video_frame))
        image_samples = [_image_sample("/data/CAM_FRONT/CAM_FRONT.mp4", index) for index in (5, 0)]

        images = LoadImagesFromFile()(_model_gt_sample(image_samples=image_samples))

        self.assertEqual(
            read, [("/data/CAM_FRONT/CAM_FRONT.mp4", 5), ("/data/CAM_FRONT/CAM_FRONT.mp4", 0)]
        )
        pixels = images.camera_image_data.images
        # Channel first, in unit range, in sample order
        self.assertEqual(pixels.shape, (2, 3, 2, 4))
        self.assertTrue(
            torch.allclose(pixels[:, :, 0, 0] * 255.0, torch.tensor([[5.0, 10, 20], [0, 10, 20]]))
        )

    @unittest.skipUnless(importlib.util.find_spec("av"), "PyAV is not installed.")
    def test_a_video_frame_loads_as_the_image_of_its_index(self) -> None:
        """
        Input: an AV1 video of three frames, one red, one green and one blue, and two image
          samples of its frames 2 and 0, loaded without normalization. Skipped without PyAV or
          without its AV1 encoder.
        Expected: two float32 channel first RGB images of 48 x 64, one per sample in sample
          order, each of the colour of its frame.
        Check: the shape and dtype of the images, and the mean colour of each within 12 of the
          colour written.
        """
        av = importlib.import_module("av")
        if "libsvtav1" not in av.codecs_available:
            self.skipTest("This PyAV build has no AV1 encoder.")
        video_path = self.tmp_path / "data" / "CAM_FRONT" / "CAM_FRONT.mp4"
        colors_rgb = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
        write_channel_video(video_path, colors_rgb)
        image_samples = [_image_sample(str(video_path), frame_index) for frame_index in (2, 0)]

        images = LoadImagesFromFile(normalize_to_unit=False)(
            _model_gt_sample(image_samples=image_samples)
        ).camera_image_data.images

        # Channel first RGB, one image per sample in sample order
        self.assertEqual(images.shape, (2, 3, 48, 64))
        self.assertEqual(images.dtype, torch.float32)
        for image, frame_index in zip(images, (2, 0), strict=True):
            mean_color = image.mean(dim=(1, 2))
            self.assertLess((mean_color - torch.tensor(colors_rgb[frame_index])).abs().max(), 12)
