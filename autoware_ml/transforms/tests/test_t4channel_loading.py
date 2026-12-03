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

from pathlib import Path

import numpy as np
import pytest
import torch

from autoware_ml.databases.t4channel.tests.channel_file_fixtures import (
    random_channel_frame,
    write_channel_file,
    write_channel_video,
)
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample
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


@pytest.fixture
def records(tmp_path: Path) -> dict[str, list[LiDARPointCloudSample]]:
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


@pytest.mark.parametrize("pcd_file_format", [PCDFileFormat.PARQUET, PCDFileFormat.AUTO])
@pytest.mark.parametrize("sweeps_num", [0, 2])
def test_a_channel_file_loads_the_same_points_as_the_bin_files(
    records: dict[str, list[LiDARPointCloudSample]],
    pcd_file_format: PCDFileFormat,
    sweeps_num: int,
) -> None:
    expected = _load(records["loose"], PCDFileFormat.BIN, sweeps_num)

    actual = _load(records["channel_file"], pcd_file_format, sweeps_num)

    assert torch.equal(actual, expected)


def test_parquet_rejects_a_record_without_a_frame_index(
    records: dict[str, list[LiDARPointCloudSample]],
) -> None:
    with pytest.raises(ValueError, match="has no frame index"):
        _load(records["loose"], PCDFileFormat.PARQUET)


def test_a_video_frame_loads_as_the_image_of_its_index(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    if "libsvtav1" not in av.codecs_available:
        pytest.skip("This PyAV build has no AV1 encoder.")
    video_path = tmp_path / "data" / "CAM_FRONT" / "CAM_FRONT.mp4"
    colors_rgb = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
    write_channel_video(video_path, colors_rgb)
    image_samples = [
        ImageSample(
            image_path=str(video_path),
            camera_name="CAM_FRONT",
            timestamp=0.1 * frame_index,
            camera_intrinsic=torch.eye(3),
            lidar2cam=torch.eye(4),
            lidar2image=torch.eye(4),
            distortion_model="plumb_bob",
            distortion_coefficients=torch.zeros(5),
            frame_index=frame_index,
        )
        for frame_index in (2, 0)
    ]

    images = LoadImagesFromFile(normalize_to_unit=False)(
        _model_gt_sample(image_samples=image_samples)
    ).camera_image_data.images

    # Channel first RGB, one image per sample in sample order
    assert images.shape == (2, 3, 48, 64) and images.dtype == torch.float32
    for image, frame_index in zip(images, (2, 0), strict=True):
        mean_color = image.mean(dim=(1, 2))
        assert (mean_color - torch.tensor(colors_rgb[frame_index])).abs().max() < 12
