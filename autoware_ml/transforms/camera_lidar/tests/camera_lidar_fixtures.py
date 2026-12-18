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

"""Camera-LiDAR samples shared by the tests of the camera-LiDAR transforms."""

from collections.abc import Sequence

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.types.geometry import PointFeatureName

CAMERA_NAMES = ("CAM_FRONT", "CAM_LEFT", "CAM_BACK")
HEIGHT = 8
WIDTH = 12
FOCAL_LENGTH = 10.0
# Segmentation label of each of the three points
POINT_LABELS = (3, 1, 2)


def build_lidar_frame(channel_name: str | None) -> LiDARPointCloudSample:
    """Build the record of the current lidar frame, with no file behind it.

    Args:
        channel_name: Channel name of the frame's point cloud.

    Returns:
        LiDARPointCloudSample with identity matrices and the given channel name.
    """
    return LiDARPointCloudSample(
        point_cloud_path="/data/LIDAR/0.pcd.bin",
        timestamp=0.0,
        num_features=4,
        intensity_scale=255.0,
        sensor_to_ego_pose_matrix=torch.eye(4),
        lidar_to_ego_pose_to_global_matrix=torch.eye(4),
        lidar_sensor_to_lidar_sweep_matrix=torch.eye(4),
        channel_name=channel_name,
    )


def build_camera_lidar_sample(
    with_points: bool = True,
    with_cameras: bool = True,
    with_labels: bool = False,
    channel_name: str | None = "LIDAR_TOP",
    point_source_names: Sequence[str] | None = None,
) -> ModelGTSample:
    """Build a sample with three points in front of three cameras.

    The cameras share one pinhole model and sit at the LiDAR origin looking along +z, so
    every point, at a depth of 5 m, projects into every image. The images hold distinct
    non-zero values per camera: 1.0, 2.0 and 3.0.

    Args:
        with_points: Whether the sample carries the point cloud.
        with_cameras: Whether the sample carries the camera images.
        with_labels: Whether the sample carries one segmentation label per point,
            ``POINT_LABELS``.
        channel_name: Channel name of the sample's lidar frame, None for a sample without
            lidar frame records.
        point_source_names: Lidar source of each of the three points, None for points that
            carry no source.

    Returns:
        ModelGTSample holding the requested parts and no ground-truth boxes.
    """
    point_cloud_data = None
    if with_points:
        point_cloud_data = LiDARPoints(
            points=torch.tensor(
                [[0.0, 0.0, 5.0, 0.25], [1.0, 0.0, 5.0, 0.5], [0.0, 1.0, 5.0, 0.75]],
                dtype=torch.float32,
            ),
            point_feature_names=[
                PointFeatureName.X,
                PointFeatureName.Y,
                PointFeatureName.Z,
                PointFeatureName.INTENSITY,
            ],
            timestamp=0.0,
        )
        if point_source_names is not None:
            names = tuple(dict.fromkeys(point_source_names))
            point_cloud_data.set_sources(
                torch.tensor([names.index(name) for name in point_source_names]), names
            )
    camera_image_data = None
    if with_cameras:
        num_cameras = len(CAMERA_NAMES)
        camera_intrinsics = torch.tensor(
            [[FOCAL_LENGTH, 0.0, WIDTH / 2], [0.0, FOCAL_LENGTH, HEIGHT / 2], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).repeat(num_cameras, 1, 1)
        lidar2cams = torch.eye(4, dtype=torch.float32).repeat(num_cameras, 1, 1)
        images = torch.arange(1, num_cameras + 1, dtype=torch.float32).view(-1, 1, 1, 1)
        camera_image_data = BaseImages(
            images=images.expand(num_cameras, 3, HEIGHT, WIDTH).clone(),
            timestamps=torch.zeros(num_cameras, dtype=torch.float64),
            camera_intrinsics=camera_intrinsics,
            camera_names=list(CAMERA_NAMES),
            lidar2images=compose_lidar2images(camera_intrinsics, lidar2cams),
            lidar2cams=lidar2cams,
            distortion_models=["plumb_bob"] * num_cameras,
            distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
            augmented_camera_intrinsics=camera_intrinsics.clone(),
            image_augmentation_matrices=BaseImages.identity_image_augmentation_matrices(
                camera_intrinsics
            ),
        )
    segmentation3d_gt_sample = None
    if with_labels:
        segmentation3d_gt_sample = Segmentation3DGTSample(
            gt_semantic_mask=torch.tensor(POINT_LABELS, dtype=torch.int64), ignore_index=255
        )
    return ModelGTSample(
        lidar_point_cloud_samples=(
            None if channel_name is None else [build_lidar_frame(channel_name)]
        ),
        image_samples=None,
        point_cloud_data=point_cloud_data,
        camera_image_data=camera_image_data,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=segmentation3d_gt_sample,
    )
