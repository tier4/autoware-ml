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

"""Shared test case building camera-only samples seen by plain pinhole cameras."""

from __future__ import annotations

from collections.abc import Sequence
import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.types.geometry import Box3DCenterCoordinateType, Box3DFieldIndex


class PinholeCameraTestCase(unittest.TestCase):
    """Builders of camera-only samples seen by plain pinhole cameras.

    The 2D annotation, camera order, camera visibility and camera-only augmentation tests
    inherit them: cameras looking along the lidar x axis, forward and backward, with a known
    focal length, gravity-center boxes around them and a sample that carries the images but
    nothing else.
    """

    # A camera looking along the lidar x axis: image right is lidar -y, image down is lidar -z.
    LIDAR2CAM_FORWARD = torch.tensor(
        [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    # A camera looking along the lidar -x axis: image right is lidar y, image down is lidar -z.
    LIDAR2CAM_BACKWARD = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )

    # Box rows [x, y, z, l, w, h, yaw] around a camera at the lidar origin
    AHEAD = [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    BEHIND = [-10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    ASIDE = [10.0, 20.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    # A 30 m long, 3 m tall wall crossing 5 m ahead: it fills a 50 x 100 image of the front
    # camera, every corner is outside
    CROSSING = [5.0, 0.0, 0.0, 2.5, 30.0, 3.0, 0.0]
    # The same wall parked along the vehicle, from 15 m behind the camera to 15 m ahead of it
    ALONGSIDE = [0.0, 2.0, 0.0, 30.0, 2.5, 3.0, 0.0]

    def build_sample(self, camera_image_data: BaseImages | None) -> ModelGTSample:
        """Build a sample holding only the images."""
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=camera_image_data,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

    def build_pinhole_images(
        self, lidar2cams: Sequence[torch.Tensor], width: int, height: int
    ) -> BaseImages:
        """Images of pinhole cameras with fx = fy = 100 and the principal point at the center."""
        num_cameras = len(lidar2cams)
        camera_intrinsics = torch.eye(3).repeat(num_cameras, 1, 1)
        camera_intrinsics[:, 0, 0] = camera_intrinsics[:, 1, 1] = 100.0
        camera_intrinsics[:, 0, 2] = width / 2.0
        camera_intrinsics[:, 1, 2] = height / 2.0
        lidar2cams_tensor = torch.stack(list(lidar2cams))
        return BaseImages(
            images=torch.zeros((num_cameras, 3, height, width)),
            timestamps=torch.zeros(num_cameras, dtype=torch.float64),
            camera_intrinsics=camera_intrinsics,
            camera_names=[f"CAM_{index}" for index in range(num_cameras)],
            lidar2images=compose_lidar2images(camera_intrinsics, lidar2cams_tensor),
            lidar2cams=lidar2cams_tensor,
            distortion_models=[""] * num_cameras,
            distortion_coefficients=[torch.zeros(0)] * num_cameras,
            augmented_camera_intrinsics=camera_intrinsics.clone(),
            image_augmentation_matrices=BaseImages.identity_image_augmentation_matrices(
                camera_intrinsics
            ),
        )

    def build_boxes(self, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> LidarBBoxes3D:
        """Gravity-center boxes from ``[x, y, z, l, w, h, yaw]`` rows."""
        params = np.zeros((len(rows), len(Box3DFieldIndex)), dtype=np.float32)
        if len(rows):
            params[:, :7] = np.asarray(rows, dtype=np.float32)
        return LidarBBoxes3D.from_numpy(
            bbox_params=params,
            bbox_labels=np.asarray(labels, dtype=np.int32),
            bbox_label_names=["car"] * len(rows),
            bbox_num_lidar_points=np.full(len(rows), 10, dtype=np.int32),
            bbox_instance_ids=np.arange(len(rows), dtype=np.int64),
            bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
        )
