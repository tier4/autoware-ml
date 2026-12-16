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

"""Calibration errors of a fixed size between the sensors of a sample, for sensitivity tests.

A camera-LiDAR model is tested for miscalibration by evaluating the same weights with the
extrinsics off by a known amount: a rotation by a fixed angle about a random axis and a shift by
a fixed distance in a random direction. The axis and the direction are drawn from a seed and the
frame, never from a global random state, so a sweep over magnitudes perturbs every frame along
the same axis and only the size changes. ``CalibrationMisalignment`` is the training-time
counterpart: it draws the magnitude of every axis at random.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.transforms.base import BaseTransform

# Key of the LiDAR's draw, in place of a camera name.
_LIDAR_KEY = "LIDAR"
# A rotation by 180 degrees or more about one axis equals a smaller one about the opposite axis.
_MAX_ROTATION_DEG = 180.0


def error_transform(
    rotation_deg: float, translation_m: float, seed: int, key: str, timestamp: float
) -> np.ndarray:
    """
    The 4x4 rigid transform of one calibration error.

    The rotation axis and the shift direction are unit vectors drawn from a generator seeded by
    ``seed``, ``key`` and ``timestamp`` alone, so they are the same for every magnitude and in
    every dataloader worker.

    Args:
      rotation_deg: Rotation angle about the drawn axis, in degrees.
      translation_m: Length of the shift along the drawn direction, in metres.
      seed: Seed of the draw.
      key: What the error belongs to, a camera name or ``"LIDAR"``.
      timestamp: Timestamp of the image or the point cloud, in seconds.

    Returns:
      np.ndarray: The float64 transform, rotation in the upper left 3x3 block and the shift
      in the last column.
    """
    digest = hashlib.sha256(f"{seed}|{key}|{timestamp:.6f}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    theta = math.radians(rotation_deg)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    transform = np.eye(4)
    # Rodrigues' formula: rotation by theta about the unit axis.
    transform[:3, :3] = (
        np.eye(3) + math.sin(theta) * cross + (1.0 - math.cos(theta)) * (cross @ cross)
    )
    transform[:3, 3] = translation_m * direction
    return transform


class SensorCalibrationError(BaseTransform):
    """Put the cameras, the LiDAR, or both, off their calibration by a fixed amount.

    Camera error: each camera's extrinsics are composed with its own error transform ``E_c``,
    acting in the camera frame as in ``CalibrationMisalignment``,
    ``lidar2cam' = E_c @ lidar2cam``. The images stay as they are, so the model projects
    between LiDAR and images with a wrong calibration.

    LiDAR error: one error transform ``E_l`` per frame moves the LiDAR points,
    ``p' = R p + t``, and every camera follows, ``lidar2cam' = lidar2cam @ inv(E_l)``, so
    cameras and points still agree with each other while the whole rig is off against the
    ground truth: a wrong LiDAR-to-vehicle calibration. Boxes and labels stay where they are.

    Both errors may be set at once. ``lidar2images`` is rebuilt from
    ``augmented_camera_intrinsics``, so the transform runs after the image-space transforms.
    It runs before the transforms that read the calibration or the points, such as the range
    filter and ``LiDARDepthSparseTransform``, so the depth maps and the filtered cloud follow
    the error.

    The axis and the direction depend on the timestamp of each image and point cloud, so every
    frame is off along its own axis and a test averages over directions. In a stream of frames
    the error therefore changes from frame to frame; a miscalibration that stays fixed over a
    stream is not modelled.

    Required keys:
        - camera_image_data, when a camera error is set or the sample has cameras and a
          LiDAR error is set.
        - point_cloud_data, when a LiDAR error is set.
    """

    def __init__(
        self,
        *,
        camera_rotation_deg: float = 0.0,
        camera_translation_m: float = 0.0,
        lidar_rotation_deg: float = 0.0,
        lidar_translation_m: float = 0.0,
        seed: int = 0,
        probability: float | None = None,
    ) -> None:
        """Initialize the SensorCalibrationError transform.

        Args:
            camera_rotation_deg: Rotation error of every camera, in degrees.
            camera_translation_m: Shift error of every camera, in metres.
            lidar_rotation_deg: Rotation error of the LiDAR, in degrees.
            lidar_translation_m: Shift error of the LiDAR, in metres.
            seed: Seed of the axes and directions, the same for every magnitude of a sweep.
            probability: Probability of applying the transform, None to always apply it.

        Raises:
            ValueError: If a rotation is not in [0, 180) degrees or a shift is negative or
                not finite.
        """
        super().__init__(probability=probability)
        for name, value in (
            ("camera_rotation_deg", camera_rotation_deg),
            ("lidar_rotation_deg", lidar_rotation_deg),
        ):
            if not 0.0 <= value < _MAX_ROTATION_DEG:
                raise ValueError(f"{name} must be in [0, {_MAX_ROTATION_DEG:g}), got {value}.")
        for name, value in (
            ("camera_translation_m", camera_translation_m),
            ("lidar_translation_m", lidar_translation_m),
        ):
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative, got {value}.")
        self.camera_rotation_deg = float(camera_rotation_deg)
        self.camera_translation_m = float(camera_translation_m)
        self.lidar_rotation_deg = float(lidar_rotation_deg)
        self.lidar_translation_m = float(lidar_translation_m)
        self.seed = int(seed)
        self.moves_cameras = self.camera_rotation_deg > 0.0 or self.camera_translation_m > 0.0
        self.moves_lidar = self.lidar_rotation_deg > 0.0 or self.lidar_translation_m > 0.0
        required_keys = []
        if self.moves_lidar:
            required_keys.append("point_cloud_data")
        if self.moves_cameras:
            required_keys.append("camera_image_data")
        self._required_keys = required_keys

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Apply the configured calibration errors to the sample.

        Args:
            model_gt_sample: ModelGTSample instance holding the sensors to put off.

        Returns:
            Updated ModelGTSample instance. The point cloud is moved in place.
        """
        lidar_error = None
        if self.moves_lidar:
            # This is checked in the _validate_required_keys()
            point_cloud_data: BasePoints = (
                model_gt_sample.point_cloud_data  # type: ignore[reportOptionalMemberAccess]
            )
            lidar_error = error_transform(
                self.lidar_rotation_deg,
                self.lidar_translation_m,
                self.seed,
                _LIDAR_KEY,
                float(point_cloud_data.timestamp),
            )
            coords = point_cloud_data.coords.double()
            rotation = torch.from_numpy(lidar_error[:3, :3])
            shift = torch.from_numpy(lidar_error[:3, 3])
            point_cloud_data.coords = (coords @ rotation.T + shift).to(point_cloud_data.points)

        camera_image_data = model_gt_sample.camera_image_data
        if camera_image_data is None or not (self.moves_cameras or self.moves_lidar):
            return model_gt_sample
        lidar2cams = camera_image_data.lidar2cams.double()
        if self.moves_cameras:
            camera_errors = np.stack(
                [
                    error_transform(
                        self.camera_rotation_deg,
                        self.camera_translation_m,
                        self.seed,
                        name,
                        float(timestamp),
                    )
                    for name, timestamp in zip(
                        camera_image_data.camera_names,
                        camera_image_data.timestamps.tolist(),
                        strict=True,
                    )
                ]
            )
            lidar2cams = torch.from_numpy(camera_errors) @ lidar2cams
        if lidar_error is not None:
            lidar2cams = lidar2cams @ torch.from_numpy(np.linalg.inv(lidar_error))
        lidar2cams = lidar2cams.to(camera_image_data.lidar2cams.dtype)
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(
                    update={
                        "lidar2cams": lidar2cams,
                        "lidar2images": compose_lidar2images(
                            camera_image_data.augmented_camera_intrinsics, lidar2cams
                        ),
                    }
                )
            )
        )
