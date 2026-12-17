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
from typing import cast

from jaxtyping import Float64
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.transforms.camera_lidar.camera_lidar import apply_camera_frame_noises
from autoware_ml.utils.calibration import CalibrationStatus

# cspell:ignore rotvec

# Key of the LiDAR's draw, in place of a camera name.
_LIDAR_KEY = "LIDAR"
# A rotation by 180 degrees or more about one axis equals a smaller one about the opposite axis.
_MAX_ROTATION_DEG = 180.0


def error_transform(
    rotation_deg: float, translation_m: float, seed: int, key: str, timestamp: float
) -> Float64[np.ndarray, "4 4"]:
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
        The float64 transform, rotation in the upper left 3x3 block and the shift in the last
        column.
    """
    digest = hashlib.sha256(f"{seed}|{key}|{timestamp:.6f}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(math.radians(rotation_deg) * axis).as_matrix()
    transform[:3, 3] = translation_m * direction
    return transform


class SensorCalibrationError(BaseTransform):
    """Put the cameras, the LiDAR, or both, off their calibration by a fixed amount.

    Camera error: each camera's extrinsics are composed with its own error transform ``E_c``,
    acting in the camera frame as in ``CalibrationMisalignment``,
    ``lidar2cam' = E_c @ lidar2cam``. The images stay as they are, so the model projects
    between LiDAR and images with a wrong calibration. ``E_c`` is composed into ``noises``,
    as the misalignment augmentation records its noise, so ``LidarCameraFusion`` still finds
    the true camera center; when the sample carries ``calibration_statuses``, every camera is
    marked miscalibrated. In a pipeline with ``CalibrationMisalignment`` the transform goes
    after it, since that one overwrites the statuses.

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
        - camera_image_data, when a camera error is set.
        - point_cloud_data, when a LiDAR error is set.

    Optional keys:
        - camera_image_data, when only a LiDAR error is set: the cameras follow the points.

    Generated keys:
        - point_cloud_data: moved by the LiDAR error.
        - camera_image_data.lidar2cams / lidar2images: changed by both errors.
        - camera_image_data.noises: ``E_c``, composed with the noise already there.
        - camera_image_data.calibration_statuses: all miscalibrated after a camera error,
          when the sample carries them.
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
        if not (self.moves_cameras or self.moves_lidar):
            return model_gt_sample

        camera_image_data = model_gt_sample.camera_image_data
        if self.moves_cameras:
            # This is checked in the _validate_required_keys()
            camera_image_data = cast(BaseImages, camera_image_data)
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
            calibration_statuses = (
                None
                if camera_image_data.calibration_statuses is None
                else torch.full_like(
                    camera_image_data.calibration_statuses, CalibrationStatus.MISCALIBRATED.value
                )
            )
            camera_image_data = apply_camera_frame_noises(
                camera_image_data,
                torch.from_numpy(camera_errors).to(camera_image_data.lidar2cams),
                calibration_statuses,
            )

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
            # Points are rows, so they take the transposed rotation.
            point_cloud_data.rotate(
                torch.from_numpy(lidar_error[:3, :3].T).to(point_cloud_data.points)
            )
            point_cloud_data.translate(
                torch.from_numpy(lidar_error[:3, 3]).to(point_cloud_data.points)
            )
            if camera_image_data is not None:
                camera_image_data = camera_image_data.update_lidar_transformation_matrices(
                    torch.from_numpy(np.linalg.inv(lidar_error)).to(camera_image_data.lidar2cams)
                )

        return model_gt_sample._replace(camera_image_data=camera_image_data)
