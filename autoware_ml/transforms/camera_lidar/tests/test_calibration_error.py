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

"""Unit tests for the SensorCalibrationError transform."""

import copy
import math
import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.transforms.camera_lidar.calibration_error import (
    SensorCalibrationError,
    error_transform,
)
from autoware_ml.transforms.camera_lidar.camera_lidar import (
    AxisActivation,
    CalibrationMisalignment,
    LidarCameraFusion,
)
from autoware_ml.types.geometry import PointFeatureName
from autoware_ml.utils.calibration import CalibrationStatus

CAMERA_NAMES = ("CAM_FRONT", "CAM_LEFT", "CAM_BACK")
HEIGHT = 8
WIDTH = 12
FOCAL_LENGTH = 10.0
# Scale of the image-space resize the fixture's augmented intrinsics stand for.
RESIZE_SCALE = 0.5
POINTS = [[0.0, 0.0, 5.0, 0.25], [1.0, 0.0, 5.0, 0.5], [0.0, 1.0, 6.0, 0.75]]


def build_sample(
    with_points: bool = True, with_cameras: bool = True, with_statuses: bool = False
) -> ModelGTSample:
    """Build a sample with three points and three cameras at distinct poses.

    Every camera is shifted from the LiDAR origin by its index plus one along x and has its own
    image timestamp, so the draws of the cameras differ. The images count as resized by
    ``RESIZE_SCALE``: the augmented intrinsics differ from the raw ones, and ``lidar2images``
    is built from the augmented ones, as after an image-space transform.

    Args:
        with_points: Whether the sample carries the point cloud.
        with_cameras: Whether the sample carries the cameras.
        with_statuses: Whether the cameras carry ``calibration_statuses``, all calibrated.

    Returns:
        ModelGTSample holding the requested parts and no ground-truth boxes.
    """
    point_cloud_data = None
    if with_points:
        point_cloud_data = LiDARPoints(
            points=torch.tensor(POINTS, dtype=torch.float32),
            point_feature_names=[
                PointFeatureName.X,
                PointFeatureName.Y,
                PointFeatureName.Z,
                PointFeatureName.INTENSITY,
            ],
            timestamp=1700000000.25,
        )
    camera_image_data = None
    if with_cameras:
        num_cameras = len(CAMERA_NAMES)
        camera_intrinsics = torch.tensor(
            [[FOCAL_LENGTH, 0.0, WIDTH / 2], [0.0, FOCAL_LENGTH, HEIGHT / 2], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).repeat(num_cameras, 1, 1)
        augmented_camera_intrinsics = camera_intrinsics.clone()
        augmented_camera_intrinsics[:, :2] *= RESIZE_SCALE
        image_augmentation_matrices = BaseImages.identity_image_augmentation_matrices(
            camera_intrinsics
        )
        image_augmentation_matrices[:, 0, 0] = RESIZE_SCALE
        image_augmentation_matrices[:, 1, 1] = RESIZE_SCALE
        lidar2cams = torch.eye(4, dtype=torch.float32).repeat(num_cameras, 1, 1)
        lidar2cams[:, 0, 3] = torch.arange(1, num_cameras + 1, dtype=torch.float32)
        calibration_statuses = None
        if with_statuses:
            calibration_statuses = torch.full(
                (num_cameras,), CalibrationStatus.CALIBRATED.value, dtype=torch.int64
            )
        camera_image_data = BaseImages(
            images=torch.ones((num_cameras, 3, HEIGHT, WIDTH), dtype=torch.float32),
            timestamps=torch.tensor(
                [1700000000.25 + 0.01 * index for index in range(num_cameras)],
                dtype=torch.float64,
            ),
            camera_intrinsics=camera_intrinsics,
            camera_names=list(CAMERA_NAMES),
            lidar2images=compose_lidar2images(augmented_camera_intrinsics, lidar2cams),
            lidar2cams=lidar2cams,
            distortion_models=["plumb_bob"] * num_cameras,
            distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
            augmented_camera_intrinsics=augmented_camera_intrinsics,
            image_augmentation_matrices=image_augmentation_matrices,
            calibration_statuses=calibration_statuses,
        )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=point_cloud_data,
        camera_image_data=camera_image_data,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )


def with_noise(sample: ModelGTSample, shift_y: float) -> ModelGTSample:
    """Perturb every camera by a shift of ``shift_y`` along y, recorded in ``noises``."""
    noise = torch.eye(4).repeat(len(CAMERA_NAMES), 1, 1)
    noise[:, 1, 3] = shift_y
    noisy_lidar2cams = noise @ sample.camera_image_data.lidar2cams
    return sample._replace(
        camera_image_data=BaseImages.model_validate(
            sample.camera_image_data.model_copy(
                update={
                    "lidar2cams": noisy_lidar2cams,
                    "lidar2images": compose_lidar2images(
                        sample.camera_image_data.augmented_camera_intrinsics, noisy_lidar2cams
                    ),
                    "noises": noise,
                }
            )
        )
    )


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Angle of a 3x3 rotation matrix, in degrees."""
    return math.degrees(math.acos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))


def rotation_axis(rotation: np.ndarray) -> np.ndarray:
    """Unit axis of a 3x3 rotation matrix of an angle strictly between 0 and 180 degrees."""
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    return axis / np.linalg.norm(axis)


def camera_errors(before: ModelGTSample, after: ModelGTSample) -> np.ndarray:
    """The error that reached every camera: ``lidar2cam' @ inv(lidar2cam)``, in float64."""
    old = before.camera_image_data.lidar2cams.double().numpy()
    new = after.camera_image_data.lidar2cams.double().numpy()
    return new @ np.linalg.inv(old)


class TestErrorTransform(unittest.TestCase):
    """Unit tests for error_transform."""

    def test_rotation_and_shift_have_the_given_size(self) -> None:
        """Test that the drawn transform rotates by the given angle and shifts by the given length.

        Input: 2 degrees and 0.2 m, seed 0, key CAM_FRONT, one timestamp.
        Expected: a proper rotation of 2 degrees and a shift of length 0.2.
        Check: orthonormality, determinant, angle and shift length within 1e-9.
        """
        transform = error_transform(2.0, 0.2, 0, "CAM_FRONT", 1700000000.25)

        rotation = transform[:3, :3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=12)
        self.assertAlmostEqual(rotation_angle_deg(rotation), 2.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(transform[:3, 3])), 0.2, places=12)
        np.testing.assert_array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])

    def test_axis_and_direction_stay_across_magnitudes(self) -> None:
        """Test that a sweep over magnitudes keeps the axis and the direction of one draw.

        Input: 0.5 degrees with 0.05 m, and 2 degrees with 0.2 m, same seed, key and timestamp.
        Expected: the same rotation axis and the same shift direction.
        Check: the axes and the unit shifts within 1e-9.
        """
        small = error_transform(0.5, 0.05, 3, "CAM_LEFT", 12.5)
        large = error_transform(2.0, 0.2, 3, "CAM_LEFT", 12.5)

        np.testing.assert_allclose(
            rotation_axis(small[:3, :3]), rotation_axis(large[:3, :3]), atol=1e-9
        )
        np.testing.assert_allclose(small[:3, 3] / 0.05, large[:3, 3] / 0.2, atol=1e-9)

    def test_draw_depends_on_seed_key_and_timestamp_only(self) -> None:
        """Test that the draw repeats for the same inputs and changes with each of them.

        Input: one reference draw, the same draw again, and draws with another seed, another
        key and another timestamp.
        Expected: the repeat is identical, each changed input gives another axis.
        Check: exact equality, and an axis difference above 1e-3.
        """
        reference = error_transform(1.0, 0.1, 0, "CAM_FRONT", 1.0)

        np.testing.assert_array_equal(reference, error_transform(1.0, 0.1, 0, "CAM_FRONT", 1.0))
        for other in (
            error_transform(1.0, 0.1, 1, "CAM_FRONT", 1.0),
            error_transform(1.0, 0.1, 0, "CAM_LEFT", 1.0),
            error_transform(1.0, 0.1, 0, "CAM_FRONT", 1.1),
        ):
            difference = np.abs(rotation_axis(other[:3, :3]) - rotation_axis(reference[:3, :3]))
            self.assertGreater(float(difference.max()), 1e-3)


class TestSensorCalibrationError(unittest.TestCase):
    """Unit tests for the SensorCalibrationError transform."""

    def test_defaults_change_nothing(self) -> None:
        """Test that the transform with its default arguments leaves the sample as it is.

        Input: a sample with points and cameras, the transform with no error set.
        Expected: points, extrinsics and projections equal to a copy taken before the call.
        Check: exact equality of each tensor.
        """
        sample = build_sample()
        before = copy.deepcopy(sample)

        result = SensorCalibrationError()(sample)

        torch.testing.assert_close(
            result.point_cloud_data.points, before.point_cloud_data.points, rtol=0, atol=0
        )
        for field in ("lidar2cams", "lidar2images"):
            torch.testing.assert_close(
                getattr(result.camera_image_data, field),
                getattr(before.camera_image_data, field),
                rtol=0,
                atol=0,
            )

    def test_camera_error_reaches_every_camera_with_its_own_axis(self) -> None:
        """Test that a camera error rotates and shifts every camera by the set amount.

        Input: a camera error of 2 degrees and 0.1 m.
        Expected: every camera's error has a 2 degree rotation and a 0.1 m shift, each camera
        its own axis, the points untouched, and ``lidar2images`` rebuilt from the new extrinsics.
        Check: the error per camera (float32 tolerance), the axes, the points and the
        projections.
        """
        sample = build_sample()
        before = copy.deepcopy(sample)

        result = SensorCalibrationError(camera_rotation_deg=2.0, camera_translation_m=0.1)(sample)

        errors = camera_errors(before, result)
        for error in errors:
            self.assertAlmostEqual(rotation_angle_deg(error[:3, :3]), 2.0, delta=1e-3)
            self.assertAlmostEqual(float(np.linalg.norm(error[:3, 3])), 0.1, delta=1e-5)
        axes = [rotation_axis(error[:3, :3]) for error in errors]
        self.assertGreater(float(np.abs(axes[0] - axes[1]).max()), 1e-2)
        torch.testing.assert_close(
            result.point_cloud_data.points, before.point_cloud_data.points, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result.camera_image_data.lidar2images,
            compose_lidar2images(
                result.camera_image_data.augmented_camera_intrinsics,
                result.camera_image_data.lidar2cams,
            ),
        )

    def test_camera_error_without_points(self) -> None:
        """Test that a camera error also applies to a sample without points.

        Input: a sample with cameras only and a camera rotation of 1 degree.
        Expected: every camera's error has a 1 degree rotation, no point cloud.
        Check: the angle per camera (float32 tolerance) and the point cloud.
        """
        sample = build_sample(with_points=False)
        before = copy.deepcopy(sample)

        result = SensorCalibrationError(camera_rotation_deg=1.0)(sample)

        for error in camera_errors(before, result):
            self.assertAlmostEqual(rotation_angle_deg(error[:3, :3]), 1.0, delta=1e-3)
        self.assertIsNone(result.point_cloud_data)

    def test_camera_error_is_recorded_as_noise(self) -> None:
        """Test that a camera error is composed into ``noises`` and marks every camera.

        Input: a sample with calibration statuses whose extrinsics already carry a noise
        ``N`` (a 0.3 m shift along y), and a camera error of 2 degrees and 0.5 m.
        Expected: ``noises`` equals ``E_c @ N`` for every camera, every status is
        miscalibrated, and ``LidarCameraFusion.camera_center_in_lidar`` still finds the true
        camera center, ``(-(i + 1), 0, 0)`` for camera i.
        Check: the noises, the statuses and the centers within float32 tolerance.
        """
        sample = with_noise(build_sample(with_statuses=True), shift_y=0.3)
        old_noise = sample.camera_image_data.noises.clone()
        before = copy.deepcopy(sample)

        result = SensorCalibrationError(camera_rotation_deg=2.0, camera_translation_m=0.5)(sample)

        images = result.camera_image_data
        timestamps = before.camera_image_data.timestamps.tolist()
        for index, (name, timestamp) in enumerate(zip(CAMERA_NAMES, timestamps)):
            np.testing.assert_allclose(
                images.noises[index].double().numpy(),
                error_transform(2.0, 0.5, 0, name, timestamp) @ old_noise[index].double().numpy(),
                atol=1e-5,
            )
            np.testing.assert_allclose(
                LidarCameraFusion.camera_center_in_lidar(
                    images.lidar2cams[index].double().numpy(),
                    images.noises[index].double().numpy(),
                ),
                [-(index + 1.0), 0.0, 0.0],
                atol=1e-5,
            )
        torch.testing.assert_close(
            images.calibration_statuses,
            torch.full((len(CAMERA_NAMES),), CalibrationStatus.MISCALIBRATED.value),
        )

    def test_camera_error_before_a_skipped_misalignment_stays_miscalibrated(self) -> None:
        """Test that the camera error's statuses survive a later skipped misalignment.

        Input: a sample with calibrated statuses, a camera error of 1 degree, then
        ``CalibrationMisalignment`` with probability 0, as in a test pipeline that places the
        error before the augmentation.
        Expected: every camera miscalibrated, and the noise is still the camera error.
        Check: the statuses and the noises within float32 tolerance.
        """
        sample = build_sample(with_statuses=True)
        timestamps = sample.camera_image_data.timestamps.tolist()

        result = CalibrationMisalignment(probability=0.0, activate=AxisActivation(roll=True))(
            SensorCalibrationError(camera_rotation_deg=1.0)(sample)
        )

        torch.testing.assert_close(
            result.camera_image_data.calibration_statuses,
            torch.full((len(CAMERA_NAMES),), CalibrationStatus.MISCALIBRATED.value),
        )
        for index, (name, timestamp) in enumerate(zip(CAMERA_NAMES, timestamps)):
            np.testing.assert_allclose(
                result.camera_image_data.noises[index].double().numpy(),
                error_transform(1.0, 0.0, 0, name, timestamp),
                atol=1e-6,
            )

    def test_camera_error_keeps_missing_statuses_missing(self) -> None:
        """Test that a camera error adds no statuses to a sample that has none.

        Input: a sample without calibration statuses and a camera shift of 0.1 m.
        Expected: no statuses, since a sample without them is not part of a calibration task.
        Check: the statuses are None.
        """
        result = SensorCalibrationError(camera_translation_m=0.1)(build_sample())

        self.assertIsNone(result.camera_image_data.calibration_statuses)

    def test_lidar_error_keeps_noises_and_statuses(self) -> None:
        """Test that a LiDAR error leaves the noise record and the statuses as they are.

        Input: a sample with calibrated statuses, once without a noise and once whose cameras
        already carry a noise ``N`` (a 0.3 m shift along y), and a LiDAR error of 1 degree and
        0.2 m.
        Expected: no noise stays no noise and ``N`` stays ``N``, since the cameras follow the
        points and the noise acts in the camera frame; every camera is still calibrated.
        Check: the noises exactly and the statuses.
        """
        for noise_y in (None, 0.3):
            with self.subTest(noise_y=noise_y):
                sample = build_sample(with_statuses=True)
                if noise_y is not None:
                    sample = with_noise(sample, shift_y=noise_y)
                old_noise = sample.camera_image_data.noises
                old_noise = None if old_noise is None else old_noise.clone()

                result = SensorCalibrationError(lidar_rotation_deg=1.0, lidar_translation_m=0.2)(
                    sample
                )

                if old_noise is None:
                    self.assertIsNone(result.camera_image_data.noises)
                else:
                    torch.testing.assert_close(
                        result.camera_image_data.noises, old_noise, rtol=0.0, atol=0.0
                    )
                torch.testing.assert_close(
                    result.camera_image_data.calibration_statuses,
                    torch.full((len(CAMERA_NAMES),), CalibrationStatus.CALIBRATED.value),
                )

    def test_camera_error_follows_error_transform(self) -> None:
        """Test that each camera's error is the draw of its name and image timestamp.

        Input: a camera error of 1 degree and 0.05 m, seed 7.
        Expected: camera i's error equals ``error_transform(1, 0.05, 7, name_i, timestamp_i)``.
        Check: every error within float32 tolerance.
        """
        sample = build_sample()
        before = copy.deepcopy(sample)

        result = SensorCalibrationError(camera_rotation_deg=1.0, camera_translation_m=0.05, seed=7)(
            sample
        )

        timestamps = before.camera_image_data.timestamps.tolist()
        for error, name, timestamp in zip(camera_errors(before, result), CAMERA_NAMES, timestamps):
            np.testing.assert_allclose(
                error, error_transform(1.0, 0.05, 7, name, timestamp), atol=1e-5
            )

    def test_lidar_error_moves_the_points_and_the_cameras_follow(self) -> None:
        """Test that a LiDAR error moves the points while every camera still sees them unchanged.

        Input: a LiDAR error of 2 degrees and 0.2 m, seed 0.
        Expected: every point moved by the draw of the point cloud's timestamp, intensities
        kept, and each point projected by the new ``lidar2images`` to the same image position
        as the old point by the old one.
        Check: coordinates, intensities and projections within float32 tolerance.
        """
        sample = build_sample()
        before = copy.deepcopy(sample)
        expected = error_transform(2.0, 0.2, 0, "LIDAR", before.point_cloud_data.timestamp)

        result = SensorCalibrationError(lidar_rotation_deg=2.0, lidar_translation_m=0.2)(sample)

        old_coords = before.point_cloud_data.coords.double().numpy()
        new_coords = result.point_cloud_data.coords.double().numpy()
        np.testing.assert_allclose(
            new_coords, old_coords @ expected[:3, :3].T + expected[:3, 3], atol=1e-5
        )
        torch.testing.assert_close(
            result.point_cloud_data.points[:, 3], before.point_cloud_data.points[:, 3]
        )
        old_h = np.concatenate([old_coords, np.ones((len(POINTS), 1))], axis=1)
        new_h = np.concatenate([new_coords, np.ones((len(POINTS), 1))], axis=1)
        old_proj = before.camera_image_data.lidar2images.double().numpy() @ old_h.T
        new_proj = result.camera_image_data.lidar2images.double().numpy() @ new_h.T
        np.testing.assert_allclose(
            new_proj[:, :2] / new_proj[:, 2:3], old_proj[:, :2] / old_proj[:, 2:3], atol=1e-4
        )

    def test_lidar_error_without_cameras(self) -> None:
        """Test that a LiDAR error also applies to a sample without cameras.

        Input: a sample with points only and a LiDAR shift of 0.5 m.
        Expected: every point moved by 0.5 m, no camera data.
        Check: the per-point move and the camera data.
        """
        sample = build_sample(with_cameras=False)
        before = copy.deepcopy(sample)

        result = SensorCalibrationError(lidar_translation_m=0.5)(sample)

        moves = (result.point_cloud_data.coords - before.point_cloud_data.coords).norm(dim=1)
        torch.testing.assert_close(moves, torch.full((len(POINTS),), 0.5))
        self.assertIsNone(result.camera_image_data)

    def test_camera_and_lidar_errors_compose(self) -> None:
        """Test that both errors at once give ``E_c @ lidar2cam @ inv(E_l)`` for every camera.

        Input: a camera error of 1 degree and a LiDAR error of 0.2 m, seed 0.
        Expected: each camera's extrinsics equal the composition of its draw, the old
        extrinsics and the inverse LiDAR draw, and its noise is the camera draw alone, since
        the LiDAR error moves the cameras with the points.
        Check: every matrix within float32 tolerance.
        """
        sample = build_sample()
        before = copy.deepcopy(sample)
        lidar = error_transform(0.0, 0.2, 0, "LIDAR", before.point_cloud_data.timestamp)

        result = SensorCalibrationError(camera_rotation_deg=1.0, lidar_translation_m=0.2)(sample)

        old = before.camera_image_data.lidar2cams.double().numpy()
        timestamps = before.camera_image_data.timestamps.tolist()
        for index, (name, timestamp) in enumerate(zip(CAMERA_NAMES, timestamps)):
            camera = error_transform(1.0, 0.0, 0, name, timestamp)
            np.testing.assert_allclose(
                result.camera_image_data.lidar2cams[index].double().numpy(),
                camera @ old[index] @ np.linalg.inv(lidar),
                atol=1e-5,
            )
            np.testing.assert_allclose(
                result.camera_image_data.noises[index].double().numpy(), camera, atol=1e-6
            )

    def test_missing_sensor_raises(self) -> None:
        """Test that an error of a sensor the sample lacks is refused.

        Input: a LiDAR error on a sample without points, and a camera error on a sample
        without cameras.
        Expected: a KeyError for each.
        Check: assertRaises.
        """
        with self.assertRaises(KeyError):
            SensorCalibrationError(lidar_rotation_deg=1.0)(build_sample(with_points=False))
        with self.assertRaises(KeyError):
            SensorCalibrationError(camera_translation_m=0.1)(build_sample(with_cameras=False))

    def test_invalid_magnitudes_raise(self) -> None:
        """Test that rotations outside [0, 180) degrees and bad shifts are refused.

        Input: rotations -1, 180 and NaN degrees, shifts -0.1, NaN and inf metres, for the
        camera and the LiDAR.
        Expected: a ValueError naming the argument for each.
        Check: assertRaisesRegex.
        """
        for name in ("camera_rotation_deg", "lidar_rotation_deg"):
            for value in (-1.0, 180.0, math.nan):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        SensorCalibrationError(**{name: value})
        for name in ("camera_translation_m", "lidar_translation_m"):
            for value in (-0.1, math.nan, math.inf):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        SensorCalibrationError(**{name: value})


if __name__ == "__main__":
    unittest.main()
