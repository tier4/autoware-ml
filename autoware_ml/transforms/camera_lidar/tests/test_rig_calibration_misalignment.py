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

"""Tests of the rig calibration misalignment."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.camera_lidar.camera_lidar import (
    RigTieredCalibrationMisalignment,
    TierRange,
)
from autoware_ml.utils.calibration import CalibrationStatus

HEIGHT, WIDTH = 120, 160
FOCAL = 100.0
POINT = np.array([0.3, -0.2, 2.0])  # a point in the camera frame (lidar2cam = identity)


def _sample(image: torch.Tensor | None = None) -> ModelGTSample:
    intrinsics = torch.tensor(
        [[FOCAL, 0.0, WIDTH / 2], [0.0, FOCAL, HEIGHT / 2], [0.0, 0.0, 1.0]], dtype=torch.float32
    )[None]
    lidar2cams = torch.eye(4, dtype=torch.float32)[None]
    homogeneous = torch.eye(4, dtype=torch.float32)[None].clone()
    homogeneous[:, :3, :3] = intrinsics
    images = torch.ones((1, 3, HEIGHT, WIDTH)) if image is None else image[None]
    camera_image_data = BaseImages(
        images=images,
        timestamps=torch.zeros(1, dtype=torch.float64),
        camera_intrinsics=intrinsics,
        camera_names=["camera0"],
        lidar2images=homogeneous @ lidar2cams,
        lidar2cams=lidar2cams,
        distortion_models=["plumb_bob"],
        distortion_coefficients=[torch.zeros(5)],
        augmented_camera_intrinsics=intrinsics.clone(),
        image_augmentation_matrices=torch.eye(4)[None],
    )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=camera_image_data,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )


def _image_with_spot() -> torch.Tensor:
    """A black image with a bright 5x5 spot where POINT projects."""
    image = torch.zeros((3, HEIGHT, WIDTH))
    u = int(round(FOCAL * POINT[0] / POINT[2] + WIDTH / 2))
    v = int(round(FOCAL * POINT[1] / POINT[2] + HEIGHT / 2))
    image[:, v - 2 : v + 3, u - 2 : u + 3] = 1.0
    return image


def _spot_center(image: torch.Tensor) -> np.ndarray:
    weight = image[0].numpy()
    rows, cols = np.nonzero(weight > 0.5)
    return np.array([cols.mean(), rows.mean()])


def _projection(camera_image_data: BaseImages) -> np.ndarray:
    projected = camera_image_data.lidar2images[0].numpy().astype(np.float64) @ np.append(POINT, 1.0)
    return projected[:2] / projected[2]


def _transform(**overrides) -> RigTieredCalibrationMisalignment:
    settings = {
        "probability": 0.5,
        "single_axis_probability": 1.0,
        "subset_axis_probability": 0.5,
        "small_tier_probability": 1.0,
        "small_tier": TierRange(
            min_rotation=1.0, max_rotation=1.0, min_translation=0.05, max_translation=0.05
        ),
        "large_tier": TierRange(
            min_rotation=2.0, max_rotation=3.0, min_translation=0.2, max_translation=0.3
        ),
        "rig_max_rotation": 3.0,
        "rig_max_pixels": 1000.0,
        "image_side_probability": 0.5,
        "valid_margin": 0,
    }
    settings.update(overrides)
    return RigTieredCalibrationMisalignment(**settings)


class TestRigTieredCalibrationMisalignment(unittest.TestCase):
    def test_calibrated_rig_keeps_image_and_points_aligned(self) -> None:
        """
        Input: an image with a bright spot where a point projects, the rig alone (calibrated).
        Expected: image and projection move together, the spot stays on the projected point.
        Check: over several rigs, the spot centre is within 1 px of the new projection, and the
            rig moved the point by more than 2 px in at least one of them.
        """
        torch.manual_seed(0)
        # A rotated view can never cover the whole image, so the rig needs a margin to move at all
        transform = _transform(valid_margin=15)
        moves = []
        for _ in range(5):
            output = transform.on_skip(_sample(_image_with_spot())).camera_image_data
            projection = _projection(output)
            self.assertLess(np.abs(_spot_center(output.images[0]) - projection).max(), 1.0)
            moves.append(np.abs(projection - _projection(_sample().camera_image_data)).max())
            self.assertEqual(
                int(output.calibration_statuses[0]), CalibrationStatus.CALIBRATED.value
            )
        self.assertGreater(max(moves), 2.0)

    def test_image_side_error_moves_the_image_and_keeps_the_points(self) -> None:
        """
        Input: no rig, a single 1 degree rotation error forced to the image side, a margin of
            5 px that the 1.7 px turn keeps valid.
        Expected: the extrinsics keep only the translation-free identity, the image moves, the
            label is miscalibrated.
        Check: the projection is unchanged and the spot moved by about f * tan(1 deg) = 1.7 px.
        """
        torch.manual_seed(0)
        transform = _transform(rig_max_rotation=0.0, image_side_probability=1.0, valid_margin=5)
        roll_only = torch.tensor([True, False, False, False, False, False])
        with mock.patch.object(transform, "sample_active_axes", return_value=roll_only):
            output = transform.transform(_sample(_image_with_spot())).camera_image_data
        before = _projection(_sample().camera_image_data)
        np.testing.assert_allclose(_projection(output), before, atol=1e-4)
        moved = np.abs(_spot_center(output.images[0]) - before).max()
        self.assertGreater(moved, 1.0)
        self.assertLess(moved, 3.0)
        self.assertEqual(int(output.calibration_statuses[0]), CalibrationStatus.MISCALIBRATED.value)

    def test_dots_side_error_moves_the_points_by_the_same_amount(self) -> None:
        """
        Input: the same forced 1 degree roll error, kept on the extrinsics side.
        Expected: the image stays, the projection moves; the offset between spot and projection
            has the size of the image-side case.
        Check: the spot is unchanged and the projection moved by 1-3 px.
        """
        torch.manual_seed(0)
        transform = _transform(rig_max_rotation=0.0, image_side_probability=0.0)
        roll_only = torch.tensor([True, False, False, False, False, False])
        with mock.patch.object(transform, "sample_active_axes", return_value=roll_only):
            output = transform.transform(_sample(_image_with_spot())).camera_image_data
        before = _projection(_sample().camera_image_data)
        np.testing.assert_allclose(
            _spot_center(output.images[0]), _spot_center(_image_with_spot()), atol=0.5
        )
        moved = np.abs(_projection(output) - before).max()
        self.assertGreater(moved, 1.0)
        self.assertLess(moved, 3.0)

    def test_image_side_error_breaking_the_margin_goes_to_the_extrinsics(self) -> None:
        """
        Input: no rig possible, a single 1 degree rotation error forced to the image side, a
            margin of 1 px that the 1.7 px turn breaks.
        Expected: after the failed rig draws the error goes into the extrinsics, exactly as its
            dots-side draw; the image is not warped.
        Check: images, extrinsics and noises equal those of the same draw with the image side
            off, and the spot did not move.
        """
        roll_only = torch.tensor([True, False, False, False, False, False])
        outputs = []
        for image_side_probability in (1.0, 0.0):
            torch.manual_seed(0)
            transform = _transform(
                rig_max_rotation=0.0, image_side_probability=image_side_probability, valid_margin=1
            )
            with mock.patch.object(transform, "sample_active_axes", return_value=roll_only):
                outputs.append(transform.transform(_sample(_image_with_spot())).camera_image_data)
        forced, dots_side = outputs
        torch.testing.assert_close(forced.noises, dots_side.noises, rtol=0, atol=0)
        torch.testing.assert_close(forced.lidar2cams, dots_side.lidar2cams, rtol=0, atol=0)
        torch.testing.assert_close(forced.images, dots_side.images, rtol=0, atol=0)
        np.testing.assert_allclose(
            _spot_center(forced.images[0]), _spot_center(_image_with_spot()), atol=1e-6
        )
        self.assertFalse(torch.equal(forced.noises[0], torch.eye(4, dtype=forced.noises.dtype)))

    def test_warp_stays_valid_inside_the_margin(self) -> None:
        """
        Input: an all-ones image, a large rig and a 20 px margin.
        Expected: every pixel inside the margin stays valid.
        Check: no zero pixel inside the margin over several draws.
        """
        torch.manual_seed(1)
        transform = _transform(rig_max_rotation=5.0, valid_margin=20)
        for _ in range(10):
            image = transform.on_skip(_sample()).camera_image_data.images[0]
            self.assertGreater(float(image[:, 20:-20, 20:-20].min()), 0.99)


if __name__ == "__main__":
    unittest.main()
