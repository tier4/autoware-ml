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

"""Unit tests for the CalibrationMisalignment and TieredCalibrationMisalignment transforms."""

from __future__ import annotations

import math
import unittest

from hydra.utils import instantiate
from jaxtyping import Float32, Float64
from pydantic import ValidationError
import torch
from torch import Tensor
import transforms3d

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.camera_lidar.camera_lidar import (
    AxisActivation,
    CalibrationMisalignment,
    MagnitudeRange,
    TieredCalibrationMisalignment,
    TierRange,
    TranslationRange,
)
from autoware_ml.utils.calibration import CalibrationStatus


def _build_sample(num_cameras: int) -> ModelGTSample:
    """Build a sample with ``num_cameras`` pinhole cameras at distinct poses."""
    camera_intrinsics = torch.tensor(
        [[10.0, 0.0, 6.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    ).repeat(num_cameras, 1, 1)
    lidar2cams = torch.eye(4, dtype=torch.float32).repeat(num_cameras, 1, 1)
    # Give every camera its own translation so per-camera effects are distinguishable.
    lidar2cams[:, :3, 3] = torch.arange(num_cameras, dtype=torch.float32)[:, None] + 1.0
    homogeneous_intrinsics = torch.eye(4, dtype=torch.float32).repeat(num_cameras, 1, 1)
    homogeneous_intrinsics[:, :3, :3] = camera_intrinsics

    camera_image_data = BaseImages(
        images=torch.ones((num_cameras, 3, 8, 12), dtype=torch.float32),
        timestamps=torch.zeros(num_cameras, dtype=torch.float64),
        camera_intrinsics=camera_intrinsics,
        camera_names=[f"camera{index}" for index in range(num_cameras)],
        lidar2images=homogeneous_intrinsics @ lidar2cams,
        lidar2cams=lidar2cams,
        distortion_models=["plumb_bob"] * num_cameras,
        distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
        augmented_camera_intrinsics=camera_intrinsics.clone(),
        image_augmentation_matrices=torch.eye(4).repeat(num_cameras, 1, 1),
    )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=camera_image_data,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )


def _homogeneous(
    intrinsics: Float32[Tensor, "num_cameras 3 3"],
) -> Float32[Tensor, "num_cameras 4 4"]:
    """Pad 3x3 intrinsics to 4x4 homogeneous matrices."""
    homogeneous = torch.eye(4, dtype=intrinsics.dtype).repeat(intrinsics.shape[0], 1, 1)
    homogeneous[:, :3, :3] = intrinsics
    return homogeneous


class TestCalibrationMisalignmentInit(unittest.TestCase):
    """Constructor defaults and pydantic validation of the parameter groups."""

    def test_instantiation_defaults(self) -> None:
        transform = CalibrationMisalignment(probability=0.5)

        self.assertEqual(transform.activate, AxisActivation())
        self.assertEqual(transform.roll, MagnitudeRange())
        self.assertEqual(transform.pitch, MagnitudeRange())
        self.assertEqual(transform.yaw, MagnitudeRange())
        self.assertEqual(transform.translation, TranslationRange())
        for axis in ("x", "y", "z"):
            self.assertEqual(transform.translation.axis(axis), MagnitudeRange())

    def test_instantiation_single_axis(self) -> None:
        transform = CalibrationMisalignment(
            probability=0.5,
            activate=AxisActivation(roll=True),
            roll=MagnitudeRange(min_neg=1.0, max_neg=5.0, min_pos=2.0, max_pos=6.0),
        )

        self.assertTrue(transform.activate.roll)
        self.assertFalse(transform.activate.pitch)
        self.assertEqual(
            transform.roll,
            MagnitudeRange(min_neg=1.0, max_neg=5.0, min_pos=2.0, max_pos=6.0),
        )
        self.assertEqual(transform.pitch, MagnitudeRange())

    def test_instantiation_translation_group(self) -> None:
        transform = CalibrationMisalignment(
            probability=0.5,
            activate=AxisActivation(x=True, z=True),
            translation=TranslationRange(
                min_x_neg=0.1,
                max_x_neg=0.5,
                min_x_pos=0.2,
                max_x_pos=0.6,
                min_z_neg=0.3,
                max_z_neg=0.7,
            ),
        )

        self.assertTrue(transform.activate.x)
        self.assertFalse(transform.activate.y)
        self.assertTrue(transform.activate.z)
        self.assertEqual(
            transform.translation.axis("x"),
            MagnitudeRange(min_neg=0.1, max_neg=0.5, min_pos=0.2, max_pos=0.6),
        )
        self.assertEqual(transform.translation.axis("y"), MagnitudeRange())
        self.assertEqual(transform.translation.axis("z"), MagnitudeRange(min_neg=0.3, max_neg=0.7))

    def test_instantiation_accepts_model_instances(self) -> None:
        transform = CalibrationMisalignment(
            probability=0.5,
            activate=AxisActivation(yaw=True),
            yaw=MagnitudeRange(min_neg=1.0, max_neg=2.0),
            translation=TranslationRange(min_y_pos=0.1, max_y_pos=0.2),
        )

        self.assertTrue(transform.activate.yaw)
        self.assertEqual(transform.yaw, MagnitudeRange(min_neg=1.0, max_neg=2.0))
        self.assertEqual(transform.translation.axis("y"), MagnitudeRange(min_pos=0.1, max_pos=0.2))

    def test_validation_negative_magnitude(self) -> None:
        with self.assertRaisesRegex(ValidationError, "greater than or equal to 0"):
            CalibrationMisalignment(probability=0.5, roll=MagnitudeRange(min_neg=-1.0))

        with self.assertRaisesRegex(ValidationError, "greater than or equal to 0"):
            CalibrationMisalignment(probability=0.5, translation=TranslationRange(max_z_pos=-1.0))

    def test_validation_min_greater_than_max(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"min_neg \(5.0\) must be <= max_neg \(1.0\)"):
            CalibrationMisalignment(probability=0.5, roll=MagnitudeRange(min_neg=5.0, max_neg=1.0))

        with self.assertRaisesRegex(
            ValidationError, r"min_y_pos \(0.5\) must be <= max_y_pos \(0.1\)"
        ):
            CalibrationMisalignment(
                probability=0.5, translation=TranslationRange(min_y_pos=0.5, max_y_pos=0.1)
            )

    def test_validation_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValidationError, "Extra inputs are not permitted"):
            CalibrationMisalignment(probability=0.5, activate=AxisActivation(rol=True))

        with self.assertRaisesRegex(ValidationError, "Extra inputs are not permitted"):
            CalibrationMisalignment(probability=0.5, translation=TranslationRange(min_roll_neg=1.0))

    def test_config_groups_are_frozen(self) -> None:
        transform = CalibrationMisalignment(probability=0.5)

        with self.assertRaises(ValidationError):
            transform.activate.roll = True

    def test_missing_camera_image_data(self) -> None:
        transform = CalibrationMisalignment(probability=0.5)
        sample = _build_sample(1)._replace(camera_image_data=None)

        with self.assertRaisesRegex(KeyError, "Missing required key 'camera_image_data'"):
            transform(sample)


class TestCalibrationMisalignmentTransform(unittest.TestCase):
    """Behavior of the transform on a ModelGTSample."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.sample = _build_sample(num_cameras=2)
        self.roll_transform = CalibrationMisalignment(
            probability=1.0,
            activate=AxisActivation(roll=True),
            roll=MagnitudeRange(min_neg=5.0, max_neg=10.0, min_pos=5.0, max_pos=10.0),
        )

    def test_probability_zero_marks_calibrated(self) -> None:
        transform = CalibrationMisalignment(probability=0.0, activate=AxisActivation(roll=True))
        original = self.sample.camera_image_data

        output = transform(self.sample).camera_image_data

        torch.testing.assert_close(output.lidar2cams, original.lidar2cams)
        torch.testing.assert_close(output.lidar2images, original.lidar2images)
        self.assertIsNone(output.noises)
        self.assertTrue(
            torch.equal(
                output.calibration_statuses,
                torch.full((2,), CalibrationStatus.CALIBRATED.value, dtype=torch.int64),
            )
        )

    def test_probability_one_perturbs_extrinsics(self) -> None:
        original = self.sample.camera_image_data

        output = self.roll_transform(self.sample).camera_image_data

        self.assertFalse(torch.allclose(output.lidar2cams, original.lidar2cams))
        self.assertEqual(tuple(output.noises.shape), (2, 4, 4))
        self.assertTrue(
            torch.equal(
                output.calibration_statuses,
                torch.full((2,), CalibrationStatus.MISCALIBRATED.value, dtype=torch.int64),
            )
        )

    def test_noise_is_applied_in_camera_frame(self) -> None:
        original = self.sample.camera_image_data

        output = self.roll_transform(self.sample).camera_image_data

        # T_noisy = T_noise @ T_lidar2cam, per camera.
        torch.testing.assert_close(output.lidar2cams, output.noises @ original.lidar2cams)

    def test_lidar2images_follow_perturbed_extrinsics(self) -> None:
        output = self.roll_transform(self.sample).camera_image_data

        expected = _homogeneous(output.augmented_camera_intrinsics) @ output.lidar2cams
        torch.testing.assert_close(output.lidar2images, expected)

    def test_each_camera_draws_its_own_noise(self) -> None:
        output = self.roll_transform(self.sample).camera_image_data

        self.assertFalse(torch.allclose(output.noises[0], output.noises[1]))

    def test_no_active_axes_gives_identity_noise_but_miscalibrated(self) -> None:
        transform = CalibrationMisalignment(probability=1.0)
        original = self.sample.camera_image_data

        output = transform(self.sample).camera_image_data

        torch.testing.assert_close(output.lidar2cams, original.lidar2cams)
        torch.testing.assert_close(output.noises, torch.eye(4).repeat(2, 1, 1))
        self.assertTrue(
            torch.equal(
                output.calibration_statuses,
                torch.full((2,), CalibrationStatus.MISCALIBRATED.value, dtype=torch.int64),
            )
        )

    def test_input_sample_is_not_mutated(self) -> None:
        original_lidar2cams = self.sample.camera_image_data.lidar2cams.clone()

        self.roll_transform(self.sample)

        torch.testing.assert_close(self.sample.camera_image_data.lidar2cams, original_lidar2cams)
        self.assertIsNone(self.sample.camera_image_data.calibration_statuses)


class TestCalibrationMisalignmentSampling(unittest.TestCase):
    """Noise sampling helpers."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.transform = CalibrationMisalignment(probability=0.5)

    def test_rotation_matrix_matches_transforms3d_sxyz(self) -> None:
        roll, pitch, yaw = 0.3, -0.2, 0.7

        rotation = CalibrationMisalignment.rotation_matrix(roll, pitch, yaw)

        expected = torch.tensor(
            transforms3d.euler.euler2mat(roll, pitch, yaw, axes="sxyz"), dtype=torch.float32
        )
        torch.testing.assert_close(rotation, expected)

    def test_sample_noise_transform_translation_only(self) -> None:
        transform = CalibrationMisalignment(
            probability=1.0,
            activate=AxisActivation(x=True),
            translation=TranslationRange(
                min_x_neg=0.5, max_x_neg=0.5, min_x_pos=0.5, max_x_pos=0.5
            ),
        )

        noise = transform.sample_noise_transform()

        torch.testing.assert_close(noise[:3, :3], torch.eye(3))
        self.assertAlmostEqual(abs(float(noise[0, 3])), 0.5)
        self.assertEqual(float(noise[1, 3]), 0.0)
        self.assertEqual(float(noise[2, 3]), 0.0)

    def test_sample_noise_transform_respects_sign_and_range(self) -> None:
        # Only the x translation is active, so noise[0, 3] is the sampled component itself.
        transform = CalibrationMisalignment(
            probability=1.0,
            activate=AxisActivation(x=True),
            translation=TranslationRange(
                min_x_neg=1.0, max_x_neg=2.0, min_x_pos=3.0, max_x_pos=4.0
            ),
        )
        values = [float(transform.sample_noise_transform()[0, 3]) for _ in range(200)]

        negatives = [value for value in values if value < 0]
        positives = [value for value in values if value > 0]
        self.assertTrue(negatives and positives)
        self.assertTrue(all(-2.0 <= value <= -1.0 for value in negatives))
        self.assertTrue(all(3.0 <= value <= 4.0 for value in positives))

    def test_alter_calibration_shape(self) -> None:
        transform = CalibrationMisalignment(
            probability=1.0,
            activate=AxisActivation(roll=True),
            roll=MagnitudeRange(min_neg=1.0, max_neg=5.0, min_pos=1.0, max_pos=5.0),
        )
        lidar2cam = torch.eye(4)

        noisy, noise = transform.alter_calibration(lidar2cam)

        self.assertEqual(tuple(noisy.shape), (4, 4))
        self.assertEqual(tuple(noise.shape), (4, 4))
        torch.testing.assert_close(noisy, noise @ lidar2cam)
        # Only roll is active, so the noise is a rotation about x within the configured range.
        roll_degrees = math.degrees(math.atan2(float(noise[2, 1]), float(noise[2, 2])))
        self.assertTrue(1.0 <= abs(roll_degrees) <= 5.0)
        self.assertEqual(float(noise[0, 3]), 0.0)

    def test_alter_calibration_invalid_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "Transform must be 4x4 matrix"):
            self.transform.alter_calibration(torch.eye(3))

    def test_bounded_gaussian_values_in_range(self) -> None:
        samples = [self.transform.bounded_gaussian(2.0, 1.0, 5.0, 1.0) for _ in range(100)]

        self.assertTrue(all(1.0 <= sample <= 5.0 for sample in samples))

    def test_bounded_gaussian_invalid_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_value .* must be less than max_value"):
            self.transform.bounded_gaussian(center=1.0, min_value=5.0, max_value=1.0, scale=1.0)

    def test_bounded_gaussian_invalid_scale(self) -> None:
        with self.assertRaisesRegex(ValueError, "scale .* must be positive"):
            self.transform.bounded_gaussian(center=1.0, min_value=0.0, max_value=5.0, scale=0.0)


class _TieredCalibrationMisalignmentTestCase(unittest.TestCase):
    """Tiered recipe and helpers shared by the TieredCalibrationMisalignment tests."""

    SMALL_TIER = TierRange(
        min_rotation=0.1, max_rotation=0.3, min_translation=0.05, max_translation=0.15
    )
    LARGE_TIER = TierRange(
        min_rotation=0.3,
        max_rotation=8.0,
        min_translation=0.15,
        max_translation=1.0,
        log_uniform=True,
    )

    def setUp(self) -> None:
        torch.manual_seed(0)

    def build_transform(self, **overrides: object) -> TieredCalibrationMisalignment:
        """Build the transform with the tiered recipe, some of its arguments overridden."""
        arguments: dict[str, object] = {
            "probability": 1.0,
            "single_axis_probability": 0.5,
            "subset_axis_probability": 0.5,
            "small_tier_probability": 0.8,
            "small_tier": self.SMALL_TIER,
            "large_tier": self.LARGE_TIER,
        }
        arguments.update(overrides)
        return TieredCalibrationMisalignment(**arguments)

    @staticmethod
    def draw_components(
        transform: TieredCalibrationMisalignment, count: int
    ) -> Float64[Tensor, "count 6"]:
        """Draw ``count`` perturbations, one row of roll, pitch, yaw, x, y and z each."""
        return torch.stack([transform.sample_components() for _ in range(count)])


class TestTierRange(unittest.TestCase):
    """Validation of the tier ranges."""

    def test_rejects_non_positive_magnitude(self) -> None:
        """
        Input: a tier whose minimum rotation is zero.
        Expected: a tier may be drawn log-uniformly, so every bound must be positive.
        Check: ValidationError.
        """
        with self.assertRaises(ValidationError):
            TierRange(min_rotation=0.0, max_rotation=0.3, min_translation=0.05, max_translation=0.1)

    def test_rejects_reversed_range(self) -> None:
        """
        Input: a tier whose minimum translation exceeds its maximum.
        Expected: the range is refused at construction.
        Check: ValidationError naming min_translation.
        """
        with self.assertRaisesRegex(ValidationError, "min_translation"):
            TierRange(min_rotation=0.1, max_rotation=0.3, min_translation=0.2, max_translation=0.1)

    def test_rejects_unknown_field(self) -> None:
        """
        Input: a tier with a misspelled field.
        Expected: unknown fields are refused rather than ignored.
        Check: ValidationError.
        """
        with self.assertRaises(ValidationError):
            TierRange(
                min_rotation=0.1,
                max_rotation=0.3,
                min_translation=0.05,
                max_translation=0.1,
                log_uniform_rotation=True,
            )


class TestTieredCalibrationMisalignmentInit(_TieredCalibrationMisalignmentTestCase):
    """Constructor validation and Hydra instantiation."""

    def test_rejects_probability_outside_unit_interval(self) -> None:
        """
        Input: a small tier probability of 1.5.
        Expected: every probability must lie in [0, 1].
        Check: ValueError naming small_tier_probability.
        """
        with self.assertRaisesRegex(ValueError, "small_tier_probability must be in"):
            self.build_transform(small_tier_probability=1.5)

    def test_rejects_independent_draw_that_never_perturbs(self) -> None:
        """
        Input: a zero subset probability while the single axis branch is not always taken.
        Expected: the independent draw could never perturb an axis and would loop forever.
        Check: ValueError naming subset_axis_probability.
        """
        with self.assertRaisesRegex(ValueError, "subset_axis_probability must be positive"):
            self.build_transform(single_axis_probability=0.5, subset_axis_probability=0.0)

    def test_accepts_zero_subset_probability_with_single_axis_only(self) -> None:
        """
        Input: a zero subset probability with the single axis branch always taken.
        Expected: the independent draw is never reached, so the setting is valid.
        Check: the transform keeps the zero subset probability.
        """
        transform = self.build_transform(single_axis_probability=1.0, subset_axis_probability=0.0)

        self.assertEqual(transform.subset_axis_probability, 0.0)

    def test_builds_from_hydra_config(self) -> None:
        """
        Input: a Hydra config of the transform with both tiers as nested targets.
        Expected: the tiers are built as TierRange models, as in the task configs.
        Check: the instantiated tiers equal the recipe tiers.
        """
        tier_target = "autoware_ml.transforms.camera_lidar.camera_lidar.TierRange"
        transform = instantiate(
            {
                "_target_": (
                    "autoware_ml.transforms.camera_lidar.camera_lidar.TieredCalibrationMisalignment"
                ),
                "_convert_": "all",
                "probability": 0.5,
                "single_axis_probability": 0.5,
                "subset_axis_probability": 0.5,
                "small_tier_probability": 0.8,
                "small_tier": {"_target_": tier_target, **self.SMALL_TIER.model_dump()},
                "large_tier": {"_target_": tier_target, **self.LARGE_TIER.model_dump()},
            }
        )

        self.assertIsInstance(transform, TieredCalibrationMisalignment)
        self.assertEqual(transform.small_tier, self.SMALL_TIER)
        self.assertEqual(transform.large_tier, self.LARGE_TIER)


class TestTieredCalibrationMisalignmentSampling(_TieredCalibrationMisalignmentTestCase):
    """Axis, tier, magnitude and sign sampling."""

    def assert_magnitudes_within(self, magnitudes: Tensor, low: float, high: float) -> None:
        """Assert that every magnitude lies in ``[low, high]``."""
        self.assertGreaterEqual(float(magnitudes.min()), low)
        self.assertLessEqual(float(magnitudes.max()), high)

    def test_at_least_one_axis_is_perturbed(self) -> None:
        """
        Input: 2000 perturbations drawn with the tiered recipe.
        Expected: a camera with no perturbed axis would be calibrated but labelled
        miscalibrated, so every draw perturbs an axis.
        Check: every row has a non-zero entry.
        """
        components = self.draw_components(self.build_transform(), 2000)

        self.assertTrue(bool(((components != 0.0).sum(dim=1) >= 1).all()))

    def test_single_axis_branch_perturbs_exactly_one_axis(self) -> None:
        """
        Input: 600 perturbations with the single axis branch always taken.
        Expected: every draw perturbs exactly one axis, and every axis is drawn at some point.
        Check: one non-zero entry per row, and every column non-zero in some row.
        """
        perturbed = self.draw_components(self.build_transform(single_axis_probability=1.0), 600)

        self.assertTrue(bool(((perturbed != 0.0).sum(dim=1) == 1).all()))
        self.assertTrue(bool((perturbed != 0.0).any(dim=0).all()))

    def test_independent_branch_perturbs_several_axes(self) -> None:
        """
        Input: 600 perturbations with the independent draw always taken, each axis perturbed
        with probability 0.5.
        Expected: most draws perturb more than one axis.
        Check: more than half of the rows have several non-zero entries.
        """
        perturbed = self.draw_components(self.build_transform(single_axis_probability=0.0), 600)

        self.assertGreater(int(((perturbed != 0.0).sum(dim=1) > 1).sum()), 300)

    def test_small_tier_magnitudes_stay_in_range(self) -> None:
        """
        Input: 1000 perturbations drawn from the small tier only.
        Expected: rotations lie in [0.1, 0.3] degrees and translations in [0.05, 0.15] m.
        Check: the extremes of the non-zero magnitudes stay inside the ranges.
        """
        magnitudes = self.draw_components(self.build_transform(small_tier_probability=1.0), 1000)
        magnitudes = magnitudes.abs()

        self.assert_magnitudes_within(magnitudes[:, :3][magnitudes[:, :3] > 0], 0.1, 0.3)
        self.assert_magnitudes_within(magnitudes[:, 3:][magnitudes[:, 3:] > 0], 0.05, 0.15)

    def test_large_tier_magnitudes_stay_in_range(self) -> None:
        """
        Input: 1000 perturbations drawn from the large tier only.
        Expected: rotations lie in [0.3, 8] degrees and translations in [0.15, 1] m.
        Check: the extremes of the non-zero magnitudes stay inside the ranges.
        """
        magnitudes = self.draw_components(self.build_transform(small_tier_probability=0.0), 1000)
        magnitudes = magnitudes.abs()

        self.assert_magnitudes_within(magnitudes[:, :3][magnitudes[:, :3] > 0], 0.3, 8.0)
        self.assert_magnitudes_within(magnitudes[:, 3:][magnitudes[:, 3:] > 0], 0.15, 1.0)

    def test_every_axis_of_a_camera_draws_from_the_same_tier(self) -> None:
        """
        Input: 1000 perturbations of several axes each, with both tiers in use.
        Expected: one tier is drawn per camera, so no draw mixes a small and a large error.
        Check: no row has both a magnitude only the small tier reaches and one only the large
        tier reaches.
        """
        transform = self.build_transform(single_axis_probability=0.0)

        for row in self.draw_components(transform, 1000).abs():
            rotations, translations = row[:3][row[:3] > 0], row[3:][row[3:] > 0]
            small_only = bool((rotations < 0.3).any() or (translations < 0.15).any())
            large_only = bool((rotations > 0.3).any() or (translations > 0.15).any())
            self.assertFalse(small_only and large_only, f"mixed tiers in {row.tolist()}")

    def test_small_tier_is_uniform(self) -> None:
        """
        Input: 3000 single-axis perturbations from the small tier.
        Expected: a uniform draw over [0.1, 0.3] degrees has its median at the midpoint 0.2.
        Check: the median rotation magnitude is within 0.02 of 0.2.
        """
        transform = self.build_transform(single_axis_probability=1.0, small_tier_probability=1.0)

        magnitudes = self.draw_components(transform, 3000).abs()
        rotations = magnitudes[:, :3][magnitudes[:, :3] > 0]

        self.assertAlmostEqual(float(rotations.median()), 0.2, delta=0.02)

    def test_large_tier_is_log_uniform(self) -> None:
        """
        Input: 3000 single-axis perturbations from the large tier, drawn log-uniformly.
        Expected: a log-uniform draw over [0.3, 8] degrees has its median at the geometric
        mean, about 1.55, far below the 4.15 of a linear draw.
        Check: the median rotation magnitude is within 0.3 of the geometric mean.
        """
        transform = self.build_transform(single_axis_probability=1.0, small_tier_probability=0.0)

        magnitudes = self.draw_components(transform, 3000).abs()
        rotations = magnitudes[:, :3][magnitudes[:, :3] > 0]

        self.assertAlmostEqual(float(rotations.median()), math.sqrt(0.3 * 8.0), delta=0.3)

    def test_signs_are_balanced(self) -> None:
        """
        Input: 2000 perturbations drawn with the tiered recipe.
        Expected: every perturbed axis draws its sign at random.
        Check: the share of positive offsets is within 0.05 of one half.
        """
        components = self.draw_components(self.build_transform(), 2000)

        perturbed = components[components != 0.0]
        self.assertAlmostEqual(float((perturbed > 0).double().mean()), 0.5, delta=0.05)

    def test_sample_magnitude_of_a_degenerate_range_is_its_bound(self) -> None:
        """
        Input: a range whose bounds are equal, drawn log-uniformly.
        Expected: the only value of the range is returned without a draw.
        Check: the magnitude equals the bound.
        """
        self.assertEqual(TieredCalibrationMisalignment.sample_magnitude(0.2, 0.2, True), 0.2)

    def test_noise_transform_matches_the_components(self) -> None:
        """
        Input: a draw of the sampled components and the same random state replayed through
        sample_noise_transform.
        Expected: the noise rotates about the static x, y and z axes by the drawn angles and
        translates by the drawn offsets.
        Check: the noise equals transforms3d's sxyz rotation and the drawn translation.
        """
        transform = self.build_transform(single_axis_probability=0.0, small_tier_probability=0.0)
        torch.manual_seed(1)
        components = transform.sample_components()
        torch.manual_seed(1)

        noise = transform.sample_noise_transform()

        roll, pitch, yaw = (math.radians(float(angle)) for angle in components[:3])
        expected_rotation = torch.tensor(
            transforms3d.euler.euler2mat(roll, pitch, yaw, axes="sxyz"), dtype=torch.float32
        )
        torch.testing.assert_close(noise[:3, :3], expected_rotation)
        torch.testing.assert_close(noise[:3, 3], components[3:].to(torch.float32))
        torch.testing.assert_close(noise[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))


class TestTieredCalibrationMisalignmentTransform(_TieredCalibrationMisalignmentTestCase):
    """Application to the cameras of a sample, inherited from CalibrationMisalignment."""

    def setUp(self) -> None:
        super().setUp()
        self.sample = _build_sample(num_cameras=3)

    def test_probability_one_perturbs_and_labels_every_camera(self) -> None:
        """
        Input: a sample of three cameras and the transform always applied.
        Expected: every camera is perturbed in its own frame, its projection follows the
        perturbed extrinsics and it is labelled miscalibrated.
        Check: lidar2cams equal the noises times the inputs, lidar2images equal the intrinsics
        times lidar2cams, and every status is MISCALIBRATED.
        """
        original = self.sample.camera_image_data

        output = self.build_transform()(self.sample).camera_image_data

        torch.testing.assert_close(output.lidar2cams, output.noises @ original.lidar2cams)
        torch.testing.assert_close(
            output.lidar2images,
            _homogeneous(output.augmented_camera_intrinsics) @ output.lidar2cams,
        )
        self.assertTrue(
            torch.equal(
                output.calibration_statuses,
                torch.full((3,), CalibrationStatus.MISCALIBRATED.value, dtype=torch.int64),
            )
        )

    def test_probability_zero_keeps_every_camera_calibrated(self) -> None:
        """
        Input: a sample of three cameras and the transform never applied.
        Expected: the extrinsics are untouched and every camera is labelled calibrated.
        Check: lidar2cams equal the inputs, no noise is stored and every status is CALIBRATED.
        """
        original = self.sample.camera_image_data

        output = self.build_transform(probability=0.0)(self.sample).camera_image_data

        torch.testing.assert_close(output.lidar2cams, original.lidar2cams)
        self.assertIsNone(output.noises)
        self.assertTrue(
            torch.equal(
                output.calibration_statuses,
                torch.full((3,), CalibrationStatus.CALIBRATED.value, dtype=torch.int64),
            )
        )

    def test_each_camera_draws_its_own_perturbation(self) -> None:
        """
        Input: a sample of three cameras and the transform always applied.
        Expected: every camera draws its own axes, tier and magnitudes, and none is left
        unperturbed.
        Check: the noises differ pairwise and none equals the identity.
        """
        output = self.build_transform()(self.sample).camera_image_data

        self.assertFalse(torch.allclose(output.noises[0], output.noises[1]))
        self.assertFalse(torch.allclose(output.noises[1], output.noises[2]))
        for noise in output.noises:
            self.assertFalse(torch.allclose(noise, torch.eye(4)))


if __name__ == "__main__":
    unittest.main()
