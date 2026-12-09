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

"""Unit tests for the image transforms."""

import unittest
from unittest import mock

from jaxtyping import Float32
import numpy as np
import torch
from torch import Tensor
from torchvision import tv_tensors
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.image.image import (
    ColorJitterParameters,
    ColorJitterWithChannelShuffle,
    PhotometricDistortion,
)
from autoware_ml.transforms.tests.replayed_draws import ReplayedDraws


def solid_color_images(
    rgb: tuple[float, float, float], num_cameras: int = 1, height: int = 2, width: int = 3
) -> Float32[Tensor, "num_cameras 3 height width"]:
    """Build images filled with one RGB color.

    Args:
        rgb: The color of every pixel, in [0, 1].
        num_cameras: Number of cameras.
        height: Image height.
        width: Image width.

    Returns:
        Images of the given size filled with the color.
    """
    color = torch.tensor(rgb, dtype=torch.float32).view(1, 3, 1, 1)
    return color.expand(num_cameras, 3, height, width).clone()


class ImageTransformTestCase(unittest.TestCase):
    """Builders of samples holding only camera images, shared by the image transform tests."""

    def setUp(self) -> None:
        """Seed the random generators for reproducible sampling."""
        np.random.seed(0)
        torch.manual_seed(0)

    def build_multi_task_gt_sample(
        self,
        images: Float32[Tensor, "num_cameras num_channels height width"],
    ) -> ModelGTSample:
        """Build a minimal sample holding only camera image data.

        Args:
            images: Images the sample holds.

        Returns:
            ModelGTSample holding the given images and identity camera matrices.
        """
        num_cameras = images.shape[0]
        camera_image_data = BaseImages(
            images=images,
            timestamps=torch.zeros(num_cameras, dtype=torch.float64),
            camera_intrinsics=torch.eye(3).repeat(num_cameras, 1, 1),
            camera_names=[f"camera{index}" for index in range(num_cameras)],
            lidar2images=torch.eye(4).repeat(num_cameras, 1, 1),
            lidar2cams=torch.eye(4).repeat(num_cameras, 1, 1),
            distortion_models=["plumb_bob"] * num_cameras,
            distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
            augmented_camera_intrinsics=torch.eye(3).repeat(num_cameras, 1, 1),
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

    def build_random_images(self, num_cameras: int = 2) -> Float32[Tensor, "num_cameras 3 4 5"]:
        """Build random RGB images with pixel values in [0, 1].

        Args:
            num_cameras: Number of cameras.

        Returns:
            Random images in the unit range the loader serves.
        """
        return torch.rand((num_cameras, 3, 4, 5), dtype=torch.float32)


class TestPhotometricDistortion(ImageTransformTestCase):
    """Unit tests for the PhotometricDistortion transform."""

    def distort(
        self,
        images: Float32[Tensor, "num_cameras 3 height width"],
        transform: PhotometricDistortion,
    ) -> Float32[Tensor, "num_cameras 3 height width"]:
        """Run the transform on images and return the distorted images.

        Args:
            images: The images to distort.
            transform: The transform to run.

        Returns:
            The distorted images.
        """
        output = transform(self.build_multi_task_gt_sample(images))
        assert output.camera_image_data is not None
        return output.camera_image_data.images

    def test_all_distortions_modify_the_images(self) -> None:
        """Test that enabling every distortion changes the pixels but keeps shape and dtype."""
        images = self.build_random_images()
        sample = self.build_multi_task_gt_sample(images)
        transform = PhotometricDistortion(
            probability=1.0, brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1
        )

        output = transform(sample)

        assert output.camera_image_data is not None
        assert sample.camera_image_data is not None
        distorted_images = output.camera_image_data.images
        self.assertEqual(distorted_images.shape, images.shape)
        self.assertEqual(distorted_images.dtype, torch.float32)
        self.assertFalse(torch.equal(distorted_images, images))
        # The output is a new container, the input is left untouched.
        self.assertIsNot(output.camera_image_data, sample.camera_image_data)
        self.assertTrue(torch.equal(sample.camera_image_data.images, images))

    def test_output_stays_in_unit_range(self) -> None:
        """Test that strong distortions never push the pixels outside [0, 1]."""
        images = self.build_random_images()
        transform = PhotometricDistortion(probability=None, brightness=1.0, contrast=1.0)

        distorted_images = self.distort(images, transform)

        self.assertGreaterEqual(float(distorted_images.min()), 0.0)
        self.assertLessEqual(float(distorted_images.max()), 1.0 + 1e-6)

    def test_no_distortion_keeps_the_images(self) -> None:
        """Test that a transform with every deviation at zero only round-trips through HSV."""
        images = self.build_random_images()

        distorted_images = self.distort(images, PhotometricDistortion(probability=None))

        self.assertTrue(torch.allclose(distorted_images, images, atol=1e-5))

    def test_brightness_scales_the_pixels(self) -> None:
        """Test that the brightness factor scales every channel of a color."""
        images = solid_color_images((0.8, 0.4, 0.2))
        transform = PhotometricDistortion(probability=None, brightness=0.5)

        with mock.patch("autoware_ml.transforms.image.image.np.random.uniform", return_value=0.5):
            distorted_images = self.distort(images, transform)

        self.assertTrue(torch.allclose(distorted_images, images * 0.5, atol=1e-5))

    def test_contrast_stretches_around_mid_gray(self) -> None:
        """Test that the contrast factor moves gray levels away from mid-gray."""
        # (0.75 - 0.5) * 2 + 0.5 = 1.0, the maximum.
        images = solid_color_images((0.75, 0.75, 0.75))
        transform = PhotometricDistortion(probability=None, contrast=1.0)

        with mock.patch("autoware_ml.transforms.image.image.np.random.uniform", return_value=2.0):
            distorted_images = self.distort(images, transform)

        self.assertTrue(torch.allclose(distorted_images, torch.full_like(images, 1.0), atol=1e-5))

    def test_contrast_clips_at_the_unit_range(self) -> None:
        """Test that a contrast stretch past the range saturates at one."""
        images = solid_color_images((0.9, 0.9, 0.9))
        transform = PhotometricDistortion(probability=None, contrast=1.0)

        with mock.patch("autoware_ml.transforms.image.image.np.random.uniform", return_value=2.0):
            distorted_images = self.distort(images, transform)

        self.assertTrue(torch.allclose(distorted_images, torch.full_like(images, 1.0), atol=1e-5))

    def test_saturation_leaves_gray_untouched_and_desaturates_colors(self) -> None:
        """Test that the saturation factor has no effect on gray and pulls colors towards it."""
        transform = PhotometricDistortion(probability=None, saturation=1.0)
        gray_images = solid_color_images((0.4, 0.4, 0.4))
        red_images = solid_color_images((1.0, 0.0, 0.0))

        with mock.patch("autoware_ml.transforms.image.image.np.random.uniform", return_value=0.0):
            distorted_gray_images = self.distort(gray_images, transform)
            distorted_red_images = self.distort(red_images, transform)

        self.assertTrue(torch.allclose(distorted_gray_images, gray_images, atol=1e-5))
        # A fully desaturated red keeps its value, hence becomes white.
        self.assertTrue(
            torch.allclose(distorted_red_images, torch.full_like(red_images, 1.0), atol=1e-5)
        )

    def test_hue_shift_rotates_the_colors(self) -> None:
        """Test that a third-of-a-turn hue shift maps red onto green in RGB order."""
        red_images = solid_color_images((1.0, 0.0, 0.0))
        transform = PhotometricDistortion(probability=None, hue=0.5)

        # The sampled deviation is a fraction of the hue circle, a third lands on green.
        with mock.patch(
            "autoware_ml.transforms.image.image.np.random.uniform", return_value=1.0 / 3.0
        ):
            distorted_images = self.distort(red_images, transform)

        self.assertTrue(
            torch.allclose(distorted_images, solid_color_images((0.0, 1.0, 0.0)), atol=1e-5)
        )

    def test_every_camera_draws_its_own_distortion(self) -> None:
        """Test that identical camera images are distorted independently."""
        images = self.build_random_images(num_cameras=1).repeat(3, 1, 1, 1)
        transform = PhotometricDistortion(
            probability=None, brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2
        )

        distorted_images = self.distort(images, transform)

        self.assertFalse(torch.equal(distorted_images[1], distorted_images[0]))
        self.assertFalse(torch.equal(distorted_images[2], distorted_images[0]))

    def test_geometry_preserved(self) -> None:
        """Test that every non-pixel field of the camera data is carried over unchanged."""
        sample = self.build_multi_task_gt_sample(self.build_random_images())
        assert sample.camera_image_data is not None

        output = PhotometricDistortion(probability=None, brightness=0.5, hue=0.1)(sample)

        assert output.camera_image_data is not None
        original = sample.camera_image_data
        distorted = output.camera_image_data
        self.assertTrue(torch.equal(distorted.camera_intrinsics, original.camera_intrinsics))
        self.assertTrue(
            torch.equal(distorted.augmented_camera_intrinsics, original.augmented_camera_intrinsics)
        )
        self.assertTrue(
            torch.equal(distorted.image_augmentation_matrices, original.image_augmentation_matrices)
        )
        self.assertTrue(torch.equal(distorted.lidar2cams, original.lidar2cams))
        self.assertTrue(torch.equal(distorted.lidar2images, original.lidar2images))
        self.assertTrue(torch.equal(distorted.timestamps, original.timestamps))
        self.assertEqual(distorted.camera_names, original.camera_names)

    def test_zero_probability_skips(self) -> None:
        """Test that a zero probability returns the sample untouched."""
        sample = self.build_multi_task_gt_sample(self.build_random_images())

        output = PhotometricDistortion(probability=0.0, brightness=0.5, hue=0.1)(sample)

        self.assertIs(output, sample)

    def test_missing_camera_image_data_key(self) -> None:
        """Test that missing 'camera_image_data' raises KeyError."""
        sample = self.build_multi_task_gt_sample(self.build_random_images())._replace(
            camera_image_data=None
        )

        with self.assertRaises(KeyError):
            PhotometricDistortion(probability=None)(sample)


class TestColorJitterWithChannelShuffle(ImageTransformTestCase):
    """Unit tests for the ColorJitterWithChannelShuffle transform."""

    @staticmethod
    def _torchvision_parameters(parameters: ColorJitterParameters) -> dict[str, object]:
        """Convert sampled parameters into the ``make_params`` output of torchvision.

        Args:
            parameters: Color jitter sampled by the transform.

        Returns:
            The parameters ``RandomPhotometricDistort.transform`` takes.
        """
        permutation = parameters.channel_permutation
        return {
            "brightness_factor": parameters.brightness_factor,
            "contrast_factor": parameters.contrast_factor,
            "saturation_factor": parameters.saturation_factor,
            "hue_factor": parameters.hue_factor,
            "contrast_before": parameters.contrast_before,
            "channel_permutation": None if permutation is None else torch.tensor(permutation),
        }

    def test_matches_torchvision_given_the_same_draws(self) -> None:
        """Test that the jitter equals RandomPhotometricDistort with the same parameters.

        Input: a random 3 x 16 x 20 image and four parameter sets: every adjustment with the
        contrast first and a channel shuffle, the same with the contrast last, none, and
        200 sets sampled with the defaults under a fixed seed.
        Expected: the ``transform`` of torchvision's RandomPhotometricDistort with the same
        parameters, bit for bit.
        Check: the jittered images, exactly.
        """
        image = torch.rand((3, 16, 20), dtype=torch.float32)
        every_adjustment = ColorJitterParameters(1.1, 0.7, 1.3, -0.04, True, [2, 0, 1])
        transform = ColorJitterWithChannelShuffle()
        random_state = np.random.RandomState(0)
        cases = [
            ("contrast first", every_adjustment),
            ("contrast last", every_adjustment._replace(contrast_before=False)),
            ("nothing", ColorJitterParameters(None, None, None, None, True, None)),
        ] + [
            (f"sampled {index}", transform.sample_parameters(3, random_state))
            for index in range(200)
        ]
        official = v2.RandomPhotometricDistort()
        for name, parameters in cases:
            with self.subTest(case=name):
                torch.testing.assert_close(
                    transform.apply_jitter(image, parameters),
                    official.transform(image, self._torchvision_parameters(parameters)),
                    rtol=0,
                    atol=0,
                )

    def test_sampling_matches_torchvision_on_the_same_draws(self) -> None:
        """Test that the transform samples the official parameters from the same draws.

        Input: 300 sequences of uniform draws, multiples of 1/1024, each served to the
        transform as its random state and to the ``make_params`` of torchvision's
        RandomPhotometricDistort through torch, for a 3-channel image. With the defaults, with
        a distinct range for every adjustment, so a factor drawn from another range shows, and
        with a probability of 0.3, so a probability fixed at 0.5 shows.
        Expected: the same factors, contrast position and channel order, from the same number
        of draws. Every adjustment and the shuffle are both applied and skipped in some draws.
        Check: the parameters exactly, and the draw counts.
        """
        cases = (
            ("defaults", ColorJitterWithChannelShuffle(), v2.RandomPhotometricDistort()),
            (
                "distinct ranges",
                ColorJitterWithChannelShuffle(
                    brightness_range=(0.6, 0.7),
                    contrast_range=(1.2, 1.4),
                    saturation_range=(0.2, 0.3),
                    hue_range=(-0.4, -0.3),
                ),
                v2.RandomPhotometricDistort(
                    brightness=(0.6, 0.7),
                    contrast=(1.2, 1.4),
                    saturation=(0.2, 0.3),
                    hue=(-0.4, -0.3),
                ),
            ),
            (
                "probability 0.3",
                ColorJitterWithChannelShuffle(operation_probability=0.3),
                v2.RandomPhotometricDistort(p=0.3),
            ),
        )
        image = tv_tensors.Image(torch.zeros(3, 2, 2))
        for name, transform, official in cases:
            generator = np.random.default_rng(0)
            applied = np.zeros(5, dtype=np.int64)
            for index in range(300):
                values = (generator.integers(0, 1024, size=20) / 1024).tolist()
                ours_draws, official_draws = ReplayedDraws(values), ReplayedDraws(values)
                parameters = transform.sample_parameters(3, ours_draws)
                with official_draws.serve_torch():
                    expected = official.make_params([image])
                with self.subTest(case=name, draw=index):
                    ours = self._torchvision_parameters(parameters)
                    self.assertEqual(ours.keys(), expected.keys())
                    for key, value in ours.items():
                        if isinstance(value, Tensor):
                            self.assertTrue(torch.equal(value, expected[key]), key)
                        else:
                            self.assertEqual(value, expected[key], key)
                    self.assertEqual(ours_draws.position, official_draws.position)
                applied += [
                    parameters.brightness_factor is not None,
                    parameters.contrast_factor is not None,
                    parameters.saturation_factor is not None,
                    parameters.hue_factor is not None,
                    parameters.channel_permutation is not None,
                ]
            with self.subTest(case=name):
                self.assertTrue(((applied > 50) & (applied < 250)).all(), applied.tolist())

    def test_rejects_settings_it_cannot_draw_from(self) -> None:
        """Test that settings outside their bounds are refused when built, the bounds accepted.

        Input: a decreasing brightness range, a negative brightness, contrast or saturation
        factor, a hue shift just past half the hue circle and a probability above 1.
        Then the bounds: a brightness range from 0, a contrast range of (1, 1), a hue range of
        (-0.5, 0.5) and probabilities of 0 and 1.
        Expected: each setting outside its bounds refused, instead of a reversed range or a
        failure only when a bad factor is drawn. The bounds accepted.
        Check: the ValueError of each refused setting, a transform for the bounds.
        """
        cases = (
            ("decreasing range", (1.2, 0.8), (0.5, 1.5), (0.5, 1.5), (-0.05, 0.05), 0.5),
            ("negative brightness", (-0.1, 1.125), (0.5, 1.5), (0.5, 1.5), (-0.05, 0.05), 0.5),
            ("negative contrast", (0.875, 1.125), (-0.5, 1.5), (0.5, 1.5), (-0.05, 0.05), 0.5),
            ("negative saturation", (0.875, 1.125), (0.5, 1.5), (-0.5, 1.5), (-0.05, 0.05), 0.5),
            (
                "hue past half the circle",
                (0.875, 1.125),
                (0.5, 1.5),
                (0.5, 1.5),
                (-0.05, 0.51),
                0.5,
            ),
            ("probability above 1", (0.875, 1.125), (0.5, 1.5), (0.5, 1.5), (-0.05, 0.05), 1.5),
        )
        for name, brightness, contrast, saturation, hue, probability in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                ColorJitterWithChannelShuffle(
                    brightness_range=brightness,
                    contrast_range=contrast,
                    saturation_range=saturation,
                    hue_range=hue,
                    operation_probability=probability,
                )
        for probability in (0.0, 1.0):
            with self.subTest(case=f"bounds, probability {probability}"):
                ColorJitterWithChannelShuffle(
                    brightness_range=(0.0, 1.0),
                    contrast_range=(1.0, 1.0),
                    saturation_range=(0.0, 2.0),
                    hue_range=(-0.5, 0.5),
                    operation_probability=probability,
                )

    def test_checks_that_the_images_are_in_the_unit_range(self) -> None:
        """Test that images outside the unit range are refused, a float step past it accepted.

        Input: two random images in [0, 1], changed in one way each: both scaled to
        [0, 255], a negative pixel, a NaN pixel or a pixel of 2 on the second camera only,
        and pixels of 1 + 1e-7 and -1e-7, as an antialiased resize rounds white and black.
        Expected: the first four refused, instead of clamping every adjusted pixel or passing
        the NaN on. The last accepted.
        Check: the ValueError of each refused sample, a jittered sample for the last.
        """
        images = self.build_random_images()
        scaled = images * 255.0
        negative = images.clone()
        negative[0, 0, 0, 0] = -0.5
        not_a_number = images.clone()
        not_a_number[0, 0, 0, 0] = float("nan")
        second_camera = images.clone()
        second_camera[1, 0, 0, 0] = 2.0
        cases = (
            ("[0, 255]", scaled),
            ("negative pixel", negative),
            ("NaN pixel", not_a_number),
            ("second camera only", second_camera),
        )
        for name, refused in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                ColorJitterWithChannelShuffle()(self.build_multi_task_gt_sample(refused))
        rounded = images.clone()
        rounded[0, 0, 0, 0] = 1.0 + 1e-7
        rounded[1, 0, 0, 0] = -1e-7
        with self.subTest(case="a float step past the unit range"):
            output = ColorJitterWithChannelShuffle()(self.build_multi_task_gt_sample(rounded))
            assert output.camera_image_data is not None
            self.assertEqual(tuple(output.camera_image_data.images.shape), tuple(images.shape))

    def test_every_camera_draws_its_own_jitter(self) -> None:
        """Test that the cameras draw one after another and keep their calibration.

        Input: three copies of one random image, jittered under a fixed seed.
        Expected: camera ``i`` holds the jitter of the ``i``-th parameters drawn under that
        seed, the cameras differ, and the augmented intrinsics and image augmentation
        matrices are carried over.
        Check: the images exactly, and the carried fields.
        """
        images = self.build_random_images(num_cameras=1).repeat(3, 1, 1, 1)
        sample = self.build_multi_task_gt_sample(images)
        transform = ColorJitterWithChannelShuffle()
        np.random.seed(3)
        output = transform(sample)
        np.random.seed(3)
        expected = torch.stack(
            [
                transform.apply_jitter(image, transform.sample_parameters(3, None))
                for image in images
            ]
        )

        assert output.camera_image_data is not None
        assert sample.camera_image_data is not None
        jittered = output.camera_image_data.images
        torch.testing.assert_close(jittered, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(jittered[1], jittered[0]))
        self.assertFalse(torch.equal(jittered[2], jittered[0]))
        self.assertTrue(
            torch.equal(
                output.camera_image_data.augmented_camera_intrinsics,
                sample.camera_image_data.augmented_camera_intrinsics,
            )
        )
        self.assertTrue(
            torch.equal(
                output.camera_image_data.image_augmentation_matrices,
                sample.camera_image_data.image_augmentation_matrices,
            )
        )


if __name__ == "__main__":
    unittest.main()
