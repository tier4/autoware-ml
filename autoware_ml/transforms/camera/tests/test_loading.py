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

"""Unit tests for the camera image loading transform."""

from pathlib import Path
import tempfile
import unittest

import torch
from torchvision.io import write_png

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.camera.loading import LoadImagesFromFile
from autoware_ml.types.geometry import ImageChannel

# Red varies along the rows only and green along the columns only, so a vertical flip, a
# horizontal flip, a transpose, a rotation or a swap of the color channels each changes the
# loaded tensor. The image is wider than tall so a transposed load also changes the shape.
# Both gradients span ``[0, 255]``, which pins the unit-range scaling at both ends.
ROW_GRADIENT = torch.tensor([0, 85, 170, 255], dtype=torch.uint8)
COLUMN_GRADIENT = torch.tensor([0, 51, 102, 153, 204, 255], dtype=torch.uint8)
IMAGE_HEIGHT = ROW_GRADIENT.numel()
IMAGE_WIDTH = COLUMN_GRADIENT.numel()


def build_image_pixels(camera_marker: int) -> torch.Tensor:
    """Build the rgb pixels of a test camera image.

    Args:
        camera_marker: Value filling the blue channel, distinct per camera so a test can tell
            which camera an image was loaded from.

    Returns:
        torch.Tensor: uint8 (3, IMAGE_HEIGHT, IMAGE_WIDTH) rgb image whose red channel is a
            vertical gradient, green channel a horizontal gradient and blue channel the marker.
    """
    red = ROW_GRADIENT.view(IMAGE_HEIGHT, 1).expand(IMAGE_HEIGHT, IMAGE_WIDTH)
    green = COLUMN_GRADIENT.view(1, IMAGE_WIDTH).expand(IMAGE_HEIGHT, IMAGE_WIDTH)
    blue = torch.full((IMAGE_HEIGHT, IMAGE_WIDTH), camera_marker, dtype=torch.uint8)
    return torch.stack([red, green, blue])


class TestLoadImagesFromFile(unittest.TestCase):
    """Unit tests for the LoadImagesFromFile transform."""

    def setUp(self) -> None:
        """Create the temporary directory the test images are written to."""
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.image_root = Path(self._temporary_directory.name)
        self.addCleanup(self._temporary_directory.cleanup)
        self.camera_markers = {"camera0": 10, "camera1": 20}

    def build_image_sample(self, camera_name: str, timestamp: float = 1.5) -> ImageSample:
        """Write the structured PNG of the camera to disk and build the sample pointing at it.

        Args:
            camera_name: Name of the camera the sample belongs to, one of ``camera_markers``.
            timestamp: Timestamp of the sample.

        Returns:
            ImageSample referencing the image written to the temporary directory.
        """
        image_path = self.image_root / f"{camera_name}.png"
        write_png(build_image_pixels(self.camera_markers[camera_name]), str(image_path))
        return ImageSample(
            image_path=str(image_path),
            camera_name=camera_name,
            timestamp=timestamp,
            camera_intrinsic=torch.tensor(
                [[100.0, 0.0, 3.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            ),
            lidar2cam=torch.eye(4, dtype=torch.float32),
            lidar2image=torch.eye(4, dtype=torch.float32),
            distortion_model="plumb_bob",
            distortion_coefficients=torch.zeros(5, dtype=torch.float32),
        )

    def build_model_gt_sample(self, image_samples: list[ImageSample]) -> ModelGTSample:
        """Build a sample holding only the given image metadata.

        Args:
            image_samples: Image metadata the loading transform reads.

        Returns:
            ModelGTSample with no camera image data loaded yet.
        """
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=image_samples,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

    def expected_images(self, camera_names: list[str], normalize_to_unit: bool) -> torch.Tensor:
        """Build the float32 tensor the loader must serve for the cameras, in the given order.

        Args:
            camera_names: Names of the cameras in loading order.
            normalize_to_unit: Whether the loader divides the pixels by 255.

        Returns:
            torch.Tensor: float32 (num_cameras, 3, IMAGE_HEIGHT, IMAGE_WIDTH) expected images.
        """
        pixels = torch.stack(
            [build_image_pixels(self.camera_markers[name]) for name in camera_names]
        ).to(torch.float32)
        if normalize_to_unit:
            return pixels / 255.0
        return pixels

    def test_defaults_serve_rgb_images_in_unit_range(self) -> None:
        """Test that the defaults load rgb images divided by 255 in sample order."""
        transform = LoadImagesFromFile()

        self.assertEqual(transform.color_type, ImageChannel.RGB)
        self.assertTrue(transform.normalize_to_unit)

    def test_missing_image_samples_key(self) -> None:
        """Test that missing 'image_samples' raises KeyError."""
        sample = self.build_model_gt_sample([])._replace(image_samples=None)

        with self.assertRaises(KeyError):
            LoadImagesFromFile()(sample)

    def test_empty_image_samples_raise(self) -> None:
        """Test that a sample without any image sample raises ValueError."""
        with self.assertRaises(ValueError):
            LoadImagesFromFile()(self.build_model_gt_sample([]))

    def test_loads_every_camera_in_sample_order(self) -> None:
        """Test that every camera is stacked along the leading dimension with exact pixels."""
        sample = self.build_model_gt_sample(
            [self.build_image_sample("camera0"), self.build_image_sample("camera1")]
        )

        output = LoadImagesFromFile(normalize_to_unit=False)(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertIsInstance(camera_image_data, BaseImages)
        self.assertEqual(camera_image_data.camera_names, ["camera0", "camera1"])
        self.assertEqual(camera_image_data.images.shape, (2, 3, IMAGE_HEIGHT, IMAGE_WIDTH))
        self.assertEqual(camera_image_data.images.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                camera_image_data.images,
                self.expected_images(["camera0", "camera1"], normalize_to_unit=False),
            )
        )
        self.assertEqual(camera_image_data.timestamps.shape, (2,))
        self.assertEqual(camera_image_data.timestamps.dtype, torch.float64)
        self.assertEqual(camera_image_data.camera_intrinsics.shape, (2, 3, 3))
        self.assertEqual(camera_image_data.lidar2cams.shape, (2, 4, 4))
        self.assertEqual(camera_image_data.lidar2images.shape, (2, 4, 4))
        self.assertEqual(camera_image_data.distortion_models, ["plumb_bob", "plumb_bob"])
        self.assertEqual(len(camera_image_data.distortion_coefficients), 2)

    def test_rgb_channel_order_and_pixel_layout(self) -> None:
        """Test that the channels are served as rgb in (channel, height, width) layout."""
        sample = self.build_model_gt_sample([self.build_image_sample("camera0")])

        output = LoadImagesFromFile(normalize_to_unit=False)(sample)

        assert output.camera_image_data is not None
        image = output.camera_image_data.images[0]
        expected_red = ROW_GRADIENT.to(torch.float32).view(IMAGE_HEIGHT, 1)
        expected_green = COLUMN_GRADIENT.to(torch.float32).view(1, IMAGE_WIDTH)
        # Channel 0 is red: a vertical gradient, constant along every row.
        self.assertTrue(torch.equal(image[0], expected_red.expand(IMAGE_HEIGHT, IMAGE_WIDTH)))
        # Channel 1 is green: a horizontal gradient, constant along every column.
        self.assertTrue(torch.equal(image[1], expected_green.expand(IMAGE_HEIGHT, IMAGE_WIDTH)))
        # Channel 2 is blue: the uniform marker of camera0.
        self.assertTrue(torch.equal(image[2], torch.full((IMAGE_HEIGHT, IMAGE_WIDTH), 10.0)))
        # A bgr load, a flip along either axis or a transposed load would not match.
        self.assertFalse(torch.equal(image, image.flip(0)))
        self.assertFalse(torch.equal(image, image.flip(1)))
        self.assertFalse(torch.equal(image, image.flip(2)))
        self.assertNotEqual(image.shape, image.transpose(1, 2).shape)

    def test_normalize_to_unit(self) -> None:
        """Test that pixel values are divided by 255 only when requested."""
        sample = self.build_model_gt_sample(
            [self.build_image_sample("camera0"), self.build_image_sample("camera1")]
        )

        normalized = LoadImagesFromFile(normalize_to_unit=True)(sample)
        raw = LoadImagesFromFile(normalize_to_unit=False)(sample)

        assert normalized.camera_image_data is not None
        assert raw.camera_image_data is not None
        self.assertEqual(normalized.camera_image_data.images.dtype, torch.float32)
        self.assertEqual(raw.camera_image_data.images.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                normalized.camera_image_data.images,
                self.expected_images(["camera0", "camera1"], normalize_to_unit=True),
            )
        )
        self.assertTrue(
            torch.equal(
                raw.camera_image_data.images,
                self.expected_images(["camera0", "camera1"], normalize_to_unit=False),
            )
        )
        # The gradients span the full uint8 range, so the unit range is pinned at both ends.
        self.assertEqual(normalized.camera_image_data.images.min().item(), 0.0)
        self.assertEqual(normalized.camera_image_data.images.max().item(), 1.0)
        self.assertEqual(raw.camera_image_data.images.min().item(), 0.0)
        self.assertEqual(raw.camera_image_data.images.max().item(), 255.0)

    def test_cover_size_leaves_an_image_it_would_upscale_as_stored(self) -> None:
        """Test that an image no larger than ``cover_size`` along a side is served as stored.

        Input: one 4x6 image, loaded with a ``cover_size`` of 4x6 (equal), 16x24 (larger), 2x12
        (lower but wider) and 8x3 (taller but narrower). Covering either of the last two would
        take an 8x12 image.
        Expected: every load serves the stored 4x6 pixels and leaves the calibration alone.
        Check: the pixel values, the augmented intrinsics equal to the stored ones and an
        identity augmentation matrix.
        """
        sample = self.build_model_gt_sample([self.build_image_sample("camera0")])
        cover_sizes = (
            [IMAGE_HEIGHT, IMAGE_WIDTH],
            [IMAGE_HEIGHT * 4, IMAGE_WIDTH * 4],
            [IMAGE_HEIGHT // 2, IMAGE_WIDTH * 2],
            [IMAGE_HEIGHT * 2, IMAGE_WIDTH // 2],
        )

        for cover_size in cover_sizes:
            with self.subTest(cover_size=cover_size):
                output = LoadImagesFromFile(cover_size=cover_size, normalize_to_unit=False)(sample)

                self.assertIsNotNone(output.camera_image_data)
                camera_image_data = output.camera_image_data
                self.assertTrue(
                    torch.equal(
                        camera_image_data.images,
                        self.expected_images(["camera0"], normalize_to_unit=False),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        camera_image_data.augmented_camera_intrinsics,
                        camera_image_data.camera_intrinsics,
                    )
                )
                self.assertTrue(
                    torch.equal(
                        camera_image_data.image_augmentation_matrices,
                        torch.eye(4, dtype=torch.float32).repeat(1, 1, 1),
                    )
                )

    def test_cover_size_rejects_what_is_not_a_positive_height_and_width(self) -> None:
        """Test that a ``cover_size`` that is not a positive height and width is rejected.

        Input: a ``cover_size`` of one value, of three values and with a zero side.
        Expected: the loader refuses each when it is built, before any image is read.
        Check: ValueError naming ``cover_size``.
        """
        for cover_size in ([480], [480, 640, 3], [0, 640]):
            with self.subTest(cover_size=cover_size):
                with self.assertRaisesRegex(ValueError, "cover_size must be"):
                    LoadImagesFromFile(cover_size=cover_size)

    def test_cover_size_downscales_the_images_and_their_intrinsics(self) -> None:
        """Test that a smaller ``cover_size`` downscales the images, their calibration following.

        Input: two 4x6 images and a ``cover_size`` of 2x3, half of each side.
        Expected: 2x3 float32 images, the stored intrinsics kept, and the augmented intrinsics,
        the augmentation matrices and the lidar2images of a resize by 0.5.
        Check: the shape and dtype of the images, their uniform channel and the direction of
        their gradients, and the calibration against a scale by 0.5 of the stored one.
        """
        sample = self.build_model_gt_sample(
            [self.build_image_sample("camera0"), self.build_image_sample("camera1")]
        )
        self.assertIsNotNone(sample.image_samples)
        intrinsic = sample.image_samples[0].camera_intrinsic

        output = LoadImagesFromFile(cover_size=[2, 3])(sample)
        reference = LoadImagesFromFile()(sample)

        self.assertIsNotNone(output.camera_image_data)
        self.assertIsNotNone(reference.camera_image_data)
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.images.shape, (2, 3, 2, 3))
        self.assertEqual(camera_image_data.images.dtype, torch.float32)
        # The blue marker is uniform, so it survives the antialiased downscale exactly.
        self.assertTrue(torch.equal(camera_image_data.images[0, 2], torch.full((2, 3), 10 / 255)))
        self.assertTrue(torch.equal(camera_image_data.images[1, 2], torch.full((2, 3), 20 / 255)))
        # The gradients keep their direction: red grows along the rows, green along the columns.
        red, green = camera_image_data.images[0, 0], camera_image_data.images[0, 1]
        self.assertLess(red[0, 0].item(), red[1, 0].item())
        self.assertLess(green[0, 0].item(), green[0, 2].item())
        # The stored intrinsics are kept, the augmented ones are scaled by 0.5, and the
        # augmentation matrix and lidar2images are those of a resize by 0.5.
        self.assertTrue(torch.equal(camera_image_data.camera_intrinsics[0], intrinsic))
        scale = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
        self.assertTrue(
            torch.allclose(camera_image_data.augmented_camera_intrinsics[0], scale @ intrinsic)
        )
        expected_augmentation = torch.eye(4)
        expected_augmentation[:3, :3] = scale
        self.assertTrue(
            torch.allclose(camera_image_data.image_augmentation_matrices[0], expected_augmentation)
        )
        expected_lidar2image = torch.eye(4)
        expected_lidar2image[:3, :3] = scale @ intrinsic
        self.assertTrue(torch.allclose(camera_image_data.lidar2images[0], expected_lidar2image))
        self.assertFalse(
            torch.equal(
                reference.camera_image_data.augmented_camera_intrinsics,
                camera_image_data.augmented_camera_intrinsics,
            )
        )

    def test_cover_size_moves_the_2d_boxes_of_the_sample(self) -> None:
        """Test that the 2D boxes a sample already carries follow the downscale of the loader.

        Input: one 4x6 image, a ``cover_size`` of 2x3 and a sample carrying one 2D box in pixels
        of the stored image, from (2, 1) to (4, 3) with its center at (3, 2).
        Expected: the box is scaled by 0.5 like the image, and its label is kept.
        Check: the box and the label of the loaded sample.
        """
        sample = self.build_model_gt_sample([self.build_image_sample("camera0")])._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[torch.tensor([[2.0, 1.0, 4.0, 3.0, 3.0, 2.0]])],
                gt_labels_2d=[torch.tensor([5], dtype=torch.int32)],
            )
        )

        output = LoadImagesFromFile(cover_size=[2, 3])(sample)

        self.assertIsNotNone(output.detection2d_gt_sample)
        self.assertTrue(
            torch.equal(
                output.detection2d_gt_sample.gt_bboxes_2d[0],
                torch.tensor([[1.0, 0.5, 2.0, 1.5, 1.5, 1.0]]),
            )
        )
        self.assertEqual(output.detection2d_gt_sample.gt_labels_2d[0].tolist(), [5])

    def test_cover_size_keeps_the_aspect_ratio_and_covers_after_rounding(self) -> None:
        """Test that a ``cover_size`` of another aspect ratio is covered, not matched.

        Input: one 4x6 image and a ``cover_size`` of 3x4, whose height asks for the larger resize.
        Expected: a 3x5 image, the width 6 * 3 / 4 = 4.5 rounded upward, and augmented
        intrinsics scaled by 5/6 along the width and 3/4 along the height.
        Check: the size of the image and the augmented intrinsics.
        """
        sample = self.build_model_gt_sample([self.build_image_sample("camera0")])

        output = LoadImagesFromFile(cover_size=[3, 4])(sample)

        self.assertIsNotNone(output.camera_image_data)
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.images.shape[-2:], (3, 5))
        scale = torch.tensor([[5 / 6, 0.0, 0.0], [0.0, 3 / 4, 0.0], [0.0, 0.0, 1.0]])
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics[0],
                scale @ camera_image_data.camera_intrinsics[0],
            )
        )

    def test_metadata_carried_over(self) -> None:
        """Test that the calibration metadata of the sample is carried over."""
        sample = self.build_model_gt_sample([self.build_image_sample("camera0", timestamp=2.5)])
        assert sample.image_samples is not None
        image_sample = sample.image_samples[0]

        output = LoadImagesFromFile()(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.distortion_models, ["plumb_bob"])
        self.assertTrue(
            torch.allclose(camera_image_data.timestamps, torch.tensor([2.5], dtype=torch.float64))
        )
        self.assertTrue(torch.equal(camera_image_data.distortion_coefficients[0], torch.zeros(5)))
        self.assertTrue(
            torch.equal(camera_image_data.camera_intrinsics[0], image_sample.camera_intrinsic)
        )
        # Both are set only once the augmentation transforms have run.
        self.assertIsNone(camera_image_data.noises)
        self.assertIsNone(camera_image_data.depth_maps)
        self.assertTrue(
            torch.equal(
                camera_image_data.augmented_camera_intrinsics,
                camera_image_data.camera_intrinsics,
            )
        )
        self.assertTrue(
            torch.equal(
                camera_image_data.image_augmentation_matrices,
                torch.eye(4, dtype=torch.float32).repeat(1, 1, 1),
            )
        )


if __name__ == "__main__":
    unittest.main()
