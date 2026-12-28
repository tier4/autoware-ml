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

import numpy as np
import torch
from torchvision.io import write_png

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.camera.loading import ConvertImagesToFloat, LoadImagesFromFile
from autoware_ml.transforms.camera.resize import ResizeCropFlipRotImage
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

    def expected_images(self, camera_names: list[str]) -> torch.Tensor:
        """Build the uint8 tensor the loader must serve for the cameras, in the given order.

        Args:
            camera_names: Names of the cameras in loading order.

        Returns:
            torch.Tensor: uint8 (num_cameras, 3, IMAGE_HEIGHT, IMAGE_WIDTH) expected images.
        """
        return torch.stack([build_image_pixels(self.camera_markers[name]) for name in camera_names])

    def test_defaults_serve_rgb_images(self) -> None:
        """Test that the defaults load rgb images."""
        self.assertEqual(LoadImagesFromFile().color_type, ImageChannel.RGB)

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

        output = LoadImagesFromFile()(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertIsInstance(camera_image_data, BaseImages)
        self.assertEqual(camera_image_data.camera_names, ["camera0", "camera1"])
        self.assertEqual(camera_image_data.images.shape, (2, 3, IMAGE_HEIGHT, IMAGE_WIDTH))
        self.assertEqual(camera_image_data.images.dtype, torch.uint8)
        self.assertTrue(
            torch.equal(camera_image_data.images, self.expected_images(["camera0", "camera1"]))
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

        output = LoadImagesFromFile()(sample)

        assert output.camera_image_data is not None
        image = output.camera_image_data.images[0]
        expected_red = ROW_GRADIENT.view(IMAGE_HEIGHT, 1)
        expected_green = COLUMN_GRADIENT.view(1, IMAGE_WIDTH)
        # Channel 0 is red: a vertical gradient, constant along every row.
        self.assertTrue(torch.equal(image[0], expected_red.expand(IMAGE_HEIGHT, IMAGE_WIDTH)))
        # Channel 1 is green: a horizontal gradient, constant along every column.
        self.assertTrue(torch.equal(image[1], expected_green.expand(IMAGE_HEIGHT, IMAGE_WIDTH)))
        # Channel 2 is blue: the uniform marker of camera0.
        self.assertTrue(torch.all(image[2] == 10))
        # A bgr load, a flip along either axis or a transposed load would not match.
        self.assertFalse(torch.equal(image, image.flip(0)))
        self.assertFalse(torch.equal(image, image.flip(1)))
        self.assertFalse(torch.equal(image, image.flip(2)))
        self.assertNotEqual(image.shape, image.transpose(1, 2).shape)

    def test_conversion_divides_by_255_only_when_requested(self) -> None:
        """Test the pixels ConvertImagesToFloat serves with and without normalize_to_unit.

        Input: the uint8 images of two cameras whose gradients span [0, 255].
        Expected: float32 images in [0, 1] by default, and the decoded values with
        normalize_to_unit off.
        """
        sample = LoadImagesFromFile()(
            self.build_model_gt_sample(
                [self.build_image_sample("camera0"), self.build_image_sample("camera1")]
            )
        )
        pixels = self.expected_images(["camera0", "camera1"]).to(torch.float32)

        normalized = ConvertImagesToFloat()(sample).camera_image_data
        raw = ConvertImagesToFloat(normalize_to_unit=False)(sample).camera_image_data

        assert normalized is not None
        assert raw is not None
        self.assertEqual(normalized.images.dtype, torch.float32)
        self.assertEqual(raw.images.dtype, torch.float32)
        self.assertTrue(torch.equal(normalized.images, pixels / 255.0))
        self.assertTrue(torch.equal(raw.images, pixels))
        self.assertEqual(normalized.images.max().item(), 1.0)

    def test_converting_float_images_raises(self) -> None:
        """Test that images are never divided by 255 twice.

        Input: images ConvertImagesToFloat already converted.
        Expected: ValueError from a second ConvertImagesToFloat.
        """
        sample = ConvertImagesToFloat()(
            LoadImagesFromFile()(self.build_model_gt_sample([self.build_image_sample("camera0")]))
        )
        with self.assertRaisesRegex(ValueError, "float32"):
            ConvertImagesToFloat()(sample)

    def test_uint8_augmentation_matches_the_float_one(self) -> None:
        """Test that the image augmentation of uint8 images matches the one of float images.

        Input: one camera image resized, cropped, flipped and rotated with the same draw as
        uint8 and as float32.
        Expected: uint8 images stay uint8 through the augmentation, the calibration is the same,
        and the converted pixels differ by the rounding only: at most one level for the two
        passes of the resize and one for the rotation.
        """
        sample = LoadImagesFromFile()(
            self.build_model_gt_sample([self.build_image_sample("camera0")])
        )
        images, intrinsics = [], []
        for converted_first in (True, False):
            augment = ResizeCropFlipRotImage(
                target_size=(3, 4),
                resize_range=(0.8, 0.8),
                bottom_crop_ratio_range=(0.0, 0.0),
                rotation_range=(10.0, 10.0),
                random_horizontal_flip=True,
                training=True,
            )
            np.random.seed(0)
            output = augment(ConvertImagesToFloat()(sample) if converted_first else sample)
            assert output.camera_image_data is not None
            if not converted_first:
                self.assertEqual(output.camera_image_data.images.dtype, torch.uint8)
                output = ConvertImagesToFloat()(output)
                assert output.camera_image_data is not None
            images.append(output.camera_image_data.images)
            intrinsics.append(output.camera_image_data.augmented_camera_intrinsics)

        self.assertTrue(torch.equal(*intrinsics))
        self.assertGreater(images[0].max().item(), 0.5)
        self.assertLessEqual((images[0] - images[1]).abs().max().item(), 2.0 / 255.0)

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
