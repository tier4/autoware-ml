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


# A stored camera whose pixels are half as wide as tall, and the square-pixel geometry it is
# served in: the same principal point, twice the horizontal focal length.
WIDE_INTRINSIC = [[1.0, 0.0, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]]
SQUARE_INTRINSIC = [[2.0, 0.0, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]]
MARKER_HEIGHT, MARKER_WIDTH = 8, 12
# The square-pixel camera at twice the resolution.
DOUBLE_INTRINSIC = [[4.0, 0.0, 8.0], [0.0, 4.0, 6.0], [0.0, 0.0, 1.0]]
# Column and row of the only lit pixel of the marker image.
MARKER_PIXEL = (5, 2)


class TestLoadImagesFromFileTargetIntrinsics(unittest.TestCase):
    """Unit tests for serving every camera of LoadImagesFromFile in one pinhole geometry."""

    def setUp(self) -> None:
        """Create the temporary directory the test images are written to."""
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.image_root = Path(self._temporary_directory.name)
        self.addCleanup(self._temporary_directory.cleanup)

    def build_marker_sample(
        self,
        camera_name: str,
        intrinsic: list[list[float]],
        background: int = 0,
        size: tuple[int, int] = (MARKER_HEIGHT, MARKER_WIDTH),
        lidar2cam_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> ImageSample:
        """Write an image with one lit pixel and build the sample of a camera looking along z.

        Args:
            camera_name: Name of the camera, also the name of the image file.
            intrinsic: 3x3 intrinsics the image is stored with.
            background: Value of every pixel but the lit one.
            size: Height and width of the image.
            lidar2cam_translation: Translation of the lidar2cam, whose rotation is the identity.

        Returns:
            ImageSample whose lidar2image is the intrinsics applied after the lidar2cam. By
            default the lidar frame is the camera frame, so it is the intrinsics in homogeneous
            coordinates.
        """
        pixels = torch.full((3, *size), background, dtype=torch.uint8)
        column, row = MARKER_PIXEL
        pixels[:, row, column] = 255
        image_path = self.image_root / f"{camera_name}.png"
        write_png(pixels, str(image_path))
        camera_intrinsic = torch.tensor(intrinsic, dtype=torch.float32)
        lidar2cam = torch.eye(4, dtype=torch.float32)
        lidar2cam[:3, 3] = torch.tensor(lidar2cam_translation)
        homogeneous_intrinsic = torch.eye(4, dtype=torch.float32)
        homogeneous_intrinsic[:3, :3] = camera_intrinsic
        return ImageSample(
            image_path=str(image_path),
            camera_name=camera_name,
            timestamp=1.5,
            camera_intrinsic=camera_intrinsic,
            lidar2cam=lidar2cam,
            lidar2image=homogeneous_intrinsic @ lidar2cam,
            distortion_model="plumb_bob",
            distortion_coefficients=torch.zeros(5, dtype=torch.float32),
        )

    def load(self, image_samples: list[ImageSample], **arguments: object) -> BaseImages:
        """Run the loader on a sample holding the given cameras.

        Args:
            image_samples: Image metadata the loading transform reads.
            **arguments: Arguments of LoadImagesFromFile. A target without a
                ``target_image_size`` is written for the 8x12 marker image.

        Returns:
            The loaded camera image data.
        """
        if "target_intrinsics" in arguments:
            arguments.setdefault("target_image_size", [MARKER_HEIGHT, MARKER_WIDTH])
        sample = ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=image_samples,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )
        output = LoadImagesFromFile(normalize_to_unit=False, **arguments)(sample)
        assert output.camera_image_data is not None
        return output.camera_image_data

    def test_the_pixels_move_to_where_the_target_geometry_sees_them(self) -> None:
        """Test that a stored pixel lands on the pixel the target intrinsics project it to.

        Input: one black 8x12 image with column 5 of row 2 lit, stored with half the horizontal
        focal length of the target.
        Expected: an 8x12 image with the lit pixel on column 6 of row 2, half of it on each
        neighbouring column, and black elsewhere.
        """
        output = self.load(
            [self.build_marker_sample("camera0", WIDE_INTRINSIC)],
            target_intrinsics=SQUARE_INTRINSIC,
        )

        # x' = 2 * (x - 4) + 4 and y' = y: column 5 moves to column 6, the row stays.
        image = output.images[0]
        self.assertEqual(image.shape, (3, MARKER_HEIGHT, MARKER_WIDTH))
        self.assertTrue(torch.equal(image[:, 2, 6], torch.full((3,), 255.0)))
        # Twice as wide after the change: half of it on each neighbour, nothing further.
        self.assertTrue(torch.allclose(image[:, 2, 5], torch.full((3,), 127.5), atol=1.0))
        self.assertTrue(torch.allclose(image[:, 2, 7], torch.full((3,), 127.5), atol=1.0))
        self.assertEqual(image[:, 2, :5].abs().sum().item(), 0.0)
        self.assertEqual(image[:, 2, 8:].abs().sum().item(), 0.0)
        self.assertEqual(image[:, :2].abs().sum().item(), 0.0)
        self.assertEqual(image[:, 3:].abs().sum().item(), 0.0)

    def test_the_calibration_becomes_that_of_the_target_geometry(self) -> None:
        """Test that the raw intrinsics and the lidar2image are those of the served image.

        Input: one image stored with half the horizontal focal length of the target.
        Expected: raw and augmented intrinsics equal to the target, an identity augmentation
        matrix, and a lidar2image that projects the point behind the lit pixel onto its new
        place, column 6 of row 2.
        """
        output = self.load(
            [self.build_marker_sample("camera0", WIDE_INTRINSIC)],
            target_intrinsics=SQUARE_INTRINSIC,
        )

        target = torch.tensor(SQUARE_INTRINSIC)
        self.assertTrue(torch.equal(output.camera_intrinsics[0], target))
        self.assertTrue(torch.equal(output.augmented_camera_intrinsics[0], target))
        # The served image is the raw image of the pipeline: no augmentation is recorded.
        self.assertTrue(torch.equal(output.image_augmentation_matrices[0], torch.eye(4)))
        # The point the stored image shows on the lit pixel projects onto its new place.
        point = torch.tensor([1.0, -0.5, 1.0, 1.0])
        projected = output.lidar2images[0] @ point
        self.assertTrue(torch.allclose(projected[:2] / projected[2], torch.tensor([6.0, 2.0])))

    def test_what_the_stored_image_does_not_hold_is_black(self) -> None:
        """Test that the part of the target view outside the stored image is filled with 0.

        Input: one 8x12 image of value 200, served with half its horizontal focal length, so
        its 12 columns land on columns 2 to 7.5 of the target view.
        Expected: columns 0, 1 and 9 onward are 0, columns 2 to 7 keep the stored value.
        """
        # Half the focal length: x' = 0.5 * (x - 4) + 4, the 12 stored columns cover 2 to 7.5.
        output = self.load(
            [self.build_marker_sample("camera0", WIDE_INTRINSIC, background=200)],
            target_intrinsics=[[0.5, 0.0, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]],
        )

        image = output.images[0]
        self.assertEqual(image[:, :, :2].abs().sum().item(), 0.0)
        self.assertEqual(image[:, :, 9:].abs().sum().item(), 0.0)
        self.assertTrue(bool((image[:, :, 2:8] >= 200.0).all()))

    def test_only_the_cameras_that_differ_are_resampled(self) -> None:
        """Test that a sample mixing both geometries is served in the target one throughout.

        Input: two cameras with the same lit pixel, the first stored with the target
        intrinsics and the second with half the horizontal focal length.
        Expected: both carry the target intrinsics and the same lidar2image; the lit pixel
        stays on column 5 for the first camera and moves to column 6 for the second.
        """
        output = self.load(
            [
                self.build_marker_sample("camera0", SQUARE_INTRINSIC),
                self.build_marker_sample("camera1", WIDE_INTRINSIC),
            ],
            target_intrinsics=SQUARE_INTRINSIC,
        )

        target = torch.tensor(SQUARE_INTRINSIC)
        self.assertTrue(torch.equal(output.camera_intrinsics, target.expand(2, 3, 3)))
        self.assertEqual(output.images[0, 0, 2, 5].item(), 255.0)
        self.assertEqual(output.images[1, 0, 2, 6].item(), 255.0)
        self.assertTrue(torch.equal(output.lidar2images[0], output.lidar2images[1]))

    def test_a_resampled_camera_keeps_its_own_extrinsics(self) -> None:
        """Test that the lidar2image of a resampled camera is made with its own lidar2cam.

        Input: three cameras with different lidar2cam translations, the first and the last
        stored with half the horizontal focal length of the target and the middle one with the
        target intrinsics.
        Expected: each lidar2cam is the stored one, and each lidar2image is the target
        intrinsics applied after the lidar2cam of that camera.
        """
        output = self.load(
            [
                self.build_marker_sample(
                    "camera0", WIDE_INTRINSIC, lidar2cam_translation=(1.0, 0.0, 5.0)
                ),
                self.build_marker_sample(
                    "camera1", SQUARE_INTRINSIC, lidar2cam_translation=(0.0, 2.0, 6.0)
                ),
                self.build_marker_sample(
                    "camera2", WIDE_INTRINSIC, lidar2cam_translation=(-3.0, 1.0, 7.0)
                ),
            ],
            target_intrinsics=SQUARE_INTRINSIC,
        )

        # The last column is (fx * tx + cx * tz, fy * ty + cy * tz, tz) with f = 2, c = (4, 3).
        for index, (translation, projected) in enumerate(
            (
                ((1.0, 0.0, 5.0), (22.0, 15.0, 5.0)),
                ((0.0, 2.0, 6.0), (24.0, 22.0, 6.0)),
                ((-3.0, 1.0, 7.0), (22.0, 23.0, 7.0)),
            )
        ):
            with self.subTest(camera=index):
                expected_lidar2image = torch.eye(4)
                expected_lidar2image[:3, :3] = torch.tensor(SQUARE_INTRINSIC)
                expected_lidar2image[:3, 3] = torch.tensor(projected)
                self.assertEqual(output.lidar2cams[index, :3, 3].tolist(), list(translation))
                self.assertTrue(torch.allclose(output.lidar2images[index], expected_lidar2image))

    def test_cover_size_downscales_the_image_of_the_target_geometry(self) -> None:
        """Test that the downscale follows the change of geometry and is the only augmentation.

        Input: one 8x12 image stored with half the horizontal focal length of the target and a
        ``cover_size`` of 4x6.
        Expected: a 4x6 image, raw intrinsics equal to the target, augmented intrinsics,
        augmentation matrix and lidar2image scaled by a half, and the lit pixel in the cell of
        column 3 and row 1.
        """
        output = self.load(
            [self.build_marker_sample("camera0", WIDE_INTRINSIC)],
            target_intrinsics=SQUARE_INTRINSIC,
            cover_size=[MARKER_HEIGHT // 2, MARKER_WIDTH // 2],
        )

        target = torch.tensor(SQUARE_INTRINSIC)
        scale = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(output.images.shape, (1, 3, MARKER_HEIGHT // 2, MARKER_WIDTH // 2))
        self.assertTrue(torch.equal(output.camera_intrinsics[0], target))
        self.assertTrue(torch.allclose(output.augmented_camera_intrinsics[0], scale @ target))
        expected_augmentation = torch.eye(4)
        expected_augmentation[:3, :3] = scale
        self.assertTrue(
            torch.allclose(output.image_augmentation_matrices[0], expected_augmentation)
        )
        expected_lidar2image = torch.eye(4)
        expected_lidar2image[:3, :3] = scale @ target
        self.assertTrue(torch.allclose(output.lidar2images[0], expected_lidar2image))
        # The lit pixel, now on column 6 of row 2, falls in the cell of column 3 and row 1.
        self.assertEqual(output.images[0, 0].argmax().item(), 1 * (MARKER_WIDTH // 2) + 3)

    def test_a_camera_within_a_hundredth_of_a_pixel_of_the_target_is_served_as_stored(self) -> None:
        """Test that intrinsics that differ from the target by rounding are not resampled.

        Input: one image whose stored focal lengths and principal point are 0.005 px off the
        target, and one that is 0.05 px off.
        Expected: the first keeps its pixels and its stored intrinsics; the second gets the
        target intrinsics.
        """
        near = [[2.005, 0.0, 4.005], [0.0, 2.005, 3.005], [0.0, 0.0, 1.0]]
        off = [[2.05, 0.0, 4.05], [0.0, 2.05, 3.05], [0.0, 0.0, 1.0]]
        near_sample = self.build_marker_sample("camera0", near, background=7)

        output = self.load(
            [near_sample, self.build_marker_sample("camera1", off, background=7)],
            target_intrinsics=SQUARE_INTRINSIC,
        )
        reference = self.load([near_sample])

        self.assertTrue(torch.equal(output.images[0], reference.images[0]))
        self.assertTrue(torch.equal(output.camera_intrinsics[0], torch.tensor(near)))
        self.assertTrue(torch.equal(output.lidar2images[0], reference.lidar2images[0]))
        self.assertTrue(torch.equal(output.camera_intrinsics[1], torch.tensor(SQUARE_INTRINSIC)))

    def test_the_stored_calibration_of_the_sample_is_left_alone(self) -> None:
        """Test that the change of geometry does not write into the records of the sample.

        Input: one image stored with half the horizontal focal length of the target.
        Expected: the intrinsics and the lidar2image of its image sample are unchanged after
        the load, so a second load of the same record resamples it again.
        """
        image_sample = self.build_marker_sample("camera0", WIDE_INTRINSIC)
        stored_intrinsic = image_sample.camera_intrinsic.clone()
        stored_lidar2image = image_sample.lidar2image.clone()

        first = self.load([image_sample], target_intrinsics=SQUARE_INTRINSIC)
        second = self.load([image_sample], target_intrinsics=SQUARE_INTRINSIC)

        self.assertTrue(torch.equal(image_sample.camera_intrinsic, stored_intrinsic))
        self.assertTrue(torch.equal(image_sample.lidar2image, stored_lidar2image))
        self.assertTrue(torch.equal(first.images, second.images))
        self.assertTrue(torch.equal(first.lidar2images, second.lidar2images))

    def test_the_2d_boxes_of_the_sample_move_to_the_target_geometry(self) -> None:
        """Test that the 2D boxes a sample already carries follow the resampling of the loader.

        Input: one 8x12 image stored with half the horizontal focal length of the target and a
        sample carrying one 2D box in pixels of the stored image, from (5, 1) to (6, 3) with its
        center at (5.5, 2), loaded without and with a ``cover_size`` of 4x6.
        Expected: the box moves like the pixels, x' = 2 * (x - 4) + 4 and y' = y, to (6, 1),
        (8, 3) with its center at (7, 2), then follows the downscale by a half to (3, 0.5),
        (4, 1.5) with its center at (3.5, 1), and its label is kept.
        """
        cases = (
            (None, [[6.0, 1.0, 8.0, 3.0, 7.0, 2.0]]),
            ([MARKER_HEIGHT // 2, MARKER_WIDTH // 2], [[3.0, 0.5, 4.0, 1.5, 3.5, 1.0]]),
        )
        for cover_size, expected in cases:
            with self.subTest(cover_size=cover_size):
                sample = ModelGTSample(
                    lidar_point_cloud_samples=None,
                    image_samples=[self.build_marker_sample("camera0", WIDE_INTRINSIC)],
                    point_cloud_data=None,
                    camera_image_data=None,
                    detection3d_gt_bboxes_3d=None,
                    segmentation3d_gt_sample=None,
                    detection2d_gt_sample=Detection2DGTSample(
                        gt_bboxes_2d=[torch.tensor([[5.0, 1.0, 6.0, 3.0, 5.5, 2.0]])],
                        gt_labels_2d=[torch.tensor([5], dtype=torch.int32)],
                    ),
                )

                output = LoadImagesFromFile(
                    target_intrinsics=SQUARE_INTRINSIC,
                    target_image_size=[MARKER_HEIGHT, MARKER_WIDTH],
                    cover_size=cover_size,
                )(sample)

                self.assertIsNotNone(output.detection2d_gt_sample)
                self.assertTrue(
                    torch.allclose(
                        output.detection2d_gt_sample.gt_bboxes_2d[0], torch.tensor(expected)
                    )
                )
                self.assertEqual(output.detection2d_gt_sample.gt_labels_2d[0].tolist(), [5])

    def test_an_image_of_another_size_is_rendered_into_the_target_image(self) -> None:
        """Test that the target image size decides the size a camera is served at.

        Input: one black 8x12 image with column 5 of row 2 lit, stored with the square-pixel
        intrinsics, and the same camera at twice the resolution as the target: 16x24.
        Expected: a 16x24 image with the target intrinsics, a lidar2image made of them, and
        the lit pixel on column 10 of row 4, x' = 2 * x and y' = 2 * y.
        """
        output = self.load(
            [self.build_marker_sample("camera0", SQUARE_INTRINSIC)],
            target_intrinsics=DOUBLE_INTRINSIC,
            target_image_size=[2 * MARKER_HEIGHT, 2 * MARKER_WIDTH],
        )

        target = torch.tensor(DOUBLE_INTRINSIC)
        self.assertEqual(output.images.shape, (1, 3, 2 * MARKER_HEIGHT, 2 * MARKER_WIDTH))
        self.assertTrue(torch.equal(output.camera_intrinsics[0], target))
        expected_lidar2image = torch.eye(4)
        expected_lidar2image[:3, :3] = target
        self.assertTrue(torch.equal(output.lidar2images[0], expected_lidar2image))
        self.assertTrue(torch.equal(output.images[0, :, 4, 10], torch.full((3,), 255.0)))
        self.assertEqual(output.images[0, 0].argmax().item(), 4 * (2 * MARKER_WIDTH) + 10)

    def test_cover_size_downscales_from_the_target_image_size(self) -> None:
        """Test that the downscale of an image of another size starts at the target size.

        Input: one 8x12 image with column 5 of row 2 lit, the same camera at 16x24 as the
        target, and a ``cover_size`` of 4x6.
        Expected: a 4x6 image, raw intrinsics equal to the target, augmented intrinsics and
        augmentation matrix scaled by a quarter, 4 / 16, where the stored size would give a
        half, and the lit pixel in the cell of column 2 and row 1.
        """
        output = self.load(
            [self.build_marker_sample("camera0", SQUARE_INTRINSIC)],
            target_intrinsics=DOUBLE_INTRINSIC,
            target_image_size=[2 * MARKER_HEIGHT, 2 * MARKER_WIDTH],
            cover_size=[MARKER_HEIGHT // 2, MARKER_WIDTH // 2],
        )

        target = torch.tensor(DOUBLE_INTRINSIC)
        scale = torch.diag(torch.tensor([0.25, 0.25, 1.0]))
        self.assertEqual(output.images.shape, (1, 3, MARKER_HEIGHT // 2, MARKER_WIDTH // 2))
        self.assertTrue(torch.equal(output.camera_intrinsics[0], target))
        self.assertTrue(torch.allclose(output.augmented_camera_intrinsics[0], scale @ target))
        expected_augmentation = torch.eye(4)
        expected_augmentation[:3, :3] = scale
        self.assertTrue(
            torch.allclose(output.image_augmentation_matrices[0], expected_augmentation)
        )
        # The lit pixel, on column 10 of row 4 of the 16x24 image, falls in the cell of column 2
        # and row 1.
        self.assertEqual(output.images[0, 0].argmax().item(), 1 * (MARKER_WIDTH // 2) + 2)

    def test_cameras_stored_at_two_sizes_are_served_in_one_image_size(self) -> None:
        """Test that a sample mixing two stored resolutions is served at the target one.

        Input: a 16x24 image stored with the target intrinsics and an 8x12 image of the same
        camera at half the resolution, both with column 5 of row 2 lit.
        Expected: two 16x24 images with the target intrinsics; the first is served as stored,
        the lit pixel of the second moves to column 10 of row 4.
        """
        double_size = (2 * MARKER_HEIGHT, 2 * MARKER_WIDTH)
        stored_at_target = self.build_marker_sample(
            "camera0", DOUBLE_INTRINSIC, background=7, size=double_size
        )

        output = self.load(
            [stored_at_target, self.build_marker_sample("camera1", SQUARE_INTRINSIC)],
            target_intrinsics=DOUBLE_INTRINSIC,
            target_image_size=list(double_size),
        )
        reference = self.load([stored_at_target])

        target = torch.tensor(DOUBLE_INTRINSIC)
        self.assertEqual(output.images.shape, (2, 3, *double_size))
        self.assertTrue(torch.equal(output.camera_intrinsics, target.expand(2, 3, 3)))
        self.assertTrue(torch.equal(output.images[0], reference.images[0]))
        self.assertTrue(torch.equal(output.lidar2images[0], reference.lidar2images[0]))
        self.assertTrue(torch.equal(output.images[1, :, 4, 10], torch.full((3,), 255.0)))

    def test_the_target_intrinsics_alone_do_not_keep_an_image_of_another_size(self) -> None:
        """Test that a camera with the target intrinsics and another image size is resampled.

        Input: one 8x12 image of value 200 with column 5 of row 2 lit, stored with the target
        intrinsics, and a target image size of 6x14.
        Expected: a 6x14 image holding the first 6 rows of the stored one, the lit pixel in its
        place, black on the two columns the stored image does not hold, with the target
        intrinsics.
        """
        output = self.load(
            [self.build_marker_sample("camera0", SQUARE_INTRINSIC, background=200)],
            target_intrinsics=SQUARE_INTRINSIC,
            target_image_size=[MARKER_HEIGHT - 2, MARKER_WIDTH + 2],
        )

        image = output.images[0]
        self.assertEqual(image.shape, (3, MARKER_HEIGHT - 2, MARKER_WIDTH + 2))
        self.assertTrue(bool((image[:, :, :MARKER_WIDTH] >= 200.0).all()))
        self.assertEqual(image[:, :, MARKER_WIDTH:].abs().sum().item(), 0.0)
        self.assertEqual(image[0, 2, 5].item(), 255.0)
        self.assertTrue(torch.equal(output.camera_intrinsics[0], torch.tensor(SQUARE_INTRINSIC)))

    def test_the_target_intrinsics_and_their_image_size_are_set_together(self) -> None:
        """Test that a target geometry missing its intrinsics or its image size is rejected.

        Input: target intrinsics without an image size, an image size without intrinsics, and
        image sizes that are not a positive height and width.
        Expected: each raises ValueError when the transform is built.
        """
        for arguments in (
            {"target_intrinsics": SQUARE_INTRINSIC},
            {"target_image_size": [MARKER_HEIGHT, MARKER_WIDTH]},
            {"target_intrinsics": SQUARE_INTRINSIC, "target_image_size": [MARKER_HEIGHT]},
            {"target_intrinsics": SQUARE_INTRINSIC, "target_image_size": [0, MARKER_WIDTH]},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                LoadImagesFromFile(**arguments)

    def test_a_target_that_is_not_a_pinhole_matrix_raises(self) -> None:
        """Test that a target that is not a pinhole matrix is rejected.

        Input: a skewed target, one with a zero focal length, one whose last row is not
        ``[0, 0, 1]`` and a 2x3 one.
        Expected: each raises ValueError when the transform is built.
        """
        for target in (
            [[2.0, 0.1, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 1.0]],
            [[2.0, 0.0, 4.0], [0.0, 2.0, 3.0], [0.0, 0.0, 2.0]],
            [[2.0, 0.0, 4.0], [0.0, 2.0, 3.0]],
        ):
            with self.subTest(target=target), self.assertRaises(ValueError):
                LoadImagesFromFile(
                    target_intrinsics=target, target_image_size=[MARKER_HEIGHT, MARKER_WIDTH]
                )


if __name__ == "__main__":
    unittest.main()
