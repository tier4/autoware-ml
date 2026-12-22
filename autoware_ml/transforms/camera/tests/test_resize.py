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

"""Unit tests for the camera image resize, crop, and padding transforms."""

from collections.abc import Sequence
import unittest
from unittest import mock

from jaxtyping import Bool, Float32, Int32
import numpy as np
import torch
from torch import Tensor
from torchvision import tv_tensors
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_2d.base_bbox2d import BaseBBoxes2D
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.transforms.base import BaseTransform, TransformsCompose
from autoware_ml.transforms.boxes2d.filters import BBoxes2DMinSizeFilter
from autoware_ml.transforms.camera.annotations2d import LoadAnnotations2DFromBoxes3D
from autoware_ml.transforms.camera.resize import (
    CoverResizeCropFlipRotImage,
    CropAndScale,
    ImageAugmentationParameters,
    ImageSpaceTransform,
    PadMultiViewImage,
    ResizeCropFlipRotImage,
    ResizeMultiviewImages,
    ValidationHorizontalCropPosition,
    ValidationVerticalCropPosition,
    ZoomOutCropFlipResizeImage,
    ZoomOutCropParameters,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase
from autoware_ml.transforms.tests.replayed_draws import ReplayedDraws
from autoware_ml.types.geometry import Box2DFieldIndex


# Size of the pinhole images the 2D box tests move boxes on.
PINHOLE_WIDTH, PINHOLE_HEIGHT = 160, 96
# Size of the image ZoomOutCropFlipResizeImage is tested on, and of its output.
ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH = 32, 40
ZOOM_OUT_TARGET_SIZE = (64, 80)
EXTENT_COLUMNS = [
    Box2DFieldIndex.X_MIN,
    Box2DFieldIndex.Y_MIN,
    Box2DFieldIndex.X_MAX,
    Box2DFieldIndex.Y_MAX,
]


class CameraImageDataTestCase(unittest.TestCase):
    """Base test case building a sample holding only camera image data."""

    def setUp(self) -> None:
        """Set up the camera calibration shared by all tests."""
        self.image_height = 32
        self.image_width = 48
        self.num_cameras = 2
        # A realistic pinhole intrinsic matrix for the image size under test.
        self.camera_intrinsic = torch.tensor(
            [[100.0, 0.0, 24.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )
        # A camera looking forward, one metre above and behind the lidar.
        self.lidar2cam = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

    def build_multi_task_gt_sample(self) -> ModelGTSample:
        """Build a minimal sample holding only camera image data.

        Returns:
            ModelGTSample holding random images and the test camera calibration.
        """
        homogeneous_intrinsic = torch.eye(4, dtype=torch.float32)
        homogeneous_intrinsic[:3, :3] = self.camera_intrinsic

        camera_image_data = BaseImages(
            images=torch.rand(
                (self.num_cameras, 3, self.image_height, self.image_width), dtype=torch.float32
            ),
            timestamps=torch.zeros(self.num_cameras, dtype=torch.float64),
            camera_intrinsics=self.camera_intrinsic.repeat(self.num_cameras, 1, 1),
            camera_names=[f"camera{index}" for index in range(self.num_cameras)],
            lidar2images=(homogeneous_intrinsic @ self.lidar2cam).repeat(self.num_cameras, 1, 1),
            lidar2cams=self.lidar2cam.repeat(self.num_cameras, 1, 1),
            distortion_models=["plumb_bob"] * self.num_cameras,
            distortion_coefficients=[torch.zeros(5)] * self.num_cameras,
            augmented_camera_intrinsics=self.camera_intrinsic.repeat(self.num_cameras, 1, 1),
            image_augmentation_matrices=torch.eye(4, dtype=torch.float32).repeat(
                self.num_cameras, 1, 1
            ),
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=camera_image_data,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

    def assert_augmentation_matrices_match_intrinsics(self, camera_image_data: BaseImages) -> None:
        """Assert the composed augmentation affines map the raw intrinsics onto the augmented ones.

        Args:
            camera_image_data: Camera image data returned by a transform.
        """
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics,
                camera_image_data.image_augmentation_pixel_affines()
                @ camera_image_data.camera_intrinsics,
                atol=1e-5,
            )
        )

    def assert_projection_is_consistent(self, camera_image_data: BaseImages) -> None:
        """Assert `lidar2images` projects like the augmented intrinsics and `lidar2cams`.

        Args:
            camera_image_data: Camera image data returned by a transform.
        """
        homogeneous_intrinsics = torch.eye(4, dtype=torch.float32).repeat(self.num_cameras, 1, 1)
        homogeneous_intrinsics[:, :3, :3] = camera_image_data.augmented_camera_intrinsics
        self.assertTrue(
            torch.allclose(
                camera_image_data.lidar2images,
                homogeneous_intrinsics @ camera_image_data.lidar2cams,
                atol=1e-5,
            )
        )

    def build_multi_task_gt_sample_with_depth_maps(self) -> ModelGTSample:
        """Build a sample whose camera image data already holds projected depth maps.

        Returns:
            ModelGTSample holding zero depth maps sized as the images.
        """
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        camera_image_data = BaseImages.model_validate(
            sample.camera_image_data.model_copy(
                update={
                    "depth_maps": torch.zeros(
                        (self.num_cameras, 2, self.image_height, self.image_width),
                        dtype=torch.float32,
                    )
                }
            )
        )
        return sample._replace(camera_image_data=camera_image_data)


class TestImageSpaceTransformWithDepthMaps(CameraImageDataTestCase):
    """Unit tests of the rejection of camera image data that already holds depth maps."""

    def test_resize_raises_when_depth_maps_already_exist(self) -> None:
        """Test that a resize refuses depth maps projected onto the images it would shrink."""
        sample = self.build_multi_task_gt_sample_with_depth_maps()

        with self.assertRaisesRegex(ValueError, "already holds depth_maps"):
            ResizeMultiviewImages(target_size=[self.image_height // 2, self.image_width // 2])(
                sample
            )

    def test_crop_and_scale_raises_when_depth_maps_already_exist(self) -> None:
        """Test that a crop refuses depth maps even though the image size is preserved."""
        sample = self.build_multi_task_gt_sample_with_depth_maps()

        with self.assertRaisesRegex(ValueError, "already holds depth_maps"):
            CropAndScale(probability=1.0)(sample)

    def test_pad_raises_when_depth_maps_already_exist(self) -> None:
        """Test that a pad refuses depth maps, which would stay smaller than the images."""
        sample = self.build_multi_task_gt_sample_with_depth_maps()

        with self.assertRaisesRegex(ValueError, "already holds depth_maps"):
            PadMultiViewImage(size_divisor=32)(sample)

    def test_resize_crop_flip_rot_raises_when_depth_maps_already_exist(self) -> None:
        """Test that the combined augmentation refuses depth maps."""
        sample = self.build_multi_task_gt_sample_with_depth_maps()

        with self.assertRaisesRegex(ValueError, "already holds depth_maps"):
            ResizeCropFlipRotImage(
                target_size=[self.image_height, self.image_width],
                resize_range=0.0,
                bottom_crop_ratio_range=[0.0, 0.0],
                training=False,
            )(sample)


class TestCropAndScale(CameraImageDataTestCase):
    """Unit tests for the CropAndScale transform."""

    def test_instantiation(self) -> None:
        """Test instantiation with default and custom parameters."""
        self.assertEqual(CropAndScale().crop_ratio, 0.8)
        self.assertEqual(CropAndScale(probability=0.9, crop_ratio=0.7).crop_ratio, 0.7)

    def test_missing_camera_image_data_key(self) -> None:
        """Test that missing 'camera_image_data' raises KeyError."""
        sample = self.build_multi_task_gt_sample()._replace(camera_image_data=None)

        with self.assertRaises(KeyError):
            CropAndScale(probability=1.0)(sample)

    def test_zero_probability_is_a_no_op(self) -> None:
        """Test that a zero probability leaves the sample untouched."""
        sample = self.build_multi_task_gt_sample()

        output = CropAndScale(probability=0.0)(sample)

        self.assertIs(output.camera_image_data, sample.camera_image_data)

    def test_image_size_preserved_and_intrinsics_updated(self) -> None:
        """Test that the crop is scaled back to the source size and zooms the intrinsics."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = CropAndScale(probability=1.0, crop_ratio=0.8)(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.images.shape, sample.camera_image_data.images.shape)
        # Scaling a crop back to the source size can only magnify the focal lengths.
        self.assertTrue(torch.all(camera_image_data.augmented_camera_intrinsics[:, 0, 0] >= 100.0))
        self.assertTrue(torch.all(camera_image_data.augmented_camera_intrinsics[:, 1, 1] >= 100.0))
        # The raw intrinsics stay untouched, only the augmented ones follow the transform.
        self.assertTrue(
            torch.equal(
                camera_image_data.camera_intrinsics, sample.camera_image_data.camera_intrinsics
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(camera_image_data)
        self.assert_projection_is_consistent(camera_image_data)

    def test_cameras_are_cropped_independently(self) -> None:
        """Test that every camera of a sample is given its own crop box."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()

        output = CropAndScale(probability=1.0, crop_ratio=0.5)(sample)

        assert output.camera_image_data is not None
        intrinsics = output.camera_image_data.augmented_camera_intrinsics
        self.assertFalse(torch.allclose(intrinsics[0], intrinsics[1]))


class TestResizeMultiviewImages(CameraImageDataTestCase):
    """Unit tests for the ResizeMultiviewImages transform."""

    def test_missing_camera_image_data_key(self) -> None:
        """Test that missing 'camera_image_data' raises KeyError."""
        sample = self.build_multi_task_gt_sample()._replace(camera_image_data=None)

        with self.assertRaises(KeyError):
            ResizeMultiviewImages(target_size=[16, 24])(sample)

    def test_images_and_intrinsics_are_scaled(self) -> None:
        """Test that halving the image size halves the focal lengths and the center."""
        sample = self.build_multi_task_gt_sample()

        output = ResizeMultiviewImages(target_size=[self.image_height // 2, self.image_width // 2])(
            sample
        )

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(
            camera_image_data.images.shape,
            (self.num_cameras, 3, self.image_height // 2, self.image_width // 2),
        )
        expected_intrinsic = torch.tensor(
            [[50.0, 0.0, 12.0], [0.0, 50.0, 8.0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics,
                expected_intrinsic.repeat(self.num_cameras, 1, 1),
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(camera_image_data)
        self.assert_projection_is_consistent(camera_image_data)

    def test_anisotropic_resize(self) -> None:
        """Test that the width and the height are scaled independently."""
        sample = self.build_multi_task_gt_sample()

        output = ResizeMultiviewImages(target_size=[self.image_height, self.image_width * 2])(
            sample
        )

        assert output.camera_image_data is not None
        intrinsics = output.camera_image_data.augmented_camera_intrinsics
        self.assertTrue(torch.allclose(intrinsics[:, 0, 0], torch.full((2,), 200.0)))
        self.assertTrue(torch.allclose(intrinsics[:, 1, 1], torch.full((2,), 100.0)))

    def test_projected_point_follows_the_resize(self) -> None:
        """Test that a lidar point projects onto the pixel the resize maps it to."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        # (4, ), a point five metres in front of the lidar.
        point = torch.tensor([1.0, 0.5, 5.0, 1.0], dtype=torch.float32)
        source_projection = sample.camera_image_data.lidar2images[0] @ point
        source_pixel = source_projection[:2] / source_projection[2]

        output = ResizeMultiviewImages(target_size=[self.image_height // 2, self.image_width // 2])(
            sample
        )

        assert output.camera_image_data is not None
        projection = output.camera_image_data.lidar2images[0] @ point
        self.assertTrue(
            torch.allclose(projection[:2] / projection[2], source_pixel / 2.0, atol=1e-5)
        )


class TestPadMultiViewImage(CameraImageDataTestCase):
    """Unit tests for the PadMultiViewImage transform."""

    def test_requires_exactly_one_size_argument(self) -> None:
        """Test that giving none or both size arguments raises ValueError."""
        with self.assertRaises(ValueError):
            PadMultiViewImage()
        with self.assertRaises(ValueError):
            PadMultiViewImage(size=[64, 64], size_divisor=32)

    def test_pads_to_size_divisor(self) -> None:
        """Test that the images are rounded up to a multiple of the size divisor."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = PadMultiViewImage(size_divisor=32, pad_value=0.0)(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.images.shape, (self.num_cameras, 3, 32, 64))
        # The padding is appended at the bottom and the right, the source pixels stay put.
        self.assertTrue(
            torch.equal(
                camera_image_data.images[:, :, : self.image_height, : self.image_width],
                sample.camera_image_data.images,
            )
        )
        self.assertTrue(torch.all(camera_image_data.images[:, :, :, self.image_width :] == 0.0))

    def test_pads_to_fixed_size_and_keeps_intrinsics(self) -> None:
        """Test that padding to a fixed size leaves the intrinsics untouched."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = PadMultiViewImage(size=[64, 64], pad_value=1.0)(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(camera_image_data.images.shape, (self.num_cameras, 3, 64, 64))
        self.assertTrue(torch.all(camera_image_data.images[:, :, self.image_height :, :] == 1.0))
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics,
                sample.camera_image_data.augmented_camera_intrinsics,
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(camera_image_data)
        self.assert_projection_is_consistent(camera_image_data)

    def test_smaller_target_size_raises(self) -> None:
        """Test that padding to a smaller size than the images raises ValueError."""
        sample = self.build_multi_task_gt_sample()

        with self.assertRaises(ValueError):
            PadMultiViewImage(size=[16, 16])(sample)


class TestResizeCropFlipRotImage(CameraImageDataTestCase):
    """Unit tests for the ResizeCropFlipRotImage transform."""

    def test_missing_camera_image_data_key(self) -> None:
        """Test that missing 'camera_image_data' raises KeyError."""
        sample = self.build_multi_task_gt_sample()._replace(camera_image_data=None)

        with self.assertRaises(KeyError):
            ResizeCropFlipRotImage(
                target_size=[16, 24],
                resize_range=[0.5, 0.5],
                bottom_crop_ratio_range=[0.0, 0.0],
                training=False,
            )(sample)

    def test_target_size_and_intrinsics_in_validation(self) -> None:
        """Test that a plain half resize is deterministic and only scales the intrinsics."""
        sample = self.build_multi_task_gt_sample()

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height // 2, self.image_width // 2],
            resize_range=[0.5, 0.5],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        self.assertEqual(
            camera_image_data.images.shape,
            (self.num_cameras, 3, self.image_height // 2, self.image_width // 2),
        )
        expected_intrinsic = torch.tensor(
            [[50.0, 0.0, 12.0], [0.0, 50.0, 8.0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics,
                expected_intrinsic.repeat(self.num_cameras, 1, 1),
                atol=1e-5,
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(camera_image_data)
        self.assert_projection_is_consistent(camera_image_data)

    def test_composes_onto_the_intrinsics_of_earlier_image_transforms(self) -> None:
        """Test that the resize composes onto the intrinsics an earlier transform left behind."""
        sample = self.build_multi_task_gt_sample()
        halved = ResizeMultiviewImages(target_size=[self.image_height // 2, self.image_width // 2])(
            sample
        )
        assert halved.camera_image_data is not None

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height // 4, self.image_width // 4],
            resize_range=[0.5, 0.5],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )(halved)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        # Two halvings quarter the focal lengths and the principal point of the raw intrinsics.
        expected_intrinsic = torch.tensor(
            [[25.0, 0.0, 6.0], [0.0, 25.0, 4.0], [0.0, 0.0, 1.0]], dtype=torch.float32
        )
        self.assertTrue(
            torch.allclose(
                camera_image_data.augmented_camera_intrinsics,
                expected_intrinsic.repeat(self.num_cameras, 1, 1),
                atol=1e-5,
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(camera_image_data)
        self.assert_projection_is_consistent(camera_image_data)

    def test_scalar_resize_range_covers_the_target_size(self) -> None:
        """Test that a scalar resize range is read as a tolerance around a covering resize."""
        transform = ResizeCropFlipRotImage(
            target_size=[self.image_height // 2, self.image_width // 4],
            resize_range=0.0,
            bottom_crop_ratio_range=[0.0, 0.0],
            training=True,
        )

        parameters = transform.sample_augmentation(self.image_height, self.image_width)

        # The target is narrower than the source: the resize covers the target height and
        # the excess width is cropped away instead of being zero-filled.
        self.assertEqual(parameters.resized_height, self.image_height // 2)
        self.assertEqual(parameters.resized_width, self.image_width // 2)
        self.assertEqual(parameters.crop_top, 0)
        self.assertGreaterEqual(parameters.crop_left, 0)
        self.assertLessEqual(parameters.crop_left, self.image_width // 2 - self.image_width // 4)

    def test_crop_is_placed_at_random_along_the_width_in_training(self) -> None:
        """Test that the crop box slides along the width in training and is centered otherwise."""
        np.random.seed(0)
        target_width = self.image_width // 2
        training_transform = ResizeCropFlipRotImage(
            target_size=[self.image_height, target_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=True,
        )
        validation_transform = ResizeCropFlipRotImage(
            target_size=[self.image_height, target_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )

        crop_lefts = {
            training_transform.sample_augmentation(self.image_height, self.image_width).crop_left
            for _ in range(20)
        }
        validation_parameters = validation_transform.sample_augmentation(
            self.image_height, self.image_width
        )

        self.assertGreater(len(crop_lefts), 1)
        self.assertTrue(
            all(0 <= crop_left <= self.image_width - target_width for crop_left in crop_lefts)
        )
        self.assertEqual(validation_parameters.crop_left, (self.image_width - target_width) // 2)

    def test_bottom_crop_ratio_drops_the_bottom_of_the_image(self) -> None:
        """Test that the bottom crop ratio lifts the crop box and zero-fills above the image."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        image = sample.camera_image_data.images[0]
        half_height = self.image_height // 2

        transform = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.5, 0.5],
            training=False,
        )
        parameters = transform.sample_augmentation(self.image_height, self.image_width)
        augmented_image, image_transform = transform.apply_augmentation(image, parameters)

        # The bottom half of the image is dropped, the top half lands at the bottom of the
        # crop box and the rows above the image are zero-filled.
        self.assertEqual(parameters.crop_top, -half_height)
        self.assertEqual(parameters.crop_left, 0)
        self.assertTrue(
            torch.equal(augmented_image[:, :half_height], torch.zeros_like(image[:, :half_height]))
        )
        self.assertTrue(torch.allclose(augmented_image[:, half_height:], image[:, :half_height]))
        shifted_pixel = image_transform @ torch.tensor([12.0, 8.0, 1.0])
        self.assertAlmostEqual(float(shifted_pixel[0]), 12.0)
        self.assertAlmostEqual(float(shifted_pixel[1]), 8.0 + half_height)

    def test_horizontal_flip_matches_the_intrinsics(self) -> None:
        """Test that a flipped image is described by the flipped augmented intrinsics."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        image = sample.camera_image_data.images[0]

        transform = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=True,
            random_horizontal_flip=True,
        )
        parameters = transform.sample_augmentation(self.image_height, self.image_width)
        parameters = parameters._replace(horizontal_flip=True)
        augmented_image, image_transform = transform.apply_augmentation(image, parameters)

        self.assertTrue(torch.allclose(augmented_image, torch.flip(image, dims=[-1])))
        # The principal point is mirrored about the center of the image width.
        principal_point = image_transform @ torch.tensor([24.0, 16.0, 1.0])
        self.assertAlmostEqual(float(principal_point[0]), self.image_width - 1.0 - 24.0)
        self.assertAlmostEqual(float(principal_point[1]), 16.0)

    def test_rotation_matches_the_intrinsics(self) -> None:
        """Test that the image transform predicts where a rotation moves a pixel."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        # A single lit pixel whose location can be recovered from the rotated image.
        image = torch.zeros_like(sample.camera_image_data.images[0])
        image[:, 8, 12] = 1.0

        transform = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )
        parameters = transform.sample_augmentation(self.image_height, self.image_width)
        parameters = parameters._replace(rotation=90.0)
        augmented_image, image_transform = transform.apply_augmentation(image, parameters)

        rotated_pixel = image_transform @ torch.tensor([12.0, 8.0, 1.0])
        lit_index = int(torch.argmax(augmented_image[0].flatten()))
        lit_y, lit_x = divmod(lit_index, self.image_width)
        self.assertAlmostEqual(float(rotated_pixel[0]), lit_x, places=4)
        self.assertAlmostEqual(float(rotated_pixel[1]), lit_y, places=4)

    def test_cameras_are_augmented_independently(self) -> None:
        """Test that every camera of a sample is given its own augmentation."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[0.5, 1.5],
            bottom_crop_ratio_range=[0.0, 0.3],
            training=True,
        )(sample)

        assert output.camera_image_data is not None
        intrinsics = output.camera_image_data.augmented_camera_intrinsics
        self.assertFalse(torch.allclose(intrinsics[0], intrinsics[1]))
        self.assert_projection_is_consistent(output.camera_image_data)

    def build_training_transform(
        self, per_camera_augmentation: bool = True
    ) -> ResizeCropFlipRotImage:
        """A transform that draws every part of the augmentation, per camera or for all."""
        return ResizeCropFlipRotImage(
            target_size=[16, 24],
            resize_range=[0.5, 1.5],
            bottom_crop_ratio_range=[0.0, 0.3],
            training=True,
            random_horizontal_flip=True,
            rotation_range=[-5.0, 5.0],
            per_camera_augmentation=per_camera_augmentation,
        )

    def augmented_intrinsics(
        self, pipeline: TransformsCompose, stream_seed: Sequence[int] | None = None
    ) -> Float32[Tensor, "num_cameras 3 3"]:
        """Augmented intrinsics the pipeline gives a fresh sample of a stream."""
        output = pipeline(self.build_multi_task_gt_sample(), stream_seed=stream_seed)
        assert output.camera_image_data is not None
        self.assert_projection_is_consistent(output.camera_image_data)
        return output.camera_image_data.augmented_camera_intrinsics

    def test_frames_and_cameras_of_a_stream_get_the_same_augmentation(self) -> None:
        """
        Input: a training transform drawing resize, crop, flip and rotation with one draw
        for all the cameras, two frames transformed with the seed of one stream and one
        frame with the seed of another.
        Expected: the draw the transform keeps augments every camera of every frame of its
        stream, and another stream is augmented differently.
        Check: the augmented intrinsics of the two frames are equal, the two cameras of a
        frame are equal, and the frame of the other stream differs.
        """
        pipeline = TransformsCompose([self.build_training_transform(per_camera_augmentation=False)])

        first = self.augmented_intrinsics(pipeline, (0, 0, 0))
        second = self.augmented_intrinsics(pipeline, (0, 0, 0))
        other = self.augmented_intrinsics(pipeline, (0, 0, 1))

        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first[0], first[1]))
        self.assertFalse(torch.equal(first, other))

    def test_cameras_of_a_stream_keep_a_draw_of_their_own(self) -> None:
        """
        Input: a training transform drawing per camera, two frames transformed with the
        seed of one stream and one frame with the seed of another, and a second pipeline
        built alike reading the first stream, as another dataloader worker does.
        Expected: every camera draws its own augmentation with the first frame of a stream
        and keeps it over the later frames, with the same values in every worker.
        Check: the augmented intrinsics of the two frames are equal, the two cameras of a
        frame differ, the frame of the other stream differs, and the other worker gets the
        intrinsics of the first frame.
        """
        pipeline = TransformsCompose([self.build_training_transform()])
        other_worker = TransformsCompose([self.build_training_transform()])

        first = self.augmented_intrinsics(pipeline, (0, 0, 0))
        second = self.augmented_intrinsics(pipeline, (0, 0, 0))
        other = self.augmented_intrinsics(pipeline, (0, 0, 1))

        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertFalse(torch.equal(first, other))
        self.assertTrue(torch.equal(self.augmented_intrinsics(other_worker, (0, 0, 0)), first))

    def test_cameras_share_one_draw_outside_a_stream_when_asked(self) -> None:
        """
        Input: a training transform with one draw for all the cameras, and two frames
        transformed outside a stream.
        Expected: the cameras of a frame share one draw, and every frame draws again.
        Check: the two cameras of either frame get equal augmented intrinsics, and the two
        frames get different ones.
        """
        np.random.seed(0)
        pipeline = TransformsCompose([self.build_training_transform(per_camera_augmentation=False)])

        first = self.augmented_intrinsics(pipeline)
        second = self.augmented_intrinsics(pipeline)

        self.assertTrue(torch.equal(first[0], first[1]))
        self.assertTrue(torch.equal(second[0], second[1]))
        self.assertFalse(torch.equal(first, second))

    def test_cameras_draw_on_their_own_again_after_a_stream(self) -> None:
        """
        Input: a training transform that read a frame of a stream, and one frame outside
        the stream transformed afterwards.
        Expected: outside a stream every camera draws its own augmentation again.
        Check: the two cameras of the frame get different augmented intrinsics, and the
        frame is not augmented as the frame of the stream.
        """
        np.random.seed(0)
        pipeline = TransformsCompose([self.build_training_transform()])

        in_stream = self.augmented_intrinsics(pipeline, (0, 0, 0))
        intrinsics = self.augmented_intrinsics(pipeline)

        self.assertFalse(torch.equal(intrinsics[0], intrinsics[1]))
        self.assertFalse(torch.equal(intrinsics, in_stream))

    def test_a_random_state_draws_the_augmentation_of_the_global_one(self) -> None:
        """
        Input: a training transform sampling the augmentation of a 32 x 48 image, once from
        the global random state of NumPy seeded with 5 and once from a random state of its
        own seeded with 5.
        Expected: a frame of a stream is sampled as a frame on its own, only from the random
        state it is given.
        Check: both samples are the same resized size, crop box, flip and rotation.
        """
        transform = self.build_training_transform()

        np.random.seed(5)
        from_global = transform.sample_augmentation(self.image_height, self.image_width)
        from_its_own = transform.sample_augmentation(
            self.image_height, self.image_width, np.random.RandomState(5)
        )

        self.assertEqual(from_its_own, from_global)

    def test_a_stream_in_validation_is_augmented_as_a_single_frame(self) -> None:
        """
        Input: a validation transform, one frame transformed on its own and one with the
        seed of a stream.
        Expected: validation keeps the middle of every range for a stream, the values it
        applies to a single frame.
        Check: both frames get the same augmented intrinsics.
        """
        pipeline = TransformsCompose(
            [
                ResizeCropFlipRotImage(
                    target_size=[16, 24],
                    resize_range=[0.5, 1.5],
                    bottom_crop_ratio_range=[0.0, 0.3],
                    training=False,
                )
            ]
        )

        single_frame = self.augmented_intrinsics(pipeline)

        self.assertTrue(torch.equal(self.augmented_intrinsics(pipeline, (0, 0, 0)), single_frame))

    @staticmethod
    def intensity_centroid(
        image: Float32[Tensor, "num_channels height width"],
    ) -> tuple[float, float]:
        """Locate the intensity-weighted centroid of an image in continuous pixel coordinates.

        Pixel ``(column, row)`` covers ``[column, column + 1) x [row, row + 1)``, the
        convention the resize follows, so its center sits at ``(column + 0.5, row + 0.5)``.

        Args:
            image: Image whose first channel holds the intensities.

        Returns:
            The centroid as ``(x, y)``.
        """
        weights = image[0]
        rows = torch.arange(weights.shape[0], dtype=torch.float32) + 0.5
        columns = torch.arange(weights.shape[1], dtype=torch.float32) + 0.5
        total = float(weights.sum())
        return (
            float((weights.sum(dim=0) * columns).sum() / total),
            float((weights.sum(dim=1) * rows).sum() / total),
        )

    def test_image_transform_matches_pixels_for_a_mismatched_aspect_ratio(self) -> None:
        """Test that the image transform describes the pixel mapping across aspect ratios.

        Regression test: with a source aspect ratio different from the target one, a hidden
        second resize used to stretch the pixels without entering the transform,
        desynchronizing the augmented intrinsics from the image.
        """
        source_height, source_width = 930, 1440
        image = torch.zeros((3, source_height, source_width), dtype=torch.float32)
        # A block whose center sits at (720, 465) in continuous pixel coordinates.
        image[:, 450:480, 705:735] = 1.0
        transform = ResizeCropFlipRotImage(
            target_size=[240, 320],
            resize_range=0.02,
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )

        parameters = transform.sample_augmentation(source_height, source_width)
        augmented_image, image_transform = transform.apply_augmentation(image, parameters)

        self.assertEqual(augmented_image.shape, (3, 240, 320))
        # The resize covers the target height, the excess width is cropped symmetrically.
        self.assertEqual((parameters.resized_height, parameters.resized_width), (240, 372))
        self.assertEqual((parameters.crop_top, parameters.crop_left), (0, 26))
        predicted = image_transform @ torch.tensor([720.0, 465.0, 1.0])
        centroid_x, centroid_y = self.intensity_centroid(augmented_image)
        self.assertAlmostEqual(centroid_x, float(predicted[0]), delta=0.05)
        self.assertAlmostEqual(centroid_y, float(predicted[1]), delta=0.05)

    def test_image_transform_holds_the_scale_of_the_whole_pixel_resize(self) -> None:
        """Test that the transform scale is the one of the rounded resized size.

        Regression test: ``source * resize`` is rounded to whole pixels before resizing, so
        the effective scale along each axis is ``resized / source`` rather than ``resize``.
        """
        source_height, source_width = 930, 1440
        image = torch.zeros((3, source_height, source_width), dtype=torch.float32)
        # A block whose center sits at (1300, 465), near the edge of the crop box.
        image[:, 450:480, 1285:1315] = 1.0
        transform = ResizeCropFlipRotImage(
            target_size=[240, 320],
            # 1440 * 0.2583 = 371.95, rounded to 372 whole pixels.
            resize_range=[0.2583, 0.2583],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=False,
        )

        parameters = transform.sample_augmentation(source_height, source_width)
        augmented_image, image_transform = transform.apply_augmentation(image, parameters)

        self.assertEqual(parameters.resized_width, 372)
        self.assertAlmostEqual(float(image_transform[0, 0]) * source_width, 372.0, places=3)
        self.assertAlmostEqual(float(image_transform[1, 1]) * source_height, 240.0, places=3)
        predicted = image_transform @ torch.tensor([1300.0, 465.0, 1.0])
        centroid_x, centroid_y = self.intensity_centroid(augmented_image)
        self.assertAlmostEqual(centroid_x, float(predicted[0]), delta=0.05)
        self.assertAlmostEqual(centroid_y, float(predicted[1]), delta=0.05)


class TestCoverResizeCropFlipRotImage(CameraImageDataTestCase):
    """Unit tests for the CoverResizeCropFlipRotImage transform."""

    def test_wider_target_fixes_the_width_and_rounds_the_height_upward(self) -> None:
        """Test the resized size when the width asks for the larger resize.

        Input: a 32x48 image and a 10x20 target, the width resize 20/48 above 10/32.
        Expected: the width is the target width and the height ceil(32 * 20 / 48) = 14.
        """
        transform = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        parameters = transform.sample_augmentation(self.image_height, self.image_width)

        self.assertEqual((parameters.resized_height, parameters.resized_width), (14, 20))

    def test_taller_target_fixes_the_height_and_rounds_the_width_upward(self) -> None:
        """Test the resized size when the height asks for the larger resize.

        Input: a 32x48 image and a 20x10 target, the height resize 20/32 above 10/48.
        Expected: the height is the target height and the width ceil(48 * 20 / 32) = 30.
        """
        transform = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        parameters = transform.sample_augmentation(self.image_height, self.image_width)

        self.assertEqual((parameters.resized_height, parameters.resized_width), (20, 30))

    def test_fixed_side_is_exact_where_the_float_resize_overshoots(self) -> None:
        """Test that the side set to the target does not gain a pixel from a float error.

        Input: a 7x70 image and a 29x64 target, where ceil(7 * (29 / 7)) is 30 in floats.
        Expected: the resized height is exactly the target height, the width ten times it.
        """
        transform = CoverResizeCropFlipRotImage(
            target_size=[29, 64],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        parameters = transform.sample_augmentation(7, 70)

        self.assertEqual((parameters.resized_height, parameters.resized_width), (29, 290))

    def test_crop_is_centered_in_validation(self) -> None:
        """Test that validation centers the crop and neither flips nor rotates.

        Input: a 32x48 image with a 10x20 target, then a 20x10 target, a flip and a rotation
        range, in validation.
        Expected: the crop sits in the middle of the 14x20 resized image along the height and
        of the 20x30 one along the width, neither flipped nor rotated, and the output has the
        target size with consistent intrinsics.
        """
        transform = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
            random_horizontal_flip=True,
            rotation_range=[-10.0, 10.0],
        )
        tall = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        parameters = transform.sample_augmentation(self.image_height, self.image_width)
        tall_parameters = tall.sample_augmentation(self.image_height, self.image_width)
        output = transform(self.build_multi_task_gt_sample())

        self.assertEqual((parameters.crop_top, parameters.crop_left), (2, 0))
        self.assertEqual((tall_parameters.crop_top, tall_parameters.crop_left), (0, 10))
        self.assertFalse(parameters.horizontal_flip)
        self.assertEqual(parameters.rotation, 0.0)
        assert output.camera_image_data is not None
        self.assertEqual(output.camera_image_data.images.shape, (self.num_cameras, 3, 10, 20))
        self.assert_augmentation_matrices_match_intrinsics(output.camera_image_data)
        self.assert_projection_is_consistent(output.camera_image_data)

    def test_validation_crop_keeps_the_top_or_the_bottom_when_asked(self) -> None:
        """Test that validation keeps the asked part of the resized image along the height.

        Input: a 32x48 image with a 10x20 target, resized to 14x20, in validation with the
        crop position set to the top, then the bottom, then the center.
        Expected: the crop starts at row 0, then at row 4 so it ends on the last row, then at
        row 2. The top crop holds the first rows of the bottom one shifted by 4 rows, and the
        intrinsics stay consistent.
        """
        top = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.TOP,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )
        bottom = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.BOTTOM,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )
        center = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        top_parameters = top.sample_augmentation(self.image_height, self.image_width)
        bottom_parameters = bottom.sample_augmentation(self.image_height, self.image_width)
        center_parameters = center.sample_augmentation(self.image_height, self.image_width)
        sample = self.build_multi_task_gt_sample()
        top_output = top(sample)
        bottom_output = bottom(sample)

        self.assertEqual((top_parameters.crop_top, top_parameters.crop_left), (0, 0))
        self.assertEqual((bottom_parameters.crop_top, bottom_parameters.crop_left), (4, 0))
        self.assertEqual((center_parameters.crop_top, center_parameters.crop_left), (2, 0))
        assert top_output.camera_image_data is not None
        assert bottom_output.camera_image_data is not None
        torch.testing.assert_close(
            top_output.camera_image_data.images[:, :, 4:, :],
            bottom_output.camera_image_data.images[:, :, :6, :],
        )
        self.assert_augmentation_matrices_match_intrinsics(top_output.camera_image_data)
        self.assert_projection_is_consistent(top_output.camera_image_data)
        self.assert_augmentation_matrices_match_intrinsics(bottom_output.camera_image_data)
        self.assert_projection_is_consistent(bottom_output.camera_image_data)

    def test_validation_crop_keeps_the_left_or_the_right_when_asked(self) -> None:
        """Test that validation keeps the asked part of the resized image along the width.

        Input: a 32x48 image with a 20x10 target, resized to 20x30, in validation with the
        horizontal crop position set to the left, then the right, then the center.
        Expected: the crop starts at column 0, then at column 20 so it ends on the last
        column, then at column 10, and the intrinsics stay consistent.
        """
        left = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.LEFT,
        )
        right = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.RIGHT,
        )
        center = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=False,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        left_parameters = left.sample_augmentation(self.image_height, self.image_width)
        right_parameters = right.sample_augmentation(self.image_height, self.image_width)
        center_parameters = center.sample_augmentation(self.image_height, self.image_width)
        left_output = left(self.build_multi_task_gt_sample())
        right_output = right(self.build_multi_task_gt_sample())

        self.assertEqual((left_parameters.crop_top, left_parameters.crop_left), (0, 0))
        self.assertEqual((right_parameters.crop_top, right_parameters.crop_left), (0, 20))
        self.assertEqual((center_parameters.crop_top, center_parameters.crop_left), (0, 10))
        assert left_output.camera_image_data is not None
        assert right_output.camera_image_data is not None
        self.assert_augmentation_matrices_match_intrinsics(left_output.camera_image_data)
        self.assert_projection_is_consistent(left_output.camera_image_data)
        self.assert_augmentation_matrices_match_intrinsics(right_output.camera_image_data)
        self.assert_projection_is_consistent(right_output.camera_image_data)

    def test_validation_crop_position_is_ignored_in_training(self) -> None:
        """Test that training places the crop at random whatever the validation position.

        Input: a 32x48 image with a 20x10 target, resized to 20x30, in training with the
        validation crop position set to the bottom right, then to the center with the same
        seed.
        Expected: both transforms draw the same augmentation.
        """
        bottom = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.BOTTOM,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.RIGHT,
        )
        center = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        bottom_parameters = bottom.sample_augmentation(
            self.image_height, self.image_width, np.random.RandomState(0)
        )
        center_parameters = center.sample_augmentation(
            self.image_height, self.image_width, np.random.RandomState(0)
        )

        self.assertEqual(bottom_parameters, center_parameters)

    def test_crop_position_that_is_not_a_member_of_its_enum_raises(self) -> None:
        """Test that a crop position is accepted only as a member of the enum of its axis.

        Input: a vertical crop position given as the string ``center``, then a horizontal
            one given as a member of the vertical enum.
        Expected: a TypeError at construction for both.
        """
        with self.assertRaises(TypeError):
            CoverResizeCropFlipRotImage(
                target_size=[10, 20],
                training=False,
                validation_vertical_crop_position="center",
                validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
            )
        with self.assertRaises(TypeError):
            CoverResizeCropFlipRotImage(
                target_size=[10, 20],
                training=False,
                validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
                validation_horizontal_crop_position=ValidationVerticalCropPosition.TOP,
            )

    def test_crop_is_placed_at_random_inside_the_resized_image_in_training(self) -> None:
        """Test that training slides the crop over the whole overflow and never past it.

        Input: a 32x48 image with a 10x20 target, then a 20x10 target, drawn 200 times each.
        Expected: the crop offset along the overflowing side takes every value from 0 to the
        overflow, both ends included, and stays 0 along the side set to the target.
        """
        np.random.seed(0)
        wide = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )
        tall = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        wide_draws = [
            wide.sample_augmentation(self.image_height, self.image_width) for _ in range(200)
        ]
        tall_draws = [
            tall.sample_augmentation(self.image_height, self.image_width) for _ in range(200)
        ]

        self.assertEqual({draw.crop_top for draw in wide_draws}, set(range(5)))
        self.assertEqual({draw.crop_left for draw in wide_draws}, {0})
        self.assertEqual({draw.crop_top for draw in tall_draws}, {0})
        self.assertEqual({draw.crop_left for draw in tall_draws}, set(range(21)))

    def test_flip_and_rotation_are_drawn_in_training_when_asked(self) -> None:
        """Test that training draws the flip and the rotation, and only when they are set.

        Input: a 32x48 image and a 10x20 target drawn 200 times in training, once with a flip
        and a rotation range of -10 to 10 degrees and once with neither.
        Expected: with them the images are flipped in some draws and not in others, and the
        rotations take both signs inside the range. Without them no draw flips or rotates.
        """
        np.random.seed(0)
        augmenting = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
            random_horizontal_flip=True,
            rotation_range=[-10.0, 10.0],
        )
        plain = CoverResizeCropFlipRotImage(
            target_size=[10, 20],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        augmenting_draws = [
            augmenting.sample_augmentation(self.image_height, self.image_width) for _ in range(200)
        ]
        plain_draws = [
            plain.sample_augmentation(self.image_height, self.image_width) for _ in range(200)
        ]

        rotations = [draw.rotation for draw in augmenting_draws]
        self.assertEqual({draw.horizontal_flip for draw in augmenting_draws}, {False, True})
        self.assertLess(min(rotations), 0.0)
        self.assertGreater(max(rotations), 0.0)
        self.assertGreaterEqual(min(rotations), -10.0)
        self.assertLessEqual(max(rotations), 10.0)
        self.assertEqual({draw.horizontal_flip for draw in plain_draws}, {False})
        self.assertEqual({draw.rotation for draw in plain_draws}, {0.0})

    def test_a_random_state_draws_the_augmentation_of_the_global_one(self) -> None:
        """Test that the augmentation is drawn from the random state given, and only from it.

        Input: a training transform with a flip, a rotation range and a 20x10 target sampling
        a 32x48 image, once from the global random state of NumPy seeded with 5 and once
        from a random state of its own seeded with 5.
        Expected: both samples are the same crop box, flip and rotation, and sampling from a
        random state of its own leaves the next draw of the global one as it was.
        """
        transform = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
            random_horizontal_flip=True,
            rotation_range=[-10.0, 10.0],
        )

        np.random.seed(5)
        from_global = transform.sample_augmentation(self.image_height, self.image_width)
        from_its_own = transform.sample_augmentation(
            self.image_height, self.image_width, np.random.RandomState(5)
        )
        np.random.seed(5)
        expected_next_draw = float(np.random.uniform())
        np.random.seed(5)
        transform.sample_augmentation(self.image_height, self.image_width, np.random.RandomState(3))
        next_draw = float(np.random.uniform())

        self.assertEqual(from_its_own, from_global)
        self.assertEqual(next_draw, expected_next_draw)

    def test_cameras_share_one_draw_when_asked(self) -> None:
        """Test that `per_camera_augmentation` decides whether the cameras share a draw.

        Input: a two-camera frame of 32x48 images and a 20x10 target in training, augmented
        once with one draw for all the cameras and once with a draw per camera.
        Expected: the two cameras get equal augmented intrinsics when they share the draw
        and different ones when each draws its own.
        """
        np.random.seed(0)
        shared = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
            per_camera_augmentation=False,
        )
        per_camera = CoverResizeCropFlipRotImage(
            target_size=[20, 10],
            training=True,
            validation_vertical_crop_position=ValidationVerticalCropPosition.CENTER,
            validation_horizontal_crop_position=ValidationHorizontalCropPosition.CENTER,
        )

        shared_output = shared(self.build_multi_task_gt_sample())
        per_camera_output = per_camera(self.build_multi_task_gt_sample())

        assert shared_output.camera_image_data is not None
        assert per_camera_output.camera_image_data is not None
        shared_intrinsics = shared_output.camera_image_data.augmented_camera_intrinsics
        per_camera_intrinsics = per_camera_output.camera_image_data.augmented_camera_intrinsics
        self.assertTrue(torch.equal(shared_intrinsics[0], shared_intrinsics[1]))
        self.assertFalse(torch.equal(per_camera_intrinsics[0], per_camera_intrinsics[1]))


class TestImageAugmentationMatrices(CameraImageDataTestCase):
    """Unit tests for the composed image augmentation matrices."""

    # (4, ), a homogeneous lidar point five metres in front of the lidar, projecting in
    # front of every camera under test.
    LIDAR_POINT = torch.tensor([1.0, 0.5, 5.0, 1.0], dtype=torch.float32)

    def project_lidar_point(
        self, camera_image_data: BaseImages, camera_index: int
    ) -> Float32[Tensor, "3"]:
        """Project `LIDAR_POINT` onto the pixel plane of one camera.

        Args:
            camera_image_data: Camera image data holding the projection matrices.
            camera_index: Index of the camera the point is projected onto.

        Returns:
            The homogeneous pixel ``(u, v, 1)`` the point projects onto.
        """
        projection = camera_image_data.lidar2images[camera_index] @ self.LIDAR_POINT
        return projection[:3] / projection[2]

    def assert_inverse_recovers_the_source_pixel(
        self,
        source_camera_image_data: BaseImages,
        augmented_camera_image_data: BaseImages,
        atol: float = 1e-4,
    ) -> None:
        """Assert un-augmenting the augmented projection lands on the source pixel.

        The augmentation only remaps pixels, so the pixel a point projects onto in the
        augmented image, mapped back through the inverse of the composed affine, has to be
        the pixel the very same point projects onto in the source image.

        Args:
            source_camera_image_data: Camera image data before the transforms.
            augmented_camera_image_data: Camera image data returned by the transforms.
            atol: Absolute pixel tolerance of the comparison.
        """
        for camera_index in range(self.num_cameras):
            source_pixel = self.project_lidar_point(source_camera_image_data, camera_index)
            augmented_pixel = self.project_lidar_point(augmented_camera_image_data, camera_index)
            inverse_augmentation = torch.linalg.inv(
                augmented_camera_image_data.image_augmentation_pixel_affines()[camera_index]
            )
            recovered_pixel = inverse_augmentation @ augmented_pixel
            recovered_pixel = recovered_pixel / recovered_pixel[2]
            self.assertTrue(
                torch.allclose(recovered_pixel, source_pixel, atol=atol),
                f"camera {camera_index}: {recovered_pixel} != {source_pixel}",
            )

    def test_inverse_recovers_the_source_pixel_after_a_resize(self) -> None:
        """Test that a plain resize is undone by the inverse of the stored affine."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = ResizeMultiviewImages(target_size=[self.image_height, self.image_width * 2])(
            sample
        )

        assert output.camera_image_data is not None
        self.assert_inverse_recovers_the_source_pixel(
            sample.camera_image_data, output.camera_image_data
        )

    def test_inverse_recovers_the_source_pixel_after_a_crop_and_scale(self) -> None:
        """Test that a per-camera crop is undone by the inverse of the stored affine."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = CropAndScale(probability=1.0, crop_ratio=0.6)(sample)

        assert output.camera_image_data is not None
        self.assert_inverse_recovers_the_source_pixel(
            sample.camera_image_data, output.camera_image_data
        )

    def test_inverse_recovers_the_source_pixel_after_a_flip_and_rotation(self) -> None:
        """Test that a sampled resize, crop, flip, and rotation is undone by the inverse."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[0.8, 1.2],
            bottom_crop_ratio_range=[0.0, 0.2],
            training=True,
            random_horizontal_flip=True,
            rotation_range=[-5.0, 5.0],
        )(sample)

        assert output.camera_image_data is not None
        self.assert_inverse_recovers_the_source_pixel(
            sample.camera_image_data, output.camera_image_data
        )

    def test_inverse_recovers_the_source_pixel_after_a_chained_pipeline(self) -> None:
        """Test that the inverse undoes a whole chain of image-space transforms at once."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        output = ResizeMultiviewImages(target_size=[self.image_height, self.image_width])(
            PadMultiViewImage(size=[80, 128])(
                CropAndScale(probability=1.0, crop_ratio=0.7)(
                    ResizeMultiviewImages(
                        target_size=[self.image_height * 2, self.image_width * 2]
                    )(sample)
                )
            )
        )

        assert output.camera_image_data is not None
        self.assert_inverse_recovers_the_source_pixel(
            sample.camera_image_data, output.camera_image_data
        )

    def test_identity_before_any_transform(self) -> None:
        """Test that a freshly built sample carries the identity for every camera."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        self.assertTrue(
            torch.equal(
                sample.camera_image_data.image_augmentation_matrices,
                torch.eye(4, dtype=torch.float32).repeat(self.num_cameras, 1, 1),
            )
        )

    def test_holds_the_affine_of_a_single_resize(self) -> None:
        """Test that a half resize is stored as the matching scaling."""
        sample = self.build_multi_task_gt_sample()

        output = ResizeMultiviewImages(target_size=[self.image_height // 2, self.image_width // 2])(
            sample
        )

        assert output.camera_image_data is not None
        expected = torch.tensor(
            [
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.assertTrue(
            torch.allclose(
                output.camera_image_data.image_augmentation_matrices,
                expected.repeat(self.num_cameras, 1, 1),
                atol=1e-5,
            )
        )

    def test_stores_the_pixel_translation_in_the_homogeneous_layout(self) -> None:
        """Test that a crop lands its offset in the last column and leaves the depth axis alone."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.2, 0.2],
            training=True,
            random_horizontal_flip=False,
        )(sample)

        assert output.camera_image_data is not None
        matrices = output.camera_image_data.image_augmentation_matrices
        pixel_affines = output.camera_image_data.image_augmentation_pixel_affines()
        # The 2D part of the affine sits in the top-left block and the last column.
        self.assertTrue(torch.allclose(matrices[:, :2, :2], pixel_affines[:, :2, :2]))
        self.assertTrue(torch.allclose(matrices[:, :2, 3], pixel_affines[:, :2, 2]))
        self.assertTrue(torch.any(matrices[:, :2, 3] != 0.0))
        # The depth axis and the homogeneous row are the identity, so slicing ``[:3, 3]``
        # yields a zero depth offset and ``[:3, :3]`` a rotation padded with a unit depth.
        self.assertTrue(
            torch.equal(
                matrices[:, 2], torch.tensor([0.0, 0.0, 1.0, 0.0]).repeat(self.num_cameras, 1)
            )
        )
        self.assertTrue(
            torch.equal(
                matrices[:, 3], torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(self.num_cameras, 1)
            )
        )
        self.assertTrue(torch.equal(matrices[:, :2, 2], torch.zeros(self.num_cameras, 2)))
        # Lifting the 3x3 affines back reproduces the stored matrices.
        self.assertTrue(
            torch.allclose(
                BaseImages.homogeneous_image_augmentation_matrices(pixel_affines), matrices
            )
        )

    def test_composes_across_chained_transforms(self) -> None:
        """Test that chained transforms accumulate into a single affine."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()

        resized = ResizeMultiviewImages(target_size=[self.image_height, self.image_width * 2])(
            sample
        )
        assert resized.camera_image_data is not None
        cropped = CropAndScale(probability=1.0, crop_ratio=0.8)(resized)

        assert cropped.camera_image_data is not None
        # The affine of the second transform alone, recovered from the intrinsics it composed.
        second_transform = cropped.camera_image_data.augmented_camera_intrinsics @ torch.linalg.inv(
            resized.camera_image_data.augmented_camera_intrinsics
        )
        self.assertTrue(
            torch.allclose(
                cropped.camera_image_data.image_augmentation_pixel_affines(),
                second_transform @ resized.camera_image_data.image_augmentation_pixel_affines(),
                atol=1e-4,
            )
        )
        self.assert_augmentation_matrices_match_intrinsics(cropped.camera_image_data)

    def test_maps_a_source_pixel_onto_the_augmented_pixel(self) -> None:
        """Test that the stored affine moves a pixel the way the augmentation moved it."""
        np.random.seed(0)
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None
        # (4, ), a point five metres in front of the lidar.
        point = torch.tensor([1.0, 0.5, 5.0, 1.0], dtype=torch.float32)
        source_projection = sample.camera_image_data.lidar2images[0] @ point
        source_pixel = source_projection[:3] / source_projection[2]

        output = ResizeCropFlipRotImage(
            target_size=[self.image_height, self.image_width],
            resize_range=[0.8, 1.2],
            bottom_crop_ratio_range=[0.0, 0.2],
            training=True,
            random_horizontal_flip=True,
        )(sample)

        assert output.camera_image_data is not None
        camera_image_data = output.camera_image_data
        augmented_projection = camera_image_data.lidar2images[0] @ point
        augmented_pixel = augmented_projection[:2] / augmented_projection[2]
        mapped_pixel = camera_image_data.image_augmentation_pixel_affines()[0] @ source_pixel
        self.assertTrue(
            torch.allclose(mapped_pixel[:2] / mapped_pixel[2], augmented_pixel, atol=1e-4)
        )

    def test_lidar_space_augmentation_leaves_the_matrices_untouched(self) -> None:
        """Test that moving the scene rather than the pixels keeps the affine unchanged."""
        sample = self.build_multi_task_gt_sample()
        assert sample.camera_image_data is not None

        camera_image_data = sample.camera_image_data.update_lidar_transformation_matrices(
            torch.eye(4, dtype=torch.float32)
        )

        self.assertTrue(
            torch.equal(
                camera_image_data.image_augmentation_matrices,
                torch.eye(4, dtype=torch.float32).repeat(self.num_cameras, 1, 1),
            )
        )


class TestImageSpaceBoxes2D(PinholeCameraTestCase):
    """The 2D boxes a sample carries follow the affine of its pixels."""

    def _sample_with_boxes(self) -> ModelGTSample:
        """Build a sample of two forward cameras with 3D boxes inside both images.

        Returns:
            The sample, with its 3D boxes and without 2D boxes.
        """
        images = self.build_pinhole_images(
            (self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_FORWARD), PINHOLE_WIDTH, PINHOLE_HEIGHT
        )
        boxes = self.build_boxes(
            [
                [10.0, 2.0, 0.0, 2.0, 1.5, 1.5, 0.0],
                [12.0, -3.0, 0.5, 2.0, 2.0, 1.0, 0.3],
                [20.0, 1.0, -0.5, 4.0, 2.0, 1.5, 0.0],
            ],
            [0, 1, 2],
        )
        return self.build_sample(images)._replace(detection3d_gt_bboxes_3d=boxes)

    def test_boxes_follow_as_a_projection_after_the_transform(self) -> None:
        """Test that a transform moves the 2D boxes where a projection after it puts them.

        Input: three 3D boxes inside two 160 x 96 pinhole images, projected to 2D boxes either
        before an image-space transform or after it, with the same seed: a resize to half the
        size, a crop and scale, and a resize, crop at a non-zero left and bottom and horizontal
        flip to 64 x 128 drawn per camera.
        Expected: the boxes moved by the transform equal the boxes projected through the
        augmented intrinsics, every Box2DFieldIndex column and label, since the transforms are
        axis-aligned and the boxes lie inside the images.
        Check: the boxes and labels of every camera, to 1e-3 pixel.
        """
        transforms: tuple[tuple[str, BaseTransform], ...] = (
            (
                "resize",
                ResizeMultiviewImages(target_size=[PINHOLE_HEIGHT // 2, PINHOLE_WIDTH // 2]),
            ),
            ("crop and scale", CropAndScale(probability=1.0, crop_ratio=0.8)),
            (
                "resize, crop and flip",
                ResizeCropFlipRotImage(
                    target_size=[64, 128],
                    resize_range=(0.9, 1.2),
                    bottom_crop_ratio_range=(0.0, 0.1),
                    training=True,
                    random_horizontal_flip=True,
                ),
            ),
        )
        project = LoadAnnotations2DFromBoxes3D()
        for name, transform in transforms:
            with self.subTest(transform=name):
                sample = self._sample_with_boxes()
                np.random.seed(0)
                moved = transform(project(sample)).detection2d_gt_sample
                np.random.seed(0)
                projected = project(transform(sample)).detection2d_gt_sample

                for camera in range(2):
                    torch.testing.assert_close(
                        moved.gt_bboxes_2d[camera],
                        projected.gt_bboxes_2d[camera],
                        rtol=0,
                        atol=1e-3,
                    )
                    self.assertEqual(
                        moved.gt_labels_2d[camera].tolist(),
                        projected.gt_labels_2d[camera].tolist(),
                    )

    def test_boxes_leaving_the_image_are_clipped_or_dropped(self) -> None:
        """Test that a box is clipped to the transformed image, or dropped once outside it.

        Input: one camera with three boxes and their centers, moved 50 pixels left and 15
        pixels up into a 100 x 80 image: one box lands fully left of the image, one across its
        left and top edges, one inside it.
        Expected: the first is dropped; the second is clipped at x = 0 and y = 0 and its
        center, now left of the image, is clamped to x = 0; the third moves by 50 and 15
        pixels; the labels follow their boxes.
        Check: the moved boxes and labels.
        """
        boxes = torch.tensor(
            [
                [10.0, 10.0, 30.0, 30.0, 20.0, 20.0],
                [40.0, 10.0, 70.0, 30.0, 45.0, 20.0],
                [80.0, 20.0, 120.0, 60.0, 100.0, 40.0],
            ]
        )
        sample = Detection2DGTSample(
            gt_bboxes_2d=[boxes], gt_labels_2d=[torch.tensor([0, 1, 2], dtype=torch.int32)]
        )
        shift = ImageSpaceTransform.image_scale_and_translation_matrix(1.0, 1.0, -50.0, -15.0)

        moved = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            sample, shift.unsqueeze(0), 80, 100
        )

        torch.testing.assert_close(
            moved.gt_bboxes_2d[0],
            torch.tensor([[0.0, 0.0, 20.0, 15.0, 0.0, 5.0], [30.0, 5.0, 70.0, 45.0, 50.0, 25.0]]),
        )
        self.assertEqual(moved.gt_labels_2d[0].tolist(), [1, 2])

    def test_boxes_are_clipped_to_the_size_of_the_new_image(self) -> None:
        """Test that the boxes are clipped to the size of the transformed image.

        Input: a sample whose box touches the bottom right corner of its 160 x 96 images,
        resized to 320 x 192.
        Expected: the box doubles to the bottom right corner of the larger image, unclipped
        by the size of the input image.
        Check: the moved box.
        """
        corner_box = torch.tensor([[150.0, 90.0, 160.0, 96.0, 155.0, 93.0]])
        corner_sample = self.build_sample(
            self.build_pinhole_images((self.LIDAR2CAM_FORWARD,), PINHOLE_WIDTH, PINHOLE_HEIGHT)
        )._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[corner_box], gt_labels_2d=[torch.tensor([0], dtype=torch.int32)]
            )
        )

        resized = ResizeMultiviewImages(target_size=[2 * PINHOLE_HEIGHT, 2 * PINHOLE_WIDTH])(
            corner_sample
        )

        torch.testing.assert_close(resized.detection2d_gt_sample.gt_bboxes_2d[0], corner_box * 2)

    def test_a_rotation_gives_the_box_enclosing_the_rotated_corners(self) -> None:
        """Test that a rotated box becomes the box enclosing its four rotated corners.

        Input: a box of a 160 x 96 image rotated by 30 degrees about the image center, the
        affine of ResizeCropFlipRotImage.
        Expected: the extent of the four rotated corners, and the rotated center.
        Check: the moved box against the corners rotated by hand.
        """
        x_min, y_min, x_max, y_max = 60.0, 30.0, 100.0, 60.0
        sample = Detection2DGTSample(
            gt_bboxes_2d=[torch.tensor([[x_min, y_min, x_max, y_max, 80.0, 45.0]])],
            gt_labels_2d=[torch.tensor([0], dtype=torch.int32)],
        )
        rotation = ImageSpaceTransform.image_rotation_matrix(30.0, PINHOLE_HEIGHT, PINHOLE_WIDTH)

        moved = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            sample, rotation.unsqueeze(0), PINHOLE_HEIGHT, PINHOLE_WIDTH
        )

        corners = torch.tensor(
            [[x_min, y_min, 1.0], [x_max, y_min, 1.0], [x_min, y_max, 1.0], [x_max, y_max, 1.0]]
        )
        rotated = corners @ rotation.T
        center = rotation @ torch.tensor([80.0, 45.0, 1.0])
        expected = {
            Box2DFieldIndex.X_MIN: rotated[:, 0].min(),
            Box2DFieldIndex.Y_MIN: rotated[:, 1].min(),
            Box2DFieldIndex.X_MAX: rotated[:, 0].max(),
            Box2DFieldIndex.Y_MAX: rotated[:, 1].max(),
            Box2DFieldIndex.CENTER_X: center[0],
            Box2DFieldIndex.CENTER_Y: center[1],
        }
        for field, value in expected.items():
            with self.subTest(field=field.name):
                torch.testing.assert_close(moved.gt_bboxes_2d[0][0, field], value)

    def test_a_box_the_crop_removes_is_not_rotated_back_into_the_image(self) -> None:
        """Test that a box the crop removes stays dropped when the rotation turns its place back.

        Input: a 140 x 100 image cropped 20 pixels from the left to 100 x 100, then rotated by
        10 degrees, with a box left of the crop and one inside it.
        Expected: the box left of the crop is dropped with its label, although its moved corners
        land in the zero-filled corner the rotation brings in; the box inside the crop becomes
        the box enclosing its rotated corners.
        Check: the boxes and labels.
        """
        images = self.build_pinhole_images((self.LIDAR2CAM_FORWARD,), 140, 100)
        boxes = torch.tensor(
            [[10.0, 75.0, 18.0, 85.0, 14.0, 80.0], [60.0, 40.0, 80.0, 60.0, 70.0, 50.0]]
        )
        sample = self.build_sample(images)._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[boxes], gt_labels_2d=[torch.tensor([1, 2], dtype=torch.int32)]
            )
        )
        transform = ResizeCropFlipRotImage(
            target_size=[100, 100],
            resize_range=[1.0, 1.0],
            bottom_crop_ratio_range=[0.0, 0.0],
            training=True,
        )
        parameters = ImageAugmentationParameters(
            resized_height=100,
            resized_width=140,
            crop_top=0,
            crop_left=20,
            horizontal_flip=False,
            rotation=10.0,
        )

        with mock.patch.object(transform, "sample_augmentation", return_value=parameters):
            augmented = transform(sample).detection2d_gt_sample

        inside_box = Detection2DGTSample(
            gt_bboxes_2d=[boxes[1:]], gt_labels_2d=[torch.tensor([2], dtype=torch.int32)]
        )
        shift_and_rotation = ImageSpaceTransform.image_rotation_matrix(
            10.0, 100, 100
        ) @ ImageSpaceTransform.image_scale_and_translation_matrix(1.0, 1.0, -20.0, 0.0)
        expected = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            inside_box, shift_and_rotation.unsqueeze(0), 100, 100
        )
        torch.testing.assert_close(augmented.gt_bboxes_2d[0], expected.gt_bboxes_2d[0])
        self.assertEqual(augmented.gt_labels_2d[0].tolist(), [2])

    def test_a_camera_without_boxes_keeps_its_place(self) -> None:
        """Test that a camera without 2D boxes keeps its place next to one with boxes.

        Input: two 160 x 96 cameras, the first without boxes and the second with one box and
        label, resized to half their size.
        Expected: the first camera keeps an empty (0, 6) box tensor and no label; the box of
        the second halves and keeps its label.
        Check: the boxes and labels of both cameras.
        """
        images = self.build_pinhole_images(
            (self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_FORWARD), PINHOLE_WIDTH, PINHOLE_HEIGHT
        )
        box = torch.tensor([[10.0, 10.0, 30.0, 30.0, 20.0, 20.0]])
        sample = self.build_sample(images)._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[torch.zeros(0, len(Box2DFieldIndex)), box],
                gt_labels_2d=[
                    torch.zeros(0, dtype=torch.int32),
                    torch.tensor([3], dtype=torch.int32),
                ],
            )
        )

        resized = ResizeMultiviewImages(target_size=[PINHOLE_HEIGHT // 2, PINHOLE_WIDTH // 2])(
            sample
        ).detection2d_gt_sample

        self.assertEqual(tuple(resized.gt_bboxes_2d[0].shape), (0, len(Box2DFieldIndex)))
        self.assertEqual(resized.gt_labels_2d[0].tolist(), [])
        torch.testing.assert_close(resized.gt_bboxes_2d[1], box / 2)
        self.assertEqual(resized.gt_labels_2d[1].tolist(), [3])

    def test_rejects_boxes_of_another_camera_count(self) -> None:
        """Test that 2D boxes of another number of cameras than the affines are refused.

        Input: the boxes of one camera and the affines of two.
        Expected: refused, instead of moving the boxes of a camera by another one's affine.
        Check: the ValueError.
        """
        sample = Detection2DGTSample(
            gt_bboxes_2d=[torch.zeros(0, 6)], gt_labels_2d=[torch.zeros(0, dtype=torch.int32)]
        )

        with self.assertRaises(ValueError):
            ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
                sample, torch.eye(3).repeat(2, 1, 1), 8, 8
            )


class TestZoomOutCropFlipResizeImage(PinholeCameraTestCase):
    """Unit tests for the ZoomOutCropFlipResizeImage transform."""

    @staticmethod
    def _boxes(extents: Float32[Tensor, "num_boxes 4"]) -> Float32[Tensor, "num_boxes 6"]:
        """Lay boxes out by Box2DFieldIndex, with their center at the middle of the extent.

        Args:
            extents: ``(x_min, y_min, x_max, y_max)`` of every box.

        Returns:
            The boxes, one row per box laid out by Box2DFieldIndex.
        """
        middles = 0.5 * (extents[:, :2] + extents[:, 2:])
        return torch.cat([extents, middles], dim=1)

    def _sample(
        self,
        images: Float32[Tensor, "num_cameras 3 height width"],
        gt_bboxes_2d: Sequence[Float32[Tensor, "num_boxes 6"]],
    ) -> ModelGTSample:
        """Build a sample of forward pinhole cameras holding the images and 2D boxes.

        Args:
            images: Images of every camera.
            gt_bboxes_2d: Boxes of every camera, labeled 0, 1, 2 and so on in their order.

        Returns:
            The sample.
        """
        camera_image_data = self.build_pinhole_images(
            [self.LIDAR2CAM_FORWARD] * images.shape[0], images.shape[-1], images.shape[-2]
        )
        camera_image_data = camera_image_data.model_copy(update={"images": images})
        detection2d_gt_sample = Detection2DGTSample(
            gt_bboxes_2d=gt_bboxes_2d,
            gt_labels_2d=[torch.arange(len(bboxes), dtype=torch.int32) for bboxes in gt_bboxes_2d],
        )
        return self.build_sample(camera_image_data)._replace(
            detection2d_gt_sample=detection2d_gt_sample
        )

    @staticmethod
    def _torchvision_pipeline(
        image: Float32[Tensor, "3 height width"],
        extents: Float32[Tensor, "num_boxes 4"],
        parameters: ZoomOutCropParameters,
    ) -> tuple[
        Float32[Tensor, "3 target_height target_width"],
        Float32[Tensor, "num_kept 4"],
        Int32[Tensor, " num_kept"],
    ]:
        """Run the official pipeline of RT-DETR with the given augmentation.

        The image and its boxes go through the ``pad``, ``crop``, ``horizontal_flip`` and
        ``resize`` of torchvision, with the boxes outside the crop zeroed as ``RandomIoUCrop``
        does and ``sanitize_bounding_boxes`` after the crop and after the resize.

        Args:
            image: Image before the augmentation.
            extents: ``(x_min, y_min, x_max, y_max)`` of every box of the image.
            parameters: Augmentation to apply.

        Returns:
            The augmented image, the kept boxes and the indices of the kept boxes.
        """
        height, width = image.shape[-2:]
        tv_image = tv_tensors.Image(image)
        boxes = tv_tensors.BoundingBoxes(extents, format="XYXY", canvas_size=(height, width))
        indices = torch.arange(len(extents), dtype=torch.int32)
        padding = [
            parameters.image_left,
            parameters.image_top,
            parameters.canvas_width - parameters.image_left - width,
            parameters.canvas_height - parameters.image_top - height,
        ]
        tv_image, boxes = v2.functional.pad(tv_image, padding), v2.functional.pad(boxes, padding)
        # The rule of RandomIoUCrop: a box stays when its middle is strictly inside the crop.
        middle_x = 0.5 * (boxes[:, 0] + boxes[:, 2]).as_subclass(Tensor)
        middle_y = 0.5 * (boxes[:, 1] + boxes[:, 3]).as_subclass(Tensor)
        inside = (
            (parameters.crop_left < middle_x)
            & (middle_x < parameters.crop_left + parameters.crop_width)
            & (parameters.crop_top < middle_y)
            & (middle_y < parameters.crop_top + parameters.crop_height)
        )
        crop = (
            parameters.crop_top,
            parameters.crop_left,
            parameters.crop_height,
            parameters.crop_width,
        )
        tv_image, boxes = v2.functional.crop(tv_image, *crop), v2.functional.crop(boxes, *crop)
        boxes[~inside] = 0
        boxes, valid = v2.functional.sanitize_bounding_boxes(boxes)
        indices = indices[valid]
        if parameters.horizontal_flip:
            tv_image = v2.functional.horizontal_flip(tv_image)
            boxes = v2.functional.horizontal_flip(boxes)
        tv_image = v2.functional.resize(tv_image, list(ZOOM_OUT_TARGET_SIZE), antialias=True)
        boxes = v2.functional.resize(boxes, list(ZOOM_OUT_TARGET_SIZE), antialias=True)
        boxes, valid = v2.functional.sanitize_bounding_boxes(boxes)
        return tv_image.as_subclass(Tensor), boxes.as_subclass(Tensor), indices[valid]

    def test_matches_the_torchvision_pipeline(self) -> None:
        """Test that the augmentation matches the official pipeline given the same draws.

        Input: a random 32 x 40 image with five boxes, augmented to 64 x 80 with fixed draws
        whose image edges land on whole output pixels. A crop inside the image without
        zoom-out, the same crop flipped, a zoom-out to 64 x 80 cropped across the edge of the
        image, the whole zoomed-out canvas flipped, and a zoom-out to 128 x 160 kept whole and
        downscaled, which the antialiasing of the resize decides.
        Each crop leaves one box, whose middle is outside, partly visible. Then
        BBoxes2DMinSizeFilter.
        Expected: the official pad, crop, flip and resize of torchvision, with the boxes
        outside the crop zeroed and sanitized. The same image, except within two pixels of
        the edge of the image on the canvas when the crop holds part of the padding. The same
        kept boxes and labels, and the same extents, flipped ones too, as the transform flips
        on pixel edges.
        Check: the image outside that band to 1e-5, the labels, the extents to 1e-4 pixel.
        """
        torch.manual_seed(0)
        image = torch.rand(3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH)
        extents = torch.tensor(
            [
                [8.0, 6.0, 20.0, 16.0],  # inside every crop
                [0.0, 2.0, 10.0, 10.0],  # middle left of the first crop, overlapping it
                [30.0, 20.0, 38.0, 30.0],
                [14.0, 12.0, 24.0, 22.0],
                [0.0, 0.0, 6.0, 5.0],  # middle above and left of the zoomed-out crop
            ]
        )
        crop_inside = ZoomOutCropParameters(
            ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH, 0, 0, 4, 6, 24, 30, False
        )
        cases = (
            ("crop inside the image", crop_inside),
            ("crop inside the image, flipped", crop_inside._replace(horizontal_flip=True)),
            (
                "zoom-out cropped across the image edge",
                ZoomOutCropParameters(64, 80, 16, 20, 20, 24, 32, 40, False),
            ),
            (
                "whole zoomed-out canvas, flipped",
                ZoomOutCropParameters(64, 80, 16, 20, 0, 0, 64, 80, True),
            ),
            (
                "whole canvas zoomed out 4 times, downscaled",
                ZoomOutCropParameters(128, 160, 40, 50, 0, 0, 128, 160, False),
            ),
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        min_size_filter = BBoxes2DMinSizeFilter()
        for name, parameters in cases:
            with self.subTest(case=name):
                keep = transform.middles_inside(
                    extents + torch.tensor([parameters.image_left, parameters.image_top] * 2),
                    (
                        parameters.crop_top,
                        parameters.crop_left,
                        parameters.crop_height,
                        parameters.crop_width,
                    ),
                )
                sample = self._sample(image.unsqueeze(0), [self._boxes(extents)])
                with mock.patch.object(
                    transform, "sample_augmentation", return_value=(parameters, keep)
                ):
                    augmented = min_size_filter(transform(sample))
                expected_image, expected_extents, expected_labels = self._torchvision_pipeline(
                    image, extents, parameters
                )

                augmented_image = augmented.camera_image_data.images[0]
                band = self._image_edge_band(parameters)
                torch.testing.assert_close(
                    augmented_image[:, ~band], expected_image[:, ~band], rtol=0, atol=1e-5
                )
                detection2d = augmented.detection2d_gt_sample
                self.assertEqual(detection2d.gt_labels_2d[0].tolist(), expected_labels.tolist())
                extents_out = detection2d.gt_bboxes_2d[0][:, EXTENT_COLUMNS]
                torch.testing.assert_close(extents_out, expected_extents, rtol=0, atol=1e-4)

    @staticmethod
    def _image_edge_band(parameters: ZoomOutCropParameters) -> Bool[Tensor, "64 80"]:
        """Mark the output pixels within two pixels of the edge of the image on the canvas.

        Only a crop holding padding has such an edge. Elsewhere the mask is empty.

        Args:
            parameters: Augmentation the output was made with.

        Returns:
            The mask of the output pixels next to that edge, flipped with the output.
        """
        band = torch.zeros(ZOOM_OUT_TARGET_SIZE, dtype=torch.bool)
        scale_y = ZOOM_OUT_TARGET_SIZE[0] / parameters.crop_height
        scale_x = ZOOM_OUT_TARGET_SIZE[1] / parameters.crop_width
        rows = [
            (parameters.image_top - parameters.crop_top) * scale_y,
            (parameters.image_top + ZOOM_OUT_HEIGHT - parameters.crop_top) * scale_y,
        ]
        columns = [
            (parameters.image_left - parameters.crop_left) * scale_x,
            (parameters.image_left + ZOOM_OUT_WIDTH - parameters.crop_left) * scale_x,
        ]
        for row in rows:
            if 0 < row < ZOOM_OUT_TARGET_SIZE[0]:
                band[max(0, int(row) - 2) : int(row) + 2, :] = True
        for column in columns:
            if 0 < column < ZOOM_OUT_TARGET_SIZE[1]:
                band[:, max(0, int(column) - 2) : int(column) + 2] = True
        return band.flip(-1) if parameters.horizontal_flip else band

    def test_sampled_crops_meet_the_constraints(self) -> None:
        """Test that a sampled crop box meets the scale, aspect ratio and IoU constraints.

        Input: 300 draws with the options a minimum IoU of 0.5 and no crop, on a 32 x 40 image
        with three boxes, without zoom-out, so a crop box can reach that IoU.
        Expected: every crop box lies on the image, its sides take 0.3 to 1 of the image sides
        with an aspect ratio in [0.5, 2], and one box whose middle it holds overlaps it by an
        IoU of at least 0.5. The kept boxes are those whose middle it holds.
        Check: those bounds for every draw that crops, and that over 100 draws crop.
        """
        extents = torch.tensor(
            [[8.0, 6.0, 20.0, 16.0], [2.0, 2.0, 12.0, 10.0], [24.0, 8.0, 38.0, 30.0]]
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.0,
            crop_probability=1.0,
            horizontal_flip_probability=0.5,
            crop_min_iou_options=(0.5, 1.0),
        )
        random_state = np.random.RandomState(0)
        num_cropped = 0
        for _ in range(300):
            parameters, keep = transform.sample_augmentation(
                ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH, self._boxes(extents), random_state
            )
            if parameters.crop_width == parameters.canvas_width:
                continue
            num_cropped += 1
            crop_box = (
                parameters.crop_top,
                parameters.crop_left,
                parameters.crop_height,
                parameters.crop_width,
            )
            self.assertGreaterEqual(parameters.crop_top, 0)
            self.assertGreaterEqual(parameters.crop_left, 0)
            self.assertLessEqual(
                parameters.crop_top + parameters.crop_height, parameters.canvas_height
            )
            self.assertLessEqual(
                parameters.crop_left + parameters.crop_width, parameters.canvas_width
            )
            self.assertGreaterEqual(parameters.crop_width, int(0.3 * parameters.canvas_width))
            self.assertGreaterEqual(parameters.crop_height, int(0.3 * parameters.canvas_height))
            self.assertTrue(0.5 <= parameters.crop_width / parameters.crop_height <= 2.0)
            canvas_extents = extents + torch.tensor(
                [parameters.image_left, parameters.image_top] * 2, dtype=torch.float32
            )
            self.assertEqual(
                keep.tolist(), transform.middles_inside(canvas_extents, crop_box).tolist()
            )
            crop_extent = torch.tensor(
                [
                    [
                        parameters.crop_left,
                        parameters.crop_top,
                        parameters.crop_left + parameters.crop_width,
                        parameters.crop_top + parameters.crop_height,
                    ]
                ],
                dtype=torch.float32,
            )
            ious = BaseBBoxes2D(canvas_extents[keep]).iou(BaseBBoxes2D(crop_extent))
            self.assertGreaterEqual(float(ious.max()), 0.5)
        self.assertGreater(num_cropped, 100)

    def test_rejects_settings_the_sampling_cannot_honor(self) -> None:
        """Test that settings the sampling cannot honor are refused when built.

        Input: a zoom-out side range starting below 1 and a decreasing one, a crop scale range
        starting at 0, a decreasing one and one past 1, an aspect ratio range starting at 0,
        minimum IoU options without a value of 1 or more, and the bounds every range may
        reach: a side range, a scale range and an aspect ratio range of (1, 1).
        Expected: each setting outside its bounds refused, instead of a silent zoom-in, a
        reversed range, an empty crop or a sampling that draws forever on a sample no crop
        box fits. The bounds accepted.
        Check: the ValueError of each refused setting, a transform for the bounds.
        """
        cases = (
            ("side range below 1", (0.5, 4.0), (0.3, 1.0), (0.5, 2.0), (0.0, 1.0)),
            ("decreasing side range", (3.0, 2.0), (0.3, 1.0), (0.5, 2.0), (0.0, 1.0)),
            ("scale range from 0", (1.0, 4.0), (0.0, 1.0), (0.5, 2.0), (0.0, 1.0)),
            ("decreasing scale range", (1.0, 4.0), (0.8, 0.4), (0.5, 2.0), (0.0, 1.0)),
            ("scale range past 1", (1.0, 4.0), (0.3, 1.5), (0.5, 2.0), (0.0, 1.0)),
            ("aspect ratio range from 0", (1.0, 4.0), (0.3, 1.0), (0.0, 2.0), (0.0, 1.0)),
            ("no option of no crop", (1.0, 4.0), (0.3, 1.0), (0.5, 2.0), (0.0, 0.5, 0.9)),
        )
        for name, side_range, scale_range, aspect_ratio_range, options in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                ZoomOutCropFlipResizeImage(
                    target_size=ZOOM_OUT_TARGET_SIZE,
                    zoom_out_probability=0.5,
                    crop_probability=0.8,
                    horizontal_flip_probability=0.5,
                    zoom_out_side_range=side_range,
                    crop_scale_range=scale_range,
                    crop_aspect_ratio_range=aspect_ratio_range,
                    crop_min_iou_options=options,
                )
        with self.subTest(case="bounds"):
            ZoomOutCropFlipResizeImage(
                target_size=ZOOM_OUT_TARGET_SIZE,
                zoom_out_probability=0.5,
                crop_probability=0.8,
                horizontal_flip_probability=0.5,
                zoom_out_side_range=(1.0, 1.0),
                crop_scale_range=(1.0, 1.0),
                crop_aspect_ratio_range=(1.0, 1.0),
                crop_min_iou_options=(1.0,),
            )

    def test_no_crop_without_boxes_or_when_picked(self) -> None:
        """Test that the crop leaves the canvas whole without boxes or on the no-crop option.

        Input: 50 draws with the crop always tried, on a camera without boxes with the
        default options, and on a camera with one box whose only option is 1.
        Expected: the crop box is the whole canvas every time, and the sampling returns.
        Check: the crop box against the canvas size of every draw.
        """
        cases = (
            ("without boxes", (0.0, 0.5, 1.0), torch.zeros((0, 6))),
            ("no-crop option", (1.0,), self._boxes(torch.tensor([[8.0, 6.0, 20.0, 16.0]]))),
        )
        for name, options, bboxes in cases:
            with self.subTest(case=name):
                transform = ZoomOutCropFlipResizeImage(
                    target_size=ZOOM_OUT_TARGET_SIZE,
                    zoom_out_probability=0.5,
                    crop_probability=1.0,
                    horizontal_flip_probability=0.5,
                    crop_min_iou_options=options,
                )
                random_state = np.random.RandomState(0)
                for _ in range(50):
                    parameters, keep = transform.sample_augmentation(
                        ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH, bboxes, random_state
                    )
                    self.assertEqual(
                        (
                            parameters.crop_top,
                            parameters.crop_left,
                            parameters.crop_height,
                            parameters.crop_width,
                        ),
                        (0, 0, parameters.canvas_height, parameters.canvas_width),
                    )
                    self.assertTrue(bool(keep.all()))

    def test_rounded_paste_moves_the_boxes_with_the_pixels(self) -> None:
        """Test that the boxes follow the pasted pixels when the image edges fall between pixels.

        Input: a zoom-out of a 32 x 40 image to 64 x 80, cropped by a 48 x 56 box holding the
        whole image and part of the padding, stretched to 64 x 80, so the edges of the image
        land at rows 6.67 and 49.33 and columns 8.57 and 65.71 of the output. An image of
        ones and a random image, with the box of the whole image and two others.
        Expected: the box of the whole image lands exactly on the pasted ones, rows 7 to 49
        and columns 9 to 66. Every kept box and label matches the official pipeline, the
        extents within half an output pixel, the shift of rounding the image edges.
        Check: the box against the ones, the labels, the extents to 0.5 pixel.
        """
        parameters = ZoomOutCropParameters(64, 80, 16, 20, 11, 14, 48, 56, False)
        extents = torch.tensor(
            [[0.0, 0.0, 40.0, 32.0], [8.0, 6.0, 20.0, 16.0], [14.0, 12.0, 24.0, 22.0]]
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        keep = torch.ones(len(extents), dtype=torch.bool)
        torch.manual_seed(0)
        images = (
            ("ones", torch.ones(3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH)),
            ("random", torch.rand(3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH)),
        )
        for name, image in images:
            with self.subTest(image=name):
                sample = self._sample(image.unsqueeze(0), [self._boxes(extents)])
                with mock.patch.object(
                    transform, "sample_augmentation", return_value=(parameters, keep)
                ):
                    augmented = BBoxes2DMinSizeFilter()(transform(sample))

                detection2d = augmented.detection2d_gt_sample
                extents_out = detection2d.gt_bboxes_2d[0][:, EXTENT_COLUMNS]
                if name == "ones":
                    pasted = augmented.camera_image_data.images[0, 0] > 0.5
                    rows, columns = pasted.any(dim=1).nonzero(), pasted.any(dim=0).nonzero()
                    self.assertEqual((int(rows.min()), int(rows.max()) + 1), (7, 49))
                    self.assertEqual((int(columns.min()), int(columns.max()) + 1), (9, 66))
                    torch.testing.assert_close(
                        extents_out[0], torch.tensor([9.0, 7.0, 66.0, 49.0]), rtol=0, atol=1e-4
                    )
                _, expected_extents, expected_labels = self._torchvision_pipeline(
                    image, extents, parameters
                )
                self.assertEqual(detection2d.gt_labels_2d[0].tolist(), expected_labels.tolist())
                torch.testing.assert_close(extents_out, expected_extents, rtol=0, atol=0.5)

    @staticmethod
    def _torchvision_draw(
        extents: Float32[Tensor, "num_boxes 4"],
    ) -> tuple[ZoomOutCropParameters, Bool[Tensor, " num_boxes"]]:
        """Draw the augmentation of a 32 x 40 image as the official pipeline draws it.

        The ``make_params`` of torchvision's RandomZoomOut and RandomIoUCrop draw the zoom-out
        and the crop, behind the probability checks of torchvision (0.5 for the zoom-out and
        the flip) and of the RandomIoUCrop wrapper of RT-DETR (0.8).

        Args:
            extents: ``(x_min, y_min, x_max, y_max)`` of every box of the image.

        Returns:
            The drawn augmentation, and which boxes the crop keeps.
        """
        canvas_height, canvas_width, image_left, image_top = ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH, 0, 0
        if torch.rand(1) < 0.5:
            left, top, right, bottom = v2.RandomZoomOut(side_range=(1.0, 4.0)).make_params(
                [tv_tensors.Image(torch.zeros(3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH))]
            )["padding"]
            canvas_height, canvas_width = (
                top + ZOOM_OUT_HEIGHT + bottom,
                left + ZOOM_OUT_WIDTH + right,
            )
            image_left, image_top = left, top
        crop = {}
        if torch.rand(1) < 0.8:
            boxes = tv_tensors.BoundingBoxes(
                extents + torch.tensor([image_left, image_top] * 2, dtype=torch.float32),
                format="XYXY",
                canvas_size=(canvas_height, canvas_width),
            )
            crop = v2.RandomIoUCrop().make_params(
                [tv_tensors.Image(torch.zeros(3, canvas_height, canvas_width)), boxes]
            )
        horizontal_flip = bool(torch.rand(1) < 0.5)
        parameters = ZoomOutCropParameters(
            canvas_height,
            canvas_width,
            image_top,
            image_left,
            crop.get("top", 0),
            crop.get("left", 0),
            crop.get("height", canvas_height),
            crop.get("width", canvas_width),
            horizontal_flip,
        )
        keep = crop.get("is_within_crop_area", torch.ones(len(extents), dtype=torch.bool))
        return parameters, keep

    def test_sampling_matches_torchvision_on_the_same_draws(self) -> None:
        """Test that the transform samples the official augmentation from the same draws.

        Input: 300 sequences of uniform draws, multiples of 1/1024, each served to the
        transform as its random state and to torchvision's RandomZoomOut and RandomIoUCrop
        through torch, on a 32 x 40 image. Once with three boxes, once with a small box beside
        a large one, which a crop holding only the middle of the small box overlaps by more
        than the small one. The center fields of the boxes sit away from their middles, as
        projected centers do.
        Expected: the same zoom-out, crop box, flip and kept boxes, from the same number of
        draws. Some draws zoom out, crop and flip.
        Check: the parameters and kept boxes exactly, and the draw counts.
        """
        cases = (
            (
                "three boxes",
                torch.tensor(
                    [[8.0, 6.0, 20.0, 16.0], [2.0, 2.0, 12.0, 10.0], [24.0, 8.0, 38.0, 30.0]]
                ),
            ),
            (
                "small box beside a large one",
                torch.tensor([[2.0, 2.0, 6.0, 6.0], [10.0, 4.0, 40.0, 32.0]]),
            ),
        )
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        for name, extents in cases:
            bboxes = self._boxes(extents)
            # Centers at the top-left corners, so keeping boxes by their center fields shows.
            bboxes[:, [Box2DFieldIndex.CENTER_X, Box2DFieldIndex.CENTER_Y]] = extents[:, :2]
            generator = np.random.default_rng(0)
            num_zoomed_out = num_cropped = num_flipped = 0
            for index in range(300):
                values = (generator.integers(0, 1024, size=5000) / 1024).tolist()
                ours_draws, official_draws = ReplayedDraws(values), ReplayedDraws(values)
                parameters, keep = transform.sample_augmentation(
                    ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH, bboxes, ours_draws
                )
                with official_draws.serve_torch():
                    expected_parameters, expected_keep = self._torchvision_draw(extents)
                with self.subTest(case=name, draw=index):
                    self.assertEqual(parameters, expected_parameters)
                    self.assertEqual(keep.tolist(), expected_keep.tolist())
                    self.assertEqual(ours_draws.position, official_draws.position)
                num_zoomed_out += parameters.canvas_width > ZOOM_OUT_WIDTH
                num_cropped += parameters.crop_width < parameters.canvas_width
                num_flipped += parameters.horizontal_flip
            with self.subTest(case=name):
                self.assertGreater(min(num_zoomed_out, num_cropped, num_flipped), 50)

    def test_crop_without_the_image_moves_the_boxes_out_of_it(self) -> None:
        """Test that a crop box holding none of the image gives a zero image and no box.

        Input: a 32 x 40 image zoomed out to 128 x 160 at row 40 and column 50, and a crop box
        of rows 0 to 32 and columns 0 to 40, which holds only padding, with every box kept.
        Expected: a zero output image, and every box moved past the output and dropped, as
        the affine still maps the image where it lies on the canvas.
        Check: the image and the box count.
        """
        parameters = ZoomOutCropParameters(128, 160, 40, 50, 0, 0, 32, 40, False)
        extents = torch.tensor([[0.0, 0.0, 40.0, 32.0], [8.0, 6.0, 20.0, 16.0]])
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        sample = self._sample(
            torch.ones(1, 3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH), [self._boxes(extents)]
        )
        keep = torch.ones(len(extents), dtype=torch.bool)
        with mock.patch.object(transform, "sample_augmentation", return_value=(parameters, keep)):
            augmented = transform(sample)

        self.assertTrue(bool((augmented.camera_image_data.images == 0).all()))
        self.assertEqual(len(augmented.detection2d_gt_sample.gt_bboxes_2d[0]), 0)

    def test_cameras_draw_their_own_augmentation(self) -> None:
        """Test that every camera draws its own augmentation and keeps its own boxes.

        Input: two cameras with the same random image and boxes, and a third without boxes,
        augmented with the RT-DETR defaults under a fixed seed.
        Expected: the output images are 64 x 80. The first two cameras differ in their images
        and their augmented intrinsics, as each drew its own augmentation. The camera without
        boxes stays without boxes.
        Check: the image shapes and contents, the intrinsics and the box counts.
        """
        torch.manual_seed(0)
        image = torch.rand(3, ZOOM_OUT_HEIGHT, ZOOM_OUT_WIDTH)
        boxes = self._boxes(torch.tensor([[8.0, 6.0, 20.0, 16.0], [24.0, 8.0, 38.0, 30.0]]))
        sample = self._sample(
            image.expand(3, -1, -1, -1).clone(), [boxes, boxes.clone(), torch.zeros((0, 6))]
        )
        np.random.seed(1)
        transform = ZoomOutCropFlipResizeImage(
            target_size=ZOOM_OUT_TARGET_SIZE,
            zoom_out_probability=0.5,
            crop_probability=0.8,
            horizontal_flip_probability=0.5,
        )
        augmented = transform(sample)

        images = augmented.camera_image_data.images
        self.assertEqual(tuple(images.shape), (3, 3, *ZOOM_OUT_TARGET_SIZE))
        self.assertFalse(torch.equal(images[0], images[1]))
        intrinsics = augmented.camera_image_data.augmented_camera_intrinsics
        self.assertFalse(torch.equal(intrinsics[0], intrinsics[1]))
        self.assertEqual(len(augmented.detection2d_gt_sample.gt_bboxes_2d[2]), 0)


if __name__ == "__main__":
    unittest.main()
