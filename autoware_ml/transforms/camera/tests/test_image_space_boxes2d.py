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

"""Unit tests for the 2D boxes that follow the image-space transforms."""

from __future__ import annotations

import numpy as np
import torch

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.transforms.camera.annotations2d import LoadAnnotations2DFromBoxes3D
from autoware_ml.transforms.camera.distortion import UndistortImage
from autoware_ml.transforms.camera.resize import (
    CropAndScale,
    ImageSpaceTransform,
    PadMultiViewImage,
    ResizeCropFlipRotImage,
    ResizeMultiviewImages,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase
from autoware_ml.transforms.camera_lidar.camera_lidar import Affine
from autoware_ml.types.geometry import Box2DFieldIndex

WIDTH, HEIGHT = 160, 96


class TestImageSpaceBoxes2D(PinholeCameraTestCase):
    """The 2D boxes a sample carries follow the affine of its pixels."""

    def _sample_with_boxes(self) -> ModelGTSample:
        """Build a sample of two forward cameras with 3D boxes inside both images.

        Returns:
            The sample, with its 3D boxes and without 2D boxes.
        """
        images = self.build_pinhole_images(
            (self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_FORWARD), WIDTH, HEIGHT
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
        size, a crop and scale, a padding to 192 x 128, and a resize, bottom crop and
        horizontal flip to 64 x 128 drawn per camera.
        Expected: the boxes moved by the transform equal the boxes projected through the
        augmented intrinsics, every Box2DFieldIndex column and label, since the transforms are
        axis-aligned and the boxes lie inside the images.
        Check: the boxes and labels of every camera, to 1e-3 pixel.
        """
        transforms: tuple[tuple[str, BaseTransform], ...] = (
            ("resize", ResizeMultiviewImages(target_size=[HEIGHT // 2, WIDTH // 2])),
            ("crop and scale", CropAndScale(probability=1.0, crop_ratio=0.8)),
            ("pad", PadMultiViewImage(size=[128, 192])),
            (
                "resize, crop and flip",
                ResizeCropFlipRotImage(
                    target_size=[64, 128],
                    resize_range=(0.6, 0.9),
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

        Input: one camera with three boxes and their centers, moved 50 pixels left into a
        100 x 80 image: one box lands fully left of the image, one across its left edge, one
        inside it.
        Expected: the first is dropped; the second is clipped at x = 0 and its center, now
        left of the image, is clamped to x = 0; the third moves by 50 pixels; the labels
        follow their boxes.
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
        shift = ImageSpaceTransform.image_scale_and_translation_matrix(1.0, 1.0, -50.0, 0.0)

        moved = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            sample, shift.unsqueeze(0), 80, 100
        )

        torch.testing.assert_close(
            moved.gt_bboxes_2d[0],
            torch.tensor(
                [[0.0, 10.0, 20.0, 30.0, 0.0, 20.0], [30.0, 20.0, 70.0, 60.0, 50.0, 40.0]]
            ),
        )
        self.assertEqual(moved.gt_labels_2d[0].tolist(), [1, 2])

    def test_boxes_are_clipped_at_the_right_and_bottom_edges_of_the_new_image(self) -> None:
        """Test that the boxes are clipped to the size of the transformed image.

        Input: a box and center moved 50 pixels right into a 100 x 80 image, crossing its
        right edge; and a sample whose box touches the bottom right corner of its 160 x 96
        images, resized to 320 x 192.
        Expected: the first box is clipped at x = 100 and its center clamped to x = 100; the
        second box doubles to the bottom right corner of the larger image, unclipped by the
        size of the input image.
        Check: the moved boxes.
        """
        sample = Detection2DGTSample(
            gt_bboxes_2d=[torch.tensor([[40.0, 10.0, 70.0, 30.0, 60.0, 20.0]])],
            gt_labels_2d=[torch.tensor([0], dtype=torch.int32)],
        )
        shift = ImageSpaceTransform.image_scale_and_translation_matrix(1.0, 1.0, 50.0, 0.0)
        corner_box = torch.tensor([[150.0, 90.0, 160.0, 96.0, 155.0, 93.0]])
        corner_sample = self.build_sample(
            self.build_pinhole_images((self.LIDAR2CAM_FORWARD,), WIDTH, HEIGHT)
        )._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[corner_box], gt_labels_2d=[torch.tensor([0], dtype=torch.int32)]
            )
        )

        moved = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            sample, shift.unsqueeze(0), 80, 100
        )
        resized = ResizeMultiviewImages(target_size=[2 * HEIGHT, 2 * WIDTH])(corner_sample)

        torch.testing.assert_close(
            moved.gt_bboxes_2d[0], torch.tensor([[90.0, 10.0, 100.0, 30.0, 100.0, 20.0]])
        )
        torch.testing.assert_close(resized.detection2d_gt_sample.gt_bboxes_2d[0], corner_box * 2)

    def test_affine_moves_the_boxes_to_the_extent_of_their_warped_corners(self) -> None:
        """Test that the random affine of the camera-lidar transforms moves the boxes too.

        Input: one 160 x 96 camera with two boxes, warped by Affine with seed 0, whose
        affines are drawn again from the same seed.
        Expected: every box becomes the extent of its four warped corners clipped to the
        image, and its center the warped center, both computed by hand.
        Check: the moved boxes, to 1e-4 pixel.
        """
        boxes = torch.tensor(
            [[30.0, 20.0, 70.0, 50.0, 50.0, 35.0], [90.0, 40.0, 130.0, 80.0, 110.0, 60.0]]
        )
        sample = self.build_sample(
            self.build_pinhole_images((self.LIDAR2CAM_FORWARD,), WIDTH, HEIGHT)
        )._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[boxes], gt_labels_2d=[torch.tensor([0, 1], dtype=torch.int32)]
            )
        )
        transform = Affine(probability=None, max_distortion=0.1)
        np.random.seed(0)
        moved = transform(sample).detection2d_gt_sample
        np.random.seed(0)
        affine = torch.from_numpy(transform.sample_affine_matrix(HEIGHT, WIDTH)).float()

        expected = []
        for x_min, y_min, x_max, y_max, center_x, center_y in boxes.tolist():
            corners = torch.tensor(
                [[x_min, y_min, 1.0], [x_max, y_min, 1.0], [x_min, y_max, 1.0], [x_max, y_max, 1.0]]
            )
            warped = corners @ affine.T
            center = affine @ torch.tensor([center_x, center_y, 1.0])
            expected.append(
                [
                    warped[:, 0].min().clamp(0, WIDTH),
                    warped[:, 1].min().clamp(0, HEIGHT),
                    warped[:, 0].max().clamp(0, WIDTH),
                    warped[:, 1].max().clamp(0, HEIGHT),
                    center[0].clamp(0, WIDTH),
                    center[1].clamp(0, HEIGHT),
                ]
            )
        torch.testing.assert_close(moved.gt_bboxes_2d[0], torch.tensor(expected), rtol=0, atol=1e-4)

    def test_undistortion_refuses_a_sample_that_already_has_2d_boxes(self) -> None:
        """Test that UndistortImage refuses 2D boxes loaded before it.

        Input: a camera with non-zero distortion coefficients and a sample that already
        carries 2D boxes.
        Expected: refused, as the undistortion does not move the boxes, which would stay in
        pixels of the distorted image.
        Check: the ValueError.
        """
        images = self.build_pinhole_images((self.LIDAR2CAM_FORWARD,), WIDTH, HEIGHT)
        distorted = images.model_copy(
            update={
                "distortion_models": ["plumb_bob"],
                "distortion_coefficients": [torch.tensor([0.1, -0.05, 0.0, 0.0, 0.0])],
            }
        )
        sample = self.build_sample(distorted)._replace(
            detection2d_gt_sample=Detection2DGTSample(
                gt_bboxes_2d=[torch.zeros(0, 6)], gt_labels_2d=[torch.zeros(0, dtype=torch.int32)]
            )
        )

        with self.assertRaises(ValueError):
            UndistortImage()(sample)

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
        rotation = ImageSpaceTransform.image_rotation_matrix(30.0, HEIGHT, WIDTH)

        moved = ImageSpaceTransform.apply_image_transform_to_bboxes_2d(
            sample, rotation.unsqueeze(0), HEIGHT, WIDTH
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

    def test_a_sample_without_2d_boxes_keeps_none(self) -> None:
        """Test that a sample without 2D boxes still has none after a transform.

        Input: the sample of two cameras with 3D boxes only, resized to half its size.
        Expected: the transform leaves its 2D ground truth at None.
        Check: the 2D ground truth of the transformed sample.
        """
        resized = ResizeMultiviewImages(target_size=[HEIGHT // 2, WIDTH // 2])(
            self._sample_with_boxes()
        )

        self.assertIsNone(resized.detection2d_gt_sample)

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
