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

"""Unit tests for the MaskSensorModalities transform."""

import unittest

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages, compose_lidar2images
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.transforms.camera_lidar.depth import LiDARDepthSparseTransform
from autoware_ml.transforms.camera_lidar.modality import MaskSensorModalities, PointMasking
from autoware_ml.types.geometry import PointFeatureName

CAMERA_NAMES = ("CAM_FRONT", "CAM_LEFT", "CAM_BACK")
HEIGHT = 8
WIDTH = 12
FOCAL_LENGTH = 10.0


def build_sample(
    with_points: bool = True, with_cameras: bool = True, with_labels: bool = False
) -> ModelGTSample:
    """Build a sample with three points in front of three cameras.

    The cameras share one pinhole model and sit at the LiDAR origin looking along +z, so
    every point, at a depth of 5 m, projects into every image. The images hold distinct
    non-zero values per camera.

    Args:
        with_points: Whether the sample carries the point cloud.
        with_cameras: Whether the sample carries the camera images.
        with_labels: Whether the sample carries one segmentation label per point.

    Returns:
        ModelGTSample holding the requested parts and no ground-truth boxes.
    """
    point_cloud_data = None
    if with_points:
        point_cloud_data = LiDARPoints(
            points=torch.tensor(
                [[0.0, 0.0, 5.0, 0.25], [1.0, 0.0, 5.0, 0.5], [0.0, 1.0, 5.0, 0.75]],
                dtype=torch.float32,
            ),
            point_feature_names=[
                PointFeatureName.X,
                PointFeatureName.Y,
                PointFeatureName.Z,
                PointFeatureName.INTENSITY,
            ],
            timestamp=0.0,
        )
    camera_image_data = None
    if with_cameras:
        num_cameras = len(CAMERA_NAMES)
        camera_intrinsics = torch.tensor(
            [[FOCAL_LENGTH, 0.0, WIDTH / 2], [0.0, FOCAL_LENGTH, HEIGHT / 2], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).repeat(num_cameras, 1, 1)
        lidar2cams = torch.eye(4, dtype=torch.float32).repeat(num_cameras, 1, 1)
        # Camera index + 1 in every pixel: 1.0, 2.0 and 3.0.
        images = torch.arange(1, num_cameras + 1, dtype=torch.float32).view(-1, 1, 1, 1)
        camera_image_data = BaseImages(
            images=images.expand(num_cameras, 3, HEIGHT, WIDTH).clone(),
            timestamps=torch.zeros(num_cameras, dtype=torch.float64),
            camera_intrinsics=camera_intrinsics,
            camera_names=list(CAMERA_NAMES),
            lidar2images=compose_lidar2images(camera_intrinsics, lidar2cams),
            lidar2cams=lidar2cams,
            distortion_models=["plumb_bob"] * num_cameras,
            distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
            augmented_camera_intrinsics=camera_intrinsics.clone(),
            image_augmentation_matrices=BaseImages.identity_image_augmentation_matrices(
                camera_intrinsics
            ),
        )
    segmentation3d_gt_sample = None
    if with_labels:
        segmentation3d_gt_sample = Segmentation3DGTSample(
            gt_semantic_mask=torch.tensor([3, 1, 2], dtype=torch.int64), ignore_index=255
        )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=point_cloud_data,
        camera_image_data=camera_image_data,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=segmentation3d_gt_sample,
    )


class TestMaskSensorModalities(unittest.TestCase):
    """Unit tests for the MaskSensorModalities transform."""

    def test_defaults_change_nothing(self) -> None:
        """Test that the transform with its default arguments leaves the sample as it is.

        Input: a sample with points, labels and three cameras, and a sample with nothing.
        Expected: the points, the labels and the images are unchanged, and the empty sample
        passes, since no part is required while nothing is masked.
        Check: the tensors against copies taken before the call, and no exception.
        """
        sample = build_sample(with_labels=True)
        points_before = sample.point_cloud_data.points.clone()
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities()(sample)
        MaskSensorModalities()(build_sample(with_points=False, with_cameras=False))

        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))
        self.assertEqual(output.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [3, 1, 2])

    def test_zero_keeps_the_points_and_zeroes_every_feature(self) -> None:
        """Test that zeroed points keep their number and their labels, with all-zero features.

        Input: a sample with three points of four features, their labels and three cameras.
        Expected: a (3, 4) point tensor of zeros, the three labels unchanged and the images
        untouched.
        Check: the point tensor, the labels and the images.
        """
        sample = build_sample(with_labels=True)
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities(point_masking="zero")(sample)

        self.assertTrue(torch.equal(output.point_cloud_data.points, torch.zeros((3, 4))))
        self.assertEqual(output.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [3, 1, 2])
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))

    def test_remove_leaves_an_empty_point_cloud(self) -> None:
        """Test that removed points leave an empty cloud with its feature layout and no labels.

        Input: a sample with three points of four features and their labels.
        Expected: a (0, 4) point tensor with the four feature names, and an empty label mask.
        Check: the shape, the feature names and the label mask.
        """
        sample = build_sample(with_cameras=False, with_labels=True)

        output = MaskSensorModalities(point_masking=PointMasking.REMOVE)(sample)

        self.assertEqual(tuple(output.point_cloud_data.points.shape), (0, 4))
        self.assertEqual(len(output.point_cloud_data.point_feature_names), 4)
        self.assertEqual(tuple(output.segmentation3d_gt_sample.gt_semantic_mask.shape), (0,))

    def test_masking_an_empty_point_cloud_keeps_it_empty(self) -> None:
        """Test that zeroing or removing the points of an empty cloud leaves it empty.

        Input: a sample whose point cloud of four features holds no point, as after a range
        filter on a sparse frame, with ``zero`` and with ``remove``.
        Expected: the cloud stays a (0, 4) tensor with its four feature names.
        Check: the shape and the feature names for each masking.
        """
        for point_masking in (PointMasking.ZERO, PointMasking.REMOVE):
            with self.subTest(point_masking=point_masking):
                sample = build_sample(with_cameras=False)
                sample.point_cloud_data.remove_points(torch.zeros(3, dtype=torch.bool))

                output = MaskSensorModalities(point_masking=point_masking)(sample)

                self.assertEqual(tuple(output.point_cloud_data.points.shape), (0, 4))
                self.assertEqual(len(output.point_cloud_data.point_feature_names), 4)

    def test_masked_points_zero_the_depth_maps(self) -> None:
        """Test that the LiDAR depth maps of the cameras are zeroed with the points.

        Input: a sample whose depth maps were built by ``LiDARDepthSparseTransform`` from
        three points at a depth of 5 m, so each of the three maps holds three pixels of 5.0.
        Expected: with the points zeroed or removed the depth maps are all zero, with the
        points kept they stay as built. The images are not touched in any case.
        Check: the number of non-zero depth pixels before, and the depth maps and images
        after each masking.
        """
        for point_masking in PointMasking:
            with self.subTest(point_masking=point_masking):
                sample = LiDARDepthSparseTransform()(build_sample())
                depth_before = sample.camera_image_data.depth_maps.clone()
                images_before = sample.camera_image_data.images.clone()
                self.assertEqual(int((depth_before == 5.0).sum()), 9)
                self.assertEqual(int((depth_before != 0.0).sum()), 9)

                output = MaskSensorModalities(point_masking=point_masking)(sample)

                depth_after = output.camera_image_data.depth_maps
                if point_masking is PointMasking.KEEP:
                    self.assertTrue(torch.equal(depth_after, depth_before))
                else:
                    self.assertEqual(depth_after.shape, depth_before.shape)
                    self.assertEqual(int((depth_after != 0.0).sum()), 0)
                self.assertTrue(torch.equal(output.camera_image_data.images, images_before))

    def test_named_cameras_turn_black_and_keep_their_calibration(self) -> None:
        """Test that only the named cameras are zeroed, in place in the camera order.

        Input: three cameras whose images hold 1.0, 2.0 and 3.0, with the first and the
        last one masked.
        Expected: the first and the last image are all zero, the middle one still holds
        2.0, the camera names and the calibration matrices are unchanged, the points are
        untouched, and the image tensor of the input sample is not modified.
        Check: each image, the names, ``lidar2cams``, ``lidar2images`` and the intrinsics,
        the points, and the images of the input sample.
        """
        sample = build_sample()
        before = sample.camera_image_data
        images_before = before.images.clone()
        lidar2cams_before = before.lidar2cams.clone()
        lidar2images_before = before.lidar2images.clone()
        intrinsics_before = before.camera_intrinsics.clone()
        points_before = sample.point_cloud_data.points.clone()

        output = MaskSensorModalities(masked_camera_names=["CAM_BACK", "CAM_FRONT"])(sample)

        after = output.camera_image_data
        self.assertEqual(int((after.images[0] != 0.0).sum()), 0)
        self.assertTrue(torch.equal(after.images[1], images_before[1]))
        self.assertEqual(int((after.images[2] != 0.0).sum()), 0)
        self.assertEqual(list(after.camera_names), list(CAMERA_NAMES))
        self.assertTrue(torch.equal(after.lidar2cams, lidar2cams_before))
        self.assertTrue(torch.equal(after.lidar2images, lidar2images_before))
        self.assertTrue(torch.equal(after.camera_intrinsics, intrinsics_before))
        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))
        self.assertTrue(torch.equal(before.images, images_before))

    def test_mask_all_cameras_turns_every_image_black(self) -> None:
        """Test that every image is zeroed without naming the cameras, and the LiDAR input stays.

        Input: three cameras with non-zero images and the depth maps that
        ``LiDARDepthSparseTransform`` built from the three points, with ``mask_all_cameras``.
        Expected: an image tensor of the same shape holding only zeros, while the depth maps
        and the points, the LiDAR input of a "LiDAR only" run, are unchanged.
        Check: the shape and the number of non-zero pixels, and the depth maps and points
        against copies taken before the call.
        """
        sample = LiDARDepthSparseTransform()(build_sample())
        depth_before = sample.camera_image_data.depth_maps.clone()
        points_before = sample.point_cloud_data.points.clone()

        output = MaskSensorModalities(mask_all_cameras=True)(sample)

        self.assertEqual(tuple(output.camera_image_data.images.shape), (3, 3, HEIGHT, WIDTH))
        self.assertEqual(int((output.camera_image_data.images != 0.0).sum()), 0)
        self.assertTrue(torch.equal(output.camera_image_data.depth_maps, depth_before))
        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))

    def test_both_sensors_can_be_masked_at_once(self) -> None:
        """Test that the points and the cameras are masked by one transform.

        Input: a sample with depth maps, ``point_masking: zero`` and ``mask_all_cameras``.
        Expected: the points, the images and the depth maps are all zero.
        Check: the number of non-zero elements of the three tensors.
        """
        sample = LiDARDepthSparseTransform()(build_sample())

        output = MaskSensorModalities(point_masking="zero", mask_all_cameras=True)(sample)

        self.assertEqual(int((output.point_cloud_data.points != 0.0).sum()), 0)
        self.assertEqual(int((output.camera_image_data.images != 0.0).sum()), 0)
        self.assertEqual(int((output.camera_image_data.depth_maps != 0.0).sum()), 0)

    def test_unknown_camera_name_raises(self) -> None:
        """Test that a camera name the sample does not hold fails instead of masking nothing.

        Input: three cameras and the masked name ``CAM_RIGHT``.
        Expected: a ValueError naming the unknown camera and the cameras of the sample.
        Check: the exception and its message.
        """
        with self.assertRaisesRegex(ValueError, r"no camera\(s\) \['CAM_RIGHT'\]"):
            MaskSensorModalities(masked_camera_names=["CAM_FRONT", "CAM_RIGHT"])(build_sample())

    def test_invalid_arguments_raise(self) -> None:
        """Test that contradicting or unknown arguments fail when the transform is built.

        Input: ``mask_all_cameras`` together with camera names, a single camera name given
        as a string instead of a list, as a Hydra override without brackets gives it, and the
        point masking ``blank``, which is not a value of ``PointMasking``.
        Expected: a ValueError for each.
        Check: the exceptions.
        """
        with self.assertRaisesRegex(ValueError, "leave masked_camera_names empty"):
            MaskSensorModalities(masked_camera_names=["CAM_FRONT"], mask_all_cameras=True)
        with self.assertRaisesRegex(ValueError, "takes a list of names"):
            MaskSensorModalities(masked_camera_names="CAM_LEFT")
        with self.assertRaises(ValueError):
            MaskSensorModalities(point_masking="blank")

    def test_masked_part_is_required(self) -> None:
        """Test that masking a sensor the sample does not carry fails.

        Input: point masking on a sample without points, and camera masking on a sample
        without images.
        Expected: a KeyError naming the missing key for each. A transform that masks only
        the cameras accepts a sample without points, and the other way round.
        Check: the exceptions, and no exception for the two accepted cases.
        """
        without_points = build_sample(with_points=False)
        without_cameras = build_sample(with_cameras=False)

        for point_masking in (PointMasking.ZERO, PointMasking.REMOVE):
            with self.subTest(point_masking=point_masking):
                with self.assertRaisesRegex(KeyError, "point_cloud_data"):
                    MaskSensorModalities(point_masking=point_masking)(without_points)
        with self.assertRaisesRegex(KeyError, "camera_image_data"):
            MaskSensorModalities(mask_all_cameras=True)(without_cameras)
        with self.assertRaisesRegex(KeyError, "camera_image_data"):
            MaskSensorModalities(masked_camera_names=["CAM_FRONT"])(without_cameras)
        MaskSensorModalities(mask_all_cameras=True)(without_points)
        MaskSensorModalities(point_masking="zero")(without_cameras)

    def test_probability_zero_skips_the_masking(self) -> None:
        """Test that a transform that is never applied leaves the sample unmasked.

        Input: ``point_masking: zero`` and ``mask_all_cameras`` with a probability of 0.0.
        Expected: the points and the images are unchanged.
        Check: the tensors against copies taken before the call.
        """
        sample = build_sample()
        points_before = sample.point_cloud_data.points.clone()
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities(point_masking="zero", mask_all_cameras=True, probability=0.0)(
            sample
        )

        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))


if __name__ == "__main__":
    unittest.main()
