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

from autoware_ml.transforms.camera_lidar.depth import LiDARDepthSparseTransform
from autoware_ml.transforms.camera_lidar.modality import LidarMasking, MaskSensorModalities
from autoware_ml.transforms.camera_lidar.tests.camera_lidar_fixtures import (
    CAMERA_NAMES,
    HEIGHT,
    POINT_LABELS,
    WIDTH,
    build_camera_lidar_sample,
)

# Lidar source of each of the three points of a merged cloud
SOURCES = ("LIDAR_LEFT", "LIDAR_RIGHT", "LIDAR_RIGHT")


def build_merged_sample(with_cameras: bool = True, with_labels: bool = True):
    """Build a sample whose three points come from two sources of a LIDAR_CONCAT cloud.

    Args:
        with_cameras: Whether the sample carries the camera images.
        with_labels: Whether the sample carries the segmentation labels.

    Returns:
        ModelGTSample with the point sources ``SOURCES``.
    """
    return build_camera_lidar_sample(
        with_cameras=with_cameras,
        with_labels=with_labels,
        channel_name="LIDAR_CONCAT",
        point_source_names=SOURCES,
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
        sample = build_camera_lidar_sample(with_labels=True)
        points_before = sample.point_cloud_data.points.clone()
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities()(sample)
        MaskSensorModalities()(build_camera_lidar_sample(with_points=False, with_cameras=False))

        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))
        self.assertEqual(output.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [3, 1, 2])

    def test_zero_keeps_the_points_and_zeroes_every_feature(self) -> None:
        """Test that zeroed points keep their number and their labels, with all-zero features.

        Input: a sample with three points of four features, their labels and three cameras,
        with every lidar masked by ``zero``.
        Expected: a (3, 4) point tensor of zeros, the three labels unchanged and the images
        untouched.
        Check: the point tensor, the labels and the images.
        """
        sample = build_camera_lidar_sample(with_labels=True)
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities(mask_all_lidars=True, lidar_masking="zero")(sample)

        self.assertTrue(torch.equal(output.point_cloud_data.points, torch.zeros((3, 4))))
        self.assertEqual(output.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [3, 1, 2])
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))

    def test_remove_leaves_an_empty_point_cloud(self) -> None:
        """Test that removed points leave an empty cloud with its feature layout and no labels.

        Input: a sample with three points of four features and their labels, with every lidar
        masked by ``remove``.
        Expected: a (0, 4) point tensor with the four feature names, and an empty label mask.
        Check: the shape, the feature names and the label mask.
        """
        sample = build_camera_lidar_sample(with_cameras=False, with_labels=True)

        output = MaskSensorModalities(mask_all_lidars=True, lidar_masking=LidarMasking.REMOVE)(
            sample
        )

        self.assertEqual(tuple(output.point_cloud_data.points.shape), (0, 4))
        self.assertEqual(len(output.point_cloud_data.point_feature_names), 4)
        self.assertEqual(tuple(output.segmentation3d_gt_sample.gt_semantic_mask.shape), (0,))

    def test_the_channel_name_masks_the_whole_cloud(self) -> None:
        """Test that the channel of the point cloud masks every point, with or without sources.

        Input: a LIDAR_TOP sample without point sources (nuScenes) masked by ``LIDAR_TOP``,
        and a merged sample whose points carry two sources masked by ``LIDAR_CONCAT``.
        Expected: every point is zeroed in both.
        Check: the number of non-zero point features.
        """
        cases = (
            (build_camera_lidar_sample(with_cameras=False), "LIDAR_TOP"),
            (build_merged_sample(with_cameras=False), "LIDAR_CONCAT"),
        )
        for sample, name in cases:
            with self.subTest(name=name):
                output = MaskSensorModalities(masked_lidar_names=[name])(sample)

                self.assertEqual(int((output.point_cloud_data.points != 0.0).sum()), 0)

    def test_a_source_name_masks_only_the_points_of_that_source(self) -> None:
        """Test that naming one source of a merged cloud masks its points and keeps the others.

        Input: three points, the first from LIDAR_LEFT and the other two from LIDAR_RIGHT,
        with their labels 3, 1 and 2, and LIDAR_LEFT masked by ``zero`` and by ``remove``.
        Expected: with ``zero`` the first point is all zero and the other two are unchanged,
        with every label kept; with ``remove`` the other two points remain with their labels
        1 and 2 and their source LIDAR_RIGHT.
        Check: the point tensor against a copy taken before the call, the labels and the
        sources of the remaining points.
        """
        sample = build_merged_sample(with_cameras=False)
        points_before = sample.point_cloud_data.points.clone()
        zeroed = MaskSensorModalities(masked_lidar_names=["LIDAR_LEFT"])(sample)
        expected = points_before.clone()
        expected[0] = 0.0
        self.assertTrue(torch.equal(zeroed.point_cloud_data.points, expected))
        self.assertEqual(
            zeroed.segmentation3d_gt_sample.gt_semantic_mask.tolist(), list(POINT_LABELS)
        )

        sample = build_merged_sample(with_cameras=False)
        removed = MaskSensorModalities(masked_lidar_names=["LIDAR_LEFT"], lidar_masking="remove")(
            sample
        )
        points = removed.point_cloud_data
        self.assertTrue(torch.equal(points.points, points_before[1:]))
        self.assertEqual(removed.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [1, 2])
        self.assertEqual(
            [points.source_names[index] for index in points.source_indices.tolist()],
            ["LIDAR_RIGHT", "LIDAR_RIGHT"],
        )

    def test_masking_an_empty_point_cloud_keeps_it_empty(self) -> None:
        """Test that zeroing or removing the points of an empty cloud leaves it empty.

        Input: a sample whose point cloud of four features holds no point, as after a range
        filter on a sparse frame, with every lidar masked by ``zero`` and by ``remove``, and a
        merged cloud with no point left masked by a source name.
        Expected: the cloud stays a (0, 4) tensor with its four feature names.
        Check: the shape and the feature names for each case.
        """
        for lidar_masking in LidarMasking:
            for arguments in ({"mask_all_lidars": True}, {"masked_lidar_names": ["LIDAR_LEFT"]}):
                with self.subTest(lidar_masking=lidar_masking, arguments=arguments):
                    sample = build_merged_sample(with_cameras=False, with_labels=False)
                    sample.point_cloud_data.remove_points(torch.zeros(3, dtype=torch.bool))

                    output = MaskSensorModalities(lidar_masking=lidar_masking, **arguments)(sample)

                    self.assertEqual(tuple(output.point_cloud_data.points.shape), (0, 4))
                    self.assertEqual(len(output.point_cloud_data.point_feature_names), 4)

    def test_masking_every_lidar_zeroes_the_depth_maps(self) -> None:
        """Test that the LiDAR depth maps of the cameras are zeroed when every lidar is masked.

        Input: a merged sample whose depth maps were built by ``LiDARDepthSparseTransform``
        from three points at a depth of 5 m, so each of the three maps holds three pixels of
        5.0, with every lidar masked by ``mask_all_lidars``, by the channel name and by naming
        both sources, each by ``zero`` and by ``remove``.
        Expected: the depth maps keep their shape and are all zero, and the images are not
        touched.
        Check: the number of non-zero depth pixels before and after, and the images.
        """
        every_lidar = (
            {"mask_all_lidars": True},
            {"masked_lidar_names": ["LIDAR_CONCAT"]},
            {"masked_lidar_names": ["LIDAR_RIGHT", "LIDAR_LEFT"]},
        )
        for lidar_masking in LidarMasking:
            for arguments in every_lidar:
                with self.subTest(lidar_masking=lidar_masking, arguments=arguments):
                    sample = LiDARDepthSparseTransform()(build_merged_sample())
                    depth_before = sample.camera_image_data.depth_maps.clone()
                    images_before = sample.camera_image_data.images.clone()
                    self.assertEqual(int((depth_before == 5.0).sum()), 9)
                    self.assertEqual(int((depth_before != 0.0).sum()), 9)

                    output = MaskSensorModalities(lidar_masking=lidar_masking, **arguments)(sample)

                    depth_after = output.camera_image_data.depth_maps
                    self.assertEqual(depth_after.shape, depth_before.shape)
                    self.assertEqual(int((depth_after != 0.0).sum()), 0)
                    self.assertTrue(torch.equal(output.camera_image_data.images, images_before))

    def test_masking_some_lidars_after_the_depth_maps_raises(self) -> None:
        """Test that one source cannot be masked once the depth maps hold every lidar.

        Input: a merged sample with depth maps built from both sources, and LIDAR_LEFT masked.
        Expected: a ValueError that says to run MaskSensorModalities before
        LiDARDepthSparseTransform.
        Check: the exception and its message.
        """
        sample = LiDARDepthSparseTransform()(build_merged_sample())

        with self.assertRaisesRegex(
            ValueError, "Run MaskSensorModalities before LiDARDepthSparseTransform"
        ):
            MaskSensorModalities(masked_lidar_names=["LIDAR_LEFT"])(sample)

    def test_masking_one_source_before_the_depth_maps_leaves_the_others_in_them(self) -> None:
        """Test that the depth maps built after removing one source hold the other's points.

        Input: a merged sample, LIDAR_LEFT removed, then ``LiDARDepthSparseTransform``.
        Expected: each of the three depth maps holds the two LIDAR_RIGHT points at 5 m.
        Check: the number of depth pixels of 5.0.
        """
        sample = MaskSensorModalities(masked_lidar_names=["LIDAR_LEFT"], lidar_masking="remove")(
            build_merged_sample()
        )

        output = LiDARDepthSparseTransform()(sample)

        self.assertEqual(int((output.camera_image_data.depth_maps == 5.0).sum()), 6)

    def test_unknown_lidar_name_raises(self) -> None:
        """Test that a lidar name the sample does not hold fails instead of masking nothing.

        Input: a merged sample masked by LIDAR_REAR, which is none of its sources, and a
        LIDAR_TOP sample without point sources masked by LIDAR_LEFT.
        Expected: a ValueError naming the unknown lidar and the sources of the sample, and a
        ValueError pointing at ``load_lidar_sources``.
        Check: the exceptions and their messages.
        """
        with self.assertRaisesRegex(ValueError, r"no lidar\(s\) \['LIDAR_REAR'\].*LIDAR_LEFT"):
            MaskSensorModalities(masked_lidar_names=["LIDAR_REAR"])(build_merged_sample())
        with self.assertRaisesRegex(ValueError, "load_lidar_sources"):
            MaskSensorModalities(masked_lidar_names=["LIDAR_LEFT"])(build_camera_lidar_sample())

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
        sample = build_camera_lidar_sample()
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
        sample = LiDARDepthSparseTransform()(build_camera_lidar_sample())
        depth_before = sample.camera_image_data.depth_maps.clone()
        points_before = sample.point_cloud_data.points.clone()

        output = MaskSensorModalities(mask_all_cameras=True)(sample)

        self.assertEqual(tuple(output.camera_image_data.images.shape), (3, 3, HEIGHT, WIDTH))
        self.assertEqual(int((output.camera_image_data.images != 0.0).sum()), 0)
        self.assertTrue(torch.equal(output.camera_image_data.depth_maps, depth_before))
        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))

    def test_both_sensors_can_be_masked_at_once(self) -> None:
        """Test that the points and the cameras are masked by one transform.

        Input: a sample with depth maps, ``mask_all_lidars`` and ``mask_all_cameras``.
        Expected: the points, the images and the depth maps are all zero.
        Check: the number of non-zero elements of the three tensors.
        """
        sample = LiDARDepthSparseTransform()(build_camera_lidar_sample())

        output = MaskSensorModalities(mask_all_lidars=True, mask_all_cameras=True)(sample)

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
            MaskSensorModalities(masked_camera_names=["CAM_FRONT", "CAM_RIGHT"])(
                build_camera_lidar_sample()
            )

    def test_invalid_arguments_raise(self) -> None:
        """Test that contradicting or unknown arguments fail when the transform is built.

        Input: ``mask_all_lidars`` together with lidar names, ``mask_all_cameras`` together
        with camera names, a single lidar or camera name given as a string instead of a list,
        as a Hydra override without brackets gives it, and the lidar masking ``keep``, which
        is not a value of ``LidarMasking``.
        Expected: a ValueError for each.
        Check: the exceptions.
        """
        with self.assertRaisesRegex(ValueError, "leave masked_lidar_names empty"):
            MaskSensorModalities(masked_lidar_names=["LIDAR_TOP"], mask_all_lidars=True)
        with self.assertRaisesRegex(ValueError, "leave masked_camera_names empty"):
            MaskSensorModalities(masked_camera_names=["CAM_FRONT"], mask_all_cameras=True)
        with self.assertRaisesRegex(ValueError, "masked_lidar_names takes a list of names"):
            MaskSensorModalities(masked_lidar_names="LIDAR_TOP")
        with self.assertRaisesRegex(ValueError, "masked_camera_names takes a list of names"):
            MaskSensorModalities(masked_camera_names="CAM_LEFT")
        with self.assertRaises(ValueError):
            MaskSensorModalities(mask_all_lidars=True, lidar_masking="keep")

    def test_masked_part_is_required(self) -> None:
        """Test that masking a sensor the sample does not carry fails.

        Input: lidar masking on a sample without points, and camera masking on a sample
        without images.
        Expected: a KeyError naming the missing key for each. A transform that masks only
        the cameras accepts a sample without points, and the other way round.
        Check: the exceptions, and no exception for the two accepted cases.
        """
        without_points = build_camera_lidar_sample(with_points=False)
        without_cameras = build_camera_lidar_sample(with_cameras=False)

        for arguments in ({"mask_all_lidars": True}, {"masked_lidar_names": ["LIDAR_TOP"]}):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(KeyError, "point_cloud_data"):
                    MaskSensorModalities(**arguments)(without_points)
        with self.assertRaisesRegex(KeyError, "camera_image_data"):
            MaskSensorModalities(mask_all_cameras=True)(without_cameras)
        with self.assertRaisesRegex(KeyError, "camera_image_data"):
            MaskSensorModalities(masked_camera_names=["CAM_FRONT"])(without_cameras)
        MaskSensorModalities(mask_all_cameras=True)(without_points)
        MaskSensorModalities(mask_all_lidars=True)(without_cameras)

    def test_probability_zero_skips_the_masking(self) -> None:
        """Test that a transform that is never applied leaves the sample unmasked.

        Input: ``mask_all_lidars`` and ``mask_all_cameras`` with a probability of 0.0.
        Expected: the points and the images are unchanged.
        Check: the tensors against copies taken before the call.
        """
        sample = build_camera_lidar_sample()
        points_before = sample.point_cloud_data.points.clone()
        images_before = sample.camera_image_data.images.clone()

        output = MaskSensorModalities(mask_all_lidars=True, mask_all_cameras=True, probability=0.0)(
            sample
        )

        self.assertTrue(torch.equal(output.point_cloud_data.points, points_before))
        self.assertTrue(torch.equal(output.camera_image_data.images, images_before))


if __name__ == "__main__":
    unittest.main()
