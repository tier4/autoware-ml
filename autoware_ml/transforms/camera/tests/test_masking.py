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

"""Unit tests for the masking of the ego vehicle regions."""

# cspell:ignore jpntaxigen largebus

from __future__ import annotations

import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.camera.masking import (
    MaskEgoVehicle,
    database_group,
    database_name,
    normalize_polygon,
    rasterize_polygon,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase

# The left half of the image: columns 0 to 2 of a 5 pixel wide image, every row.
LEFT_HALF = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
# The bottom row of the image.
BOTTOM_ROW = [[0.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 1.0]]


class TestDatabaseName(unittest.TestCase):
    """Database name of a scene token."""

    def test_reads_the_database_of_a_t4_token(self) -> None:
        """Test that the database is the first component of a T4 scene token.

        Input: a T4 scene token and a nuScenes scene token.
        Expected: the T4 token gives its database with the version, the nuScenes token, which
        has no database part, is returned whole.
        Check: the name of each token.
        """
        self.assertEqual(database_name("db_j6gen2_v3/uuid/0"), "db_j6gen2_v3")
        self.assertEqual(database_name("scene-0061"), "scene-0061")


class TestDatabaseGroup(unittest.TestCase):
    """Database group of a database name."""

    def test_drops_the_version_of_the_database(self) -> None:
        """Test that every version of a database maps onto one group.

        Input: several versions of one database.
        Expected: every version maps onto the database name without ``_v<N>``.
        Check: the group of each database.
        """
        for version in ("v1", "v3", "v12"):
            with self.subTest(version=version):
                self.assertEqual(database_group(f"db_j6gen2_{version}"), "db_j6gen2")

    def test_keeps_databases_that_share_a_prefix_apart(self) -> None:
        """Test that databases whose names share a prefix stay in separate groups.

        Input: db_jpntaxi_v1 and db_jpntaxigen2_v1, one name a prefix of the other.
        Expected: the two vehicle generations land in two groups.
        Check: the group of each database.
        """
        self.assertEqual(database_group("db_jpntaxi_v1"), "db_jpntaxi")
        self.assertEqual(database_group("db_jpntaxigen2_v1"), "db_jpntaxigen2")

    def test_keeps_a_database_without_version(self) -> None:
        """Test that a database without a version suffix is its own group.

        Input: a database without a version suffix.
        Expected: the database name is the group.
        Check: the group of the database.
        """
        self.assertEqual(database_group("db_default"), "db_default")


class TestPolygons(unittest.TestCase):
    """Validation of the normalized polygons and their pixel masks."""

    def test_rejects_malformed_polygons(self) -> None:
        """Test that malformed polygons are rejected when the transform is built.

        Input: an empty list, empty vertices, a flat list instead of [x, y] vertices, a vertex
        with one coordinate, a vertex with three, two vertices, a coordinate outside [0, 1], and
        a NaN coordinate.
        Expected: each is rejected at configuration time instead of painting a wrong region.
        Check: building MaskEgoVehicle raises ValueError.
        """
        for polygon in (
            [],
            [[], [], []],
            [0.0, 0.0, 0.5, 0.0, 0.0, 1.0],
            [[0.0, 0.0], [1.0], [0.0, 1.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.5, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [float("nan"), 0.0], [0.0, 1.0]],
        ):
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": polygon}})

    def test_rasterizes_onto_the_pixel_grid(self) -> None:
        """Test that the normalized coordinates span the pixel centers.

        Input: the left half of a 4x5 image.
        Expected: normalized 0 and 1 are the first and last pixel, so x = 0.5 is column 2 and
        columns 0 to 2 of every row are inside.
        Check: the mask against the expected pixel set.
        """
        mask = rasterize_polygon(normalize_polygon(LEFT_HALF), height=4, width=5)

        expected = torch.zeros((4, 5), dtype=torch.bool)
        expected[:, :3] = True
        self.assertTrue(torch.equal(mask, expected))


class MaskEgoVehicleTestCase(PinholeCameraTestCase):
    """Shared fixtures for the MaskEgoVehicle tests."""

    HEIGHT = 4
    WIDTH = 5

    def build_frame(
        self,
        scene_token: str | None,
        num_cameras: int = 2,
        height: int = HEIGHT,
        width: int = WIDTH,
    ) -> ModelGTSample:
        """A sample of mid-gray cameras CAM_0, CAM_1... recorded in the given scene."""
        camera_image_data = self.build_pinhole_images(
            [self.LIDAR2CAM_FORWARD] * num_cameras, width=width, height=height
        )
        camera_image_data = camera_image_data.model_copy(
            update={"images": torch.full_like(camera_image_data.images, 0.5)}
        )
        frame_meta = (
            None
            if scene_token is None
            else FrameMetaSample(
                ego2global=torch.eye(4), scene_token=scene_token, timestamp=0.0, key_frame=True
            )
        )
        return self.build_sample(camera_image_data)._replace(frame_meta=frame_meta)


class TestMaskEgoVehicle(MaskEgoVehicleTestCase):
    """Painting of the ego vehicle regions of a frame."""

    def test_paints_the_polygon_of_the_configured_camera(self) -> None:
        """Test that only the pixels inside the polygon of the configured camera are painted.

        Input: a frame of db_j6gen2_v3 and a left-half polygon for CAM_1 of db_j6gen2.
        Expected: the pixels of CAM_1 inside the polygon are set to the fill value, its other
        pixels and every pixel of CAM_0 keep their value, and the input sample is untouched.
        Check: the painted images against the expected images.
        """
        sample = self.build_frame("db_j6gen2_v3/uuid/0")
        transform = MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_1": LEFT_HALF}})

        masked = transform(sample)

        expected = torch.full((2, 3, self.HEIGHT, self.WIDTH), 0.5)
        expected[1, :, :, :3] = 0.0
        self.assertTrue(torch.equal(masked.camera_image_data.images, expected))
        self.assertTrue(torch.all(sample.camera_image_data.images == 0.5))

    def test_paints_one_value_per_channel(self) -> None:
        """Test that a per-channel fill value paints each channel with its own value.

        Input: a per-channel fill value and a bottom-row polygon for CAM_0.
        Expected: each channel of the bottom row takes its own value.
        Check: the bottom row of CAM_0, channel by channel.
        """
        sample = self.build_frame("db_largebus_v1/uuid/0")
        transform = MaskEgoVehicle(
            polygons={"db_largebus": {"CAM_0": BOTTOM_ROW}}, fill_value=[0.1, 0.2, 0.3]
        )

        images = transform(sample).camera_image_data.images

        for channel, value in enumerate([0.1, 0.2, 0.3]):
            with self.subTest(channel=channel):
                np.testing.assert_allclose(images[0, channel, -1].numpy(), value)
                np.testing.assert_allclose(images[0, channel, :-1].numpy(), 0.5)

    def test_rejects_a_fill_value_that_does_not_fit_the_channels(self) -> None:
        """Test that a fill value of the wrong shape is rejected with the counts it mismatches.

        Input: a nested and an empty fill value, and fill values of 2 and 4 values for 3-channel
        images.
        Expected: the nested and the empty one are rejected when the transform is built, as they
        fit no image; the others on the first frame, before any pixel is painted.
        Check: ValueError for each.
        """
        polygons = {"db_largebus": {"CAM_0": BOTTOM_ROW}}
        with self.assertRaisesRegex(ValueError, "nested"):
            MaskEgoVehicle(polygons=polygons, fill_value=[[0.1, 0.2, 0.3]])
        with self.assertRaisesRegex(ValueError, "got none"):
            MaskEgoVehicle(polygons=polygons, fill_value=[])
        for fill_value in ([0.1, 0.2], [0.1, 0.2, 0.3, 0.4]):
            with self.subTest(fill_value=fill_value):
                transform = MaskEgoVehicle(polygons=polygons, fill_value=fill_value)
                with self.assertRaisesRegex(ValueError, f"{len(fill_value)} values.*3 channels"):
                    transform(self.build_frame("db_largebus_v1/uuid/0"))

    def test_picks_the_polygons_of_the_group_of_the_frame(self) -> None:
        """Test that a frame is painted with the polygons of its own database group.

        Input: polygons of db_jpntaxi on CAM_0 and of db_jpntaxigen2 on CAM_1, and a frame of
        db_jpntaxigen2_v2.
        Expected: only the polygon of the frame's own group is painted, the database of the
        other generation sharing its name prefix does not match.
        Check: CAM_0 keeps its value and CAM_1 is painted.
        """
        sample = self.build_frame("db_jpntaxigen2_v2/uuid/0")
        transform = MaskEgoVehicle(
            polygons={
                "db_jpntaxi": {"CAM_0": LEFT_HALF},
                "db_jpntaxigen2": {"CAM_1": LEFT_HALF},
            }
        )

        images = transform(sample).camera_image_data.images

        self.assertTrue(torch.all(images[0] == 0.5))
        self.assertTrue(torch.all(images[1, :, :, :3] == 0.0))

    def test_prefers_the_polygons_of_the_versioned_database(self) -> None:
        """Test that the polygons of a versioned database replace those of its group as a whole.

        Input: polygons of db_jpntaxigen2 on CAM_0 and of db_jpntaxigen2_v2 on CAM_1, and a frame
        of db_jpntaxigen2_v2 and one of db_jpntaxigen2_v1.
        Expected: a platform can change its sensor mounting between versions, so the v2 frame is
        masked with the versioned polygons alone, its CAM_0 left as it is although the group has
        a polygon for it, and the other versions fall back to the group.
        Check: the painted and the untouched camera of each frame.
        """
        transform = MaskEgoVehicle(
            polygons={
                "db_jpntaxigen2": {"CAM_0": LEFT_HALF},
                "db_jpntaxigen2_v2": {"CAM_1": LEFT_HALF},
            }
        )
        for version, painted in (("v2", 1), ("v1", 0)):
            with self.subTest(version=version):
                images = transform(
                    self.build_frame(f"db_jpntaxigen2_{version}/uuid/0")
                ).camera_image_data.images
                self.assertTrue(torch.all(images[painted, :, :, :3] == 0.0))
                self.assertTrue(torch.all(images[1 - painted] == 0.5))

    def test_keeps_the_masks_of_each_group_and_image_size_apart(self) -> None:
        """Test that one transform paints every frame with the mask of its own group and size.

        Input: one transform with a left-half polygon for CAM_0 of db_j6gen2 and a bottom-row
        polygon for CAM_0 of db_largebus, applied in turn to a 4x5 frame of db_j6gen2, a 4x5
        frame of db_largebus and a 6x9 frame of db_j6gen2.
        Expected: the masks are cached, but a mask rasterized for one group or one image size
        is not reused for another, so each frame gets the polygon of its own group at its own
        size.
        Check: the painted pixels of CAM_0 of each frame.
        """
        transform = MaskEgoVehicle(
            polygons={"db_j6gen2": {"CAM_0": LEFT_HALF}, "db_largebus": {"CAM_0": BOTTOM_ROW}}
        )
        cases = (
            ("db_j6gen2_v1/uuid/0", 4, 5, (slice(None), slice(0, 3))),
            ("db_largebus_v1/uuid/0", 4, 5, (slice(-1, None), slice(None))),
            ("db_j6gen2_v1/uuid/0", 6, 9, (slice(None), slice(0, 5))),
        )
        for scene_token, height, width, painted in cases:
            with self.subTest(scene_token=scene_token, height=height, width=width):
                images = transform(
                    self.build_frame(scene_token, height=height, width=width)
                ).camera_image_data.images
                expected = torch.full((3, height, width), 0.5)
                expected[(slice(None), *painted)] = 0.0
                self.assertTrue(torch.equal(images[0], expected))

    def test_leaves_unconfigured_frames_as_they_are(self) -> None:
        """Test that frames without polygons are left as they are.

        Input: polygons for CAM_0 of db_j6gen2, an empty entry for db_j6gen2_v2 and a polygon
        for CAM_7 of db_largebus, and frames of a group without polygons, of db_j6gen2_v2 and of
        db_largebus, whose cameras are CAM_0 and CAM_1.
        Expected: none is painted, so a dataset that mixes platforms only masks the configured
        ones, an empty versioned entry turns the masking of its version off, and polygons of
        cameras the frame does not have are ignored.
        Check: the transform hands back the input sample.
        """
        transform = MaskEgoVehicle(
            polygons={
                "db_j6gen2": {"CAM_0": LEFT_HALF},
                "db_j6gen2_v2": {},
                "db_largebus": {"CAM_7": LEFT_HALF},
            }
        )
        for scene_token in (
            "db_j6_v1/uuid/0",
            "db_j6gen2_v2/uuid/0",
            "db_largebus_v1/uuid/0",
        ):
            with self.subTest(scene_token=scene_token):
                sample = self.build_frame(scene_token)
                self.assertIs(transform(sample), sample)

    def test_rejects_a_frame_without_frame_metadata(self) -> None:
        """Test that a frame without frame metadata is rejected.

        Input: a frame whose frame metadata is missing.
        Expected: the database of the frame is unknown, so the transform raises instead of
        leaving the frame unmasked.
        Check: KeyError.
        """
        transform = MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": LEFT_HALF}})
        with self.assertRaises(KeyError):
            transform(self.build_frame(None))

    def test_follows_the_camera_names_rather_than_their_order(self) -> None:
        """Test that the polygons follow the camera names, not the camera order.

        Input: a frame whose cameras are served in the order CAM_1, CAM_0, as after
        ShuffleCameraOrder, and a polygon for CAM_0.
        Expected: the polygon is painted on the camera named CAM_0, at position 1.
        Check: position 0 keeps its value and position 1 is painted.
        """
        sample = self.build_frame("db_j6gen2_v1/uuid/0")
        sample = sample._replace(
            camera_image_data=sample.camera_image_data.model_copy(
                update={"camera_names": ["CAM_1", "CAM_0"]}
            )
        )
        transform = MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": LEFT_HALF}})

        images = transform(sample).camera_image_data.images

        self.assertTrue(torch.all(images[0] == 0.5))
        self.assertTrue(torch.all(images[1, :, :, :3] == 0.0))

    def test_rejects_a_camera_that_was_already_augmented(self) -> None:
        """Test that a camera to mask that already carries an image augmentation is rejected.

        Input: a frame whose CAM_1 already carries an image augmentation (a horizontal flip).
        Expected: a polygon drawn on the raw image would land on the wrong pixels, so masking
        CAM_1 raises, while masking only CAM_0, which carries none, still works.
        Check: ValueError for CAM_1, a painted CAM_0 otherwise.
        """
        sample = self.build_frame("db_j6gen2_v1/uuid/0")
        flip = torch.eye(4)
        flip[0, 0] = -1.0
        flip[0, 3] = self.WIDTH - 1
        augmentation_matrices = sample.camera_image_data.image_augmentation_matrices.clone()
        augmentation_matrices[1] = flip
        sample = sample._replace(
            camera_image_data=sample.camera_image_data.model_copy(
                update={"image_augmentation_matrices": augmentation_matrices}
            )
        )

        with self.assertRaises(ValueError):
            MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_1": LEFT_HALF}})(sample)
        images = MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": LEFT_HALF}})(
            sample
        ).camera_image_data.images
        self.assertTrue(torch.all(images[0, :, :, :3] == 0.0))


if __name__ == "__main__":
    unittest.main()
