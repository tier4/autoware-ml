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

"""Unit tests for the masking of the ego vehicle regions and of the boxes it hides."""

# cspell:ignore jpntaxigen largebus

from __future__ import annotations

import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.camera.masking import (
    BBoxesEgoVehicleFilter,
    MaskEgoVehicle,
    database_group,
    database_name,
    normalize_polygon,
    rasterize_polygon,
    scene_name,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase

# The left half of the image: columns 0 to 2 of a 5 pixel wide image, every row.
LEFT_HALF = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
# The bottom row of the image.
BOTTOM_ROW = [[0.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 1.0]]
# Columns 0 and 1, and columns 3 and 4, of a 5 pixel wide image, every row.
LEFT_QUARTER = [[0.0, 0.0], [0.25, 0.0], [0.25, 1.0], [0.0, 1.0]]
RIGHT_QUARTER = [[0.75, 0.0], [1.0, 0.0], [1.0, 1.0], [0.75, 1.0]]
# Columns 0 to 3, and columns 1 to 4, of a 5 pixel wide image, every row: they overlap.
LEFT_THREE_QUARTERS = [[0.0, 0.0], [0.75, 0.0], [0.75, 1.0], [0.0, 1.0]]
RIGHT_THREE_QUARTERS = [[0.25, 0.0], [1.0, 0.0], [1.0, 1.0], [0.25, 1.0]]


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


class TestSceneName(unittest.TestCase):
    """Scene name of a scene token."""

    def test_drops_the_version_of_a_t4_token(self) -> None:
        """Test that a scene is named by its token without the version.

        Input: two versions of one T4 scene token and a nuScenes scene token.
        Expected: both versions name the same scene, ``<database>/<scene_uuid>``; the nuScenes
        token, which has no version, is returned whole.
        Check: the name of each token.
        """
        for version in ("0", "2"):
            with self.subTest(version=version):
                self.assertEqual(scene_name(f"db_j6gen2_v3/uuid/{version}"), "db_j6gen2_v3/uuid")
        self.assertEqual(scene_name("scene-0061"), "scene-0061")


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

        Input: None, a mapping, an empty list, empty vertices, a flat list instead of [x, y]
        vertices, a vertex with one coordinate, a vertex with three, two vertices, a coordinate
        outside [0, 1], and a NaN coordinate.
        Expected: each is rejected at configuration time instead of painting a wrong region.
        Check: building MaskEgoVehicle raises ValueError.
        """
        for polygon in (
            None,
            {"x": 0.1, "y": 0.2},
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

    def test_rejects_a_malformed_part_of_a_region(self) -> None:
        """Test that a region in several parts is rejected when one of its parts is malformed.

        Input: regions of two parts, the second empty, with two vertices, a flat list, or a value
        outside [0, 1].
        Expected: every part is validated as a polygon, so each region is rejected at
        configuration time.
        Check: building MaskEgoVehicle raises ValueError.
        """
        for part in (
            [],
            [[0.0, 0.0], [1.0, 1.0]],
            [0.0, 0.0, 0.5, 0.0, 0.0, 1.0],
            [[0.0, 0.0], [1.5, 0.0], [0.0, 1.0]],
        ):
            with self.subTest(part=part), self.assertRaises(ValueError):
                MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": [LEFT_HALF, part]}})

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

    def test_paints_every_part_of_a_region(self) -> None:
        """Test that every part of a region given as a list of parts is painted.

        Input: a region of one part, columns 0 to 2, one of two separate parts, columns 0 and 1
        and columns 3 and 4, and one of two overlapping parts, columns 0 to 3 and columns 1 to 4.
        Expected: the pixels of every part are painted and the others keep their value; where
        the two parts overlap is painted too, as each part is drawn on its own, while a single
        cv2.fillPoly call with both would leave the middle of the overlap out.
        Check: the painted columns of CAM_0.
        """
        cases = (
            ([LEFT_HALF], [0, 1, 2]),
            ([LEFT_QUARTER, RIGHT_QUARTER], [0, 1, 3, 4]),
            ([LEFT_THREE_QUARTERS, RIGHT_THREE_QUARTERS], [0, 1, 2, 3, 4]),
        )
        for region, columns in cases:
            with self.subTest(columns=columns):
                transform = MaskEgoVehicle(polygons={"db_j6gen2": {"CAM_0": region}})

                images = transform(self.build_frame("db_j6gen2_v1/uuid/0")).camera_image_data.images

                expected = torch.full((3, self.HEIGHT, self.WIDTH), 0.5)
                expected[:, :, columns] = 0.0
                self.assertTrue(torch.equal(images[0], expected))

    def test_prefers_the_polygons_of_the_scene(self) -> None:
        """Test that a scene mapped onto a key of its own takes the polygons of that key.

        Input: polygons of db_j6gen2_v1 on CAM_0 and CAM_1, of the key vehicle_1 on CAM_1 and of
        the key vehicle_2 on CAM_0, the scene db_j6gen2_v1/uuid mapped onto vehicle_1 and the
        scene db_j6gen2_v1/other onto vehicle_2, and frames of two versions of the first scene
        and of the second one.
        Expected: the vehicles of one database can mount their cameras differently, so each
        scene is painted with the polygons of its key alone, in every version, its other camera
        left as it is although its database has a polygon for it.
        Check: the painted and the untouched camera of each frame.
        """
        transform = MaskEgoVehicle(
            polygons={
                "db_j6gen2_v1": {"CAM_0": LEFT_HALF, "CAM_1": LEFT_HALF},
                "vehicle_1": {"CAM_1": LEFT_HALF},
                "vehicle_2": {"CAM_0": LEFT_HALF},
            },
            scene_polygons={"db_j6gen2_v1/uuid": "vehicle_1", "db_j6gen2_v1/other": "vehicle_2"},
        )
        for scene_token, painted in (
            ("db_j6gen2_v1/uuid/0", 1),
            ("db_j6gen2_v1/uuid/1", 1),
            ("db_j6gen2_v1/other/0", 0),
        ):
            with self.subTest(scene_token=scene_token):
                images = transform(self.build_frame(scene_token)).camera_image_data.images
                self.assertTrue(torch.all(images[painted, :, :, :3] == 0.0))
                self.assertTrue(torch.all(images[1 - painted] == 0.5))

    def test_rejects_a_scene_without_an_entry_once_scenes_are_mapped(self) -> None:
        """Test that a scene without an entry raises once scene_polygons is set.

        Input: polygons of db_j6gen2_v1 and of the key vehicle_1, and a frame of the scene
        db_j6gen2_v1/other, which only a transform without scene_polygons, None or {}, can look
        up.
        Expected: with scene_polygons set every scene takes the polygons of its own vehicle, so
        the unmapped scene raises and is named, instead of falling back to its database; without
        scene_polygons the same frame takes the polygons of its database.
        Check: ValueError naming the scene, and the painted CAM_0 without scene_polygons.
        """
        polygons = {"db_j6gen2_v1": {"CAM_0": LEFT_HALF}, "vehicle_1": {"CAM_1": LEFT_HALF}}
        frame = self.build_frame("db_j6gen2_v1/other/0")

        with self.assertRaisesRegex(ValueError, "'db_j6gen2_v1/other' has no entry"):
            MaskEgoVehicle(polygons=polygons, scene_polygons={"db_j6gen2_v1/uuid": "vehicle_1"})(
                frame
            )
        for scene_polygons in (None, {}):
            with self.subTest(scene_polygons=scene_polygons):
                transform = MaskEgoVehicle(polygons=polygons, scene_polygons=scene_polygons)
                images = transform(frame).camera_image_data.images
                self.assertTrue(torch.all(images[0, :, :, :3] == 0.0))

    def test_rejects_malformed_scene_polygons(self) -> None:
        """Test that a scene map that can never apply as meant is rejected.

        Input: a scene named with its version, a scene named by its uuid alone, and a scene
        mapped onto a key polygons does not have.
        Expected: the first two would match no frame and the third would leave its scene
        unmasked, so each is rejected when the transform is built.
        Check: ValueError for each.
        """
        polygons = {"vehicle_1": {"CAM_0": LEFT_HALF}}
        for scene_polygons, message in (
            ({"db_j6gen2_v1/uuid/0": "vehicle_1"}, "without the trailing /<version>"),
            ({"uuid": "vehicle_1"}, "without the trailing /<version>"),
            ({"db_j6gen2_v1/uuid": "vehicle_2"}, "polygons does not have"),
        ):
            with self.subTest(scene_polygons=scene_polygons):
                with self.assertRaisesRegex(ValueError, message):
                    MaskEgoVehicle(polygons=polygons, scene_polygons=scene_polygons)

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


# The middle of the image: pixels 80 to 119 of a 200 pixel wide image, 30 to 69 of 100 rows.
CENTER = [[0.4, 0.3], [0.6, 0.3], [0.6, 0.7], [0.4, 0.7]]
# The bottom fifth of the image, down to its last row.
BOTTOM_STRIP = [[0.0, 0.8], [1.0, 0.8], [1.0, 1.0], [0.0, 1.0]]
# A U open at the top: two arms (pixels 0 to 60 and 139 to 199, rows 30 to 99) joined by a band
# along the bottom (rows 69 to 99), around a notch at pixels 60 to 139, rows 30 to 69.
U_SHAPE = [
    [0.0, 0.3],
    [0.3, 0.3],
    [0.3, 0.7],
    [0.7, 0.7],
    [0.7, 0.3],
    [1.0, 0.3],
    [1.0, 1.0],
    [0.0, 1.0],
]


class TestBBoxesEgoVehicleFilter(PinholeCameraTestCase):
    """Dropping of the boxes the ego vehicle hides from every camera that sees them.

    Every camera looks along the lidar x axis with fx = fy = 100 on a 200x100 image, so a point
    (x, y, z) in front of it lands on pixel (100 - 100 y / x, 50 - 100 z / x).
    """

    WIDTH = 200
    HEIGHT = 100

    # A camera at the same place looking the other way, along -x.
    LIDAR2CAM_BACKWARD = PinholeCameraTestCase.LIDAR2CAM_FORWARD @ torch.diag(
        torch.tensor([-1.0, -1.0, 1.0, 1.0])
    )

    def build_frame(
        self,
        rows: list[list[float]],
        num_cameras: int = 1,
        scene_token: str = "db_j6gen2_v1/uuid/0",
        lidar2cams: list[torch.Tensor] | None = None,
    ) -> ModelGTSample:
        """A frame of cameras CAM_0, CAM_1..., forward unless given, and gravity-center boxes."""
        camera_image_data = self.build_pinhole_images(
            lidar2cams or [self.LIDAR2CAM_FORWARD] * num_cameras,
            width=self.WIDTH,
            height=self.HEIGHT,
        )
        return self.build_sample(camera_image_data)._replace(
            detection3d_gt_bboxes_3d=self.build_boxes(rows, list(range(len(rows)))),
            frame_meta=FrameMetaSample(
                ego2global=torch.eye(4), scene_token=scene_token, timestamp=0.0, key_frame=True
            ),
        )

    @staticmethod
    def kept_labels(sample: ModelGTSample) -> list[int]:
        """Labels of the boxes left in the sample, one label per input box index."""
        return sample.detection3d_gt_bboxes_3d.bbox_labels.tolist()

    def test_drops_a_box_hidden_where_it_is_seen(self) -> None:
        """Test that a box is dropped when the region hides it in the camera that sees it.

        Input: one camera with a region in the middle of the image (pixels 80 to 119), a 1 m
        box 10 m ahead that lands inside it (about pixels 95 to 105), one 3 m to the left that
        lands beside it (about 63 to 76), one 2 m to the left that straddles its edge (about 74
        to 86) and one behind the camera.
        Expected: only the box inside the region is dropped. The box behind the camera is seen
        by no camera, so it is not the ego vehicle that hides it.
        Check: the labels of the kept boxes.
        """
        rows = [
            [10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [10.0, 3.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [10.0, 2.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [-10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        ]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})

        self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), [1, 2, 3])

    def test_keeps_a_box_another_camera_sees(self) -> None:
        """Test that a box another camera sees is kept.

        Input: the box inside the region of CAM_0, and a second camera CAM_1 without a region
        that sees the same box.
        Expected: CAM_1 still sees the box, so it is kept.
        Check: the labels of the kept boxes.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})

        self.assertEqual(self.kept_labels(transform(self.build_frame(rows, num_cameras=2))), [0])

    def test_drops_a_box_that_leaves_the_image_inside_the_region(self) -> None:
        """Test that a box running past the image border inside the region is dropped.

        Input: a region over the bottom fifth of the image, down to its last row, and a box
        2 m ahead, 1 m below the camera, whose projection runs past the bottom of the image.
        Expected: the outline is clipped to the last pixel row, which the region covers, so the
        box is dropped.
        Check: no box is kept.
        """
        rows = [[2.0, 0.0, -1.0, 0.4, 0.4, 0.4, 0.0]]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": BOTTOM_STRIP}})

        self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), [])

    def test_keeps_a_box_that_spans_the_notch_of_a_concave_region(self) -> None:
        """Test that a box spanning the notch of a concave region is kept.

        Input: a U-shaped region, a box 2 m ahead whose outline (about pixels 20 to 180, rows 40
        to 60) has its four corners in the two arms and its middle in the notch, a box whose
        outline (about pixels 150 to 190, rows 75 to 90) lies in the right arm, and a box whose
        outline (pixels 60.4 to 138.6, rows 30.4 to 68.6) fills the notch to within half a pixel.
        Expected: the corners alone would call the first hidden, but the region does not cover
        its middle, so it is kept, as is the box in the notch, while the second is dropped.
        Check: the labels of the kept boxes.
        """
        rows = [
            [2.0, 0.0, 0.0, 0.02, 3.2, 0.4, 0.0],
            [2.0, -1.4, -0.65, 0.02, 0.8, 0.3, 0.0],
            [10.05, 0.05, 0.05, 0.1, 7.82, 3.82, 0.0],
        ]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": U_SHAPE}})

        self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), [0, 2])

    def test_keeps_the_visible_part_of_a_box_behind_the_camera(self) -> None:
        """Test that the part of a box reaching behind the camera counts as visible.

        Input: a car alongside the camera, from 2 m behind it to 3 m ahead and 1.5 to 3.5 m to
        the left, whose corners in front of the camera land on pixels 0 to 50, rows 33 to 83.
        It is tested against a region over pixels 0 to 60, rows 30 to 89, and against one over
        the left 60 % of the whole image.
        Expected: the sides running behind the camera reach the top and the bottom of the
        image, past the first region, so the car is kept there although its front corners are
        inside; the second region covers it all, so it is dropped there.
        Check: the labels of the kept boxes for each region.
        """
        rows = [[0.5, 2.5, -0.25, 5.0, 2.0, 1.5, 0.0]]
        regions = (
            ([[0.0, 30 / 99], [60 / 199, 30 / 99], [60 / 199, 89 / 99], [0.0, 89 / 99]], [0]),
            ([[0.0, 0.0], [0.6, 0.0], [0.6, 1.0], [0.0, 1.0]], []),
        )
        for region, kept in regions:
            with self.subTest(kept=kept):
                transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": region}})
                self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), kept)

    def test_ignores_a_camera_with_a_region_that_does_not_see_the_box(self) -> None:
        """Test that a camera with a region that does not see a box takes no part in it.

        Input: the box inside the region of the forward CAM_0, and a backward CAM_1 with a
        region over its whole image, which does not see the box.
        Expected: the only camera that sees the box hides it, so it is dropped.
        Check: no box is kept.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        whole = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        transform = BBoxesEgoVehicleFilter(
            polygons={"db_j6gen2": {"CAM_0": CENTER, "CAM_1": whole}}
        )
        sample = self.build_frame(
            rows, lidar2cams=[self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_BACKWARD]
        )

        self.assertEqual(self.kept_labels(transform(sample)), [])

    def test_reads_the_region_of_every_camera_that_sees_the_box(self) -> None:
        """Test that a box seen by several cameras with regions is dropped only if all hide it.

        Input: a backward CAM_0 without a region, and the box ahead seen by two forward cameras,
        CAM_1 with the center region and CAM_2 with the center or the bottom-strip region.
        Expected: the region of a camera other than the first is read; the box is dropped when
        both CAM_1 and CAM_2 hide it, and kept when CAM_2 does not.
        Check: the labels of the kept boxes for each region of CAM_2.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        lidar2cams = [self.LIDAR2CAM_BACKWARD, self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_FORWARD]
        for region, kept in ((CENTER, []), (BOTTOM_STRIP, [0])):
            with self.subTest(kept=kept):
                transform = BBoxesEgoVehicleFilter(
                    polygons={"db_j6gen2": {"CAM_1": CENTER, "CAM_2": region}}
                )
                sample = self.build_frame(rows, lidar2cams=lidar2cams)
                self.assertEqual(self.kept_labels(transform(sample)), kept)

    def test_follows_the_camera_names_rather_than_their_order(self) -> None:
        """Test that the regions follow the camera names, not the camera order.

        Input: a backward camera served first and a forward one second, named CAM_1 and CAM_0
        as after ShuffleCameraOrder, a region for CAM_0, and the box ahead inside it.
        Expected: the region is read for the forward camera at position 1, which hides the box,
        so it is dropped; read for position 0, it would be kept.
        Check: no box is kept.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        sample = self.build_frame(
            rows, lidar2cams=[self.LIDAR2CAM_BACKWARD, self.LIDAR2CAM_FORWARD]
        )
        sample = sample._replace(
            camera_image_data=sample.camera_image_data.model_copy(
                update={"camera_names": ["CAM_1", "CAM_0"]}
            )
        )
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})

        self.assertEqual(self.kept_labels(transform(sample)), [])

    def test_checks_the_cameras_of_a_frame_without_boxes(self) -> None:
        """Test that a frame without boxes is checked like any other.

        Input: a frame without boxes, as it is and with its camera already augmented.
        Expected: the first is returned as it is; the second raises, so a misplaced transform
        fails on the first frame rather than on the first frame with boxes.
        Check: the boxes of the first, ValueError for the second.
        """
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})
        self.assertEqual(self.kept_labels(transform(self.build_frame([]))), [])

        sample = self.build_frame([])
        augmentation_matrices = sample.camera_image_data.image_augmentation_matrices.clone()
        augmentation_matrices[0, 0, 0] = 0.5
        sample = sample._replace(
            camera_image_data=sample.camera_image_data.model_copy(
                update={"image_augmentation_matrices": augmentation_matrices}
            )
        )
        with self.assertRaises(ValueError):
            transform(sample)

    def test_keeps_the_regions_of_each_group_and_image_size_apart(self) -> None:
        """Test that one filter tests every frame against the region of its own group and size.

        Input: one filter with the center region on CAM_0 of db_j6gen2 and the bottom strip on
        CAM_0 of db_largebus, and the box 10 m ahead in a 200x100 frame of db_j6gen2, a 200x100
        frame of db_largebus and a 400x200 frame of db_j6gen2, in that order.
        Expected: the regions are cached, but one built for a group or an image size is not
        reused for another, so the box is dropped in both db_j6gen2 frames, where the center
        region covers it, and kept in the db_largebus frame.
        Check: the labels of the kept boxes of each frame.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        transform = BBoxesEgoVehicleFilter(
            polygons={"db_j6gen2": {"CAM_0": CENTER}, "db_largebus": {"CAM_0": BOTTOM_STRIP}}
        )
        cases = (
            ("db_j6gen2_v1/uuid/0", (200, 100), []),
            ("db_largebus_v1/uuid/0", (200, 100), [0]),
            ("db_j6gen2_v1/uuid/0", (400, 200), []),
        )
        for scene_token, (width, height), kept in cases:
            with self.subTest(scene_token=scene_token, width=width):
                sample = self.build_frame(rows, scene_token=scene_token)
                sample = sample._replace(
                    camera_image_data=self.build_pinhole_images(
                        [self.LIDAR2CAM_FORWARD], width=width, height=height
                    )
                )
                self.assertEqual(self.kept_labels(transform(sample)), kept)

    def test_reads_a_self_crossing_region_as_painted(self) -> None:
        """Test that a region whose ring crosses itself hides what MaskEgoVehicle paints.

        Input: a bow tie region, its ring crossing itself at the middle of the image, which
        cv2.fillPoly paints as its left and right parts; a box in the right part (pixels 192 to
        199, rows 12 to 26) and one in the gap above the crossing (pixels 92 to 108, rows 5 to 15).
        Expected: the ring has no area as drawn, so it is made valid into its two parts; the box
        in the right part is hidden and dropped, and the box in the gap is kept.
        Check: the labels of the kept boxes.
        """
        rows = [
            [10.0, -9.57, 3.11, 0.02, 0.66, 1.36, 0.0],
            [10.0, 0.0, 4.0, 0.02, 1.6, 1.0, 0.0],
        ]
        bow_tie = [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": bow_tie}})

        self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), [1])

    def test_reads_a_region_in_several_parts_as_painted(self) -> None:
        """Test that a region in several parts hides a box only where its parts cover it.

        Input: the box 10 m ahead (about pixels 95 to 105) and one 2.5 m to its right (about
        pixels 119 to 132), against the center region split in two parts that meet at pixel 100,
        and against two parts with a gap between them (pixels 60 to 90 and 109 to 139).
        Expected: the parts meeting at pixel 100 cover the first box together, though neither
        does alone, so both boxes are dropped; across the gap the first box is kept and the
        second, inside the right part, is dropped.
        Check: the labels of the kept boxes for each region.
        """
        rows = [
            [10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [10.0, -2.5, 0.0, 1.0, 1.0, 1.0, 0.0],
        ]
        meeting = [
            [[0.3, 0.3], [0.5, 0.3], [0.5, 0.7], [0.3, 0.7]],
            [[0.5, 0.3], [0.7, 0.3], [0.7, 0.7], [0.5, 0.7]],
        ]
        apart = [
            [[0.3, 0.3], [0.45, 0.3], [0.45, 0.7], [0.3, 0.7]],
            [[0.55, 0.3], [0.7, 0.3], [0.7, 0.7], [0.55, 0.7]],
        ]
        for region, kept in ((meeting, []), (apart, [0])):
            with self.subTest(kept=kept):
                transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": region}})
                self.assertEqual(self.kept_labels(transform(self.build_frame(rows))), kept)

    def test_reads_the_region_of_the_scene(self) -> None:
        """Test that a scene mapped onto a key of its own is tested against that key's region.

        Input: the center region on CAM_0 of the key vehicle_1 and the bottom strip on CAM_0 of
        the key vehicle_2, the scene db_j6gen2_v1/uuid mapped onto vehicle_1 and the scene
        db_j6gen2_v1/other onto vehicle_2, the box 10 m ahead in a frame of each, and a frame of
        the unmapped scene db_j6gen2_v1/third without boxes.
        Expected: the center region covers the box, so it is dropped in the first scene; the
        bottom strip does not, so it is kept in the second; the unmapped scene raises, also
        without boxes.
        Check: the labels of the kept boxes of each frame, and ValueError naming the third scene.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        transform = BBoxesEgoVehicleFilter(
            polygons={"vehicle_1": {"CAM_0": CENTER}, "vehicle_2": {"CAM_0": BOTTOM_STRIP}},
            scene_polygons={"db_j6gen2_v1/uuid": "vehicle_1", "db_j6gen2_v1/other": "vehicle_2"},
        )
        for scene_token, kept in (("db_j6gen2_v1/uuid/0", []), ("db_j6gen2_v1/other/0", [0])):
            with self.subTest(scene_token=scene_token):
                sample = self.build_frame(rows, scene_token=scene_token)
                self.assertEqual(self.kept_labels(transform(sample)), kept)
        with self.assertRaisesRegex(ValueError, "'db_j6gen2_v1/third' has no entry"):
            transform(self.build_frame([], scene_token="db_j6gen2_v1/third/0"))

    def test_leaves_the_boxes_of_other_groups(self) -> None:
        """Test that the boxes of a frame without polygons are left as they are.

        Input: the box inside the region of CAM_0 of db_j6gen2, in a frame of db_largebus_v1.
        Expected: the frame has no region, so its boxes are left as they are.
        Check: the labels of the kept boxes.
        """
        rows = [[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})

        sample = self.build_frame(rows, scene_token="db_largebus_v1/uuid/0")
        self.assertEqual(self.kept_labels(transform(sample)), [0])

    def test_rejects_a_frame_without_frame_metadata(self) -> None:
        """Test that a frame without frame metadata is rejected.

        Input: a frame with a box whose frame metadata is missing.
        Expected: the database of the frame is unknown, so the transform raises instead of
        keeping every box.
        Check: KeyError.
        """
        sample = self.build_frame([[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])._replace(frame_meta=None)
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})
        with self.assertRaises(KeyError):
            transform(sample)

    def test_rejects_a_camera_that_was_already_augmented(self) -> None:
        """Test that a camera with a region that already carries an image augmentation is rejected.

        Input: a frame whose camera with a region already carries an image augmentation.
        Expected: the region is drawn on the raw image, so the filter raises instead of testing
        the boxes against the wrong pixels.
        Check: ValueError.
        """
        sample = self.build_frame([[10.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])
        augmentation_matrices = sample.camera_image_data.image_augmentation_matrices.clone()
        augmentation_matrices[0, 0, 0] = 0.5
        sample = sample._replace(
            camera_image_data=sample.camera_image_data.model_copy(
                update={"image_augmentation_matrices": augmentation_matrices}
            )
        )
        transform = BBoxesEgoVehicleFilter(polygons={"db_j6gen2": {"CAM_0": CENTER}})

        with self.assertRaises(ValueError):
            transform(sample)


if __name__ == "__main__":
    unittest.main()
