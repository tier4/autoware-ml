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

"""Tests for the test of which boxes the cameras of a frame see."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from autoware_ml.geometry.cameras.visibility import (
    boxes_in_camera_views,
    outside_camera_planes,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase

# Height, width of the images
IMAGE_SIZE = (50, 100)

# Order of the planes in the flags of outside_camera_planes
NEAR, LEFT, RIGHT, TOP, BOTTOM = range(5)


class CameraVisibilityTestCase(PinholeCameraTestCase):
    """Cameras at the lidar origin with a focal length of 100 pixels and a 50 x 100 image.

    The principal point is the image center, so a camera sees half the depth to either side
    and a quarter of it up and down: at 10 m ahead of the front camera the image spans y in
    [-5, 5] and z in [-2.5, 2.5].
    """

    # A box row next to the camera, across its image plane: every corner is left of the view
    BESIDE = [0.0, 3.0, 0.0, 4.0, 2.0, 1.5, 0.0]

    def lidar2images(self, lidar2cams: Sequence[torch.Tensor]) -> torch.Tensor:
        """Lidar to image matrices of the cameras."""
        height, width = IMAGE_SIZE
        return self.build_pinhole_images(lidar2cams, width=width, height=height).lidar2images

    def front(self) -> torch.Tensor:
        """Lidar to image matrix of the front camera alone, ``(1, 4, 4)``."""
        return self.lidar2images([self.LIDAR2CAM_FORWARD])

    def corners(self, rows: Sequence[Sequence[float]]) -> torch.Tensor:
        """Corners ``(num_boxes, 8, 3)`` of the boxes."""
        return self.build_boxes(rows, labels=list(range(len(rows)))).corners


class TestOutsideCameraPlanes(CameraVisibilityTestCase):
    """Tests of the side of the five planes of a camera a point lies on."""

    def test_only_the_points_in_view_are_inside_all_five_planes(self) -> None:
        """
        Input: a front camera and six points: on the optical axis, just inside the left edge
        of the image, just past it, above the image, nearer than the near plane and behind
        the camera.
        Expected: the first two points are outside no plane, every other point is outside at
        least one.
        """
        points = torch.tensor(
            [
                [10.0, 0.0, 0.0],  # on the optical axis
                [10.0, 4.9, 0.0],  # just inside the left edge
                [10.0, 5.2, 0.0],  # just past the left edge
                [10.0, 0.0, 2.7],  # above the image
                [0.05, 0.0, 0.0],  # nearer than the near plane
                [-10.0, 0.0, 0.0],  # behind the camera
            ],
            dtype=torch.float64,
        )

        outside = outside_camera_planes(points, self.front(), IMAGE_SIZE).any(dim=-1)

        self.assertEqual(outside[0].tolist(), [False, False, True, True, True, True])

    def test_every_edge_of_the_image_bounds_the_view(self) -> None:
        """
        Input: a front camera and, 10 m ahead of it, a point 1 cm inside and a point 1 cm
        outside each edge of the 50 x 100 image, which spans y in [-5, 5] and z in
        [-2.5, 2.5] at that depth.
        Expected: a point inside an edge is outside no plane, and a point outside an edge is
        outside the plane of that edge alone.
        """
        inside = torch.tensor(
            [[10.0, 4.99, 0.0], [10.0, -4.99, 0.0], [10.0, 0.0, 2.49], [10.0, 0.0, -2.49]],
            dtype=torch.float64,
        )
        past = torch.tensor(
            [[10.0, 5.01, 0.0], [10.0, -5.01, 0.0], [10.0, 0.0, 2.51], [10.0, 0.0, -2.51]],
            dtype=torch.float64,
        )

        inside_flags = outside_camera_planes(inside, self.front(), IMAGE_SIZE)
        past_flags = outside_camera_planes(past, self.front(), IMAGE_SIZE)

        self.assertFalse(inside_flags.any())
        self.assertEqual(
            past_flags[0].nonzero().tolist(), [[0, LEFT], [1, RIGHT], [2, TOP], [3, BOTTOM]]
        )

    def test_the_pixel_offset_moves_the_image_span(self) -> None:
        """
        Input: a front camera and, 10 m ahead of it, four points 0.3 pixels past the left, the
        right, the top and the bottom edge of the ``[0, size]`` image, tested with no pixel
        offset and with an offset of 0.5, which moves the span to ``[-0.5, size - 0.5]``.
        Expected: with no offset every point is outside the plane of its edge. With the
        offset the points past the left and the top edge are outside no plane, and the
        points past the right and the bottom edge stay outside theirs.
        """
        points = torch.tensor(
            [[10.0, 5.03, 0.0], [10.0, -5.03, 0.0], [10.0, 0.0, 2.53], [10.0, 0.0, -2.53]],
            dtype=torch.float64,
        )

        without = outside_camera_planes(points, self.front(), IMAGE_SIZE)
        with_offset = outside_camera_planes(points, self.front(), IMAGE_SIZE, pixel_offset=0.5)

        self.assertEqual(
            without[0].nonzero().tolist(), [[0, LEFT], [1, RIGHT], [2, TOP], [3, BOTTOM]]
        )
        self.assertEqual(with_offset[0].nonzero().tolist(), [[1, RIGHT], [3, BOTTOM]])

    def test_the_pixel_offset_moves_the_right_and_the_bottom_edge_too(self) -> None:
        """
        Input: a front camera and, 10 m ahead of it, a point 0.3 pixels inside the right edge
        and one 0.3 pixels inside the bottom edge of the ``[0, size]`` image, at pixel column
        99.7 and pixel row 49.7, tested with no pixel offset and with an offset of 0.5.
        Expected: with no offset both points are outside no plane. With the offset the first
        is outside the right plane alone and the second outside the bottom plane alone.
        """
        points = torch.tensor([[10.0, -4.97, 0.0], [10.0, 0.0, -2.47]], dtype=torch.float64)

        without = outside_camera_planes(points, self.front(), IMAGE_SIZE)
        with_offset = outside_camera_planes(points, self.front(), IMAGE_SIZE, pixel_offset=0.5)

        self.assertFalse(without.any())
        self.assertEqual(with_offset[0].nonzero().tolist(), [[0, RIGHT], [1, BOTTOM]])

    def test_a_point_on_a_plane_is_inside(self) -> None:
        """
        Input: a front camera with the near plane at 0.5 m and five points that lie on a
        plane each: 0.5 m ahead on the optical axis, and 10 m ahead at pixel column 0, pixel
        column 100, pixel row 0 and pixel row 50.
        Expected: no point is outside a plane, the image span and the near bound are closed.
        """
        points = torch.tensor(
            [
                [0.5, 0.0, 0.0],  # on the near plane
                [10.0, 5.0, 0.0],  # on the left plane
                [10.0, -5.0, 0.0],  # on the right plane
                [10.0, 0.0, 2.5],  # on the top plane
                [10.0, 0.0, -2.5],  # on the bottom plane
            ],
            dtype=torch.float64,
        )

        outside = outside_camera_planes(points, self.front(), IMAGE_SIZE, near=0.5)

        self.assertFalse(outside.any())

    def test_a_point_behind_the_camera_is_outside_though_its_pixel_is_in_the_image(self) -> None:
        """
        Input: a front camera and a point 10 m straight behind it. Divided by its negative
        depth the point lands in the middle of the image, at pixel (50, 25).
        Expected: one row of five flags per camera and point, and the point is outside all
        five planes: behind the near plane and outside every edge.
        """
        outside = outside_camera_planes(torch.tensor([[-10.0, 0.0, 0.0]]), self.front(), IMAGE_SIZE)

        self.assertEqual(outside.shape, (1, 1, 5))
        self.assertEqual(outside[0, 0].tolist(), [True, True, True, True, True])

    def test_the_image_bounds_follow_the_image_size(self) -> None:
        """
        Input: a front camera and a point 4 m to the right at 10 m, at pixel column 90, tested
        against an image 100 pixels wide and against one 40 pixels wide whose principal point
        stays at column 50.
        Expected: the point is outside no plane of the wide image and outside a plane of the
        narrow one.
        """
        point = torch.tensor([[10.0, -4.0, 0.0]], dtype=torch.float64)

        self.assertFalse(outside_camera_planes(point, self.front(), (50, 100)).any())
        self.assertTrue(outside_camera_planes(point, self.front(), (50, 40)).any())

    def test_a_single_precision_point_falls_on_its_side_of_a_plane(self) -> None:
        """
        Input: a front camera and a single precision point 0.24 micrometers left of the left
        plane y = x / 2, whose single precision projection rounds onto the plane.
        Expected: the point is outside the left plane, as its coordinates say.
        """
        point = torch.tensor([[5.67975378036499, 2.839877128601074, 0.0]], dtype=torch.float32)

        outside = outside_camera_planes(point, self.front(), IMAGE_SIZE)

        self.assertTrue(outside[0, 0, LEFT])


class TestBoxesInCameraViews(CameraVisibilityTestCase):
    """Tests of which boxes at least one camera can see a part of."""

    def test_a_box_one_plane_rejects_is_not_seen(self) -> None:
        """
        Input: a front camera and four cars: ahead of it, behind it, 20 m to its left and
        next to it across its image plane.
        Expected: only the car ahead is seen, a plane has every corner of each other car on
        its outer side.
        """
        seen = boxes_in_camera_views(
            self.corners([self.AHEAD, self.BEHIND, self.ASIDE, self.BESIDE]),
            self.front(),
            IMAGE_SIZE,
        )

        self.assertEqual(seen.tolist(), [True, False, False, False])

    def test_a_box_in_view_is_seen_without_a_corner_in_the_image(self) -> None:
        """
        Input: a front camera, a 30 m wall crossing 5 m ahead of it and the same wall parked
        along the vehicle, from 15 m behind the camera to 15 m ahead of it.
        Expected: every corner of the crossing wall is outside a plane, and both walls are
        seen.
        """
        box_corners = self.corners([self.CROSSING, self.ALONGSIDE])

        corner_outside = outside_camera_planes(box_corners, self.front(), IMAGE_SIZE).any(dim=-1)

        self.assertTrue(corner_outside[0, 0].all())
        self.assertEqual(
            boxes_in_camera_views(box_corners, self.front(), IMAGE_SIZE).tolist(), [True, True]
        )

    def test_a_box_is_seen_when_any_camera_sees_it(self) -> None:
        """
        Input: a front and a rear camera and three cars: ahead, behind and 20 m to the left.
        Expected: the cars ahead and behind are seen, each by one camera, and the car to the
        left by neither.
        """
        cameras = self.lidar2images([self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_BACKWARD])

        seen = boxes_in_camera_views(
            self.corners([self.AHEAD, self.BEHIND, self.ASIDE]), cameras, IMAGE_SIZE
        )

        self.assertEqual(seen.tolist(), [True, True, False])

    def test_the_near_plane_cuts_what_is_closer(self) -> None:
        """
        Input: a front camera and a small box 1 m ahead of it, tested with the near plane at
        0.1 m and at 2 m.
        Expected: the box is seen with the near plane at 0.1 m and not with it at 2 m.
        """
        box = self.corners([[1.0, 0.0, 0.0, 0.5, 0.2, 0.2, 0.0]])

        self.assertEqual(
            boxes_in_camera_views(box, self.front(), IMAGE_SIZE, near=0.1).tolist(), [True]
        )
        self.assertEqual(
            boxes_in_camera_views(box, self.front(), IMAGE_SIZE, near=2.0).tolist(), [False]
        )

    def test_the_pixel_offset_reaches_the_box_test(self) -> None:
        """
        Input: a front camera and a small box 10 m ahead whose corners all project less
        than half a pixel left of the ``[0, size]`` image, tested with no pixel offset and
        with an offset of 0.5.
        Expected: the box is not seen with no offset and seen with the offset.
        """
        box = self.corners([[10.0, 5.025, 0.0, 0.01, 0.03, 0.2, 0.0]])

        self.assertEqual(boxes_in_camera_views(box, self.front(), IMAGE_SIZE).tolist(), [False])
        self.assertEqual(
            boxes_in_camera_views(box, self.front(), IMAGE_SIZE, pixel_offset=0.5).tolist(),
            [True],
        )

    def test_nothing_is_seen_without_a_camera_and_no_box_gives_no_mask(self) -> None:
        """
        Input: a car ahead with no camera, and no box with a front camera.
        Expected: the car is not seen, and the mask of no box is empty.
        """
        no_camera = torch.zeros((0, 4, 4), dtype=torch.float64)

        self.assertEqual(
            boxes_in_camera_views(self.corners([self.AHEAD]), no_camera, IMAGE_SIZE).tolist(),
            [False],
        )
        self.assertEqual(
            boxes_in_camera_views(torch.zeros((0, 8, 3)), self.front(), IMAGE_SIZE).shape, (0,)
        )
