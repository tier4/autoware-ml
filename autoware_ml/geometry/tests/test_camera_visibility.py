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

import unittest

import numpy as np
import torch

from autoware_ml.geometry.cameras.visibility import (
    boxes_in_camera_views,
    outside_camera_planes,
)

# Height, width of the images
IMAGE_SIZE = (50, 100)


def camera(yaw: float = 0.0) -> torch.Tensor:
    """Lidar to image matrix of a camera at the lidar origin looking along the lidar x axis.

    The focal length is 100 pixels and the principal point the image center, so the camera
    sees about half the depth to either side and a quarter of it up and down.

    Args:
        yaw: Rotation of the camera around the vertical axis in radians, pi looks backward.

    Returns:
        The 4x4 matrix.
    """
    cos, sin = float(np.cos(yaw)), float(np.sin(yaw))
    lidar2camera = torch.tensor(
        [
            [sin, -cos, 0.0, 0.0],  # camera x: to the right
            [0.0, 0.0, -1.0, 0.0],  # camera y: down
            [cos, sin, 0.0, 0.0],  # camera z: forward
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    intrinsic = torch.tensor(
        [
            [100.0, 0.0, 50.0, 0.0],
            [0.0, 100.0, 25.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    return intrinsic @ lidar2camera


def corners(boxes: list[list[float]]) -> torch.Tensor:
    """Corners ``(num_boxes, 8, 3)`` of box rows [cx, cy, cz, dx, dy, dz, yaw]."""
    rows = torch.tensor(boxes, dtype=torch.float64)
    center, dims, yaw = rows[:, :3], rows[:, 3:6], rows[:, 6]
    signs = torch.cartesian_prod(
        torch.tensor([-0.5, 0.5]), torch.tensor([-0.5, 0.5]), torch.tensor([-0.5, 0.5])
    ).to(torch.float64)
    offsets = torch.mul(dims[:, None, :], signs[None])  # (N, 8, 3)
    cos, sin = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    rotated = torch.stack(
        [
            torch.mul(offsets[..., 0], cos) - torch.mul(offsets[..., 1], sin),
            torch.mul(offsets[..., 0], sin) + torch.mul(offsets[..., 1], cos),
            offsets[..., 2],
        ],
        dim=-1,
    )
    return rotated + center[:, None, :]


FRONT = camera()[None]

AHEAD = [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
BEHIND = [-10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
ASIDE = [10.0, 20.0, 0.0, 4.0, 2.0, 1.5, 0.0]
# Next to the camera, across its image plane: every corner is left of the view
BESIDE = [0.0, 3.0, 0.0, 4.0, 2.0, 1.5, 0.0]
# A 30 m long, 3 m tall wall crossing 5 m ahead: it fills the image, every corner is outside
CROSSING = [5.0, 0.0, 0.0, 2.5, 30.0, 3.0, 0.0]
# The same wall parked along the vehicle, from 15 m behind the camera to 15 m ahead of it
ALONGSIDE = [0.0, 2.0, 0.0, 30.0, 2.5, 3.0, 0.0]


class TestOutsideCameraPlanes(unittest.TestCase):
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

        outside = outside_camera_planes(points, FRONT, IMAGE_SIZE).any(dim=-1)

        self.assertEqual(outside[0].tolist(), [False, False, True, True, True, True])

    def test_a_point_behind_the_camera_is_outside_though_its_pixel_is_in_the_image(self) -> None:
        """
        Input: a front camera and a point 10 m straight behind it. Divided by its negative
        depth the point lands in the middle of the image, at pixel (50, 25).
        Expected: one row of five flags per camera and point, and the point is outside all
        five planes: behind the near plane and outside every edge.
        """
        outside = outside_camera_planes(torch.tensor([[-10.0, 0.0, 0.0]]), FRONT, IMAGE_SIZE)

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

        self.assertFalse(outside_camera_planes(point, FRONT, (50, 100)).any())
        self.assertTrue(outside_camera_planes(point, FRONT, (50, 40)).any())


class TestBoxesInCameraViews(unittest.TestCase):
    """Tests of which boxes at least one camera can see a part of."""

    def test_a_box_one_plane_rejects_is_not_seen(self) -> None:
        """
        Input: a front camera and four cars: ahead of it, behind it, 20 m to its left and
        next to it across its image plane.
        Expected: only the car ahead is seen, a plane has every corner of each other car on
        its outer side.
        """
        seen = boxes_in_camera_views(corners([AHEAD, BEHIND, ASIDE, BESIDE]), FRONT, IMAGE_SIZE)

        self.assertEqual(seen.tolist(), [True, False, False, False])

    def test_a_box_in_view_is_seen_without_a_corner_in_the_image(self) -> None:
        """
        Input: a front camera, a 30 m wall crossing 5 m ahead of it and the same wall parked
        along the vehicle, from 15 m behind the camera to 15 m ahead of it.
        Expected: every corner of the crossing wall is outside a plane, and both walls are
        seen.
        """
        box_corners = corners([CROSSING, ALONGSIDE])

        corner_outside = outside_camera_planes(box_corners, FRONT, IMAGE_SIZE).any(dim=-1)

        self.assertTrue(corner_outside[0, 0].all())
        self.assertEqual(
            boxes_in_camera_views(box_corners, FRONT, IMAGE_SIZE).tolist(), [True, True]
        )

    def test_a_box_is_seen_when_any_camera_sees_it(self) -> None:
        """
        Input: a front and a rear camera and three cars: ahead, behind and 20 m to the left.
        Expected: the cars ahead and behind are seen, each by one camera, and the car to the
        left by neither.
        """
        cameras = torch.stack([camera(), camera(yaw=float(np.pi))])

        seen = boxes_in_camera_views(corners([AHEAD, BEHIND, ASIDE]), cameras, IMAGE_SIZE)

        self.assertEqual(seen.tolist(), [True, True, False])

    def test_the_near_plane_cuts_what_is_closer(self) -> None:
        """
        Input: a front camera and a small box 1 m ahead of it, tested with the near plane at
        0.1 m and at 2 m.
        Expected: the box is seen with the near plane at 0.1 m and not with it at 2 m.
        """
        box = corners([[1.0, 0.0, 0.0, 0.5, 0.2, 0.2, 0.0]])

        self.assertEqual(boxes_in_camera_views(box, FRONT, IMAGE_SIZE, near=0.1).tolist(), [True])
        self.assertEqual(boxes_in_camera_views(box, FRONT, IMAGE_SIZE, near=2.0).tolist(), [False])

    def test_nothing_is_seen_without_a_camera_and_no_box_gives_no_mask(self) -> None:
        """
        Input: a car ahead with no camera, and no box with a front camera.
        Expected: the car is not seen, and the mask of no box is empty.
        """
        no_camera = torch.zeros((0, 4, 4), dtype=torch.float64)

        self.assertEqual(
            boxes_in_camera_views(corners([AHEAD]), no_camera, IMAGE_SIZE).tolist(), [False]
        )
        self.assertEqual(
            boxes_in_camera_views(torch.zeros((0, 8, 3)), FRONT, IMAGE_SIZE).shape, (0,)
        )
