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

"""Tests for the test of which points and boxes the cameras of a frame see."""

from __future__ import annotations

import numpy as np
import torch

from autoware_ml.geometry.cameras.visibility import (
    boxes_in_camera_views,
    outside_camera_planes,
    points_in_camera_views,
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


def test_a_point_is_seen_inside_all_five_planes() -> None:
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
    seen = points_in_camera_views(points, FRONT, IMAGE_SIZE)
    assert seen.tolist() == [True, True, False, False, False, False]


def test_a_point_behind_the_camera_is_outside_though_its_pixel_is_in_the_image() -> None:
    # Divided by its negative depth the point lands in the middle of the image, at pixel
    # (50, 25). The planes put it behind the camera and outside every edge.
    outside = outside_camera_planes(torch.tensor([[-10.0, 0.0, 0.0]]), FRONT, IMAGE_SIZE)
    assert outside.shape == (1, 1, 5)
    assert outside[0, 0].tolist() == [True, True, True, True, True]


def test_a_box_one_plane_rejects_is_not_seen() -> None:
    seen = boxes_in_camera_views(corners([AHEAD, BEHIND, ASIDE, BESIDE]), FRONT, IMAGE_SIZE)
    assert seen.tolist() == [True, False, False, False]


def test_a_box_in_view_is_seen_without_a_corner_in_the_image() -> None:
    box_corners = corners([CROSSING, ALONGSIDE])
    corner_seen = points_in_camera_views(box_corners.reshape(-1, 3), FRONT, IMAGE_SIZE)
    assert not corner_seen.reshape(2, 8)[0].any()
    assert boxes_in_camera_views(box_corners, FRONT, IMAGE_SIZE).tolist() == [True, True]


def test_a_box_is_seen_when_any_camera_sees_it() -> None:
    cameras = torch.stack([camera(), camera(yaw=float(np.pi))])
    seen = boxes_in_camera_views(corners([AHEAD, BEHIND, ASIDE]), cameras, IMAGE_SIZE)
    assert seen.tolist() == [True, True, False]


def test_the_image_bounds_follow_the_image_size() -> None:
    # 4.9 m to the left at 10 m is pixel column 1 of 100, outside an image 40 pixels wide
    # whose principal point stays at column 50
    point = torch.tensor([[10.0, -4.0, 0.0]], dtype=torch.float64)
    assert points_in_camera_views(point, FRONT, (50, 100)).tolist() == [True]
    assert points_in_camera_views(point, FRONT, (50, 40)).tolist() == [False]


def test_the_near_plane_cuts_what_is_closer() -> None:
    box = corners([[1.0, 0.0, 0.0, 0.5, 0.2, 0.2, 0.0]])
    assert boxes_in_camera_views(box, FRONT, IMAGE_SIZE, near=0.1).tolist() == [True]
    assert boxes_in_camera_views(box, FRONT, IMAGE_SIZE, near=2.0).tolist() == [False]


def test_nothing_is_seen_without_a_camera_and_no_box_gives_no_mask() -> None:
    no_camera = torch.zeros((0, 4, 4), dtype=torch.float64)
    assert boxes_in_camera_views(corners([AHEAD]), no_camera, IMAGE_SIZE).tolist() == [False]
    assert points_in_camera_views(torch.zeros((2, 3)), no_camera, IMAGE_SIZE).tolist() == [
        False,
        False,
    ]
    assert boxes_in_camera_views(torch.zeros((0, 8, 3)), FRONT, IMAGE_SIZE).shape == (0,)
