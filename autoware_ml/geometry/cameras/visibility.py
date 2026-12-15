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

"""Which boxes the cameras of a frame see."""

from __future__ import annotations

from jaxtyping import Bool, Float
import torch
from torch import Tensor

# Distance in meters of the near plane from the camera center
DEFAULT_NEAR = 0.1


def outside_camera_planes(
    points: Float[Tensor, "*shape 3"],
    lidar2images: Float[Tensor, "num_cameras 4 4"],
    image_size: tuple[int, int],
    near: float = DEFAULT_NEAR,
    pixel_offset: float = 0.0,
) -> Bool[Tensor, "num_cameras *shape 5"]:
    """Tell on which side of the five planes of every camera the points lie.

    A camera sees the volume bounded by five planes: the near plane in front of it and the four
    planes through its center and the edges of the image. A lidar to image matrix maps a point to
    ``(u, v, depth)`` with the pixel at ``(u / depth, v / depth)``, so the pixel bound
    ``u / depth <= width`` is the plane ``u <= width * depth``. The tests here read the planes and
    never divide by the depth, so a point beside or behind a camera is on a definite side of every
    plane where its pixel would be far off or mirrored.

    The image spans ``[0, size]`` in pixels by default, as it does for the 2D boxes projected from
    the 3D boxes (:mod:`autoware_ml.transforms.camera.annotations2d`). A ``pixel_offset`` moves the
    span to ``[-pixel_offset, size - pixel_offset]``: 0.5 is the span of an image whose pixel
    centers sit on the integer pixel coordinates, the one the frustum of
    :class:`~autoware_ml.models.detection3d.view_transforms.depth_lss.DepthLSSTransform` covers,
    which runs from pixel 0 to pixel ``size - 1``. The span is closed: a point on a plane is inside.
    The projection is a pinhole projection that ignores the distortion coefficients, so the images
    must be undistorted.

    The two spans along the width of an image 4 pixels wide, and five boxes in front of the
    camera, each drawn as the extent of its eight corners along ``u``. The height behaves the
    same way::

        u in pixels             -0.5 0         1         2         3    3.5  4
                                :    |         |         |         |    :    |
        pixel_offset 0               [---------------------------------------]
        pixel_offset 0.5        [---------------------------------------]

        box A              AAAA :    |                                  :    |
        box B                   :BBBB|                                  :    |
        box C                   :  CCCCCCC                              :    |
        box D                   :    |                                  :DDDD|
        box E                   :    |                                  :    | EEEE

    ==== ================================== ================== ====================
    Box  Extent                             ``pixel_offset=0`` ``pixel_offset=0.5``
    ==== ================================== ================== ====================
    A    left of both spans                 filtered out       filtered out
    B    between pixel -0.5 and pixel 0     filtered out       kept
    C    across pixel 0                     kept               kept
    D    between pixel 3.5 and pixel 4      kept               filtered out
    E    right of both spans                filtered out       filtered out
    ==== ================================== ================== ====================

    :func:`boxes_in_camera_views` filters a box out only when all its corners are outside the
    same plane, so C, which reaches into both spans, is kept either way. B and D are the boxes
    the offset decides: 0.5 keeps the half pixel left of pixel 0 and gives up the half pixel
    right of pixel ``size - 0.5``.

    Args:
        points: Points in the lidar frame.
        lidar2images: Lidar frame to pixel matrices of the cameras.
        image_size: ``(height, width)`` of the images.
        near: Distance in meters of the near plane from the camera center.
        pixel_offset: Offset in pixels of the image span, which is
            ``[-pixel_offset, size - pixel_offset]``.

    Returns:
        Whether every point is on the outer side of the near, left, right, top and bottom
        plane of every camera, in that order.
    """
    height, width = image_size
    # In double precision, so that a point at a plane falls on the same side whatever the
    # precision of the caller: the product of single precision values rounds some onto the plane
    points = points.to(torch.float64)
    lidar2images = lidar2images.to(points)
    num_cameras = lidar2images.shape[0]
    rotations = lidar2images[:, :3, :3]  # (num_cameras, 3, 3)
    translations = lidar2images[:, :3, 3]  # (num_cameras, 3)

    # Every camera maps every point: rotation @ point + translation
    flat_points = points.reshape(-1, 3)  # (num_points, 3)
    projected = flat_points @ rotations.transpose(1, 2) + translations[:, None, :]
    projected = projected.reshape((num_cameras,) + points.shape)  # (num_cameras, *shape, 3)
    u, v, depth = projected.unbind(dim=-1)

    # The pixel of a point is (u / depth, v / depth) and the image spans [low, high] pixels
    # along an axis. Each pixel bound is multiplied by the depth instead of dividing u and v by
    # it: "u / depth < low" becomes "u < low * depth".
    # The two agree in front of the camera. Behind it the division would mirror the point back
    # into the image, and on the camera plane it would divide by zero.
    low = -pixel_offset
    right, bottom = width - pixel_offset, height - pixel_offset
    return torch.stack(
        [
            depth < near,  # nearer than the near plane, or behind the camera
            u < low * depth,  # left of the image
            u > right * depth,  # right of the image
            v < low * depth,  # above the image
            v > bottom * depth,  # below the image
        ],
        dim=-1,
    )


def boxes_in_camera_views(
    corners: Float[Tensor, "num_boxes 8 3"],
    lidar2images: Float[Tensor, "num_cameras 4 4"],
    image_size: tuple[int, int],
    near: float = DEFAULT_NEAR,
    pixel_offset: float = 0.0,
) -> Bool[Tensor, " num_boxes"]:
    """Mark the boxes at least one camera can see a part of.

    A camera does not see a box when one of its five planes has all eight corners on its outer
    side: a box is the solid between its corners, so then the whole box is on that side. A box
    no plane rejects counts as seen. No corner has to be inside the image: a bus alongside the
    vehicle, whose side fills the image while its corners lie behind the camera and far off
    to the side, is seen. A box in view is therefore never missed. The test is generous the
    other way: a box past a corner of the viewing volume, outside two planes at once without
    being wholly outside either, counts as seen too.

    The test is a pinhole test that ignores the distortion coefficients, so it holds for
    undistorted images: near the border of a distorted image a visible box can lie outside a
    side plane.

    Args:
        corners: The eight corners of every box in the lidar frame.
        lidar2images: Lidar frame to pixel matrices of the cameras.
        image_size: ``(height, width)`` of the images.
        near: Distance in meters of the near plane from the camera center.
        pixel_offset: Offset in pixels of the image span, which is
            ``[-pixel_offset, size - pixel_offset]``.

    Returns:
        Whether a camera sees every box, false for every box when there is no camera.
    """
    outside = outside_camera_planes(
        corners, lidar2images, image_size, near, pixel_offset
    )  # (V, N, 8, 5)
    rejected = outside.all(dim=2).any(dim=-1)  # (V, N)
    return (~rejected).any(dim=0)
