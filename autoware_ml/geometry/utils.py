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

"""
This script provides utility functions for geometric operations, particularly for 3D bounding boxes
and related transformations.
The code is modified from:
https://github.com/open-mmlab/mmdetection3d/blob/main/mmdet3d/structures/bbox_3d/utils.py
"""

import numpy as np
from jaxtyping import Float, Float32
from torch import Tensor
import torch

from autoware_ml.types.spatial import RotationAxis


def create_axis_rotation_matrices(
    angles: Float32[Tensor, " num_angles"],
    axis: RotationAxis,
    clockwise: bool = False,
) -> Float32[Tensor, "num_angles 3 3"]:
    """
    Create a 3D rotation matrix for a given angle and axis.

    Args:
        angles (Float32[Tensor, "num_angles"]): The angles of rotation in radians.
        axis (RotationAxis): The axis of rotation (X, Y, or Z).
        clockwise (bool): Whether the rotation is clockwise. Defaults to False.

    Returns:
        Float32[Tensor, "num_angles 3 3"]: A Nx3x3 rotation matrix.
    """
    rot_sin = torch.sin(angles)
    rot_cos = torch.cos(angles)
    ones = torch.ones_like(rot_cos)
    zeros = torch.zeros_like(rot_cos)

    if axis == RotationAxis.X:
        rot_mat_T = torch.stack(
            [
                torch.stack([ones, zeros, zeros]),
                torch.stack([zeros, rot_cos, -rot_sin]),
                torch.stack([zeros, rot_sin, rot_cos]),
            ]
        )
    elif axis == RotationAxis.Y:
        rot_mat_T = torch.stack(
            [
                torch.stack([rot_cos, zeros, rot_sin]),
                torch.stack([zeros, ones, zeros]),
                torch.stack([-rot_sin, zeros, rot_cos]),
            ]
        )
    elif axis == RotationAxis.Z:
        rot_mat_T = torch.stack(
            [
                torch.stack([rot_cos, -rot_sin, zeros]),
                torch.stack([rot_sin, rot_cos, zeros]),
                torch.stack([zeros, zeros, ones]),
            ]
        )
    else:
        raise ValueError(f"Axis should be one of {list(RotationAxis)}, but got {axis}")

    rot_mat_T = rot_mat_T.permute(2, 0, 1).contiguous()  # Change the shape to (num_angles, 3, 3)
    if clockwise:
        rot_mat_T = rot_mat_T.transpose(1, 2)
    return rot_mat_T


def rotate_points_3d(
    points: Float32[Tensor, "batch_size number_of_points 3"],
    rotation_matrices: Float32[Tensor, "batch_size 3 3"],
) -> Float32[Tensor, "batch_size number_of_points 3"]:
    """Rotate points by angles according to axis.

    Args:
        points (Float32[Tensor, "batch_size number_of_points 3"]): Points with shape (N, M, 3).
        rotation_matrices (Float32[Tensor, "batch_size 3 3"]): Rotation matrices to use.

    Returns:
        Float32[Tensor, "batch_size number_of_points 3"]: Rotated points with shape (N, M, 3).
    """
    if points.dim() != 3:
        raise ValueError(
            f"Points should be a 3D tensor with shape (Batch_size, number of points, 3), but got {points.shape}"
        )

    rotation_matrices = rotation_matrices.permute(
        1, 2, 0
    ).contiguous()  # Change shape to (3, 3, batch_size)
    # Apply the rotation matrix as R @ point (points are stored as rows, so contract
    # over the matrix column index j): out[a, i, k] = sum_j R_a[k, j] * point[a, i, j].
    points_new = torch.einsum("aij,kja->aik", points, rotation_matrices)
    return points_new


def points_in_rotated_box(coord: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Boolean mask of the points inside one oriented 3D box.

    ``cz`` is the box's gravity center, so the height bound keeps ground from a lower
    level and returns from an object above out of the box.

    Args:
        coord: Point coordinates of shape ``(N, 3+)``, only xyz is read.
        box: Box row ``[cx, cy, cz, dx, dy, dz, yaw, ...]``.

    Returns:
        Boolean mask of shape ``(N,)``, True for a point inside the box.
    """
    center = np.asarray(box[:3], dtype=np.float64)
    half = np.asarray(box[3:6], dtype=np.float64) / 2.0
    yaw = float(box[6])
    offset = np.asarray(coord[:, :3], dtype=np.float64) - center
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    local_x = offset[:, 0] * cos_yaw + offset[:, 1] * sin_yaw
    local_y = -offset[:, 0] * sin_yaw + offset[:, 1] * cos_yaw
    return (
        (np.abs(local_x) <= half[0])
        & (np.abs(local_y) <= half[1])
        & (np.abs(offset[:, 2]) <= half[2])
    )


def transform_points(
    points: Float[Tensor, "*#batch 3"], matrix: Float[Tensor, "*#batch 4 4"]
) -> Float[Tensor, "*#batch 3"]:
    """Apply 4x4 transforms to 3D points.

    Args:
        points: Points ``(..., 3)``.
        matrix: Transforms ``(..., 4, 4)``, their leading dims broadcast against the points.

    Returns:
        The transformed points ``(..., 3)``.
    """
    # Elementwise products, since a float32 matmul follows the global precision, TF32 on CUDA.
    homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
    return (matrix * homogeneous.unsqueeze(-2)).sum(-1)[..., :3]


def uniform_scale(matrix: Float[Tensor, "4 4"]) -> Float[Tensor, ""]:
    """Scale of a transform made of a rotation, a flip, a uniform scale and a translation.

    The linear part may deviate from a scaled orthogonal matrix by 1e-4 of the squared scale.

    Args:
        matrix: Homogeneous transform ``(4, 4)``.

    Returns:
        The scale of the transform, a scalar tensor.

    Raises:
        ValueError: If the matrix is not homogeneous or its linear part shears or scales the
            axes differently, which would leave sizes, headings and velocities undefined.
    """
    tolerance = 1e-4
    linear = matrix[:3, :3]
    gram = linear @ linear.T
    squared_scale = gram.diagonal().mean()
    identity = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=matrix.dtype, device=matrix.device)
    if not (
        squared_scale > 0
        and torch.allclose(gram, squared_scale * identity, rtol=0.0, atol=tolerance * squared_scale)
        and torch.allclose(matrix[3], bottom, rtol=0.0, atol=tolerance)
    ):
        raise ValueError(
            f"The transform must be a rotation, a flip, a uniform scale and a translation, got "
            f"{matrix.tolist()}."
        )
    return squared_scale.sqrt()
