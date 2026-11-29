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

"""Lidar depth and intensity channels drawn on the device, inside the training step."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.preprocessing.data_preprocessor_modules import DataPreprocessorModule


class LidarCameraFusionPreprocessor(DataPreprocessorModule):
    """Device counterpart of ``LidarCameraFusion`` for undistorted images.

    Drawing the lidar channels is most of the cost of a calibration status sample in the data
    loader. This module draws them after the batch has reached the device instead: it projects
    the points of every sample into each of its cameras with ``lidar2cams`` and the per-sample
    augmented intrinsics, drops the points behind the camera, beyond ``max_depth`` or whose ray
    from the camera crosses the ego box, paints a ``(2 * dilation_size + 1)`` square patch per
    point with the closest point on top, and stores ``depth / max_depth`` and the intensity
    clipped to unit range in ``image_data.depth_maps``. Every camera of the batch is painted in
    one pass.

    It follows ``LidarCameraFusion`` step by step, in float64, so the channels match it pixel for
    pixel: the camera of the ego occlusion is placed as ``LidarCameraFusion`` with the matching
    ``occlusion_from_drawing_transform`` places it, with the drawing extrinsics or with the
    misalignment noise of the batch removed, and the camera centers and ego boxes are computed
    with NumPy as there. Training and evaluation batches each have their own setting. Where two
    points of exactly the same depth paint the same pixel, the brighter one wins instead of the
    one the CPU sort happens to put last. The images must be undistorted: no lens distortion is
    applied.

    A batch whose images already carry depth maps, drawn by ``LidarCameraFusion`` in the data
    pipeline, passes unchanged.
    """

    def __init__(
        self,
        *,
        max_depth: float = 128.0,
        dilation_size: int = 1,
        ego_box: Sequence[float] | None = None,
        occlusion_adjust_margin: float = 0.01,
        occlusion_from_drawing_transform: bool = False,
        eval_occlusion_from_drawing_transform: bool = False,
        intensity_column: int = 3,
    ) -> None:
        """Initialize the preprocessor.

        Args:
            max_depth: Maximum depth of the drawn points in meters.
            dilation_size: Half size of the square patch painted around every point.
            ego_box: Ego vehicle box ``[x_min, y_min, z_min, x_max, y_max, z_max]`` in the lidar
                frame used to drop occluded points, ``None`` to keep every point.
            occlusion_adjust_margin: Distance in meters kept between a camera lying inside the
                ego box and the box wall moved behind it.
            occlusion_from_drawing_transform: For training batches, place the camera of the ego
                occlusion with the drawing extrinsics ``lidar2cams`` instead of removing the
                misalignment noise first, as ``LidarCameraFusion`` does with this option.
            eval_occlusion_from_drawing_transform: The same for evaluation batches. ``False``
                reproduces the standard test pipeline.
            intensity_column: Column of the intensity in the points of the batch.

        Raises:
            ValueError: If ``ego_box`` does not hold six values or a bound is not positive.
        """
        if ego_box is not None and len(ego_box) != 6:
            raise ValueError(f"ego_box must hold six values, got {len(ego_box)}")
        if max_depth <= 0.0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")
        if dilation_size < 0:
            raise ValueError(f"dilation_size must be >= 0, got {dilation_size}")
        self.max_depth = max_depth
        self.dilation_size = dilation_size
        self.ego_box = None if ego_box is None else tuple(float(value) for value in ego_box)
        self.occlusion_adjust_margin = occlusion_adjust_margin
        self.occlusion_from_drawing_transform = occlusion_from_drawing_transform
        self.eval_occlusion_from_drawing_transform = eval_occlusion_from_drawing_transform
        self.intensity_column = intensity_column

    def __call__(self, batch: ModelBatchInputs, *, is_training: bool) -> ModelBatchInputs:
        """Draw the lidar channels of every camera of the batch.

        Args:
            batch: Model inputs holding the images, their calibration and the points.
            is_training: Whether the batch is a training batch; selects the occlusion setting.

        Returns:
            The inputs with ``image_data.depth_maps`` filled in.

        Raises:
            ValueError: If the batch carries no points.
        """
        image_data = batch.image_data
        if image_data is None or image_data.depth_maps is not None:
            return batch
        point_batch = batch.multi_task_gt_batch.point_cloud_gt_batch
        if point_batch is None:
            raise ValueError("Drawing the lidar channels needs the points of the batch.")
        intrinsics = (
            image_data.sample_augmented_intrinsics
            if image_data.sample_augmented_intrinsics is not None
            else image_data.augmented_camera_intrinsics()
        )
        from_drawing = (
            self.occlusion_from_drawing_transform
            if is_training
            else self.eval_occlusion_from_drawing_transform
        )
        depth_maps = self.render_batch(
            points=point_batch.points,
            batch_indices=point_batch.batch_indices,
            lidar2cams=image_data.lidar2cams,
            intrinsics=intrinsics,
            noises=None if from_drawing else image_data.noises,
            image_size=(int(image_data.images.shape[-2]), int(image_data.images.shape[-1])),
        )
        return batch.model_copy(
            update={"image_data": image_data._replace(depth_maps=depth_maps.to(image_data.images))}
        )

    def camera_frames(
        self, lidar2cams: Tensor, noises: Tensor | None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Camera center and ego box of every camera, computed with NumPy as the CPU fusion does.

        Args:
            lidar2cams: ``(num_cameras, 4, 4)`` drawing extrinsics.
            noises: ``(num_cameras, 4, 4)`` noise to remove before placing the camera, ``None``
                to place it with the drawing extrinsics.

        Returns:
            Camera centers ``(num_cameras, 3)`` and the lower and upper ego box corners
            ``(num_cameras, 3)`` each, moved behind a camera that lies inside the box.
        """
        transforms = lidar2cams.detach().cpu().numpy().astype(np.float64)
        noise_values = None if noises is None else noises.detach().cpu().numpy().astype(np.float64)
        centers, lows, highs = [], [], []
        for index, transform in enumerate(transforms):
            if noise_values is not None:
                transform = np.linalg.inv(noise_values[index]) @ transform
            center = -transform[:3, :3].T @ transform[:3, 3]
            centers.append(center)
            if self.ego_box is None:
                lows.append(np.zeros(3))
                highs.append(np.zeros(3))
                continue
            low = np.array(self.ego_box[:3], dtype=np.float64)
            high = np.array(self.ego_box[3:], dtype=np.float64)
            if np.all(center >= low) and np.all(center <= high):
                for axis in range(2):
                    if center[axis] - low[axis] < high[axis] - center[axis]:
                        low[axis] = center[axis] + self.occlusion_adjust_margin
                    else:
                        high[axis] = center[axis] - self.occlusion_adjust_margin
            lows.append(low)
            highs.append(high)
        return np.stack(centers), np.stack(lows), np.stack(highs)

    def render_batch(
        self,
        *,
        points: Tensor,
        batch_indices: Tensor,
        lidar2cams: Tensor,
        intrinsics: Tensor,
        noises: Tensor | None,
        image_size: tuple[int, int],
    ) -> Tensor:
        """Draw the depth and intensity channels of every camera of a batch.

        Args:
            points: ``(num_points, num_features)`` points of the batch, sample after sample.
            batch_indices: ``(num_points,)`` sample of every point.
            lidar2cams: ``(batch_size, num_cameras, 4, 4)`` drawing extrinsics.
            intrinsics: ``(batch_size, num_cameras, 3, 3)`` augmented intrinsics.
            noises: ``(batch_size, num_cameras, 4, 4)`` noise removed to place the camera of the
                ego occlusion, ``None`` to place it with ``lidar2cams``.
            image_size: Height and width of the channels.

        Returns:
            ``(batch_size, num_cameras, 2, height, width)`` float32 depth and intensity channels.
        """
        height, width = image_size
        batch_size, num_cameras = lidar2cams.shape[:2]
        device = points.device
        num_pixels = height * width
        flat_transforms = lidar2cams.reshape(-1, 4, 4)
        centers, lows, highs = self.camera_frames(
            flat_transforms, None if noises is None else noises.reshape(-1, 4, 4)
        )
        centers_t = torch.from_numpy(centers).to(device)
        lows_t = torch.from_numpy(lows).to(device)
        highs_t = torch.from_numpy(highs).to(device)
        transforms = flat_transforms.to(torch.float64)
        matrices = intrinsics.reshape(-1, 3, 3).to(torch.float64)
        counts = torch.bincount(batch_indices.to(torch.int64), minlength=batch_size).tolist()
        starts = np.concatenate([[0], np.cumsum(counts)]).tolist()
        xyz_all = points[:, :3].to(torch.float64)
        intensity_all = points[:, self.intensity_column].to(torch.float32)

        pixel_indices, pixel_depths, pixel_intensities, valid_masks = [], [], [], []
        for pair in range(batch_size * num_cameras):
            sample = pair // num_cameras
            xyz = xyz_all[starts[sample] : starts[sample + 1]]
            keep = torch.ones(xyz.shape[0], dtype=torch.bool, device=device)
            if self.ego_box is not None:
                keep = ~self.ego_occlusion_mask(xyz, centers_t[pair], lows_t[pair], highs_t[pair])
            transform = transforms[pair]
            points_cam = xyz @ transform[:3, :3].T + transform[:3, 3]
            depths = points_cam[:, 2]
            # cv2.projectPoints with an identity pose and no distortion: x * (1 / z), then K
            inverse = 1.0 / depths
            normalized = torch.stack(
                [points_cam[:, 0] * inverse, points_cam[:, 1] * inverse, torch.ones_like(inverse)],
                dim=1,
            )
            pixels = normalized @ matrices[pair].T
            u = pixels[:, 0] / pixels[:, 2]
            v = pixels[:, 1] / pixels[:, 2]
            valid = (
                keep & (depths > 0.0) & (depths < self.max_depth)
                & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
            )  # fmt: skip
            rows = torch.where(valid, v, 0.0).to(torch.int32).to(torch.int64)
            cols = torch.where(valid, u, 0.0).to(torch.int32).to(torch.int64)
            pixel_indices.append(pair * num_pixels + rows * width + cols)
            pixel_depths.append(depths)
            pixel_intensities.append(intensity_all[starts[sample] : starts[sample + 1]])
            valid_masks.append(valid)

        valid = torch.cat(valid_masks)
        center_index = torch.cat(pixel_indices)[valid]
        depths = torch.cat(pixel_depths)[valid]
        intensities = torch.cat(pixel_intensities)[valid]
        pair_of = center_index // num_pixels
        rows = (center_index % num_pixels) // width
        cols = center_index % width
        offsets = torch.arange(-self.dilation_size, self.dilation_size + 1, device=device)
        patch_rows = rows[:, None] + offsets.repeat_interleave(len(offsets))[None]
        patch_cols = cols[:, None] + offsets.repeat(len(offsets))[None]
        in_bounds = (
            (patch_rows >= 0) & (patch_rows < height) & (patch_cols >= 0) & (patch_cols < width)
        )
        flat = (pair_of[:, None] * num_pixels + patch_rows * width + patch_cols)[in_bounds]
        patch_depths = depths[:, None].expand(-1, patch_rows.shape[1])[in_bounds]
        patch_intensities = intensities[:, None].expand(-1, patch_rows.shape[1])[in_bounds]

        total = batch_size * num_cameras * num_pixels
        nearest = torch.full((total,), float("inf"), dtype=torch.float64, device=device)
        nearest.scatter_reduce_(0, flat, patch_depths, reduce="amin", include_self=True)
        touched = torch.isfinite(nearest)
        winners = patch_depths == nearest[flat]
        brightest = torch.full((total,), -1.0, dtype=torch.float32, device=device)
        brightest.scatter_reduce_(
            0,
            flat[winners],
            patch_intensities[winners].clamp(0.0, 1.0),
            reduce="amax",
            include_self=True,
        )
        channels = torch.zeros((2, total), dtype=torch.float32, device=device)
        channels[0, touched] = (nearest[touched] / self.max_depth).to(torch.float32)
        channels[1, touched] = brightest[touched]
        return channels.view(2, batch_size, num_cameras, height, width).permute(1, 2, 0, 3, 4)

    @staticmethod
    def ego_occlusion_mask(xyz: Tensor, center: Tensor, low: Tensor, high: Tensor) -> Tensor:
        """Mark the points whose ray from the camera crosses the ego box (``LidarCameraFusion``)."""
        rays = xyz - center
        t_near = (low - center) / rays
        t_far = (high - center) / rays
        t_enter = torch.minimum(t_near, t_far).amax(dim=1)
        t_exit = torch.maximum(t_near, t_far).amin(dim=1)
        hits = (t_enter <= t_exit) & (t_exit >= 0.0)
        return hits & (t_enter < 0.999)
