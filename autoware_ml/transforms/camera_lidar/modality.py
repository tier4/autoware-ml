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

"""Masking of a whole sensor modality of a sample.

A camera-LiDAR model is tested for a missing sensor by masking the input of that sensor: the
weights stay as they are and the ground truth is untouched, apart from the segmentation labels
of removed points. The transform masks the LiDAR points, the images of chosen cameras, or both.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.transforms.base import BaseTransform


class PointMasking(StrEnum):
    """
    What happens to the LiDAR points of a sample.

    Attributes:
      KEEP: The points stay as they are.
      ZERO: Every feature of every point is set to zero. The number of points is kept, so
        every point sits at the sensor origin with zero intensity.
      REMOVE: Every point is removed and the sample holds an empty point cloud. The
        segmentation labels of the points go with them, so the segmentation metrics count
        no point of the sample.
    """

    KEEP = "keep"
    ZERO = "zero"
    REMOVE = "remove"


class MaskSensorModalities(BaseTransform):
    """Mask the LiDAR points, the images of chosen cameras, or both.

    A masked camera keeps its calibration and its place in the camera order, only its pixels
    turn zero, which is a black image as long as no mean and standard deviation normalization
    runs before the transform.

    Masking the points also zeroes the ``depth_maps`` of the cameras, since they are LiDAR
    points projected onto the images. For that the transform has to run after the transform
    that builds them; placed before it, the depth maps would be built from the masked points.

    The two point maskings are not the same input to a model. Zeroed points all sit at the
    sensor origin, so a voxel encoder still receives points. An empty point cloud is what a
    dead sensor delivers, but a sparse encoder may reject it.

    The ground truth is left untouched: a missing sensor does not change what is in the scene.
    The one exception is removing the points, which removes their segmentation labels too, since
    each label belongs to a point.
    """

    def __init__(
        self,
        point_masking: str = PointMasking.KEEP,
        masked_camera_names: Sequence[str] = (),
        mask_all_cameras: bool = False,
        probability: float | None = None,
    ) -> None:
        """Initialize the MaskSensorModalities transform.

        Args:
            point_masking: What happens to the LiDAR points, a value of
                :class:`PointMasking`: ``keep``, ``zero`` or ``remove``.
            masked_camera_names: Names of the cameras whose images are set to zero, a list
                even for one camera. A name the sample does not hold raises.
            mask_all_cameras: Whether the images of every camera are set to zero, whatever
                their names.
            probability: Probability of applying the transform, None to always apply it.

        Raises:
            ValueError: If ``mask_all_cameras`` is set together with ``masked_camera_names``,
                or ``masked_camera_names`` is a single string.
        """
        super().__init__(probability=probability)
        self.point_masking = PointMasking(point_masking)
        if isinstance(masked_camera_names, str):
            raise ValueError(
                f"masked_camera_names takes a list of names, got {masked_camera_names!r}."
            )
        self.masked_camera_names = tuple(masked_camera_names)
        self.mask_all_cameras = mask_all_cameras
        if self.mask_all_cameras and self.masked_camera_names:
            raise ValueError(
                "mask_all_cameras already masks every camera, leave masked_camera_names empty."
            )
        required_keys = []
        if self.point_masking is not PointMasking.KEEP:
            required_keys.append("point_cloud_data")
        if self.mask_all_cameras or self.masked_camera_names:
            required_keys.append("camera_image_data")
        self._required_keys = required_keys

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Mask the configured sensor inputs of the sample.

        Args:
            model_gt_sample: ModelGTSample instance holding the inputs to mask.

        Returns:
            Updated ModelGTSample instance. The point cloud is masked in place.
        """
        model_gt_sample = self.mask_points(model_gt_sample)
        return self.mask_cameras(model_gt_sample)

    def mask_points(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Mask the LiDAR points and the depth maps built from them.

        Args:
            model_gt_sample: ModelGTSample instance, with a point cloud unless the points
                are kept.

        Returns:
            The sample with its points zeroed, or removed together with their segmentation
            labels, and the depth maps of its cameras zeroed when it carries any.
        """
        if self.point_masking is PointMasking.KEEP:
            return model_gt_sample
        # This is checked in the _validate_required_keys()
        point_cloud_data: BasePoints = (
            model_gt_sample.point_cloud_data  # type: ignore[reportOptionalMemberAccess]
        )
        if self.point_masking is PointMasking.ZERO:
            point_cloud_data.points.zero_()
        else:
            keep_none = torch.zeros(
                len(point_cloud_data), dtype=torch.bool, device=point_cloud_data.device
            )
            model_gt_sample = model_gt_sample.keep_points(keep_none)

        camera_image_data = model_gt_sample.camera_image_data
        if camera_image_data is None or camera_image_data.depth_maps is None:
            return model_gt_sample
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(
                    update={"depth_maps": torch.zeros_like(camera_image_data.depth_maps)}
                )
            )
        )

    def mask_cameras(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Set the images of the masked cameras to zero.

        Args:
            model_gt_sample: ModelGTSample instance, with camera images unless no camera is
                masked.

        Returns:
            The sample with the images of the masked cameras zeroed.

        Raises:
            ValueError: If a masked camera name is not among the cameras of the sample.
        """
        if not self.mask_all_cameras and not self.masked_camera_names:
            return model_gt_sample
        # This is checked in the _validate_required_keys()
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportOptionalMemberAccess]
        )
        camera_names = list(camera_image_data.camera_names)
        unknown = [name for name in self.masked_camera_names if name not in camera_names]
        if unknown:
            raise ValueError(
                f"{self.__class__.__name__}: the sample has no camera(s) {unknown}, it holds "
                f"{camera_names}."
            )
        masked = torch.tensor(
            [self.mask_all_cameras or name in self.masked_camera_names for name in camera_names],
            dtype=torch.bool,
        )
        images = camera_image_data.images.clone()
        images[masked] = 0.0
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(update={"images": images})
            )
        )
