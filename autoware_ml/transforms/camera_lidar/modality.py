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

"""Masking of the lidars and cameras of a sample.

A camera-LiDAR model is tested for a missing sensor by masking the input of that sensor: the
weights stay as they are and the ground truth is untouched, apart from the segmentation labels
of removed points. Applied with a probability, the same transform drops sensors in training.
The transform masks chosen lidars, chosen cameras, or both.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from jaxtyping import Bool
import torch
from torch import Tensor

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.transforms.base import BaseTransform


class LidarMasking(StrEnum):
    """
    What happens to the points of a masked lidar.

    Attributes:
      ZERO: Every feature of every point is set to zero. The number of points is kept, so
        every point sits at the sensor origin with zero intensity.
      REMOVE: The points are removed. Their segmentation labels go with them, so the
        segmentation metrics count none of them.
    """

    ZERO = "zero"
    REMOVE = "remove"


class MaskSensorModalities(BaseTransform):
    """Mask the points of chosen lidars, the images of chosen cameras, or both.

    A lidar is named by the channel of the sample's point cloud (``LIDAR_TOP`` on nuScenes,
    ``LIDAR_CONCAT`` for the merged cloud of a T4 dataset), which masks every point, or by
    the channel of one source of a merged cloud (``LIDAR_LEFT``), which masks the points that
    source measured. A source name needs the loaders to run with ``load_lidar_sources``.

    A masked camera keeps its calibration and its place in the camera order, only its pixels
    turn zero, which is a black image as long as no mean and standard deviation normalization
    runs before the transform.

    The ``depth_maps`` of the cameras are the LiDAR points that ``LiDARDepthSparseTransform``
    projects onto the images. Masking every lidar zeroes the depth maps, so
    ``MaskSensorModalities`` can run after ``LiDARDepthSparseTransform``. Masking some lidars
    needs ``MaskSensorModalities`` to run before ``LiDARDepthSparseTransform``, so the depth
    maps are built from the points that are left; if the depth maps are already built,
    ``MaskSensorModalities`` raises. Mask some lidars with ``remove`` then:
    ``LiDARDepthSparseTransform`` would project a zeroed point too, at the lidar origin.

    The two lidar maskings are not the same input to a model. Zeroed points all sit at the
    sensor origin, so a voxel encoder still receives points. An empty point cloud is what a
    dead sensor delivers, but a sparse encoder may reject it.

    The ground truth is left untouched: a missing sensor does not change what is in the scene.
    The one exception is removing points, which removes their segmentation labels too, since
    each label belongs to a point.
    """

    def __init__(
        self,
        masked_lidar_names: Sequence[str] = (),
        mask_all_lidars: bool = False,
        lidar_masking: str = LidarMasking.ZERO,
        masked_camera_names: Sequence[str] = (),
        mask_all_cameras: bool = False,
        probability: float | None = None,
    ) -> None:
        """Initialize the MaskSensorModalities transform.

        Args:
            masked_lidar_names: Channel names of the lidars whose points are masked, a list even
                for one lidar: the channel of the whole point cloud, or of sources of a merged
                cloud. A name the sample does not hold raises.
            mask_all_lidars: Whether every point is masked, whatever lidar measured it. It
                replaces ``masked_lidar_names``, which must then stay empty.
            lidar_masking: What happens to the masked points, a value of
                :class:`LidarMasking`: ``zero`` or ``remove``.
            masked_camera_names: Names of the cameras whose images are set to zero, a list
                even for one camera. A name the sample does not hold raises.
            mask_all_cameras: Whether the images of every camera are set to zero, whatever
                their names. It replaces ``masked_camera_names``, which must then stay empty.
            probability: Probability of applying the transform, None to always apply it.

        Raises:
            ValueError: If ``mask_all_lidars`` is set together with ``masked_lidar_names`` or
                ``mask_all_cameras`` together with ``masked_camera_names``, a list of names is
                a single string, or ``lidar_masking`` is no :class:`LidarMasking`.
        """
        super().__init__(probability=probability)
        self.masked_lidar_names = self._names("masked_lidar_names", masked_lidar_names)
        self.mask_all_lidars = mask_all_lidars
        self.lidar_masking = LidarMasking(lidar_masking)
        self.masked_camera_names = self._names("masked_camera_names", masked_camera_names)
        self.mask_all_cameras = mask_all_cameras
        if self.mask_all_lidars and self.masked_lidar_names:
            raise ValueError(
                "mask_all_lidars already masks every lidar, leave masked_lidar_names empty."
            )
        if self.mask_all_cameras and self.masked_camera_names:
            raise ValueError(
                "mask_all_cameras already masks every camera, leave masked_camera_names empty."
            )
        required_keys = []
        if self.masks_lidars:
            required_keys.append("point_cloud_data")
        if self.mask_all_cameras or self.masked_camera_names:
            required_keys.append("camera_image_data")
        self._required_keys = required_keys

    @staticmethod
    def _names(argument: str, names: Sequence[str]) -> tuple[str, ...]:
        """Check a list of sensor names.

        Args:
            argument: Name of the argument, for the error message.
            names: The configured names.

        Returns:
            The names as a tuple.

        Raises:
            ValueError: If the names are a single string, which a list override without
                brackets gives.
        """
        if isinstance(names, str):
            raise ValueError(f"{argument} takes a list of names, got {names!r}.")
        return tuple(names)

    @property
    def masks_lidars(self) -> bool:
        """Whether the transform masks the points of any lidar."""
        return self.mask_all_lidars or bool(self.masked_lidar_names)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Mask the configured sensor inputs of the sample.

        Args:
            model_gt_sample: ModelGTSample instance holding the inputs to mask.

        Returns:
            Updated ModelGTSample instance. The point cloud is masked in place.
        """
        model_gt_sample = self.mask_lidars(model_gt_sample)
        return self.mask_cameras(model_gt_sample)

    def masked_points(
        self, model_gt_sample: ModelGTSample
    ) -> tuple[Bool[Tensor, " num_points"], bool]:
        """Select the points of the masked lidars.

        Args:
            model_gt_sample: ModelGTSample instance with a point cloud.

        Returns:
            True for every masked point, and whether every lidar of the sample is masked.

        Raises:
            ValueError: If a name is neither the channel of the point cloud nor a source of it,
                or names a source of points that carry no source.
        """
        # This is checked in the _validate_required_keys()
        point_cloud_data: BasePoints = (
            model_gt_sample.point_cloud_data  # type: ignore[reportOptionalMemberAccess]
        )
        everything = torch.ones(
            len(point_cloud_data), dtype=torch.bool, device=point_cloud_data.device
        )
        frames = model_gt_sample.lidar_point_cloud_samples
        channel_name = frames[0].channel_name if frames else None
        if self.mask_all_lidars or channel_name in self.masked_lidar_names:
            return everything, True
        if point_cloud_data.source_indices is None:
            raise ValueError(
                f"{self.__class__.__name__}: the point cloud is the lidar {channel_name} and "
                f"carries no lidar source, so it has no lidar {list(self.masked_lidar_names)}. "
                "Mask a source of a merged cloud with load_lidar_sources set on the loaders."
            )
        unknown = [
            name for name in self.masked_lidar_names if name not in point_cloud_data.source_names
        ]
        if unknown:
            raise ValueError(
                f"{self.__class__.__name__}: the sample has no lidar(s) {unknown}, its point "
                f"cloud is {channel_name} with the sources {list(point_cloud_data.source_names)}."
            )
        every_source = set(self.masked_lidar_names) >= set(point_cloud_data.source_names)
        return point_cloud_data.source_mask(self.masked_lidar_names), every_source

    def mask_lidars(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Mask the points of the masked lidars and the depth maps built from them.

        Args:
            model_gt_sample: ModelGTSample instance, with a point cloud unless no lidar is
                masked.

        Returns:
            The sample with the masked points zeroed, or removed together with their
            segmentation labels, and the depth maps of its cameras zeroed when every lidar is
            masked.

        Raises:
            ValueError: If only some lidars are masked while the cameras carry depth maps,
                which were built from every lidar.
        """
        if not self.masks_lidars:
            return model_gt_sample
        masked, every_lidar = self.masked_points(model_gt_sample)
        camera_image_data = model_gt_sample.camera_image_data
        has_depth_maps = camera_image_data is not None and camera_image_data.depth_maps is not None
        if has_depth_maps and not every_lidar:
            raise ValueError(
                f"{self.__class__.__name__}: the depth maps were built from every lidar, so "
                f"masking {list(self.masked_lidar_names)} alone would leave their points in "
                "them. Run MaskSensorModalities before LiDARDepthSparseTransform."
            )
        # This is checked in the _validate_required_keys()
        point_cloud_data: BasePoints = (
            model_gt_sample.point_cloud_data  # type: ignore[reportOptionalMemberAccess]
        )
        if self.lidar_masking is LidarMasking.ZERO:
            point_cloud_data.points[masked] = 0.0
        else:
            model_gt_sample = model_gt_sample.keep_points(~masked)

        if not has_depth_maps:
            return model_gt_sample
        camera_image_data = model_gt_sample.camera_image_data
        return model_gt_sample._replace(
            camera_image_data=BaseImages.model_validate(
                camera_image_data.model_copy(  # type: ignore[union-attr]
                    update={
                        "depth_maps": torch.zeros_like(
                            camera_image_data.depth_maps  # type: ignore[union-attr]
                        )
                    }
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
