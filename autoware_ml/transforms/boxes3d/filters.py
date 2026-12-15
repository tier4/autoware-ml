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
Filters of the 3D bounding boxes of a sample, by class, attribute, range, point count and
camera coverage.
The code is modified based on
https://github.com/open-mmlab/mmdetection3d/blob/main/mmdet3d/datasets/transforms/transforms_3d.py.
"""

from collections.abc import Sequence
import math

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.points.base_points import BasePoints
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.geometry.cameras.visibility import DEFAULT_NEAR, boxes_in_camera_views
from autoware_ml.transforms.base import BaseTransform
from autoware_ml.types.geometry import Box3DFieldIndex


def parse_exclusion_rules(rules: Sequence[Sequence[str]]) -> frozenset[tuple[str, str]]:
    """
    Read box exclusion rules as class and attribute pairs.

    Args:
      rules: Exclusion rules, each a [class_name, attribute] pair.

    Returns:
      frozenset[tuple[str, str]]: The rules as (class_name, attribute) pairs.

    Raises:
      ValueError: If a rule is not a pair.
    """
    for index, rule in enumerate(rules):
        if isinstance(rule, str) or len(rule) != 2:
            raise ValueError(
                f"Exclusion rule {index} must be a [class_name, attribute] pair, got {rule!r}."
            )
    return frozenset((str(rule[0]), str(rule[1])) for rule in rules)


class BBoxesMinPointsFilter(BaseTransform):
    """Filter 3D bounding boxes by minimum number of points and distance of bboxes.

    The points of a box are counted in the loaded point cloud, or, with
    ``use_bbox_num_lidar_points``, read from the count the database stores with every box: the
    count the detection metrics filter by (``min_num_points``), available to the pipelines that
    load no point cloud (camera-only models).
    """

    def __init__(
        self,
        min_points: int,
        bev_range: Sequence[float],
        use_bbox_num_lidar_points: bool = False,
    ) -> None:
        """
        Initialize the BBoxesMinPointsFilter transform.

        Args:
            min_points (int): The minimum number of points required for a bounding box to be
                kept.
            bev_range (Sequence[float]): The BEV range ([x_min, y_min, x_max, y_max]) of the
                bounding boxes the minimum number of points applies to.
            use_bbox_num_lidar_points (bool): Whether to read the lidar point count the database
                stores with every box instead of counting the points of the loaded point cloud.
                Defaults to False.
        """
        super().__init__(probability=None)
        self.min_points = min_points
        self.bev_range = torch.tensor(bev_range, dtype=torch.float32)
        self.use_bbox_num_lidar_points = use_bbox_num_lidar_points
        self._required_keys = (
            ["detection3d_gt_bboxes_3d"]
            if use_bbox_num_lidar_points
            else ["detection3d_gt_bboxes_3d", "point_cloud_data"]
        )

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes in range that hold fewer than ``min_points`` points."""
        # This is checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        if not len(detection3d_gt_bboxes_3d):
            return model_gt_sample

        if self.use_bbox_num_lidar_points:
            num_points = detection3d_gt_bboxes_3d.bbox_num_lidar_points
        else:
            num_points = self._compute_num_points(model_gt_sample, detection3d_gt_bboxes_3d)

        in_range = detection3d_gt_bboxes_3d.in_range_bev(self.bev_range)
        # Boxes outside the range are kept whatever their point count
        keep_bboxes_mask = (num_points >= self.min_points) | ~in_range
        detection3d_gt_bboxes_3d.remove_bboxes(keep_bboxes_mask)
        return model_gt_sample

    @staticmethod
    def _compute_num_points(
        model_gt_sample: ModelGTSample, detection3d_gt_bboxes_3d: BaseBBoxes3D
    ) -> torch.Tensor:
        """Count the points of the loaded point cloud in every box."""
        # This is checked in the _validate_required_keys()
        point_cloud_data: BasePoints = (
            model_gt_sample.point_cloud_data  # type: ignore[reportOptionalMemberAccess]
        )
        return detection3d_gt_bboxes_3d.count_points_in_bboxes(points=point_cloud_data.coords)


class BBoxesRangeFilter(BaseTransform):
    """Filter 3D bounding boxes whose center lies outside the point cloud range."""

    _required_keys = ["detection3d_gt_bboxes_3d"]

    def __init__(
        self,
        point_cloud_range: Sequence[float],
    ) -> None:
        """
        Initialize the BBoxesRangeFilter transform.

        Args:
            point_cloud_range (Sequence[float]): The range ([x_min, y_min, z_min, x_max, y_max,
                z_max]) the bounding box centers have to lie in.
        """
        super().__init__(probability=None)
        self.point_cloud_range = torch.tensor(point_cloud_range, dtype=torch.float32)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes whose center lies outside the point cloud range."""
        # This is checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        if not len(detection3d_gt_bboxes_3d):
            return model_gt_sample

        in_range_masks = detection3d_gt_bboxes_3d.in_range_3d(self.point_cloud_range)
        detection3d_gt_bboxes_3d.remove_bboxes(in_range_masks)

        return model_gt_sample


class BBoxesCameraVisibleFilter(BaseTransform):
    """Drop the 3D bounding boxes no camera of the sample can see.

    A vehicle whose cameras leave a sector uncovered (no rear camera, for example) gives a
    camera model nothing to detect an object there with. A box is kept when a part of it is
    inside the viewing volume of a camera, see
    :func:`~autoware_ml.geometry.cameras.visibility.boxes_in_camera_views`: a box in view is
    never dropped, however close or long it is, and the test knows nothing of occlusion.

    The test is a pinhole test through ``lidar2images`` that ignores the distortion
    coefficients, so the images must be undistorted.

    The filter reads the projection and the size of the images as they are when it runs, so it
    belongs after every transform that changes either: the resize, crop, flip, rotation and
    padding of the images, the rotation, scaling and translation of the scene, and a
    perturbation of the calibration. A box that projects only onto the padding of an image
    counts as seen.
    """

    _required_keys = ["detection3d_gt_bboxes_3d", "camera_image_data"]

    def __init__(self, near: float = DEFAULT_NEAR, pixel_offset: float = 0.0) -> None:
        """Initialize the BBoxesCameraVisibleFilter transform.

        Args:
            near: Distance in meters of the near plane from the camera center. A part of a box
                nearer to the camera than this is not seen.
            pixel_offset: Offset of the image span, which is
                ``[-pixel_offset, size - pixel_offset]``, in pixels of the images as they are
                when the filter runs. Pick the convention of what reads the images. The
                default 0.0 puts the pixel centers at the half pixel coordinates, the span of
                the 2D boxes of ``LoadAnnotations2DFromBoxes3D``. 0.5 puts them at the integer
                pixel coordinates, the convention of ``DepthLSSTransform``, whose frustum
                samples run from pixel 0 to pixel ``size - 1``.
        """
        super().__init__(probability=None)
        # A NaN would switch the planes off, and an infinite value would drop every box
        if not (math.isfinite(near) and near > 0.0):
            raise ValueError("near must be finite and > 0.")
        if not math.isfinite(pixel_offset):
            raise ValueError("pixel_offset must be finite.")
        self.near = float(near)
        self.pixel_offset = float(pixel_offset)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes outside the viewing volume of every camera."""
        # These are checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        camera_image_data: BaseImages = (
            model_gt_sample.camera_image_data  # type: ignore[reportAssignmentType]
        )
        if not len(detection3d_gt_bboxes_3d):
            return model_gt_sample

        height, width = camera_image_data.images.shape[-2:]
        visible_masks = boxes_in_camera_views(
            detection3d_gt_bboxes_3d.corners,
            camera_image_data.lidar2images,
            (int(height), int(width)),
            self.near,
            self.pixel_offset,
        )
        detection3d_gt_bboxes_3d.remove_bboxes(visible_masks)
        return model_gt_sample


class BBoxesIgnoreIndexFilter(BaseTransform):
    """Drop the 3D bounding boxes of no trained class.

    A box whose label the taxonomy does not train carries the ignore index. It stays in the
    sample until this filter, so the transforms before it still see every annotated object.
    """

    _required_keys = ["detection3d_gt_bboxes_3d"]

    def __init__(self, ignore_index: int) -> None:
        """Initialize the BBoxesIgnoreIndexFilter transform.

        Args:
            ignore_index: Label index of the boxes of no trained class.
        """
        super().__init__(probability=None)
        self.ignore_index = ignore_index

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the 3D bounding boxes labelled with the ignore index."""
        # This is checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        if not len(detection3d_gt_bboxes_3d):
            return model_gt_sample

        labels = detection3d_gt_bboxes_3d.bbox_labels.to(torch.int64)
        bboxes_to_keep_mask = labels != self.ignore_index

        # TODO(Kok Seang): Consider to make it immutable and return a new instance
        # instead of modifying in place.
        detection3d_gt_bboxes_3d.remove_bboxes(bboxes_to_keep_mask)
        return model_gt_sample


class BBoxesAttributeFilter(BaseTransform):
    """
    Drop the 3D bounding boxes whose class and attributes match an exclusion rule.

    Some annotated objects are not detection targets, for example a parked bicycle or a
    motorcycle without a rider. A rule names a class and an attribute. Boxes of that class with
    that attribute are removed, so they are neither trained on nor scored.
    """

    _required_keys = ["detection3d_gt_bboxes_3d"]

    def __init__(self, filter_attributes: Sequence[Sequence[str]]) -> None:
        """
        Initialize the BBoxesAttributeFilter transform.

        Args:
          filter_attributes: Exclusion rules, each a pair of class name and attribute name.
        """
        super().__init__(probability=None)
        self.filter_attributes = parse_exclusion_rules(filter_attributes)

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Drop the boxes matching an exclusion rule."""
        # This is checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = (
            model_gt_sample.detection3d_gt_bboxes_3d  # type: ignore[reportOptionalMemberAccess]
        )
        if not len(detection3d_gt_bboxes_3d) or not self.filter_attributes:
            return model_gt_sample

        bbox_attributes = detection3d_gt_bboxes_3d.bbox_attributes
        if bbox_attributes is None:
            raise ValueError(
                "The attribute filter needs the attributes of every box, the dataset served none."
            )

        bboxes_to_keep_mask = torch.tensor(
            [
                not any(
                    (label_name, attribute) in self.filter_attributes for attribute in attributes
                )
                for label_name, attributes in zip(
                    detection3d_gt_bboxes_3d.bbox_label_names, bbox_attributes, strict=True
                )
            ],
            dtype=torch.bool,
        )
        detection3d_gt_bboxes_3d.remove_bboxes(bboxes_to_keep_mask)
        return model_gt_sample


class BBoxesPhysicalFilter(BaseTransform):
    """Remove 3D bounding boxes that cannot become a valid training target.

    A physically invalid box is not a geometry outlier, it is pipeline garbage that would
    poison the regression losses: non-finite box parameters, non-positive dimensions (the
    box size targets are log-encoded, so a zero or negative extent is not representable),
    or a ground-plane speed beyond the physical bound (the velocity is never range-filtered
    downstream, so an absurd speed silently explodes the velocity loss).

    A non-finite velocity is the exception: the records store one for a box whose velocity is
    not annotated, which means the box stands still rather than that it is garbage. By default
    such a velocity is set to zero and the box is kept. With ``zero_non_finite_velocity`` off,
    it is dropped like any other non-finite parameter.

    Note that the bbox parameters are already float32 here, so a float64 value that overflows
    the float32 cast has become non-finite by this point and is still caught.
    """

    _required_keys = ["detection3d_gt_bboxes_3d"]

    def __init__(
        self,
        max_absolute_speed: float = 150.0,  # m/s, 540 km/h
        zero_non_finite_velocity: bool = True,
    ) -> None:
        """
        Initialize the BBoxesPhysicalFilter transform.

        Args:
            max_absolute_speed (float): The maximum ground-plane speed, in m/s, that a bounding
                box may carry before it is considered non-physical. Defaults to 150.0 m/s
            zero_non_finite_velocity (bool): Whether a non-finite velocity component is set to
                0.0 before the checks, so a box without an annotated velocity is kept at rest.
                When False, such a box is dropped as non-finite. Defaults to True.
        """
        super().__init__(probability=None)
        self.max_absolute_speed = max_absolute_speed
        self.zero_non_finite_velocity = zero_non_finite_velocity

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Remove non-physical 3D bounding boxes."""
        # This is checked in the _validate_required_keys()
        detection3d_gt_bboxes_3d: BaseBBoxes3D = model_gt_sample.detection3d_gt_bboxes_3d
        if not len(detection3d_gt_bboxes_3d):
            return model_gt_sample

        if self.zero_non_finite_velocity:
            # The velocity columns are a view of the parameters, so the write lands in the boxes.
            velocity = detection3d_gt_bboxes_3d.bbox_params[:, Box3DFieldIndex.VELOCITY_X :]
            velocity[~torch.isfinite(velocity)] = 0.0

        is_finite_mask = torch.isfinite(detection3d_gt_bboxes_3d.bbox_params).all(dim=1)
        has_positive_dims_mask = (detection3d_gt_bboxes_3d.dims > 0.0).all(dim=1)
        # Only the ground-plane velocity is bounded.
        is_speed_physical_mask = (
            torch.linalg.norm(detection3d_gt_bboxes_3d.velocity[:, :2], dim=1)
            <= self.max_absolute_speed
        )

        keep_bboxes_mask = is_finite_mask & has_positive_dims_mask & is_speed_physical_mask
        detection3d_gt_bboxes_3d.remove_bboxes(keep_bboxes_mask)
        return model_gt_sample
