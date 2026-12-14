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

"""Tests for the 3D box filters."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.geometry.tests.test_camera_visibility import (
    AHEAD,
    ALONGSIDE,
    ASIDE,
    BEHIND,
    CROSSING,
    IMAGE_SIZE,
    camera,
)
from autoware_ml.transforms.boxes3d.filters import (
    BBoxesAttributeFilter,
    BBoxesCameraVisibleFilter,
    BBoxesIgnoreIndexFilter,
    BBoxesMinPointsFilter,
    BBoxesPhysicalFilter,
    BBoxesRangeFilter,
)

from autoware_ml.types.geometry import Box3DCenterCoordinateType, Box3DFieldIndex, PointFeatureName

POINT_CLOUD_RANGE = [-10.0, -10.0, -2.0, 10.0, 10.0, 4.0]
CLASS_NAMES = ("car", "truck", "pedestrian", "debris")
RULES = [["bicycle", "vehicle_state.parked"], ["motorcycle", "cycle_state.without_rider"]]


def sample(
    label_names: Sequence[str],
    labels: Sequence[int] | None = None,
    centers: Sequence[Sequence[float]] | None = None,
    attributes: Sequence[Sequence[str]] | None = None,
    num_lidar_points: Sequence[int] | None = None,
) -> ModelGTSample:
    """
    Sample carrying one unit box per label name.

    Args:
      label_names: Label name of every box.
      labels: Label index of every box, the box position when omitted.
      centers: Gravity center (x, y, z) of every box, the box position along x when omitted.
      attributes: Attribute names of every box, None when the dataset carries none.
      num_lidar_points: Recorded lidar point count of every box, 10 when omitted.

    Returns:
      ModelGTSample: Sample whose detection boxes carry those labels, centers and attributes.
    """
    count = len(label_names)
    bbox_params = torch.zeros((count, len(Box3DFieldIndex)), dtype=torch.float32)
    bbox_params[:, Box3DFieldIndex.LENGTH : Box3DFieldIndex.YAW] = 1.0
    bbox_params[:, Box3DFieldIndex.X] = torch.arange(count, dtype=torch.float32)
    if centers is not None:
        bbox_params[:, [Box3DFieldIndex.X, Box3DFieldIndex.Y, Box3DFieldIndex.Z]] = torch.tensor(
            centers, dtype=torch.float32
        )
    boxes = LidarBBoxes3D(
        bbox_params=bbox_params,
        bbox_labels=torch.tensor(range(count) if labels is None else labels, dtype=torch.int32),
        bbox_label_names=list(label_names),
        bbox_num_lidar_points=(
            torch.full((count,), 10, dtype=torch.int32)
            if num_lidar_points is None
            else torch.tensor(num_lidar_points, dtype=torch.int32)
        ),
        bbox_instance_ids=torch.arange(count),
        bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
        bbox_attributes=attributes,
    )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=boxes,
        segmentation3d_gt_sample=None,
    )


def test_drops_the_boxes_outside_every_axis_of_the_range() -> None:
    # box_0 is inside, box_1 leaves the range along x, box_2 below z_min, box_3 above z_max.
    # box_4 sits on the boundary and stays.
    result = BBoxesRangeFilter(POINT_CLOUD_RANGE)(
        sample(
            [f"box_{index}" for index in range(5)],
            centers=[
                [0.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [0.0, 0.0, -3.0],
                [0.0, 0.0, 5.0],
                [10.0, -10.0, 4.0],
            ],
        )
    )

    assert result.detection3d_gt_bboxes_3d.bbox_label_names == ["box_0", "box_4"]
    assert result.detection3d_gt_bboxes_3d.bbox_instance_ids.tolist() == [0, 4]


def _with_points(model_gt_sample: ModelGTSample, points: torch.Tensor) -> ModelGTSample:
    feature_names = [PointFeatureName.X, PointFeatureName.Y, PointFeatureName.Z]
    return model_gt_sample._replace(
        point_cloud_data=LiDARPoints(points, feature_names, timestamp=0.0)
    )


@pytest.fixture
def exact_matmul() -> Iterator[None]:
    """Full precision matmuls, the dense reference builds the box corners with them."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def test_point_count_matches_the_dense_inside_test(exact_matmul: None) -> None:
    """
    Input: six random boxes and random points.
    Expected: every count equals the row sum of the dense inside mask.
    """
    torch.manual_seed(0)
    boxes_sample = sample([f"box_{index}" for index in range(6)])
    boxes = boxes_sample.detection3d_gt_bboxes_3d
    boxes.bbox_params[:, Box3DFieldIndex.LENGTH : Box3DFieldIndex.YAW] = torch.rand(6, 3) * 3 + 0.5
    boxes.bbox_params[:, Box3DFieldIndex.YAW] = torch.rand(6) * 6.0 - 3.0
    points = torch.rand(20000, 3) * torch.tensor([12.0, 6.0, 4.0]) - torch.tensor([3.0, 3.0, 2.0])
    expected = boxes.compute_points_in_bboxes(points).sum(dim=1).int()

    assert torch.equal(boxes.count_points_in_bboxes(points), expected)
    assert int(expected.sum()) > 0


def test_min_points_filter_drops_the_boxes_below_the_count() -> None:
    """
    Input: a box holding two points and a box holding one, a minimum of two points.
    Expected: only the box with two points stays.
    """
    boxes_sample = sample(["near", "far"], centers=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    points = torch.tensor([[0.1, 0.0, 0.0], [-0.1, 0.1, 0.0], [5.0, 0.0, 0.0]])

    result = BBoxesMinPointsFilter(min_points=2, bev_range=[-10.0, -10.0, 10.0, 10.0])(
        _with_points(boxes_sample, points)
    )

    assert result.detection3d_gt_bboxes_3d.bbox_label_names == ["near"]


BEV_RANGE = [-10.0, -10.0, 10.0, 10.0]


def test_min_points_filter_reads_the_recorded_counts_without_a_point_cloud() -> None:
    # box_2 sits on the threshold and stays.
    result = BBoxesMinPointsFilter(
        min_points=2, bev_range=BEV_RANGE, use_bbox_num_lidar_points=True
    )(sample(["box_0", "box_1", "box_2", "box_3"], num_lidar_points=[0, 1, 2, 7]))

    boxes = result.detection3d_gt_bboxes_3d
    assert result.point_cloud_data is None
    assert boxes.bbox_label_names == ["box_2", "box_3"]
    assert boxes.bbox_num_lidar_points.tolist() == [2, 7]


def test_min_points_filter_keeps_the_boxes_outside_the_range_whatever_their_recorded_count() -> (
    None
):
    result = BBoxesMinPointsFilter(
        min_points=2, bev_range=BEV_RANGE, use_bbox_num_lidar_points=True
    )(
        sample(
            ["box_0", "box_1"], centers=[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], num_lidar_points=[0, 0]
        )
    )

    assert result.detection3d_gt_bboxes_3d.bbox_label_names == ["box_1"]


def test_min_points_filter_can_drop_every_box() -> None:
    result = BBoxesMinPointsFilter(
        min_points=2, bev_range=BEV_RANGE, use_bbox_num_lidar_points=True
    )(sample(["box_0", "box_1"], num_lidar_points=[0, 1]))

    boxes = result.detection3d_gt_bboxes_3d
    assert len(boxes) == 0
    assert boxes.bbox_params.shape == (0, len(Box3DFieldIndex))
    assert boxes.bbox_labels.shape == (0,)
    assert boxes.bbox_label_names == []
    assert boxes.bbox_num_lidar_points.shape == (0,)


def test_min_points_filter_needs_the_point_cloud_unless_it_reads_the_recorded_counts() -> None:
    with pytest.raises(KeyError, match="point_cloud_data"):
        BBoxesMinPointsFilter(min_points=2, bev_range=BEV_RANGE)(sample(["box_0"]))


def test_ignore_index_filter_drops_only_the_boxes_of_no_trained_class() -> None:
    # A box keeps the fine name it was annotated with, only its label index tells whether a
    # class trains it.
    result = BBoxesIgnoreIndexFilter(ignore_index=-1)(
        sample(
            ["ambulance", "construction_vehicle", "stroller", "pushable_pullable", "bollard"],
            labels=[0, 1, 2, 3, -1],
        )
    )

    assert result.detection3d_gt_bboxes_3d.bbox_label_names == [
        "ambulance",
        "construction_vehicle",
        "stroller",
        "pushable_pullable",
    ]


def test_attribute_filter_drops_only_the_boxes_matching_a_rule() -> None:
    # The parked car keeps its box, the rule names bicycles. The riding motorcycle stays too.
    result = BBoxesAttributeFilter(RULES)(
        sample(
            ["bicycle", "bicycle", "car", "motorcycle", "motorcycle"],
            attributes=[
                ["vehicle_state.parked"],
                ["vehicle_state.moving"],
                ["vehicle_state.parked"],
                ["cycle_state.without_rider", "vehicle_state.parked"],
                ["cycle_state.with_rider"],
            ],
        )
    )

    boxes = result.detection3d_gt_bboxes_3d
    assert boxes.bbox_label_names == ["bicycle", "car", "motorcycle"]
    assert boxes.bbox_params[:, Box3DFieldIndex.X].tolist() == [1.0, 2.0, 4.0]
    assert boxes.bbox_attributes == [
        ["vehicle_state.moving"],
        ["vehicle_state.parked"],
        ["cycle_state.with_rider"],
    ]


def test_attribute_filter_without_rules_keeps_every_box() -> None:
    result = BBoxesAttributeFilter([])(sample(["bicycle"], attributes=[["vehicle_state.parked"]]))

    assert len(result.detection3d_gt_bboxes_3d) == 1


def test_attribute_filter_rejects_boxes_without_attributes() -> None:
    with pytest.raises(ValueError, match="attributes of every box"):
        BBoxesAttributeFilter(RULES)(sample(["bicycle"]))


@pytest.mark.parametrize("rules", [[["bicycle"]], ["bicycle", "vehicle_state.parked"]])
def test_attribute_filter_rejects_a_rule_that_is_not_a_pair(rules: list) -> None:
    with pytest.raises(ValueError, match="pair"):
        BBoxesAttributeFilter(rules)


def boxes_sample(bbox_params: Sequence[Sequence[float]]) -> ModelGTSample:
    """
    Sample carrying boxes with the given parameters, all labelled car.

    Args:
      bbox_params: Parameters of every box, in the order of Box3DFieldIndex.

    Returns:
      ModelGTSample: Sample whose detection boxes carry those parameters.
    """
    count = len(bbox_params)
    boxes = LidarBBoxes3D(
        bbox_params=torch.tensor(bbox_params, dtype=torch.float32).reshape(
            -1, len(Box3DFieldIndex)
        ),
        bbox_labels=torch.tensor(range(count), dtype=torch.int32),
        bbox_label_names=["car"] * count,
        bbox_num_lidar_points=torch.full((count,), 10, dtype=torch.int32),
        bbox_instance_ids=torch.arange(count),
        bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
        bbox_attributes=None,
    )
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=boxes,
        segmentation3d_gt_sample=None,
    )


SANE_BOX = [1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1, 0.5, -0.1, 0.0]


def test_physical_filter_keeps_physically_valid_boxes() -> None:
    result = BBoxesPhysicalFilter()(boxes_sample([SANE_BOX]))

    assert len(result.detection3d_gt_bboxes_3d) == 1


def test_physical_filter_drops_boxes_holding_non_finite_parameters() -> None:
    sample = boxes_sample([SANE_BOX, SANE_BOX, SANE_BOX])
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.X] = float("inf")
    sample.detection3d_gt_bboxes_3d.bbox_params[2, Box3DFieldIndex.YAW] = float("nan")

    result = BBoxesPhysicalFilter()(sample)

    assert result.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0]


def test_physical_filter_drops_boxes_holding_non_positive_dimensions() -> None:
    # The box constructor rejects non-positive dimensions, so the corruption is injected
    # afterwards, the way an in-place augmentation would produce it.
    sample = boxes_sample([SANE_BOX, SANE_BOX, SANE_BOX])
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.WIDTH] = -0.8
    sample.detection3d_gt_bboxes_3d.bbox_params[2, Box3DFieldIndex.HEIGHT] = 0.0

    result = BBoxesPhysicalFilter()(sample)

    assert result.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0]


def test_physical_filter_bounds_the_ground_plane_speed_not_its_components() -> None:
    result = BBoxesPhysicalFilter()(
        boxes_sample(
            [
                # Norm is about 143 m/s, under the bound, even though vx alone is near it.
                [4.0, 4.0, 0.5, 4.5, 1.9, 1.4, 0.3, 140.0, 30.0, 0.0],
                # Both components are under the bound but the norm is about 170 m/s.
                [1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1, 120.0, 120.0, 0.0],
            ]
        )
    )

    assert result.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0]


def test_physical_filter_ignores_the_vertical_velocity_in_the_speed_bound() -> None:
    result = BBoxesPhysicalFilter()(
        boxes_sample([[1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1, 0.5, -0.1, 1000.0]])
    )

    assert len(result.detection3d_gt_bboxes_3d) == 1


def test_physical_filter_keeps_a_box_sitting_exactly_on_the_speed_bound() -> None:
    result = BBoxesPhysicalFilter(max_absolute_speed=150.0)(
        boxes_sample([[1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1, 150.0, 0.0, 0.0]])
    )

    assert len(result.detection3d_gt_bboxes_3d) == 1


def test_physical_filter_honours_a_configured_speed_bound() -> None:
    result = BBoxesPhysicalFilter(max_absolute_speed=30.0)(
        boxes_sample([[1.0, 2.0, 3.0, 4.0, 1.5, 1.7, 0.1, 40.0, 0.0, 0.0]])
    )

    assert len(result.detection3d_gt_bboxes_3d) == 0


def test_physical_filter_leaves_empty_boxes_untouched() -> None:
    sample = boxes_sample([])

    result = BBoxesPhysicalFilter()(sample)

    assert len(result.detection3d_gt_bboxes_3d) == 0


def test_physical_filter_zeroes_a_non_finite_velocity_and_keeps_the_box_by_default() -> None:
    # The records store a non finite velocity for a box whose velocity is not annotated, which
    # means the box stands still, so it is served at rest rather than dropped.
    sample = boxes_sample([SANE_BOX, SANE_BOX, SANE_BOX])
    sample.detection3d_gt_bboxes_3d.bbox_params[0, Box3DFieldIndex.VELOCITY_X] = float("nan")
    sample.detection3d_gt_bboxes_3d.bbox_params[0, Box3DFieldIndex.VELOCITY_Y] = float("nan")
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.VELOCITY_Z] = float("inf")

    result = BBoxesPhysicalFilter()(sample)

    boxes = result.detection3d_gt_bboxes_3d
    assert boxes.bbox_labels.tolist() == [0, 1, 2]
    assert boxes.bbox_params[0, Box3DFieldIndex.VELOCITY_X :].tolist() == [0.0, 0.0, 0.0]
    assert boxes.bbox_params[1, Box3DFieldIndex.VELOCITY_X :].tolist() == pytest.approx(
        [0.5, -0.1, 0.0]
    )
    # A finite velocity is left alone.
    assert boxes.bbox_params[2, Box3DFieldIndex.VELOCITY_X :].tolist() == pytest.approx(
        [0.5, -0.1, 0.0]
    )


def test_physical_filter_drops_a_non_finite_velocity_when_zeroing_is_off() -> None:
    sample = boxes_sample([SANE_BOX, SANE_BOX])
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.VELOCITY_X] = float("nan")

    result = BBoxesPhysicalFilter(zero_non_finite_velocity=False)(sample)

    assert result.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0]


def test_physical_filter_zeroing_the_velocity_does_not_rescue_a_non_finite_geometry() -> None:
    sample = boxes_sample([SANE_BOX, SANE_BOX])
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.VELOCITY_X] = float("nan")
    sample.detection3d_gt_bboxes_3d.bbox_params[1, Box3DFieldIndex.X] = float("inf")

    result = BBoxesPhysicalFilter()(sample)

    assert result.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0]


def _with_cameras(model_gt_sample: ModelGTSample, lidar2images: torch.Tensor) -> ModelGTSample:
    """The sample with black images of IMAGE_SIZE the given matrices project into."""
    num_cameras = lidar2images.shape[0]
    height, width = IMAGE_SIZE
    identity = torch.eye(4).repeat(num_cameras, 1, 1)
    images = BaseImages(
        images=torch.zeros(num_cameras, 3, height, width),
        timestamps=torch.zeros(num_cameras, dtype=torch.float64),
        camera_intrinsics=torch.eye(3).repeat(num_cameras, 1, 1),
        camera_names=[f"camera{index}" for index in range(num_cameras)],
        lidar2images=lidar2images.float(),
        lidar2cams=identity.clone(),
        distortion_models=["plumb_bob"] * num_cameras,
        distortion_coefficients=[torch.zeros(5) for _ in range(num_cameras)],
        augmented_camera_intrinsics=torch.eye(3).repeat(num_cameras, 1, 1),
        image_augmentation_matrices=identity.clone(),
    )
    return model_gt_sample._replace(camera_image_data=images)


def _camera_boxes_sample(boxes: Sequence[Sequence[float]]) -> ModelGTSample:
    """Sample carrying resting boxes given as [cx, cy, cz, dx, dy, dz, yaw]."""
    return boxes_sample([list(box) + [0.0, 0.0, 0.0] for box in boxes])


def test_camera_visible_filter_drops_the_boxes_no_camera_sees() -> None:
    model_gt_sample = _with_cameras(
        _camera_boxes_sample([AHEAD, BEHIND, ASIDE, CROSSING, ALONGSIDE]), camera()[None]
    )
    filtered = BBoxesCameraVisibleFilter()(model_gt_sample)
    # The boxes filling the image without a corner in it stay
    assert filtered.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0, 3, 4]


def test_camera_visible_filter_keeps_a_box_any_camera_sees() -> None:
    cameras = torch.stack([camera(), camera(yaw=torch.pi)])
    model_gt_sample = _with_cameras(_camera_boxes_sample([AHEAD, BEHIND, ASIDE]), cameras)
    filtered = BBoxesCameraVisibleFilter()(model_gt_sample)
    assert filtered.detection3d_gt_bboxes_3d.bbox_labels.tolist() == [0, 1]


def test_camera_visible_filter_can_drop_every_box_and_leaves_no_box_untouched() -> None:
    model_gt_sample = _with_cameras(_camera_boxes_sample([BEHIND]), camera()[None])
    filtered = BBoxesCameraVisibleFilter()(model_gt_sample)
    assert len(filtered.detection3d_gt_bboxes_3d) == 0
    assert len(BBoxesCameraVisibleFilter()(filtered).detection3d_gt_bboxes_3d) == 0


def test_camera_visible_filter_needs_the_images() -> None:
    with pytest.raises(KeyError, match="camera_image_data"):
        BBoxesCameraVisibleFilter()(_camera_boxes_sample([AHEAD]))


def test_camera_visible_filter_rejects_a_near_plane_at_the_camera() -> None:
    with pytest.raises(ValueError, match="near"):
        BBoxesCameraVisibleFilter(near=0.0)
