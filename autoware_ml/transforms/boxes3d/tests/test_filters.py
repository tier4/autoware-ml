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
from autoware_ml.geometry.points.lidar_points import LiDARPoints
from autoware_ml.transforms.boxes3d.filters import (
    BBoxesAttributeFilter,
    BBoxesCameraVisibleFilter,
    BBoxesIgnoreIndexFilter,
    BBoxesMinPointsFilter,
    BBoxesPhysicalFilter,
    BBoxesRangeFilter,
)
from autoware_ml.transforms.camera.tests.pinhole_camera_test_case import PinholeCameraTestCase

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


class TestBBoxesCameraVisibleFilter(PinholeCameraTestCase):
    """Tests of the filter of the boxes no camera of the sample sees.

    The cameras sit at the lidar origin with a focal length of 100 pixels and a 50 x 100
    image, so a camera sees half the depth to either side and a quarter of it up and down.
    """

    HEIGHT, WIDTH = 50, 100

    # A camera looking along the lidar -x axis: image right is lidar y, image down is lidar -z
    LIDAR2CAM_BACKWARD = torch.tensor(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )

    # Box rows [x, y, z, l, w, h, yaw]
    AHEAD = [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    BEHIND = [-10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    ASIDE = [10.0, 20.0, 0.0, 4.0, 2.0, 1.5, 0.0]
    # A 30 m long, 3 m tall wall crossing 5 m ahead: it fills the image, every corner is outside
    CROSSING = [5.0, 0.0, 0.0, 2.5, 30.0, 3.0, 0.0]
    # The same wall parked along the vehicle, from 15 m behind the camera to 15 m ahead of it
    ALONGSIDE = [0.0, 2.0, 0.0, 30.0, 2.5, 3.0, 0.0]

    def camera_sample(
        self, rows: Sequence[Sequence[float]], lidar2cams: Sequence[torch.Tensor] | None = None
    ) -> ModelGTSample:
        """Sample of the boxes and the images of the cameras, the front camera by default."""
        cameras = [self.LIDAR2CAM_FORWARD] if lidar2cams is None else lidar2cams
        images = self.build_pinhole_images(cameras, width=self.WIDTH, height=self.HEIGHT)
        boxes = self.build_boxes(rows, labels=list(range(len(rows))))
        return self.build_sample(images)._replace(detection3d_gt_bboxes_3d=boxes)

    def kept(self, model_gt_sample: ModelGTSample) -> list[int]:
        """Labels of the boxes of the sample, the row of every box it was built from."""
        return model_gt_sample.detection3d_gt_bboxes_3d.bbox_labels.tolist()

    def test_drops_the_boxes_no_camera_sees(self) -> None:
        """
        Input: a front camera and five boxes: a car ahead, a car behind, a car 20 m to the
        left, a wall crossing ahead and the same wall along the vehicle.
        Expected: the car ahead and the two walls stay, which fill the image without a corner
        in it, and the cars behind and to the left are dropped.
        """
        model_gt_sample = self.camera_sample(
            [self.AHEAD, self.BEHIND, self.ASIDE, self.CROSSING, self.ALONGSIDE]
        )

        filtered = BBoxesCameraVisibleFilter()(model_gt_sample)

        self.assertEqual(self.kept(filtered), [0, 3, 4])

    def test_keeps_a_box_any_camera_sees(self) -> None:
        """
        Input: a front and a rear camera and three cars: ahead, behind and 20 m to the left.
        Expected: the cars ahead and behind stay, each seen by one camera, and the car to the
        left is dropped.
        """
        model_gt_sample = self.camera_sample(
            [self.AHEAD, self.BEHIND, self.ASIDE],
            [self.LIDAR2CAM_FORWARD, self.LIDAR2CAM_BACKWARD],
        )

        filtered = BBoxesCameraVisibleFilter()(model_gt_sample)

        self.assertEqual(self.kept(filtered), [0, 1])

    def test_reads_the_height_and_the_width_of_the_images_in_that_order(self) -> None:
        """
        Input: a front camera with a 50 x 100 image and two small boxes 10 m ahead: one 4 m to
        the right, inside the width of the image alone, and one 4 m up, outside its height
        but inside a height of 100.
        Expected: the box to the right stays and the box above is dropped.
        """
        model_gt_sample = self.camera_sample(
            [[10.0, -4.0, 0.0, 0.2, 0.2, 0.2, 0.0], [10.0, 0.0, 4.0, 0.2, 0.2, 0.2, 0.0]]
        )

        filtered = BBoxesCameraVisibleFilter()(model_gt_sample)

        self.assertEqual(self.kept(filtered), [0])

    def test_the_near_plane_of_the_filter_cuts_what_is_closer(self) -> None:
        """
        Input: a front camera, a small box 1 m ahead of it and a car 10 m ahead, filtered with
        the default near plane and with the near plane at 2 m.
        Expected: both boxes stay by default, and the box 1 m ahead is dropped with the near
        plane at 2 m.
        """
        rows = [[1.0, 0.0, 0.0, 0.5, 0.2, 0.2, 0.0], self.AHEAD]

        by_default = BBoxesCameraVisibleFilter()(self.camera_sample(rows))
        with_far_near_plane = BBoxesCameraVisibleFilter(near=2.0)(self.camera_sample(rows))

        self.assertEqual(self.kept(by_default), [0, 1])
        self.assertEqual(self.kept(with_far_near_plane), [1])

    def test_the_pixel_offset_of_the_filter_moves_the_image_span(self) -> None:
        """
        Input: a front camera, a car 10 m ahead and a small box 10 m ahead whose corners all
        project less than half a pixel left of the ``[0, size]`` image, filtered with the
        default span and with a pixel offset of 0.5.
        Expected: the small box is dropped by default and stays with the offset, the car
        stays in both.
        """
        rows = [self.AHEAD, [10.0, 5.025, 0.0, 0.01, 0.03, 0.2, 0.0]]

        by_default = BBoxesCameraVisibleFilter()(self.camera_sample(rows))
        with_offset = BBoxesCameraVisibleFilter(pixel_offset=0.5)(self.camera_sample(rows))

        self.assertEqual(self.kept(by_default), [0])
        self.assertEqual(self.kept(with_offset), [0, 1])

    def test_can_drop_every_box_and_leaves_no_box_untouched(self) -> None:
        """
        Input: a front camera and a car behind it, filtered twice.
        Expected: the first pass drops the only box, and the second pass returns the sample
        without boxes as it is.
        """
        filtered = BBoxesCameraVisibleFilter()(self.camera_sample([self.BEHIND]))

        self.assertEqual(len(filtered.detection3d_gt_bboxes_3d), 0)
        self.assertEqual(len(BBoxesCameraVisibleFilter()(filtered).detection3d_gt_bboxes_3d), 0)

    def test_needs_the_images(self) -> None:
        """
        Input: a sample with a box and no images.
        Expected: a KeyError naming ``camera_image_data``.
        """
        model_gt_sample = self.camera_sample([self.AHEAD])._replace(camera_image_data=None)

        with self.assertRaisesRegex(KeyError, "camera_image_data"):
            BBoxesCameraVisibleFilter()(model_gt_sample)

    def test_rejects_a_near_plane_that_is_not_in_front_of_the_camera(self) -> None:
        """
        Input: a near plane at the camera, one behind it and one that is not a number.
        Expected: a ValueError naming ``near`` for each.
        """
        for near in (0.0, -0.1, float("nan")):
            with self.subTest(near=near):
                with self.assertRaisesRegex(ValueError, "near"):
                    BBoxesCameraVisibleFilter(near=near)
