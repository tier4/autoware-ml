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

"""Tests for the region-filter axis: lanelet parsing, membership, and suite use."""

from __future__ import annotations

import unittest

import numpy as np
import pytest
import shapely
import torch
from shapely.geometry import Point, Polygon

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.frame_count import FrameCount as Det3DFrameCount
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.filters import CollisionFilter, CorridorFilter, RegionFilter
from autoware_ml.metrics.geometry.lanelet import (
    LaneletMap,
    LaneletMapProvider,
    T4LaneletMapResolver,
    load_lanelet_speeds,
    load_region_polygons,
)
from autoware_ml.metrics.geometry.reachability import ReachabilityParams, VehicleGeometry
from autoware_ml.metrics.segmentation3d.accuracy import Accuracy
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tests.conftest import (
    STUB_MAP_PATH,
    serve_lanelet_map,
    stubbed_lanelet_map_loader,
)
from autoware_ml.metrics.report import MetricKey
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.eval_output import Detection3DEvalFrame, Segmentation3DEvalFrame
from autoware_ml.metrics.tests.eval_output_fixtures import (
    AddedFrameCounter,
    RawPointsReader,
    detection_eval_output,
    detection_frame,
    empty_prediction,
    frame_meta,
    prediction,
    segmentation_eval_output,
    segmentation_frame,
)

# Ego body in vehicle description terms, measured from the rear axle: 2.0 m wide,
# 3.79 m ahead of the reference point and 1.1 m behind it.
EGO = VehicleGeometry(
    wheel_base=2.79,
    front_overhang=1.0,
    rear_overhang=1.1,
    wheel_tread=1.64,
    left_overhang=0.18,
    right_overhang=0.18,
    max_steer_angle=0.64,
)

_MINI_OSM = """<?xml version='1.0'?>
<osm>
  <node id='1'><tag k='local_x' v='0'/><tag k='local_y' v='0'/></node>
  <node id='2'><tag k='local_x' v='10'/><tag k='local_y' v='0'/></node>
  <node id='3'><tag k='local_x' v='0'/><tag k='local_y' v='4'/></node>
  <node id='4'><tag k='local_x' v='10'/><tag k='local_y' v='4'/></node>
  <node id='5'><tag k='local_x' v='0'/><tag k='local_y' v='5'/></node>
  <node id='6'><tag k='local_x' v='10'/><tag k='local_y' v='5'/></node>
  <node id='7'><tag k='local_x' v='0'/><tag k='local_y' v='7'/></node>
  <node id='8'><tag k='local_x' v='10'/><tag k='local_y' v='7'/></node>
  <way id='100'><nd ref='1'/><nd ref='2'/></way>
  <way id='101'><nd ref='3'/><nd ref='4'/></way>
  <way id='102'><nd ref='5'/><nd ref='6'/></way>
  <way id='103'><nd ref='7'/><nd ref='8'/></way>
  <relation id='200'>
    <member type='way' ref='101' role='left'/>
    <member type='way' ref='100' role='right'/>
    <tag k='type' v='lanelet'/><tag k='subtype' v='road'/><tag k='speed_limit' v='36'/>
  </relation>
  <relation id='201'>
    <member type='way' ref='103' role='left'/>
    <member type='way' ref='102' role='right'/>
    <tag k='type' v='lanelet'/><tag k='subtype' v='walkway'/>
  </relation>
</osm>
"""


def _region_filter(region: list[str], lanelet_map: LaneletMap, **kwargs) -> RegionFilter:
    """A region filter over frames whose map path is ``STUB_MAP_PATH`` serving ``lanelet_map``."""
    serve_lanelet_map(lanelet_map)
    return RegionFilter(region, **kwargs)


def _collision_filter(lanelet_map: LaneletMap, **kwargs) -> CollisionFilter:
    """A collision filter over frames whose map path is ``STUB_MAP_PATH`` serving ``lanelet_map``."""
    serve_lanelet_map(lanelet_map)
    return CollisionFilter(**kwargs)


def _road_map() -> LaneletMap:
    # A rectangular road region covering x in [0, 50], y in [-10, 10] (map frame).
    return LaneletMap({"road": [Polygon([(0, -10), (50, -10), (50, 10), (0, 10)])]})


def test_load_region_polygons_keys_lanelets_by_subtype(tmp_path) -> None:
    path = tmp_path / "map.osm"
    path.write_text(_MINI_OSM)

    regions = load_region_polygons(str(path))

    assert regions["road"], "expected road lanelet polygons"
    assert regions["walkway"], "expected walkway lanelet polygons"
    assert all(polygon.is_valid for polygon in regions["road"] + regions["walkway"])


def test_region_filter_membership() -> None:
    region_filter = _region_filter(["road"], _road_map())
    xyz = np.array([[10.0, 0.0, 0.0], [100.0, 0.0, 0.0]])  # inside road, off-road
    keep = region_filter.keep_points(xyz, frame_meta(STUB_MAP_PATH))
    assert keep.tolist() == [True, False]


def test_region_filter_box_footprint_any_overlap() -> None:
    # Road strip y in [-3, 3]. A box centered at y=4 (off road) but 4 m wide
    # overhangs onto the road: center-in-region drops it, footprint any-overlap
    # keeps it. A box at y=8 is fully off the road and dropped.
    region_filter = _region_filter(["road"], _narrow_road_map())
    meta = frame_meta(STUB_MAP_PATH)
    boxes = np.array(
        [
            [10.0, 4.0, 0.0, 4.0, 4.0, 1.5, 0.0, 0.0, 0.0],  # y in [2, 6], overlaps road
            [10.0, 8.0, 0.0, 4.0, 4.0, 1.5, 0.0, 0.0, 0.0],  # footprint y in [6, 10] -> off road
        ]
    )
    assert region_filter.keep_boxes(boxes, meta).tolist() == [True, False]


def _narrow_road_map() -> LaneletMap:
    # A road strip x in [0, 50], y in [-3, 3] (map frame) to exercise the road overlap.
    return LaneletMap({"road": [Polygon([(0, -3), (50, -3), (50, 3), (0, 3)])]})


def test_collision_filter_keeps_forward_reachable_on_road() -> None:
    # The collision area is the ego reachable region (curvature-bounded, clipped
    # to the road): a point ahead on the centerline is kept, one on the road but
    # past the horizon, or off the road altogether, is dropped.
    collision_filter = _collision_filter(
        _road_map(),
        vehicle=EGO,
        region=["road"],
        max_speed_mps=10.0,
        params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
    )
    meta = frame_meta(STUB_MAP_PATH)
    xyz = np.array(
        [
            [10.0, 0.0, 0.0],  # ahead on the centerline, reachable -> keep
            [48.0, 0.0, 0.0],  # on the road but past 10 m/s * 4 s of reach -> drop
            [-10.0, 0.0, 0.0],  # the road starts at x = 0, so this is off it -> drop
            [100.0, 0.0, 0.0],  # off the road (x > 50) -> drop
        ]
    )
    assert collision_filter.keep_points(xyz, meta).tolist() == [True, False, False, False]


def test_collision_filter_curvature_bound_excludes_close_lateral() -> None:
    # At speed the ego cannot swerve far sideways over a short distance, so a point
    # 8 m to the side only 5 m ahead is not reachable within the horizon.
    collision_filter = _collision_filter(
        _road_map(),
        vehicle=EGO,
        region=["road"],
        max_speed_mps=10.0,
        params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
    )
    meta = frame_meta(STUB_MAP_PATH)
    assert collision_filter.keep_points(np.array([[5.0, 8.0, 0.0]]), meta).tolist() == [False]


def test_collision_filter_needs_the_frame_metadata() -> None:
    collision_filter = _collision_filter(_road_map(), vehicle=EGO)
    assert collision_filter.needs_frame_meta is True


def test_corridor_filter_is_a_forward_strip_without_a_map() -> None:
    # The corridor is a fixed-width forward strip in the ego frame with no
    # length bound (distance slicing is the range axis's job). No map, no
    # pose, no frame metadata.
    corridor_filter = CorridorFilter(width_m=3.0)
    assert corridor_filter.needs_frame_meta is False
    xyz = np.array(
        [
            [10.0, 0.0, 0.0],  # ahead on the centerline -> keep
            [200.0, 1.4, 0.0],  # far ahead, inside the half width -> keep
            [10.0, 2.0, 0.0],  # beyond the half width -> drop
            [-1.0, 0.0, 0.0],  # behind ego -> drop
        ]
    )
    assert corridor_filter.keep_points(xyz, None).tolist() == [True, True, False, False]


def test_corridor_filter_keeps_overlapping_box_footprints() -> None:
    # A box counts when the forward part of its footprint overlaps the strip,
    # so a box overhanging the strip edge or straddling the ego x axis is kept.
    corridor_filter = CorridorFilter(width_m=3.0)
    boxes = np.array(
        [
            # [cx, cy, cz, dx, dy, dz, yaw]
            [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # centered inside -> keep
            [10.0, 2.2, 0.0, 4.0, 2.0, 1.5, 0.0],  # overhangs the edge -> keep
            [10.0, 4.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # fully beside -> drop
            [-5.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # fully behind -> drop
            [-1.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.7853981],  # nose crosses x=0 -> keep
        ]
    )
    assert corridor_filter.keep_boxes(boxes, None).tolist() == [True, True, False, False, True]


def test_filters_apply_a_rotated_and_translated_tensor_pose() -> None:
    # Collation + Lightning device transfer deliver the pose as a tensor. Here the
    # ego sits at map (40, 0) heading along map +y, on a road covering x in
    # [0, 50], y in [-10, 10]. Each region expectation flips under the identity
    # pose, so a filter that ignored the pose would fail.
    ego2global = torch.tensor(
        [
            [0.0, -1.0, 0.0, 40.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    meta = frame_meta(STUB_MAP_PATH, ego2global=ego2global)
    xyz = np.array(
        [
            [15.0, 0.0, 0.0],  # map (40, 15), past the road edge -> drop
            [0.0, 12.0, 0.0],  # map (28, 0), on the road -> keep
        ]
    )
    boxes = np.array(
        [
            # [cx, cy, cz, dx, dy, dz, yaw]
            [15.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # map y in [13, 17] -> drop
            [0.0, 12.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # map x in [27, 29] -> keep
        ]
    )

    region_filter = _region_filter(["road"], _road_map())
    assert region_filter.keep_points(xyz, meta).tolist() == [False, True]
    assert region_filter.keep_boxes(boxes, meta).tolist() == [False, True]

    # The collision area follows the ego heading: 5 m ahead in base_link is map
    # (40, 5), still on the road, while 15 m ahead has left it (under the
    # identity pose that point would be on the road and reachable).
    collision_filter = _collision_filter(_road_map(), vehicle=EGO, region=["road"])
    ahead = np.array([[5.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    assert collision_filter.keep_points(ahead, meta).tolist() == [True, False]


def test_region_filter_margin_erodes_outer_border_only() -> None:
    # Road spans y in [-10, 0], walkway y in [0, 3], adjacent regions. The margin
    # erodes only the OUTER border of their union: a road point near the shared
    # road-walkway border survives, one near the true outer border is dropped.
    road = Polygon([(0, -10), (50, -10), (50, 0), (0, 0)])
    walkway = Polygon([(0, 0), (50, 0), (50, 3), (0, 3)])
    lanelet_map = LaneletMap({"road": [road], "walkway": [walkway]})
    meta = frame_meta(STUB_MAP_PATH)

    eroded = _region_filter(["road"], lanelet_map, margin=-0.5)
    near_internal = np.array([[10.0, -0.1, 0.0]])  # 0.1 m from the road-walkway border
    near_outer = np.array([[10.0, -9.8, 0.0]])  # 0.2 m from the outer border
    assert eroded.keep_points(near_internal, meta).tolist() == [True]
    assert eroded.keep_points(near_outer, meta).tolist() == [False]
    assert eroded.name == "region_road_minus0p5"


def test_region_filter_positive_margin_grows_into_off_map_space_only() -> None:
    # Same adjacent road+walkway map. Expanding the road outward claims off-map
    # points within the margin of the road, but never points that belong to
    # another mapped region (the walkway strip stays the walkway's).
    road = Polygon([(0, -10), (50, -10), (50, 0), (0, 0)])
    walkway = Polygon([(0, 0), (50, 0), (50, 3), (0, 3)])
    lanelet_map = LaneletMap({"road": [road], "walkway": [walkway]})
    meta = frame_meta(STUB_MAP_PATH)

    expanded = _region_filter(["road"], lanelet_map, margin=0.5)
    off_map_near_road = np.array([[10.0, -10.3, 0.0]])  # 0.3 m below the road's outer border
    on_walkway = np.array([[10.0, 0.2, 0.0]])  # inside the adjacent walkway
    far_off_map = np.array([[10.0, -11.0, 0.0]])  # 1.0 m below, beyond the margin
    assert expanded.keep_points(off_map_near_road, meta).tolist() == [True]
    assert expanded.keep_points(on_walkway, meta).tolist() == [False]
    assert expanded.keep_points(far_off_map, meta).tolist() == [False]
    assert expanded.name == "region_road_plus0p5"


def test_region_filter_name_and_cache_key() -> None:
    region_filter = _region_filter(["road", "crosswalk"], _road_map())
    assert region_filter.name == "region_road_crosswalk"
    assert region_filter.needs_frame_meta is True


def test_filter_cache_keys_follow_the_mask_parameters() -> None:
    # A suite keeps one mask set per cache key. The map is not a parameter, it
    # comes with every frame, so equal regions and margins share the work and a
    # different margin does not.
    first = RegionFilter(["road"])
    same = RegionFilter(["road"])
    eroded = RegionFilter(["road"], margin=-0.5)

    assert first.cache_key == same.cache_key
    assert first.cache_key != eroded.cache_key
    assert first.name == same.name


def test_region_filter_rejects_unknown_tokens() -> None:
    # A typo (e.g. 'sidewalk', the lanelet2 name is 'walkway') fails loud at
    # construction, not silently as an empty slice.
    with pytest.raises(ValueError, match="Unknown lanelet2 region tokens"):
        RegionFilter(["sidewalk"])


def test_region_absent_from_scene_is_empty_not_an_error() -> None:
    # 'walkway' is a valid token but this scene's map has none: the slice is
    # legitimately empty (membership false everywhere), the eval keeps running.
    walkway_filter = _region_filter(["walkway"], _road_map(), margin=0.2)
    keep = walkway_filter.keep_points(np.array([[10.0, 0.0, 0.0]]), frame_meta(STUB_MAP_PATH))
    assert keep.tolist() == [False]


def test_confusion_suite_region_filter_buckets() -> None:
    # A correct point on the road (x=10) and a wrong point off it (x=100): the
    # whole-scene accuracy is 0.5, the road slice sees only the correct point.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DConfusionMatrixMetricSuite(
        components=[
            Accuracy(stages=["test"]),
            Accuracy(stages=["test"], filter=region),
        ],
        num_classes=2,
        ranges=(),
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    pred=torch.tensor([0, 1]),
                    target=torch.tensor([0, 0]),
                    coord=torch.tensor([[10.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
                    meta=frame_meta(STUB_MAP_PATH),
                )
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="acc")) == pytest.approx(0.5)
    assert report.metric_value(MetricKey(name="acc", filter_name="region_road")) == pytest.approx(
        1.0
    )


def _box(x: float) -> list[float]:
    return [x, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]


def _car_at(x: float) -> Detection3DSamplePredictions:
    """One confident car prediction at distance ``x``."""
    return prediction(torch.tensor([_box(x)]), torch.tensor([0.9]), torch.tensor([0]))


def _mapped_and_unmapped_points() -> list[Segmentation3DEvalFrame]:
    """Two one-point frames on the road, the second in a scene without a lanelet map."""
    return [
        segmentation_frame(
            pred=torch.tensor([0]),
            target=torch.tensor([0]),
            coord=torch.tensor([[10.0, 0.0, 0.0]]),
            scores=torch.tensor([[1.0, 0.0]]),
            meta=frame_meta(STUB_MAP_PATH),
        ),
        segmentation_frame(
            pred=torch.tensor([1]),
            target=torch.tensor([0]),
            coord=torch.tensor([[10.0, 0.0, 0.0]]),
            scores=torch.tensor([[0.0, 1.0]]),
            meta=frame_meta(None),
        ),
    ]


def _mapped_and_unmapped_cars() -> list[Detection3DEvalFrame]:
    """Two frames with one car ground truth each, the second in a scene without a map."""
    return [
        detection_frame(
            predictions=_car_at(10.0),
            gt_boxes=torch.tensor([_box(10.0)]),
            gt_labels=torch.tensor([0]),
            meta=frame_meta(STUB_MAP_PATH),
        ),
        detection_frame(
            predictions=empty_prediction(),
            gt_boxes=torch.tensor([_box(10.0)]),
            gt_labels=torch.tensor([0]),
            meta=frame_meta(None),
        ),
    ]


def test_detection3d_suite_region_filter_restricts_gt() -> None:
    # Two GT cars, one on the road (x=10), one off-road (x=100). One prediction
    # matches the road car. The whole-scene metric sees 2 GT, the road slice 1.
    region = _region_filter(["road"], _road_map())
    suite = Detection3DMetricSuite(
        components=[
            MeanAP(stages=["test"]),
            MeanAP(stages=["test"], filter=region),
        ],
        class_names=("car",),
        ranges=(),
    )
    gt = torch.tensor([_box(10.0), _box(100.0)])
    suite.update(
        detection_eval_output(
            [
                detection_frame(
                    predictions=_car_at(10.0),
                    gt_boxes=gt,
                    gt_labels=torch.tensor([0, 0]),
                    meta=frame_meta(STUB_MAP_PATH),
                )
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="gt_count_car")) == pytest.approx(2.0)
    assert report.metric_value(
        MetricKey(name="gt_count_car", filter_name="region_road")
    ) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Scenes without a lanelet map: excluded from filtered slices, kept whole-scene
# --------------------------------------------------------------------------- #


def test_region_filter_available_needs_the_frame_map_path() -> None:
    # The dataset hands over None for a frame whose scene has no map.
    region_filter = _region_filter(["road"], _road_map())
    assert region_filter.available(frame_meta(STUB_MAP_PATH)) is True
    assert region_filter.available(frame_meta(None)) is False


def test_map_provider_osm_path_is_none_without_a_map(tmp_path) -> None:
    # The dataset resolves every frame's map path with its own provider, so a
    # source over another corpus hands the metrics the map of its root.
    provider = LaneletMapProvider(T4LaneletMapResolver(str(tmp_path)))
    scene = "db/uuid/0"
    assert provider.osm_path(scene) is None
    map_path = tmp_path / scene / "map" / "lanelet2_map.osm"
    map_path.parent.mkdir(parents=True)
    map_path.write_text("<osm></osm>")
    assert provider.osm_path(scene) == str(map_path)


def test_lanelet_resolver_available_and_call_are_distinct(tmp_path) -> None:
    # available() is a pure existence check, __call__ still fails loud when absent.
    resolver = T4LaneletMapResolver(str(tmp_path))
    scene = "db/uuid/0"
    assert resolver.available(scene) is False
    with pytest.raises(FileNotFoundError):
        resolver(scene)
    map_path = tmp_path / scene / "map" / "lanelet2_map.osm"
    map_path.parent.mkdir(parents=True)
    map_path.write_text("<osm></osm>")
    assert resolver.available(scene) is True
    assert resolver(scene) == str(map_path)


def test_map_provider_available_delegates_to_resolver() -> None:
    class _Resolver:
        def available(self, scene_token: object) -> bool:
            return scene_token == "yes"

    provider = LaneletMapProvider(_Resolver())
    assert provider.available("yes") is True
    assert provider.available("no") is False


def test_confusion_suite_excludes_scene_without_lanelet_map() -> None:
    # Two frames: 's_map' has a lanelet map, 's_nomap' does not. Whole-scene
    # accuracy sees every point, the road slice drops the map-less scene entirely
    # (never loads its map, the stub would raise), and the coverage counters
    # record 2 frames seen, 1 covered.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DConfusionMatrixMetricSuite(
        components=[Accuracy(stages=["test"]), Accuracy(stages=["test"], filter=region)],
        num_classes=2,
        ranges=(),
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    pred=torch.tensor([0, 1]),
                    target=torch.tensor([0, 0]),
                    coord=torch.tensor([[10.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
                    meta=frame_meta(STUB_MAP_PATH),
                ),
                segmentation_frame(
                    pred=torch.tensor([1]),
                    target=torch.tensor([0]),
                    coord=torch.tensor([[10.0, 0.0, 0.0]]),
                    meta=frame_meta(None),
                ),
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="acc")) == pytest.approx(
        1.0 / 3.0
    )  # 1 of 3 points correct, all scenes
    assert report.metric_value(MetricKey(name="acc", filter_name="region_road")) == pytest.approx(
        1.0
    )  # only s_map's road point
    assert suite.region_frames_seen.tolist() == [2]
    assert suite.region_frames_covered.tolist() == [1]


def test_confusion_suite_frame_count_follows_filter_coverage() -> None:
    # Same two scenes: the whole-scene count sees both frames, the road slice
    # only the mapped one, so the slice's denominator is visible next to its scores.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DConfusionMatrixMetricSuite(
        components=[FrameCount(stages=["test"]), FrameCount(stages=["test"], filter=region)],
        num_classes=2,
        ranges=(),
    )
    suite.update(segmentation_eval_output(_mapped_and_unmapped_points()))
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="num_frames")) == 2.0
    assert report.metric_value(MetricKey(name="num_frames", filter_name="region_road")) == 1.0


def test_point_cloud_suite_frame_count_follows_filter_coverage() -> None:
    # The point cache, kept for the raw points reader, holds every frame, but a filtered
    # slice omits the frames its filter could not cover, so its count matches the
    # confusion suite's.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DPointCloudMetricSuite(
        components=[
            FrameCount(stages=["test"]),
            FrameCount(stages=["test"], filter=region),
            RawPointsReader(stages=["test"]),
        ],
        num_classes=2,
        ranges=(),
    )
    suite.update(segmentation_eval_output(_mapped_and_unmapped_points()))
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="num_frames")) == 2.0
    assert report.metric_value(MetricKey(name="num_frames", filter_name="region_road")) == 1.0
    assert len(suite.state_for(None, region).frames) == 1


def test_detection3d_suite_frame_count_follows_filter_coverage() -> None:
    # Two frames, 's_nomap' without a map: the whole-scene count sees both, the
    # road slice only the mapped frame, matching the coverage counters.
    region = _region_filter(["road"], _road_map())
    suite = Detection3DMetricSuite(
        components=[
            Det3DFrameCount(stages=["test"]),
            Det3DFrameCount(stages=["test"], filter=region),
        ],
        class_names=("car",),
        ranges=(),
    )
    suite.update(detection_eval_output(_mapped_and_unmapped_cars()))
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="num_frames")) == 2.0
    assert report.metric_value(MetricKey(name="num_frames", filter_name="region_road")) == 1.0
    assert suite.region_frames_covered.tolist() == [1]


def test_detection3d_suite_excludes_scene_without_lanelet_map() -> None:
    # Two frames, one GT car on the road each, 's_nomap' has no map. Whole-scene
    # sees both GT, the road slice keeps only the mapped scene's, and coverage
    # records 2 seen / 1 covered.
    region = _region_filter(["road"], _road_map())
    suite = Detection3DMetricSuite(
        components=[MeanAP(stages=["test"]), MeanAP(stages=["test"], filter=region)],
        class_names=("car",),
        ranges=(),
    )
    suite.update(detection_eval_output(_mapped_and_unmapped_cars()))
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="gt_count_car")) == pytest.approx(2.0)
    assert report.metric_value(
        MetricKey(name="gt_count_car", filter_name="region_road")
    ) == pytest.approx(1.0)
    assert suite.region_frames_seen.tolist() == [2]
    assert suite.region_frames_covered.tolist() == [1]
    # The uncovered frame is omitted from the filtered state entirely, so
    # per-frame denominators only count covered frames.
    assert len(suite.state_for(None, region).samples) == 1
    assert len(suite.state_for(None).samples) == 2


def test_point_cloud_suite_excludes_scene_without_lanelet_map() -> None:
    # 's_nomap' (one wrong point) is excluded from the road slice, the whole-scene
    # error rate still counts it. Coverage records 2 frames seen, 1 covered.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DPointCloudMetricSuite(
        components=[ErrorClusters(stages=["test"]), ErrorClusters(stages=["test"], filter=region)],
        num_classes=2,
        ranges=(),
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.tensor([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
                    pred=torch.tensor([0, 0]),
                    target=torch.tensor([0, 0]),
                    scores=torch.full((2, 2), 0.5),
                    meta=frame_meta(STUB_MAP_PATH),
                ),
                segmentation_frame(
                    coord=torch.tensor([[10.0, 0.0, 0.0]]),
                    pred=torch.tensor([1]),
                    target=torch.tensor([0]),
                    scores=torch.full((1, 2), 0.5),
                    meta=frame_meta(None),
                ),
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    assert report.metric_value(MetricKey(name="error_rate")) == pytest.approx(
        1.0 / 3.0
    )  # 1 wrong of 3, all scenes
    assert report.metric_value(
        MetricKey(name="error_rate", filter_name="region_road")
    ) == pytest.approx(0.0)  # only s_map, clean
    assert suite.region_frames_seen.tolist() == [2]
    assert suite.region_frames_covered.tolist() == [1]


def test_point_cloud_suite_region_filter_clips_boxes() -> None:
    # A GT box off the road region is omitted from the filtered state, box
    # membership is resolved through the same filter as the points. The raw points
    # reader makes the suite cache the frame the states are read for.
    region = _region_filter(["road"], _road_map())
    suite = Segmentation3DPointCloudMetricSuite(
        components=[
            ErrorClusters(stages=["test"]),
            ErrorClusters(stages=["test"], filter=region),
            RawPointsReader(stages=["test"]),
        ],
        num_classes=2,
        ranges=(),
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    coord=torch.tensor([[10.0, 0.0, 0.0]]),
                    pred=torch.tensor([0]),
                    target=torch.tensor([0]),
                    scores=torch.full((1, 2), 0.5),
                    meta=frame_meta(STUB_MAP_PATH),
                    gt_boxes=torch.tensor([_box(10.0), _box(100.0)]),
                    gt_box_labels=torch.tensor([0, 0]),
                )
            ]
        )
    )
    assert suite.state_for(None, region).frames[0].gt_boxes.shape[0] == 1
    assert suite.state_for(None).frames[0].gt_boxes.shape[0] == 2


def test_load_lanelet_speeds_parses_km_h_to_mps(tmp_path) -> None:
    path = tmp_path / "map.osm"
    path.write_text(_MINI_OSM)
    speeds = load_lanelet_speeds(str(path))
    assert len(speeds) == 1
    polygon, speed = speeds[0]
    assert speed == pytest.approx(10.0)  # 36 km/h -> 10 m/s
    assert polygon.contains(Point(5.0, 2.0))


def test_lanelet_map_speed_at_lookup(tmp_path) -> None:
    path = tmp_path / "map.osm"
    path.write_text(_MINI_OSM)
    lanelet_map = LaneletMap(load_region_polygons(str(path)), load_lanelet_speeds(str(path)))
    assert lanelet_map.speed_at(5.0, 2.0, default=99.0) == pytest.approx(10.0)  # inside the lane
    assert lanelet_map.speed_at(50.0, 50.0, default=99.0) == pytest.approx(99.0)  # off-lane


def test_region_filter_eroded_margin_tests_the_surviving_region_part() -> None:
    # Road x in [0, 10] and walkway x in [10, 20] share the internal border x=10;
    # the union spans y in [0, 10] over the road and y in [-5, 10] over the walkway.
    lanelet_map = LaneletMap(
        {
            "road": [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])],
            "walkway": [Polygon([(10, -5), (20, -5), (20, 10), (10, 10)])],
        }
    )
    # Overlaps the road only inside the 2 m outer band (y < 2 there) while also
    # reaching the walkway's eroded interior, so testing the region and the eroded
    # surface separately would wrongly keep it in the road slice.
    band_straddler = Polygon([(8, 0.5), (13, 0.5), (13, 1.5), (8, 1.5)])
    # Control: genuinely overlaps the road's surviving part.
    inside = Polygon([(4, 4), (6, 4), (6, 6), (4, 6)])

    mask = lanelet_map.intersects(("road",), [band_straddler, inside], margin=-2.0)

    assert mask.tolist() == [False, True]


class TestCollisionFilterPoints(unittest.TestCase):
    """Tests for the point mask of the collision filter."""

    def setUp(self) -> None:
        """Serve stub maps under the plain unittest runner too."""
        self.enterContext(stubbed_lanelet_map_loader())

    def test_point_mask_equals_the_containment_of_every_point(self) -> None:
        """Test that a point is kept exactly when the collision area contains it.

        Input: a road covering map x 0 to 50 m and y -10 to 10 m, the ego at map (40, 0)
        heading along map +y, a 0.25 m grid of 57,600 base_link points from -30 to 30 m
        forward and left, which covers the collision area and its surroundings on every side,
        and every vertex of the area's boundary moved to base_link.
        Expected: a point is kept exactly when the area contains its map position, which is
        (40 - left, forward) under this pose, so a point on the boundary is dropped. A mask
        taken in base_link, with the two map axes swapped, or one that keeps boundary points,
        keeps other points.
        Check: the boundary vertices come back exactly; the mask is boolean, equals
        shapely.contains on the hand-transformed points, keeps some grid points but not all,
        and drops every boundary vertex.
        """
        ego2global = torch.tensor(
            [
                [0.0, -1.0, 0.0, 40.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        meta = frame_meta(STUB_MAP_PATH, ego2global=ego2global)
        collision_filter = _collision_filter(_road_map(), vehicle=EGO, region=["road"])
        area = collision_filter._ego_region(meta)
        axis = np.arange(-30.0, 30.0, 0.25)
        forward, left = np.meshgrid(axis, axis, indexing="ij")
        grid = np.column_stack([forward.ravel(), left.ravel(), np.zeros(forward.size)])
        # Map (x, y) is base_link (y, 40 - x) under this pose.
        vertices = np.unique(shapely.get_coordinates(area.boundary), axis=0)
        on_boundary = np.column_stack(
            [vertices[:, 1], 40.0 - vertices[:, 0], np.zeros(len(vertices))]
        )
        np.testing.assert_array_equal(40.0 - on_boundary[:, 1], vertices[:, 0])
        xyz = np.vstack([grid, on_boundary])

        keep = collision_filter.keep_points(xyz, meta)

        # base_link (forward, left) is map (40 - left, forward) under this pose.
        expected = shapely.contains(area, shapely.points(40.0 - xyz[:, 1], xyz[:, 0]))
        self.assertEqual(keep.dtype, np.bool_)
        np.testing.assert_array_equal(keep, expected)
        self.assertTrue(expected[: len(grid)].any())
        self.assertFalse(expected[: len(grid)].all())
        self.assertGreater(len(on_boundary), 0)
        self.assertFalse(keep[len(grid) :].any())


class TestRegionSliceOfAStream(unittest.TestCase):
    """A stream puts unscored frames before the scored ones."""

    def test_a_frame_between_key_frames_before_a_key_frame_keeps_the_slice_aligned(self) -> None:
        """
        Input: a frame between key frames with a car off the road, then a key frame with a car
          on the road, both mapped.
        Expected: the unscored frame takes its own empty region entries, so the key frame reads
          its own region masks and its car counts in the road slice.
        Check: the whole-scene and the road slice GT counts, the slice frames.
        """
        region = _region_filter(["road"], _road_map())
        suite = Detection3DMetricSuite(
            components=[MeanAP(stages=["test"]), MeanAP(stages=["test"], filter=region)],
            class_names=("car",),
            ranges=(),
        )
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=_car_at(100.0),
                        gt_boxes=torch.tensor([_box(100.0)]),
                        gt_labels=torch.tensor([0]),
                        meta=frame_meta(STUB_MAP_PATH),
                        key_frame=False,
                    ),
                    detection_frame(
                        predictions=_car_at(10.0),
                        gt_boxes=torch.tensor([_box(10.0)]),
                        gt_labels=torch.tensor([0]),
                        meta=frame_meta(STUB_MAP_PATH),
                    ),
                ]
            )
        )
        report = suite.result(EvalStage.TEST)

        self.assertEqual(report.metric_value(MetricKey(name="gt_count_car")), 1.0)
        self.assertEqual(
            report.metric_value(MetricKey(name="gt_count_car", filter_name="region_road")), 1.0
        )
        self.assertEqual(len(suite.state_for(None, region).samples), 1)


class TestRegionStatisticsOfAnUncoveredFrame(unittest.TestCase):
    """Tests which frames reach the statistics of a region slice of the point cloud suite."""

    def test_frame_without_a_map_is_not_added_to_the_region_statistics(self) -> None:
        """Test that a frame its region filter cannot cover is not handed to the slice's metric.

        Input: two one-point frames on the road, the second in a scene without a lanelet
            map, given to a point cloud suite of a metric that counts the frames it is
            handed, once for the whole scene and once for the road region.
        Expected: the whole-scene metric is handed both frames, the road one only the frame
            with a map: an uncovered frame is left out of the slice, not added to it as a
            frame without points.
        Check: added_frames is 2 for the whole scene and 1 for the road region.
        """
        region = _region_filter(["road"], _road_map())
        suite = Segmentation3DPointCloudMetricSuite(
            components=[
                AddedFrameCounter(stages=["test"]),
                AddedFrameCounter(stages=["test"], filter=region),
            ],
            num_classes=2,
            ranges=(),
        )
        suite.update(segmentation_eval_output(_mapped_and_unmapped_points()))
        report = suite.result(EvalStage.TEST)
        self.assertEqual(report.metric_value(MetricKey(name="added_frames")), 2.0)
        self.assertEqual(
            report.metric_value(MetricKey(name="added_frames", filter_name="region_road")), 1.0
        )
