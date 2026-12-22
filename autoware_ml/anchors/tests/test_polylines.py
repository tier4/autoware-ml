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

"""Tests for the polyline anchors of the online map head."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from jaxtyping import Float

from autoware_ml.anchors.polylines import KMeansPolylineAnchorBuilder
from autoware_ml.dataclasses.batch.online_map import OnlineMapGTSample, VectorMapSpec
from autoware_ml.datamodule.common.online_map import OnlineMapTask
from autoware_ml.geometry.vector_map import FrameMapElements
from autoware_ml.types.tasks import TaskType

NUM_POINTS = 5
SETTINGS = {
    "num_anchors": 2,
    "num_points": NUM_POINTS,
    "record_stride": 1,
    "segment_length": 4.0,
    "iterations": 10,
    "seed": 0,
}
SPEC = VectorMapSpec(
    roi=(-50.0, -25.0, 50.0, 25.0), num_points=5, min_length=1.0, crop_half_size=70.0
)


def _split(map_task: object) -> list[SimpleNamespace]:
    """One dataset with the given online map task."""
    return [SimpleNamespace(database_root_path="db", dataset_tasks={TaskType.ONLINE_MAP: map_task})]


def _line_sample(start: float) -> OnlineMapGTSample:
    """A sample with one 10 m line along x from ``(start, 0)``."""
    line = FrameMapElements(
        points=np.array([[start, 0.0], [start + 10.0, 0.0]]),
        lengths=np.array([2], dtype=np.int64),
        labels=np.array([0], dtype=np.int64),
        areas=np.array([False]),
    )
    return OnlineMapGTSample(line, SPEC)


class TestPolylineAnchors(unittest.TestCase):
    def setUp(self) -> None:
        self.anchors = KMeansPolylineAnchorBuilder(**SETTINGS)

    def _build(
        self, centroids: Float[np.ndarray, "num_elements 2"], online_map_task: bool = True
    ) -> Float[np.ndarray, "num_anchors polyline_dims"]:
        map_task = (
            mock.create_autospec(OnlineMapTask, instance=True) if online_map_task else object()
        )
        with mock.patch.object(
            KMeansPolylineAnchorBuilder, "collect_centroids", lambda *args: centroids
        ):
            return self.anchors.build(_split(map_task))

    def test_the_anchors_are_straight_segments_through_the_clustered_centroids(self) -> None:
        """
        Input: map element centroids in two tight groups around (0, 0) and (10, 5).
        Expected: two straight 4 m polylines along x, centered on the groups.
        """
        rng = np.random.default_rng(0)
        centroids = np.concatenate(
            [rng.normal((0.0, 0.0), 0.01, (10, 2)), rng.normal((10.0, 5.0), 0.01, (10, 2))]
        )
        anchors = self._build(centroids).reshape(2, NUM_POINTS, 2)

        centers = anchors.mean(axis=1)
        order = np.argsort(centers[:, 0])
        np.testing.assert_allclose(centers[order], [[0.0, 0.0], [10.0, 5.0]], atol=0.05)
        np.testing.assert_allclose(anchors[:, -1, 0] - anchors[:, 0, 0], [4.0, 4.0])
        np.testing.assert_allclose(anchors[:, :, 1] - anchors[:, :1, 1], 0.0)

    def test_a_map_task_of_another_type_is_refused(self) -> None:
        """
        Input: a source whose online map task is not an OnlineMapTask.
        Expected: the build raises.
        """
        with self.assertRaisesRegex(TypeError, "read an OnlineMapTask"):
            self._build(np.zeros((4, 2)), online_map_task=False)

    def test_fewer_elements_than_anchors_are_refused(self) -> None:
        """
        Input: one map element for two anchors.
        Expected: the build raises.
        """
        with self.assertRaisesRegex(ValueError, "cannot seed 2 anchors"):
            self._build(np.zeros((1, 2)))

    def test_records_without_a_map_add_no_centroids(self) -> None:
        """
        Input: a map task whose first record has one 10 m line and whose second has no map, and a
          task without any map.
        Expected: the centroid of the line alone, no centroid from the task without maps.
        """
        samples = [_line_sample(0.0), OnlineMapGTSample(None, SPEC)]
        mapped = SimpleNamespace(osm_paths=["map.osm", None], get_gt_sample=samples.__getitem__)
        unmapped = SimpleNamespace(osm_paths=[None], get_gt_sample=samples.__getitem__)

        np.testing.assert_allclose(self.anchors.collect_centroids(mapped), [[5.0, 0.0]])
        self.assertEqual(self.anchors.collect_centroids(unmapped).shape, (0, 2))

    def test_the_stride_reads_every_stride_th_record(self) -> None:
        """
        Input: five records with one 10 m line each, starting at x 0, 10, 20, 30 and 40, read
          with a stride of 2.
        Expected: the centroids of the first, third and last record only.
        """
        samples = [_line_sample(10.0 * record) for record in range(5)]
        map_task = SimpleNamespace(osm_paths=["map.osm"] * 5, get_gt_sample=samples.__getitem__)

        np.testing.assert_allclose(
            KMeansPolylineAnchorBuilder(**{**SETTINGS, "record_stride": 2}).collect_centroids(
                map_task
            ),
            [[5.0, 0.0], [25.0, 0.0], [45.0, 0.0]],
        )

    def test_every_builder_setting_tells_the_cache_key_apart(self) -> None:
        """
        Input: a builder with equal settings, and one builder per setting with that setting
          changed.
        Expected: equal canonical text for equal settings, other text for every change.
        """
        self.assertEqual(
            KMeansPolylineAnchorBuilder(**SETTINGS).hash_repr(), self.anchors.hash_repr()
        )
        for name, value in SETTINGS.items():
            with self.subTest(setting=name):
                changed = KMeansPolylineAnchorBuilder(**{**SETTINGS, name: value + 1})
                self.assertNotEqual(changed.hash_repr(), self.anchors.hash_repr())
