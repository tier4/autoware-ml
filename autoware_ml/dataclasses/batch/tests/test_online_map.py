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

"""Tests for the vectorization and collation of the map elements."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.online_map import (
    OnlineMapGTBatch,
    OnlineMapGTSample,
    VectorMapSpec,
)
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch, ModelGTSample
from autoware_ml.dataclasses.geometry.transformation import LiDARTransformationSample
from autoware_ml.geometry.vector_map import FrameMapElements

SPEC = VectorMapSpec(
    roi=(-50.0, -25.0, 50.0, 25.0), num_points=5, min_length=1.0, crop_half_size=70.0
)


def elements(*shapes: tuple[list[tuple[float, float]], int, bool]) -> FrameMapElements:
    """Elements from (vertices, label, area) triples."""
    return FrameMapElements(
        points=np.array([point for vertices, _, _ in shapes for point in vertices], dtype=float),
        lengths=np.array([len(vertices) for vertices, _, _ in shapes], dtype=np.int64),
        labels=np.array([label for _, label, _ in shapes], dtype=np.int64),
        areas=np.array([area for _, _, area in shapes], dtype=bool),
    )


# A line crossing the region along x, a square area inside it, an area cut by the region border
# and a line whose part inside the region is 0.5 m long
FRAME = elements(
    ([(-60.0, 0.0), (60.0, 0.0)], 0, False),
    ([(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0), (10.0, 10.0)], 2, True),
    ([(45.0, 0.0), (55.0, 0.0), (55.0, 4.0), (45.0, 4.0), (45.0, 0.0)], 2, True),
    ([(49.5, -20.0), (60.0, -20.0)], 1, False),
)


def rotation(yaw: float, shift_x: float = 0.0) -> LiDARTransformationSample:
    """Augmentation turning the cloud by yaw about the origin, then shifting it along x."""
    matrix = torch.eye(4)
    matrix[:2, :2] = torch.tensor(
        [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]], dtype=torch.float32
    )
    matrix[0, 3] = shift_x
    return LiDARTransformationSample(transformation_matrix=matrix, transformation_order=[])


class TestOnlineMap(unittest.TestCase):
    def test_elements_are_cut_to_the_region_and_resampled(self) -> None:
        """
        Input: the frame without augmentation.
        Expected: the crossing line is cut to x -50 to 50 and resampled every 25 m. The inner square
          stays a closed ring, the cut area closes along the region border, the 0.5 m piece is
          dropped.
        """
        batch = OnlineMapGTBatch.collate_gt_samples([OnlineMapGTSample(FRAME, SPEC)], [None])

        self.assertEqual(batch.labels.tolist(), [[0, 2, 2]])
        self.assertEqual(batch.closed.tolist(), [[False, True, True]])
        torch.testing.assert_close(
            batch.points[0, 0, :, 0], torch.tensor([-50.0, -25.0, 0.0, 25.0, 50.0])
        )
        torch.testing.assert_close(batch.points[0, 0, :, 1], torch.zeros(5))
        for ring in batch.points[0, 1:]:
            torch.testing.assert_close(ring[0], ring[-1])
        self.assertAlmostEqual(batch.points[0, 2, :, 0].max().item(), 50.0, places=5)

    def test_the_augmentation_moves_the_elements_before_the_cut(self) -> None:
        """
        Input: the frame turned by 90 degrees counterclockwise, then shifted by 5 m along x.
        Expected: the crossing line runs along y at x 5 and is cut to y -25 to 25 by the region.
          The inner square moves to x -9 to -5 and y 10 to 14, the elements near x 50 leave the
          region.
        """
        batch = OnlineMapGTBatch.collate_gt_samples(
            [OnlineMapGTSample(FRAME, SPEC)], [rotation(np.pi / 2, shift_x=5.0)]
        )

        self.assertEqual(batch.labels.tolist(), [[0, 2]])
        line, square = batch.points[0]
        torch.testing.assert_close(line[:, 0], torch.full((5,), 5.0), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(torch.sort(line[[0, -1], 1]).values, torch.tensor([-25.0, 25.0]))
        torch.testing.assert_close(square.min(dim=0).values, torch.tensor([-9.0, 10.0]))
        torch.testing.assert_close(square.max(dim=0).values, torch.tensor([-5.0, 14.0]))

    def test_samples_pad_to_the_most_elements(self) -> None:
        """
        Input: a frame with three kept elements and a frame with one.
        Expected: three slots per frame, the free ones labeled -1.
        """
        single = elements(([(0.0, 0.0), (10.0, 0.0)], 1, False))

        batch = OnlineMapGTBatch.collate_gt_samples(
            [OnlineMapGTSample(FRAME, SPEC), OnlineMapGTSample(single, SPEC)], [None, None]
        )

        self.assertEqual(batch.points.shape, (2, 3, 5, 2))
        self.assertEqual(batch.labels[1].tolist(), [1, -1, -1])
        self.assertEqual(batch.closed[1].tolist(), [False, False, False])

    def test_a_sample_without_a_map_holds_padding_only(self) -> None:
        """
        Input: a frame with its map and a frame of a scene without a map, then the second alone.
        Expected: the second frame fills no slot and is flagged without a map, alone it gives no
          slots.
        """
        batch = OnlineMapGTBatch.collate_gt_samples(
            [OnlineMapGTSample(FRAME, SPEC), OnlineMapGTSample(None, SPEC)], [None, None]
        )
        unmapped = OnlineMapGTBatch.collate_gt_samples([OnlineMapGTSample(None, SPEC)], [None])

        self.assertEqual(batch.has_map.tolist(), [True, False])
        self.assertEqual(batch.labels.tolist(), [[0, 2, 2], [-1, -1, -1]])
        self.assertEqual(unmapped.labels.shape, (1, 0))
        self.assertEqual(unmapped.has_map.tolist(), [False])

    def test_a_mapped_frame_without_elements_in_the_region_stays_supervised(self) -> None:
        """
        Input: a mapped frame whose only element lies outside the region, and a mapped frame
          without any element.
        Expected: both frames are flagged with a map and hold no slot, so they supervise the
          absence of map elements.
        """
        outside = elements(([(60.0, 0.0), (65.0, 0.0)], 1, False))
        empty = FrameMapElements(
            points=np.zeros((0, 2)),
            lengths=np.zeros(0, dtype=np.int64),
            labels=np.zeros(0, dtype=np.int64),
            areas=np.zeros(0, dtype=bool),
        )

        batch = OnlineMapGTBatch.collate_gt_samples(
            [OnlineMapGTSample(outside, SPEC), OnlineMapGTSample(empty, SPEC)], [None, None]
        )

        self.assertEqual(batch.has_map.tolist(), [True, True])
        self.assertEqual(batch.points.shape, (2, 0, 5, 2))

    def test_a_region_leaving_the_crop_square_raises(self) -> None:
        """
        Input: a crop square of half size 50 while the region corners lie 56 m from the origin.
        Expected: a ValueError naming the margin.
        """
        spec = SPEC._replace(crop_half_size=50.0)

        with self.assertRaisesRegex(ValueError, "Raise the crop margin"):
            OnlineMapGTBatch.collate_gt_samples(
                [OnlineMapGTSample(FRAME, spec)], [rotation(np.pi / 4)]
            )

    def test_samples_with_different_specs_raise(self) -> None:
        """
        Input: two samples with different point counts.
        Expected: a ValueError.
        """
        with self.assertRaisesRegex(ValueError, "one map spec"):
            OnlineMapGTBatch.collate_gt_samples(
                [
                    OnlineMapGTSample(FRAME, SPEC),
                    OnlineMapGTSample(FRAME, SPEC._replace(num_points=7)),
                ],
                [None, None],
            )


class TestModelGTBatchOnlineMapCollation(unittest.TestCase):
    """Collation of the map elements of ``ModelGTSample`` into the ``ModelGTBatch``."""

    def _build_sample(
        self,
        online_map_gt_sample: OnlineMapGTSample | None,
        lidar_transformation_sample: LiDARTransformationSample | None = None,
    ) -> ModelGTSample:
        """Build a sample holding only map elements and an optional lidar augmentation."""
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            lidar_transformation_sample=lidar_transformation_sample,
            online_map_gt_sample=online_map_gt_sample,
        )

    def _collate(self, samples: list[ModelGTSample]) -> ModelGTBatch:
        return ModelGTBatch.collate_gt_samples(
            samples, max_num_3d_gt_bboxes=None, max_num_2d_gt_bboxes=None
        )

    def test_collate_moves_every_sample_by_its_own_augmentation(self) -> None:
        """
        Input: a line along x from 0 to 10 m in two samples, the first turned by 90 degrees, the
          second not augmented.
        Expected: the first line runs along y, the second stays along x, both in batch order.
        """
        line = OnlineMapGTSample(elements(([(0.0, 0.0), (10.0, 0.0)], 1, False)), SPEC)

        batch = self._collate(
            [self._build_sample(line, rotation(np.pi / 2)), self._build_sample(line)]
        )

        assert batch.online_map_gt_batch is not None
        points = batch.online_map_gt_batch.points
        torch.testing.assert_close(points[0, 0, -1], torch.tensor([0.0, 10.0]))
        torch.testing.assert_close(points[1, 0, -1], torch.tensor([10.0, 0.0]))

    def test_collate_without_map_elements_leaves_them_none(self) -> None:
        """
        Input: two samples without map elements.
        Expected: the batch carries no map elements.
        """
        batch = self._collate([self._build_sample(None), self._build_sample(None)])

        self.assertIsNone(batch.online_map_gt_batch)

    def test_collate_rejects_map_elements_on_only_some_samples(self) -> None:
        """
        Input: a sample with map elements next to one without, in both orders.
        Expected: a ValueError naming online_map_gt_sample.
        """
        with_map = self._build_sample(OnlineMapGTSample(FRAME, SPEC))
        without_map = self._build_sample(None)

        with self.assertRaisesRegex(ValueError, "online_map_gt_sample"):
            self._collate([with_map, without_map])
        with self.assertRaisesRegex(ValueError, "online_map_gt_sample"):
            self._collate([without_map, with_map])

    def test_moved_and_selected_batch_keeps_every_field(self) -> None:
        """
        Input: a frame with its map and a frame without, moved to the CPU, then the second
          selected.
        Expected: the moved batch equals the collated one, the selection keeps only the padding
          slots and the missing map flag of the second frame.
        """
        batch = self._collate(
            [
                self._build_sample(OnlineMapGTSample(FRAME, SPEC)),
                self._build_sample(OnlineMapGTSample(None, SPEC)),
            ]
        )
        assert batch.online_map_gt_batch is not None

        moved = batch.to_device(torch.device("cpu")).online_map_gt_batch
        selected = batch.online_map_gt_batch.select_samples(torch.tensor([False, True]))

        assert moved is not None
        for moved_field, field in zip(moved, batch.online_map_gt_batch, strict=True):
            torch.testing.assert_close(moved_field, field)
        self.assertEqual(selected.points.shape, (1, 3, 5, 2))
        self.assertEqual(selected.labels.tolist(), [[-1, -1, -1]])
        self.assertEqual(selected.closed.tolist(), [[False, False, False]])
        self.assertEqual(selected.has_map.tolist(), [False])
