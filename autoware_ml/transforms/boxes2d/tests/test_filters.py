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

"""Unit tests for the 2D box filters."""

from __future__ import annotations

import unittest

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.boxes2d.filters import BBoxes2DMinSizeFilter


class TestBBoxes2DMinSizeFilter(unittest.TestCase):
    """Unit tests for the BBoxes2DMinSizeFilter transform."""

    @staticmethod
    def _sample(detection2d_gt_sample: Detection2DGTSample) -> ModelGTSample:
        """Build a sample holding only 2D boxes.

        Args:
            detection2d_gt_sample: Boxes and labels of every camera.

        Returns:
            The sample.
        """
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            detection2d_gt_sample=detection2d_gt_sample,
        )

    def test_matches_torchvision_sanitize(self) -> None:
        """Test that the filter keeps the boxes the sanitize of torchvision keeps.

        Input: two cameras, the first with seven boxes inside a 100 x 100 image, of widths and
        heights around one pixel and areas around two square pixels, the second without
        boxes. Filtered with the defaults, against the defaults of torchvision, and with a
        minimum area of 2.
        Expected: the boxes and labels ``sanitize_bounding_boxes`` keeps with the same
        minimum size and area. The empty camera stays empty.
        Check: the kept rows of every column and the labels.
        """
        extents = torch.tensor(
            [
                [10.0, 10.0, 11.0, 11.0],  # 1 x 1
                [10.0, 10.0, 10.99, 30.0],  # narrower than 1
                [10.0, 10.0, 30.0, 10.5],  # shorter than 1
                [10.0, 10.0, 12.0, 11.0],  # 2 x 1
                [10.0, 10.0, 11.5, 11.2],  # area 1.8
                [10.0, 10.0, 10.0, 10.0],  # zeroed
                [5.0, 5.0, 50.0, 40.0],
            ]
        )
        bboxes = torch.cat([extents, 0.5 * (extents[:, :2] + extents[:, 2:])], dim=1)
        labels = torch.arange(len(bboxes), dtype=torch.int32)
        torchvision_boxes = tv_tensors.BoundingBoxes(extents, format="XYXY", canvas_size=(100, 100))
        cases = (
            (
                "defaults",
                BBoxes2DMinSizeFilter(),
                v2.functional.sanitize_bounding_boxes(torchvision_boxes)[1],
            ),
            (
                "minimum area 2",
                BBoxes2DMinSizeFilter(min_size=1.0, min_area=2.0),
                v2.functional.sanitize_bounding_boxes(
                    torchvision_boxes, min_size=1.0, min_area=2.0
                )[1],
            ),
        )
        for name, box_filter, valid in cases:
            with self.subTest(case=name):
                sample = self._sample(
                    Detection2DGTSample(
                        gt_bboxes_2d=[bboxes, torch.zeros((0, 6))],
                        gt_labels_2d=[labels, torch.zeros(0, dtype=torch.int32)],
                    )
                )
                detection2d = box_filter(sample).detection2d_gt_sample

                torch.testing.assert_close(detection2d.gt_bboxes_2d[0], bboxes[valid])
                self.assertEqual(detection2d.gt_labels_2d[0].tolist(), labels[valid].tolist())
                self.assertEqual(len(detection2d.gt_bboxes_2d[1]), 0)
                self.assertEqual(len(detection2d.gt_labels_2d[1]), 0)

    def test_rejects_minimums_below_one_pixel(self) -> None:
        """Test that minimums below one pixel are refused, as torchvision refuses them.

        Input: a minimum size of 0.5 and a minimum area of 0.5.
        Expected: refused, instead of a filter that keeps boxes torchvision would drop.
        Check: the ValueError of each.
        """
        cases = (("min_size", 0.5, 1.0), ("min_area", 1.0, 0.5))
        for name, min_size, min_area in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                BBoxes2DMinSizeFilter(min_size=min_size, min_area=min_area)
