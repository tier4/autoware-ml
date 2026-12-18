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

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.boxes2d.filters import BBoxes2DIgnoreIndexFilter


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


class TestBBoxes2DIgnoreIndexFilter(unittest.TestCase):
    """Unit tests for the BBoxes2DIgnoreIndexFilter transform."""

    def test_drops_the_boxes_of_the_ignore_index_on_every_camera(self) -> None:
        """Test that the filter drops the boxes labelled with the ignore index only.

        Input: three cameras, the first with labels 2, -1, 0, -1, the second with -1 only and
        the third without boxes, filtered with ignore index -1.
        Expected: the first camera keeps its boxes of labels 2 and 0 in their order, the
        others hold no box.
        Check: the kept boxes and labels of every camera.
        """
        bboxes = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
        sample = _sample(
            Detection2DGTSample(
                gt_bboxes_2d=[bboxes, bboxes[:1], bboxes[:0]],
                gt_labels_2d=[
                    torch.tensor([2, -1, 0, -1], dtype=torch.int32),
                    torch.tensor([-1], dtype=torch.int32),
                    torch.zeros(0, dtype=torch.int32),
                ],
            )
        )

        filtered = BBoxes2DIgnoreIndexFilter(ignore_index=-1).transform(sample)

        kept = filtered.detection2d_gt_sample
        torch.testing.assert_close(kept.gt_bboxes_2d[0], bboxes[[0, 2]])
        self.assertEqual(kept.gt_labels_2d[0].tolist(), [2, 0])
        self.assertEqual([len(labels) for labels in kept.gt_labels_2d[1:]], [0, 0])
        self.assertEqual([len(boxes) for boxes in kept.gt_bboxes_2d[1:]], [0, 0])
