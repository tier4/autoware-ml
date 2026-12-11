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

"""PTv3 segmentation on a stream holding the frames between key frames."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_seg3d_head
from autoware_ml.models.segmentation3d.heads.ptv3 import voxel_supervision
from autoware_ml.models.segmentation3d.ptv3 import PTv3Segmentation3DModel


class TestNonKeyFrameLoss(unittest.TestCase):
    """PTv3 takes the frames between key frames, their points add nothing to the loss."""

    def test_a_frame_between_key_frames_adds_nothing_to_the_loss(self) -> None:
        """
        Input: the voxels of a key frame, then those of a frame between key frames whose points
          carry the ignore index, as the dataset serves them.
        Expected: PTv3 opts in to such batches, and its loss equals the loss of the key frame
          voxels alone, so the unannotated frame trains nothing.
        Check: the opt-in flag and the cross entropy of both batches.
        """
        torch.manual_seed(0)
        head = build_seg3d_head(num_classes=4).eval()
        point_voxel_indices = torch.tensor([0, 0, 1, 2, 2, 3])
        segment = torch.tensor([1, 1, 3, -1, -1, -1])
        logits = torch.randn(4, 4)

        def loss(num_voxels: int, num_points: int) -> torch.Tensor:
            labels, weights = voxel_supervision(
                point_voxel_indices[:num_points],
                segment[:num_points],
                num_voxels=num_voxels,
                num_classes=4,
                ignore_index=head.ignore_index,
                sample=False,
                mixed_weight=head.mixed_voxel_weight,
            )
            return head.loss(logits[:num_voxels], labels, weights)["loss_ce"]

        self.assertTrue(PTv3Segmentation3DModel.skips_unsupervised_frames)
        torch.testing.assert_close(
            loss(num_voxels=4, num_points=6), loss(num_voxels=2, num_points=3)
        )


if __name__ == "__main__":
    unittest.main()
