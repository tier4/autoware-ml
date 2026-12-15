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

"""Point loss of PTv3 segmentation on the samples that carry supervision."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_seg3d_head
from autoware_ml.models.segmentation3d.heads.ptv3 import segmentation3d_point_loss
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_point_cloud_batch,
)


def _batch(
    frames: list[tuple[int, bool, bool]],
) -> ModelBatchInputs:
    """Build a batch of one point per frame, each frame in its own voxel.

    Args:
        frames: Label, padding flag and key frame flag of every frame, in batch order.

    Returns:
        The model inputs.
    """
    count = len(frames)
    point_cloud = build_point_cloud_batch(
        [torch.tensor([[10.0 * (index + 1), 0.0, 0.0, 0.5, 0.0]]) for index in range(count)],
        timestamp_difference_dim=4,
    )
    voxels = VoxelsData(
        voxels=torch.zeros((count, 1, 5)),
        coords=torch.zeros((count, 3), dtype=torch.int32),
        num_points=torch.ones(count, dtype=torch.int32),
        batch_indices=torch.zeros(count, dtype=torch.int32),
        point_voxel_indices=torch.arange(count, dtype=torch.long),
        num_dropped_voxels=torch.zeros((), dtype=torch.int64),
    )
    labels = Segmentation3DGTBatch(
        gt_semantic_masks=torch.tensor([label for label, _, _ in frames], dtype=torch.long),
        batch_indices=point_cloud.batch_indices,
    )
    frame_meta = FrameMetaBatch(
        ego2globals=torch.eye(4).repeat(count, 1, 1),
        scene_tokens=["scene"] * count,
        timestamps=torch.zeros(count, dtype=torch.float64),
        lanelet_map_paths=[None] * count,
        key_frames=[key_frame for _, _, key_frame in frames],
    )
    inputs = build_batch_inputs(
        point_cloud=point_cloud,
        segmentation=labels,
        voxels=voxels,
        frame_meta=frame_meta,
    )
    padding_mask = torch.tensor([padded for _, padded, _ in frames], dtype=torch.bool)
    return inputs.replace(
        multi_task_gt_batch=inputs.multi_task_gt_batch._replace(padding_mask=padding_mask)
    )


class TestPointLossSupervision(unittest.TestCase):
    """The point loss takes only the samples that are supervised."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = build_seg3d_head(num_classes=3, dec_depths=(0,)).eval()
        self.logits = torch.randn(3, 3)

    def _loss_ce(self, frames: list[tuple[int, bool, bool]], logits: torch.Tensor) -> torch.Tensor:
        return segmentation3d_point_loss(self.head, logits, _batch(frames))["loss_ce"]

    def test_a_padding_slot_after_a_supervised_frame_adds_nothing(self) -> None:
        """
        Input: a supervised frame labelled 1, then a padding slot labelled 2 that repeats a frame.
        Expected: the loss equals the loss of the supervised frame alone.
        Check: the cross entropy of both batches.
        """
        padded = self._loss_ce([(1, False, True), (2, True, True)], self.logits[:2])
        alone = self._loss_ce([(1, False, True)], self.logits[:1])

        torch.testing.assert_close(padded, alone)

    def test_a_padding_slot_before_a_supervised_frame_adds_nothing(self) -> None:
        """
        Input: a padding slot labelled 2, then a supervised frame labelled 1.
        Expected: the loss equals the loss of the supervised frame alone, on its own logits.
        Check: the cross entropy of both batches, the padding slot first to test the order.
        """
        padded = self._loss_ce([(2, True, True), (1, False, True)], self.logits[:2])
        alone = self._loss_ce([(1, False, True)], self.logits[1:2])

        torch.testing.assert_close(padded, alone)

    def test_a_frame_between_key_frames_adds_nothing(self) -> None:
        """
        Input: a key frame labelled 1, then a frame between key frames labelled 2 that
          is not padding.
        Expected: the loss equals the loss of the key frame alone.
        Check: the cross entropy of both batches.
        """
        between = self._loss_ce([(1, False, True), (2, False, False)], self.logits[:2])
        alone = self._loss_ce([(1, False, True)], self.logits[:1])

        torch.testing.assert_close(between, alone)

    def test_a_batch_without_a_supervised_frame_gives_a_zero_loss_that_backpropagates(self) -> None:
        """
        Input: two padding slots, so no frame is supervised.
        Expected: a finite loss of zero cross entropy that backpropagates to the logits.
        Check: the loss and the cross entropy, and the gradient of the logits.
        """
        logits = self.logits[:2].clone().requires_grad_()
        metrics = segmentation3d_point_loss(
            self.head, logits, _batch([(1, True, True), (2, True, True)])
        )

        self.assertTrue(torch.isfinite(metrics["loss"]))
        self.assertEqual(float(metrics["loss_ce"]), 0.0)
        metrics["loss"].backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
