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

"""PTv3 segmentation probabilities computed from 16-bit logits under mixed precision."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.segmentation3d.eval_output import segmentation3d_eval_output
from autoware_ml.models.segmentation3d.heads.ptv3 import segmentation3d_predict_outputs
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_point_cloud_batch,
)


def _two_voxel_inputs() -> ModelBatchInputs:
    """Two current-frame points, each in its own voxel, with a time lag column of zero."""
    points = torch.tensor(
        [[10.0, 0.0, 0.0, 0.5, 0.0], [60.0, 0.0, 0.0, 0.5, 0.0]], dtype=torch.float32
    )
    voxels = VoxelsData(
        voxels=torch.zeros((2, 1, 5)),
        coords=torch.zeros((2, 3), dtype=torch.int32),
        num_points=torch.ones(2, dtype=torch.int32),
        batch_indices=torch.zeros(2, dtype=torch.int32),
        point_voxel_indices=torch.tensor([0, 1], dtype=torch.long),
        num_dropped_voxels=torch.zeros((), dtype=torch.int64),
    )
    point_cloud = build_point_cloud_batch([points], timestamp_difference_dim=4)
    labels = Segmentation3DGTBatch(
        gt_semantic_masks=torch.tensor([0, 1], dtype=torch.long),
        batch_indices=point_cloud.batch_indices,
    )
    return build_batch_inputs(point_cloud=point_cloud, segmentation=labels, voxels=voxels)


class TestFloat32Probabilities(unittest.TestCase):
    """Probabilities are fp32 even when the voxel logits are bf16 under mixed precision."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.batch_inputs = _two_voxel_inputs()
        self.logits = torch.randn(2, 3).to(torch.bfloat16)

    def test_predict_outputs_return_fp32_probabilities_that_sum_to_one(self) -> None:
        """
        Input: bf16 logits of two voxels, one current-frame point in each.
        Expected: the class probabilities are float32 and sum to one per point.
        Check: the dtype and the row sums of pred_probs.
        """
        outputs = segmentation3d_predict_outputs(self.logits, self.batch_inputs)

        self.assertEqual(outputs.pred_probs.dtype, torch.float32)
        torch.testing.assert_close(outputs.pred_probs.sum(dim=1), torch.ones(2))

    def test_eval_output_scores_are_fp32_probabilities_that_sum_to_one(self) -> None:
        """
        Input: bf16 logits of two voxels, one current-frame point in each.
        Expected: the per class scores of the eval frame are float32 and sum to one per point.
        Check: the dtype and the row sums of the frame scores.
        """
        predictions = ModelPredictions(
            segmentation3d_predictions=segmentation3d_predict_outputs(
                self.logits, self.batch_inputs
            )
        )

        (frame,) = segmentation3d_eval_output(predictions, self.batch_inputs).frames

        assert frame.scores is not None
        self.assertEqual(frame.scores.dtype, torch.float32)
        torch.testing.assert_close(frame.scores.sum(dim=1), torch.ones(2))


if __name__ == "__main__":
    unittest.main()
