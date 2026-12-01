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

"""Unit tests of the padded ground truth the StreamPETR model hands to its head."""

from __future__ import annotations

import unittest

from jaxtyping import Float, Int64
import torch

from autoware_ml.dataclasses.models.detection3d.head_outputs import StreamPETRHeadOutputs
from autoware_ml.models.detection3d.heads.streampetr import StreamPETRHead
from autoware_ml.models.detection3d.streampetr import _ground_truth
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.detection3d.task_modules.bbox_coders import NMSFreeBBoxCoder3D
from autoware_ml.models.detection3d.task_modules.match_costs import (
    BBox3DL1Cost,
    ClassificationCost,
    IoU3DCost,
)
from autoware_ml.models.tests.batch_inputs_fixtures import build_detection3d_gt_batch

CLASS_NAMES = ["car", "truck", "bus"]
NUM_CLASSES = len(CLASS_NAMES)
NUM_QUERIES = 16
NUM_LAYERS = 2
NUM_CAMS = 2
CHANNELS = 32
FEATURE_HW = (4, 6)
IMAGE_HW = (64, 96)
POINT_CLOUD_RANGE = [-10.0, -10.0, -5.0, 10.0, 10.0, 5.0]


class TestStreamPETRGroundTruth(unittest.TestCase):
    """Check the padded ground truth the model reads from the collated batch."""

    def test_ground_truth_gives_a_padding_sample_no_box_and_cuts_the_padding(self) -> None:
        """Test that a padding sample keeps no box and the padding ends at the largest box count.

        Input: collated samples with 1, 3 and 2 boxes, the second one a padding sample.
        Expected: the box counts are 1, 0 and 2, and the boxes and labels are 2 wide: the widest
        sample that is not padding.
        Check: the counts, the shapes and the labels of the valid boxes.
        """
        box = torch.tensor([[0.0, 0.0, 0.5, 4.0, 2.0, 1.5, 0.2, 0.0, 0.0, 0.0]])
        gt_detections = build_detection3d_gt_batch(
            [box, box.repeat(3, 1), box.repeat(2, 1)],
            [torch.tensor([1]), torch.tensor([0, 1, 2]), torch.tensor([2, 0])],
        )

        gt_boxes, gt_labels, gt_valid_bboxes = _ground_truth(
            gt_detections, torch.tensor([False, True, False])
        )

        self.assertEqual(gt_valid_bboxes.tolist(), [1, 0, 2])
        self.assertEqual(gt_boxes.shape, (3, 2, 9))
        self.assertEqual(gt_labels.shape, (3, 2))
        self.assertEqual(gt_labels[0, :1].tolist(), [1])
        self.assertEqual(gt_labels[2].tolist(), [2, 0])


class TestStreamPETRHeadPaddedGroundTruth(unittest.TestCase):
    """Check that the head reads the leading boxes of every sample and nothing after them."""

    def setUp(self) -> None:
        """Build a small training head with denoising queries."""
        torch.manual_seed(0)
        self.head = StreamPETRHead(
            class_names=CLASS_NAMES,
            in_channels=CHANNELS,
            hidden_dim=32,
            num_queries=NUM_QUERIES,
            num_decoder_layers=NUM_LAYERS,
            num_heads=4,
            feedforward_channels=64,
            memory_len=16,
            topk_proposals=4,
            num_propagated=4,
            with_dn=True,
            depth_num=8,
            position_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
            scalar=2,
            noise_scale=0.5,
            split=0.5,
            bbox_coder=NMSFreeBBoxCoder3D(
                pc_range=POINT_CLOUD_RANGE,
                post_center_range=[-12.0, -12.0, -6.0, 12.0, 12.0, 6.0],
                score_threshold=0.01,
                max_num=8,
            ),
            assigner=HungarianAssigner3D(
                cls_cost=ClassificationCost(weight=2.0),
                reg_cost=BBox3DL1Cost(weight=0.25),
                iou_cost=IoU3DCost(weight=0.0),
                point_cloud_range=POINT_CLOUD_RANGE,
            ),
            point_cloud_range=POINT_CLOUD_RANGE,
            code_weights=[2.0, 2.0] + [1.0] * 8,
        ).train()

    def _random_ground_truth(
        self, batch_size: int, num_boxes: int
    ) -> tuple[
        Float[torch.Tensor, "batch_size num_boxes 9"], Int64[torch.Tensor, "batch_size num_boxes"]
    ]:
        """Draw boxes inside the point cloud range and their labels on a fixed seed.

        Args:
            batch_size: Number of samples.
            num_boxes: Number of boxes of every sample.

        Returns:
            The boxes and the labels.
        """
        generator = torch.Generator().manual_seed(1)
        boxes = torch.rand(batch_size, num_boxes, 9, generator=generator) * 4.0 - 2.0
        boxes[..., 3:6] = boxes[..., 3:6].abs() + 0.5
        labels = torch.randint(0, NUM_CLASSES, (batch_size, num_boxes), generator=generator)
        return boxes, labels

    def _forward_losses(
        self,
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"],
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"],
        gt_valid_bboxes: Int64[torch.Tensor, " batch_size"],
    ) -> tuple[
        dict[str, Float[torch.Tensor, ""]],
        Float[torch.Tensor, "batch_size num_cams channels height width"],
    ]:
        """Run one seeded training forward of a new stream and its loss.

        Args:
            gt_boxes: Padded boxes of every sample.
            gt_labels: Padded labels of every sample.
            gt_valid_bboxes: Number of boxes of every sample.

        Returns:
            The losses and the gradient of their sum with respect to the image features.
        """
        batch_size = gt_boxes.shape[0]
        generator = torch.Generator().manual_seed(2)
        img_features = torch.randn(
            batch_size, NUM_CAMS, CHANNELS, *FEATURE_HW, generator=generator
        ).requires_grad_()
        intrinsics = torch.tensor([[40.0, 0.0, 48.0], [0.0, 40.0, 32.0], [0.0, 0.0, 1.0]])
        poses = torch.eye(4).expand(batch_size, 4, 4)
        self.head.reset_memory()
        torch.manual_seed(3)
        outputs = self.head(
            img_features=img_features,
            image_height=IMAGE_HW[0],
            image_width=IMAGE_HW[1],
            camera_intrinsics=intrinsics.expand(batch_size, NUM_CAMS, 3, 3),
            lidar2img=torch.eye(4).expand(batch_size, NUM_CAMS, 4, 4),
            timestamp=torch.zeros(batch_size, dtype=torch.float64),
            prev_exists=torch.zeros(batch_size),
            ego_pose=poses,
            ego_pose_inv=poses,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            gt_valid_bboxes=gt_valid_bboxes,
        )
        losses = self.head.loss(
            outputs,
            gt_boxes,
            gt_labels,
            gt_valid_bboxes,
            padding_mask=torch.zeros(batch_size, dtype=torch.bool),
        )
        (gradient,) = torch.autograd.grad(losses["loss"], img_features)
        return losses, gradient

    def test_slots_after_the_boxes_of_a_sample_change_nothing(self) -> None:
        """Test that the head reads only the leading boxes of every sample.

        Input: samples with 3, 0 and 1 boxes, once padded with zeros and -1 to 3 slots and once
        collated 6 slots wide with other boxes and labels in the slots after the valid ones.
        Expected: the same denoising queries, matching and losses: nothing after the box count
        of a sample is read.
        Check: every loss and the gradient of the image features, bit for bit.
        """
        gt_valid_bboxes = torch.tensor([3, 0, 1])
        wide_boxes, wide_labels = self._random_ground_truth(3, 6)
        valid_masks = torch.arange(3).unsqueeze(0) < gt_valid_bboxes.unsqueeze(1)
        tight_boxes = wide_boxes[:, :3] * valid_masks.unsqueeze(-1)
        tight_labels = wide_labels[:, :3].masked_fill(~valid_masks, -1)

        tight_losses, tight_gradient = self._forward_losses(
            tight_boxes, tight_labels, gt_valid_bboxes
        )
        wide_losses, wide_gradient = self._forward_losses(wide_boxes, wide_labels, gt_valid_bboxes)

        self.assertGreater(tight_losses["dn_loss_bbox"].item(), 0.0)
        self.assertEqual(tight_losses.keys(), wide_losses.keys())
        for name, loss in tight_losses.items():
            with self.subTest(loss=name):
                self.assertTrue(torch.equal(loss, wide_losses[name]))
        self.assertTrue(torch.equal(tight_gradient, wide_gradient))

    def test_positive_count_stops_at_the_number_of_queries(self) -> None:
        """Test that a sample with more boxes than queries counts one positive per query.

        Input: evaluation losses of one sample with 20 boxes for the 16 queries, and of its
        last decoder layer alone with a positive count of one.
        Expected: every query is matched, and the losses are the sums of the layer divided by
        16, not by 20.
        Check: the matched queries, and both losses against the sums over 16.
        """
        self.head.eval()
        gt_boxes, gt_labels = self._random_ground_truth(1, 20)
        gt_valid_bboxes = torch.tensor([20])
        generator = torch.Generator().manual_seed(4)
        outputs = StreamPETRHeadOutputs(
            all_cls_scores=torch.randn(
                NUM_LAYERS, 1, NUM_QUERIES, NUM_CLASSES, generator=generator
            ),
            all_bbox_preds=torch.randn(NUM_LAYERS, 1, NUM_QUERIES, 10, generator=generator),
            denoising=None,
        )

        losses = self.head.loss(
            outputs,
            gt_boxes,
            gt_labels,
            gt_valid_bboxes,
            padding_mask=torch.zeros(1, dtype=torch.bool),
        )
        targets = self.head._get_targets(
            outputs.all_cls_scores[-1],
            outputs.all_bbox_preds[-1],
            gt_boxes,
            gt_labels,
            gt_valid_bboxes,
        )
        loss_cls_sum, loss_bbox_sum = self.head._loss_single(
            outputs.all_cls_scores[-1],
            outputs.all_bbox_preds[-1],
            gt_boxes,
            gt_labels,
            gt_valid_bboxes,
            class_weights=torch.ones(1, 1),
            total_pos=1.0,
        )

        self.assertTrue(torch.all(targets.labels >= 0))
        torch.testing.assert_close(losses["loss_cls"], loss_cls_sum / NUM_QUERIES)
        torch.testing.assert_close(losses["loss_bbox"], loss_bbox_sum / NUM_QUERIES)


if __name__ == "__main__":
    unittest.main()
