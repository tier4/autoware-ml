# Copyright (c) 2023 lyuwenyu. All Rights Reserved.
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

"""Losses of the RT-DETRv2 head, ported from the official code (lyuwenyu/RT-DETR@df2a96c):
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py and matcher.py.

:class:`RTDETRv2Criterion` matches the queries of every decoder layer and of the query selection
to the ground truth, assigns the denoising queries to the boxes they were built from, and
computes the varifocal, box L1 and GIoU losses of each, as ``RTDETRCriterionv2`` does.
"""

from __future__ import annotations

from collections.abc import Sequence

from jaxtyping import Bool, Float, Float32, Int
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from autoware_ml.dataclasses.models.detection2d.head_outputs import RTDETRv2HeadOutputs
from autoware_ml.geometry.bbox_2d.base_bbox2d import BaseBBoxes2D
from autoware_ml.losses.detection2d.varifocal import VarifocalLoss
from autoware_ml.models.detection2d.task_modules.assigners import HungarianAssigner2D
from autoware_ml.utils.distributed import reduce_mean_count


class RTDETRv2Criterion(nn.Module):
    """Varifocal, box L1 and GIoU losses of every output of the RT-DETRv2 head."""

    def __init__(
        self,
        assigner: HungarianAssigner2D,
        loss_vfl_weight: float,
        loss_bbox_weight: float,
        loss_giou_weight: float,
        vfl_alpha: float,
        vfl_gamma: float,
    ) -> None:
        """Initialize the criterion.

        Args:
            assigner: Hungarian assigner of the queries to the ground truth.
            loss_vfl_weight: Weight of the varifocal classification loss.
            loss_bbox_weight: Weight of the box L1 loss.
            loss_giou_weight: Weight of the GIoU loss.
            vfl_alpha: Weight of the background terms of the varifocal loss.
            vfl_gamma: Exponent of the predicted score in the background weight of the
                varifocal loss.
        """
        super().__init__()
        self.assigner = assigner
        self.loss_vfl = VarifocalLoss(alpha=vfl_alpha, gamma=vfl_gamma)
        self.loss_vfl_weight = loss_vfl_weight
        self.loss_bbox_weight = loss_bbox_weight
        self.loss_giou_weight = loss_giou_weight

    def forward(
        self,
        outputs: RTDETRv2HeadOutputs,
        gt_labels: Int[Tensor, "batch_size max_num_boxes"],
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"],
        num_valid_boxes: Int[Tensor, " batch_size"],
    ) -> dict[str, Float32[Tensor, ""]]:
        """Compute the varifocal, box L1 and GIoU losses of every output, as RT-DETR does.

        The queries of every decoder layer and of the query selection are matched to the ground
        truth on their own; the denoising queries are assigned to the boxes they were built
        from. The keys follow ``RTDETRCriterionv2`` of RT-DETR: ``loss_vfl``, ``loss_bbox`` and
        ``loss_giou`` for the last layer, with ``_aux_<i>`` for the earlier layers,
        ``_enc_0`` for the query selection and ``_dn_<i>`` for the denoising queries of every
        layer. The losses are computed in float32 and divided by the box count of the step,
        averaged over the ranks in training, and by that count times the group count for the
        denoising queries. The floor of 1 applies to the count summed over the ranks, which
        keeps the gradient of single-device training, where ``RTDETRCriterionv2`` floors the
        mean per rank; the two differ only when a step holds fewer boxes than ranks. Outside
        training the count is the rank's own.

        Args:
            outputs: Outputs of :meth:`RTDETRv2Head.forward` for the same ground truth.
            gt_labels: Class index of every box of every image, padded past the valid count.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count; the padded values are ignored.
            num_valid_boxes: Number of valid boxes of every image, the counts given to
                :meth:`RTDETRv2Head.forward`.

        Returns:
            The weighted losses by name.

        Raises:
            ValueError: If a count exceeds the padded width of the ground truth, or differs
                from the box count the denoising queries of ``outputs`` were built from.
        """
        counts = num_valid_boxes.tolist()
        if max(counts, default=0) > gt_labels.shape[1]:
            raise ValueError(
                f"num_valid_boxes {counts} exceeds the {gt_labels.shape[1]} columns of the "
                "ground truth."
            )
        labels = gt_labels.long()
        boxes = gt_boxes.float()
        if labels.shape[1] == 0:
            # The gather of the assigned boxes in _compute_query_losses cannot index a width-0
            # dimension; one padded column, never valid, gives it a box to gather for the
            # background.
            labels = labels.new_full((labels.shape[0], 1), -1)
            boxes = boxes.new_zeros((boxes.shape[0], 1, 4))
        valid = torch.arange(labels.shape[1], device=labels.device) < num_valid_boxes.to(
            labels.device
        ).unsqueeze(1)
        labels = torch.where(valid, labels, -1)
        # The background queries gather column 0, a padded box in an image without boxes; its
        # losses are cancelled by a product with 0, which needs it finite whatever the collate pads.
        boxes = torch.where(valid.unsqueeze(-1), boxes, 0.0)
        # Averaged over the ranks and floored on its sum (see reduce_mean_count); evaluation
        # averages no gradient, so it uses the count of the rank.
        local_count = valid.sum().float()
        num_boxes = (
            reduce_mean_count(local_count) if self.training else local_count.clamp(min=1.0)
        ).item()

        return {
            **self._decoder_losses(outputs, labels, boxes, valid, num_boxes),
            **self._encoder_losses(outputs, labels, boxes, valid, num_boxes),
            **self._denoising_losses(outputs, labels, boxes, counts, num_boxes),
        }

    def _decoder_losses(
        self,
        outputs: RTDETRv2HeadOutputs,
        labels: Int[Tensor, "batch_size max_num_boxes"],
        boxes: Float32[Tensor, "batch_size max_num_boxes 4"],
        valid: Bool[Tensor, "batch_size max_num_boxes"],
        num_boxes: float,
    ) -> dict[str, Float32[Tensor, ""]]:
        """Match the queries of every output layer to the boxes and compute their losses.

        Args:
            outputs: Outputs of :meth:`RTDETRv2Head.forward`.
            labels: Class index of every box, -1 past the valid count.
            boxes: Normalized ``(cx, cy, w, h)`` of every box, 0 past the valid count.
            valid: True on the valid boxes.
            num_boxes: Normalizer of the summed losses.

        Returns:
            The losses of the last layer, and of the earlier ones with ``_aux_<i>``.
        """
        losses: dict[str, Float32[Tensor, ""]] = {}
        num_output_layers = outputs.all_cls_scores.shape[0]
        # TODO: vectorize the losses over the layers; the matching stays per layer.
        for layer in range(num_output_layers):
            suffix = "" if layer == num_output_layers - 1 else f"_aux_{layer}"
            gt_inds = self._match(
                outputs.all_cls_scores[layer], outputs.all_bbox_preds[layer], labels, boxes, valid
            )
            losses.update(
                self._compute_query_losses(
                    outputs.all_cls_scores[layer],
                    outputs.all_bbox_preds[layer],
                    gt_inds,
                    labels,
                    boxes,
                    num_boxes,
                    suffix,
                )
            )
        return losses

    def _encoder_losses(
        self,
        outputs: RTDETRv2HeadOutputs,
        labels: Int[Tensor, "batch_size max_num_boxes"],
        boxes: Float32[Tensor, "batch_size max_num_boxes 4"],
        valid: Bool[Tensor, "batch_size max_num_boxes"],
        num_boxes: float,
    ) -> dict[str, Float32[Tensor, ""]]:
        """Match the queries of the query selection to the boxes and compute their losses.

        Args:
            outputs: Outputs of :meth:`RTDETRv2Head.forward`.
            labels: Class index of every box, -1 past the valid count.
            boxes: Normalized ``(cx, cy, w, h)`` of every box, 0 past the valid count.
            valid: True on the valid boxes.
            num_boxes: Normalizer of the summed losses.

        Returns:
            The losses with ``_enc_0``, or none for outputs of inference.
        """
        if outputs.encoder_cls_scores is None:
            return {}
        gt_inds = self._match(
            outputs.encoder_cls_scores, outputs.encoder_bbox_preds, labels, boxes, valid
        )
        return self._compute_query_losses(
            outputs.encoder_cls_scores,
            outputs.encoder_bbox_preds,
            gt_inds,
            labels,
            boxes,
            num_boxes,
            "_enc_0",
        )

    def _denoising_losses(
        self,
        outputs: RTDETRv2HeadOutputs,
        labels: Int[Tensor, "batch_size max_num_boxes"],
        boxes: Float32[Tensor, "batch_size max_num_boxes 4"],
        num_valid_boxes: Sequence[int],
        num_boxes: float,
    ) -> dict[str, Float32[Tensor, ""]]:
        """Compute the losses of the denoising queries, each with the box it was built from.

        Args:
            outputs: Outputs of :meth:`RTDETRv2Head.forward`.
            labels: Class index of every box, -1 past the valid count.
            boxes: Normalized ``(cx, cy, w, h)`` of every box, 0 past the valid count.
            num_valid_boxes: Number of valid boxes of every image.
            num_boxes: Normalizer of the summed losses of the matched queries; the denoising
                losses divide by it times the group count.

        Returns:
            The losses of every layer with ``_dn_<i>``, or none without denoising queries.

        Raises:
            ValueError: If the positives of an image are not ``num_groups`` per valid box.
        """
        denoising = outputs.denoising
        if denoising is None:
            return {}
        gt_inds = self._denoising_assignment(
            denoising.positive_indices,
            denoising.num_groups,
            denoising.cls_scores.shape[2],
            num_valid_boxes,
        )
        losses: dict[str, Float32[Tensor, ""]] = {}
        for layer in range(denoising.cls_scores.shape[0]):
            losses.update(
                self._compute_query_losses(
                    denoising.cls_scores[layer],
                    denoising.bbox_preds[layer],
                    gt_inds,
                    labels,
                    boxes,
                    num_boxes * denoising.num_groups,
                    f"_dn_{layer}",
                )
            )
        return losses

    def _match(
        self,
        logits: Float[Tensor, "batch_size num_queries num_classes"],
        bbox_preds: Float[Tensor, "batch_size num_queries 4"],
        labels: Int[Tensor, "batch_size max_num_boxes"],
        boxes: Float32[Tensor, "batch_size max_num_boxes 4"],
        valid: Bool[Tensor, "batch_size max_num_boxes"],
    ) -> Int[Tensor, "batch_size num_queries"]:
        """Match the queries of every image to its boxes, one to one.

        Args:
            logits: Class logits of every query.
            bbox_preds: Normalized ``(cx, cy, w, h)`` box of every query.
            labels: Class index of every box, -1 past the valid count.
            boxes: Normalized ``(cx, cy, w, h)`` of every box.
            valid: True on the valid boxes.

        Returns:
            The 1-based index of the box of every query, 0 for the unmatched ones.
        """
        # The assigner takes (x1, y1, x2, y2) boxes, as its GIoU cost needs; its L1 cost turns
        # them back into (cx, cy, w, h), a round trip that only moves the last bit and leaves
        # the matching as in RT-DETR. The boxes are normalized, so the image is 1 x 1.
        boxes_xyxy = BaseBBoxes2D.from_cxcywh(boxes.reshape(-1, 4)).bbox_params.view(boxes.shape)
        return self.assigner.assign(
            bbox_pred=bbox_preds.detach().float(),
            cls_pred=logits.detach().float(),
            pred_centers2d=None,
            gt_bboxes=boxes_xyxy,
            gt_labels=labels,
            gt_centers2d=None,
            valid_masks=valid,
            image_height=1,
            image_width=1,
        ).gt_inds

    @staticmethod
    def _denoising_assignment(
        positive_indices: Sequence[Int[Tensor, " num_positives"]],
        num_groups: int,
        num_queries: int,
        num_valid_boxes: Sequence[int],
    ) -> Int[Tensor, "batch_size num_queries"]:
        """Assign every positive denoising query to the box it was built from.

        Args:
            positive_indices: For each image, the query index of each positive, group by group
                and box by box within a group.
            num_groups: Number of denoising groups.
            num_queries: Number of denoising queries of every image.
            num_valid_boxes: Number of valid boxes of every image given to the loss.

        Returns:
            The 1-based index of the box of every denoising query, 0 for the negatives.

        Raises:
            ValueError: If the positives of an image are not ``num_groups`` per valid box,
                that is the queries were built from other counts than the loss got.
        """
        device = positive_indices[0].device
        gt_inds = torch.zeros((len(positive_indices), num_queries), dtype=torch.long, device=device)
        for image, (indices, num_boxes) in enumerate(zip(positive_indices, num_valid_boxes)):
            if indices.numel() != num_boxes * num_groups:
                raise ValueError(
                    f"Image {image} has {indices.numel()} positive denoising queries in "
                    f"{num_groups} groups, but {num_boxes} valid boxes in the loss; pass the "
                    "counts given to forward()."
                )
            box_index = torch.arange(num_boxes, device=device).repeat(num_groups)
            gt_inds[image, indices] = box_index + 1
        return gt_inds

    def _compute_query_losses(
        self,
        logits: Float[Tensor, "batch_size num_queries num_classes"],
        bbox_preds: Float[Tensor, "batch_size num_queries 4"],
        gt_inds: Int[Tensor, "batch_size num_queries"],
        labels: Int[Tensor, "batch_size max_num_boxes"],
        boxes: Float32[Tensor, "batch_size max_num_boxes 4"],
        num_boxes: float,
        suffix: str,
    ) -> dict[str, Float32[Tensor, ""]]:
        """Compute the three weighted losses of a set of queries and their assigned boxes.

        Args:
            logits: Class logits of every query.
            bbox_preds: Normalized ``(cx, cy, w, h)`` box of every query.
            gt_inds: The 1-based index of the box of every query, 0 for background.
            labels: Class index of every box.
            boxes: Normalized ``(cx, cy, w, h)`` of every box.
            num_boxes: Normalizer of the summed losses.
            suffix: Suffix of the loss names.

        Returns:
            ``loss_vfl``, ``loss_bbox`` and ``loss_giou`` with the suffix.
        """
        logits = logits.float()
        bbox_preds = bbox_preds.float()
        is_positive = gt_inds > 0
        box_index = (gt_inds - 1).clamp(min=0)
        target_boxes = boxes.gather(1, box_index.unsqueeze(-1).expand(-1, -1, 4))
        target_labels = torch.where(is_positive, labels.gather(1, box_index), -1)
        positive = is_positive.reshape(-1).float()

        pred = BaseBBoxes2D.from_cxcywh(bbox_preds.reshape(-1, 4))
        target = BaseBBoxes2D.from_cxcywh(target_boxes.reshape(-1, 4))
        giou = pred.giou(target, is_aligned=True)
        # The IoU is the classification target, not a gradient path for the box.
        iou = pred.iou(target, is_aligned=True).detach()
        loss_l1 = F.l1_loss(bbox_preds, target_boxes, reduction="none").sum(-1).reshape(-1)
        return {
            f"loss_vfl{suffix}": self.loss_vfl_weight
            * self.loss_vfl(
                logits.reshape(-1, logits.shape[-1]), target_labels.reshape(-1), iou, num_boxes
            ),
            f"loss_bbox{suffix}": self.loss_bbox_weight * (loss_l1 * positive).sum() / num_boxes,
            f"loss_giou{suffix}": self.loss_giou_weight * ((1 - giou) * positive).sum() / num_boxes,
        }
