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

"""Denoising queries of the RT-DETRv2 head, ported from the official code
(lyuwenyu/RT-DETR@df2a96c): rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

:class:`RTDETRv2DenoisingQueryGenerator` builds the contrastive denoising queries of a training
step with :func:`build_contrastive_denoising_queries`, puts them in front of the selected
queries, and splits their predictions from the decoder output.
"""

from __future__ import annotations

from jaxtyping import Bool, Float, Int
import torch
import torch.nn as nn
from torch import Tensor

from autoware_ml.dataclasses.models.detection2d.head_outputs import RTDETRv2DenoisingOutputs
from autoware_ml.models.detection2d.heads.rtdetrv2.query_selector import RTDETRv2QuerySelection
from autoware_ml.models.detection2d.task_modules.denoising import (
    ContrastiveDenoisingQueries,
    build_contrastive_denoising_queries,
)


class RTDETRv2DenoisingQueryGenerator:
    """Build the denoising queries of a training step and route them through the decoder.

    It holds no parameters: the label embedding of the queries belongs to the head and is
    given to :meth:`generate`.
    """

    def __init__(
        self,
        num_classes: int,
        num_queries: int,
        num_denoising: int,
        label_noise_ratio: float,
        box_noise_scale: float,
    ) -> None:
        """Initialize the generator.

        Args:
            num_classes: Number of object classes.
            num_queries: Number of selected queries the denoising queries run next to.
            num_denoising: Target number of positive denoising queries per image. Each has a
                negative twin, so the decoder gets about twice as many, and twice the largest
                box count of the batch when that count exceeds this value.
            label_noise_ratio: Twice the probability that the label of a denoising query is
                replaced by a random class.
            box_noise_scale: Box noise of the denoising queries, relative to half the box
                size.
        """
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

    def generate(
        self,
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None,
        class_embed: nn.Embedding,
    ) -> ContrastiveDenoisingQueries:
        """Build the denoising queries of a training step.

        Args:
            gt_labels: Class index of every box of every image, padded past the valid count.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count.
            num_valid_boxes: Number of valid boxes of every image.
            class_embed: Label embedding of the queries, with ``num_classes + 1`` entries.

        Returns:
            The denoising queries.

        Raises:
            ValueError: If the ground truth is missing.
        """
        if gt_labels is None or gt_boxes is None or num_valid_boxes is None:
            raise ValueError(
                "Training with denoising needs gt_labels, gt_boxes and num_valid_boxes."
            )
        return build_contrastive_denoising_queries(
            gt_labels,
            gt_boxes,
            num_valid_boxes,
            self.num_classes,
            self.num_queries,
            class_embed,
            num_denoising=self.num_denoising,
            label_noise_ratio=self.label_noise_ratio,
            box_noise_scale=self.box_noise_scale,
        )

    @staticmethod
    def prepend(
        selection: RTDETRv2QuerySelection, denoising: ContrastiveDenoisingQueries
    ) -> tuple[
        Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        Float[Tensor, "batch_size num_decoder_queries 4"],
        Bool[Tensor, "num_decoder_queries num_decoder_queries"],
    ]:
        """Put the denoising queries in front of the selected ones.

        Args:
            selection: Result of the query selection.
            denoising: Denoising queries of the step.

        Returns:
            The content and the inverse sigmoid boxes of every decoder query, and the
            self-attention mask that keeps the denoising queries from the others.
        """
        # The denoising boxes come from the float32 ground truth: follow the parameters, like
        # the anchors, so the concatenation keeps the official dtypes under autocast. The
        # content comes from the label embedding, so it is in the dtype of the parameters.
        boxes_unact = denoising.boxes_unact.to(denoising.content.dtype)
        content = torch.concat([denoising.content, selection.content], dim=1)
        ref_points_unact = torch.concat([boxes_unact, selection.boxes_unact], dim=1)
        return content, ref_points_unact, denoising.attn_mask

    @staticmethod
    def split(
        out_logits: Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
        out_bboxes: Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
        denoising: ContrastiveDenoisingQueries,
    ) -> tuple[
        Float[Tensor, "num_output_layers batch_size num_queries num_classes"],
        Float[Tensor, "num_output_layers batch_size num_queries 4"],
        RTDETRv2DenoisingOutputs,
    ]:
        """Split the predictions of the denoising queries from the selected ones.

        Args:
            out_logits: Logits of every layer and decoder query.
            out_bboxes: Boxes of every layer and decoder query.
            denoising: Denoising queries of the step.

        Returns:
            The logits and boxes of the selected queries, and the denoising outputs.
        """
        split = [denoising.num_queries, out_logits.shape[2] - denoising.num_queries]
        dn_out_logits, out_logits = torch.split(out_logits, split, dim=2)
        dn_out_bboxes, out_bboxes = torch.split(out_bboxes, split, dim=2)
        return (
            out_logits,
            out_bboxes,
            RTDETRv2DenoisingOutputs(
                cls_scores=dn_out_logits,
                bbox_preds=dn_out_bboxes,
                positive_indices=denoising.positive_indices,
                num_groups=denoising.num_groups,
            ),
        )
