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
step with :func:`build_contrastive_denoising_queries`; :func:`prepend_denoising_queries` puts
them in front of the matching queries of the decoder, and :func:`split_denoising_outputs` takes
their predictions back out of the decoder output. Both pass the decoder input and output through
when there are no denoising queries.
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
    """Build the denoising queries of a training step.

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
            num_queries: Number of matching queries the denoising queries run next to.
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


def prepend_denoising_queries(
    selection: RTDETRv2QuerySelection, denoising_queries: ContrastiveDenoisingQueries | None
) -> tuple[
    Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
    Float[Tensor, "batch_size num_decoder_queries 4"],
    Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None,
]:
    """Put the denoising queries, if any, in front of the matching ones.

    Args:
        selection: Result of the query selection, which gives the matching queries.
        denoising_queries: Denoising queries of the step, or None.

    Returns:
        The content and the inverse sigmoid boxes of every decoder query, and the
        self-attention mask that keeps the denoising queries from the others, or None.
    """
    if denoising_queries is None:
        return selection.content, selection.boxes_unact, None
    # The denoising boxes come from the float32 ground truth: follow the parameters, like the
    # anchors, so the concatenation keeps the official dtypes under autocast. The content comes
    # from the label embedding, so it is in the dtype of the parameters.
    denoising_boxes_unact = denoising_queries.boxes_unact.to(denoising_queries.content.dtype)
    content = torch.concat([denoising_queries.content, selection.content], dim=1)
    boxes_unact = torch.concat([denoising_boxes_unact, selection.boxes_unact], dim=1)
    return content, boxes_unact, denoising_queries.attn_mask


def split_denoising_outputs(
    all_logits: Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
    all_bboxes: Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
    denoising_queries: ContrastiveDenoisingQueries | None,
) -> tuple[
    Float[Tensor, "num_output_layers batch_size num_queries num_classes"],
    Float[Tensor, "num_output_layers batch_size num_queries 4"],
    RTDETRv2DenoisingOutputs | None,
]:
    """Split the predictions of the denoising queries, if any, from the matching ones.

    Args:
        all_logits: Logits of every layer and decoder query.
        all_bboxes: Boxes of every layer and decoder query.
        denoising_queries: Denoising queries of the step, or None.

    Returns:
        The logits and boxes of the matching queries, and the denoising outputs or None.
    """
    if denoising_queries is None:
        return all_logits, all_bboxes, None
    num_denoising_queries = denoising_queries.num_queries
    sizes = [num_denoising_queries, all_logits.shape[2] - num_denoising_queries]
    denoising_logits, matching_logits = torch.split(all_logits, sizes, dim=2)
    denoising_bboxes, matching_bboxes = torch.split(all_bboxes, sizes, dim=2)
    return (
        matching_logits,
        matching_bboxes,
        RTDETRv2DenoisingOutputs(
            cls_scores=denoising_logits,
            bbox_preds=denoising_bboxes,
            positive_indices=denoising_queries.positive_indices,
            num_groups=denoising_queries.num_groups,
        ),
    )
