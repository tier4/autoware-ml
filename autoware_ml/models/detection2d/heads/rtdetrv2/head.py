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

"""RT-DETRv2 head, ported from the official code (lyuwenyu/RT-DETR@df2a96c):
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

The head projects the encoder outputs into the memory of the decoder, selects the top tokens as
the initial queries and their boxes (:class:`RTDETRv2QuerySelector`), and refines the boxes
through deformable-attention decoder layers (:class:`RTDETRv2RefinementDecoder`). In training,
contrastive denoising queries run next to them (:class:`RTDETRv2DenoisingQueryGenerator`), and
:meth:`RTDETRv2Head.loss` scores every output with :class:`RTDETRv2Criterion`. Only the
configuration every official RT-DETRv2 config uses is kept: class-aware query selection, no
learned query content, and one decoder level per encoder output. The attention samples with
``grid_sample``; the "discrete" sampling of the ``*_dsp`` configs is not ported.

Parameter names match the official ``RTDETRTransformerv2``, except that the query selection and
the prediction heads of the decoder layers have modules of their own. Official checkpoints load
once the ``decoder.`` prefix is stripped, ``query_pos_head``, ``dec_score_head`` and
``dec_bbox_head`` are moved under ``decoder.``, ``enc_output``, ``enc_score_head`` and
``enc_bbox_head`` under ``query_selector.``, and the two anchor buffers, ``anchors`` and
``valid_mask``, are dropped: they are generated from ``eval_spatial_size`` here instead of
being saved.
"""

from __future__ import annotations

from collections.abc import Sequence

from jaxtyping import Float, Float32, Int
import torch
import torch.nn as nn
from torch import Tensor

from autoware_ml.dataclasses.models.detection2d.head_outputs import RTDETRv2HeadOutputs
from autoware_ml.models.common.layers.conv import build_conv_norm
from autoware_ml.models.detection2d.heads.rtdetrv2.criterion import RTDETRv2Criterion
from autoware_ml.models.detection2d.heads.rtdetrv2.decoder import RTDETRv2RefinementDecoder
from autoware_ml.models.detection2d.heads.rtdetrv2.denoising import (
    RTDETRv2DenoisingQueryGenerator,
    prepend_denoising_queries,
    split_denoising_outputs,
)
from autoware_ml.models.detection2d.heads.rtdetrv2.query_selector import RTDETRv2QuerySelector
from autoware_ml.models.detection2d.task_modules.assigners import HungarianAssigner2D
from autoware_ml.models.detection2d.task_modules.denoising import ContrastiveDenoisingQueries
from autoware_ml.models.detection2d.task_modules.match_costs import BBoxL1Cost2D, IoUCost2D
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost


class RTDETRv2Head(nn.Module):
    """RT-DETRv2 query selection, transformer decoder and prediction heads."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        num_queries: int = 300,
        feat_channels: Sequence[int] = (256, 256, 256),
        feat_strides: Sequence[int] = (8, 16, 32),
        num_points: int | Sequence[int] = 4,
        num_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_denoising: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        eval_spatial_size: Sequence[int] | None = None,
        eval_idx: int = -1,
        anchor_border_margin: float = 1e-2,
        assigner: HungarianAssigner2D = HungarianAssigner2D(
            cls_cost=ClassificationCost(weight=2.0),
            reg_cost=BBoxL1Cost2D(weight=5.0),
            iou_cost=IoUCost2D(weight=2.0),
            centers2d_cost=None,
        ),
        loss_vfl_weight: float = 1.0,
        loss_bbox_weight: float = 5.0,
        loss_giou_weight: float = 2.0,
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
    ) -> None:
        """Initialize the head.

        Args:
            num_classes: Number of object classes.
            hidden_dim: Query and memory dimension.
            num_queries: Number of queries selected from the encoder tokens.
            feat_channels: Channel count of each encoder output level.
            feat_strides: Stride of each encoder output level.
            num_points: Deformable-attention sampling points per head and level, or one
                count per level.
            num_heads: Number of attention heads.
            num_layers: Number of decoder layers run in training.
            dim_feedforward: Feed-forward dimension of the decoder layers.
            dropout: Dropout of the decoder layers.
            num_denoising: Target number of positive denoising queries per image in training;
                0 disables them. Each has a negative twin, so the decoder gets about twice as
                many, and twice the largest box count of the batch when that count exceeds
                this value.
            label_noise_ratio: Twice the probability that the label of a denoising query is
                replaced by a random class.
            box_noise_scale: Box noise of the denoising queries, relative to half the box
                size.
            eval_spatial_size: Input ``(height, width)`` whose anchors are cached for
                inference, a multiple of every stride: the cache is used when the levels are
                ``eval_spatial_size / stride`` large, so other sizes, and training, generate
                the anchors on the fly instead.
            eval_idx: Decoder layer whose prediction inference returns; negative values count
                from the end.
            anchor_border_margin: Anchors whose center is closer than this to the image border,
                in normalized coordinates, are masked out (``eps`` in the official code). Their
                width and height are checked against the same bounds, which every anchor
                passes while the margin is below ``BASE_ANCHOR_SIZE``.
            assigner: Hungarian assigner of the queries to the ground truth in :meth:`loss`;
                the default matches as the ``HungarianMatcher`` of RT-DETR, with the class, L1
                and GIoU costs weighted 2, 5 and 2.
            loss_vfl_weight: Weight of the varifocal classification loss.
            loss_bbox_weight: Weight of the box L1 loss.
            loss_giou_weight: Weight of the GIoU loss.
            vfl_alpha: Weight of the background terms of the varifocal loss.
            vfl_gamma: Exponent of the predicted score in the background weight of the
                varifocal loss.

        Raises:
            ValueError: If ``feat_channels`` and ``feat_strides`` differ in length,
                ``num_denoising`` is negative, ``eval_spatial_size`` is not a multiple of every
                stride, or ``eval_idx`` selects no layer.
        """
        super().__init__()
        if len(feat_channels) != len(feat_strides):
            raise ValueError(
                "feat_channels and feat_strides must describe the same levels, got "
                f"{list(feat_channels)} and {list(feat_strides)}."
            )
        if num_denoising < 0:
            raise ValueError(f"num_denoising must be 0 or positive, got {num_denoising}.")

        self.input_proj = nn.ModuleList(
            build_conv_norm(channels, hidden_dim, 1) for channels in feat_channels
        )

        self.decoder = RTDETRv2RefinementDecoder(
            num_layers,
            num_classes,
            hidden_dim,
            num_heads,
            dim_feedforward,
            dropout,
            len(feat_channels),
            num_points,
            eval_idx,
        )

        self.denoising: RTDETRv2DenoisingQueryGenerator | None = None
        self.denoising_class_embed: nn.Embedding | None = None
        if num_denoising > 0:
            self.denoising = RTDETRv2DenoisingQueryGenerator(
                num_classes, num_queries, num_denoising, label_noise_ratio, box_noise_scale
            )
            self.denoising_class_embed = nn.Embedding(
                num_classes + 1, hidden_dim, padding_idx=num_classes
            )
            nn.init.normal_(self.denoising_class_embed.weight[:-1])

        self.query_selector = RTDETRv2QuerySelector(
            num_classes,
            hidden_dim,
            num_queries,
            feat_strides,
            eval_spatial_size,
            anchor_border_margin,
        )

        self.criterion = RTDETRv2Criterion(
            assigner, loss_vfl_weight, loss_bbox_weight, loss_giou_weight, vfl_alpha, vfl_gamma
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize the input projection with Xavier uniform."""
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj.conv.weight)

    def _build_memory(
        self, feats: Sequence[Float[Tensor, "batch_size channels height width"]]
    ) -> tuple[Float[Tensor, "batch_size num_tokens hidden_dim"], list[list[int]]]:
        """Project the encoder outputs and flatten them into the memory of the decoder.

        Args:
            feats: Encoder output of every level.

        Returns:
            The tokens of every level, flattened row by row and concatenated level by level,
            and the ``(height, width)`` of each level.

        Raises:
            ValueError: If ``feats`` does not hold one map per level.
        """
        if len(feats) != len(self.input_proj):
            raise ValueError(
                f"feats must hold one map per level ({len(self.input_proj)}), got {len(feats)}."
            )
        feat_flatten = []
        spatial_shapes = []
        for proj, feat in zip(self.input_proj, feats, strict=True):
            projected = proj(feat)
            spatial_shapes.append(list(projected.shape[2:]))
            feat_flatten.append(projected.flatten(2).permute(0, 2, 1))
        return torch.concat(feat_flatten, 1), spatial_shapes

    def _generate_denoising(
        self,
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None,
    ) -> ContrastiveDenoisingQueries | None:
        """Build the denoising queries of a training step, if the head uses them.

        Args:
            gt_labels: Class index of every box of every image, padded past the valid count.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count.
            num_valid_boxes: Number of valid boxes of every image.

        Returns:
            The denoising queries, or None when ``num_denoising`` is 0.

        Raises:
            ValueError: If the ground truth is missing with denoising.
        """
        if self.denoising is None or self.denoising_class_embed is None:
            return None
        return self.denoising.generate(
            gt_labels, gt_boxes, num_valid_boxes, self.denoising_class_embed
        )

    def forward(
        self,
        feats: Sequence[Float[Tensor, "batch_size channels height width"]],
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None = None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None = None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None = None,
    ) -> RTDETRv2HeadOutputs:
        """Run :meth:`_forward_training` in training and :meth:`_forward_inference` otherwise.

        Args:
            feats: Encoder output of every level of ``feat_channels``, exactly one per level,
                with at least ``num_queries`` tokens in all (the token count is not checked).
            gt_labels: Class index of every box of every image, padded past the valid count;
                required in training with denoising, not used at inference.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count; required in training with denoising, not
                used at inference.
            num_valid_boxes: Number of valid boxes of every image; required in training with
                denoising, not used at inference.

        Returns:
            The predictions of every decoder layer, the query selection and the denoising
            queries in training; of the ``eval_idx`` layer only at inference.

        Raises:
            ValueError: If ``feats`` does not hold one map per level, or the ground truth is
                missing in training with denoising.
        """
        if self.training:
            return self._forward_training(feats, gt_labels, gt_boxes, num_valid_boxes)
        return self._forward_inference(feats)

    def _forward_training(
        self,
        feats: Sequence[Float[Tensor, "batch_size channels height width"]],
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None,
    ) -> RTDETRv2HeadOutputs:
        """Predict with every decoder layer, the query selection and the denoising queries.

        Args:
            feats: Encoder output of every level of ``feat_channels``, exactly one per level,
                with at least ``num_queries`` tokens in all (the token count is not checked).
            gt_labels: Class index of every box of every image, padded past the valid count;
                required with denoising.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count; required with denoising.
            num_valid_boxes: Number of valid boxes of every image; required with denoising.

        Returns:
            The predictions of every decoder layer, the query selection and the denoising
            queries, for the losses.

        Raises:
            ValueError: If ``feats`` does not hold one map per level, or the ground truth is
                missing with denoising.
        """
        memory, spatial_shapes = self._build_memory(feats)
        denoising_queries = self._generate_denoising(gt_labels, gt_boxes, num_valid_boxes)
        selection = self.query_selector(memory, spatial_shapes)
        content, boxes_unact, attn_mask = prepend_denoising_queries(selection, denoising_queries)
        all_logits, all_bboxes = self.decoder(
            content, boxes_unact, memory, spatial_shapes, attn_mask
        )
        out_logits, out_bboxes, denoising_outputs = split_denoising_outputs(
            all_logits, all_bboxes, denoising_queries
        )
        return RTDETRv2HeadOutputs(
            all_cls_scores=out_logits,
            all_bbox_preds=out_bboxes,
            encoder_cls_scores=selection.encoder_cls_scores,
            encoder_bbox_preds=selection.encoder_bbox_preds,
            denoising=denoising_outputs,
        )

    def _forward_inference(
        self, feats: Sequence[Float[Tensor, "batch_size channels height width"]]
    ) -> RTDETRv2HeadOutputs:
        """Predict with the ``eval_idx`` decoder layer.

        Args:
            feats: Encoder output of every level of ``feat_channels``, exactly one per level,
                with at least ``num_queries`` tokens in all (the token count is not checked).

        Returns:
            The predictions of the ``eval_idx`` layer.

        Raises:
            ValueError: If ``feats`` does not hold one map per level.
        """
        memory, spatial_shapes = self._build_memory(feats)
        selection = self.query_selector(memory, spatial_shapes)
        out_logits, out_bboxes = self.decoder(
            selection.content, selection.boxes_unact, memory, spatial_shapes
        )
        return RTDETRv2HeadOutputs(all_cls_scores=out_logits, all_bbox_preds=out_bboxes)

    def loss(
        self,
        outputs: RTDETRv2HeadOutputs,
        gt_labels: Int[Tensor, "batch_size max_num_boxes"],
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"],
        num_valid_boxes: Int[Tensor, " batch_size"],
    ) -> dict[str, Float32[Tensor, ""]]:
        """Compute the losses of the outputs with :class:`RTDETRv2Criterion`.

        Args:
            outputs: Outputs of :meth:`forward` for the same ground truth.
            gt_labels: Class index of every box of every image, padded past the valid count.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count; the padded values are ignored.
            num_valid_boxes: Number of valid boxes of every image, the counts given to
                :meth:`forward`.

        Returns:
            The weighted losses by name.

        Raises:
            ValueError: If a count exceeds the padded width of the ground truth, or differs
                from the box count the denoising queries of ``outputs`` were built from.
        """
        return self.criterion(outputs, gt_labels, gt_boxes, num_valid_boxes)
