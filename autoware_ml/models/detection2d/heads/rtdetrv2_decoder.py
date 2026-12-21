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

"""RT-DETRv2 transformer decoder, ported from the official code (lyuwenyu/RT-DETR@df2a96c):
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

The decoder scores every encoder token, takes the top ones as the initial queries and their
boxes, and refines the boxes through deformable-attention decoder layers. In training,
contrastive denoising queries run next to them. Only the configuration every official
RT-DETRv2 config uses is kept: class-aware query selection, no learned query content, and one
decoder level per encoder output. The attention samples with ``grid_sample``; the "discrete"
sampling of the ``*_dsp`` configs is not ported.

Parameter names match the official code, except that the prediction heads of the decoder
layers belong to :class:`RTDETRv2RefinementDecoder`. Official checkpoints load once the
``decoder.`` prefix is stripped, ``query_pos_head``, ``dec_score_head`` and ``dec_bbox_head``
are moved under ``decoder.``, and the two anchor buffers, ``anchors`` and ``valid_mask``, are
dropped: they are generated from ``eval_spatial_size`` here instead of being saved.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from jaxtyping import Bool, Float, Float32, Int
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from autoware_ml.dataclasses.models.detection2d.head_outputs import (
    RTDETRv2DenoisingOutputs,
    RTDETRv2HeadOutputs,
)
from autoware_ml.geometry.bbox_2d.base_bbox2d import BaseBBoxes2D
from autoware_ml.losses.detection2d.varifocal import VarifocalLoss
from autoware_ml.models.common.functional import inverse_sigmoid
from autoware_ml.models.common.layers.conv import build_conv_norm
from autoware_ml.models.detection2d.layers.rtdetrv2_decoder_layers import (
    RTDETRv2DecoderLayer,
    RTDETRv2EncoderOutput,
    RTDETRv2MLP,
    RTDETRv2RefinementDecoder,
)
from autoware_ml.models.detection2d.task_modules.assigners import HungarianAssigner2D
from autoware_ml.models.detection2d.task_modules.denoising import (
    INVERSE_SIGMOID_EPS,
    ContrastiveDenoisingQueries,
    build_contrastive_denoising_queries,
)
from autoware_ml.models.detection2d.task_modules.match_costs import BBoxL1Cost2D, IoUCost2D
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.utils.distributed import reduce_mean_count

# Size of the anchors on the finest level, relative to the image size; doubled on each coarser
# level. A constant of the official code.
ANCHOR_GRID_SIZE = 0.05


@dataclass(frozen=True)
class RTDETRv2QuerySelection:
    """Result of the query selection: the initial queries and the outputs for its loss.

    Attributes:
        content: Initial content of every selected query, detached from the query selection.
        ref_points_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` box of every
            selected query, detached from the query selection.
        enc_topk_logits: Class logits the query selection gave the selected tokens.
        enc_topk_bboxes: Normalized ``(cx, cy, w, h)`` boxes the query selection gave the
            selected tokens.
    """

    content: Float[Tensor, "batch_size num_queries hidden_dim"]
    ref_points_unact: Float[Tensor, "batch_size num_queries 4"]
    enc_topk_logits: Float[Tensor, "batch_size num_queries num_classes"]
    enc_topk_bboxes: Float[Tensor, "batch_size num_queries 4"]


class RTDETRv2Decoder(nn.Module):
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
        """Initialize the decoder.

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
            anchor_border_margin: Anchors closer than this to the image border, in normalized
                coordinates, are masked out (``eps`` in the official code).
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

        self.feat_strides = [int(s) for s in feat_strides]
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.anchor_border_margin = anchor_border_margin
        self.assigner = assigner
        self.loss_vfl = VarifocalLoss(alpha=vfl_alpha, gamma=vfl_gamma)
        self.loss_vfl_weight = loss_vfl_weight
        self.loss_bbox_weight = loss_bbox_weight
        self.loss_giou_weight = loss_giou_weight

        self.input_proj = nn.ModuleList(
            build_conv_norm(channels, hidden_dim, 1) for channels in feat_channels
        )

        decoder_layer = RTDETRv2DecoderLayer(
            hidden_dim, num_heads, dim_feedforward, dropout, len(feat_channels), num_points
        )
        self.decoder = RTDETRv2RefinementDecoder(
            decoder_layer, num_layers, num_classes, hidden_dim, eval_idx
        )

        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        self.denoising_class_embed: nn.Embedding | None = None
        if num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(
                num_classes + 1, hidden_dim, padding_idx=num_classes
            )
            nn.init.normal_(self.denoising_class_embed.weight[:-1])

        self.enc_output = RTDETRv2EncoderOutput(hidden_dim)
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = RTDETRv2MLP(hidden_dim, hidden_dim, 4, 3)

        # Non-persistent, unlike the official code, so the cache follows eval_spatial_size.
        self._anchor_spatial_shapes: list[list[int]] | None = None
        if eval_spatial_size is not None:
            eval_height, eval_width = eval_spatial_size
            # Otherwise the cached level sizes, rounded down, never match the encoder output
            # and the cache is silently unused.
            if any(eval_height % s or eval_width % s for s in self.feat_strides):
                raise ValueError(
                    f"eval_spatial_size must be a multiple of every stride {self.feat_strides}, "
                    f"got {list(eval_spatial_size)}."
                )
            self._anchor_spatial_shapes = [
                [eval_height // s, eval_width // s] for s in self.feat_strides
            ]
            anchors, valid_mask = self._generate_anchors(
                self._anchor_spatial_shapes, anchor_border_margin
            )
            self.register_buffer("anchors", anchors, persistent=False)
            self.register_buffer("valid_mask", valid_mask, persistent=False)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Start every class at a 1% score and every box at its anchor."""
        bias = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.enc_score_head.bias, bias)
        nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        nn.init.xavier_uniform_(self.enc_output.proj.weight)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj.conv.weight)

    def _get_encoder_input(
        self, feats: Sequence[Float[Tensor, "batch_size channels height width"]]
    ) -> tuple[Float[Tensor, "batch_size num_tokens hidden_dim"], list[list[int]]]:
        """Project the encoder outputs and flatten them into one token sequence.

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
            feat = proj(feat)
            spatial_shapes.append(list(feat.shape[2:]))
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
        return torch.concat(feat_flatten, 1), spatial_shapes

    @staticmethod
    def _generate_anchors(
        spatial_shapes: Sequence[Sequence[int]], border_margin: float
    ) -> tuple[Float32[Tensor, "1 num_tokens 4"], Bool[Tensor, "1 num_tokens 1"]]:
        """Build one anchor box per memory token.

        Each anchor is centered on its token, with a size of ``ANCHOR_GRID_SIZE`` of the image
        on the finest level, doubled on each coarser one.

        Args:
            spatial_shapes: ``(height, width)`` of each memory level.
            border_margin: Anchors closer than this to the image border, in normalized
                coordinates, are masked out.

        Returns:
            The inverse sigmoid of every anchor, +inf for the masked ones, and the mask of the
            others, in float32 on the CPU; the caller moves them.
        """
        anchors = []
        for level, (height, width) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(height), torch.arange(width), indexing="ij"
            )
            grid_xy = torch.stack([grid_x, grid_y], dim=-1)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / torch.tensor(
                [width, height], dtype=torch.float32
            )
            wh = torch.ones_like(grid_xy) * ANCHOR_GRID_SIZE * (2.0**level)
            anchors.append(torch.concat([grid_xy, wh], dim=-1).reshape(-1, height * width, 4))

        anchors = torch.concat(anchors, dim=1)
        valid_mask = ((anchors > border_margin) & (anchors < 1 - border_margin)).all(
            -1, keepdim=True
        )
        anchors = inverse_sigmoid(anchors, eps=INVERSE_SIGMOID_EPS)
        anchors = torch.where(valid_mask, anchors, torch.inf)
        return anchors, valid_mask

    def _anchors(
        self, spatial_shapes: Sequence[Sequence[int]], device: torch.device
    ) -> tuple[Float[Tensor, "1 num_tokens 4"], Bool[Tensor, "1 num_tokens 1"]]:
        """Return the anchors of the memory tokens, cached at inference when the sizes match.

        Args:
            spatial_shapes: ``(height, width)`` of each memory level.
            device: Device of the memory.

        Returns:
            The inverse sigmoid of every anchor, +inf for the masked ones, in the dtype of the
            parameters, and the mask of the others.
        """
        # Compared as lists: a tuple never equals the list of the cache.
        cache_fits = [list(shape) for shape in spatial_shapes] == self._anchor_spatial_shapes
        if not self.training and cache_fits:
            return self.anchors, self.valid_mask
        anchors, valid_mask = self._generate_anchors(spatial_shapes, self.anchor_border_margin)
        # Follow the parameters, as the cached buffers do: a bfloat16 decoder needs bfloat16
        # anchors, while under autocast they stay float32 as in the official code.
        return anchors.to(device, self.enc_score_head.weight.dtype), valid_mask.to(device)

    def _select_queries(
        self,
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        spatial_shapes: Sequence[Sequence[int]],
    ) -> RTDETRv2QuerySelection:
        """Score every memory token and select the top ``num_queries`` as initial queries.

        Args:
            memory: Encoder tokens of every level, flattened and concatenated.
            spatial_shapes: ``(height, width)`` of each memory level.

        Returns:
            The selected queries and the query selection outputs.
        """
        anchors, valid_mask = self._anchors(spatial_shapes, memory.device)
        memory = valid_mask.to(memory.dtype) * memory

        output_memory = self.enc_output(memory)
        enc_outputs_logits = self.enc_score_head(output_memory)
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors

        # Class-aware selection: the tokens with the highest score of any class. As in the
        # official code, the zeroed border tokens all share one score and are not excluded, so
        # they are selected when fewer than num_queries other tokens score higher.
        _, topk_ind = torch.topk(enc_outputs_logits.max(-1).values, self.num_queries, dim=-1)
        topk_ind = topk_ind.unsqueeze(-1)
        enc_topk_bbox_unact = enc_outputs_coord_unact.gather(
            dim=1, index=topk_ind.repeat(1, 1, enc_outputs_coord_unact.shape[-1])
        )
        enc_topk_logits = enc_outputs_logits.gather(
            dim=1, index=topk_ind.repeat(1, 1, enc_outputs_logits.shape[-1])
        )
        enc_topk_memory = output_memory.gather(
            dim=1, index=topk_ind.repeat(1, 1, output_memory.shape[-1])
        )
        enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)

        return RTDETRv2QuerySelection(
            content=enc_topk_memory.detach(),
            ref_points_unact=enc_topk_bbox_unact.detach(),
            enc_topk_logits=enc_topk_logits,
            enc_topk_bboxes=enc_topk_bboxes,
        )

    def _build_denoising(
        self,
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None,
    ) -> ContrastiveDenoisingQueries | None:
        """Build the denoising queries of a training step, if the decoder uses them.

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
        if self.denoising_class_embed is None:
            return None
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
            self.denoising_class_embed,
            num_denoising=self.num_denoising,
            label_noise_ratio=self.label_noise_ratio,
            box_noise_scale=self.box_noise_scale,
        )

    def _prepend_denoising(
        self, selection: RTDETRv2QuerySelection, denoising: ContrastiveDenoisingQueries | None
    ) -> tuple[
        Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        Float[Tensor, "batch_size num_decoder_queries 4"],
        Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None,
    ]:
        """Put the denoising queries, if any, in front of the selected ones.

        Args:
            selection: Result of the query selection.
            denoising: Denoising queries of the step, or None.

        Returns:
            The content and the inverse sigmoid boxes of every decoder query, and the
            self-attention mask that keeps the denoising queries from the others, or None.
        """
        if denoising is None:
            return selection.content, selection.ref_points_unact, None
        # The denoising boxes come from the float32 ground truth: follow the parameters, like
        # the anchors, so the concatenation keeps the official dtypes under autocast. The
        # content comes from the decoder's own label embedding, so it already does.
        boxes_unact = denoising.boxes_unact.to(self.enc_score_head.weight.dtype)
        content = torch.concat([denoising.content, selection.content], dim=1)
        ref_points_unact = torch.concat([boxes_unact, selection.ref_points_unact], dim=1)
        return content, ref_points_unact, denoising.attn_mask

    def _split_denoising(
        self,
        out_logits: Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
        out_bboxes: Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
        denoising: ContrastiveDenoisingQueries | None,
    ) -> tuple[
        Float[Tensor, "num_output_layers batch_size num_queries num_classes"],
        Float[Tensor, "num_output_layers batch_size num_queries 4"],
        RTDETRv2DenoisingOutputs | None,
    ]:
        """Split the predictions of the denoising queries, if any, from the selected ones.

        Args:
            out_logits: Logits of every layer and decoder query.
            out_bboxes: Boxes of every layer and decoder query.
            denoising: Denoising queries of the step, or None.

        Returns:
            The logits and boxes of the selected queries, and the denoising outputs or None.
        """
        if denoising is None:
            return out_logits, out_bboxes, None
        split = [denoising.num_queries, self.num_queries]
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

    def forward(
        self,
        feats: Sequence[Float[Tensor, "batch_size channels height width"]],
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None = None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None = None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None = None,
    ) -> RTDETRv2HeadOutputs:
        """Run :meth:`forward_training` in training and :meth:`forward_inference` otherwise.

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
            return self.forward_training(feats, gt_labels, gt_boxes, num_valid_boxes)
        return self.forward_inference(feats)

    def forward_training(
        self,
        feats: Sequence[Float[Tensor, "batch_size channels height width"]],
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None = None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None = None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None = None,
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
        memory, spatial_shapes = self._get_encoder_input(feats)
        denoising = self._build_denoising(gt_labels, gt_boxes, num_valid_boxes)
        selection = self._select_queries(memory, spatial_shapes)
        content, ref_points_unact, attn_mask = self._prepend_denoising(selection, denoising)
        out_logits, out_bboxes = self.decoder(
            content, ref_points_unact, memory, spatial_shapes, attn_mask
        )
        out_logits, out_bboxes, denoising_outputs = self._split_denoising(
            out_logits, out_bboxes, denoising
        )
        return RTDETRv2HeadOutputs(
            all_cls_scores=out_logits,
            all_bbox_preds=out_bboxes,
            encoder_cls_scores=selection.enc_topk_logits,
            encoder_bbox_preds=selection.enc_topk_bboxes,
            denoising=denoising_outputs,
        )

    def forward_inference(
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
        memory, spatial_shapes = self._get_encoder_input(feats)
        selection = self._select_queries(memory, spatial_shapes)
        out_logits, out_bboxes = self.decoder(
            selection.content, selection.ref_points_unact, memory, spatial_shapes
        )
        return RTDETRv2HeadOutputs(all_cls_scores=out_logits, all_bbox_preds=out_bboxes)

    def loss(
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
            outputs: Outputs of :meth:`forward`.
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
            outputs: Outputs of :meth:`forward`.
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
            outputs: Outputs of :meth:`forward`.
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
