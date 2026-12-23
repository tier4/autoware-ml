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
from autoware_ml.models.common.functional import inverse_sigmoid
from autoware_ml.models.common.layers.conv import build_conv_norm
from autoware_ml.models.detection2d.layers.rtdetrv2_decoder_layers import (
    RTDETRv2DecoderLayer,
    RTDETRv2MemoryProjection,
    RTDETRv2MLP,
    RTDETRv2RefinementDecoder,
)
from autoware_ml.models.detection2d.task_modules.denoising import (
    INVERSE_SIGMOID_EPS,
    ContrastiveDenoisingQueries,
    build_contrastive_denoising_queries,
)

# Size of the anchors on the finest level, relative to the image size; doubled on each coarser
# level. The grid_size constant of the official code.
BASE_ANCHOR_SIZE = 0.05


@dataclass(frozen=True)
class RTDETRv2QuerySelection:
    """Result of the query selection: the initial queries and the outputs for its loss.

    Attributes:
        content: Initial content of every selected query, detached from the query selection.
        boxes_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` box of every selected
            query, detached from the query selection.
        encoder_cls_scores: Class logits the query selection gave the selected tokens.
        encoder_bbox_preds: Normalized ``(cx, cy, w, h)`` boxes the query selection gave the
            selected tokens.
    """

    content: Float[Tensor, "batch_size num_queries hidden_dim"]
    boxes_unact: Float[Tensor, "batch_size num_queries 4"]
    encoder_cls_scores: Float[Tensor, "batch_size num_queries num_classes"]
    encoder_bbox_preds: Float[Tensor, "batch_size num_queries 4"]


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
            anchor_border_margin: Anchors whose center is closer than this to the image border,
                in normalized coordinates, are masked out (``eps`` in the official code). Their
                width and height are checked against the same bounds, which every anchor
                passes while the margin is below ``BASE_ANCHOR_SIZE``.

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

        self.enc_output = RTDETRv2MemoryProjection(hidden_dim)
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
            feat = proj(feat)
            spatial_shapes.append(list(feat.shape[2:]))
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
        return torch.concat(feat_flatten, 1), spatial_shapes

    @staticmethod
    def _generate_anchors(
        spatial_shapes: Sequence[Sequence[int]], border_margin: float
    ) -> tuple[Float32[Tensor, "1 num_tokens 4"], Bool[Tensor, "1 num_tokens 1"]]:
        """Build one anchor box per memory token.

        Each anchor is centered on its token, with a size of ``BASE_ANCHOR_SIZE`` of the image
        on the finest level, doubled on each coarser one.

        Args:
            spatial_shapes: ``(height, width)`` of each memory level.
            border_margin: Anchors whose center is closer than this to the image border, in
                normalized coordinates, are masked out. Their width and height are checked
                against the same bounds, which every anchor passes while the margin is below
                ``BASE_ANCHOR_SIZE``.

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
            wh = torch.ones_like(grid_xy) * BASE_ANCHOR_SIZE * (2.0**level)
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
        masked_memory = valid_mask.to(memory.dtype) * memory

        output_memory = self.enc_output(masked_memory)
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
            boxes_unact=enc_topk_bbox_unact.detach(),
            encoder_cls_scores=enc_topk_logits,
            encoder_bbox_preds=enc_topk_bboxes,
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
            return selection.content, selection.boxes_unact, None
        # The denoising boxes come from the float32 ground truth: follow the parameters, like
        # the anchors, so the concatenation keeps the official dtypes under autocast. The
        # content comes from the decoder's own label embedding, so it already does.
        boxes_unact = denoising.boxes_unact.to(self.enc_score_head.weight.dtype)
        content = torch.concat([denoising.content, selection.content], dim=1)
        ref_points_unact = torch.concat([boxes_unact, selection.boxes_unact], dim=1)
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
        selection = self._select_queries(memory, spatial_shapes)
        out_logits, out_bboxes = self.decoder(
            selection.content, selection.boxes_unact, memory, spatial_shapes
        )
        return RTDETRv2HeadOutputs(all_cls_scores=out_logits, all_bbox_preds=out_bboxes)
