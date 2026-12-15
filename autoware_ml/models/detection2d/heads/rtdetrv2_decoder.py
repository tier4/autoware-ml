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

Parameter names match the official code, so its checkpoints load with ``strict=True`` once the
``decoder.`` prefix is stripped and the two anchor buffers, ``anchors`` and ``valid_mask``, are
dropped: they are generated from ``eval_spatial_size`` here instead of being saved.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import copy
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
from autoware_ml.models.detection2d.layers.ms_deformable_attention import MSDeformableAttention
from autoware_ml.models.detection2d.task_modules.assigners import HungarianAssigner2D
from autoware_ml.models.detection2d.task_modules.denoising import (
    INVERSE_SIGMOID_EPS,
    ContrastiveDenoisingQueries,
    build_contrastive_denoising_queries,
)
from autoware_ml.models.detection2d.task_modules.match_costs import BBoxL1Cost2D, IoUCost2D
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.utils.distributed import reduce_mean_count


class RTDETRv2MLP(nn.Module):
    """Linear layers with a ReLU between each two, the official ``MLP``."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        """Initialize the MLP.

        Args:
            input_dim: Input dimension.
            hidden_dim: Output dimension of every layer but the last.
            output_dim: Output dimension.
            num_layers: Number of linear layers.
        """
        super().__init__()
        dims = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim, *dims], [*dims, output_dim])
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Float[Tensor, "*batch input_dim"]) -> Float[Tensor, "*batch output_dim"]:
        """Apply the layers.

        Args:
            x: Input features.

        Returns:
            Output features.
        """
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)


class RTDETRv2DecoderLayer(nn.Module):
    """Post-norm decoder layer: self-attention, deformable cross-attention, ReLU FFN.

    This is the official ``TransformerDecoderLayer``, named apart from ``torch.nn``'s.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_levels: int = 4,
        num_points: int | Sequence[int] = 4,
    ) -> None:
        """Initialize the layer.

        Args:
            d_model: Query dimension.
            num_heads: Number of attention heads.
            dim_feedforward: Hidden dimension of the feed-forward network.
            dropout: Dropout probability.
            num_levels: Number of memory levels.
            num_points: Sampling points per head and level, or one count per level.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformableAttention(d_model, num_heads, num_levels, num_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.ReLU(inplace=True)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)

    def forward(
        self,
        target: Float[Tensor, "batch_size num_decoder_queries d_model"],
        reference_points: Float[Tensor, "batch_size num_decoder_queries 1 4"],
        memory: Float[Tensor, "batch_size num_tokens d_model"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None = None,
        query_pos_embed: Float[Tensor, "batch_size num_decoder_queries d_model"] | None = None,
    ) -> Float[Tensor, "batch_size num_decoder_queries d_model"]:
        """Update the queries.

        Args:
            target: Query content.
            reference_points: ``(cx, cy, w, h)`` reference box of every query, normalized by
                the image size.
            memory: Encoder tokens of every level, flattened row by row and concatenated
                level by level.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            attn_mask: Self-attention mask, True where attention is blocked.
            query_pos_embed: Query position embedding, added to the self-attention queries and
                keys and to the cross-attention queries.

        Returns:
            Updated query content.
        """
        q = k = target if query_pos_embed is None else target + query_pos_embed
        attended, _ = self.self_attn(q, k, value=target, attn_mask=attn_mask, need_weights=False)
        target = self.norm1(target + self.dropout1(attended))

        query = target if query_pos_embed is None else target + query_pos_embed
        attended = self.cross_attn(query, reference_points, memory, memory_spatial_shapes)
        target = self.norm2(target + self.dropout2(attended))

        ffn = self.linear2(self.dropout3(self.activation(self.linear1(target))))
        return self.norm3(target + self.dropout4(ffn))


class RTDETRv2RefinementDecoder(nn.Module):
    """Decoder layers with iterative box refinement, the official ``TransformerDecoder``.

    Every layer predicts a box offset relative to the box of the previous layer. Training
    runs every layer and returns all of their predictions for the auxiliary losses.
    Inference stops after ``eval_idx``, so a model trained with N layers can be deployed
    with fewer.
    """

    def __init__(
        self, decoder_layer: RTDETRv2DecoderLayer, num_layers: int, eval_idx: int = -1
    ) -> None:
        """Initialize the decoder.

        Args:
            decoder_layer: Layer to replicate.
            num_layers: Number of layers.
            eval_idx: Index of the layer whose prediction inference returns; negative
                values count from the end.

        Raises:
            ValueError: If ``eval_idx`` selects no layer.
        """
        super().__init__()
        if not -num_layers <= eval_idx < num_layers:
            raise ValueError(
                f"eval_idx must select one of the {num_layers} layers, got {eval_idx}."
            )
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    def forward(
        self,
        target: Float[Tensor, "batch_size num_decoder_queries d_model"],
        ref_points_unact: Float[Tensor, "batch_size num_decoder_queries 4"],
        memory: Float[Tensor, "batch_size num_tokens d_model"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        query_pos_head: nn.Module,
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None = None,
    ) -> tuple[
        Float[Tensor, "num_outputs batch_size num_decoder_queries 4"],
        Float[Tensor, "num_outputs batch_size num_decoder_queries num_classes"],
    ]:
        """Run the layers.

        Args:
            target: Initial query content.
            ref_points_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` boxes.
            memory: Encoder tokens of every level, flattened and concatenated.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            bbox_head: Box refinement head of every layer.
            score_head: Classification head of every layer.
            query_pos_head: Maps a normalized box to a query position embedding.
            attn_mask: Self-attention mask, True where attention is blocked.

        Returns:
            Boxes and logits of every layer in training, of the ``eval_idx`` layer only at
            inference.
        """
        dec_out_bboxes = []
        dec_out_logits = []
        # The layers read the boxes detached; ref_points keeps their gradient for the loss.
        ref_points_detach = F.sigmoid(ref_points_unact)
        ref_points = ref_points_detach

        output = target
        for i, layer in enumerate(self.layers):
            query_pos_embed = query_pos_head(ref_points_detach)
            output = layer(
                output,
                ref_points_detach.unsqueeze(2),
                memory,
                memory_spatial_shapes,
                attn_mask,
                query_pos_embed,
            )
            inter_ref_bbox = F.sigmoid(
                bbox_head[i](output) + inverse_sigmoid(ref_points_detach, eps=INVERSE_SIGMOID_EPS)
            )

            # Training: every layer, for the auxiliary losses. Inference: eval_idx only.
            if self.training:
                dec_out_logits.append(score_head[i](output))
                if i == 0:
                    # The initial boxes are already detached.
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    # Look forward twice (DINO): inter_ref_bbox with the gradient of the
                    # previous boxes, so this loss also trains the previous layer.
                    dec_out_bboxes.append(
                        F.sigmoid(
                            bbox_head[i](output)
                            + inverse_sigmoid(ref_points, eps=INVERSE_SIGMOID_EPS)
                        )
                    )
            elif i == self.eval_idx:
                dec_out_logits.append(score_head[i](output))
                dec_out_bboxes.append(inter_ref_bbox)
                break

            ref_points = inter_ref_bbox
            ref_points_detach = inter_ref_bbox.detach()

        return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits)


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
            nn.Sequential(
                OrderedDict(
                    [
                        ("conv", nn.Conv2d(channels, hidden_dim, 1, bias=False)),
                        ("norm", nn.BatchNorm2d(hidden_dim)),
                    ]
                )
            )
            for channels in feat_channels
        )

        decoder_layer = RTDETRv2DecoderLayer(
            hidden_dim, num_heads, dim_feedforward, dropout, len(feat_channels), num_points
        )
        self.decoder = RTDETRv2RefinementDecoder(decoder_layer, num_layers, eval_idx)

        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        if num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(
                num_classes + 1, hidden_dim, padding_idx=num_classes
            )
            nn.init.normal_(self.denoising_class_embed.weight[:-1])

        self.query_pos_head = RTDETRv2MLP(4, 2 * hidden_dim, hidden_dim, 2)

        self.enc_output = nn.Sequential(
            OrderedDict(
                [("proj", nn.Linear(hidden_dim, hidden_dim)), ("norm", nn.LayerNorm(hidden_dim))]
            )
        )
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = RTDETRv2MLP(hidden_dim, hidden_dim, 4, 3)

        self.dec_score_head = nn.ModuleList(
            nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)
        )
        self.dec_bbox_head = nn.ModuleList(
            RTDETRv2MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)
        )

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
            anchors, valid_mask = self._generate_anchors(self._anchor_spatial_shapes)
            self.register_buffer("anchors", anchors, persistent=False)
            self.register_buffer("valid_mask", valid_mask, persistent=False)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Start every class at a 1% score and every box at its anchor or reference."""
        bias = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.enc_score_head.bias, bias)
        nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        for score_head, bbox_head in zip(self.dec_score_head, self.dec_bbox_head):
            nn.init.constant_(score_head.bias, bias)
            nn.init.constant_(bbox_head.layers[-1].weight, 0)
            nn.init.constant_(bbox_head.layers[-1].bias, 0)
        nn.init.xavier_uniform_(self.enc_output[0].weight)
        nn.init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        nn.init.xavier_uniform_(self.query_pos_head.layers[1].weight)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight)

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

    def _generate_anchors(
        self,
        spatial_shapes: Sequence[Sequence[int]],
        grid_size: float = 0.05,
    ) -> tuple[Float32[Tensor, "1 num_tokens 4"], Bool[Tensor, "1 num_tokens 1"]]:
        """Build one anchor box per memory token.

        Each anchor is centered on its token, with a size of ``grid_size`` of the image on
        the finest level, doubled on each coarser one.

        Args:
            spatial_shapes: ``(height, width)`` of each memory level.
            grid_size: Anchor size on the finest level, relative to the image size.

        Returns:
            The inverse sigmoid of every anchor, +inf for the ones closer than
            ``anchor_border_margin`` to the border, and the mask of the others, in float32 on
            the CPU; the caller moves them.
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
            wh = torch.ones_like(grid_xy) * grid_size * (2.0**level)
            anchors.append(torch.concat([grid_xy, wh], dim=-1).reshape(-1, height * width, 4))

        anchors = torch.concat(anchors, dim=1)
        margin = self.anchor_border_margin
        valid_mask = ((anchors > margin) * (anchors < 1 - margin)).all(-1, keepdim=True)
        anchors = inverse_sigmoid(anchors, eps=INVERSE_SIGMOID_EPS)
        anchors = torch.where(valid_mask, anchors, torch.inf)
        return anchors, valid_mask

    def _get_decoder_input(
        self,
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        spatial_shapes: list[list[int]],
        denoising: ContrastiveDenoisingQueries | None = None,
    ) -> tuple[
        Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        Float[Tensor, "batch_size num_decoder_queries 4"],
        Float[Tensor, "batch_size num_queries num_classes"],
        Float[Tensor, "batch_size num_queries 4"],
    ]:
        """Score every memory token and select the top ``num_queries`` as initial queries.

        Args:
            memory: Encoder tokens of every level, flattened and concatenated.
            spatial_shapes: ``(height, width)`` of each memory level.
            denoising: Denoising queries to put in front of the selected ones.

        Returns:
            The initial query content and the inverse sigmoid of the initial boxes, the
            denoising queries first, both detached from the query selection; and the logits
            and the boxes the query selection gave the selected tokens, for its loss.
        """
        if not self.training and spatial_shapes == self._anchor_spatial_shapes:
            anchors, valid_mask = self.anchors, self.valid_mask
        else:
            anchors, valid_mask = self._generate_anchors(spatial_shapes)
            # Follow the parameters, as the cached buffers do: a bfloat16 decoder needs
            # bfloat16 anchors, while under autocast they stay float32 as in the official code.
            anchors = anchors.to(memory.device, self.enc_score_head.weight.dtype)
            valid_mask = valid_mask.to(memory.device)
        memory = valid_mask.to(memory.dtype) * memory

        output_memory = self.enc_output(memory)
        enc_outputs_logits = self.enc_score_head(output_memory)
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors

        # Class-aware selection: the tokens with the highest score of any class.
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

        # Initial queries, detached from the query selection, after the denoising ones.
        content = enc_topk_memory.detach()
        ref_points_unact = enc_topk_bbox_unact.detach()
        if denoising is not None:
            # The denoising boxes come from the float32 ground truth: follow the parameters,
            # like the anchors, so the concatenation keeps the official dtypes under autocast.
            # The content comes from the decoder's own label embedding, so it already does.
            boxes_unact = denoising.boxes_unact.to(self.enc_score_head.weight.dtype)
            ref_points_unact = torch.concat([boxes_unact, ref_points_unact], dim=1)
            content = torch.concat([denoising.content, content], dim=1)

        return content, ref_points_unact, enc_topk_logits, enc_topk_bboxes

    def forward(
        self,
        feats: Sequence[Float[Tensor, "batch_size channels height width"]],
        gt_labels: Int[Tensor, "batch_size max_num_boxes"] | None = None,
        gt_boxes: Float[Tensor, "batch_size max_num_boxes 4"] | None = None,
        num_valid_boxes: Int[Tensor, " batch_size"] | None = None,
    ) -> RTDETRv2HeadOutputs:
        """Predict the boxes and class logits of the queries.

        Args:
            feats: Encoder output of every level of ``feat_channels``, exactly one per level,
                with at least ``num_queries`` tokens in all (the token count is not checked).
            gt_labels: Class index of every box of every image, padded past the valid count;
                required in training with denoising.
            gt_boxes: ``(cx, cy, w, h)`` of every box of every image, normalized by the image
                size, padded past the valid count; required in training with denoising.
            num_valid_boxes: Number of valid boxes of every image; required in training with
                denoising.

        Returns:
            The predictions of every decoder layer, the query selection and the denoising
            queries in training; of the ``eval_idx`` layer only at inference.

        Raises:
            ValueError: If ``feats`` does not hold one map per level, or the ground truth is
                missing in training with denoising.
        """
        memory, spatial_shapes = self._get_encoder_input(feats)

        denoising = None
        if self.training and self.num_denoising > 0:
            if gt_labels is None or gt_boxes is None or num_valid_boxes is None:
                raise ValueError(
                    "Training with denoising needs gt_labels, gt_boxes and num_valid_boxes."
                )
            denoising = build_contrastive_denoising_queries(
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

        content, ref_points_unact, enc_topk_logits, enc_topk_bboxes = self._get_decoder_input(
            memory, spatial_shapes, denoising
        )
        out_bboxes, out_logits = self.decoder(
            content,
            ref_points_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=denoising.attn_mask if denoising is not None else None,
        )

        if not self.training:
            return RTDETRv2HeadOutputs(all_cls_scores=out_logits, all_bbox_preds=out_bboxes)

        denoising_outputs = None
        if denoising is not None:
            split = [denoising.num_queries, self.num_queries]
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, split, dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, split, dim=2)
            denoising_outputs = RTDETRv2DenoisingOutputs(
                cls_scores=dn_out_logits,
                bbox_preds=dn_out_bboxes,
                positive_indices=denoising.positive_indices,
                num_groups=denoising.num_groups,
            )
        return RTDETRv2HeadOutputs(
            all_cls_scores=out_logits,
            all_bbox_preds=out_bboxes,
            encoder_cls_scores=enc_topk_logits,
            encoder_bbox_preds=enc_topk_bboxes,
            denoising=denoising_outputs,
        )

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
            # The gather of the assigned boxes in _losses cannot index a width-0 dimension;
            # one padded column, never valid, gives it a box to gather for the background.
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

        losses: dict[str, Float32[Tensor, ""]] = {}
        num_output_layers = outputs.all_cls_scores.shape[0]
        for layer in range(num_output_layers):
            suffix = "" if layer == num_output_layers - 1 else f"_aux_{layer}"
            gt_inds = self._match(
                outputs.all_cls_scores[layer], outputs.all_bbox_preds[layer], labels, boxes, valid
            )
            losses.update(
                self._losses(
                    outputs.all_cls_scores[layer],
                    outputs.all_bbox_preds[layer],
                    gt_inds,
                    labels,
                    boxes,
                    num_boxes,
                    suffix,
                )
            )
        if outputs.encoder_cls_scores is not None:
            gt_inds = self._match(
                outputs.encoder_cls_scores, outputs.encoder_bbox_preds, labels, boxes, valid
            )
            losses.update(
                self._losses(
                    outputs.encoder_cls_scores,
                    outputs.encoder_bbox_preds,
                    gt_inds,
                    labels,
                    boxes,
                    num_boxes,
                    "_enc_0",
                )
            )
        if outputs.denoising is not None:
            denoising = outputs.denoising
            gt_inds = self._denoising_assignment(
                denoising.positive_indices,
                denoising.num_groups,
                denoising.cls_scores.shape[2],
                counts,
            )
            for layer in range(denoising.cls_scores.shape[0]):
                losses.update(
                    self._losses(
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

    def _losses(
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
