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

"""Refinement decoder of the RT-DETRv2 head, ported from the official code
(lyuwenyu/RT-DETR@df2a96c): rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

:class:`RTDETRv2RefinementDecoder` runs a stack of :class:`RTDETRv2DecoderLayer` with their
prediction heads and refines the query boxes layer by layer.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import math

from jaxtyping import Bool, Float
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from autoware_ml.models.common.functional import inverse_sigmoid
from autoware_ml.models.detection2d.heads.rtdetrv2.layers import RTDETRv2MLP
from autoware_ml.models.detection2d.layers.ms_deformable_attention import MSDeformableAttention
from autoware_ml.models.detection2d.task_modules.denoising import INVERSE_SIGMOID_EPS


class RTDETRv2DecoderLayer(nn.Module):
    """Post-norm decoder layer: self-attention, deformable cross-attention, ReLU FFN.

    This is the official ``TransformerDecoderLayer``, named apart from ``torch.nn``'s.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        num_levels: int,
        num_points: int | Sequence[int],
    ) -> None:
        """Initialize the layer.

        Args:
            hidden_dim: Query dimension.
            num_heads: Number of attention heads.
            dim_feedforward: Hidden dimension of the feed-forward network.
            dropout: Dropout probability.
            num_levels: Number of memory levels.
            num_points: Sampling points per head and level, or one count per level.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.cross_attn = MSDeformableAttention(hidden_dim, num_heads, num_levels, num_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.activation = nn.ReLU(inplace=True)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize the feed-forward weights with Xavier uniform."""
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)

    def forward(
        self,
        content: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        reference_points: Float[Tensor, "batch_size num_decoder_queries 1 4"],
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None,
        query_pos_embed: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
    ) -> Float[Tensor, "batch_size num_decoder_queries hidden_dim"]:
        """Update the queries.

        Args:
            content: Query content.
            reference_points: ``(cx, cy, w, h)`` reference box of every query, normalized by
                the image size.
            memory: Encoder tokens of every level, flattened row by row and concatenated
                level by level.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            attn_mask: Self-attention mask, True where attention is blocked, or None.
            query_pos_embed: Query position embedding, added to the self-attention queries and
                keys and to the cross-attention queries.

        Returns:
            Updated query content.
        """
        q = k = content + query_pos_embed
        attended, _ = self.self_attn(q, k, value=content, attn_mask=attn_mask, need_weights=False)
        content = self.norm1(content + self.dropout1(attended))

        query = content + query_pos_embed
        attended = self.cross_attn(query, reference_points, memory, memory_spatial_shapes)
        content = self.norm2(content + self.dropout2(attended))

        ffn = self.linear2(self.dropout3(self.activation(self.linear1(content))))
        return self.norm3(content + self.dropout4(ffn))


class RTDETRv2RefinementDecoder(nn.Module):
    """Decoder layers with iterative box refinement, the official ``TransformerDecoder``.

    Every layer predicts class logits and a box offset relative to the box of the previous
    layer, with its own score and box head. Training runs every layer and returns all of their
    predictions for the auxiliary losses. Inference stops after ``eval_idx``, so a model
    trained with N layers can be deployed with fewer.

    The official code keeps the heads in the outer ``RTDETRTransformerv2`` and passes them to
    every call, so its ``query_pos_head``, ``dec_score_head`` and ``dec_bbox_head`` entries
    load here, under ``decoder.`` of :class:`RTDETRv2Head`.
    """

    def __init__(
        self,
        num_layers: int,
        num_classes: int,
        hidden_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        num_levels: int,
        num_points: int | Sequence[int],
        eval_idx: int,
    ) -> None:
        """Initialize the decoder.

        Args:
            num_layers: Number of layers.
            num_classes: Number of object classes.
            hidden_dim: Query dimension.
            num_heads: Number of attention heads.
            dim_feedforward: Hidden dimension of the feed-forward networks.
            dropout: Dropout probability of the layers.
            num_levels: Number of memory levels.
            num_points: Deformable-attention sampling points per head and level, or one
                count per level.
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
        # Every layer starts from the same weights, as in the official code.
        layer = RTDETRv2DecoderLayer(
            hidden_dim, num_heads, dim_feedforward, dropout, num_levels, num_points
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

        self.query_pos_head = RTDETRv2MLP(4, 2 * hidden_dim, hidden_dim, 2)
        self.dec_score_head = nn.ModuleList(
            nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)
        )
        self.dec_bbox_head = nn.ModuleList(
            RTDETRv2MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Start every class at a 1% score and every box at its reference."""
        bias = -math.log((1 - 0.01) / 0.01)
        for score_head, bbox_head in zip(self.dec_score_head, self.dec_bbox_head):
            nn.init.constant_(score_head.bias, bias)
            nn.init.constant_(bbox_head.layers[-1].weight, 0)
            nn.init.constant_(bbox_head.layers[-1].bias, 0)
        for layer in self.query_pos_head.layers:
            nn.init.xavier_uniform_(layer.weight)

    def forward(
        self,
        content: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        ref_points_unact: Float[Tensor, "batch_size num_decoder_queries 4"],
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None = None,
    ) -> tuple[
        Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
        Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
    ]:
        """Run :meth:`_forward_training` in training and :meth:`_forward_inference` otherwise.

        Args:
            content: Initial query content.
            ref_points_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` boxes.
            memory: Encoder tokens of every level, flattened and concatenated.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            attn_mask: Self-attention mask, True where attention is blocked; training only,
                for the denoising queries.

        Returns:
            Logits and boxes of every layer in training, of the ``eval_idx`` layer only at
            inference.

        Raises:
            ValueError: If ``attn_mask`` is given at inference.
        """
        if self.training:
            return self._forward_training(
                content, ref_points_unact, memory, memory_spatial_shapes, attn_mask
            )
        if attn_mask is not None:
            raise ValueError("attn_mask is for the denoising queries of training only.")
        return self._forward_inference(content, ref_points_unact, memory, memory_spatial_shapes)

    def _forward_training(
        self,
        content: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        ref_points_unact: Float[Tensor, "batch_size num_decoder_queries 4"],
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None,
    ) -> tuple[
        Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
        Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
    ]:
        """Run every layer and return the predictions of each, for the auxiliary losses.

        Args:
            content: Initial query content.
            ref_points_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` boxes.
            memory: Encoder tokens of every level, flattened and concatenated.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            attn_mask: Self-attention mask, True where attention is blocked.

        Returns:
            Logits and boxes of every layer.
        """
        dec_out_logits = []
        dec_out_bboxes = []
        # The layers read the boxes detached; ref_points keeps their gradient for the loss.
        ref_points_detach = F.sigmoid(ref_points_unact)
        ref_points = ref_points_detach

        for layer_idx in range(len(self.layers)):
            content, bbox_delta, inter_ref_bbox = self._refine(
                layer_idx, content, ref_points_detach, memory, memory_spatial_shapes, attn_mask
            )
            dec_out_logits.append(self.dec_score_head[layer_idx](content))
            if layer_idx == 0:
                # The initial boxes are already detached.
                dec_out_bboxes.append(inter_ref_bbox)
            else:
                # Look forward twice (DINO): the same offset applied to the previous boxes with
                # their gradient, so this loss also trains the previous layer.
                dec_out_bboxes.append(
                    F.sigmoid(bbox_delta + inverse_sigmoid(ref_points, eps=INVERSE_SIGMOID_EPS))
                )
            ref_points = inter_ref_bbox
            ref_points_detach = inter_ref_bbox.detach()

        return torch.stack(dec_out_logits), torch.stack(dec_out_bboxes)

    def _forward_inference(
        self,
        content: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        ref_points_unact: Float[Tensor, "batch_size num_decoder_queries 4"],
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        memory_spatial_shapes: Sequence[Sequence[int]],
    ) -> tuple[
        Float[Tensor, "num_output_layers batch_size num_decoder_queries num_classes"],
        Float[Tensor, "num_output_layers batch_size num_decoder_queries 4"],
    ]:
        """Run the layers up to ``eval_idx`` and return the prediction of that layer.

        Args:
            content: Initial query content.
            ref_points_unact: Inverse sigmoid of the initial ``(cx, cy, w, h)`` boxes.
            memory: Encoder tokens of every level, flattened and concatenated.
            memory_spatial_shapes: ``(height, width)`` of each memory level.

        Returns:
            Logits and boxes of the ``eval_idx`` layer.
        """
        ref_points_detach = F.sigmoid(ref_points_unact)
        for layer_idx in range(self.eval_idx + 1):
            content, _, inter_ref_bbox = self._refine(
                layer_idx, content, ref_points_detach, memory, memory_spatial_shapes, None
            )
            ref_points_detach = inter_ref_bbox.detach()

        return self.dec_score_head[self.eval_idx](content).unsqueeze(0), inter_ref_bbox.unsqueeze(0)

    def _refine(
        self,
        layer_idx: int,
        content: Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        ref_points_detach: Float[Tensor, "batch_size num_decoder_queries 4"],
        memory: Float[Tensor, "batch_size num_tokens hidden_dim"],
        memory_spatial_shapes: Sequence[Sequence[int]],
        attn_mask: Bool[Tensor, "num_decoder_queries num_decoder_queries"] | None,
    ) -> tuple[
        Float[Tensor, "batch_size num_decoder_queries hidden_dim"],
        Float[Tensor, "batch_size num_decoder_queries 4"],
        Float[Tensor, "batch_size num_decoder_queries 4"],
    ]:
        """Run a layer on the queries and refine their boxes with its box head.

        Args:
            layer_idx: Index of the layer.
            content: Query content.
            ref_points_detach: Normalized ``(cx, cy, w, h)`` boxes of the queries, detached.
            memory: Encoder tokens of every level, flattened and concatenated.
            memory_spatial_shapes: ``(height, width)`` of each memory level.
            attn_mask: Self-attention mask, True where attention is blocked.

        Returns:
            The updated query content, the box offset the layer predicts in inverse sigmoid
            space, and the refined boxes, the offset applied to ``ref_points_detach``.
        """
        content = self.layers[layer_idx](
            content,
            ref_points_detach.unsqueeze(2),
            memory,
            memory_spatial_shapes,
            attn_mask,
            self.query_pos_head(ref_points_detach),
        )
        bbox_delta = self.dec_bbox_head[layer_idx](content)
        inter_ref_bbox = F.sigmoid(
            bbox_delta + inverse_sigmoid(ref_points_detach, eps=INVERSE_SIGMOID_EPS)
        )
        return content, bbox_delta, inter_ref_bbox
