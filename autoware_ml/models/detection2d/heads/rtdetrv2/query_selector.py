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

"""Query selection of the RT-DETRv2 head, ported from the official code
(lyuwenyu/RT-DETR@df2a96c): rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

:class:`RTDETRv2QuerySelector` puts an anchor box on every encoder token, scores the tokens
and takes the top ones, with their boxes, as the initial queries of the refinement decoder.
Only the class-aware selection every official RT-DETRv2 config uses is kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from jaxtyping import Bool, Float, Float32, Int64
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from autoware_ml.models.common.functional import inverse_sigmoid
from autoware_ml.models.detection2d.heads.rtdetrv2.layers import (
    RTDETRv2MemoryProjection,
    RTDETRv2MLP,
)
from autoware_ml.models.detection2d.task_modules.denoising import INVERSE_SIGMOID_EPS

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


class RTDETRv2QuerySelector(nn.Module):
    """Score every memory token and select the top ones as the initial decoder queries.

    Its parameters are the ``enc_output``, ``enc_score_head`` and ``enc_bbox_head`` of the
    official code.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        feat_strides: Sequence[int],
        eval_spatial_size: Sequence[int] | None,
        anchor_border_margin: float,
    ) -> None:
        """Initialize the query selection.

        Args:
            num_classes: Number of object classes.
            hidden_dim: Memory dimension.
            num_queries: Number of queries selected from the memory tokens.
            feat_strides: Stride of each memory level.
            eval_spatial_size: Input ``(height, width)`` whose anchors are cached for
                inference, a multiple of every stride, or None for no cache: the cache is used
                when the levels are ``eval_spatial_size / stride`` large, so other sizes, and
                training, generate the anchors on the fly instead.
            anchor_border_margin: Anchors whose center is closer than this to the image border,
                in normalized coordinates, are masked out (``eps`` in the official code). Their
                width and height are checked against the same bounds, which every anchor
                passes while the margin is below ``BASE_ANCHOR_SIZE``.

        Raises:
            ValueError: If ``eval_spatial_size`` is not a multiple of every stride.
        """
        super().__init__()
        self.num_queries = num_queries
        self.anchor_border_margin = anchor_border_margin

        self.enc_output = RTDETRv2MemoryProjection(hidden_dim)
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = RTDETRv2MLP(hidden_dim, hidden_dim, 4, 3)

        # Non-persistent, unlike the official code, so the cache follows eval_spatial_size.
        self._anchor_spatial_shapes: list[list[int]] | None = None
        if eval_spatial_size is not None:
            strides = [int(s) for s in feat_strides]
            eval_height, eval_width = eval_spatial_size
            # Otherwise the cached level sizes, rounded down, never match the encoder output
            # and the cache is silently unused.
            if any(eval_height % s or eval_width % s for s in strides):
                raise ValueError(
                    f"eval_spatial_size must be a multiple of every stride {strides}, "
                    f"got {list(eval_spatial_size)}."
                )
            self._anchor_spatial_shapes = [[eval_height // s, eval_width // s] for s in strides]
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
        # Follow the parameters, as the cached buffers do: a bfloat16 head needs bfloat16
        # anchors, while under autocast they stay float32 as in the official code.
        return anchors.to(device, self.enc_score_head.weight.dtype), valid_mask.to(device)

    @staticmethod
    def _gather_tokens(
        tokens: Float[Tensor, "batch_size num_tokens channels"],
        topk_ind: Int64[Tensor, "batch_size num_queries"],
    ) -> Float[Tensor, "batch_size num_queries channels"]:
        """Take the selected tokens of every image.

        Args:
            tokens: A value of every memory token.
            topk_ind: Index of every selected token.

        Returns:
            The values of the selected tokens, in the order of ``topk_ind``.
        """
        index = topk_ind.unsqueeze(-1).repeat(1, 1, tokens.shape[-1])
        return tokens.gather(dim=1, index=index)

    def forward(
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
        enc_topk_bbox_unact = self._gather_tokens(enc_outputs_coord_unact, topk_ind)
        enc_topk_logits = self._gather_tokens(enc_outputs_logits, topk_ind)
        enc_topk_memory = self._gather_tokens(output_memory, topk_ind)
        enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)

        return RTDETRv2QuerySelection(
            content=enc_topk_memory.detach(),
            boxes_unact=enc_topk_bbox_unact.detach(),
            encoder_cls_scores=enc_topk_logits,
            encoder_bbox_preds=enc_topk_bboxes,
        )
