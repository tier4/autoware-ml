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

"""Native StreamPETR head for camera-only 3D detection.

The implementation keeps the high-level StreamPETR behavior that matters for
training parity: geometry-aware query initialization, a temporal memory bank,
multi-layer decoder supervision, and optional denoising queries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from jaxtyping import Bool, Float, Float64, Int, Int64
import torch
import torch.nn as nn

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    StreamPETRDenoisingOutputs,
    StreamPETRHeadOutputs,
)
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.losses.detection3d.focal import SigmoidFocalLoss
from autoware_ml.models.detection3d.task_modules.assigners import HungarianAssigner3D
from autoware_ml.models.common.denoising import DenoisingLayout
from autoware_ml.models.common.functional import (
    build_denoising_attention_mask,
    inverse_sigmoid,
)
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NMSFreeBBoxCoder3D,
    denormalize_boxes3d,
    normalize_boxes3d,
)
from autoware_ml.models.detection3d.task_modules.streaming import (
    ModulatedLayerNorm,
    SELayerLinear,
    StreamContinuity,
    compose_poses,
    memory_refresh,
    nerf_positional_encoding,
    pos2posemb1d,
    pos2posemb3d,
    topk_gather,
    transform_reference_points,
)
from autoware_ml.utils.distributed import reduce_mean_count


# Reference recipe constants the configs never vary: two hidden layers in the
# classification and the regression branches, and the first depth bin at 1 m.
_NUM_BRANCH_LAYERS = 2
_DEPTH_START = 1.0


def identity_poses(batch_size: int, count: int, device: torch.device) -> torch.Tensor:
    """``[batch_size, count, 4, 4]`` identity poses (read-only view of one ``eye``)."""
    return torch.eye(4, device=device).expand(batch_size, count, 4, 4)


class StreamPETRDenoisingQueries(NamedTuple):
    """Bookkeeping of the denoising queries of one training forward.

    Attributes:
        known_labels: Class of every valid denoising query, ``num_classes`` for a query noised
            beyond the radius that keeps it a positive.
        known_boxes: Metric box every valid denoising query was drawn from.
        valid_masks: Denoising queries that were drawn from a ground truth box; the labels and
            the boxes of the other queries are not used.
    """

    known_labels: Int64[torch.Tensor, "batch_size num_denoising_queries"]
    known_boxes: Float[torch.Tensor, "batch_size num_denoising_queries 9"]
    valid_masks: Bool[torch.Tensor, "batch_size num_denoising_queries"]

    @property
    def num_denoising_queries(self) -> int:
        """Number of denoising queries leading the query set of every sample."""
        return self.known_labels.shape[1]


class MemoryBank(NamedTuple):
    """The temporal memory of the head: a fixed number of entries per lane, zero until filled.

    A lane that starts a stream holds no remembered proposal yet: its entries are zero but for
    the pseudo reference points and identity poses :meth:`StreamPETRHead.reset_state` seeds.

    The entries are in the lidar frame of the frame being decoded; the bank the head keeps
    between the frames of ``forward()`` is in the global frame.

    Attributes:
        embedding: Query embedding of every entry.
        reference_point: Metric center of every entry.
        timestamp: Age of every entry in seconds; in the bank kept between the frames of
            ``forward()``, the age minus the frame time, in float64.
        egopose: Pose of the frame every entry was detected in.
        velo: Planar velocity of every entry.
    """

    embedding: Float[torch.Tensor, "batch_size num_entries hidden_dim"]
    reference_point: Float[torch.Tensor, "batch_size num_entries 3"]
    timestamp: Float[torch.Tensor, "batch_size num_entries 1"]
    egopose: Float[torch.Tensor, "batch_size num_entries 4 4"]
    velo: Float[torch.Tensor, "batch_size num_entries 2"]


class StreamPETRDecoderLayer(nn.Module):
    """Transformer decoder layer used by the native StreamPETR head."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        feedforward_channels: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, feedforward_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feedforward_channels, embed_dims),
        )
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
        temp_memory: torch.Tensor,
        temp_pos: torch.Tensor,
        query_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine object queries with hybrid self-attention and image cross-attention.

        Self-attention keys and values extend the current queries with the
        non-propagated temporal memory; cross-attention consumes only the
        current-frame image tokens. Self-attention runs in float32 even under
        autocast, as in the reference.
        """
        query_with_pos = query + query_pos
        self_key = torch.cat([query_with_pos, temp_memory + temp_pos], dim=1)
        self_value = torch.cat([query, temp_memory], dim=1)
        with torch.autocast(device_type=query.device.type, enabled=False):
            self_attended, _ = self.self_attn(
                query_with_pos.float(),
                self_key.float(),
                self_value.float(),
                attn_mask=query_attn_mask,
                need_weights=False,
            )
        query = self.norm1(query + self.dropout(self_attended.to(query.dtype)))

        cross_attended, _ = self.cross_attn(
            query + query_pos,
            memory + memory_pos,
            memory,
            need_weights=False,
        )
        query = self.norm2(query + self.dropout(cross_attended))

        ffn_output = self.ffn(query)
        return self.norm3(query + self.dropout(ffn_output))


@dataclass
class StreamPETRTargets:
    """Assignment targets of the queries of one decoder layer.

    Attributes:
        labels: Class every query is matched to, -1 for an unmatched query.
        bbox_targets: Ground-truth box every query is matched to, zeros where unmatched.
    """

    labels: Int64[torch.Tensor, "batch_size num_queries"]
    bbox_targets: Float[torch.Tensor, "batch_size num_queries 9"]


class StreamPETRHead(nn.Module):
    """Native StreamPETR query head.

    The constructor exposes the knobs of the reference recipe (``LID``,
    ``with_ego_pos``, ``num_propagated``, ``with_dn``, the denoising noise) so a
    config reads like the reference one; their defaults are the reference
    values.
    """

    # The bank between the frames of forward(); ``None`` before the first frame.
    memory_bank: MemoryBank | None
    # Scene and time of the previous frame of every batch lane.
    stream_continuity: StreamContinuity

    def __init__(
        self,
        class_names: Sequence[str],
        in_channels: int,
        hidden_dim: int,
        num_queries: int,
        num_decoder_layers: int,
        num_heads: int,
        feedforward_channels: int,
        bbox_coder: NMSFreeBBoxCoder3D,
        assigner: HungarianAssigner3D,
        point_cloud_range: list[float],
        code_weights: list[float],
        position_range: list[float],
        memory_len: int = 1024,
        topk_proposals: int = 256,
        num_propagated: int = 256,
        with_dn: bool = True,
        with_ego_pos: bool = True,
        depth_num: int = 64,
        LID: bool = True,
        loss_cls_weight: float = 2.0,
        loss_bbox_weight: float = 0.25,
        scalar: int = 10,
        noise_scale: float = 1.0,
        dn_weight: float = 1.0,
        split: float = 0.75,
        max_stream_gap: float | None = None,
    ) -> None:
        """Initialize the head.

        Args:
            class_names: Ordered names of the foreground classes. Their count is the number
                of classification channels.
            in_channels: Channels of the image features embedded into the memory tokens.
            hidden_dim: Embedding width of the queries, memory and decoder.
            num_queries: Learned reference point queries of every frame.
            num_decoder_layers: Decoder layers, each with its prediction supervised.
            num_heads: Attention heads of every decoder layer.
            feedforward_channels: Hidden width of the decoder feed-forward networks.
            bbox_coder: Coder decoding the predictions into 3D boxes.
            assigner: Hungarian assigner matching predictions to the ground-truth boxes.
            point_cloud_range: Box range ``[x_min, y_min, z_min, x_max, y_max, z_max]`` that
                normalizes the reference points and box centers.
            code_weights: Per-channel weights of the box regression loss.
            position_range: Range ``[x_min, y_min, z_min, x_max, y_max, z_max]`` that
                normalizes the 3D position embedding; its ``x_max`` sets the deepest depth bin.
            memory_len: Entries of the temporal memory bank.
            topk_proposals: Proposals of every frame that enter the bank, at most the
                ``num_queries + num_propagated`` queries of a frame. The deployed graph emits
                a bank of ``memory_len + topk_proposals`` entries, which the runtime reads
                without checking.
            num_propagated: Bank entries that extend the queries of the next frame; the
                strongest proposals of the previous frame, so at most ``topk_proposals``.
            with_dn: Whether training adds denoising queries built from noised ground truth.
            with_ego_pos: Whether the queries and memory are modulated by the ego motion.
            depth_num: Depth bins of every image feature in the 3D position embedding.
            LID: Whether the depth bin spacing grows linearly with the bin index, else uniform.
            loss_cls_weight: Weight of the classification loss.
            loss_bbox_weight: Weight of the box regression loss.
            scalar: Noised copies of every ground-truth box among the denoising queries.
            noise_scale: Scale of the center noise relative to half the box size.
            dn_weight: Weight of the denoising losses.
            split: Noise norm above which a denoising query is labelled background.
            max_stream_gap: Longest gap in seconds between two frames of a lane that keeps
                the memory, ``None`` for any gap (see :class:`StreamContinuity`).

        Raises:
            ValueError: If the bank is too small for the propagated entries, or a frame has
                fewer queries than ``topk_proposals``.
        """
        super().__init__()
        if memory_len < num_propagated:
            raise ValueError(
                f"memory_len ({memory_len}) must hold the {num_propagated} propagated entries."
            )
        if topk_proposals < num_propagated:
            raise ValueError(
                f"topk_proposals ({topk_proposals}) must cover the {num_propagated} propagated "
                "entries, which are the strongest proposals of the previous frame."
            )
        if topk_proposals > num_queries + num_propagated:
            raise ValueError(
                f"topk_proposals ({topk_proposals}) exceeds the {num_queries + num_propagated} "
                "queries of a frame (num_queries + num_propagated) that can enter the bank."
            )
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.num_queries = num_queries
        self.num_decoder_layers = num_decoder_layers
        self.hidden_dim = hidden_dim
        self.assigner = assigner
        self.bbox_coder = bbox_coder
        self.memory_len = memory_len
        self.topk_proposals = topk_proposals
        self.num_propagated = num_propagated
        self.with_dn = with_dn
        self.with_ego_pos = with_ego_pos
        self.depth_num = depth_num
        self.LID = LID
        self.loss_cls_weight = loss_cls_weight
        self.loss_bbox_weight = loss_bbox_weight
        self.scalar = scalar
        self.bbox_noise_scale = noise_scale
        self.dn_weight = dn_weight
        self.split = split

        self.memory_embed = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.position_encoder = nn.Sequential(
            nn.Linear(depth_num * 3, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.featurized_pe = SELayerLinear(hidden_dim)
        self.reference_points = nn.Embedding(num_queries, 3)
        self.query_embedding = nn.Sequential(
            nn.Linear(hidden_dim * 3 // 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.spatial_alignment = ModulatedLayerNorm(8, hidden_dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        if with_ego_pos:
            self.ego_pose_pe = ModulatedLayerNorm(180, hidden_dim)
            self.ego_pose_memory = ModulatedLayerNorm(180, hidden_dim)

        self.decoder = nn.ModuleList(
            [
                StreamPETRDecoderLayer(hidden_dim, num_heads, feedforward_channels)
                for _ in range(num_decoder_layers)
            ]
        )
        # Shared final normalization applied to every decoder layer's output
        # before prediction and memory propagation; the raw query continues
        # through the decoder stack.
        self.post_norm = nn.LayerNorm(hidden_dim)
        # One classification branch and one regression branch are shared by
        # every decoder layer, following the reference StreamPETR recipe:
        # each layer's supervision updates the same prediction heads.
        cls_branch = self._build_cls_branch(hidden_dim)
        reg_branch = self._build_reg_branch(hidden_dim)
        self.cls_branches = nn.ModuleList([cls_branch for _ in range(num_decoder_layers)])
        self.reg_branches = nn.ModuleList([reg_branch for _ in range(num_decoder_layers)])
        self.loss_cls = SigmoidFocalLoss()
        self.loss_bbox = nn.L1Loss(reduction="none")

        self.register_buffer(
            "pc_range", torch.tensor(point_cloud_range, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "code_weights", torch.tensor(code_weights, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "position_range_tensor",
            torch.tensor(position_range, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("coords_d", self._build_depth_bins(), persistent=False)
        self._init_pseudo_reference_points()
        self.stream_continuity = StreamContinuity(max_stream_gap=max_stream_gap)
        self.reset_memory()
        self.init_weights()

    def _build_cls_branch(self, hidden_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        for _ in range(_NUM_BRANCH_LAYERS):
            layers.extend(
                [nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True)]
            )
        layers.append(nn.Linear(hidden_dim, self.num_classes))
        return nn.Sequential(*layers)

    def _build_reg_branch(self, hidden_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        for _ in range(_NUM_BRANCH_LAYERS):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)])
        layers.append(nn.Linear(hidden_dim, 10))
        return nn.Sequential(*layers)

    def _build_depth_bins(self) -> torch.Tensor:
        index = torch.arange(self.depth_num, dtype=torch.float32)
        depth_span = self.position_range_tensor[3] - _DEPTH_START
        if self.LID:
            return _DEPTH_START + depth_span / (self.depth_num * (1 + self.depth_num)) * (
                index * (index + 1)
            )
        return _DEPTH_START + depth_span / self.depth_num * index

    def _init_pseudo_reference_points(self) -> None:
        if self.num_propagated <= 0:
            self.register_parameter("pseudo_reference_points", None)
            return

        # Cell centers of the smallest cube grid with at least num_propagated cells, picked
        # evenly over the whole grid so the seeds cover the whole range on every axis. The
        # reference keeps the first num_propagated cells of the grid instead, which leaves
        # the far end of the first axis without a seed (x <= 0.79 for 256 of 343 cells);
        # trained checkpoints carry their own points, so loading one keeps its layout.
        num_divisions = round(self.num_propagated ** (1 / 3) + 1)
        linspace = torch.linspace(0.0, 1.0, steps=num_divisions + 1)
        centers = (linspace[:-1] + linspace[1:]) / 2
        grid = torch.meshgrid(centers, centers, centers, indexing="ij")
        cells = torch.stack(grid, dim=-1).reshape(-1, 3)
        picked = torch.linspace(0, len(cells) - 1, steps=self.num_propagated).round().long()
        # A frozen Parameter rather than a buffer: reference checkpoints store it under
        # this key in the state dict.
        self.pseudo_reference_points = nn.Parameter(cells[picked], requires_grad=False)

    def init_weights(self) -> None:
        """Initialize reference points, decoder weights, and classification priors."""
        nn.init.uniform_(self.reference_points.weight.data, 0.0, 1.0)
        for parameter in self.decoder.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        # Focal-loss prior: start every class at ~1% foreground probability so
        # the first iterations are not dominated by massive negative losses.
        bias_init = -math.log((1.0 - 0.01) / 0.01)
        # cls_branches holds one shared module, so one init covers every layer.
        nn.init.constant_(self.cls_branches[0][-1].bias, bias_init)

    def reset_memory(self) -> None:
        """Reset the temporal memory bank and forget the previous frame of every lane."""
        self.memory_bank = None
        self.stream_continuity.reset()

    def reset_state(
        self, prev_exists: torch.Tensor, reference_points: torch.Tensor, egopose: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seed the bank of every lane that starts a stream.

        The first ``num_propagated`` entries of a fresh bank hold the pseudo reference points
        (in the lidar frame of the frame) and the identity pose; the others stay at zero.

        Args:
            prev_exists: 1.0 for every lane whose memory carries over, 0.0 where it starts.
            reference_points: Bank reference points ``(batch, memory_len, 3)``, zero where the
                lane starts.
            egopose: Bank poses ``(batch, memory_len, 4, 4)``, zero where the lane starts.

        Returns:
            The seeded reference points and poses.
        """
        if self.pseudo_reference_points is None:
            return reference_points, egopose
        batch_size = prev_exists.size(0)
        starts = (1 - prev_exists).view(batch_size, 1, 1)
        pseudo_reference_points = (
            self.pseudo_reference_points * (self.pc_range[3:6] - self.pc_range[:3])
            + self.pc_range[:3]
        )
        identity = torch.eye(4, device=prev_exists.device, dtype=torch.float32)
        reference_points = reference_points.clone()
        egopose = egopose.clone()
        reference_points[:, : self.num_propagated] += starts * pseudo_reference_points
        egopose[:, : self.num_propagated] += starts.unsqueeze(-1) * identity
        return reference_points, egopose

    def pre_update_memory(
        self,
        timestamp: Float64[torch.Tensor, " batch_size"],
        prev_exists: Float[torch.Tensor, " batch_size"],
        ego_pose_inv: Float[torch.Tensor, "batch_size 4 4"],
    ) -> MemoryBank:
        """Give the bank of the current frame: the stored one aligned to it, or a fresh one.

        The bank moves from the global frame into the lidar frame of the current frame and
        its entries age by the frame's time; lanes without a predecessor are cleared. The
        kilometer-scale poses stay in float32 regardless of autocast and go through
        :func:`compose_poses`, which the TF32 matmul setting cannot round.

        Args:
            timestamp: Sample time of every lane in seconds, float64.
            prev_exists: 1.0 for every lane whose memory carries over, 0.0 where it is reset.
            ego_pose_inv: Global-to-lidar pose of every lane.

        Returns:
            The bank of the frame, in its lidar frame, with ages in seconds.
        """
        batch_size = prev_exists.size(0)
        stored = self.memory_bank
        with torch.autocast(device_type=prev_exists.device.type, enabled=False):
            if stored is None or stored.embedding.size(0) != batch_size:
                bank = MemoryBank(
                    prev_exists.new_zeros(batch_size, self.memory_len, self.hidden_dim),
                    prev_exists.new_zeros(batch_size, self.memory_len, 3),
                    prev_exists.new_zeros(batch_size, self.memory_len, 1, dtype=torch.float64),
                    prev_exists.new_zeros(batch_size, self.memory_len, 4, 4),
                    prev_exists.new_zeros(batch_size, self.memory_len, 2),
                )
            else:
                bank = MemoryBank(
                    memory_refresh(stored.embedding, prev_exists),
                    memory_refresh(
                        transform_reference_points(stored.reference_point, ego_pose_inv),
                        prev_exists,
                    ),
                    memory_refresh(
                        stored.timestamp + timestamp.view(batch_size, 1, 1), prev_exists
                    ),
                    memory_refresh(
                        compose_poses(ego_pose_inv.unsqueeze(1), stored.egopose), prev_exists
                    ),
                    memory_refresh(stored.velo, prev_exists),
                )
            reference_point, egopose = self.reset_state(
                prev_exists, bank.reference_point, bank.egopose
            )
        return bank._replace(reference_point=reference_point, egopose=egopose)

    def push_memory(
        self,
        bank: MemoryBank,
        ego_pose: Float[torch.Tensor, "batch_size 4 4"],
        all_cls_scores: Float[
            torch.Tensor, "num_layers batch_size num_slots+num_propagated num_classes"
        ],
        all_bbox_preds: Float[torch.Tensor, "num_layers batch_size num_slots+num_propagated 10"],
        decoder_outputs: Float[
            torch.Tensor, "num_layers batch_size num_slots+num_propagated hidden_dim"
        ],
        num_denoising_queries: int = 0,
    ) -> MemoryBank:
        """Lead a bank with the strongest current-frame proposals and move it by ``ego_pose``.

        The ``topk_proposals`` new entries come in front of ``bank``, untruncated: the deployed
        graph emits all of them and the runtime keeps the first ``memory_len``, exactly like
        :meth:`post_update_memory`. The new entries carry age zero and the identity pose; every
        entry then moves by ``ego_pose``, in float32 like :meth:`pre_update_memory`.

        Args:
            bank: The bank of the frame, in the lidar frame.
            ego_pose: Pose of every lane the bank moves by: lidar-to-global in ``forward()``.
            all_cls_scores: Class logits of every decoder layer.
            all_bbox_preds: Boxes of every decoder layer.
            decoder_outputs: Post-normed queries of every decoder layer.
            num_denoising_queries: Number of denoising queries leading every sample; they
                never enter the bank.

        Returns:
            The bank of the frame led by the new proposals: ``topk_proposals`` entries more
            than ``bank``, so the ``num_entries`` of the two is not the same axis.
        """
        with torch.autocast(device_type=all_cls_scores.device.type, enabled=False):
            rec_reference_points = all_bbox_preds[-1, :, num_denoising_queries:, :3].float()
            rec_velo = all_bbox_preds[-1, :, num_denoising_queries:, -2:].float()
            rec_memory = decoder_outputs[-1, :, num_denoising_queries:].float()
            rec_score = (
                all_cls_scores[-1, :, num_denoising_queries:]
                .float()
                .sigmoid()
                .amax(dim=-1, keepdim=True)
            )
            batch_size = rec_score.shape[0]

            _, topk_indexes = torch.topk(rec_score, self.topk_proposals, dim=1)
            rec_reference_points = topk_gather(rec_reference_points, topk_indexes).detach()
            rec_memory = topk_gather(rec_memory, topk_indexes).detach()
            rec_velo = topk_gather(rec_velo, topk_indexes).detach()
            rec_timestamp = torch.zeros(
                batch_size,
                self.topk_proposals,
                1,
                device=ego_pose.device,
                dtype=bank.timestamp.dtype,
            )
            rec_ego_pose = identity_poses(batch_size, self.topk_proposals, ego_pose.device)

            embedding = torch.cat([rec_memory, bank.embedding], dim=1)
            timestamp = torch.cat([rec_timestamp, bank.timestamp], dim=1)
            egopose = torch.cat([rec_ego_pose, bank.egopose], dim=1)
            reference_point = torch.cat([rec_reference_points, bank.reference_point], dim=1)
            velo = torch.cat([rec_velo, bank.velo], dim=1)
            reference_point = transform_reference_points(reference_point, ego_pose)
            egopose = compose_poses(ego_pose.unsqueeze(1), egopose)
        return MemoryBank(embedding, reference_point, timestamp, egopose, velo)

    def post_update_memory(
        self,
        bank: MemoryBank,
        timestamp: Float64[torch.Tensor, " batch_size"],
        ego_pose: Float[torch.Tensor, "batch_size 4 4"],
        all_cls_scores: Float[
            torch.Tensor, "num_layers batch_size num_slots+num_propagated num_classes"
        ],
        all_bbox_preds: Float[torch.Tensor, "num_layers batch_size num_slots+num_propagated 10"],
        decoder_outputs: Float[
            torch.Tensor, "num_layers batch_size num_slots+num_propagated hidden_dim"
        ],
        num_denoising_queries: int = 0,
    ) -> None:
        """Keep the bank of the frame, led by its strongest proposals, for the next frame.

        Keeps the first ``memory_len`` entries of :meth:`push_memory` and dates them
        relative to the frame, so :meth:`pre_update_memory` can age them with the next
        frame's time.

        Args:
            bank: The bank of the frame, from :meth:`pre_update_memory`.
            timestamp: Sample time of every lane in seconds, float64.
            ego_pose: Lidar-to-global pose of every lane.
            all_cls_scores: Class logits of every decoder layer.
            all_bbox_preds: Boxes of every decoder layer.
            decoder_outputs: Post-normed queries of every decoder layer.
            num_denoising_queries: Number of denoising queries leading every sample; they
                never enter the bank.
        """
        pushed = self.push_memory(
            bank, ego_pose, all_cls_scores, all_bbox_preds, decoder_outputs, num_denoising_queries
        )
        kept = MemoryBank(*(tensor[:, : self.memory_len] for tensor in pushed))
        self.memory_bank = kept._replace(timestamp=kept.timestamp - timestamp.view(-1, 1, 1))

    def _build_memory_centers(
        self,
        batch_size: int,
        num_cams: int,
        feature_height: int,
        feature_width: int,
        device: torch.device,
    ) -> torch.Tensor:
        y = (
            torch.arange(feature_height, device=device, dtype=torch.float32) + 0.5
        ) / feature_height
        x = (torch.arange(feature_width, device=device, dtype=torch.float32) + 0.5) / feature_width
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        centers = torch.stack([grid_x, grid_y], dim=-1)
        return centers.unsqueeze(0).unsqueeze(0).repeat(batch_size, num_cams, 1, 1, 1)

    def position_embedding(
        self,
        img_features: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        image_height: int | torch.Tensor,
        image_width: int | torch.Tensor,
        img2lidar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build geometry-aware positional embeddings for image tokens.

        The frustum projection multiplies pixel coordinates by metric depths,
        which exceeds float16 range; the whole geometry path therefore runs in
        float32 regardless of autocast. Only ``img_features``' shape is read.
        ``image_height`` / ``image_width`` are 0-d tensors on the export path so
        they stay graph inputs. ``camera_intrinsics`` only lends its focal
        lengths, so either the 3x3 matrix or its 4x4 homogeneous form works.
        ``img2lidar`` is the inverse of the augmented lidar-to-image projection
        of every camera, which the runtime binds as such.
        """
        with torch.autocast(device_type=img_features.device.type, enabled=False):
            return self._position_embedding(
                img_features, camera_intrinsics, image_height, image_width, img2lidar
            )

    def _position_embedding(
        self,
        img_features: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        image_height: int | torch.Tensor,
        image_width: int | torch.Tensor,
        img2lidar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_cams, _, feature_height, feature_width = img_features.shape
        device = img_features.device
        memory_centers = self._build_memory_centers(
            batch_size, num_cams, feature_height, feature_width, device
        )
        batch_tokens = batch_size * num_cams
        token_count = num_cams * feature_height * feature_width
        depth_count = self.depth_num

        intrinsics = torch.stack(
            [camera_intrinsics[..., 0, 0], camera_intrinsics[..., 1, 1]], dim=-1
        )
        intrinsics = torch.abs(intrinsics) / 1e3
        # One focal length per token, camera-major like the tokens. The reference tiles
        # camera-minor (``repeat`` over the token axis), so (N - 1) / N of its tokens carry
        # another camera's focal length; checkpoints trained with it see a different cone
        # here, which matters where the cameras differ in field of view. Not
        # ``repeat_interleave``: the tracer builds its index on the CPU, which fails the trace
        # of a head on CUDA.
        intrinsics = (
            intrinsics.unsqueeze(2)
            .expand(-1, -1, feature_height * feature_width, -1)
            .reshape(batch_size, token_count, 2)
        )

        memory_centers[..., 0] *= image_width
        memory_centers[..., 1] *= image_height
        memory_centers = memory_centers.view(batch_size, token_count, 1, 2)
        centers = memory_centers.repeat(1, 1, depth_count, 1)
        coords_d = self.coords_d.view(1, 1, depth_count, 1).repeat(batch_size, token_count, 1, 1)
        coords = torch.cat([centers, coords_d], dim=-1)
        coords = torch.cat([coords, torch.ones_like(coords[..., :1])], dim=-1)
        coords[..., :2] *= torch.maximum(coords[..., 2:3], torch.full_like(coords[..., 2:3], 1e-5))
        coords = coords.unsqueeze(-1)

        # One matrix per token; matmul broadcasts it over the depth bins.
        img2lidar = img2lidar.view(batch_tokens, 1, 4, 4).repeat(
            1, feature_height * feature_width, 1, 1
        )
        img2lidar = img2lidar.view(batch_size, token_count, 1, 4, 4)

        coords3d = torch.matmul(img2lidar, coords).squeeze(-1)[..., :3]
        coords3d = (coords3d - self.position_range_tensor[:3]) / (
            self.position_range_tensor[3:6] - self.position_range_tensor[:3]
        )
        coords3d = coords3d.reshape(batch_size, -1, depth_count * 3)

        pos_embed = self.position_encoder(inverse_sigmoid(coords3d))

        # Reference cone layout: xyz at the farthest depth bin, then xyz
        # thirty bins from the far end (coords3d[..., -3:] and [..., -90:-87]
        # on the flattened depth axis), clamped for shallower depth configs.
        depth_grid = coords3d.view(batch_size, -1, depth_count, 3)
        mid_bin = max(depth_count - 30, 0)
        cone = torch.cat([intrinsics, depth_grid[..., -1, :], depth_grid[..., mid_bin, :]], dim=-1)
        return pos_embed, cone

    def temporal_alignment(
        self,
        query: Float[torch.Tensor, "batch_size num_slots hidden_dim"],
        query_pos: Float[torch.Tensor, "batch_size num_slots hidden_dim"],
        reference_points: Float[torch.Tensor, "batch_size num_slots 3"],
        bank: MemoryBank,
    ) -> tuple[
        Float[torch.Tensor, "batch_size num_slots+num_propagated hidden_dim"],
        Float[torch.Tensor, "batch_size num_slots+num_propagated hidden_dim"],
        Float[torch.Tensor, "batch_size num_slots+num_propagated 3"],
        Float[torch.Tensor, "batch_size num_entries-num_propagated hidden_dim"],
        Float[torch.Tensor, "batch_size num_entries-num_propagated hidden_dim"],
    ]:
        """Align a memory bank and propagate its first entries as queries.

        Args:
            query: Query embeddings of the frame.
            query_pos: Their position embeddings.
            reference_points: Their normalized reference points.
            bank: The bank of the frame, in the lidar frame.

        Returns:
            The queries, their position embeddings and reference points, each extended by the
            first ``num_propagated`` bank entries, then the embeddings and the position
            embeddings of the remaining entries, the extra self-attention keys.
        """
        temp_reference_point = (bank.reference_point - self.pc_range[:3]) / (
            self.pc_range[3:6] - self.pc_range[:3]
        )
        temp_pos = self.query_embedding(pos2posemb3d(temp_reference_point, self.hidden_dim // 2))
        temp_memory = bank.embedding

        if self.with_ego_pos:
            identity_ego_pose = identity_poses(query_pos.size(0), query_pos.size(1), query.device)
            rec_ego_motion = torch.cat(
                [
                    # Zero velocity and age. ``zeros_like`` of a tensor derived from parameters
                    # only, like the reference points, exports from CUDA as a CPU constant.
                    reference_points[..., :3] * 0.0,
                    identity_ego_pose[..., :3, :].flatten(-2),
                ],
                dim=-1,
            )
            rec_ego_motion = nerf_positional_encoding(rec_ego_motion)
            query = self.ego_pose_memory(query, rec_ego_motion)
            query_pos = self.ego_pose_pe(query_pos, rec_ego_motion)

            memory_ego_motion = torch.cat(
                [
                    bank.velo,
                    bank.timestamp,
                    bank.egopose[..., :3, :].flatten(-2),
                ],
                dim=-1,
            ).float()
            memory_ego_motion = nerf_positional_encoding(memory_ego_motion)
            temp_pos = self.ego_pose_pe(temp_pos, memory_ego_motion)
            temp_memory = self.ego_pose_memory(temp_memory, memory_ego_motion)

        # The current queries have age zero (``* 0.0`` for the reason above).
        query_pos = query_pos + self.time_embedding(
            pos2posemb1d(reference_points[..., :1] * 0.0, self.hidden_dim)
        )
        temp_pos = temp_pos + self.time_embedding(
            pos2posemb1d(bank.timestamp, self.hidden_dim).float()
        )

        if self.num_propagated > 0:
            query = torch.cat([query, temp_memory[:, : self.num_propagated]], dim=1)
            query_pos = torch.cat([query_pos, temp_pos[:, : self.num_propagated]], dim=1)
            reference_points = torch.cat(
                [reference_points, temp_reference_point[:, : self.num_propagated]], dim=1
            )
            temp_memory = temp_memory[:, self.num_propagated :]
            temp_pos = temp_pos[:, self.num_propagated :]

        return query, query_pos, reference_points, temp_memory, temp_pos

    def prepare_for_dn(
        self,
        batch_size: int,
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"] | None,
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"] | None,
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"] | None,
    ) -> tuple[
        Float[torch.Tensor, "batch_size num_slots 3"],
        Bool[torch.Tensor, "num_slots+num_propagated num_slots+num_entries"] | None,
        StreamPETRDenoisingQueries | None,
    ]:
        """Lead the learnable reference points with denoising queries in training.

        Every sample gets ``scalar`` groups of one query per box slot, up to the largest box
        count of the batch, in front of its learnable queries. A query of a slot with a box
        sits at the noised center of the box; a query of an empty slot sits at zero and is not
        valid. The attention mask keeps the denoising groups and the detection queries from
        seeing each other. Outside training, without denoising or without any box the
        reference points are returned unchanged.

        Args:
            batch_size: Number of samples.
            gt_boxes: Padded metric ``[cx, cy, cz, l, w, h, yaw, vx, vy]`` ground-truth boxes
                of every sample; ``None`` without ground truth.
            gt_labels: Class of every ground-truth box; ``None`` likewise.
            gt_valid_bboxes: Number of boxes of every sample, the leading ones of its row;
                ``None`` likewise.

        Returns:
            The per-sample reference points, the self-attention mask (``None`` without
            denoising queries) and the denoising bookkeeping (``None`` likewise).
        """
        reference_points = self.reference_points.weight
        if (
            not self.training
            or not self.with_dn
            or gt_boxes is None
            or gt_labels is None
            or gt_valid_bboxes is None
        ):
            return reference_points.unsqueeze(0).repeat(batch_size, 1, 1), None, None
        max_num_boxes = int(gt_valid_bboxes.max())
        if max_num_boxes == 0:
            return reference_points.unsqueeze(0).repeat(batch_size, 1, 1), None, None

        layout = DenoisingLayout(
            valid_masks=self._valid_masks(gt_valid_bboxes, max_num_boxes),
            num_groups=self.scalar,
            with_negatives=False,
        )
        box_indices = layout.box_indices
        query_valid_masks = layout.valid_masks[:, box_indices]
        known_labels = gt_labels[:, box_indices]
        known_boxes = gt_boxes[:, box_indices]
        known_bbox_center = known_boxes[..., :3].clone()

        if self.bbox_noise_scale > 0:
            diff = known_boxes[..., 3:6] / 2
            rand_prob = torch.rand_like(known_bbox_center) * 2 - 1.0
            known_bbox_center += rand_prob * diff * self.bbox_noise_scale
            background_masks = torch.norm(rand_prob, dim=-1) > self.split
            known_labels = known_labels.masked_fill(background_masks, self.num_classes)
        known_bbox_center = (known_bbox_center - self.pc_range[:3]) / (
            self.pc_range[3:6] - self.pc_range[:3]
        )
        known_bbox_center = known_bbox_center.clamp(min=0.0, max=1.0)
        known_bbox_center = known_bbox_center.masked_fill(~query_valid_masks.unsqueeze(-1), 0.0)

        denoising = StreamPETRDenoisingQueries(
            known_labels=known_labels,
            known_boxes=known_boxes,
            valid_masks=query_valid_masks,
        )
        padded_reference_points = torch.cat(
            [
                known_bbox_center.to(reference_points.dtype),
                reference_points.unsqueeze(0).repeat(batch_size, 1, 1),
            ],
            dim=1,
        )

        attn_mask = build_denoising_attention_mask(
            self.num_queries,
            layout.num_groups,
            layout.group_size,
            reference_points.device,
            denoising_first=True,
        )

        # Hybrid self-attention rows cover the propagated queries and its keys
        # additionally cover the non-propagated temporal memory.
        query_size = denoising.num_denoising_queries + self.num_queries + self.num_propagated
        key_size = denoising.num_denoising_queries + self.num_queries + self.memory_len
        temporal_attn_mask = torch.zeros(
            query_size, key_size, dtype=torch.bool, device=reference_points.device
        )
        temporal_attn_mask[: attn_mask.size(0), : attn_mask.size(1)] = attn_mask
        temporal_attn_mask[denoising.num_denoising_queries :, : denoising.num_denoising_queries] = (
            True
        )
        attn_mask = temporal_attn_mask

        return padded_reference_points, attn_mask, denoising

    def _decode_box_params(
        self, raw_box_params: torch.Tensor, reference_points: torch.Tensor
    ) -> torch.Tensor:
        """Decode regression outputs into the shared box parameterization.

        Boxes are ``[cx, cy, cz, log_l, log_w, log_h, sin, cos, vx, vy]`` with
        metric centers, for the losses and the deployed graph alike. The matching
        decodes them to metric boxes and the full-box cost encodes them again: an
        overflowing log size gives an infinite cost, which
        :meth:`HungarianAssigner3D.assign` bounds with ``nan_to_num``, and the yaw
        passes through ``atan2``, so the cost compares a unit ``(sin, cos)`` where
        the reference compares the raw regression.
        """
        reference = inverse_sigmoid(reference_points.clone())
        normalized_centers = (raw_box_params[..., :3] + reference[..., :3]).sigmoid()
        centers = normalized_centers * (self.pc_range[3:6] - self.pc_range[:3]) + self.pc_range[:3]
        return torch.cat([centers, raw_box_params[..., 3:]], dim=-1)

    @staticmethod
    def _valid_masks(
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"], max_num_boxes: int
    ) -> Bool[torch.Tensor, "batch_size max_num_boxes"]:
        """Mark the boxes of every sample in the padded ground truth.

        Args:
            gt_valid_bboxes: Number of boxes of every sample.
            max_num_boxes: Padded box count of the ground truth.

        Returns:
            True for the leading ``gt_valid_bboxes`` slots of every sample.
        """
        slots = torch.arange(max_num_boxes, device=gt_valid_bboxes.device)
        return slots.unsqueeze(0) < gt_valid_bboxes.unsqueeze(1)

    def _get_targets(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        box_params: Float[torch.Tensor, "batch_size num_queries 10"],
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"],
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"],
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"],
    ) -> StreamPETRTargets:
        """Match the queries of one decoder layer to the ground truth of every sample.

        Args:
            cls_logits: Class logits of the queries.
            box_params: Box regression of the queries.
            gt_boxes: Padded metric ground-truth boxes of every sample.
            gt_labels: Class of every ground-truth box.
            gt_valid_bboxes: Number of boxes of every sample.

        Returns:
            The class and the box every query is matched to.
        """
        batch_size, num_queries = cls_logits.shape[:2]
        labels = gt_labels.new_full((batch_size, num_queries), -1)
        bbox_targets = box_params.new_zeros((batch_size, num_queries, 9))
        assigned = self.assigner.assign(
            bboxes=denormalize_boxes3d(box_params),
            gt_bboxes=gt_boxes,
            gt_labels=gt_labels,
            cls_pred=cls_logits,
            valid_masks=self._valid_masks(gt_valid_bboxes, gt_boxes.shape[1]),
        )
        batch_inds, query_inds = torch.nonzero(assigned.gt_inds > 0, as_tuple=True)
        matched_gt_inds = assigned.gt_inds[batch_inds, query_inds] - 1
        labels[batch_inds, query_inds] = gt_labels[batch_inds, matched_gt_inds]
        bbox_targets[batch_inds, query_inds] = gt_boxes[batch_inds, matched_gt_inds]
        return StreamPETRTargets(labels=labels, bbox_targets=bbox_targets)

    def _loss_single(
        self,
        cls_scores: Float[torch.Tensor, "batch_size num_queries num_classes"],
        bbox_preds: Float[torch.Tensor, "batch_size num_queries 10"],
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"],
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"],
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"],
        class_weights: Float[torch.Tensor, " batch_size #num_classes"],
        total_pos: float,
    ) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, ""]]:
        """Compute the matching losses of one decoder layer.

        A matched query is vouched for by its box, so it keeps every classification term, as
        in TransFusion.

        Args:
            cls_scores: Class logits of the queries.
            bbox_preds: Box regression of the queries.
            gt_boxes: Padded metric ground-truth boxes of every sample.
            gt_labels: Class of every ground-truth box.
            gt_valid_bboxes: Number of boxes of every sample.
            class_weights: Classification weights of the unmatched queries of every sample,
                one for all the classes or one per class (see :meth:`loss`).
            total_pos: Positive count of the step, floored on its sum over the ranks by
                :meth:`loss`, so it can be below 1; the losses divide by it as given.

        Returns:
            The classification loss and the box loss of the layer.
        """
        targets = self._get_targets(cls_scores, bbox_preds, gt_boxes, gt_labels, gt_valid_bboxes)
        positive_masks = targets.labels >= 0

        target_labels = cls_scores.new_zeros(cls_scores.shape)
        target_labels[positive_masks, targets.labels[positive_masks]] = 1.0
        # (batch, Q, 1) matched queries over the (batch, 1, 1 or num_classes) sample weights.
        label_weights = torch.where(positive_masks.unsqueeze(-1), 1.0, class_weights.unsqueeze(1))
        loss_cls = (
            self.loss_cls_weight
            * self.loss_cls(cls_scores.float(), target_labels, weights=label_weights)
            / total_pos
        )

        # The regression loss runs over every query with 0/1 positive weights so
        # the regression branches join the backward graph on every rank each
        # step; positive-free batches contribute exactly zero.
        target_encodings = bbox_preds.new_zeros(bbox_preds.shape)
        target_encodings[positive_masks] = normalize_boxes3d(targets.bbox_targets[positive_masks])
        positive_weights = positive_masks.to(bbox_preds.dtype).unsqueeze(-1)
        per_box = self.loss_bbox(bbox_preds, target_encodings) * self.code_weights
        bbox_loss = self.loss_bbox_weight * (per_box * positive_weights).sum() / total_pos
        return loss_cls, bbox_loss

    @staticmethod
    def _denoising_predictions(
        denoising: StreamPETRDenoisingOutputs,
    ) -> tuple[
        Float[torch.Tensor, "num_layers num_known num_classes"],
        Float[torch.Tensor, "num_layers num_known 10"],
    ]:
        """Pick the logits and the boxes of the valid denoising queries, per decoder layer.

        Args:
            denoising: Outputs of the denoising queries.

        Returns:
            The class logits and the boxes of the valid queries, by sample and then by query.
        """
        return (
            denoising.cls_scores[:, denoising.valid_masks],
            denoising.bbox_preds[:, denoising.valid_masks],
        )

    def dn_loss_single(
        self,
        cls_scores: Float[torch.Tensor, "num_known num_classes"],
        bbox_preds: Float[torch.Tensor, "num_known 10"],
        known_bboxs: Float[torch.Tensor, "num_known 9"],
        known_labels: Int[torch.Tensor, " num_known"],
        cls_avg_factor: float,
        bbox_avg_factor: float,
        label_weights: Float[torch.Tensor, " num_known #num_classes"] | None = None,
    ) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, ""]]:
        """Compute denoising-query supervision for one decoder layer.

        The average factors are the denoising target counts of the step, floored on their sum
        over the ranks by :meth:`loss`, so they can be below 1; the losses divide by them as
        given. ``label_weights`` weight the classification terms of every denoising query, one
        for all the classes or one per class; None weights them all by one.
        """
        class_targets = cls_scores.new_zeros((known_labels.shape[0], self.num_classes))
        foreground = known_labels < self.num_classes
        if foreground.any():
            class_targets[foreground, known_labels[foreground]] = 1.0
        loss_cls = (
            self.dn_weight
            * self.loss_cls_weight
            * self.loss_cls(cls_scores.float(), class_targets, weights=label_weights)
            / cls_avg_factor
        )

        target_encoding = normalize_boxes3d(known_bboxs)
        loss_bbox = (
            self.dn_weight
            * self.loss_bbox_weight
            * (self.loss_bbox(bbox_preds, target_encoding) * self.code_weights).sum()
            / bbox_avg_factor
        )
        return loss_cls, loss_bbox

    def embed_tokens(
        self, img_features: torch.Tensor, pos_embed: torch.Tensor, cone: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn the image features into the decoder's memory tokens and their embeddings.

        Args:
            img_features: Image features ``(batch, num_cams, channels, height, width)``.
            pos_embed: Geometric position embedding of every token, see
                :meth:`position_embedding`.
            cone: Per-token camera cone of :meth:`position_embedding`.

        Returns:
            The memory tokens and their feature-modulated position embedding.
        """
        batch_size, num_cams, channels, feature_height, feature_width = img_features.shape
        memory = img_features.permute(0, 1, 3, 4, 2).reshape(
            batch_size, num_cams * feature_height * feature_width, channels
        )
        memory = self.memory_embed(memory)
        memory = self.spatial_alignment(memory, cone)
        return memory, self.featurized_pe(pos_embed, memory)

    def decode(
        self,
        memory: Float[torch.Tensor, "batch_size num_tokens hidden_dim"],
        pos_embed: Float[torch.Tensor, "batch_size num_tokens hidden_dim"],
        reference_points: Float[torch.Tensor, "batch_size num_slots 3"],
        query_attn_mask: (
            Bool[torch.Tensor, "num_slots+num_propagated num_slots+num_entries"] | None
        ),
        bank: MemoryBank,
        *,
        sanitize: bool = True,
    ) -> tuple[
        Float[torch.Tensor, "num_layers batch_size num_slots+num_propagated num_classes"],
        Float[torch.Tensor, "num_layers batch_size num_slots+num_propagated 10"],
        Float[torch.Tensor, "num_layers batch_size num_slots+num_propagated hidden_dim"],
    ]:
        """Run the decoder over the queries of the reference points and a memory bank.

        Args:
            memory: Memory tokens of :meth:`embed_tokens`.
            pos_embed: Their position embedding.
            reference_points: Normalized reference points of every query, the denoising
                queries first.
            query_attn_mask: Self-attention mask of the denoising groups, ``None`` without.
            bank: The bank of the frame, in the lidar frame.
            sanitize: Replace non-finite post-normed queries like the reference does. The
                deployed graph leaves it out: the runtime never feeds the bank non-finite
                values and the guard costs twenty graph nodes per layer.

        Returns:
            The class logits, the boxes and the post-normed queries of every decoder layer.
        """
        query_pos = self.query_embedding(pos2posemb3d(reference_points, self.hidden_dim // 2))
        # Zero queries (``* 0.0`` for the reason in ``temporal_alignment``); a non-finite
        # reference point gives a NaN row, as it already does in ``query_pos``.
        query = query_pos * 0.0
        query, query_pos, reference_points, temp_memory, temp_pos = self.temporal_alignment(
            query, query_pos, reference_points, bank
        )

        outputs_classes = []
        outputs_coords = []
        decoder_outputs = []
        for decoder_layer, cls_branch, reg_branch in zip(
            self.decoder, self.cls_branches, self.reg_branches
        ):
            query = decoder_layer(
                query, memory, query_pos, pos_embed, temp_memory, temp_pos, query_attn_mask
            )
            # Prediction and the memory consume the post-normed intermediates; the raw
            # query flows to the next layer.
            normed_query = self.post_norm(query)
            if sanitize:
                normed_query = torch.nan_to_num(normed_query)
            # The prediction branches run in float32 like the reference.
            with torch.autocast(device_type=query.device.type, enabled=False):
                query_fp32 = normed_query.float()
                cls_logits = cls_branch(query_fp32)
                box_params = self._decode_box_params(reg_branch(query_fp32), reference_points)
            outputs_classes.append(cls_logits)
            outputs_coords.append(box_params)
            decoder_outputs.append(normed_query)

        return (
            torch.stack(outputs_classes, dim=0),
            torch.stack(outputs_coords, dim=0),
            torch.stack(decoder_outputs, dim=0),
        )

    def forward(
        self,
        img_features: Float[torch.Tensor, "batch_size num_cams channels height width"],
        image_height: int,
        image_width: int,
        camera_intrinsics: Float[torch.Tensor, "batch_size num_cams 3 3"],
        lidar2img: Float[torch.Tensor, "batch_size num_cams 4 4"],
        timestamp: Float64[torch.Tensor, " batch_size"],
        prev_exists: Float[torch.Tensor, " batch_size"],
        ego_pose: Float[torch.Tensor, "batch_size 4 4"],
        ego_pose_inv: Float[torch.Tensor, "batch_size 4 4"],
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"] | None = None,
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"] | None = None,
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"] | None = None,
    ) -> StreamPETRHeadOutputs:
        """Predict StreamPETR query outputs from multiview image features.

        Args:
            img_features: Image features of every camera.
            image_height: Height of the images in pixels.
            image_width: Width of the images in pixels.
            camera_intrinsics: Intrinsics of the images as the network sees them.
            lidar2img: Lidar-to-image projection of every camera.
            timestamp: Sample time of every frame in seconds.
            prev_exists: 1.0 for every frame whose memory carries over, 0.0 where it is reset;
                from :attr:`stream_continuity`.
            ego_pose: Lidar-to-global pose of every frame.
            ego_pose_inv: Global-to-lidar pose of every frame.
            gt_boxes: Padded metric ``[cx, cy, cz, l, w, h, yaw, vx, vy]`` ground-truth boxes
                that seed the denoising queries in training; ``None`` without ground truth.
            gt_labels: Class of every ground-truth box; ``None`` likewise.
            gt_valid_bboxes: Number of boxes of every sample; ``None`` likewise.

        Returns:
            The class logits and boxes of every decoder layer, with those of the denoising
            queries apart in training.
        """
        bank = self.pre_update_memory(timestamp, prev_exists, ego_pose_inv)

        pos_embed, cone = self.position_embedding(
            img_features,
            camera_intrinsics,
            image_height,
            image_width,
            img2lidar=torch.inverse(lidar2img.float()),
        )
        memory, pos_embed = self.embed_tokens(img_features, pos_embed, cone)
        reference_points, query_attn_mask, denoising_queries = self.prepare_for_dn(
            img_features.shape[0], gt_boxes, gt_labels, gt_valid_bboxes
        )
        all_cls_scores, all_bbox_preds, decoder_outputs = self.decode(
            memory, pos_embed, reference_points, query_attn_mask, bank
        )

        num_denoising_queries = (
            denoising_queries.num_denoising_queries if denoising_queries is not None else 0
        )
        self.post_update_memory(
            bank,
            timestamp,
            ego_pose,
            all_cls_scores,
            all_bbox_preds,
            decoder_outputs,
            num_denoising_queries,
        )

        denoising = None
        if denoising_queries is not None:
            denoising = StreamPETRDenoisingOutputs(
                cls_scores=all_cls_scores[:, :, :num_denoising_queries, :],
                bbox_preds=all_bbox_preds[:, :, :num_denoising_queries, :],
                known_labels=denoising_queries.known_labels,
                known_boxes=denoising_queries.known_boxes,
                valid_masks=denoising_queries.valid_masks,
            )
            all_cls_scores = all_cls_scores[:, :, num_denoising_queries:, :]
            all_bbox_preds = all_bbox_preds[:, :, num_denoising_queries:, :]

        return StreamPETRHeadOutputs(
            all_cls_scores=all_cls_scores, all_bbox_preds=all_bbox_preds, denoising=denoising
        )

    def loss(
        self,
        outputs: StreamPETRHeadOutputs,
        gt_boxes: Float[torch.Tensor, "batch_size max_num_boxes 9"],
        gt_labels: Int64[torch.Tensor, "batch_size max_num_boxes"],
        gt_valid_bboxes: Int[torch.Tensor, " batch_size"],
        padding_mask: Bool[torch.Tensor, " batch_size"],
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None = None,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute multi-layer StreamPETR losses.

        ``padding_mask`` flags the padding samples of a streaming batch (see
        ``ModelGTBatch.padding_mask``), which take no part in the loss: every query of such
        a sample gets a zero classification weight. They come without boxes, so they give no
        regression target, no positive and no denoising query either. The weights only scale
        the loss terms, so a batch of padding alone still yields a zero loss over the whole
        graph.

        ``gt_annotated_class_masks`` is True where a class is annotated in a sample (see
        :class:`~autoware_ml.models.detection3d.task_modules.partial_annotations.PartialAnnotations`);
        None supervises every class. An object of a class not annotated in a sample may be there
        unannotated, so the unmatched queries and the denoising queries noised into the
        background of that sample leave the class out of their classification terms. A matched
        query and a denoising query that keeps the label of its box are vouched for by the box
        and keep every term, as in TransFusion. The masks change neither the matching, the
        regression nor the counts.

        The losses are sums over the objects divided by the counts of the step. In training the
        counts are averaged over the DDP ranks (see :func:`reduce_mean_count`) in one collective
        per step, which every rank runs whatever its ground truth, so the ranks stay in step. In
        evaluation nothing averages the gradients, so the counts of the rank are used and no
        collective runs. The positive count is the number of boxes: the assigner matches every
        box to one of the queries, in every decoder layer alike.

        Args:
            outputs: Head outputs of :meth:`forward`.
            gt_boxes: Padded metric ``[cx, cy, cz, l, w, h, yaw, vx, vy]`` ground-truth boxes.
            gt_labels: Class of every ground-truth box.
            gt_valid_bboxes: Number of boxes of every sample, the leading ones of its row.
            padding_mask: True for the padding samples of a streaming batch.
            gt_annotated_class_masks: True where a class is annotated in a sample.

        Returns:
            The loss of every decoder layer by name and their sum under ``loss``.

        Raises:
            ValueError: If ``padding_mask`` is not ``(batch_size,)`` or
                ``gt_annotated_class_masks`` is not ``(batch_size, num_classes)``.
        """
        all_cls_scores = outputs.all_cls_scores
        all_bbox_preds = outputs.all_bbox_preds
        num_queries = all_cls_scores.shape[2]
        batch_size = gt_boxes.shape[0]
        if padding_mask.shape != (batch_size,):
            raise ValueError(
                f"padding_mask must have shape (batch_size,) = ({batch_size},), got "
                f"{tuple(padding_mask.shape)}."
            )
        mask_shape = (batch_size, self.num_classes)
        if gt_annotated_class_masks is not None and gt_annotated_class_masks.shape != mask_shape:
            raise ValueError(
                "gt_annotated_class_masks must have shape (batch_size, num_classes) = "
                f"{mask_shape}, got {tuple(gt_annotated_class_masks.shape)}."
            )
        # The classes of the background terms of every sample: none in a padding sample and,
        # with partial annotations, the annotated ones. (batch, 1) or (batch, num_classes).
        supervised_classes = (~padding_mask).unsqueeze(-1)
        if gt_annotated_class_masks is not None:
            supervised_classes = supervised_classes & gt_annotated_class_masks
        class_weights = supervised_classes.to(all_cls_scores.dtype)

        num_positives = int(gt_valid_bboxes.clamp(max=num_queries).sum())
        num_targets = 0 if outputs.denoising is None else int(outputs.denoising.valid_masks.sum())
        # The denoising classification count is scaled by the expected positive rate of the
        # noised queries (reference recipe): a ball of radius ``split`` inside the unit noise
        # cube. Without denoising the two counts are 0 and unused.
        counts = all_cls_scores.new_tensor(
            [
                float(num_positives),
                num_targets * math.pi / 6 * self.split**3,
                float(num_targets),
            ]
        )
        counts = reduce_mean_count(counts) if self.training else counts.clamp(min=1.0)
        total_pos, dn_cls_avg_factor, dn_bbox_avg_factor = counts.tolist()

        losses_cls = []
        losses_bbox = []
        for cls_scores, bbox_preds in zip(all_cls_scores, all_bbox_preds):
            loss_cls, loss_bbox = self._loss_single(
                cls_scores,
                bbox_preds,
                gt_boxes,
                gt_labels,
                gt_valid_bboxes,
                class_weights,
                total_pos,
            )
            losses_cls.append(loss_cls)
            losses_bbox.append(loss_bbox)

        loss_dict: dict[str, torch.Tensor] = {
            "loss_cls": losses_cls[-1],
            "loss_bbox": losses_bbox[-1],
        }
        total_loss = losses_cls[-1] + losses_bbox[-1]
        for layer_index, (loss_cls, loss_bbox) in enumerate(zip(losses_cls[:-1], losses_bbox[:-1])):
            loss_dict[f"d{layer_index}.loss_cls"] = loss_cls
            loss_dict[f"d{layer_index}.loss_bbox"] = loss_bbox
            total_loss = total_loss + loss_cls + loss_bbox

        # The head makes denoising queries only when training with denoising on, and then only
        # for a batch with boxes; the ranks without boxes log zeros, so every key of the loss
        # dictionary is a distributed collective on every rank.
        if self.with_dn and self.training:
            if outputs.denoising is None:
                zero = all_cls_scores.new_tensor(0.0)
                loss_dict["dn_loss_cls"] = zero
                loss_dict["dn_loss_bbox"] = zero.clone()
                for layer_index in range(self.num_decoder_layers - 1):
                    loss_dict[f"d{layer_index}.dn_loss_cls"] = zero.clone()
                    loss_dict[f"d{layer_index}.dn_loss_bbox"] = zero.clone()
            else:
                output_known_class, output_known_coord = self._denoising_predictions(
                    outputs.denoising
                )
                # A denoising query takes the class weights of its sample; one that keeps the
                # label of its box keeps every term, like a matched query.
                valid_masks = outputs.denoising.valid_masks
                known_labels = outputs.denoising.known_labels[valid_masks]
                known_boxes = outputs.denoising.known_boxes[valid_masks]
                batch_indices = torch.nonzero(valid_masks, as_tuple=True)[0]
                dn_label_weights = class_weights[batch_indices]
                dn_label_weights[known_labels < self.num_classes] = 1.0
                dn_losses_cls = []
                dn_losses_bbox = []
                for cls_scores, bbox_preds in zip(output_known_class, output_known_coord):
                    dn_loss_cls, dn_loss_bbox = self.dn_loss_single(
                        cls_scores,
                        bbox_preds,
                        known_boxes,
                        known_labels,
                        dn_cls_avg_factor,
                        dn_bbox_avg_factor,
                        dn_label_weights,
                    )
                    dn_losses_cls.append(dn_loss_cls)
                    dn_losses_bbox.append(dn_loss_bbox)
                loss_dict["dn_loss_cls"] = dn_losses_cls[-1]
                loss_dict["dn_loss_bbox"] = dn_losses_bbox[-1]
                total_loss = total_loss + dn_losses_cls[-1] + dn_losses_bbox[-1]
                for layer_index, (loss_cls, loss_bbox) in enumerate(
                    zip(dn_losses_cls[:-1], dn_losses_bbox[:-1])
                ):
                    loss_dict[f"d{layer_index}.dn_loss_cls"] = loss_cls
                    loss_dict[f"d{layer_index}.dn_loss_bbox"] = loss_bbox
                    total_loss = total_loss + loss_cls + loss_bbox

        loss_dict["loss"] = total_loss
        return loss_dict

    def predict(self, outputs: StreamPETRHeadOutputs) -> list[Detection3DSamplePredictions]:
        """Decode final detections from the last decoder layer.

        Returns one typed prediction per sample, consumed by
        ``detection3d_eval_output`` and the metric suite. Box centers are
        gravity centers end to end: the annotations store them, the head
        regresses them, and the exported graph emits them. Nothing here may
        re-center the boxes, or the deployed output would silently diverge
        from what the metrics evaluate.
        """
        predictions = self.bbox_coder.decode(
            outputs.all_cls_scores[-1].float(), outputs.all_bbox_preds[-1].float()
        )
        return [
            Detection3DSamplePredictions(
                bboxes_3d=prediction["bboxes"],
                scores_3d=prediction["scores"],
                labels_3d=prediction["labels"].long(),
            )
            for prediction in predictions
        ]
