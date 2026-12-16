# Copyright (c) Horizon Robotics. All rights reserved.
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

"""Sparse4D v3 query detection head (arXiv 2311.11722) sampling a sparse voxel stage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float, Float32, Int64, Integer
from scipy.optimize import linear_sum_assignment

from autoware_ml.models.common.anchors import Anchors
from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DDenoisingOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.losses.detection3d.focal import SigmoidFocalLoss
from autoware_ml.losses.detection3d.gaussian_focal import GaussianFocalLoss
from autoware_ml.models.common.layers.input_dtype import LayerNorm, Linear, resolve_dtype
from autoware_ml.models.sparse4d.lidar_stages import SparseStage
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
    denormalize_boxes3d,
)
from autoware_ml.models.detection3d.task_modules.match_costs import ClassificationCost
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.utils.distributed import reduce_mean_count
from autoware_ml.models.detection3d.heads.sparse4d.anchor_encoder import SparseBox3DEncoder
from autoware_ml.models.detection3d.heads.sparse4d.banks.bank_state import BankState
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.deformable_aggregation import (
    SparseDeformableAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.denoising import (
    Sparse4DDenoisingQueries,
    build_sparse4d_denoising_queries,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth import (
    MatchingGroundTruth,
    encode_ground_truth,
    pad_ground_truth,
)
from autoware_ml.models.detection3d.heads.sparse4d.instance_attention import (
    DecoupledInstanceAttention,
)
from autoware_ml.models.detection3d.heads.sparse4d.instance_tracker import InstanceTracker
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.refinement import (
    QualityChannel,
    SparseBox3DRefinementModule,
)
from autoware_ml.models.detection3d.heads.sparse4d.temporal_state import (
    Sparse4DFrameOutputs,
    TemporalStateInputs,
)
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import SparseLevelGrid


class Sparse4DTargets(NamedTuple):
    """Training targets of one decoder layer from Hungarian matching.

    Attributes:
        cls_targets: One-hot class targets.
        box_targets: Anchor state targets.
        box_weights: Regression weights, zero for unmatched queries and unknown channels.
        matched: Whether every query is matched to a box.
        assigned_instance: Instance id of the box every query is matched to, -1 for background.
        num_pos: Number of matched queries.
    """

    cls_targets: Float[torch.Tensor, "batch_size num_queries num_classes"]
    box_targets: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    box_weights: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    matched: Bool[torch.Tensor, "batch_size num_queries"]
    assigned_instance: Int64[torch.Tensor, "batch_size num_queries"]
    num_pos: int


class _DecoderOutputs(NamedTuple):
    """Per layer outputs of the decoder and its final state.

    Attributes:
        classification: Class logits of every layer over the regular and the denoising queries.
        prediction: Anchor states of every layer over the same queries.
        quality: Quality logits of every layer over the same queries.
        instance_feature: Final instance features of the regular queries.
        anchor: Final anchors of the regular queries.
        cls_logits: Final class logits of the regular queries.
    """

    classification: list[Float[torch.Tensor, "batch_size num_all_queries num_classes"]]
    prediction: list[Float[torch.Tensor, "batch_size num_all_queries anchor_dim"]]
    quality: list[Float[torch.Tensor, "batch_size num_all_queries 2"]]
    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"]


class _QualityLosses(NamedTuple):
    """Quality losses of the regressed queries of one layer.

    Attributes:
        centerness: Centerness loss.
        yawness: Yawness loss.
    """

    centerness: Float[torch.Tensor, ""]
    yawness: Float[torch.Tensor, ""]


class Sparse4DHead(nn.Module):
    """Temporal Sparse4D query head sampling the sparse PTv3 encoder stages.

    Every block samples the stages at keypoints of its anchors, runs an FFN and refines the anchors.
    Every block after the first attends to the temporal memory and to the other queries. Training
    needs scene continuous batch slots, a ``StreamingDataModule`` composed with
    ``/datamodule/streaming@datamodule: default_streaming_datamodule``.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        embed_dims: int,
        anchor: Anchors,
        num_anchor: int,
        point_cloud_range: Sequence[float],
        grid_size: float,
        feature_strides: Sequence[int],
        num_temp_instances: int,
        min_observed_points: int,
        track_birth_score: float,
        num_decoder: int = 6,
        num_heads: int = 8,
        num_groups: int = 8,
        feedforward_channels: int = 512,
        dropout: float = 0.1,
        fix_scale: Sequence[Sequence[float]] = (
            (0.0, 0.0, 0.0),
            (0.45, 0.0, 0.0),
            (-0.45, 0.0, 0.0),
            (0.0, 0.45, 0.0),
            (0.0, -0.45, 0.0),
            (0.0, 0.0, 0.45),
            (0.0, 0.0, -0.45),
        ),
        num_learnable_pts: int = 6,
        attn_drop: float = 0.15,
        reg_weights: Sequence[float] = (2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        match_reg_weights: Sequence[float] = (2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0),
        cls_cost_weight: float = 2.0,
        box_cost_weight: float = 0.25,
        loss_cls_weight: float = 2.0,
        loss_box_weight: float = 0.25,
        loss_cns_weight: float = 1.0,
        loss_yns_weight: float = 1.0,
        cls_threshold_to_reg: float = 0.05,
        num_output: int = 300,
        default_time_interval: float = 0.1,
        min_time_interval: float = 0.05,
        max_time_interval: float = 2.0,
        confidence_decay: float = 0.36,
        dn_query_budget: int = 0,
        dn_noise_center: float = 0.5,
        dn_noise_center_neg: float = 1.0,
        dn_noise_size: float = 0.2,
        dn_noise_yaw: float = 0.39,
        dn_noise_velocity: float = 1.0,
        compute_dtype: str = "bfloat16",
    ) -> None:
        """Initialize the Sparse4D head.

        Args:
            num_classes: Number of detection classes.
            embed_dims: Instance feature dimension, the feature width of the
                sampled stage.
            anchor: K-means anchors of the training boxes ``(num_anchor, 10)``.
            num_anchor: Number of instances per frame.
            point_cloud_range: Metric range of the voxel grid.
            grid_size: Metric size of the input voxel grid.
            feature_strides: Total pooling strides of the sampled stages, from the finest to
                the coarsest.
            num_temp_instances: Instances propagated across frames.
            min_observed_points: Points an instance needs in one frame of a stream to become a
                target for the rest of the stream.
            track_birth_score: Score from which a query without a track starts a new one.
            num_decoder: Number of decoder blocks, at least two. The temporal instances join
                the queries after block 0, which reorders them, and the outputs and the cached
                state follow the order of the last block.
            num_heads: Attention heads of the instance attention.
            num_groups: Feature groups of the deformable aggregation.
            feedforward_channels: Hidden width of the FFN blocks.
            dropout: Dropout probability in the attention and FFN blocks.
            fix_scale: Fixed keypoint offsets as fractions of the box size.
            num_learnable_pts: Keypoints per anchor that the instance feature places.
            attn_drop: Keypoint dropout of the aggregation in training.
            reg_weights: Regression loss weight of every anchor channel.
            match_reg_weights: Matching cost weight of every anchor channel.
            cls_cost_weight: Classification cost weight of the matching.
            box_cost_weight: Regression cost weight of the matching.
            loss_cls_weight: Classification loss weight.
            loss_box_weight: Regression loss weight.
            loss_cns_weight: Centerness loss weight.
            loss_yns_weight: Yawness loss weight.
            cls_threshold_to_reg: Matched queries whose best class score is at
                most this value get no regression and quality loss. They still
                count as positives.
            num_output: Largest number of decoded boxes per sample.
            default_time_interval: Time interval in seconds without history.
            min_time_interval: Smallest frame gap that keeps the state of a slot.
            max_time_interval: Largest frame gap that keeps the state of a slot.
            confidence_decay: Decay of the cached instance confidence per second.
            dn_query_budget: Approximate number of denoising queries appended
                per sample in training steps, ``0`` turns denoising off.
            dn_noise_center: Upper bound of the positive center offset
                magnitude, as a fraction of the box half extent.
            dn_noise_center_neg: Upper bound of the negative center offset,
                negatives are displaced by ``U(dn_noise_center, dn_noise_center_neg)``.
            dn_noise_size: Half range of the uniform log size jitter.
            dn_noise_yaw: Half range of the uniform heading rotation in radians.
            dn_noise_velocity: Half range of the uniform velocity jitter in m/s.
            compute_dtype: Dtype of the instance features and the layers that read them, a
                torch dtype name. Training and the export compute in it, the anchors, keypoints,
                sampled features and outputs stay fp32.

        Raises:
            ValueError: If there are fewer than two decoder blocks, the weights do not cover the
                anchor channels or the denoising settings do not go together.
        """
        super().__init__()
        if num_decoder < 2:
            raise ValueError(f"num_decoder must be at least 2, got {num_decoder}.")
        if (
            len(reg_weights) != NORMALIZED_BOX3D_DIM
            or len(match_reg_weights) != NORMALIZED_BOX3D_DIM
        ):
            raise ValueError(
                f"reg_weights and match_reg_weights need {NORMALIZED_BOX3D_DIM} entries, got "
                f"{len(reg_weights)} and {len(match_reg_weights)}."
            )
        if dn_query_budget < 0:
            raise ValueError(f"dn_query_budget must be non-negative, got {dn_query_budget}.")
        if dn_query_budget > 0 and not 0.0 < dn_noise_center < dn_noise_center_neg:
            raise ValueError(
                f"Denoising needs 0 < dn_noise_center < dn_noise_center_neg, got "
                f"{dn_noise_center} and {dn_noise_center_neg}."
            )
        if min(dn_noise_size, dn_noise_yaw, dn_noise_velocity) < 0.0:
            raise ValueError("Denoising noise half ranges must be non-negative.")
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.num_decoder = num_decoder
        self.cls_cost = ClassificationCost(weight=cls_cost_weight)
        self.box_cost_weight = box_cost_weight
        self.loss_cls_weight = loss_cls_weight
        self.loss_box_weight = loss_box_weight
        self.loss_cns_weight = loss_cns_weight
        self.loss_yns_weight = loss_yns_weight
        self.cls_threshold_to_reg = cls_threshold_to_reg
        self.num_output = num_output
        self.dn_query_budget = dn_query_budget
        self.dn_noise_center = dn_noise_center
        self.dn_noise_center_neg = dn_noise_center_neg
        self.dn_noise_size = dn_noise_size
        self.dn_noise_yaw = dn_noise_yaw
        self.dn_noise_velocity = dn_noise_velocity
        self.compute_dtype = resolve_dtype(compute_dtype)
        self.reg_weights: Float[torch.Tensor, " anchor_dim"]
        self.register_buffer(
            "reg_weights", torch.tensor(list(reg_weights), dtype=torch.float32), persistent=False
        )
        self.match_reg_weights: Float[torch.Tensor, " anchor_dim"]
        self.register_buffer(
            "match_reg_weights",
            torch.tensor(list(match_reg_weights), dtype=torch.float32),
            persistent=False,
        )

        self.instance_bank = InstanceBank(
            num_anchor=num_anchor,
            embed_dims=embed_dims,
            anchor=anchor,
            num_temp_instances=num_temp_instances,
            default_time_interval=default_time_interval,
            min_time_interval=min_time_interval,
            max_time_interval=max_time_interval,
            confidence_decay=confidence_decay,
        )
        self.tracker = InstanceTracker(num_temp_instances, min_observed_points, track_birth_score)
        self.anchor_encoder = SparseBox3DEncoder(embed_dims, compute_dtype)
        self.gnn = nn.ModuleList(
            [
                DecoupledInstanceAttention(embed_dims, num_heads, dropout)
                for _ in range(num_decoder - 1)
            ]
        )
        self.gnn_norm = nn.ModuleList([LayerNorm(embed_dims) for _ in range(num_decoder - 1)])
        self.temp_gnn = nn.ModuleList(
            [
                DecoupledInstanceAttention(embed_dims, num_heads, dropout)
                for _ in range(num_decoder - 1)
            ]
        )
        self.temp_gnn_norm = nn.ModuleList([LayerNorm(embed_dims) for _ in range(num_decoder - 1)])
        self.level_grids = nn.ModuleList(
            [SparseLevelGrid(point_cloud_range, grid_size, stride) for stride in feature_strides]
        )
        self.deformable = nn.ModuleList(
            [
                SparseDeformableAggregation(
                    embed_dims=embed_dims,
                    num_groups=num_groups,
                    num_levels=len(feature_strides),
                    kps_generator=SparseBox3DKeyPointsGenerator(
                        embed_dims=embed_dims,
                        fix_scale=fix_scale,
                        num_learnable_pts=num_learnable_pts,
                    ),
                    proj_drop=dropout,
                    attn_drop=attn_drop,
                )
                for _ in range(num_decoder)
            ]
        )
        self.deformable_norm = nn.ModuleList([LayerNorm(embed_dims) for _ in range(num_decoder)])
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(
                    Linear(embed_dims, feedforward_channels),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                    Linear(feedforward_channels, embed_dims),
                    nn.Dropout(dropout),
                )
                for _ in range(num_decoder)
            ]
        )
        self.ffn_norm = nn.ModuleList([LayerNorm(embed_dims) for _ in range(num_decoder)])
        self.refine = nn.ModuleList(
            [
                SparseBox3DRefinementModule(embed_dims=embed_dims, num_classes=num_classes)
                for _ in range(num_decoder)
            ]
        )
        self.loss_cls = SigmoidFocalLoss()
        self.loss_yns = GaussianFocalLoss()

    def reset(self) -> None:
        """Forget the cached instances and the tracks of every lane."""
        self.instance_bank.reset()
        self.tracker.reset()

    def levels(self, stages: Sequence[SparseStage]) -> list[SparseLevel]:
        """Look up the voxels of every sampled stage once per frame."""
        return [
            grid(stage.feat, stage.grid_coord, stage.offset)
            for grid, stage in zip(self.level_grids, stages, strict=True)
        ]

    def _decode(
        self,
        levels: Sequence[SparseLevel],
        state: BankState,
        denoising: Sparse4DDenoisingQueries | None,
    ) -> _DecoderOutputs:
        """Run the decoder blocks over the sampled sparse encoder stages.

        The temporal instances join the working set after block 0. Denoising queries ride at the
        tail and never reach the merge or the final state. The instance features run in the
        compute dtype, the final state returns them in fp32 as the anchors and the logits.

        Args:
            levels: Sampled stages with their voxel lookup.
            state: Fresh instances of the frame and the cached ones warped into it.
            denoising: Optional denoising queries appended at the tail with
                zero features and the isolation mask on the instance attention.

        Returns:
            The per layer outputs over the regular and the denoising queries
            and the final state of the regular queries.
        """
        instance_feature, anchor = state.instance_feature.to(self.compute_dtype), state.anchor
        temp_feature = state.temp_feature.to(self.compute_dtype)
        num_query = instance_feature.shape[1]
        attn_mask = None
        key_padding_mask = None
        if denoising is not None:
            dn_feature = instance_feature.new_zeros(
                (instance_feature.shape[0], denoising.anchor.shape[1], instance_feature.shape[-1])
            )
            instance_feature = torch.cat([instance_feature, dn_feature], dim=1)
            anchor = torch.cat([anchor, denoising.anchor], dim=1)
            attn_mask = denoising.attn_mask
            # The padding slots of a batch with fewer boxes hide from every query
            key_padding_mask = torch.cat(
                [
                    denoising.cls_weights.new_zeros(
                        (instance_feature.shape[0], num_query), dtype=torch.bool
                    ),
                    denoising.cls_weights == 0,
                ],
                dim=1,
            )
        anchor_embed = self.anchor_encoder(anchor)
        temp_anchor_embed = self.anchor_encoder(state.temp_anchor)
        classification: list[Float[torch.Tensor, "batch_size num_all_queries num_classes"]] = []
        prediction: list[Float[torch.Tensor, "batch_size num_all_queries anchor_dim"]] = []
        quality: list[Float[torch.Tensor, "batch_size num_all_queries 2"]] = []
        for block_index in range(self.num_decoder):
            if block_index > 0:
                instance_feature = self.temp_gnn[block_index - 1](
                    instance_feature, anchor_embed, temp_feature, temp_anchor_embed
                )
                instance_feature = self.temp_gnn_norm[block_index - 1](instance_feature)
                instance_feature = self.gnn[block_index - 1](
                    instance_feature,
                    anchor_embed,
                    attn_mask=attn_mask,
                    key_padding_mask=key_padding_mask,
                )
                instance_feature = self.gnn_norm[block_index - 1](instance_feature)
            instance_feature = self.deformable[block_index](
                instance_feature, anchor, anchor_embed, levels
            )
            instance_feature = self.deformable_norm[block_index](instance_feature)
            instance_feature = self.ffn_norm[block_index](
                instance_feature + self.ffn[block_index](instance_feature)
            )
            refined = self.refine[block_index](
                instance_feature, anchor, anchor_embed, state.time_interval
            )
            anchor = refined.anchor
            classification.append(refined.cls_logits)
            prediction.append(anchor)
            quality.append(refined.quality)
            if block_index == 0:
                merged = self.instance_bank.merge_temporal(
                    instance_feature[:, :num_query],
                    anchor[:, :num_query],
                    refined.cls_logits[:, :num_query],
                    temp_feature,
                    state.temp_anchor,
                    state.temp_valid,
                )
                instance_feature = torch.cat(
                    [merged.instance_feature, instance_feature[:, num_query:]], dim=1
                )
                anchor = torch.cat([merged.anchor, anchor[:, num_query:]], dim=1)
            if block_index != self.num_decoder - 1:
                anchor_embed = self.anchor_encoder(anchor)
                # Read the temporal memory at the refined anchors
                if block_index > 0:
                    temp_anchor_embed = anchor_embed[:, : temp_anchor_embed.shape[1]]
        return _DecoderOutputs(
            classification=classification,
            prediction=prediction,
            quality=quality,
            instance_feature=instance_feature[:, :num_query].float(),
            anchor=anchor[:, :num_query],
            cls_logits=classification[-1][:, :num_query],
        )

    def forward(
        self,
        stages: Sequence[SparseStage],
        timestamps_seconds: Float[torch.Tensor, " batch_size"],
        lidar2global: Float[torch.Tensor, "batch_size 4 4"],
        scene_tokens: Sequence[str],
        gt_detections: Detection3DGTBatch | None = None,
    ) -> Sparse4DHeadOutputs:
        """Run the decoder over the sampled sparse encoder stages and advance the tracks.

        With the ground truth the head records which boxes were observed in the stream so far,
        only those feed the denoising queries and the loss.

        Args:
            stages: Fused stages from the finest to the coarsest.
            timestamps_seconds: Frame timestamps ``(B,)`` in seconds.
            lidar2global: Poses ``(B, 4, 4)`` with the augmentations folded in.
            scene_tokens: Scene identifiers of the frames.
            gt_detections: Detection ground truth of the batch, to train and evaluate.

        Returns:
            Per layer outputs of the regular queries and, in training steps
            with denoising, of the denoising queries.

        Raises:
            ValueError: If a denoising training step misses the ground truth.
        """
        if self.training and self.dn_query_budget > 0 and gt_detections is None:
            raise ValueError("Denoising training steps need the ground truth boxes.")
        batch_size = stages[0].offset.shape[0]
        state = self.instance_bank.get(batch_size, timestamps_seconds, lidar2global, scene_tokens)
        num_query = state.anchor.shape[1]
        self.tracker.begin_frame(
            self.instance_bank.lane_continues, self.instance_bank.carried_query_index, num_query
        )
        denoising = None
        if gt_detections is not None:
            observed = self.tracker.observe(
                gt_detections.valid_bboxes_instance_ids(), gt_detections.valid_bboxes_num_points()
            )
            if self.training and self.dn_query_budget > 0:
                denoising = build_sparse4d_denoising_queries(
                    [
                        boxes[mask]
                        for boxes, mask in zip(
                            gt_detections.valid_bboxes_3d(), observed, strict=True
                        )
                    ],
                    [
                        labels[mask]
                        for labels, mask in zip(
                            gt_detections.valid_labels_3d(), observed, strict=True
                        )
                    ],
                    num_query=num_query,
                    num_classes=self.num_classes,
                    query_budget=self.dn_query_budget,
                    reg_weights=self.reg_weights,
                    noise_center=self.dn_noise_center,
                    noise_center_neg=self.dn_noise_center_neg,
                    noise_size=self.dn_noise_size,
                    noise_yaw=self.dn_noise_yaw,
                    noise_velocity=self.dn_noise_velocity,
                )

        decoded = self._decode(self.levels(stages), state, denoising)
        self.instance_bank.cache(
            decoded.instance_feature, decoded.anchor, decoded.cls_logits, lidar2global
        )

        classification = torch.stack(decoded.classification, dim=1)
        prediction = torch.stack(decoded.prediction, dim=1)
        quality = torch.stack(decoded.quality, dim=1)
        scores = self._query_scores(classification[:, -1, :num_query], quality[:, -1, :num_query])
        instance_ids = self.tracker.assign_track_ids(scores.detach().float().max(dim=-1).values)
        return Sparse4DHeadOutputs(
            classification=classification[:, :, :num_query],
            prediction=prediction[:, :, :num_query],
            quality=quality[:, :, :num_query],
            instance_ids=instance_ids,
            instance_feature=decoded.instance_feature,
            denoising=None
            if denoising is None
            else Sparse4DDenoisingOutputs(
                classification=classification[:, :, num_query:],
                prediction=prediction[:, :, num_query:],
                cls_targets=denoising.cls_targets,
                box_targets=denoising.box_targets,
                box_weights=denoising.box_weights,
                cls_weights=denoising.cls_weights,
            ),
        )

    def forward_temporal_export(
        self, stages: Sequence[SparseStage], state: TemporalStateInputs
    ) -> Sparse4DFrameOutputs:
        """Run the decoder with the bank state at the graph boundary.

        A frame's ``*_out`` state feeds the next one. The query index of every state slot lets
        the runtime carry its track ids into the slots.

        Args:
            stages: Fused stages from the finest to the coarsest.
            state: Bank state of the last frame.

        Returns:
            The last layer outputs and the state of the next frame.
        """
        bank = self.instance_bank
        fresh = bank.fresh_instances(stages[0].offset.shape[0])
        gated = bank.gate_temporal_state(
            state.temp_instance_feature,
            state.temp_anchor,
            state.temp_confidence,
            state.temp_valid,
            state.time_interval,
            state.prev2current,
        )
        decoded = self._decode(
            self.levels(stages),
            BankState(
                instance_feature=fresh.instance_feature,
                anchor=fresh.anchor,
                time_interval=state.time_interval,
                temp_feature=gated.feature,
                temp_anchor=gated.anchor,
                temp_valid=state.temp_valid,
            ),
            None,
        )
        selection = bank.select_temporal_state(
            decoded.instance_feature,
            decoded.anchor,
            decoded.cls_logits,
            gated.confidence,
            state.time_interval,
        )
        return Sparse4DFrameOutputs(
            classification=decoded.classification[-1],
            prediction=decoded.prediction[-1],
            quality=decoded.quality[-1],
            instance_feature=decoded.instance_feature,
            temp_instance_feature_out=selection.feature,
            temp_anchor_out=selection.anchor,
            temp_confidence_out=selection.confidence,
            temp_query_index_out=selection.query_index,
        )

    def temporal_state_export_inputs(self, device: torch.device) -> TemporalStateInputs:
        """Return the reset state of one lane, the sample inputs of the temporal export."""
        bank = self.instance_bank
        num_temp = bank.num_temp_instances
        return TemporalStateInputs(
            temp_instance_feature=torch.zeros(1, num_temp, self.embed_dims, device=device),
            temp_anchor=torch.zeros(1, num_temp, NORMALIZED_BOX3D_DIM, device=device),
            temp_confidence=torch.zeros(1, num_temp, device=device),
            temp_valid=torch.zeros(1, device=device),
            time_interval=torch.full((1,), bank.default_time_interval, device=device),
            prev2current=torch.eye(4, device=device).unsqueeze(0),
        )

    @torch.no_grad()
    def _matching_cost(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        ground_truth: MatchingGroundTruth,
    ) -> Float32[torch.Tensor, "batch_size num_queries max_num_gt_boxes"]:
        """Matching cost of every query against every ground truth box of its sample.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            ground_truth: Padded ground truth of the batch.

        Returns:
            Classification plus weighted box cost ``(B, N, M)``, padded boxes included, which the
            matching never reads.
        """
        cls_cost = self.cls_cost(cls_logits.float(), ground_truth.labels, ground_truth.labels >= 0)
        box_delta = pred_anchor.float()[:, :, None] - ground_truth.anchor[:, None]
        box_cost = (box_delta.abs() * self.match_reg_weights).sum(dim=-1)
        return cls_cost + self.box_cost_weight * box_cost

    def _assign_targets(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        ground_truth: MatchingGroundTruth,
        slot_owners: Int64[np.ndarray, "batch_size num_temp_instances"] | None,
    ) -> Sparse4DTargets:
        """Match the predictions of one layer to the ground truth one to one.

        A leading temporal slot that follows an instance keeps that instance as its target, or
        gets background when the instance is gone. The other queries are Hungarian matched to the
        instances no slot follows.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            ground_truth: Padded ground truth of the batch.
            slot_owners: Instance each leading temporal slot follows ``(B, K)`` on the host, -1
                for free slots, or None to match every query freely.

        Returns:
            Stacked classification and regression targets.

        Raises:
            ValueError: If the matching cost is not finite.
        """
        batch_size, num_queries = cls_logits.shape[:2]
        device = cls_logits.device
        # The matching runs on the host. One copy of the costs of the batch, so the host waits for
        # the GPU once per layer.
        host_cost = self._matching_cost(cls_logits, pred_anchor, ground_truth).cpu().numpy()
        empty = np.zeros(0, dtype=np.int64)
        matched_samples, matched_preds, matched_gts = [empty], [empty], [empty]
        matched_ids = [empty]
        for sample_index, (num_gt, sample_ids) in enumerate(
            zip(ground_truth.num_boxes, ground_truth.instance_ids, strict=True)
        ):
            cost = host_cost[sample_index, :, :num_gt]
            if not np.isfinite(cost).all():
                raise ValueError("The matching cost is not finite, the predictions diverged.")
            free_pred = np.ones(num_queries, dtype=bool)
            free_gt = np.ones(num_gt, dtype=bool)
            fixed_pred, fixed_gt = empty, empty
            if slot_owners is not None:
                owners = slot_owners[sample_index]
                # Instance ids are unique in a frame, so every slot follows at most one box. A free
                # slot, owner -1, follows none, even a box whose instance id is -1.
                followed = (owners[:, None] == sample_ids[None, :]) & (owners[:, None] >= 0)
                fixed_pred, fixed_gt = np.nonzero(followed)
                free_pred[: owners.shape[0]] = owners < 0
                free_gt[fixed_gt] = False
            if num_gt > 0:
                free_pred_indices = np.flatnonzero(free_pred)
                free_gt_indices = np.flatnonzero(free_gt)
                hungarian_pred, hungarian_gt = linear_sum_assignment(
                    cost[free_pred_indices][:, free_gt_indices]
                )
                pred_indices = np.concatenate([fixed_pred, free_pred_indices[hungarian_pred]])
                gt_indices = np.concatenate([fixed_gt, free_gt_indices[hungarian_gt]])
                matched_samples.append(np.full(pred_indices.shape[0], sample_index))
                matched_preds.append(pred_indices)
                matched_gts.append(gt_indices)
                matched_ids.append(sample_ids[gt_indices])
        # One copy back, then the targets of the whole batch are written at once
        matches = (matched_samples, matched_preds, matched_gts, matched_ids)
        sample_indices, pred_indices, gt_indices, instance = torch.from_numpy(
            np.stack([np.concatenate(indices) for indices in matches])
        ).to(device)
        cls_targets = cls_logits.new_zeros(
            (batch_size, num_queries, self.num_classes), dtype=torch.float32
        )
        box_targets = pred_anchor.new_zeros((batch_size, num_queries, NORMALIZED_BOX3D_DIM))
        box_weights = pred_anchor.new_zeros((batch_size, num_queries, NORMALIZED_BOX3D_DIM))
        matched = torch.zeros((batch_size, num_queries), dtype=torch.bool, device=device)
        assigned_instance = torch.full(
            (batch_size, num_queries), -1, dtype=torch.long, device=device
        )
        cls_targets[
            sample_indices, pred_indices, ground_truth.labels[sample_indices, gt_indices]
        ] = 1.0
        box_targets[sample_indices, pred_indices] = ground_truth.anchor[sample_indices, gt_indices]
        box_weights[sample_indices, pred_indices] = self.reg_weights
        matched[sample_indices, pred_indices] = True
        assigned_instance[sample_indices, pred_indices] = instance
        num_pos = int(pred_indices.shape[0])

        return Sparse4DTargets(
            cls_targets=cls_targets,
            box_targets=box_targets,
            box_weights=box_weights,
            matched=matched,
            assigned_instance=assigned_instance,
            num_pos=num_pos,
        )

    def _quality_losses(
        self,
        quality: Float[torch.Tensor, "batch_size num_queries 2"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        targets: Sparse4DTargets,
        reg_mask: Bool[torch.Tensor, "batch_size num_queries"],
        avg_factor: float,
    ) -> _QualityLosses:
        """Supervise the centerness and the yawness of the regressed queries.

        Args:
            quality: Quality logits ``(B, N, 2)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            targets: Matching targets of the layer.
            reg_mask: Queries that get regression and quality losses ``(B, N)``.
            avg_factor: Normalization factor of the centerness and the yawness loss.

        Returns:
            The centerness and the yawness loss.
        """
        # Mask by weight, not indexing, so DDP always sees the quality layers
        quality = quality.float()
        weights = reg_mask.to(quality.dtype)
        anchor = pred_anchor.detach().float()
        center_distance = torch.linalg.vector_norm(
            anchor[..., NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1]
            - targets.box_targets[..., NormalizedBox3DChannel.X : NormalizedBox3DChannel.Z + 1],
            dim=-1,
        )
        loss_cns = (
            F.binary_cross_entropy_with_logits(
                quality[..., QualityChannel.CENTERNESS],
                torch.exp(-center_distance),
                reduction="none",
            )
            * weights
        ).sum() / avg_factor
        yaw_agrees = (
            F.cosine_similarity(
                anchor[..., NormalizedBox3DChannel.SIN_YAW : NormalizedBox3DChannel.COS_YAW + 1],
                targets.box_targets[
                    ..., NormalizedBox3DChannel.SIN_YAW : NormalizedBox3DChannel.COS_YAW + 1
                ],
                dim=-1,
            )
            > 0
        ).to(quality.dtype) * weights
        loss_yns = self.loss_yns(
            quality[..., QualityChannel.YAWNESS], yaw_agrees, weights=weights, avg_factor=avg_factor
        )
        return _QualityLosses(centerness=loss_cns, yawness=loss_yns)

    def assign(
        self,
        outputs: Sparse4DHeadOutputs,
        gt_boxes: Sequence[Float[torch.Tensor, "_num_gt_boxes box_dim"]],
        gt_labels: Sequence[Integer[torch.Tensor, " _num_gt_boxes"]],
        gt_instance_ids: Sequence[Int64[torch.Tensor, " _num_gt_boxes"]],
        lanes: Sequence[int],
    ) -> list[Sparse4DTargets]:
        """Match the queries of every layer to the ground truth one to one.

        The head keeps the boxes observed in the stream so far and lets its slots follow their
        instances from the second layer on, where the temporal slots lead the queries. The
        assignment leaves the stream state alone, see :meth:`follow_assignment`.

        Args:
            outputs: Raw head outputs from :meth:`forward` of the given lanes.
            gt_boxes: Ground truth boxes ``(M, >=9)`` of every sample.
            gt_labels: Ground truth labels ``(M,)`` of every sample.
            gt_instance_ids: Instance id ``(M,)`` of every ground truth box.
            lanes: Batch lane of every sample.

        Returns:
            The targets of every decoder layer, the last one also names the instance every
            query was matched to.

        Raises:
            ValueError: If forward() got no detection ground truth.
        """
        device = outputs.prediction.device
        masks = self.tracker.observed_masks()
        observed = [masks[lane] for lane in lanes]
        gt_boxes = [boxes[mask] for boxes, mask in zip(gt_boxes, observed, strict=True)]
        gt_labels = [labels[mask] for labels, mask in zip(gt_labels, observed, strict=True)]
        gt_instance_ids = [ids[mask] for ids, mask in zip(gt_instance_ids, observed, strict=True)]
        # Every layer matches against the same boxes and slots, so they go to the host once
        slot_owners = self.tracker.slot_owners(lanes).cpu().numpy()
        ground_truth = pad_ground_truth(
            encode_ground_truth(gt_boxes, gt_labels, device, torch.float32),
            gt_instance_ids,
            device,
        )
        return [
            self._assign_targets(
                outputs.classification[:, layer_index],
                outputs.prediction[:, layer_index],
                ground_truth,
                None if layer_index == 0 else slot_owners,
            )
            for layer_index in range(outputs.classification.shape[1])
        ]

    def follow_assignment(
        self, outputs: Sparse4DHeadOutputs, targets: Sequence[Sparse4DTargets], lanes: Sequence[int]
    ) -> None:
        """Let the temporal slots of the next frame follow the instances the last layer assigned.

        The model calls it once per step after :meth:`assign`, so computing a loss again changes
        no stream state.

        Args:
            outputs: Raw head outputs from :meth:`forward` of the given lanes.
            targets: Targets of every decoder layer from :meth:`assign`.
            lanes: Batch lane of every sample.
        """
        scores = self.query_scores(outputs).detach()
        self.tracker.set_query_owners(
            lanes, targets[-1].assigned_instance, scores.float().max(dim=-1).values
        )

    def loss_from_targets(
        self,
        outputs: Sparse4DHeadOutputs,
        targets: Sequence[Sparse4DTargets],
        lanes: Sequence[int],
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None = None,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the matched losses of every layer from its targets and the denoising losses.

        Denoising queries are graded against their source box without matching.

        Args:
            outputs: Raw head outputs from :meth:`forward` of the given lanes.
            targets: Targets of every decoder layer from :meth:`assign`.
            lanes: Batch lane of every sample.
            gt_annotated_class_masks: Per sample and class mask ``(B, num_classes)``, True where
                the class is annotated in the sample. None supervises every class.

        Returns:
            Loss dictionary with the terms of every layer and their sum under ``loss``.
        """
        loss_dict: dict[str, Float[torch.Tensor, ""]] = {}
        num_layers = outputs.classification.shape[1]
        class_weights = self._class_weights(
            len(lanes), gt_annotated_class_masks, outputs.classification.device
        )
        total_pos = 0
        # The counts of every layer in one reduction, the host reads them back once
        avg_factors = reduce_mean_count(
            outputs.classification.new_tensor(
                [float(t.num_pos) for t in targets], dtype=torch.float32
            )
        ).tolist()
        for layer_index, layer_targets in enumerate(targets):
            cls_logits = outputs.classification[:, layer_index]
            pred_anchor = outputs.prediction[:, layer_index]
            total_pos += layer_targets.num_pos
            avg_factor = avg_factors[layer_index]

            # A matched query is vouched for by its box, the others skip the unannotated classes
            cls_weights = torch.where(layer_targets.matched[..., None], 1.0, class_weights[:, None])
            loss_cls = self.loss_cls(
                cls_logits.flatten(end_dim=1).float(),
                layer_targets.cls_targets.flatten(end_dim=1),
                weights=cls_weights.flatten(end_dim=1),
                avg_factor=avg_factor,
            )
            confident = (
                cls_logits.detach().float().max(dim=-1).values.sigmoid() > self.cls_threshold_to_reg
            )
            reg_mask = layer_targets.matched & confident
            box_error = (
                pred_anchor.float() - layer_targets.box_targets
            ).abs() * layer_targets.box_weights
            loss_box = (box_error * reg_mask[..., None]).sum() / avg_factor
            quality_losses = self._quality_losses(
                outputs.quality[:, layer_index], pred_anchor, layer_targets, reg_mask, avg_factor
            )

            prefix = "layer_-1" if layer_index == num_layers - 1 else f"layer_{layer_index}"
            loss_dict[f"{prefix}_loss_cls"] = self.loss_cls_weight * loss_cls
            loss_dict[f"{prefix}_loss_bbox"] = self.loss_box_weight * loss_box
            loss_dict[f"{prefix}_loss_cns"] = self.loss_cns_weight * quality_losses.centerness
            loss_dict[f"{prefix}_loss_yns"] = self.loss_yns_weight * quality_losses.yawness

        loss_dict["num_followed"] = outputs.classification.new_tensor(
            float((self.tracker.slot_owners(lanes) >= 0).sum()), dtype=torch.float32
        )
        loss_dict["num_pos"] = outputs.classification.new_tensor(
            total_pos / max(num_layers, 1), dtype=torch.float32
        )
        if outputs.denoising is not None:
            loss_dict.update(self._denoising_losses(outputs.denoising, class_weights))
        loss_dict["loss"] = sum(value for key, value in loss_dict.items() if "loss" in key)
        return loss_dict

    def _class_weights(
        self,
        batch_size: int,
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None,
        device: torch.device,
    ) -> Float[torch.Tensor, "batch_size num_classes"]:
        """Classification weights of every sample and class, zero for the unannotated classes.

        Args:
            batch_size: Number of samples.
            gt_annotated_class_masks: Per sample and class mask ``(B, num_classes)``, True where
                the class is annotated in the sample. None supervises every class.
            device: Device of the weights.

        Returns:
            Weights ``(B, num_classes)``, one for the annotated classes and zero for the others.

        Raises:
            ValueError: If the mask does not cover every sample and class.
        """
        if gt_annotated_class_masks is None:
            return torch.ones((batch_size, self.num_classes), device=device)
        if tuple(gt_annotated_class_masks.shape) != (batch_size, self.num_classes):
            raise ValueError(
                f"gt_annotated_class_masks must have shape ({batch_size}, {self.num_classes}), "
                f"got {tuple(gt_annotated_class_masks.shape)}."
            )
        return gt_annotated_class_masks.to(device=device, dtype=torch.float32)

    def _denoising_losses(
        self,
        denoising: Sparse4DDenoisingOutputs,
        class_weights: Float[torch.Tensor, "batch_size num_classes"],
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the classification and regression losses of the denoising queries.

        Args:
            denoising: Denoising outputs and targets of the batch.
            class_weights: Classification weights of every sample and class ``(B, num_classes)``.

        Returns:
            Denoising loss terms of every layer and the denoising positive count.
        """
        loss_dict: dict[str, Float[torch.Tensor, ""]] = {}
        num_layers = denoising.classification.shape[1]
        positive = denoising.cls_targets.sum(dim=-1) > 0
        dn_avg_factor = float(reduce_mean_count(positive.sum().float()))
        # A positive is vouched for by its source box, a negative skips the unannotated classes
        cls_weights = torch.where(positive[..., None], 1.0, class_weights[:, None])
        cls_weights = (cls_weights * denoising.cls_weights[..., None]).flatten(end_dim=1)
        for layer_index in range(num_layers):
            dn_loss_cls = self.loss_cls(
                denoising.classification[:, layer_index].flatten(end_dim=1).float(),
                denoising.cls_targets.flatten(end_dim=1),
                weights=cls_weights,
                avg_factor=dn_avg_factor,
            )
            dn_box_error = (
                denoising.prediction[:, layer_index].float() - denoising.box_targets
            ).abs() * denoising.box_weights

            prefix = "layer_-1" if layer_index == num_layers - 1 else f"layer_{layer_index}"
            loss_dict[f"{prefix}_loss_dn_cls"] = self.loss_cls_weight * dn_loss_cls
            loss_dict[f"{prefix}_loss_dn_bbox"] = (
                self.loss_box_weight * dn_box_error.sum() / dn_avg_factor
            )
        loss_dict["dn_num_pos"] = denoising.classification.new_tensor(
            dn_avg_factor, dtype=torch.float32
        )
        return loss_dict

    def query_scores(
        self, outputs: Sparse4DHeadOutputs
    ) -> Float[torch.Tensor, "batch_size num_queries num_classes"]:
        """Detection score of every query and class of the last layer.

        Args:
            outputs: Raw head outputs from :meth:`forward`.

        Returns:
            The class probabilities weighted by the centerness.
        """
        return self._query_scores(outputs.classification[:, -1], outputs.quality[:, -1])

    @staticmethod
    def _query_scores(
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        quality: Float[torch.Tensor, "batch_size num_queries 2"],
    ) -> Float[torch.Tensor, "batch_size num_queries num_classes"]:
        """Class probability times centerness of every query and class."""
        return (
            cls_logits.float().sigmoid()
            * quality[..., QualityChannel.CENTERNESS].float().sigmoid()[..., None]
        )

    def decode_outputs(self, outputs: Detection3DHeadOutputs) -> ModelPredictions:
        """Decode the last layer into metric space boxes, as the deployed runtime does.

        Every query gives one box of its best class, scored by the class probability times the
        centerness. The top ``num_output`` boxes stay, each carrying the track id of its query.
        Nothing is suppressed, the one-to-one matching of training leaves one query per object.

        Args:
            outputs: Raw head outputs from :meth:`forward`.

        Returns:
            One Detection3DSamplePredictions per sample of the batch, wrapped in ModelPredictions.
        """
        outputs = outputs.sparse4d_head()
        # The centerness is per query, so the best class is the one with the largest logit
        scores, labels = self.query_scores(outputs).max(dim=-1)
        pred_anchor = outputs.prediction[:, -1]

        results = []
        for sample_scores, sample_labels, sample_anchor, sample_ids in zip(
            scores, labels, pred_anchor, outputs.instance_ids, strict=True
        ):
            keep_count = min(self.num_output, sample_scores.numel())
            top_scores, top_indices = sample_scores.topk(keep_count)
            results.append(
                Detection3DSamplePredictions(
                    bboxes_3d=denormalize_boxes3d(sample_anchor[top_indices]),
                    scores_3d=top_scores,
                    labels_3d=sample_labels[top_indices],
                    instance_ids=sample_ids[top_indices],
                )
            )
        return ModelPredictions(detection3d_predictions=results)
