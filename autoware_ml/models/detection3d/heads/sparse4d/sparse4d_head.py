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

import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int64, Integer
from pydantic import BaseModel, ConfigDict, Field

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DDenoisingOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3StageBEVPyramid, SparseStage
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    denormalize_boxes3d,
)
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.models.detection3d.heads.sparse4d.anchor_encoder import SparseBox3DEncoder
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DAssigner, Sparse4DTargets
from autoware_ml.models.detection3d.heads.sparse4d.banks.bank_state import BankState
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.bev_aggregation import BEVKeypointAggregation
from autoware_ml.models.detection3d.heads.sparse4d.criterion import (
    Sparse4DCriterion,
    Sparse4DLosses,
)
from autoware_ml.models.detection3d.heads.sparse4d.decoders.decoder import (
    Sparse4DDecoderBlock,
    Sparse4DDecoderConfig,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    DenoisingQueryGenerator,
    Sparse4DDenoisingQueries,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.ground_truth_encoder import (
    encode_ground_truth,
    pad_ground_truth,
)
from autoware_ml.models.detection3d.heads.sparse4d.trackers.instance_tracker import (
    SlotLayout,
    TargetFollower,
    TrackIdAssigner,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import (
    KeypointAggregation,
    KeypointFeatureAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.refinement import (
    QualityChannel,
    SparseBox3DRefinementModule,
)
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    Sparse4DFrameOutputs,
    TemporalStateInputs,
)
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import (
    SparseLevelGrid,
    VoxelKeypointAggregation,
)


class Sparse4DTrackingConfig(BaseModel):
    """Settings of the instances the temporal slots follow and of the track ids.

    Attributes:
        min_observed_points: Points an instance needs in one frame of a stream to become a
            target for the rest of the stream.
        track_birth_score: Score from which a query takes the instance it was assigned to in
            training and starts a new track in inference.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_observed_points: int = Field(ge=0)
    track_birth_score: float


class Sparse4DLossOutputs(NamedTuple):
    """Losses of one training step and the targets they were computed against.

    Attributes:
        losses: Losses of every decoder layer and of the denoising queries.
        targets: Targets of every decoder layer, the last one names the instance every query was
            matched to.
    """

    losses: Sparse4DLosses
    targets: list[Sparse4DTargets]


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


class Sparse4DHead(nn.Module):
    """Temporal Sparse4D query head sampling the sparse PTv3 encoder stages.

    The decoder blocks refine the queries of the instance bank, the assigner matches them to the
    ground truth and the criterion computes the losses. Training needs scene continuous batch
    slots, a ``StreamingDataModule`` composed with
    ``/datamodule/streaming@datamodule: default_streaming_datamodule``.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        embed_dims: int,
        instance_bank: InstanceBank,
        point_cloud_range: Sequence[float],
        grid_size: float,
        feature_strides: Sequence[int],
        tracking: Sparse4DTrackingConfig,
        assigner: Sparse4DAssigner,
        criterion: Sparse4DCriterion,
        decoder: Sparse4DDecoderConfig = Sparse4DDecoderConfig(),
        num_output: int = 300,
        denoising: DenoisingQueryGenerator | None = None,
        bev_pyramid: PTv3StageBEVPyramid | None = None,
        sample_voxels: bool = True,
    ) -> None:
        """Initialize the Sparse4D head.

        Args:
            num_classes: Number of detection classes.
            embed_dims: Instance feature dimension, the feature width of the sampled stages.
            instance_bank: Queries of every frame and the instances cached across frames.
            point_cloud_range: Metric range of the voxel grid.
            grid_size: Metric size of the input voxel grid.
            feature_strides: Total pooling strides of the sampled stages, from the finest to
                the coarsest.
            tracking: Settings of the followed instances and of the track ids.
            assigner: Matching of the queries to the ground truth.
            criterion: Losses of the matched and the denoising queries.
            decoder: Settings of the decoder blocks.
            num_output: Largest number of decoded boxes per sample.
            denoising: Builds the denoising queries appended in training steps, None trains
                without them.
            bev_pyramid: Builds the dense BEV maps of the stages the blocks sample, None samples
                no BEV map. Every keypoint interpolates the 4 cells around its ``(x, y)``
                bilinearly on every BEV level, its height is not read, and every keypoint inside
                the map reads a feature.
            sample_voxels: Sample the sparse voxels of the stages. Every keypoint interpolates the
                8 voxels around it trilinearly on every stage, empty voxels read zeros and the
                weighted sum is divided by the weight that landed on occupied voxels. Keeps the
                height of the features, but a keypoint in empty space reads nothing. With both
                sources every block adds the samples of both, each with its own weights.

        Raises:
            ValueError: If the instance bank holds features of another width, the head samples
                neither the voxels nor BEV maps, or the BEV pyramid projects other stages.
        """
        super().__init__()
        if not sample_voxels and bev_pyramid is None:
            raise ValueError("The head samples the sparse voxels, BEV maps or both.")
        if bev_pyramid is not None and bev_pyramid.stage_strides != list(feature_strides):
            raise ValueError(
                f"The head samples the stages of the strides {list(feature_strides)} but the BEV "
                f"pyramid projects stages of {bev_pyramid.stage_strides}."
            )
        if instance_bank.embed_dims != embed_dims:
            raise ValueError(
                f"The instance bank holds {instance_bank.embed_dims} channels, the head "
                f"{embed_dims}."
            )
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.num_decoder = decoder.num_decoder
        self.bev_pyramid = bev_pyramid
        self.sample_voxels = sample_voxels
        self.num_output = num_output
        self.denoising = denoising
        self.instance_bank = instance_bank
        layout = SlotLayout(instance_bank.num_temp_instances)
        self.follower = TargetFollower(
            layout, tracking.min_observed_points, tracking.track_birth_score
        )
        self.track_ids = TrackIdAssigner(layout, tracking.track_birth_score)
        self.assigner = assigner
        self.criterion = criterion
        self.anchor_encoder = SparseBox3DEncoder(embed_dims)
        self.level_grids = nn.ModuleList(
            [SparseLevelGrid(point_cloud_range, grid_size, stride) for stride in feature_strides]
        )
        self.blocks = nn.ModuleList(
            [
                Sparse4DDecoderBlock(
                    embed_dims,
                    decoder,
                    deformable=self._feature_aggregation(decoder, len(feature_strides)),
                    refine=SparseBox3DRefinementModule(
                        embed_dims=embed_dims, num_classes=num_classes
                    ),
                    attends=block_index > 0,
                )
                for block_index in range(decoder.num_decoder)
            ]
        )

    def reset(self) -> None:
        """Forget the cached instances, the followed instances and the tracks of every lane."""
        self.instance_bank.reset()
        self.follower.reset()
        self.track_ids.reset()

    def _feature_aggregation(
        self, decoder: Sparse4DDecoderConfig, num_voxel_levels: int
    ) -> KeypointFeatureAggregation:
        """Build the keypoint sampling of one decoder block over every feature source.

        Args:
            decoder: Settings of the decoder blocks.
            num_voxel_levels: Number of sampled stages.

        Returns:
            The sampling of the voxels and of the BEV maps the head reads, in this order.
        """
        kps_generator = SparseBox3DKeyPointsGenerator(
            embed_dims=self.embed_dims,
            fix_scale=decoder.fix_scale,
            num_learnable_pts=decoder.num_learnable_pts,
        )
        aggregations: list[KeypointAggregation] = []
        if self.sample_voxels:
            aggregations.append(
                VoxelKeypointAggregation(
                    embed_dims=self.embed_dims,
                    channels=self.embed_dims,
                    num_groups=decoder.num_groups,
                    num_levels=num_voxel_levels,
                    num_points=kps_generator.num_pts,
                    attn_drop=decoder.attn_drop,
                )
            )
        if self.bev_pyramid is not None:
            aggregations.append(
                BEVKeypointAggregation(
                    embed_dims=self.embed_dims,
                    channels=self.bev_pyramid.channels,
                    num_groups=decoder.num_groups,
                    num_levels=self.bev_pyramid.num_levels,
                    num_points=kps_generator.num_pts,
                    attn_drop=decoder.attn_drop,
                )
            )
        return KeypointFeatureAggregation(
            kps_generator=kps_generator, aggregations=aggregations, proj_drop=decoder.dropout
        )

    def check_voxels(self, stages: Sequence[SparseStage]) -> None:
        """Check that the voxels of every stage lie inside its grid.

        The voxel lookup checks them too, a BEV only head checks them here, as its BEV maps would
        read a voxel outside the grid in the wrong cell.
        """
        for grid, stage in zip(self.level_grids, stages, strict=True):
            grid.check_voxels(stage.grid_coord)

    def keypoint_sources(
        self, stages: Sequence[SparseStage]
    ) -> list[list[SparseLevel] | list[BEVLevel]]:
        """Levels of every feature source the blocks sample, once per frame.

        Args:
            stages: Fused stages from the finest to the coarsest.

        Returns:
            The voxel lookup of every stage and the BEV maps the head reads, in the order of the
            aggregations of every block.
        """
        sources: list[list[SparseLevel] | list[BEVLevel]] = []
        if self.sample_voxels:
            sources.append(
                [
                    grid(stage.feat, stage.grid_coord, stage.offset)
                    for grid, stage in zip(self.level_grids, stages, strict=True)
                ]
            )
        else:
            self.check_voxels(stages)
        if self.bev_pyramid is not None:
            sources.append(self.bev_pyramid(stages))
        return sources

    def _decode(
        self,
        sources: Sequence[Sequence[SparseLevel] | Sequence[BEVLevel]],
        state: BankState,
        denoising: Sparse4DDenoisingQueries | None,
    ) -> _DecoderOutputs:
        """Run the decoder blocks over the sampled sparse encoder stages.

        The temporal instances join the working set after block 0. Denoising queries ride at the
        tail and never reach the merge or the final state.

        Args:
            sources: Levels of every feature source the blocks sample.
            state: Fresh instances of the frame and the cached ones warped into it.
            denoising: Optional denoising queries appended at the tail with
                zero features and the isolation mask on the instance attention.

        Returns:
            The per layer outputs over the regular and the denoising queries
            and the final state of the regular queries.
        """
        instance_feature, anchor = state.instance_feature, state.anchor
        temp_feature = state.temp_feature
        num_query = self.instance_bank.num_anchor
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
        for block_index, block in enumerate(self.blocks):
            instance_feature, refined = block(
                instance_feature,
                anchor,
                anchor_embed,
                temp_feature,
                temp_anchor_embed,
                sources,
                state.time_interval,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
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
            Per layer outputs of the regular queries, the observed boxes and, in training steps
            with denoising, the outputs of the denoising queries.

        Raises:
            ValueError: If a denoising training step misses the ground truth.
        """
        if self.training and self.denoising is not None and gt_detections is None:
            raise ValueError("Denoising training steps need the ground truth boxes.")
        batch_size = stages[0].offset.shape[0]
        state = self.instance_bank.get(batch_size, timestamps_seconds, lidar2global, scene_tokens)
        num_query = self.instance_bank.num_anchor
        lane_continues = self.instance_bank.lane_continues
        query_index = self.instance_bank.carried_query_index
        self.follower.begin_frame(lane_continues, query_index, num_query)
        self.track_ids.begin_frame(lane_continues, query_index)
        observed = None
        denoising_queries = None
        if gt_detections is not None:
            observed = self.follower.observe(
                gt_detections.valid_bboxes_instance_ids(), gt_detections.valid_bboxes_num_points()
            )
            if self.training and self.denoising is not None:
                denoising_queries = self.denoising(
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
                    device=state.anchor.device,
                )

        decoded = self._decode(self.keypoint_sources(stages), state, denoising_queries)
        self.instance_bank.cache(
            decoded.instance_feature, decoded.anchor, decoded.cls_logits, lidar2global
        )

        classification = torch.stack(decoded.classification, dim=1)
        prediction = torch.stack(decoded.prediction, dim=1)
        quality = torch.stack(decoded.quality, dim=1)
        scores = self.query_scores(classification[:, -1, :num_query], quality[:, -1, :num_query])
        instance_ids = self.track_ids(scores.detach().float().max(dim=-1).values)
        return Sparse4DHeadOutputs(
            classification=classification[:, :, :num_query],
            prediction=prediction[:, :, :num_query],
            quality=quality[:, :, :num_query],
            instance_ids=instance_ids,
            instance_feature=decoded.instance_feature,
            denoising=None
            if denoising_queries is None
            else Sparse4DDenoisingOutputs(
                classification=classification[:, :, num_query:],
                prediction=prediction[:, :, num_query:],
                cls_targets=denoising_queries.cls_targets,
                box_targets=denoising_queries.box_targets,
                cls_weights=denoising_queries.cls_weights,
            ),
            observed=observed,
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
            self.keypoint_sources(stages),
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

    def loss(
        self,
        outputs: Sparse4DHeadOutputs,
        gt_boxes: Sequence[Float[torch.Tensor, "_num_gt_boxes box_dim"]],
        gt_labels: Sequence[Integer[torch.Tensor, " _num_gt_boxes"]],
        gt_instance_ids: Sequence[Int64[torch.Tensor, " _num_gt_boxes"]],
        lanes: Sequence[int],
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None = None,
    ) -> Sparse4DLossOutputs:
        """Match every layer, let the slots follow the last assignment and compute the losses.

        The loss reads the boxes observed in the stream so far. The first layer matches every query
        freely, the later ones keep the instances the temporal slots follow, which lead the queries
        from the second layer on. The slots of the next frame then follow the instances the last
        layer assigned, so a step computes its loss once.

        Args:
            outputs: Raw head outputs from :meth:`forward` of the given lanes.
            gt_boxes: Ground truth boxes ``(M, >=9)`` of every sample.
            gt_labels: Ground truth labels ``(M,)`` of every sample.
            gt_instance_ids: Instance id ``(M,)`` of every ground truth box.
            lanes: Batch lane of every sample.
            gt_annotated_class_masks: Per sample and class mask ``(B, num_classes)``, True where
                the class is annotated in the sample. None supervises every class.

        Returns:
            The losses and the targets of every decoder layer.

        Raises:
            ValueError: If forward() got no detection ground truth.
        """
        if outputs.observed is None:
            raise ValueError(
                "The Sparse4D loss needs forward() to receive the detection ground truth with the "
                "instance ids and the point counts of the boxes."
            )
        device = outputs.prediction.device
        observed = outputs.observed
        ground_truth = pad_ground_truth(
            encode_ground_truth(
                [boxes[mask] for boxes, mask in zip(gt_boxes, observed, strict=True)],
                [labels[mask] for labels, mask in zip(gt_labels, observed, strict=True)],
                device,
            ),
            [ids[mask] for ids, mask in zip(gt_instance_ids, observed, strict=True)],
            device,
        )
        slot_owners = self.follower.slot_owners(lanes)
        # TODO(amadeuszsz): Match on the GPU, so the slot owners stay on the device.
        # Every layer matches against the same slots, so they go to the host once
        host_owners = slot_owners.cpu().numpy()
        targets = [
            self.assigner(
                outputs.classification[:, layer_index],
                outputs.prediction[:, layer_index],
                ground_truth,
                None if layer_index == 0 else host_owners,
            )
            for layer_index in range(outputs.classification.shape[1])
        ]
        scores = self.query_scores(outputs.classification[:, -1], outputs.quality[:, -1]).detach()
        self.follower.set_query_owners(
            lanes, targets[-1].assigned_instance, scores.float().max(dim=-1).values
        )
        losses = self.criterion(
            outputs, targets, int((slot_owners >= 0).sum()), gt_annotated_class_masks
        )
        return Sparse4DLossOutputs(losses=losses, targets=targets)

    @staticmethod
    def query_scores(
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        quality: Float[torch.Tensor, "batch_size num_queries 2"],
    ) -> Float[torch.Tensor, "batch_size num_queries num_classes"]:
        """Detection score of every query and class, the class probability times the centerness.

        Args:
            cls_logits: Class logits of the last layer ``(B, N, num_classes)``.
            quality: Quality logits of the last layer ``(B, N, 2)``.

        Returns:
            The score of every query and class ``(B, N, num_classes)``.
        """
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
        scores, labels = self.query_scores(
            outputs.classification[:, -1], outputs.quality[:, -1]
        ).max(dim=-1)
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
