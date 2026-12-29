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

"""Decoder of temporal instance queries over sparse encoder stages, shared by the query heads."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.ops.deformable_aggregation.bev_deformable_aggregation import BEVLevel
from autoware_ml.ops.deformable_aggregation.sparse_deformable_aggregation import SparseLevel
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3StageBEVPyramid, SparseStage
from autoware_ml.models.detection3d.heads.sparse4d.banks.bank_state import BankState
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.bev_aggregation import BEVKeypointAggregation
from autoware_ml.models.detection3d.heads.sparse4d.decoders.decoder import (
    Sparse4DDecoderBlock,
    Sparse4DDecoderConfig,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    Sparse4DDenoisingQueries,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import (
    KeypointAggregation,
    KeypointFeatureAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import KeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    Sparse4DFrameOutputs,
    TemporalStateInputs,
)
from autoware_ml.models.detection3d.heads.sparse4d.voxel_aggregation import (
    SparseLevelGrid,
    VoxelKeypointAggregation,
)


class _DecoderOutputs(NamedTuple):
    """Per layer outputs of the decoder and its final state.

    Attributes:
        classification: Class logits of every layer over the regular and the denoising queries.
        prediction: Anchor states of every layer over the same queries.
        quality: Quality logits of every layer over the same queries, empty for a head without
            quality.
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


class SparseQueryHead(nn.Module):
    """Decoder of temporal instance queries over sparse encoder stages, as in Sparse4D.

    Every decoder block samples the stages at keypoints of its anchors, runs an FFN and refines
    the anchors, every block after the first attends to the temporal memory and to the other
    queries. A subclass gives the instance bank, the anchor encoding, the keypoints and the
    refinement of its anchor kind.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        instance_bank: InstanceBank,
        anchor_encoder: nn.Module,
        kps_generator: Callable[[], KeyPointsGenerator],
        refine: Callable[[], nn.Module],
        point_cloud_range: Sequence[float],
        grid_size: float,
        feature_strides: Sequence[int],
        decoder: Sparse4DDecoderConfig,
        bev_pyramid: PTv3StageBEVPyramid | None = None,
        sample_voxels: bool = True,
    ) -> None:
        """Initialize the decoder.

        Args:
            embed_dims: Instance feature dimension, the feature width of the sampled stages.
            instance_bank: Queries of every frame and the instances cached across frames.
            anchor_encoder: Embedding of the anchors.
            kps_generator: Builds the keypoints of one block.
            refine: Builds the refinement of one block, which returns a ``Refinement``.
            point_cloud_range: Metric range of the voxel grid.
            grid_size: Metric size of the input voxel grid.
            feature_strides: Total pooling strides of the sampled stages, from the finest to
                the coarsest.
            decoder: Settings of the decoder blocks.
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
        self.embed_dims = embed_dims
        self.num_decoder = decoder.num_decoder
        self.bev_pyramid = bev_pyramid
        self.sample_voxels = sample_voxels
        self.instance_bank = instance_bank
        self.anchor_encoder = anchor_encoder
        self.level_grids = nn.ModuleList(
            [SparseLevelGrid(point_cloud_range, grid_size, stride) for stride in feature_strides]
        )
        self.blocks = nn.ModuleList(
            [
                Sparse4DDecoderBlock(
                    embed_dims,
                    decoder,
                    deformable=self._feature_aggregation(
                        decoder, len(feature_strides), kps_generator()
                    ),
                    refine=refine(),
                    attends=block_index > 0,
                )
                for block_index in range(decoder.num_decoder)
            ]
        )

    def _feature_aggregation(
        self,
        decoder: Sparse4DDecoderConfig,
        num_voxel_levels: int,
        kps_generator: KeyPointsGenerator,
    ) -> KeypointFeatureAggregation:
        """Build the keypoint sampling of one decoder block over every feature source.

        Args:
            decoder: Settings of the decoder blocks.
            num_voxel_levels: Number of sampled stages.
            kps_generator: Keypoints of the block.

        Returns:
            The sampling of the voxels and of the BEV maps the head reads, in this order.
        """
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
            if refined.quality is not None:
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
            quality=decoded.quality[-1] if decoded.quality else None,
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
            temp_anchor=torch.zeros(1, num_temp, bank.anchor_dim, device=device),
            temp_confidence=torch.zeros(1, num_temp, device=device),
            temp_valid=torch.zeros(1, device=device),
            time_interval=torch.full((1,), bank.default_time_interval, device=device),
            prev2current=torch.eye(4, device=device).unsqueeze(0),
        )
