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
from jaxtyping import Bool, Float, Int64, Integer
from pydantic import BaseModel, ConfigDict, Field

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
    denormalize_boxes3d,
)
from autoware_ml.models.detection3d.heads.sparse4d.anchor_encoder import SparseBox3DEncoder
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DAssigner, Sparse4DTargets
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.criterion import (
    Sparse4DCriterion,
    Sparse4DLosses,
)
from autoware_ml.models.detection3d.heads.sparse4d.decoders.decoder import (
    Sparse4DDecoderConfig,
)
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    DenoisingQueryGenerator,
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
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.sparse_query_head import SparseQueryHead
from autoware_ml.models.detection3d.heads.sparse4d.refinement import (
    QualityChannel,
    SparseBox3DRefinementModule,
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


class Sparse4DHead(SparseQueryHead):
    """Temporal Sparse4D query head sampling the sparse PTv3 encoder stages.

    The decoder blocks of :class:`SparseQueryHead` refine the queries of the instance bank, the assigner matches them to the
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
            ValueError: See :class:`SparseQueryHead`.
        """
        super().__init__(
            embed_dims=embed_dims,
            instance_bank=instance_bank,
            anchor_encoder=SparseBox3DEncoder(embed_dims),
            kps_generator=lambda: SparseBox3DKeyPointsGenerator(
                embed_dims=embed_dims, num_learnable_pts=decoder.num_learnable_pts
            ),
            refine=lambda: SparseBox3DRefinementModule(
                embed_dims=embed_dims, num_classes=num_classes
            ),
            point_cloud_range=point_cloud_range,
            grid_size=grid_size,
            feature_strides=feature_strides,
            decoder=decoder,
            bev_pyramid=bev_pyramid,
            sample_voxels=sample_voxels,
        )
        self.num_classes = num_classes
        self.num_output = num_output
        self.denoising = denoising
        layout = SlotLayout(instance_bank.num_temp_instances)
        self.follower = TargetFollower(
            layout, tracking.min_observed_points, tracking.track_birth_score
        )
        self.track_ids = TrackIdAssigner(layout, tracking.track_birth_score)
        self.assigner = assigner
        self.criterion = criterion

    def reset(self) -> None:
        """Forget the cached instances, the followed instances and the tracks of every lane."""
        self.instance_bank.reset()
        self.follower.reset()
        self.track_ids.reset()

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
