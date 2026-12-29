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

"""Sparse4D model: the PTv3 lidar encoder, the Sparse4D detection head and the PTv3
segmentation head.

The Sparse4D head needs scenario streams, see ``StreamingDataModule``, composed with
``/datamodule/streaming@datamodule: default_streaming_datamodule``. Its export carries the
instance bank state through the inputs and the outputs of the detection graph.
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar, NamedTuple

import torch
from jaxtyping import Bool, Float
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from autoware_ml.deployment.graphs import DeploymentGraph, GraphTensor
from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.models.common.anchors import empty_anchors
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DTargets
from autoware_ml.models.detection3d.heads.sparse4d.criterion import Sparse4DLosses
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import Sparse4DHead
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    TEMPORAL_STATE_INPUT_NAMES,
)
from autoware_ml.models.detection3d.task_modules.partial_annotations import PartialAnnotations
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.multi.detection3d_frames import (
    detection3d_frame_mask,
    detection3d_gt_batch,
    empty_unsupervised_predictions,
)
from autoware_ml.models.multi.sparse4d.export import (
    LIDAR_ENCODER_GRAPH,
    SEG3D_HEAD_GRAPH,
    SPARSE4D_EXPORT_OUTPUT_NAMES,
    Sparse4DHeadExportModule,
)
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3Det3DFeaturePyramid, SparseStage
from autoware_ml.models.segmentation3d.encoders.ptv3 import PointTransformerV3Encoder
from autoware_ml.models.segmentation3d.encoders.voxel import VoxelFeatureEncoder
from autoware_ml.models.segmentation3d.heads.ptv3 import (
    PTv3Seg3DDecoderHead,
    segmentation3d_point_loss,
    segmentation3d_predict_outputs,
)
from autoware_ml.models.segmentation3d.ptv3_base import (
    PTv3BaseModel,
    PTv3EncoderExportModule,
    PTv3Seg3DHeadExportModule,
    split_block_parameters,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor


class Detection3DLosses(NamedTuple):
    """Detection losses of one step with the supervision they came from.

    Attributes:
        losses: Losses of every decoder layer.
        targets: Targets of every decoder layer over the supervised frames.
        supervised_mask: Whether every frame takes part in the detection loss.
    """

    losses: Sparse4DLosses
    targets: list[Sparse4DTargets]
    supervised_mask: Bool[torch.Tensor, " batch_size"]


class AttachedHeadLosses(NamedTuple):
    """Losses of a head attached to the Sparse4D branches.

    Attributes:
        weight: Weight of the head loss in the step loss.
        losses: Loss terms of the head by name, the head loss under ``loss``.
    """

    weight: float
    losses: dict[str, Float[torch.Tensor, ""]]


class Sparse4DModel(PTv3BaseModel):
    """Sparse4D model with the temporal Sparse4D detection head and the segmentation head."""

    # The instance bank and the tracker need lane-contiguous batches.
    requires_streaming: ClassVar[bool] = True
    skips_unsupervised_frames: ClassVar[bool] = True
    encoder_graph: ClassVar[str] = LIDAR_ENCODER_GRAPH

    def __init__(
        self,
        encoder: PointTransformerV3Encoder,
        voxel_encoder: VoxelFeatureEncoder,
        seg3d_head: PTv3Seg3DDecoderHead,
        det_fusion: PTv3Det3DFeaturePyramid,
        bbox_head: Sparse4DHead,
        log_dict_configs: LogDictConfigs,
        data_preprocessor: DataPreprocessor,
        optimizer: Callable[..., Optimizer] | None = None,
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        optimizer_group_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        metric_suites: Sequence[MetricSuite] | None = None,
        segmentation3d_loss_weight: float = 1.0,
        detection3d_loss_weight: float = 1.0,
        grid_size: float | None = None,
        point_cloud_range: Sequence[float] | None = None,
        partial_annotations: PartialAnnotations | None = None,
    ) -> None:
        """Initialize the Sparse4D model.

        Args:
            encoder: PTv3 encoder module shared by both branches.
            voxel_encoder: Voxel feature encoder feeding the embedding stem.
            seg3d_head: Segmentation decoder head owning losses and the classifier.
            det_fusion: Top-down fusion of the deepest encoder stage into the finer stages,
                whose sparse voxels the detection head samples.
            bbox_head: Temporal Sparse4D query head.
            log_dict_configs: Logging settings of the step metrics.
            data_preprocessor: Data preprocessor of the input batches.
            optimizer: Callable that returns an optimizer when given model parameters.
            scheduler: Callable that returns a scheduler when given the optimizer.
            optimizer_group_overrides: Optimizer overrides by parameter group name.
            scheduler_config: Lightning scheduler metadata such as ``interval``.
            metric_suites: Metric suites accumulated during validation and test.
            segmentation3d_loss_weight: Weight of the segmentation loss term.
            detection3d_loss_weight: Weight of the detection loss term.
            grid_size: Voxel grid size of the encoder input.
            point_cloud_range: Point-cloud range of the encoder input.
            partial_annotations: Maps the dataset's per-sample annotation flag to the classes
                the head must not supervise in that sample. None supervises every class.

        Raises:
            ValueError: If the pyramid and the head disagree on the strides of the sampled levels.
        """
        super().__init__(
            encoder=encoder,
            voxel_encoder=voxel_encoder,
            grid_size=grid_size,
            point_cloud_range=point_cloud_range,
            log_dict_configs=log_dict_configs,
            data_preprocessor=data_preprocessor,
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_group_overrides=optimizer_group_overrides,
            scheduler_config=scheduler_config,
            metric_suites=metric_suites,
        )
        # Stage k pools by the product of the first k encoder strides
        stage_strides = list(itertools.accumulate(encoder.stride, operator.mul, initial=1))
        first = len(stage_strides) - det_fusion.num_stages
        pyramid_strides = stage_strides[first : first + det_fusion.num_levels]
        head_strides = [grid.feature_stride for grid in bbox_head.level_grids]
        if head_strides != pyramid_strides:
            raise ValueError(
                f"The pyramid returns the strides {pyramid_strides} but the head samples "
                f"{head_strides}."
            )
        self.seg3d_head = seg3d_head
        self.det_fusion = det_fusion
        self.bbox_head = bbox_head
        self.partial_annotations = partial_annotations
        self.segmentation3d_loss_weight = segmentation3d_loss_weight
        self.detection3d_loss_weight = detection3d_loss_weight

    def build_optimizer_groups(self) -> Mapping[str, Sequence[torch.nn.Parameter]]:
        """Group the pretrained encoder parameters apart from the newly initialized heads."""
        encoder_default_params, encoder_block_params = split_block_parameters(self.encoder)
        return {
            "encoder_default": encoder_default_params,
            "encoder_block": encoder_block_params,
            "seg3d_head": [p for p in self.seg3d_head.parameters() if p.requires_grad],
            "det3d_branch": [
                parameter
                for module in (self.det_fusion, self.bbox_head)
                for parameter in module.parameters()
                if parameter.requires_grad
            ],
        }

    def reset_streams(self) -> None:
        """Forget the temporal state of every lane, so the next frame of a lane starts a stream."""
        self.bbox_head.reset()

    def on_train_start(self) -> None:
        """Refuse to train from empty anchors.

        Raises:
            ValueError: If neither the weights, the checkpoint nor the AnchorFilling callback
                filled the anchors.
        """
        super().on_train_start()
        empty = empty_anchors(self)
        if empty:
            raise ValueError(
                f"The {empty} anchors are empty. Train with the AnchorFilling callback, or start "
                "from weights holding them."
            )

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Encode the batch once and run the detection and the segmentation heads.

        The frame metadata places every frame of a stream for the temporal head, the boxes feed
        the denoising queries and their instance ids and point counts the tracks.

        Args:
            multi_task_batch_inputs: Model inputs with the voxels, the frame metadata and, to
                train or evaluate, the detection ground truth.

        Returns:
            The Sparse4D head outputs and the segmentation logits.

        Raises:
            ValueError: If the batch carries no frame metadata.
        """
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if frame_meta is None:
            raise ValueError("The Sparse4D head needs the frame metadata of every sample.")
        point = self.encode_batch(multi_task_batch_inputs)
        # Fuse before the decoder, SerializedUnpooling pops the encoder chain
        det3d_stages = self.det_fusion(point)
        seg3d_logits = self.seg3d_head(point)
        det3d_outputs = self.bbox_head(
            det3d_stages,
            timestamps_seconds=frame_meta.timestamps,
            lidar2global=frame_meta.ego2globals,
            scene_tokens=frame_meta.scene_tokens,
            gt_detections=multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch,
        )
        return ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None,
                transfusion_head_outputs=None,
                sparse4d_head_outputs=det3d_outputs,
            ),
            segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=seg3d_logits),
            **self.attached_head_outputs(det3d_stages, det3d_outputs, multi_task_batch_inputs),
        )

    def attached_head_outputs(
        self,
        stages: Sequence[SparseStage],
        det3d_outputs: Sparse4DHeadOutputs,
        multi_task_batch_inputs: ModelBatchInputs,
    ) -> dict[str, Any]:
        """Outputs of the heads a subclass attaches to the Sparse4D branches, none here.

        Args:
            stages: Fused stages the detection head sampled.
            det3d_outputs: Outputs of the detection head.
            multi_task_batch_inputs: Model inputs of the step.

        Returns:
            The model output fields of the attached heads by name.
        """
        return {}

    def compute_metrics(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        multi_task_outputs: ModelOutputs,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the combined segmentation and detection losses and log the step values.

        Frames without ground-truth boxes and samples padding a streaming lane skip the
        detection loss. The step values name the detection terms of the last layer only.
        """
        seg3d_losses = segmentation3d_point_loss(
            self.seg3d_head, multi_task_outputs.segmentation3d().logits, multi_task_batch_inputs
        )
        detection = self.detection3d_losses(multi_task_batch_inputs, multi_task_outputs)
        attached = self.attached_head_losses(multi_task_batch_inputs, multi_task_outputs, detection)
        self.log_step_metrics(
            self.combine_losses(
                seg3d_losses, detection.losses.named(last_layer_only=True), attached
            ),
            multi_task_batch_inputs,
        )
        return self.combine_losses(seg3d_losses, detection.losses.named(), attached)

    def attached_head_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        multi_task_outputs: ModelOutputs,
        detection: Detection3DLosses,
    ) -> dict[str, AttachedHeadLosses]:
        """Losses of the heads a subclass attaches to the Sparse4D branches, none here.

        Args:
            multi_task_batch_inputs: Model inputs with the ground truth.
            multi_task_outputs: Raw outputs from :meth:`forward`.
            detection: Detection losses with the targets the attached heads follow.

        Returns:
            The losses of every attached head by its name.
        """
        return {}

    def combine_losses(
        self,
        seg3d_losses: Mapping[str, Float[torch.Tensor, ""]],
        det3d_losses: Mapping[str, Float[torch.Tensor, ""]],
        attached: Mapping[str, AttachedHeadLosses],
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Weight and sum the losses of every head by logged name.

        Args:
            seg3d_losses: Segmentation losses.
            det3d_losses: Detection losses by name.
            attached: Losses of the attached heads by head name.

        Returns:
            The terms of every head, the weighted losses and their sum under ``loss``.
        """
        weighted_seg3d_loss = self.segmentation3d_loss_weight * seg3d_losses["loss"]
        weighted_det3d_loss = self.detection3d_loss_weight * det3d_losses["loss"]
        metrics = {
            "seg3d_loss_ce": seg3d_losses["loss_ce"],
            "seg3d_loss_lovasz": seg3d_losses["loss_lovasz"],
            "seg3d_loss": seg3d_losses["loss"],
            "weighted_seg3d_loss": weighted_seg3d_loss,
            "weighted_det3d_loss": weighted_det3d_loss,
            "loss": weighted_det3d_loss + weighted_seg3d_loss,
            **{f"det3d_{name}": value for name, value in det3d_losses.items()},
        }
        for name, head in attached.items():
            weighted = head.weight * head.losses["loss"]
            metrics[f"weighted_{name}_loss"] = weighted
            metrics["loss"] = metrics["loss"] + weighted
            metrics.update({f"{name}_{term}": value for term, value in head.losses.items()})
        return metrics

    def detection3d_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        multi_task_outputs: ModelOutputs,
    ) -> Detection3DLosses:
        """Compute the detection losses of the supervised frames.

        A batch without a supervised frame runs the same losses over no frame, so every step
        reports the same terms, as the epoch sync of the logged values across ranks needs.

        Args:
            multi_task_batch_inputs: Model inputs with the ground truth.
            multi_task_outputs: Raw outputs from :meth:`forward`.

        Returns:
            The detection losses and targets of every decoder layer and the supervised frames.
        """
        gt_detections = detection3d_gt_batch(multi_task_batch_inputs)
        # Samples that pad a streaming lane take no part in the loss
        supervised_mask = detection3d_frame_mask(
            gt_detections
        ) & multi_task_batch_inputs.multi_task_gt_batch.supervised_mask().to(
            gt_detections.gt_bboxes_3d.device
        )
        lanes = supervised_mask.nonzero().flatten().tolist()
        annotated_class_masks = None
        if self.partial_annotations is not None:
            status = gt_detections.gt_traffic_cone_barrier_bbox_status
            annotated_class_masks = self.partial_annotations.build_annotated_class_masks(
                None if status is None else status[supervised_mask]
            )
        head_losses = self.bbox_head.loss(
            multi_task_outputs.detection3d().sparse4d_head().select_samples(supervised_mask),
            [gt_detections.valid_bboxes_3d()[lane] for lane in lanes],
            [gt_detections.valid_labels_3d()[lane] for lane in lanes],
            [gt_detections.valid_bboxes_instance_ids()[lane] for lane in lanes],
            lanes,
            annotated_class_masks,
        )
        return Detection3DLosses(head_losses.losses, head_losses.targets, supervised_mask)

    def log_step_metrics(
        self, metrics: dict[str, Float[torch.Tensor, ""]], multi_task_batch_inputs: ModelBatchInputs
    ) -> None:
        """Log the per-step values of rank 0 in training, to watch the convergence in an epoch.

        Args:
            metrics: Step values to log.
            multi_task_batch_inputs: Model inputs of the step.
        """
        if not self.training:
            return
        self.log_dict(
            {f"train_step/{name}": value.detach() for name, value in metrics.items()},
            on_step=True,
            on_epoch=False,
            batch_size=self.get_log_batch_size(multi_task_batch_inputs),
        )

    def build_eval_output(
        self, batch: ModelBatchInputs, predictions: ModelPredictions
    ) -> EvalOutput:
        """Produce the detection and the current frame segmentation eval data.

        Frames without detection supervision contribute empty predictions. The frames carry
        which boxes were observed in the stream so far and the stream of every frame.

        Args:
            batch: Model inputs of the evaluation step.
            predictions: Predictions :meth:`decode_outputs` gave for the batch.

        Returns:
            The eval output of the detection and the segmentation suites.
        """
        det3d_mask = detection3d_frame_mask(detection3d_gt_batch(batch))
        scored_detection3d = empty_unsupervised_predictions(
            predictions.detection3d_predictions, det3d_mask
        )
        return super().build_eval_output(
            batch, predictions.model_copy(update={"detection3d_predictions": scored_detection3d})
        )

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode the boxes and the point labels of the batch for inference.

        Args:
            multi_task_batch_inputs: Model inputs holding the grid samples the logits were
                predicted for.
            outputs: Raw outputs returned by :meth:`forward`.

        Returns:
            The decoded boxes of every sample and the label of every original point.
        """
        return ModelPredictions(
            detection3d_predictions=self.bbox_head.decode_outputs(
                outputs.detection3d()
            ).detection3d_predictions,
            segmentation3d_predictions=segmentation3d_predict_outputs(
                outputs.segmentation3d().logits, multi_task_batch_inputs
            ),
        )

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare ``lidar_encoder``, ``seg3d_head`` and the temporal ``det3d_head``.

        Returns:
            The three graphs, the model outputs are the seg head's, then the det head's.

        Raises:
            ValueError: If the grid size or the point cloud range is missing, or anchors are
                empty.
        """
        if self.grid_size is None or self.point_cloud_range is None:
            raise ValueError(
                "grid_size and point_cloud_range must be provided at construction time to deploy."
            )
        empty = empty_anchors(self)
        if empty:
            raise ValueError(
                f"The {empty} anchors are empty, export the weights of a trained model."
            )
        sparse_shape, serialization_depth = self.compute_export_geometry(torch.device("cpu"))
        return (
            replace(
                PTv3EncoderExportModule(
                    self.encoder,
                    self.voxel_encoder,
                    self.EXPORT_ORDER,
                    sparse_shape,
                    serialization_depth,
                ).build_deployment_graph(),
                name=self.encoder_graph,
            ),
            replace(
                PTv3Seg3DHeadExportModule(
                    self.seg3d_head, self.EXPORT_ORDER, sparse_shape, self.encoder.stride
                ).build_deployment_graph(),
                name=SEG3D_HEAD_GRAPH,
            ),
            Sparse4DHeadExportModule(
                self.det_fusion,
                self.bbox_head,
                self.det3d_export_output_names(),
                len(self.encoder.stride) + 1,
            ).build_deployment_graph(),
        )

    def deployment_inputs(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> dict[str, GraphTensor]:
        """Serialize the points and add the empty bank state the first frame of a stream reads.

        Args:
            multi_task_batch_inputs: The preprocessed single-sample batch, holding the voxels.

        Returns:
            The inputs of every graph by name.
        """
        tensors = self.serialize_points(multi_task_batch_inputs)
        state = self.bbox_head.temporal_state_export_inputs(tensors["voxels"].device)
        tensors.update(zip(TEMPORAL_STATE_INPUT_NAMES, state, strict=True))
        return tensors

    def det3d_export_output_names(self) -> tuple[str, ...]:
        """Frame outputs of the detection graph, in order, a model with attached heads adds the
        outputs they read."""
        return SPARSE4D_EXPORT_OUTPUT_NAMES
