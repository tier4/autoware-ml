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

"""PTv3 segmentation with two detection heads: TransFusion and temporal Sparse4D.

One shared PTv3 encoder feeds the segmentation decoder head, the TransFusion BEV branch
(``bev_neck`` and ``bbox_head``, the parameter names of :class:`PTv3Det3DSeg3DModel`, so its
weights load as they are) and the Sparse4D branch (``det_fusion`` and ``sparse4d_head``), which
starts fresh. The Sparse4D head keeps one memory per batch lane, so the model streams scenes like
:class:`PTv3Det3DSeg3DSparse4DModel`.

The Sparse4D branch runs in float32 outside autocast: its losses and the instance bank were
written for float32 and it is small next to the encoder. The validation and test metrics score
one of the two detection heads, chosen by ``evaluated_detection_head``; the other one is scored by
testing the same weights again with the other choice.
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Mapping, Sequence
from enum import Enum, auto
from typing import Any, ClassVar

import torch
from jaxtyping import Float, Shaped

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.metrics.detection3d.eval_output import (
    StreamObservations,
    detection3d_eval_output,
)
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.models.detection3d.heads.sparse4d import Sparse4DHead
from autoware_ml.models.detection3d.ptv3 import PTv3Det3DFeaturePyramid, SparseStage
from autoware_ml.models.multi.detection3d_frames import (
    detection3d_frame_mask,
    detection3d_gt_batch,
    empty_unsupervised_predictions,
)
from autoware_ml.models.multi.ptv3_det3d_seg3d import PTv3Det3DSeg3DModel
from autoware_ml.models.segmentation3d.heads.ptv3 import (
    segmentation3d_eval_output,
    segmentation3d_point_loss,
    segmentation3d_predict_outputs,
)
from autoware_ml.utils.deploy import ExportSpec


class EvaluatedDetectionHead(Enum):
    """Detection head whose boxes the validation and test metrics score."""

    TRANSFUSION = auto()
    SPARSE4D = auto()


class TransFusionSparse4DModelOutputs(ModelOutputs):
    """Model outputs with the Sparse4D outputs next to the TransFusion ones.

    ``detection3d_head_outputs`` holds the TransFusion outputs, as in
    :class:`PTv3Det3DSeg3DModel`.

    Attributes:
        sparse4d_head_outputs: Raw outputs of the Sparse4D head.
    """

    sparse4d_head_outputs: Detection3DHeadOutputs

    def sparse4d(self) -> Sparse4DHeadOutputs:
        """Read the Sparse4D head outputs."""
        return self.sparse4d_head_outputs.sparse4d_head()


class PTv3Det3DSeg3DTransFusionSparse4DModel(PTv3Det3DSeg3DModel):
    """PTv3 segmentation with a TransFusion and a temporal Sparse4D detection head."""

    # The instance bank and the tracker of the Sparse4D head need lane-contiguous batches.
    requires_streaming: ClassVar[bool] = True
    skips_unsupervised_frames: ClassVar[bool] = True

    def __init__(
        self,
        det_fusion: PTv3Det3DFeaturePyramid,
        sparse4d_head: Sparse4DHead,
        sparse4d_loss_weight: float = 1.0,
        sparse4d_encoder_gradient_scale: float = 1.0,
        sparse4d_encoder_gradient_max_norm: float | None = None,
        evaluated_detection_head: EvaluatedDetectionHead | str = EvaluatedDetectionHead.SPARSE4D,
        **kwargs: Any,
    ) -> None:
        """Initialize the model.

        Args:
            det_fusion: Top-down fusion of the deepest encoder stage into the finer stages,
                whose sparse voxels the Sparse4D head samples.
            sparse4d_head: Temporal Sparse4D query head.
            sparse4d_loss_weight: Weight of the Sparse4D loss term.
            sparse4d_encoder_gradient_scale: Factor on the gradient the Sparse4D branch sends
                back from the fused stages, into the pyramid and the shared encoder. The head
                trains on its full gradient, and the pyramid's Adam updates do not change under a
                constant factor, so below 1 a fresh head on a pretrained encoder learns without
                its large early gradients dominating the encoder's update.
            sparse4d_encoder_gradient_max_norm: Largest norm of that gradient per fused stage
                and step, after the scale; a larger one is scaled down to it. Bounds the spikes
                of a fresh head, which vary by orders of magnitude between steps. None leaves
                it unbounded.
            evaluated_detection_head: Detection head the validation and test metrics score,
                an :class:`EvaluatedDetectionHead` or its name.
            **kwargs: Arguments of :class:`PTv3Det3DSeg3DModel`: the encoder, the segmentation
                head, the TransFusion branch (``bev_neck``, ``bbox_head``) and its loss weight
                ``detection3d_loss_weight``.

        Raises:
            ValueError: If the pyramid and the Sparse4D head disagree on the strides of the
                sampled levels.
        """
        super().__init__(**kwargs)
        stage_strides = list(itertools.accumulate(self.encoder.stride, operator.mul, initial=1))
        first = len(stage_strides) - det_fusion.num_stages
        pyramid_strides = stage_strides[first : first + det_fusion.num_levels]
        head_strides = [grid.feature_stride for grid in sparse4d_head.level_grids]
        if head_strides != pyramid_strides:
            raise ValueError(
                f"The pyramid returns the strides {pyramid_strides} but the Sparse4D head samples "
                f"{head_strides}."
            )
        if sparse4d_head.bev is not None and sparse4d_head.bev.stage_strides != pyramid_strides:
            raise ValueError(
                f"The pyramid returns the strides {pyramid_strides} but the BEV pyramid projects "
                f"stages of {sparse4d_head.bev.stage_strides}."
            )
        self.det_fusion = det_fusion
        self.sparse4d_head = sparse4d_head
        self.sparse4d_loss_weight = float(sparse4d_loss_weight)
        if sparse4d_encoder_gradient_scale < 0.0:
            raise ValueError(
                "sparse4d_encoder_gradient_scale must not be negative, got "
                f"{sparse4d_encoder_gradient_scale}."
            )
        self.sparse4d_encoder_gradient_scale = float(sparse4d_encoder_gradient_scale)
        if sparse4d_encoder_gradient_max_norm is not None and sparse4d_encoder_gradient_max_norm <= 0:
            raise ValueError(
                "sparse4d_encoder_gradient_max_norm must be positive or None, got "
                f"{sparse4d_encoder_gradient_max_norm}."
            )
        self.sparse4d_encoder_gradient_max_norm = sparse4d_encoder_gradient_max_norm
        self.evaluated_detection_head = (
            evaluated_detection_head
            if isinstance(evaluated_detection_head, EvaluatedDetectionHead)
            else EvaluatedDetectionHead[evaluated_detection_head.upper()]
        )

    def build_optimizer_groups(self) -> Mapping[str, Sequence[torch.nn.Parameter]]:
        """Group the parameters: the encoder, the seg head and the two detection branches."""
        groups = dict(super().build_optimizer_groups())
        groups["sparse4d_branch"] = [
            parameter
            for module in (self.det_fusion, self.sparse4d_head)
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        return groups

    def reset_streams(self) -> None:
        """Forget the temporal state of every lane, so the next frame of a lane starts a stream."""
        self.sparse4d_head.reset()

    def on_train_epoch_start(self) -> None:
        """Start new streams for the shuffled scenes of the epoch."""
        super().on_train_epoch_start()
        self.reset_streams()

    def on_validation_epoch_start(self) -> None:
        """Start new streams for the validation scenes, after the metrics are reset."""
        super().on_validation_epoch_start()
        self.reset_streams()

    def on_validation_epoch_end(self) -> None:
        """Leave validation with empty lanes, so training does not resume validation streams."""
        super().on_validation_epoch_end()
        self.reset_streams()

    def on_test_epoch_start(self) -> None:
        """Start new streams for the test scenes, after the metrics are reset."""
        super().on_test_epoch_start()
        self.reset_streams()

    def on_predict_epoch_start(self) -> None:
        """Start new streams for the predict scenes."""
        super().on_predict_epoch_start()
        self.reset_streams()

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> TransFusionSparse4DModelOutputs:
        """Run one shared encoder pass and branch into the three heads.

        Args:
            multi_task_batch_inputs: Model inputs with the voxels, the frame metadata and the
                detection ground truth.

        Returns:
            The TransFusion, Sparse4D and segmentation outputs.

        Raises:
            ValueError: If the batch carries no frame metadata.
        """
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if frame_meta is None:
            raise ValueError("The Sparse4D head needs the frame metadata of every sample.")
        point = self.encode_batch(multi_task_batch_inputs)
        # Both detection branches read the encoder chain before the segmentation decoder,
        # SerializedUnpooling pops the chain and overwrites parent features in place.
        bev_features = self.bev_neck(point)
        det3d_stages = [
            stage._replace(
                feat=_scale_gradient(
                    stage.feat,
                    self.sparse4d_encoder_gradient_scale,
                    self.sparse4d_encoder_gradient_max_norm,
                )
            )
            for stage in self.det_fusion(point)
        ]
        seg3d_logits = self.seg3d_head(point)
        transfusion_outputs = self.bbox_head(bev_features)
        with torch.autocast(device_type=seg3d_logits.device.type, enabled=False):
            sparse4d_outputs = self.sparse4d_head(
                [_float_stage(stage) for stage in det3d_stages],
                timestamps_seconds=frame_meta.timestamps,
                lidar2global=frame_meta.ego2globals,
                scene_tokens=frame_meta.scene_tokens,
                gt_detections=multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch,
            )
        return TransFusionSparse4DModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None, transfusion_head_outputs=transfusion_outputs
            ),
            segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=seg3d_logits),
            sparse4d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None,
                transfusion_head_outputs=None,
                sparse4d_head_outputs=sparse4d_outputs,
            ),
        )

    def compute_metrics(
        self,
        batch_inputs: ModelBatchInputs,
        outputs: TransFusionSparse4DModelOutputs,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the segmentation, TransFusion and Sparse4D losses.

        Frames without ground-truth boxes and samples padding a streaming lane take no part in
        either detection loss; padding samples take no part in the segmentation loss either.
        """
        seg3d_metrics = segmentation3d_point_loss(
            self.seg3d_head, outputs.segmentation3d().logits, batch_inputs
        )
        gt_detections = detection3d_gt_batch(batch_inputs)
        supervised = batch_inputs.multi_task_gt_batch.supervised_mask().to(
            gt_detections.gt_bboxes_3d.device
        )
        det3d_mask = detection3d_frame_mask(gt_detections) & supervised
        transfusion_metrics = self._transfusion_loss(outputs, gt_detections, det3d_mask)
        sparse4d_metrics = self._sparse4d_loss(outputs, gt_detections, det3d_mask)

        seg3d_loss = seg3d_metrics["loss"]
        weighted_seg3d_loss = self.segmentation3d_loss_weight * seg3d_loss
        weighted_det3d_loss = self.detection3d_loss_weight * transfusion_metrics["loss"]
        weighted_sparse4d_loss = self.sparse4d_loss_weight * sparse4d_metrics["loss"]
        metrics: dict[str, Float[torch.Tensor, ""]] = {
            "seg3d_loss_ce": seg3d_metrics["loss_ce"],
            "seg3d_loss_lovasz": seg3d_metrics["loss_lovasz"],
            "seg3d_loss": seg3d_loss,
            "weighted_seg3d_loss": weighted_seg3d_loss,
            "weighted_det3d_loss": weighted_det3d_loss,
            "weighted_sparse4d_loss": weighted_sparse4d_loss,
            "loss": weighted_seg3d_loss + weighted_det3d_loss + weighted_sparse4d_loss,
        }
        metrics.update({f"det3d_{name}": value for name, value in transfusion_metrics.items()})
        metrics.update({f"sparse4d_{name}": value for name, value in sparse4d_metrics.items()})
        if self.training:
            self.log_dict(
                {
                    f"train_step/{name}": value.detach()
                    for name, value in metrics.items()
                    if "_layer_" not in name
                },
                on_step=True,
                on_epoch=False,
                batch_size=self.get_log_batch_size(batch_inputs),
            )
        return metrics

    def _transfusion_loss(
        self,
        outputs: TransFusionSparse4DModelOutputs,
        gt_detections: Any,
        det3d_mask: torch.Tensor,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """TransFusion loss over the supervised frames with boxes, zero with gradients otherwise."""
        det3d_outputs = outputs.detection3d().transfusion_head()
        if bool(det3d_mask.any()):
            traffic_cone_status = gt_detections.gt_traffic_cone_barrier_bbox_status
            return self.bbox_head.loss(
                outputs=Detection3DHeadOutputs(
                    center_head_outputs=None,
                    transfusion_head_outputs=det3d_outputs.select_samples(det3d_mask),
                ),
                gt_bboxes_3d=gt_detections.gt_bboxes_3d[det3d_mask],
                gt_labels_3d=gt_detections.gt_labels_3d[det3d_mask],
                gt_valid_bboxes=gt_detections.gt_valid_bboxes[det3d_mask],
                gt_annotated_class_masks=(
                    self.partial_annotations.build_annotated_class_masks(
                        traffic_cone_status[det3d_mask] if traffic_cone_status is not None else None
                    )
                    if self.partial_annotations is not None
                    else None
                ),
            )
        # Keep the branch in the autograd graph with zero gradients, DDP reducers must see
        # every parameter
        branches = det3d_outputs.separate_head_outputs
        graph_tensors = [
            det3d_outputs.dense_heatmap,
            branches.heatmap,
            branches.center,
            branches.height,
            branches.dim,
            branches.rot,
        ]
        if branches.vel is not None:
            graph_tensors.append(branches.vel)
        return {"loss": sum(tensor.float().sum() for tensor in graph_tensors) * 0.0}

    def _sparse4d_loss(
        self,
        outputs: TransFusionSparse4DModelOutputs,
        gt_detections: Any,
        det3d_mask: torch.Tensor,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Sparse4D loss, assigning targets and following the tracks of the supervised frames.

        A batch without a supervised frame runs the same losses over no frame, so every step
        reports the same terms, as the epoch sync of the logged values across ranks needs.
        """
        sparse4d_outputs = outputs.sparse4d()
        flags = det3d_mask.tolist()
        lanes = det3d_mask.nonzero().flatten().tolist()
        supervised_outputs = sparse4d_outputs.select_samples(det3d_mask)
        targets = self.sparse4d_head.assign(
            supervised_outputs,
            _flagged(gt_detections.valid_bboxes_3d(), flags),
            _flagged(gt_detections.valid_labels_3d(), flags),
            _flagged(gt_detections.valid_bboxes_instance_ids(), flags),
            lanes,
        )
        self.sparse4d_head.follow_assignment(supervised_outputs, targets, lanes)
        annotated_class_masks = None
        if self.partial_annotations is not None:
            status = gt_detections.gt_traffic_cone_barrier_bbox_status
            annotated_class_masks = self.partial_annotations.build_annotated_class_masks(
                None if status is None else status[det3d_mask]
            )
        return self.sparse4d_head.loss_from_targets(
            supervised_outputs, targets, lanes, annotated_class_masks
        )

    def build_eval_output(
        self, batch: ModelBatchInputs, outputs: TransFusionSparse4DModelOutputs
    ) -> EvalOutput:
        """Produce the eval data of the segmentation and of the evaluated detection head.

        Frames without detection supervision contribute empty predictions. For the Sparse4D
        head the frames carry which boxes were observed in the stream so far and the stream of
        every frame, which the tracking metrics read.
        """
        det3d_mask = detection3d_frame_mask(detection3d_gt_batch(batch))
        segmentation = segmentation3d_eval_output(outputs.segmentation3d().logits, batch)
        if self.evaluated_detection_head is EvaluatedDetectionHead.TRANSFUSION:
            predictions = empty_unsupervised_predictions(
                self.bbox_head.decode_outputs(outputs=outputs.detection3d()).detection3d_predictions,
                det3d_mask,
            )
            detection = detection3d_eval_output(
                ModelPredictions(detection3d_predictions=predictions), batch
            )
        else:
            predictions = empty_unsupervised_predictions(
                self.sparse4d_head.decode_outputs(
                    outputs.sparse4d_head_outputs
                ).detection3d_predictions,
                det3d_mask,
            )
            tracker = self.sparse4d_head.tracker
            detection = detection3d_eval_output(
                ModelPredictions(detection3d_predictions=predictions),
                batch,
                StreamObservations(
                    gt_observed=tracker.observed_masks(), stream_ids=tracker.stream_ids.tolist()
                ),
            )
        return EvalOutput(detection3d=detection, segmentation3d=segmentation)

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: TransFusionSparse4DModelOutputs
    ) -> ModelPredictions:
        """Decode the boxes of the evaluated detection head and the point labels.

        Args:
            multi_task_batch_inputs: Model inputs holding the grid samples the logits were
                predicted for.
            outputs: Raw outputs returned by :meth:`forward`.

        Returns:
            The decoded boxes of every sample and the label of every original point.
        """
        if self.evaluated_detection_head is EvaluatedDetectionHead.TRANSFUSION:
            detection = self.bbox_head.decode_outputs(outputs=outputs.detection3d())
        else:
            detection = self.sparse4d_head.decode_outputs(outputs.sparse4d_head_outputs)
        return ModelPredictions(
            detection3d_predictions=detection.detection3d_predictions,
            segmentation3d_predictions=segmentation3d_predict_outputs(
                outputs.segmentation3d().logits, multi_task_batch_inputs
            ),
        )

    def build_export_spec(self, batch_inputs: ModelBatchInputs) -> ExportSpec:
        """Refuse the export: this offline teacher model is not deployed."""
        raise NotImplementedError(f"{type(self).__name__} has no ONNX export.")

    def build_export_specs(self, batch_inputs: ModelBatchInputs) -> dict[str, ExportSpec]:
        """Refuse the export: this offline teacher model is not deployed."""
        raise NotImplementedError(f"{type(self).__name__} has no ONNX export.")


class _GradientScale(torch.autograd.Function):
    """Identity in the forward pass; in the backward pass the gradient times a factor, its norm
    bounded."""

    @staticmethod
    def forward(
        ctx: Any, tensor: torch.Tensor, scale: float, max_norm: float | None
    ) -> torch.Tensor:
        ctx.scale = scale
        ctx.max_norm = max_norm
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        grad = grad * ctx.scale
        if ctx.max_norm is not None:
            norm = grad.float().norm()
            grad = grad * torch.clamp(ctx.max_norm / (norm + 1e-12), max=1.0).to(grad.dtype)
        return grad, None, None


def _scale_gradient(tensor: torch.Tensor, scale: float, max_norm: float | None) -> torch.Tensor:
    """Scale and bound the gradient flowing back through ``tensor``; the identity by default."""
    if scale == 1.0 and max_norm is None:
        return tensor
    return _GradientScale.apply(tensor, scale, max_norm)


def _float_stage(stage: SparseStage) -> SparseStage:
    """Return the stage with float32 features, for the head running outside autocast."""
    return stage._replace(feat=stage.feat.float())


def _flagged(
    values: Sequence[Shaped[torch.Tensor, "..."]], flags: Sequence[bool]
) -> list[Shaped[torch.Tensor, "..."]]:
    """Select the entries of the flagged samples from a per-sample list."""
    return [value for value, flagged in zip(values, flags, strict=True) if flagged]
