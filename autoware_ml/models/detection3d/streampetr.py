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

"""Native StreamPETR-style camera 3D detector.

This module contains the high-level StreamPETR detector wrapper and export ABI.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, NamedTuple

from jaxtyping import Bool, Float32, Float64, Int32, Int64
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    StreamPETRHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.deployment.graphs import DeploymentGraph, ExportModule, GraphExecutor
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.detection3d.eval_output import detection3d_eval_output
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.models.common.multiview_image_encoder import MultiviewImageEncoder
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.heads.streampetr import MemoryBank, StreamPETRHead
from autoware_ml.models.detection3d.task_modules.partial_annotations import PartialAnnotations
from autoware_ml.models.detection3d.task_modules.streaming import (
    compose_poses,
    memory_refresh,
    transform_reference_points,
)
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.geometry import Box3DFieldIndex


def _homogeneous_intrinsics(camera_intrinsics: torch.Tensor) -> torch.Tensor:
    """Pad ``(..., 3, 3)`` intrinsics to the ``(..., 4, 4)`` layout the runtime binds."""
    homogeneous = torch.eye(4, dtype=camera_intrinsics.dtype, device=camera_intrinsics.device)
    homogeneous = homogeneous.expand(*camera_intrinsics.shape[:-2], 4, 4).clone()
    homogeneous[..., :3, :3] = camera_intrinsics
    return homogeneous


def _ground_truth(
    gt_detections: Detection3DGTBatch,
    padding_mask: Bool[torch.Tensor, " batch_size"],
) -> tuple[
    Float32[torch.Tensor, "batch_size max_num_boxes 9"],
    Int64[torch.Tensor, "batch_size max_num_boxes"],
    Int32[torch.Tensor, " batch_size"],
]:
    """Bring the collated boxes and labels into the head's box layout.

    The head regresses ``[cx, cy, cz, l, w, h, yaw, vx, vy]``; the vertical
    velocity of the collated boxes is not a target. A padding sample of a streaming
    batch (``ModelGTBatch.padding_mask``) repeats a frame only to keep the ranks in step,
    so it gets no box: none of its boxes seeds a denoising query or becomes a target.

    Args:
        gt_detections: Collated 3D ground truth of the batch.
        padding_mask: True for the padding samples of the batch.

    Returns:
        The padded boxes and labels, cut to the largest box count of the batch, and the
        number of boxes of every sample.
    """
    gt_valid_bboxes = gt_detections.gt_valid_bboxes.masked_fill(padding_mask, 0)
    max_num_boxes = int(gt_valid_bboxes.max())
    return (
        gt_detections.gt_bboxes_3d[:, :max_num_boxes, : Box3DFieldIndex.VELOCITY_Z],
        gt_detections.gt_labels_3d[:, :max_num_boxes].long(),
        gt_valid_bboxes,
    )


class DeployedFrame(NamedTuple):
    """The frame the deployed inference continues from, as the runtime node keeps it.

    Attributes:
        scene_token: Scene of the frame.
        timestamp: Sample time of the frame in seconds.
        ego_pose: Vehicle-to-map pose of the frame.
        bank: The first ``memory_len`` entries the head graph emitted, in the vehicle frame of
            the frame, aged to it.
    """

    scene_token: str
    timestamp: Float64[torch.Tensor, "1"]
    ego_pose: Float64[torch.Tensor, "1 4 4"]
    bank: MemoryBank


class StreamPETRImageEncoderExportModule(ExportModule):
    """The ``extract_img_feat`` graph: the multiview images in, their feature maps out."""

    def __init__(self, image_feature_extractor: MultiviewImageEncoder) -> None:
        """Initialize the image encoder export module.

        Args:
            image_feature_extractor: The model's image backbone and neck.
        """
        super().__init__()
        self.image_feature_extractor = image_feature_extractor

    def forward(
        self, img: Float32[torch.Tensor, "1 num_cams 3 height width"]
    ) -> Float32[torch.Tensor, "1 num_cams channels feature_height feature_width"]:
        """Encode the normalized images of one frame.

        Args:
            img: The images of every camera.

        Returns:
            The feature map of every camera.
        """
        return self.image_feature_extractor(img)

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``extract_img_feat`` graph.

        Returns:
            The graph from the images to the image features.
        """
        return DeploymentGraph(
            "extract_img_feat", module=self, input_names=("img",), output_names=("img_feats",)
        )


class StreamPETRPositionEmbeddingExportModule(ExportModule):
    """The ``position_embedding`` graph: the geometry-dependent position embedding.

    The module consumes only calibration inputs so the runtime can compute the
    embedding once and cache it for the stream lifetime. No input tells how many tokens the
    image encoder makes of an image, so the exported graph holds the token grid of the
    deployed feature map size as constants.
    """

    def __init__(self, head: StreamPETRHead, feature_size: tuple[int, int]) -> None:
        """Initialize the position embedding export module.

        Args:
            head: The model's StreamPETR head.
            feature_size: Height and width of the image feature map the graph embeds.
        """
        super().__init__()
        self.head = head
        self.feature_size = feature_size

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``position_embedding`` graph.

        Returns:
            The graph from the calibration to the position embedding and the camera cone.
        """
        return DeploymentGraph(
            "position_embedding",
            module=self,
            input_names=("img_metas_pad", "intrinsics", "img2lidar"),
            output_names=("pos_embed", "cone"),
        )

    def forward(
        self,
        img_metas_pad: Float32[torch.Tensor, "3"],
        intrinsics: Float32[torch.Tensor, "1 num_cams 4 4"],
        img2lidar: Float32[torch.Tensor, "1 num_cams 4 4"],
    ) -> tuple[
        Float32[torch.Tensor, "1 num_tokens hidden_dim"], Float32[torch.Tensor, "1 num_tokens 8"]
    ]:
        """Build ``pos_embed`` and ``cone`` from static calibration.

        Args:
            img_metas_pad: ``[image_height, image_width, channels]`` (reference ABI); the sizes
                stay tensors so they remain graph inputs.
            intrinsics: Intrinsics of the resized images of every camera, padded to 4 x 4.
            img2lidar: Inverse of the augmented lidar-to-image projection of every camera.

        Returns:
            The geometric position embedding and the camera cone of every token.
        """
        shape_source = intrinsics.new_zeros((1, int(intrinsics.shape[1]), 1, *self.feature_size))
        return self.head.position_embedding(
            shape_source,
            intrinsics,
            image_height=img_metas_pad[0],
            image_width=img_metas_pad[1],
            img2lidar=img2lidar,
        )


class StreamPETRHeadMemoryExportModule(ExportModule):
    """The ``pts_head_memory`` graph: the memory-recurrent detection head.

    The graph carries the five temporal memory tensors in and out; the runtime feeds the first
    ``memory_len`` entries of the previous frame's post-memory back as pre-memory and keeps the
    timestamps outside the graph. ``all_cls_scores`` and ``all_bbox_preds`` hold the last
    decoder layer only, the one :meth:`StreamPETRHead.predict` decodes: ``(1, num_classes, Q)``
    and ``(1, 10, Q)`` for ``Q = num_queries + num_propagated``, so the runtime's
    ``num_proposals`` must be ``Q`` (900 for the reference recipe).

    A stream starts with an all-zero bank, so the runtime clears the five tensors when it
    allocates them and on every reset; the reset of the entries multiplies them by zero, which
    keeps a leftover NaN. The graph treats a lane whose bank poses are all zero as a new stream
    and seeds it as the head does for ``prev_exists = 0``; moving the zero bank by the inverse
    pose would otherwise put every entry at the map origin.

    The graph moves the bank by ``data_ego_pose_inv`` and stores it by ``data_ego_pose``. Bound to
    map-frame poses, it cancels translations as large as the distance from the pose origin, which
    FP16 cannot (meters off a few kilometers out). The runtime should therefore bind the identity
    and the motion since the previous frame, ``inv(pose) @ previous_pose`` in float64 (the
    identity on a stream's first frame): the bank then stays in the previous vehicle frame, every
    number within the perception range, and the result is the same.

    The module decodes with the bank of its inputs and writes nothing to the head, so it can run
    on a head whose ``forward()`` stream continues afterwards.
    """

    def __init__(self, head: StreamPETRHead) -> None:
        """Initialize the head memory export module.

        Args:
            head: The model's StreamPETR head; the step never writes its memory bank.
        """
        super().__init__()
        self.head = head

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``pts_head_memory`` graph.

        Returns:
            The graph from the image features, the embeddings, the ego motion and the memory
            bank to the predictions of the last decoder layer and the next bank.
        """
        return DeploymentGraph(
            "pts_head_memory",
            module=self,
            input_names=(
                "x",
                "pos_embed",
                "cone",
                "data_ego_pose",
                "data_ego_pose_inv",
                *(f"pre_memory_{name}" for name in MemoryBank._fields),
            ),
            output_names=(
                "all_cls_scores",
                "all_bbox_preds",
                *(f"post_memory_{name}" for name in MemoryBank._fields),
            ),
        )

    def forward(
        self,
        x: Float32[torch.Tensor, "1 num_cams channels feature_height feature_width"],
        pos_embed: Float32[torch.Tensor, "1 num_tokens hidden_dim"],
        cone: Float32[torch.Tensor, "1 num_tokens 8"],
        data_ego_pose: Float32[torch.Tensor, "1 4 4"],
        data_ego_pose_inv: Float32[torch.Tensor, "1 4 4"],
        pre_memory_embedding: Float32[torch.Tensor, "1 memory_len hidden_dim"],
        pre_memory_reference_point: Float32[torch.Tensor, "1 memory_len 3"],
        pre_memory_timestamp: Float32[torch.Tensor, "1 memory_len 1"],
        pre_memory_egopose: Float32[torch.Tensor, "1 memory_len 4 4"],
        pre_memory_velo: Float32[torch.Tensor, "1 memory_len 2"],
    ) -> tuple[Float32[torch.Tensor, " 1 *dims"], ...]:
        """Run one recurrent detection step over precomputed image tokens.

        The bank comes in aligned to the previous frame and dated by the runtime, so the
        pre-update reduces to moving it into the current lidar frame; the post-update
        emits the untruncated bank for the runtime to truncate and date.

        Args:
            x: The feature map of every camera, from ``extract_img_feat``.
            pos_embed: Position embedding of every token, from ``position_embedding``.
            cone: Camera cone of every token, from ``position_embedding``.
            data_ego_pose: Pose the emitted bank is stored by.
            data_ego_pose_inv: Pose the given bank is moved by into the frame.
            pre_memory_embedding: Query embedding of every bank entry.
            pre_memory_reference_point: Metric center of every bank entry.
            pre_memory_timestamp: Age of every bank entry in seconds.
            pre_memory_egopose: Pose of the frame every bank entry was detected in.
            pre_memory_velo: Planar velocity of every bank entry.

        Returns:
            ``all_cls_scores`` and ``all_bbox_preds`` of the last decoder layer, one column per
            query, then the five tensors of the next bank, ``topk_proposals + memory_len``
            entries each.
        """
        head = self.head
        # A lane with an all-zero bank starts a stream (see the class docstring): its moved
        # bank is cleared again, so the entries sit at the lidar origin rather than at the
        # map origin, and then seeded as the head seeds a fresh bank.
        prev_exists = (pre_memory_egopose.flatten(1).abs().amax(dim=1) > 0).float()
        reference_point, egopose = head.reset_state(
            prev_exists,
            memory_refresh(
                transform_reference_points(pre_memory_reference_point, data_ego_pose_inv),
                prev_exists,
            ),
            memory_refresh(
                compose_poses(data_ego_pose_inv.unsqueeze(1), pre_memory_egopose), prev_exists
            ),
        )
        bank = MemoryBank(
            memory_refresh(pre_memory_embedding, prev_exists),
            reference_point,
            memory_refresh(pre_memory_timestamp, prev_exists),
            egopose,
            memory_refresh(pre_memory_velo, prev_exists),
        )

        memory, pos_embed = head.embed_tokens(x, pos_embed, cone)
        reference_points, _, _ = head.prepare_for_dn(x.shape[0], None, None, None)
        all_cls_scores, all_bbox_preds, decoder_outputs = head.decode(
            memory, pos_embed, reference_points, None, bank, sanitize=False
        )
        post_memory = head.push_memory(
            bank, data_ego_pose, all_cls_scores, all_bbox_preds, decoder_outputs
        )
        # Only the last decoder layer leaves the graph (see the class docstring).
        return (
            all_cls_scores[-1:].flatten(0, 2).unsqueeze(0).transpose(2, 1),
            all_bbox_preds[-1:].flatten(0, 2).unsqueeze(0).transpose(2, 1),
            *post_memory,
        )


class StreamPETRDetection3DModel(ModuleBaseModel):
    """Compose a camera-based query detector for 3D object detection.

    The model wraps the image backbone, image neck, and StreamPETR head inside
    the shared Autoware-ML training and deployment interface.
    """

    # The memory bank needs lane-contiguous batches.
    requires_streaming: ClassVar[bool] = True

    def __init__(
        self,
        data_preprocessor: DataPreprocessor,
        img_backbone: nn.Module,
        img_neck: nn.Module,
        bbox_head: StreamPETRHead,
        log_dict_configs: LogDictConfigs,
        image_size: Sequence[int],
        auxiliary_2d_head: FocalHead2D | None = None,
        optimizer: Callable[..., Optimizer] | None = None,
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        optimizer_group_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        metric_suites: Sequence[MetricSuite] | None = None,
        metrics: Sequence[MetricSuite] | None = None,
        partial_annotations: PartialAnnotations | None = None,
    ) -> None:
        """Initialize StreamPETR.

        Args:
            data_preprocessor: Preprocessor for the model inputs.
            img_backbone: Multiview image backbone.
            img_neck: Image neck producing the tokens the head attends to.
            bbox_head: StreamPETR query head.
            log_dict_configs: Logging configuration for training and validation.
            image_size: Height and width of the camera images the exported graphs take. The
                position embedding graph holds the token grid of their feature map as
                constants.
            auxiliary_2d_head: Optional auxiliary 2D head that supervises the image features
                in training; inference and the exported graphs never
                run it. Its classes are those of ``bbox_head``, in the same order.
            optimizer: Optimizer factory.
            scheduler: Scheduler factory.
            optimizer_group_overrides: Optimizer overrides keyed by the groups of
                :meth:`build_optimizer_groups`.
            scheduler_config: Lightning scheduler metadata such as ``interval``.
            metric_suites: Detection metric suites accumulated during validation and test.
            metrics: Deprecated name of ``metric_suites``.
            partial_annotations: Maps the dataset's per-sample annotation flag to the classes
                the heads must not supervise in that sample. None supervises every class.

        Raises:
            ValueError: If ``partial_annotations`` or ``auxiliary_2d_head`` does not list the
                classes of ``bbox_head`` in its order.
        """
        super().__init__(
            data_preprocessor=data_preprocessor,
            log_dict_configs=log_dict_configs,
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_group_overrides=optimizer_group_overrides,
            scheduler_config=scheduler_config,
            metric_suites=metric_suites,
            metrics=metrics,
        )
        # The attribute keeps the checkpoint keys and the AWML converter prefixes,
        # image_feature_extractor.img_backbone.* and image_feature_extractor.img_neck.*.
        self.image_feature_extractor = MultiviewImageEncoder(
            img_backbone=img_backbone, img_neck=img_neck
        )
        self.bbox_head = bbox_head
        # The masks index the logits by position, so another order would leave the wrong
        # classes unsupervised.
        if (
            partial_annotations is not None
            and partial_annotations.class_names != bbox_head.class_names
        ):
            raise ValueError(
                "partial_annotations.class_names must equal bbox_head.class_names in the same "
                f"order, got {partial_annotations.class_names} and {bbox_head.class_names}."
            )
        # The 2D labels are the labels of the projected 3D boxes, and the 2D head reads the
        # same masks, so its logits must follow the classes of the 3D head.
        if auxiliary_2d_head is not None and auxiliary_2d_head.class_names != bbox_head.class_names:
            raise ValueError(
                "auxiliary_2d_head.class_names must equal bbox_head.class_names in the same order, "
                f"got {auxiliary_2d_head.class_names} and {bbox_head.class_names}."
            )
        self.auxiliary_2d_head = auxiliary_2d_head
        self.partial_annotations = partial_annotations
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.feature_size = self.image_feature_extractor.feature_size(self.image_size)
        # The frame the deployed inference continues from, None before the first.
        self._deployed_frame: DeployedFrame | None = None

    def _start_streams(self) -> None:
        """Reset the temporal memory: the lanes of a new phase or epoch start new streams.

        Lightning restores the training mode after validation by setting ``training``
        on every module rather than calling ``train()``, so the phase hooks are the
        place to reset, not a ``train()`` override. After a validation inside a training
        epoch, the training lanes find another scene in the memory and so start new
        streams as well.
        """
        self.bbox_head.reset_memory()

    def on_train_epoch_start(self) -> None:
        """Start new streams for the shuffled scenes of the epoch."""
        super().on_train_epoch_start()
        self._start_streams()

    def on_validation_epoch_start(self) -> None:
        """Start new streams for the validation scenes, after the metrics are reset."""
        super().on_validation_epoch_start()
        self._start_streams()

    def on_test_epoch_start(self) -> None:
        """Start new streams for the test scenes, after the metrics are reset."""
        super().on_test_epoch_start()
        self._start_streams()

    def on_predict_epoch_start(self) -> None:
        """Start new streams for the predict scenes."""
        super().on_predict_epoch_start()
        self._start_streams()

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run the camera backbone and StreamPETR head on the images of the batch.

        The scene and the time of every frame decide per batch lane whether the head's
        memory carries over from the previous frame, see
        :class:`~autoware_ml.models.detection3d.task_modules.streaming.StreamContinuity`.
        In training the ground truth boxes of the batch seed the denoising queries.

        Args:
            multi_task_batch_inputs: Model inputs holding the images, their calibration and
                the frame metadata of every lane.

        Returns:
            The StreamPETR head outputs, with the auxiliary 2D outputs in training.

        Raises:
            ValueError: If the model inputs miss the images or the frame metadata.
        """
        image_data = multi_task_batch_inputs.image_data
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if image_data is None or frame_meta is None:
            raise ValueError("StreamPETR needs the images and the frame metadata of the batch.")
        gt_boxes = gt_labels = gt_valid_bboxes = None
        gt_detections = multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch
        if gt_detections is not None:
            gt_boxes, gt_labels, gt_valid_bboxes = _ground_truth(
                gt_detections, multi_task_batch_inputs.multi_task_gt_batch.padding_mask
            )

        img = image_data.images
        img_features = self.image_feature_extractor(img)
        head_outputs: StreamPETRHeadOutputs = self.bbox_head(
            img_features=img_features,
            image_height=int(img.shape[-2]),
            image_width=int(img.shape[-1]),
            # The batch carries the raw intrinsics and the image augmentation apart; the head
            # and the deployed graph both see the intrinsics of the augmented images.
            camera_intrinsics=image_data.augmented_camera_intrinsics(),
            lidar2img=image_data.lidar2images,
            timestamp=frame_meta.timestamps,
            prev_exists=self.bbox_head.stream_continuity(
                frame_meta.scene_tokens, frame_meta.timestamps
            ).prev_exists,
            ego_pose=frame_meta.ego2globals,
            # Inverted in float64 so that the inversion adds no rounding to the map-frame pose;
            # the head composes the poses elementwise (see compose_poses).
            ego_pose_inv=torch.linalg.inv(frame_meta.ego2globals.double()).float(),
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            gt_valid_bboxes=gt_valid_bboxes,
        )
        if self.auxiliary_2d_head is not None and self.training:
            head_outputs = StreamPETRHeadOutputs(
                all_cls_scores=head_outputs.all_cls_scores,
                all_bbox_preds=head_outputs.all_bbox_preds,
                denoising=head_outputs.denoising,
                auxiliary_2d=self.auxiliary_2d_head(
                    img_features, image_height=int(img.shape[-2]), image_width=int(img.shape[-1])
                ),
            )
        return ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(streampetr_head_outputs=head_outputs)
        )

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: ModelOutputs
    ) -> dict[str, torch.Tensor]:
        """Compute the head's detection and denoising losses plus the auxiliary 2D losses.

        With ``partial_annotations`` the annotation flag of every frame becomes the mask of
        the classes both heads supervise in that frame.

        The padding samples of a streaming batch take no part in them: they carry no 3D box,
        both heads count them as annotated with no class, so their queries and tokens get no
        classification weight, and the 2D head also leaves out their 2D boxes and the
        heatmap of their images.

        Args:
            multi_task_batch_inputs: Model inputs holding the 3D ground truth, the padding
                mask, and in training with an auxiliary 2D head the per-camera 2D boxes.
            multi_task_outputs: StreamPETR head outputs.

        Returns:
            Loss dictionary of the detection head, extended by the ``loss_*2d`` terms.

        Raises:
            ValueError: If the batch carries no detection ground truth, no annotation flag
                while ``partial_annotations`` is configured, or the auxiliary 2D head trains
                without 2D boxes.
        """
        gt_batch = multi_task_batch_inputs.multi_task_gt_batch
        gt_detections = gt_batch.detection3d_gt_batch
        if gt_detections is None:
            raise ValueError("StreamPETR losses need the 3D detection ground truth of the batch.")
        gt_boxes, gt_labels, gt_valid_bboxes = _ground_truth(gt_detections, gt_batch.padding_mask)
        gt_annotated_class_masks = (
            self.partial_annotations.build_annotated_class_masks(
                gt_detections.gt_traffic_cone_barrier_bbox_status
            )
            if self.partial_annotations is not None
            else None
        )
        head_outputs = multi_task_outputs.detection3d().streampetr_head()
        losses = self.bbox_head.loss(
            head_outputs,
            gt_boxes,
            gt_labels,
            gt_valid_bboxes,
            gt_annotated_class_masks=gt_annotated_class_masks,
            padding_mask=gt_batch.padding_mask,
        )
        if self.auxiliary_2d_head is not None and self.training:
            detection2d = gt_batch.detection2d_gt_batch
            if detection2d is None or head_outputs.auxiliary_2d is None:
                raise ValueError(
                    "The auxiliary 2D head trains on the 2D boxes of the batch; add "
                    "LoadAnnotations2DFromBoxes3D to the training transforms."
                )
            auxiliary_losses = self.auxiliary_2d_head.loss(
                head_outputs.auxiliary_2d,
                detection2d,
                gt_annotated_class_masks=gt_annotated_class_masks,
                padding_mask=gt_batch.padding_mask,
            )
            losses.update(auxiliary_losses)
            losses["loss"] = losses["loss"] + sum(auxiliary_losses.values())
        return losses

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode the last decoder layer into per-sample detections.

        Every sample keeps its prediction, padding samples included, so the predictions stay
        aligned with Lightning's batch indices; a prediction writer drops the padding samples by
        the mask it gets with the batch.

        Args:
            multi_task_batch_inputs: Model inputs of the batch.
            outputs: StreamPETR head outputs.

        Returns:
            Decoded prediction results, one per sample.
        """
        del multi_task_batch_inputs
        return ModelPredictions(
            detection3d_predictions=self.bbox_head.predict(outputs.detection3d().streampetr_head())
        )

    def build_eval_output(self, batch: ModelBatchInputs, outputs: ModelOutputs) -> EvalOutput:
        """Decode detections and pair them with ground truth for metrics."""
        return EvalOutput(
            detection3d=detection3d_eval_output(
                predictions=self.decode_outputs(batch, outputs), batch_inputs=batch
            )
        )

    def build_optimizer_groups(self) -> dict[str, list[nn.Parameter]]:
        """Split parameters into the image backbone and the remaining modules."""
        backbone_params = [
            p for p in self.image_feature_extractor.img_backbone.parameters() if p.requires_grad
        ]
        backbone_ids = {id(p) for p in backbone_params}
        default_params = [
            p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids
        ]
        return {"default": default_params, "img_backbone": backbone_params}

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare the three graphs the runtime node binds, named like its artifacts.

        The node runs one frame at a time, so every graph has batch size 1 and no dynamic axis.

        Returns:
            The image encoder, position embedding and head memory graphs, in run order.
        """
        return (
            StreamPETRImageEncoderExportModule(
                self.image_feature_extractor
            ).build_deployment_graph(),
            StreamPETRPositionEmbeddingExportModule(
                self.bbox_head, self.feature_size
            ).build_deployment_graph(),
            StreamPETRHeadMemoryExportModule(self.bbox_head).build_deployment_graph(),
        )

    def deployment_forward(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, Float32[torch.Tensor, "1 channels num_queries"]]:
        """Run one frame through the three graphs, continuing the frame of the run before it.

        The bank of the kept frame is in the vehicle frame of that frame: this frame gets it
        aged by the time between the frames, with the identity as the pose and the motion
        since the kept frame, computed in float64, as its inverse. A frame that does not
        continue the kept one, as the head's stream continuity decides, gets an all-zero bank,
        which the head graph seeds. The model keeps this frame only when the run returns, so a
        run that fails in any graph is a dropped frame.

        Args:
            multi_task_batch_inputs: One frame: the images, their calibration and the frame
                metadata.
            executors: The executors of this run, one per declared graph, by graph name.
            device: Device the graphs run on; the frame is kept there.

        Returns:
            ``all_cls_scores`` and ``all_bbox_preds`` of the last decoder layer, one column
            per query.

        Raises:
            ValueError: If the batch misses the images or the frame metadata, holds another
                number of frames than one or images of another size than ``image_size``, or
                the image encoder graph returns another feature map than ``feature_size``.
        """
        image_data = multi_task_batch_inputs.image_data
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if image_data is None or frame_meta is None:
            raise ValueError(
                "The deployed StreamPETR needs the images and the frame metadata of the batch."
            )
        if multi_task_batch_inputs.batch_size() != 1:
            raise ValueError(
                "StreamPETR's deployed graphs take one frame, but the batch holds "
                f"{multi_task_batch_inputs.batch_size()}. Deploy with batch_size=1."
            )
        img = image_data.images
        # The position embedding graph holds the token grid of image_size as constants.
        if tuple(img.shape[-2:]) != self.image_size:
            raise ValueError(
                f"The batch holds {tuple(img.shape[-2:])} images; the graphs are exported for "
                f"{self.image_size} images."
            )
        head = self.bbox_head
        previous = self._deployed_frame

        img_feats = executors["extract_img_feat"].run(img=img)["img_feats"]
        # Two layouts of one token count would otherwise run without an error.
        if tuple(img_feats.shape[-2:]) != self.feature_size:
            raise ValueError(
                f"The image encoder makes {tuple(img_feats.shape[-2:])} feature maps; the "
                f"position embedding graph is exported for {self.feature_size} feature maps."
            )
        # The node binds the 4x4 intrinsics of the resized images and the inverse of the
        # augmented projection, so both come from the augmented calibration.
        calibration = executors["position_embedding"].run(
            img_metas_pad=img.new_tensor([img.shape[-2], img.shape[-1], 3]),
            intrinsics=_homogeneous_intrinsics(image_data.augmented_camera_intrinsics()),
            img2lidar=torch.inverse(image_data.lidar2images.float()),
        )

        timestamp = frame_meta.timestamps.to(device)
        pose = frame_meta.ego2globals.to(device).double()
        identity = torch.eye(4, device=device).unsqueeze(0)
        continues = previous is not None and bool(
            head.stream_continuity.compare(
                [previous.scene_token], previous.timestamp, frame_meta.scene_tokens, timestamp
            ).prev_exists[0]
            > 0
        )
        if continues:
            elapsed = (timestamp - previous.timestamp).float().view(1, 1, 1)
            bank = previous.bank._replace(timestamp=previous.bank.timestamp + elapsed)
            # Float64: the two map-frame poses cancel kilometers, which float32 cannot.
            motion = (torch.linalg.inv(pose) @ previous.ego_pose).float()
        else:
            memory_len = head.memory_len
            bank = MemoryBank(
                embedding=img_feats.new_zeros(1, memory_len, head.hidden_dim),
                reference_point=img_feats.new_zeros(1, memory_len, 3),
                timestamp=img_feats.new_zeros(1, memory_len, 1),
                egopose=img_feats.new_zeros(1, memory_len, 4, 4),
                velo=img_feats.new_zeros(1, memory_len, 2),
            )
            motion = identity

        head_inputs = {
            "x": img_feats,
            "pos_embed": calibration["pos_embed"],
            "cone": calibration["cone"],
            "data_ego_pose": identity,
            "data_ego_pose_inv": motion,
        }
        head_inputs.update(
            {f"pre_memory_{name}": tensor for name, tensor in zip(MemoryBank._fields, bank)}
        )
        outputs = executors["pts_head_memory"].run(**head_inputs)
        self._deployed_frame = DeployedFrame(
            scene_token=frame_meta.scene_tokens[0],
            timestamp=timestamp,
            ego_pose=pose,
            bank=MemoryBank(
                *(
                    outputs[f"post_memory_{name}"][:, : head.memory_len]
                    for name in MemoryBank._fields
                )
            ),
        )
        return {
            "all_cls_scores": outputs["all_cls_scores"],
            "all_bbox_preds": outputs["all_bbox_preds"],
        }

    def deployment_reset(self) -> None:
        """Forget the frame the deployed inference kept: the next run starts a stream."""
        self._deployed_frame = None
