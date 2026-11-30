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

"""Native BEVFusion detector.

This module contains the high-level BEVFusion detector wrapper and export ABI.
"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import MappingProxyType

from jaxtyping import Bool, Float32, Int32, Int64


import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    TransFusionHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.deployment.graphs import DeploymentGraph, GraphExecutor, GraphTensor
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.detection3d.eval_output import detection3d_eval_output
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.models.detection3d.main_modules.bevfusions.bevfusion_lidar import (
    BEVFusionLidar,
)
from autoware_ml.models.detection3d.main_modules.bevfusions.bevfusion_camera import (
    BEVFusionCamera,
    BEVFusionImageBackboneExportWrapper,
)
from autoware_ml.models.detection3d.task_modules.partial_annotations import PartialAnnotations
from autoware_ml.models.detection3d.heads.transfusions.transfusion_head import TransFusionHead
from autoware_ml.models.detection3d.main_modules.bevfusions.export_wrappers import (
    export_detection3d_outputs,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.ops.spconv.onnx_fusion import fuse_sparse_graph
from autoware_ml.ops.spconv.onnx_int8 import sparse_int8_transform
from autoware_ml.ops.spconv.rulebook import (
    DownsampleLayer,
    RulebookTensor,
    embed_rulebook_metadata,
    precompute_rulebooks,
    rulebook_dynamic_axes,
    rulebook_indice_data,
    rulebook_input_names,
)
from autoware_ml.ops.voxelization.voxelization import VoxelsData
from autoware_ml.quantization.rules import QuantRules
from autoware_ml.utils.deploy import ExportSpec


def batch_zyx_coords(
    coors: Int32[torch.Tensor, "num_voxels 3"],
) -> Int32[torch.Tensor, "num_voxels 4"]:
    """Prepend the batch column of the only sample to the graph's ``coors``.

    Args:
        coors: Voxel coordinates in ``(z, y, x)`` order without batch column.

    Returns:
        The coordinates in ``(batch, z, y, x)`` order, as the sparse middle encoder takes them.
    """
    return torch.cat([coors.new_zeros(coors.shape[0], 1), coors], dim=1)


class BEVFusionLidarExportModule(nn.Module):
    """The ``bevfusion_lidar`` graph: the lidar-only main body on single-sample voxel tensors.

    Used when the image branch is disabled. The module holds the export copies of the lidar
    branch and the detection head, and exposes the same single-sample tensor interface as the
    camera-lidar main body without the image inputs. The sparse convolutions of the graph are
    plugin nodes, so the copy of the middle encoder carries its BatchNorm folded into them.
    With the middle encoder's ``export_precompute_rulebooks`` the graph also takes the
    rulebooks of its down-sampling layers as inputs.
    """

    def __init__(self, lidar_network: BEVFusionLidar, bbox_head: TransFusionHead) -> None:
        """Initialize the lidar-only export module.

        Args:
            lidar_network: The model's lidar branch; the graph traces its export copy.
            bbox_head: The model's detection head; the graph traces its export copy.
        """
        super().__init__()
        self.lidar_network = lidar_network.prepare_for_export(fold_batch_norm=True)
        self.bbox_head = bbox_head.prepare_for_export()
        # The export copy of the middle encoder has no quantizers; the scales are read from
        # the model's own. Held in a partial so that it does not become a submodule.
        middle_encoder = lidar_network.pts_middle_encoder
        self._sparse_int8_transform = partial(sparse_int8_transform, module=middle_encoder)
        self.rulebook_layers: tuple[DownsampleLayer, ...] = ()
        self._rulebook_metadata_transform = None
        if middle_encoder.export_precompute_rulebooks:
            # The rulebooks are computed with the model's encoder, the graph runs the copy.
            middle_encoder.check_export_geometry(self.lidar_network.pts_middle_encoder)
            self.rulebook_layers = middle_encoder.downsample_layers()
            self._rulebook_metadata_transform = partial(
                embed_rulebook_metadata,
                layers=self.rulebook_layers,
                coors_permutation=middle_encoder.coors_permutation,
                do_sort=middle_encoder.export_do_sort,
            )

    def forward(
        self,
        voxels: Float32[torch.Tensor, "num_voxels max_num_points num_point_features"],
        coors: Int32[torch.Tensor, "num_voxels 3"],
        num_points_per_voxel: Int32[torch.Tensor, " num_voxels"],
        *rulebooks: RulebookTensor,
    ) -> tuple[
        Float32[torch.Tensor, "num_box_code num_proposals"],
        Float32[torch.Tensor, " num_proposals"],
        Int64[torch.Tensor, " num_proposals"],
    ]:
        """Run the lidar branch and the detection head on one sample's voxels.

        Args:
            voxels: Voxel features.
            coors: Voxel coordinates in ``(z, y, x)`` order without batch column.
                Must be in this order to align with autoware.
            num_points_per_voxel: Number of points in each voxel.
            rulebooks: The rulebook tensors of ``rulebook_layers``, in
                :func:`~autoware_ml.ops.spconv.rulebook.rulebook_input_names` order; none
                unless the middle encoder precomputes its rulebooks.

        Returns:
            Tuple of ``bbox_pred``, ``score``, and ``label_pred``.
        """
        precomputed = None
        if self.rulebook_layers:
            tensors = dict(zip(rulebook_input_names(self.rulebook_layers), rulebooks, strict=True))
            precomputed = {
                layer.indice_key: rulebook_indice_data(layer, tensors)
                for layer in self.rulebook_layers
            }
        lidar_bev = self.lidar_network(
            voxels=voxels,
            coords=batch_zyx_coords(coors),
            num_points=num_points_per_voxel,
            batch_size=1,
            other_bev_features=None,
            precomputed_rulebooks=precomputed,
        )
        return export_detection3d_outputs(self.bbox_head, self.bbox_head(lidar_bev))

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``bevfusion_lidar`` graph.

        Returns:
            The graph from the single sample's voxel tensors to ``bbox_pred``, ``score`` and
            ``label_pred``, bound as the ``autoware_bevfusion`` runtime loads it.
        """
        dynamic_axes = {
            "voxels": {0: "voxels_num"},
            "coors": {0: "voxels_num"},
            "num_points_per_voxel": {0: "voxels_num"},
        }
        dynamic_axes.update(rulebook_dynamic_axes(self.rulebook_layers))
        transforms = [fuse_sparse_graph, self._sparse_int8_transform]
        if self._rulebook_metadata_transform is not None:
            transforms.append(self._rulebook_metadata_transform)
        return DeploymentGraph(
            "bevfusion_lidar",
            module=self,
            input_names=(
                "voxels",
                "coors",
                "num_points_per_voxel",
                *rulebook_input_names(self.rulebook_layers),
            ),
            output_names=("bbox_pred", "score", "label_pred"),
            onnx_dynamic_axes=dynamic_axes,
            onnx_transforms=tuple(transforms),
        )


class _BEVFusionExportWrapper(nn.Module):
    """Wrap the camera-lidar main body export.

    The wrapper holds the export copy of the model, rebuilds a :class:`ModelBatchInputs`
    from the flat single-sample tensors the deployment runtime provides, exposes a
    tensor-only signature and returns runtime-decodable detection outputs. The signature
    takes ``depth_maps`` where the previous export took ``points``, ``lidar2image`` and
    ``img_aug_matrix``: the ``autoware_bevfusion`` runtime node still binds the old inputs
    and does not build depth maps, so it has to be updated before a camera-lidar model
    exported here can be deployed. See ``docs/models/bevfusion.md``, section
    "Runtime compatibility".
    """

    def __init__(self, model: BEVFusionDetection3DModel) -> None:
        """Initialize the export wrapper.

        Args:
            model: BEVFusion model instance.
        """
        super().__init__()
        self.model = model

    def _construct_multi_task_batch_inputs(
        self,
        voxels: Float32[torch.Tensor, "num_voxels max_num_points num_point_features"],
        coors: Int32[torch.Tensor, "num_voxels 3"],
        num_points_per_voxel: Int32[torch.Tensor, " num_voxels"],
    ) -> ModelBatchInputs:
        """Construct a single-sample ``ModelBatchInputs`` from runtime tensors.

        The result carries no ground truths and no image inputs. Image data is
        supplied separately by wrappers that need it.

        Args:
            voxels: Voxel features.
            coors: Voxel coordinates in ``(z, y, x)`` order without batch column.
                Must be in this order to align with autoware.
            num_points_per_voxel: Number of points in each voxel.

        Returns:
            Batch inputs holding the voxel data for a batch of size one.
        """
        voxels_data = VoxelsData(
            voxels=voxels,
            # ``VoxelsData`` stores ``(x, y, z)``, the runtime hands ``(z, y, x)``
            coords=coors[:, [2, 1, 0]],
            num_points=num_points_per_voxel,
            batch_indices=torch.zeros(coors.shape[0], dtype=torch.int32, device=coors.device),
            point_voxel_indices=torch.zeros((0,), dtype=torch.int64, device=coors.device),
            num_dropped_voxels=torch.zeros((), dtype=torch.int64, device=coors.device),
        )
        multi_task_gt_batch = ModelGTBatch(
            point_cloud_gt_batch=None,
            detection3d_gt_batch=None,
            image_gt_batch=None,
            padding_mask=torch.zeros(1, dtype=torch.bool, device=coors.device),
            io_processing_time=0.0,
            segmentation3d_gt_batch=None,
        )
        return ModelBatchInputs(
            multi_task_gt_batch=multi_task_gt_batch,
            voxels_data=voxels_data,
            image_data=None,
            range_view_data=None,
        )

    def forward(
        self,
        voxels: Float32[torch.Tensor, "num_voxels max_num_points num_point_features"],
        coors: Int32[torch.Tensor, "num_voxels 3"],
        num_points_per_voxel: Int32[torch.Tensor, " num_voxels"],
        image_features: Float32[torch.Tensor, "num_cameras channels feature_height feature_width"],
        depth_maps: Float32[torch.Tensor, "num_cameras 1 height width"],
        geom_feats: Float32[torch.Tensor, "num_frustum_points 4"],
        kept: Bool[torch.Tensor, " num_frustum_points"],
        ranks: Int64[torch.Tensor, " num_kept"],
        indices: Int64[torch.Tensor, " num_kept"],
    ) -> tuple[
        Float32[torch.Tensor, "num_box_code num_proposals"],
        Float32[torch.Tensor, " num_proposals"],
        Int64[torch.Tensor, " num_proposals"],
    ]:
        """Run export-time inference with precomputed BEV-pool metadata.

        Args:
            voxels: Lidar voxel tensor.
            coors: Voxel coordinates in ``(z, y, x)`` order without batch column. Must be in this
                order to align with autoware.
            num_points_per_voxel: Number of points per voxel.
            image_features: Precomputed image features.
            depth_maps: Precomputed depth maps.
            geom_feats: Precomputed BEV-pool geometry features, passed as float by
                the runtime and cast to integer indices inside the camera branch.
            kept: Keep mask for pooled features.
            ranks: Sorted BEV ranks.
            indices: Sorting indices aligned with ``ranks``.

        Returns:
            Tuple of ``bbox_pred``, ``score``, and ``label_pred``.
        """
        multi_task_batch_inputs = self._construct_multi_task_batch_inputs(
            voxels=voxels,
            coors=coors,
            num_points_per_voxel=num_points_per_voxel,
        )
        outputs = self.model._forward_export(
            multi_task_batch_inputs=multi_task_batch_inputs,
            depth_maps=depth_maps,
            image_features=image_features,
            geom_feats=geom_feats,
            kept=kept,
            ranks=ranks,
            indices=indices,
        )
        return export_detection3d_outputs(self.model.bbox_head, outputs)


class BEVFusionDetection3DModel(ModuleBaseModel):
    """Compose a BEVFusion detector with camera and lidar branches.

    The model fuses image and lidar features in BEV space and exposes the
    shared Autoware-ML training, prediction, and export interfaces.
    """

    def __init__(
        self,
        data_preprocessor: DataPreprocessor,
        lidar_network: BEVFusionLidar | None,
        camera_network: BEVFusionCamera | None,
        bbox_head: TransFusionHead,
        log_dict_configs: LogDictConfigs,
        optimizer: Callable[..., Optimizer] | None = None,
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        metrics: Sequence[MetricSuite] | None = None,
        partial_annotations: PartialAnnotations | None = None,
        scheduler_config: Mapping[str, object] | None = None,
    ) -> None:
        """Initialize BEVFusion.

        Args:
            data_preprocessor: Preprocessor for the model inputs.
            lidar_network: Lidar-only BEVFusion main body. It includes fusion layers to fuse both
                lidar and camera bev features as well. Its fuser must be set exactly when
                ``camera_network`` is set.
            camera_network: Camera-only BEVFusion main body. The outputs are camera-only bev
                features after BEV transformation.
            bbox_head: Detection head.
            log_dict_configs: Logging configuration for training and validation.
            optimizer: Optimizer factory.
            scheduler: Scheduler factory.
            metrics: Detection metrics accumulated during validation and test.
            scheduler_config: Lightning scheduler metadata.
            partial_annotations: Maps the dataset's per-sample annotation flag to the classes
                the head must not supervise in that sample. None supervises every class.

        Raises:
            ValueError: If neither ``lidar_network`` nor ``camera_network`` is given, or the
                camera branch and the lidar fuser are not configured together.
        """
        super().__init__(
            data_preprocessor=data_preprocessor,
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_config=scheduler_config,
            metrics=metrics,
            log_dict_configs=log_dict_configs,
        )
        self.partial_annotations = partial_annotations
        self.lidar_network = lidar_network
        self.camera_network = camera_network
        self.bbox_head = bbox_head
        if self.lidar_network is None and self.camera_network is None:
            raise ValueError("At least one of lidar_network or camera_network must be provided.")
        self._validate_fusion_contract()
        self._validate_geometry_contract()

    def _validate_fusion_contract(self) -> None:
        """Validate that the camera branch and the lidar fuser are configured together.

        A camera branch without a fuser would run every step and have its BEV map dropped,
        which also fails DDP training with unused parameters. A fuser without a camera branch
        never receives the second modality it expects.

        Raises:
            ValueError: If the lidar branch is configured and only one of ``camera_network``
                and ``lidar_network.fuser`` is set.
        """
        if self.lidar_network is None:
            return

        has_camera = self.camera_network is not None
        has_fuser = self.lidar_network.fuser is not None
        if has_camera and not has_fuser:
            raise ValueError(
                "BEVFusion camera_network requires a fuser on lidar_network to fuse the image BEV "
                "features; set lidar_network.fuser or remove camera_network."
            )
        if has_fuser and not has_camera:
            raise ValueError(
                "BEVFusion lidar_network.fuser requires a camera_network to provide the image BEV "
                "features; set camera_network or remove the fuser."
            )

    def _validate_geometry_contract(self) -> None:
        """Validate static geometry contracts between camera and lidar branches.

        Raises:
            ValueError: If configured lidar and image BEV branches do not
                agree on the BEV spatial shape.
        """
        if self.camera_network is None or self.lidar_network is None:
            return

        image_bev_shape = self.camera_network.expected_bev_shape
        lidar_bev_shape = self.lidar_network.expected_bev_shape
        if image_bev_shape != lidar_bev_shape:
            raise ValueError(
                "BEVFusion image and lidar branches must share the same BEV shape. "
                f"Got image BEV shape {image_bev_shape} and lidar BEV shape {lidar_bev_shape}."
            )

    def build_eval_output(self, batch: ModelBatchInputs, outputs: ModelOutputs) -> EvalOutput:
        """Decode detections and pair them with ground truth for metrics."""
        if outputs.detection3d_head_outputs is None:
            raise ValueError(
                "ModelOutputs must contain detection3d_head_outputs for BEVFusion build_eval_output pass."
            )

        return EvalOutput(
            detection3d=detection3d_eval_output(
                predictions=self.bbox_head.decode_outputs(outputs.detection3d_head_outputs),
                batch_inputs=batch,
            )
        )

    def _forward_export(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        image_features: Float32[torch.Tensor, "num_cameras channels feature_height feature_width"],
        depth_maps: Float32[torch.Tensor, "num_cameras 1 height width"],
        geom_feats: Float32[torch.Tensor, "num_frustum_points 4"],
        kept: Bool[torch.Tensor, " num_frustum_points"],
        ranks: Int64[torch.Tensor, " num_kept"],
        indices: Int64[torch.Tensor, " num_kept"],
    ) -> TransFusionHeadOutputs:
        """Run the export-time main body with runtime-compatible inputs.

        Args:
            multi_task_batch_inputs: ModelBatchInputs containing the voxelized lidar inputs.
            image_features: Precomputed image features.
            depth_maps: Precomputed depth maps.
            geom_feats: Precomputed BEV-pool geometry features.
            kept: Keep mask for pooled features.
            ranks: Sorted BEV ranks.
            indices: Sorting indices aligned with ``ranks``.

        Returns:
            Detection head outputs produced by the export path.
        """
        if self.camera_network is None:
            raise ValueError("Image branch is not configured.")

        # First, project image features to bev
        image_bev = self.camera_network.forward_export(
            image_features=image_features,
            depth_maps=depth_maps,
            geom_feats=geom_feats,
            kept=kept,
            ranks=ranks,
            indices=indices,
        )

        # Run BEVFusion without the image branch
        return self._forward_with_batch_size(
            multi_task_batch_inputs=multi_task_batch_inputs,
            batch_size=1,
            image_bev=image_bev,
        )

    def _forward_with_batch_size(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        batch_size: int | None = None,
        image_bev: Float32[torch.Tensor, "batch_size channels height width"] | None = None,
    ) -> TransFusionHeadOutputs:
        """Run the configured BEV branches and dense head.

        Args:
            multi_task_batch_inputs: ModelBatchInputs containing the voxelized lidar inputs.
            batch_size: Optional explicit batch size.
            image_bev: Optional precomputed image BEV tensor.

        Returns:
            TransFusion-based detection head outputs for the configured branches.
        """
        if batch_size is None:
            batch_size = multi_task_batch_inputs.multi_task_gt_batch.batch_size

        # Run camera branch if image BEV is not provided and camera network is configured
        # Camera must run before the lidar branch because the lidar branch requires image BEV for
        # fusion
        if image_bev is None and self.camera_network is not None:
            image_data = multi_task_batch_inputs.image_data
            if image_data is None:
                raise ValueError(
                    "ModelBatchInputs must contain image_data for BEVFusion camera forward pass."
                )

            # For now, depth_maps must be provided for the camera branch to run. In the future, we
            # can add a flag to disable the depth guidance.
            if image_data.depth_maps is None:
                raise ValueError(
                    "ModelBatchInputs must contain depth_maps for BEVFusion camera forward pass."
                )

            # Call the module rather than its forward so module hooks (model summary sizes and
            # FLOP counting) see the branch.
            # The batch carries the raw intrinsics and, separately, the pixel affine of the
            # image space augmentation, so the frustum is undone to the raw image plane with
            # the augmentation matrices and lifted with the raw intrinsics. The augmented
            # intrinsics must never be paired with the augmentation, that undoes it twice.
            image_bev = self.camera_network(
                image_batch=image_data.images,
                depth_maps=image_data.depth_maps,
                camera_intrinsics=image_data.camera_intrinsics,
                aug_lidar2cam=image_data.lidar2cams,
                geom_feats_precomputed=None,
                image_features=None,
                img_aug_matrix=image_data.image_augmentation_matrices,
            )

        lidar_bev = None
        if self.lidar_network is not None:
            voxels_data = multi_task_batch_inputs.voxels_data
            if voxels_data is None:
                raise ValueError(
                    "ModelBatchInputs must contain voxels_data for BEVFusion forward pass."
                )

            # The sparse middle encoder consumes ``(batch, z, y, x)`` coordinates
            batch_coords = voxels_data.batch_zyx_coords()
            other_bev_features = [image_bev] if image_bev is not None else None
            lidar_bev = self.lidar_network(
                voxels=voxels_data.voxels,
                coords=batch_coords,
                num_points=voxels_data.num_points,
                batch_size=batch_size,
                other_bev_features=other_bev_features,
            )

        # Take the lidar BEV if available, otherwise only take the image BEV.
        # It's impossible that both aRE None because we check that at least one of the branches is
        # configured in the constructor.
        if lidar_bev is None:
            bbox_head_outputs = self.bbox_head(image_bev)
        else:
            bbox_head_outputs = self.bbox_head(lidar_bev)

        return bbox_head_outputs

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run the detector on voxelized lidar inputs.

        Args:
            multi_task_batch_inputs: ModelBatchInputs containing the voxelized lidar inputs.

        Returns:
            Detection head outputs.
        """
        detection3d_head_outputs = self._forward_with_batch_size(multi_task_batch_inputs)
        return ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None, transfusion_head_outputs=detection3d_head_outputs
            )
        )

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: ModelOutputs
    ) -> MappingProxyType[str, Float32[torch.Tensor, " num_losses"]]:
        """Compute TransfusionHead training losses."""
        if multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch is None:
            raise ValueError(
                "ModelBatchInputs must contain detection3d_gt_batch for BEVFusion compute_metrics pass."
            )

        if multi_task_outputs.detection3d_head_outputs is None:
            raise ValueError(
                "ModelOutputs must contain detection3d_head_outputs for BEVFusion compute_metrics pass."
            )

        detection3d_gt_batch = multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch
        return self.bbox_head.loss(
            outputs=multi_task_outputs.detection3d_head_outputs,
            gt_bboxes_3d=detection3d_gt_batch.gt_bboxes_3d,
            gt_labels_3d=detection3d_gt_batch.gt_labels_3d,
            gt_valid_bboxes=detection3d_gt_batch.gt_valid_bboxes,
            gt_annotated_class_masks=(
                self.partial_annotations.build_annotated_class_masks(
                    detection3d_gt_batch.gt_traffic_cone_barrier_bbox_status
                )
                if self.partial_annotations is not None
                else None
            ),
        )

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode predictions for inference."""
        if outputs.detection3d_head_outputs is None:
            raise ValueError(
                "ModelOutputs must contain detection3d_head_outputs for BEVFusion decode_outputs pass."
            )

        multi_task_predictions = self.bbox_head.decode_outputs(
            outputs=outputs.detection3d_head_outputs
        )
        return multi_task_predictions

    def build_quantization_rules(self) -> QuantRules | None:
        """Declare the layers of a lidar-only BEVFusion that can be quantized.

        The sparse middle encoder deploys as plugin nodes carrying INT8 scales, and the plugin
        has no FP8 path, so its kind is pinned to INT8. The head's rule reaches the shared
        convolution and the heatmap head; its prediction heads are ``Conv1d``.

        Returns:
            The sparse convolutions of the middle encoder and the convolutions of the
            backbone, the neck and the head, or ``None`` for camera-only and camera-lidar
            models, whose export does not write the sparse scales.
        """
        if self.camera_network is not None or self.lidar_network is None:
            return None
        return QuantRules(
            quantize_submodules={
                "lidar_network.pts_middle_encoder": {"spconv": "int8"},
                "lidar_network.pts_backbone": ("conv",),
                "lidar_network.pts_neck": ("conv",),
                "bbox_head": ("conv",),
            }
        )

    def deployment_graphs(self) -> Sequence[DeploymentGraph] | None:
        """Declare the single-sample lidar-only graph, named and bound as the runtime loads it.

        Returns:
            The graph, or ``None`` for camera-only and camera-lidar models, which keep the
            hand-written :meth:`build_export_specs`.
        """
        if self.camera_network is not None or self.lidar_network is None:
            return None
        return (
            BEVFusionLidarExportModule(self.lidar_network, self.bbox_head).build_deployment_graph(),
        )

    def deployment_forward(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, GraphTensor]:
        """Run ``bevfusion_lidar`` on the voxels of the batch's only sample.

        A graph that takes the rulebooks of the down-sampling layers gets them computed here,
        from the same coordinates and the geometry of the model's middle encoder.

        Args:
            multi_task_batch_inputs: The preprocessed single-sample batch, holding the voxels.
            executors: The executors of this run, one per declared graph, by graph name.
            device: Device the graph runs on; unused, the graph reads the voxels as they are.

        Returns:
            ``bbox_pred``, ``score`` and ``label_pred`` of the sample.

        Raises:
            ValueError: On a batch of more than one sample; the graph is single-sample.
        """
        if multi_task_batch_inputs.batch_size() != 1:
            raise ValueError(
                "BEVFusion's deployed graph is single-sample, but the batch holds "
                f"{multi_task_batch_inputs.batch_size()} samples. Deploy with batch_size=1."
            )
        voxels, coors, num_points_per_voxel = self._first_sample_voxel_inputs(
            multi_task_batch_inputs
        )
        middle_encoder = self.lidar_network.pts_middle_encoder
        rulebooks: Mapping[str, RulebookTensor] = {}
        if middle_encoder.export_precompute_rulebooks:
            rulebooks = precompute_rulebooks(
                middle_encoder.conv_coords(batch_zyx_coords(coors)),
                1,
                middle_encoder.downsample_layers(),
                do_sort=middle_encoder.export_do_sort,
            )
        return executors["bevfusion_lidar"].run(
            voxels=voxels, coors=coors, num_points_per_voxel=num_points_per_voxel, **rulebooks
        )

    def build_export_specs(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> dict[str, ExportSpec]:
        """Build the ONNX export specifications.

        Lidar-only models export one ``bevfusion_lidar`` main body, which the
        ``autoware_bevfusion`` runtime consumes unchanged; its spec is derived from
        :meth:`deployment_graphs` and :meth:`deployment_forward`. Camera-lidar models
        export the ``bevfusion_image_backbone`` (raw ``uint8`` images to neck
        features) and the ``bevfusion_camera_lidar`` main body consuming those
        features together with precomputed depth maps and BEV-pool metadata.
        The runtime does not consume this main body yet, see
        :class:`_BEVFusionExportWrapper`. All exported graphs are
        single-sample, so only the first sample of the batch is used to derive
        the export tensors.

        Args:
            multi_task_batch_inputs: Batched model inputs used to derive export tensors.

        Returns:
            Ordered mapping of module name to export specification.

        Raises:
            ValueError: If the batch lacks the voxel data, or lacks image data or
                depth maps when the camera branch is configured.
        """
        if self.camera_network is None:
            return super().build_export_specs(multi_task_batch_inputs)

        voxels, coors, num_points_per_voxel = self._first_sample_voxel_inputs(
            multi_task_batch_inputs
        )
        # An eval copy with the ONNX-exportable middle encoder and detection head.
        export_model = deepcopy(self).eval()
        if export_model.lidar_network is not None:
            export_model.lidar_network = export_model.lidar_network.prepare_for_export()
        export_model.bbox_head = export_model.bbox_head.prepare_for_export()

        image_data = multi_task_batch_inputs.image_data
        if image_data is None:
            raise ValueError(
                "ModelBatchInputs must contain image_data to build BEVFusion camera-lidar "
                "export specs."
            )
        if image_data.depth_maps is None:
            raise ValueError(
                "ModelBatchInputs must contain depth_maps to build BEVFusion camera-lidar "
                "export specs."
            )

        # Keep the batch dimension for the camera helpers, then drop it for the
        # runtime tensors: the exported main body consumes a single sample.
        images = image_data.images[:1].float()
        depth_maps = image_data.depth_maps[:1].float()
        camera_intrinsics = image_data.camera_intrinsics[:1].float()
        image_augmentation_matrices = image_data.image_augmentation_matrices[:1].float()
        lidar2cams = image_data.lidar2cams[:1].float()

        imgs_uint8 = (images[0] * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)
        with torch.no_grad():
            image_feats = self.camera_network.extract_image_features(images)[0]
            # The raw intrinsics with the augmentation of the export sample, as the training
            # forward lifts the frustum, so the exported geometry matches the images the
            # runtime feeds the graph.
            geom_feats, kept, ranks, indices = self.camera_network.build_export_geometry(
                camera_intrinsics, lidar2cams, image_augmentation_matrices
            )

        return {
            "bevfusion_image_backbone": ExportSpec(
                module=BEVFusionImageBackboneExportWrapper(export_model.camera_network),
                args=(imgs_uint8,),
                input_names=["imgs"],
                output_names=["image_feats"],
                dynamic_axes={"imgs": {0: "num_imgs"}},
            ),
            "bevfusion_camera_lidar": ExportSpec(
                module=_BEVFusionExportWrapper(export_model),
                args=(
                    voxels,
                    coors,
                    num_points_per_voxel,
                    image_feats,
                    depth_maps[0],
                    geom_feats.float(),
                    kept.bool(),
                    ranks.long(),
                    indices.long(),
                ),
                input_names=[
                    "voxels",
                    "coors",
                    "num_points_per_voxel",
                    "image_feats",
                    "depth_maps",
                    "geom_feats",
                    "kept",
                    "ranks",
                    "indices",
                ],
                output_names=["bbox_pred", "score", "label_pred"],
                dynamic_axes={
                    "voxels": {0: "voxels_num"},
                    "coors": {0: "voxels_num"},
                    "num_points_per_voxel": {0: "voxels_num"},
                    "image_feats": {0: "num_imgs"},
                    "depth_maps": {0: "num_imgs"},
                    "geom_feats": {0: "num_kept"},
                    "kept": {0: "num_frustum_points"},
                    "ranks": {0: "num_kept"},
                    "indices": {0: "num_kept"},
                },
            ),
        }

    @staticmethod
    def _first_sample_voxel_inputs(
        multi_task_batch_inputs: ModelBatchInputs,
    ) -> tuple[
        Float32[torch.Tensor, "num_voxels max_num_points num_point_features"],
        Int32[torch.Tensor, "num_voxels 3"],
        Int32[torch.Tensor, " num_voxels"],
    ]:
        """Extract single-sample voxel export inputs in the runtime layout.

        The exported main body is a single-sample graph, so only voxels of the
        first batch sample are kept. Make sure ``VoxelsData`` already stores coordinates
        in the runtime ``(z, y, x)`` layout without a batch column.

        Args:
            multi_task_batch_inputs: Batched model inputs used to derive export tensors.

        Returns:
            Tuple of voxels, coordinates, and per-voxel point counts for the
            first sample.

        Raises:
            ValueError: If the batch carries no voxel data.
        """
        voxels_data = multi_task_batch_inputs.voxels_data
        if voxels_data is None:
            raise ValueError(
                "ModelBatchInputs must contain voxels_data to build BEVFusion export specs."
            )
        first_sample = voxels_data.batch_indices == 0
        voxels = voxels_data.voxels[first_sample].float()
        # Autoware feeds the voxel coordinates in ``(z, y, x)`` order
        coors = voxels_data.coords[first_sample][:, [2, 1, 0]].int().contiguous()
        num_points_per_voxel = voxels_data.num_points[first_sample].int()
        return voxels, coors, num_points_per_voxel
