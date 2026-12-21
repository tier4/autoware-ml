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

"""PTv3-based lidar detection models.

This module adapts the PTv3 encoder to dense BEV detection heads. The
detection branch taps the two coarsest encoder stages directly: a feature
fusion mirrors one decoder unpooling step to bring global context to the BEV
resolution, and the fused features are scattered onto a trainable BEV canvas
and refined with an explicit BEV encoder. The PTv3 decoder is owned by the
segmentation head and is not part of the detection path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Float, Integer
from torch.onnx.operators import shape_as_tensor

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    TransFusionHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.deployment.graphs import DeploymentGraph, ExportModule, GraphTensor
from autoware_ml.models.detection3d.task_modules.partial_annotations import PartialAnnotations
from autoware_ml.models.segmentation3d.encoders.ptv3 import PointTransformerV3Encoder
from autoware_ml.models.segmentation3d.encoders.voxel import VoxelFeatureEncoder
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.segmentation3d.ptv3_base import (
    DET3D_HEAD_GRAPH,
    PTv3BaseModel,
    PTv3EncoderExportModule,
    stage_voxel_axis_name,
)
from autoware_ml.utils.point_cloud.batching import offset_to_batch
from autoware_ml.utils.point_cloud.structures import Point


class PTv3Det3DFeatureFusion(nn.Module):
    """Fuse the deepest encoder stage into the BEV-resolution encoder stage.

    This mirrors one decoder unpooling step (coarse projection gathered
    through the pooling inverse plus a skip projection), but reads the
    ``pooling_parent``/``pooling_inverse`` chain non-destructively: nothing is
    popped and no parent features are mutated, so the segmentation decoder can
    still consume the intact chain afterwards.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """Initialize the detection feature fusion.

        Args:
            in_channels: Deepest encoder stage feature dimension.
            skip_channels: BEV-resolution encoder stage feature dimension.
            out_channels: Fused feature dimension.
        """
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
            nn.GELU(),
        )
        self.proj_skip = nn.Sequential(
            nn.Linear(skip_channels, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
            nn.GELU(),
        )

    def forward(self, point: Point) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse the deepest stage into its parent stage.

        Args:
            point: Deepest encoder point with its pooling chain attached.

        Returns:
            Tuple of fused features, parent-stage voxel coordinates, and
            parent-stage batch offsets.
        """
        parent = point["pooling_parent"]
        inverse = point["pooling_inverse"]
        fused = self.proj_skip(parent.feat) + self.proj(point.feat)[inverse]
        return fused, parent.grid_coord, parent.offset


class PTv3BEVProjection(nn.Module):
    """Project PTv3 point features onto a dense BEV canvas."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        output_shape: Sequence[int],
        assume_valid_grid_coord: bool = False,
    ) -> None:
        """Initialize the PTv3-to-BEV projection path.

        Args:
            in_channels: PTv3 point-feature dimension.
            out_channels: Dense BEV channel dimension.
            output_shape: Dense BEV shape as ``(height, width)``.
            assume_valid_grid_coord: Skip BEV bounds filtering. Use only when
                preprocessing guarantees all ``grid_coord`` values are within
                ``output_shape``; this avoids data-dependent ``NonZero`` nodes
                in exported ONNX graphs.
        """
        super().__init__()
        self.output_shape = tuple(int(value) for value in output_shape)
        self.out_channels = out_channels
        self.assume_valid_grid_coord = assume_valid_grid_coord
        self.point_proj = nn.Sequential(
            nn.Linear(in_channels, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.bev_refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        point_features: torch.Tensor,
        grid_coord: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter PTv3 point features into a dense BEV tensor.

        Args:
            point_features: PTv3 point features.
            grid_coord: Absolute voxel-grid coordinates in ``(x, y, z)`` order.
            offset: Cumulative point offsets for each batch element.

        Returns:
            Dense BEV feature tensor with shape ``(B, C, H, W)``.
        """
        batch_size = int(offset.numel())
        height, width = self.output_shape
        if point_features.numel() == 0:
            return point_features.new_zeros((batch_size, self.out_channels, height, width))

        projected_features = self.point_proj(point_features)
        batch_indices = offset_to_batch(offset, grid_coord)
        x_indices = grid_coord[:, 0].long()
        y_indices = grid_coord[:, 1].long()
        if not self.assume_valid_grid_coord:
            valid_mask = (
                (x_indices >= 0) & (x_indices < width) & (y_indices >= 0) & (y_indices < height)
            )
            if not torch.any(valid_mask):
                return projected_features.new_zeros((batch_size, self.out_channels, height, width))

            projected_features = projected_features[valid_mask]
            batch_indices = batch_indices[valid_mask]
            x_indices = x_indices[valid_mask]
            y_indices = y_indices[valid_mask]

        flat_indices = batch_indices * (height * width) + y_indices * width + x_indices
        canvas = projected_features.new_zeros((batch_size * height * width, self.out_channels))
        scatter_indices = flat_indices.unsqueeze(1).expand(-1, self.out_channels)
        canvas.scatter_reduce_(
            dim=0,
            index=scatter_indices,
            src=projected_features,
            reduce="amax",
            include_self=True,
        )
        bev = canvas.view(batch_size, height, width, self.out_channels)
        bev = bev.permute(0, 3, 1, 2).contiguous()
        return self.bev_refine(bev)


class PTv3BEVResidualBlock(nn.Module):
    """Refine dense BEV features with a residual 2D convolution block."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1) -> None:
        """Initialize the residual BEV block.

        Args:
            in_channels: Input BEV channel dimension.
            out_channels: Output BEV channel dimension.
            dilation: Dilation applied to the 3x3 convolutions.
        """
        super().__init__()
        padding = dilation
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.norm1 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
            )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one residual refinement step."""
        residual = self.shortcut(x)
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.activation(x + residual)


class PTv3BEVEncoder(nn.Module):
    """Refine scattered PTv3 BEV features before dense detection heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dilations: Sequence[int],
    ) -> None:
        """Initialize the PTv3 BEV encoder.

        Args:
            in_channels: Input channel count from the projector.
            hidden_channels: Internal channel width for intermediate blocks.
            out_channels: Final channel count consumed by the detection head.
            dilations: Dilation schedule for the residual refinement blocks.
        """
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        current_channels = hidden_channels
        for block_index, dilation in enumerate(dilations):
            next_channels = out_channels if block_index == len(dilations) - 1 else hidden_channels
            blocks.append(PTv3BEVResidualBlock(current_channels, next_channels, dilation=dilation))
            current_channels = next_channels
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return BEV features aligned to the configured detection head."""
        return self.blocks(self.stem(x))


class PTv3Det3DBEVNeck(nn.Module):
    """Turn the encoder pooling chain into dense BEV features for detection.

    Composes the detection feature fusion, BEV projection, and BEV encoder so
    the detection-only and joint det3d_seg3d models share one detection branch
    implementation and state-dict layout.
    """

    def __init__(
        self,
        fusion: PTv3Det3DFeatureFusion,
        bev_projector: PTv3BEVProjection,
        bev_encoder: PTv3BEVEncoder,
    ) -> None:
        """Initialize the detection BEV neck.

        Args:
            fusion: Encoder-stage fusion producing BEV-resolution features.
            bev_projector: Projects fused features into a dense BEV grid.
            bev_encoder: Dense BEV feature encoder.
        """
        super().__init__()
        self.fusion = fusion
        self.bev_projector = bev_projector
        self.bev_encoder = bev_encoder

    def forward(self, point: Point) -> torch.Tensor:
        """Produce dense BEV features from the deepest encoder point.

        Args:
            point: Deepest encoder point with its pooling chain attached.

        Returns:
            Dense BEV feature tensor with shape ``(B, C, H, W)``.
        """
        fused, grid_coord, offset = self.fusion(point)
        bev = self.bev_projector(fused, grid_coord, offset)
        return self.bev_encoder(bev)


def det3d_head_export_input_names(stage_count: int, finest_stage: int) -> list[str]:
    """Return the split det-head export input names of the stages from ``finest_stage`` on."""
    stages = range(finest_stage, stage_count)
    feat_names = [f"point_feat_{stage}" for stage in stages]
    cluster_names = [f"pooling_cluster_{stage}" for stage in stages[:-1]]
    grid_coord_names = [f"point_grid_coord_{stage}" for stage in stages[:-1]]
    return feat_names + cluster_names + grid_coord_names


def det3d_head_export_dynamic_axes(
    stage_count: int, finest_stage: int
) -> dict[str, dict[int, str]]:
    """Build the dynamic axes of the split det-head export inputs from ``finest_stage`` on."""
    stages = range(finest_stage, stage_count)
    feat_axes = {f"point_feat_{stage}": {0: stage_voxel_axis_name(stage)} for stage in stages}
    cluster_axes = {
        f"pooling_cluster_{stage}": {0: f"serialized_pooling_{stage}_in_voxels"}
        for stage in stages[:-1]
    }
    grid_coord_axes = {
        f"point_grid_coord_{stage}": {0: stage_voxel_axis_name(stage)} for stage in stages[:-1]
    }
    return feat_axes | cluster_axes | grid_coord_axes


def rebuild_point_chain(
    feats: Sequence[Float[torch.Tensor, "stage_voxels channels"]],
    clusters: Sequence[Integer[torch.Tensor, " stage_voxels"]],
    grid_coords: Sequence[Integer[torch.Tensor, "stage_voxels 3"]],
) -> Point:
    """Rebuild the deepest point and its pooling chain from the split det-head export inputs.

    Every stage has its own voxel count and width, the cluster of a stage maps its voxels to the
    voxels of the next coarser stage.

    Args:
        feats: Features of the stages from the finest to the deepest one.
        clusters: Pooling clusters of every stage but the deepest.
        grid_coords: Voxel coordinates of every stage but the deepest.

    Returns:
        Deepest point with the rebuilt pooling chain.

    Raises:
        ValueError: If fewer than two stages are given, or the clusters or the voxel coordinates
            do not cover every stage but the deepest.
    """
    if len(feats) < 2 or not len(clusters) == len(grid_coords) == len(feats) - 1:
        raise ValueError(
            f"Expected the clusters and voxel coordinates of {len(feats) - 1} stages, got "
            f"{len(clusters)} and {len(grid_coords)}."
        )
    # The offsets of the single sample are its voxel count, read from the shape so it stays dynamic
    parent = Point(
        feat=feats[0],
        grid_coord=grid_coords[0],
        offset=shape_as_tensor(feats[0])[:1].to(feats[0].device),
    )
    for feat, grid_coord, cluster in zip(feats[1:-1], grid_coords[1:], clusters[:-1], strict=True):
        parent = Point(
            feat=feat,
            grid_coord=grid_coord,
            offset=shape_as_tensor(feat)[:1].to(feat.device),
            pooling_parent=parent,
            pooling_inverse=cluster,
        )
    return Point(feat=feats[-1], pooling_parent=parent, pooling_inverse=clusters[-1])


class PTv3Det3DHeadExportModule(ExportModule):
    """Export-only detection head consuming the two coarsest encoder stages."""

    def __init__(
        self,
        bev_neck: PTv3Det3DBEVNeck,
        bbox_head: nn.Module,
        stage_count: int,
    ) -> None:
        """Initialize the export-only detection head module.

        Args:
            bev_neck: The model's BEV neck; the graph traces a copy.
            bbox_head: The model's detection head; the graph traces its export copy and
                returns its ``export_output_names``.
            stage_count: Number of encoder stages, the input level included.
        """
        super().__init__()
        self.bev_neck = deepcopy(bev_neck).eval()
        self.bbox_head = bbox_head.prepare_for_export(bev_shape=bev_neck.bev_projector.output_shape)
        self.stage_count = stage_count
        self.output_names = list(bbox_head.export_output_names)

    def forward(
        self,
        skip_feat: torch.Tensor,
        deepest_feat: torch.Tensor,
        cluster: torch.Tensor,
        skip_grid_coord: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Rebuild the coarse pooling link, project to BEV, and run the head."""
        point = rebuild_point_chain([skip_feat, deepest_feat], [cluster], [skip_grid_coord])
        bev = self.bev_neck(point)
        outputs = self.bbox_head(bev)
        return outputs.export_tensors(self.output_names)

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``ptv3_det3d_head`` graph.

        Returns:
            The graph from the two coarsest stages' features to the head outputs.
        """
        return DeploymentGraph(
            DET3D_HEAD_GRAPH,
            module=self,
            input_names=tuple(
                det3d_head_export_input_names(self.stage_count, self.stage_count - 2)
            ),
            output_names=tuple(self.output_names),
            onnx_dynamic_axes=det3d_head_export_dynamic_axes(
                self.stage_count, self.stage_count - 2
            ),
        )


class PTv3Detection3DModel(PTv3BaseModel):
    """Compose the PTv3 encoder with dense BEV detection heads."""

    def __init__(
        self,
        encoder: PointTransformerV3Encoder,
        voxel_encoder: VoxelFeatureEncoder,
        bev_neck: PTv3Det3DBEVNeck,
        bbox_head: nn.Module,
        grid_size: float,
        point_cloud_range: Sequence[float],
        log_dict_configs: LogDictConfigs,
        freeze_encoder: bool = False,
        partial_annotations: PartialAnnotations | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the PTv3 detection model.

        Args:
            encoder: PTv3 encoder module.
            voxel_encoder: Voxel feature encoder feeding the embedding stem.
            bev_neck: Detection BEV neck consuming the encoder pooling chain.
            bbox_head: Detection head producing the decoded predictions; its
                ``export_output_names`` are the deployed graph's outputs.
            grid_size: Voxel grid size used to derive sparse shape.
            point_cloud_range: Point-cloud range used to derive sparse shape.
            log_dict_configs: Logging configuration for training and validation.
            freeze_encoder: When ``True``, keep the encoder frozen in eval mode.
            partial_annotations: Maps the dataset's per-sample annotation flag to the classes
                the head must not supervise in that sample. None supervises every class.
            **kwargs: Keyword arguments forwarded to :class:`ModuleBaseModel`.
        """
        super().__init__(
            encoder=encoder,
            voxel_encoder=voxel_encoder,
            grid_size=grid_size,
            point_cloud_range=point_cloud_range,
            log_dict_configs=log_dict_configs,
            freeze_encoder=freeze_encoder,
            **kwargs,
        )
        self.bev_neck = bev_neck
        self.bbox_head = bbox_head
        self.partial_annotations = partial_annotations

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run PTv3 feature extraction followed by the configured detection head.

        Args:
            multi_task_batch_inputs: Model inputs holding the point cloud and its voxels.

        Returns:
            The outputs of the task heads.
        """
        point = self.encode_batch(multi_task_batch_inputs)
        return ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None,
                transfusion_head_outputs=self.bbox_head(self.bev_neck(point)),
            )
        )

    def compute_metrics(
        self,
        batch_inputs: ModelBatchInputs,
        outputs: ModelOutputs,
    ) -> dict[str, torch.Tensor]:
        """Compute detection losses for one batched step.

        Args:
            batch_inputs: Model inputs holding the ground truth boxes.
            outputs: Raw head outputs returned by :meth:`forward`.

        Returns:
            Dictionary of loss terms produced by the detection head.

        Raises:
            ValueError: If the batch carries no detection ground truth.
        """
        gt_detections = batch_inputs.multi_task_gt_batch.detection3d_gt_batch
        if gt_detections is None:
            raise ValueError("PTv3 detection losses need the 3D detection ground truth.")
        return self.bbox_head.loss(
            outputs=outputs.detection3d(),
            gt_bboxes_3d=gt_detections.gt_bboxes_3d,
            gt_labels_3d=gt_detections.gt_labels_3d,
            gt_valid_bboxes=gt_detections.gt_valid_bboxes,
            gt_annotated_class_masks=(
                self.partial_annotations.build_annotated_class_masks(
                    gt_detections.gt_traffic_cone_barrier_bbox_status
                )
                if self.partial_annotations is not None
                else None
            ),
        )

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode predictions for inference.

        Args:
            multi_task_batch_inputs: Model inputs of the prediction step, unused.
            outputs: Raw head outputs returned by :meth:`forward`.

        Returns:
            Decoded detector predictions for the current batch.
        """
        del multi_task_batch_inputs
        return self.bbox_head.decode_outputs(outputs=outputs.detection3d())

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare ``ptv3_encoder`` and ``ptv3_det3d_head``; the deployed forward serializes first.

        Returns:
            The encoder graph, then the detection head graph.
        """
        sparse_shape, serialization_depth = self.compute_export_geometry(torch.device("cpu"))
        return (
            PTv3EncoderExportModule(
                self.encoder,
                self.voxel_encoder,
                self.EXPORT_ORDER,
                sparse_shape,
                serialization_depth,
            ).build_deployment_graph(),
            PTv3Det3DHeadExportModule(
                self.bev_neck, self.bbox_head, len(self.encoder.stride) + 1
            ).build_deployment_graph(),
        )

    def decode_deployed_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: Mapping[str, GraphTensor]
    ) -> ModelPredictions:
        """Decode the deployed head outputs as :meth:`decode_outputs` decodes ``forward()``'s.

        Args:
            multi_task_batch_inputs: The preprocessed batch the run started from, unused.
            outputs: The detection head outputs :meth:`deployment_forward` returned, by name.

        Returns:
            Decoded detector predictions for the current batch.

        Raises:
            KeyError: If ``outputs`` misses one of the head's exported outputs.
        """
        del multi_task_batch_inputs
        return self.bbox_head.decode_outputs(
            Detection3DHeadOutputs(
                center_head_outputs=None,
                transfusion_head_outputs=TransFusionHeadOutputs.from_export_tensors(
                    outputs, self.bbox_head.export_output_names
                ),
            )
        )
