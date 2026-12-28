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

"""Deployment graphs of the Sparse4D detection head."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import NamedTuple

import torch
from jaxtyping import Shaped

from autoware_ml.deployment.graphs import DeploymentGraph, ExportModule
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import Sparse4DHead
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    TEMPORAL_STATE_INPUT_NAMES,
    Sparse4DFrameOutputs,
    TemporalStateInputs,
)
from autoware_ml.models.detection3d.ptv3 import (
    det3d_head_export_dynamic_axes,
    det3d_head_export_input_names,
    rebuild_point_chain,
)
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3Det3DFeaturePyramid, SparseStage

# Graph names of the Sparse4D export. The encoder and the segmentation head are the PTv3
# graphs under these names.
LIDAR_ENCODER_GRAPH = "lidar_encoder"
SEG3D_HEAD_GRAPH = "seg3d_head"
DET3D_HEAD_GRAPH = "det3d_head"

# The frame outputs of the head, the instance features stay inside the graph
SPARSE4D_EXPORT_OUTPUT_NAMES = tuple(
    name for name in Sparse4DFrameOutputs._fields if name != "instance_feature"
)


class FusedExportInputs(NamedTuple):
    """Fused stages of a head graph and the graph inputs that follow the stage inputs.

    Attributes:
        stages: Fused stages from the finest to the coarsest.
        rest: Graph inputs after the stage inputs.
    """

    stages: list[SparseStage]
    rest: tuple[Shaped[torch.Tensor, "..."], ...]


def fuse_export_stages(
    det_fusion: PTv3Det3DFeaturePyramid, inputs: Sequence[Shaped[torch.Tensor, "..."]]
) -> FusedExportInputs:
    """Fuse the encoder stages a head graph takes ahead of its other inputs.

    Args:
        det_fusion: Detection feature pyramid.
        inputs: Stage features from the finest to the deepest stage, the pooling clusters and the
            voxel coordinates of every stage but the deepest, then the other graph inputs.

    Returns:
        The fused stages and the other graph inputs.
    """
    # One feature per stage, one cluster and one coordinate per stage but the deepest
    num_feats = det_fusion.num_stages
    num_links = num_feats - 1
    clusters_end = num_feats + num_links
    grid_coords_end = clusters_end + num_links
    return FusedExportInputs(
        stages=det_fusion(
            rebuild_point_chain(
                inputs[:num_feats],
                inputs[num_feats:clusters_end],
                inputs[clusters_end:grid_coords_end],
            )
        ),
        rest=tuple(inputs[grid_coords_end:]),
    )


class Sparse4DHeadExportModule(ExportModule):
    """Export-only temporal Sparse4D head consuming the encoder stages the pyramid fuses.

    The graph inputs are the stage features from the finest to the deepest stage, the pooling
    clusters and the voxel coordinates of every stage but the deepest, then the bank state. The
    graph runs its layers in bf16 under autocast, whatever precision the model trained at.
    """

    def __init__(
        self,
        det_fusion: PTv3Det3DFeaturePyramid,
        bbox_head: Sparse4DHead,
        output_names: Sequence[str],
        stage_count: int,
    ) -> None:
        """Initialize the export-only head module.

        Args:
            det_fusion: The model's detection feature pyramid, the graph traces a copy.
            bbox_head: The model's temporal head, the graph traces a copy, so tracing leaves the
                cached instances of the training streams alone.
            output_names: Frame outputs the graph returns, in order.
            stage_count: Number of encoder stages, the input level included.

        Raises:
            ValueError: If an output name is no frame output of the head.
        """
        super().__init__()
        unknown = sorted(set(output_names) - set(Sparse4DFrameOutputs._fields))
        if unknown:
            raise ValueError(f"The head graph has no outputs {unknown}.")
        self.det_fusion = deepcopy(det_fusion).eval()
        self.bbox_head = deepcopy(bbox_head).eval()
        self.output_names = tuple(output_names)
        self.stage_count = stage_count
        self.finest_stage = stage_count - det_fusion.num_stages

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``det3d_head`` graph.

        Returns:
            The graph from the fused stages and the bank state of the last frame to the frame
            outputs and the next bank state.
        """
        return DeploymentGraph(
            DET3D_HEAD_GRAPH,
            module=self,
            input_names=(
                *det3d_head_export_input_names(self.stage_count, self.finest_stage),
                *TEMPORAL_STATE_INPUT_NAMES,
            ),
            output_names=self.output_names,
            onnx_dynamic_axes=det3d_head_export_dynamic_axes(self.stage_count, self.finest_stage),
        )

    def forward(
        self, *inputs: Shaped[torch.Tensor, "..."]
    ) -> tuple[Shaped[torch.Tensor, "..."], ...]:
        """Fuse the encoder stages and decode one frame with the bank state of the last one.

        Args:
            *inputs: Stage features, pooling clusters, voxel coordinates and the bank state.

        Returns:
            The configured outputs of :meth:`Sparse4DHead.forward_temporal_export`, in order.
        """
        with torch.autocast(inputs[0].device.type, dtype=torch.bfloat16):
            fused = fuse_export_stages(self.det_fusion, inputs)
            outputs = self.bbox_head.forward_temporal_export(
                fused.stages, TemporalStateInputs(*fused.rest)
            )._asdict()
        return tuple(outputs[name] for name in self.output_names)
