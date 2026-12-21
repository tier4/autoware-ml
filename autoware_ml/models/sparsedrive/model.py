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

"""SparseDrive model: the Sparse4D model with, attached on demand, the SparseDrive agent motion
head and the online map head whose queries the motion head attends to.

The map graph carries the state of its own bank and the motion graph the history of the motion
head through their inputs and outputs, as the detection graph carries the instance bank state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Shaped

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.deployment.graphs import DeploymentGraph, GraphTensor
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.motion.eval_output import MotionEvalOutput
from autoware_ml.metrics.online_map.eval_output import OnlineMapEvalOutput
from autoware_ml.models.detection3d.ptv3 import (
    det3d_head_export_dynamic_axes,
    det3d_head_export_input_names,
)
from autoware_ml.dataclasses.models.detection3d.head_outputs import Sparse4DHeadOutputs
from autoware_ml.models.multi.sparse4d.lidar_stages import PTv3Det3DFeaturePyramid
from autoware_ml.models.multi.sparse4d.export import fuse_export_stages
from autoware_ml.models.multi.sparse4d.lidar_stages import SparseStage
from autoware_ml.models.multi.sparse4d.model import (
    AttachedHeadLosses,
    Detection3DLosses,
    Sparse4DModel,
)
from autoware_ml.models.detection3d.heads.sparse4d.trackers.temporal_state import (
    TemporalStateInputs,
)
from autoware_ml.models.sparsedrive.motion_head import (
    MOTION_DETECTION_OUTPUT_NAMES,
    MOTION_MAP_INPUT_NAMES,
    MotionHead,
    MotionHeadExportModule,
    check_motion_head,
    decode_motion_outputs,
    motion_deployment_inputs,
    motion_eval_frames,
    motion_forward,
    motion_loss,
)
from autoware_ml.models.sparsedrive.online_map_head import (
    ONLINE_MAP_HEAD_GRAPH,
    ONLINE_MAP_POLYLINE_OUTPUT_NAMES,
    ONLINE_MAP_STATE_INPUT_NAMES,
    ONLINE_MAP_STATE_OUTPUT_NAMES,
    OnlineMapHead,
    check_online_map_head,
    last_layer_map_context,
    online_map_context,
    online_map_deployment_inputs,
    online_map_eval_frames,
    online_map_forward,
    online_map_loss,
)


class SparseDriveModel(Sparse4DModel):
    """Sparse4D model with an optional motion head and an optional online map head.

    The motion head reads the last layer queries of the detection head and adds its loss, its
    eval frames and its export graph. Without either head the model is the Sparse4D model. The map
    head samples the fused stages of the detection head and its queries are the map the motion
    head attends to, so a motion head with map keys needs a map head.
    """

    def __init__(
        self,
        motion_head: MotionHead | None = None,
        motion_loss_weight: float = 1.0,
        motion_eval_queries: int = 300,
        online_map_head: OnlineMapHead | None = None,
        online_map_loss_weight: float = 1.0,
        online_map_supervised: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the SparseDrive model.

        Args:
            motion_head: Motion head reading the detection queries, None detects and segments
                only.
            motion_loss_weight: Weight of the motion loss term.
            motion_eval_queries: Most confident detection queries whose trajectories the model
                decodes per frame, the agents the motion metrics score.
            online_map_head: Map head over the fused stages, None predicts no map. A motion head
                with map keys reads its queries.
            online_map_loss_weight: Weight of the map loss term.
            online_map_supervised: Whether the batches carry the map elements of the map loss and
                metrics. Without them the map head only predicts.
            **kwargs: Arguments of :class:`Sparse4DModel`.

        Raises:
            ValueError: If the motion head has anchors of other classes than the detection head or
                reads a map no map head predicts, or the map head is of another width.
        """
        super().__init__(**kwargs)
        if motion_head is not None:
            check_motion_head(motion_head, self.bbox_head)
        self.motion_head = motion_head
        self.motion_loss_weight = float(motion_loss_weight)
        self.motion_eval_queries = motion_eval_queries
        check_online_map_head(online_map_head, motion_head, self.bbox_head)
        self.online_map_head = online_map_head
        self.online_map_loss_weight = float(online_map_loss_weight)
        self.online_map_supervised = online_map_supervised

    def build_optimizer_groups(self) -> Mapping[str, Sequence[torch.nn.Parameter]]:
        """Group the Sparse4D parameters and those of every attached head apart."""
        groups = dict(super().build_optimizer_groups())
        if self.motion_head is not None:
            groups["motion_head"] = [p for p in self.motion_head.parameters() if p.requires_grad]
        if self.online_map_head is not None:
            groups["online_map_head"] = [
                p for p in self.online_map_head.parameters() if p.requires_grad
            ]
        return groups

    def reset_streams(self) -> None:
        """Forget the temporal state of every lane, so the next frame of a lane starts a stream."""
        super().reset_streams()
        if self.motion_head is not None:
            self.motion_head.reset()
        if self.online_map_head is not None:
            self.online_map_head.reset()

    def attached_head_outputs(
        self,
        stages: Sequence[SparseStage],
        det3d_outputs: Sparse4DHeadOutputs,
        multi_task_batch_inputs: ModelBatchInputs,
    ) -> dict[str, Any]:
        """Run the map head on the fused stages and the motion head on the detection queries.

        Args:
            stages: Fused stages the detection head sampled.
            det3d_outputs: Outputs of the detection head.
            multi_task_batch_inputs: Model inputs with the voxels, the frame metadata and the
                detection ground truth.

        Returns:
            The map and the motion outputs of the attached heads, None for a head not attached.
        """
        online_map_outputs = None
        motion_outputs = None
        if self.online_map_head is not None:
            online_map_outputs = online_map_forward(
                self.online_map_head, stages, multi_task_batch_inputs
            )
        if self.motion_head is not None:
            map_context = None
            if self.motion_head.num_map_keys > 0:
                map_context = last_layer_map_context(self.online_map_head, online_map_outputs)
            motion_outputs = motion_forward(
                self.motion_head,
                self.bbox_head,
                det3d_outputs,
                multi_task_batch_inputs,
                map_context,
            )
        return {
            "motion_head_outputs": motion_outputs,
            "online_map_head_outputs": online_map_outputs,
        }

    def attached_head_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        multi_task_outputs: ModelOutputs,
        detection: Detection3DLosses,
    ) -> dict[str, AttachedHeadLosses]:
        """Compute the motion and the map losses of the attached heads.

        The motion loss skips the frames the detection loss skips, since its targets follow the
        detection matches. The map loss reads the key frames that pad no lane.

        Raises:
            ValueError: If a motion head is attached and the batch carries no futures, or a
                supervised map head is attached and the batch carries no map elements.
        """
        losses: dict[str, AttachedHeadLosses] = {}
        if self.motion_head is not None:
            losses["motion"] = AttachedHeadLosses(
                self.motion_loss_weight,
                motion_loss(
                    self.motion_head,
                    multi_task_batch_inputs,
                    multi_task_outputs.motion(),
                    detection.targets,
                    detection.supervised_mask,
                ),
            )
        if self.online_map_head is not None and self.online_map_supervised:
            losses["online_map"] = AttachedHeadLosses(
                self.online_map_loss_weight,
                online_map_loss(
                    self.online_map_head, multi_task_batch_inputs, multi_task_outputs.online_map()
                ),
            )
        return losses

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode the Sparse4D predictions and the trajectories and map elements of the attached
        heads.

        Args:
            multi_task_batch_inputs: Model inputs the outputs were computed from.
            outputs: Raw outputs returned by :meth:`forward`.

        Returns:
            The boxes, the point labels, the trajectories and the map elements of every sample.
        """
        predictions = super().decode_outputs(multi_task_batch_inputs, outputs)
        update = {}
        if self.motion_head is not None:
            update["motion_predictions"] = decode_motion_outputs(
                self.bbox_head, outputs, self.motion_eval_queries
            )
        if self.online_map_head is not None:
            update["online_map_predictions"] = self.online_map_head.decode_outputs(
                outputs.online_map()
            )
        return predictions.model_copy(update=update)

    def build_eval_output(
        self, batch: ModelBatchInputs, predictions: ModelPredictions
    ) -> EvalOutput:
        """Produce the Sparse4D eval data and the motion and map eval data.

        Args:
            batch: Model inputs of the evaluation step.
            predictions: Predictions :meth:`decode_outputs` gave for the batch.

        Returns:
            The eval output of the detection and the segmentation suites, and of the motion and
            the online map suites of the attached heads.
        """
        eval_output = super().build_eval_output(batch, predictions)
        detection = eval_output.detection3d
        motion = None
        if self.motion_head is not None:
            motion = MotionEvalOutput(
                frames=motion_eval_frames(
                    self.motion_head, batch, predictions.motion_predictions, detection
                )
            )
        online_map = None
        if self.online_map_head is not None and self.online_map_supervised:
            online_map = OnlineMapEvalOutput(
                frames=online_map_eval_frames(batch, predictions.online_map_predictions, detection)
            )
        return eval_output.model_copy(update={"motion": motion, "online_map": online_map})

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare the Sparse4D graphs and, with the attached heads, ``online_map_head`` and
        ``motion_head``.

        The detection graph then also returns the query features the motion graph reads, and the
        motion graph shares the anchor encoder of the detection head. The map graph samples the
        stages of the detection graph and returns the polylines, and the map context when the
        motion graph reads it.

        Returns:
            The graphs in that order, the model outputs are the seg head's, then the det head's,
            then the map head's and the motion head's.
        """
        graphs = super().deployment_graphs()
        if self.online_map_head is not None:
            online_map_head = OnlineMapHeadExportModule(
                self.det_fusion,
                self.online_map_head,
                self.motion_head is not None and self.motion_head.num_map_keys > 0,
                len(self.encoder.stride) + 1,
            )
            graphs = (*graphs, online_map_head.build_deployment_graph())
        if self.motion_head is None:
            return graphs
        motion_head = MotionHeadExportModule(self.motion_head, self.bbox_head)
        return (*graphs, motion_head.build_deployment_graph())

    def deployment_inputs(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> dict[str, GraphTensor]:
        """Add the empty state of the attached heads to the Sparse4D inputs of the first frame of
        a stream."""
        tensors = super().deployment_inputs(multi_task_batch_inputs)
        device = tensors["voxels"].device
        if self.motion_head is not None:
            tensors.update(motion_deployment_inputs(self.motion_head, self.bbox_head, device))
        if self.online_map_head is not None:
            tensors.update(online_map_deployment_inputs(self.online_map_head, device))
        return tensors

    def det3d_export_output_names(self) -> tuple[str, ...]:
        """Frame outputs of the detection graph, with the query features a motion head reads."""
        names = super().det3d_export_output_names()
        if self.motion_head is None:
            return names
        return (*names, *MOTION_DETECTION_OUTPUT_NAMES)


class OnlineMapHeadExportModule(nn.Module):
    """Export-only online map head consuming the encoder stages the pyramid fuses.

    The graph inputs are those of the det graph with the state of the map bank, the outputs the
    polylines with their class logits, the context the motion graph attends to when it reads the
    map, and the next map state.
    """

    def __init__(
        self,
        det_fusion: PTv3Det3DFeaturePyramid,
        online_map_head: OnlineMapHead,
        export_context: bool,
        stage_count: int,
    ) -> None:
        """Initialize the export-only map head module.

        Args:
            det_fusion: Detection feature pyramid (copied internally).
            online_map_head: Export-ready map head.
            export_context: Whether the graph also returns the map context of the motion graph.
            stage_count: Number of encoder stages, the input level included.
        """
        super().__init__()
        self.det_fusion = deepcopy(det_fusion).eval()
        self.online_map_head = online_map_head
        self.export_context = export_context
        self.stage_count = stage_count
        self.finest_stage = stage_count - det_fusion.num_stages

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``online_map_head`` graph.

        Returns:
            The graph from the fused stages and the map state of the last frame to the polylines,
            the map context and the next map state.
        """
        context = MOTION_MAP_INPUT_NAMES if self.export_context else ()
        return DeploymentGraph(
            ONLINE_MAP_HEAD_GRAPH,
            module=self,
            input_names=(
                *det3d_head_export_input_names(self.stage_count, self.finest_stage),
                *ONLINE_MAP_STATE_INPUT_NAMES,
            ),
            output_names=(
                *ONLINE_MAP_POLYLINE_OUTPUT_NAMES,
                *context,
                *ONLINE_MAP_STATE_OUTPUT_NAMES,
            ),
            onnx_dynamic_axes=det3d_head_export_dynamic_axes(self.stage_count, self.finest_stage),
        )

    def forward(
        self, *inputs: Shaped[torch.Tensor, "..."]
    ) -> tuple[Shaped[torch.Tensor, "..."], ...]:
        """Decode the map queries of one frame with the map state of the last one.

        Args:
            *inputs: Stage features, pooling clusters, voxel coordinates and the map state.

        Returns:
            The polylines, the map context when exported and the next map state.
        """
        with torch.autocast(inputs[0].device.type, dtype=torch.bfloat16):
            fused = fuse_export_stages(self.det_fusion, inputs)
            frame = self.online_map_head.forward_temporal_export(
                fused.stages, TemporalStateInputs(*fused.rest)
            )
            context = ()
            if self.export_context:
                context = online_map_context(
                    self.online_map_head.anchor_encoder,
                    frame.instance_feature,
                    frame.prediction,
                    frame.classification,
                )
        return (
            frame.classification,
            frame.prediction,
            *context,
            frame.temp_instance_feature_out,
            frame.temp_anchor_out,
            frame.temp_confidence_out,
        )
