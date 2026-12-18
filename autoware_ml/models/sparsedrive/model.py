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

"""SparseDrive model: the Sparse4D model with the SparseDrive agent motion head attached on
demand.

The motion graph carries the history of the motion head through its inputs and outputs, as the
detection graph carries the instance bank state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from jaxtyping import Float

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.deployment.graphs import DeploymentGraph, GraphTensor
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.motion.eval_output import MotionEvalOutput
from autoware_ml.models.sparse4d.model import Sparse4DModel
from autoware_ml.models.sparsedrive.motion_head import (
    MOTION_DETECTION_OUTPUT_NAMES,
    MotionHead,
    MotionHeadExportModule,
    check_motion_head,
    motion_deployment_inputs,
    motion_eval_frames,
    motion_forward,
    motion_loss,
)


class SparseDriveModel(Sparse4DModel):
    """Sparse4D model with an optional motion head.

    The motion head reads the last layer queries of the detection head and adds its loss, its
    eval frames and its export graph. Without it the model is the Sparse4D model.
    """

    def __init__(
        self,
        motion_head: MotionHead | None = None,
        motion_loss_weight: float = 1.0,
        motion_eval_queries: int = 300,
        **kwargs: Any,
    ) -> None:
        """Initialize the SparseDrive model.

        Args:
            motion_head: Motion head reading the detection queries, None detects and segments
                only.
            motion_loss_weight: Weight of the motion loss term.
            motion_eval_queries: Most confident detection queries whose trajectories the motion
                metrics read per frame.
            **kwargs: Arguments of :class:`Sparse4DModel`.

        Raises:
            ValueError: If the motion head has anchors of other classes than the detection head.
        """
        super().__init__(**kwargs)
        if motion_head is not None:
            check_motion_head(motion_head, self.bbox_head)
        self.motion_head = motion_head
        self.motion_loss_weight = float(motion_loss_weight)
        self.motion_eval_queries = motion_eval_queries

    def build_optimizer_groups(self) -> Mapping[str, Sequence[torch.nn.Parameter]]:
        """Group the Sparse4D parameters and the motion head parameters apart."""
        groups = dict(super().build_optimizer_groups())
        if self.motion_head is not None:
            groups["motion_head"] = [p for p in self.motion_head.parameters() if p.requires_grad]
        return groups

    def reset_streams(self) -> None:
        """Forget the temporal state of every lane, so the next frame of a lane starts a stream."""
        super().reset_streams()
        if self.motion_head is not None:
            self.motion_head.reset()

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run the Sparse4D model and the motion head on its detection queries.

        Args:
            multi_task_batch_inputs: Model inputs with the voxels, the frame metadata and the
                detection ground truth.

        Returns:
            The Sparse4D outputs and the motion outputs when a motion head is attached.
        """
        outputs = super().forward(multi_task_batch_inputs)
        if self.motion_head is None:
            return outputs
        motion_outputs = motion_forward(
            self.motion_head,
            self.bbox_head,
            outputs.detection3d().sparse4d_head(),
            multi_task_batch_inputs,
        )
        return outputs.model_copy(update={"motion_head_outputs": motion_outputs})

    def compute_metrics(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        multi_task_outputs: ModelOutputs,
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the segmentation, detection and, with a motion head, motion losses.

        The motion loss skips the frames the detection loss skips, since its targets follow the
        detection matches.

        Raises:
            ValueError: If a motion head is attached and the batch carries no futures.
        """
        losses = self.detection_segmentation_metrics(multi_task_batch_inputs, multi_task_outputs)
        metrics = losses.metrics
        if self.motion_head is not None:
            motion_metrics = motion_loss(
                self.motion_head,
                multi_task_batch_inputs,
                multi_task_outputs.motion(),
                losses.det3d_targets,
                losses.det3d_mask,
            )
            weighted_motion_loss = self.motion_loss_weight * motion_metrics["loss"]
            metrics["weighted_motion_loss"] = weighted_motion_loss
            metrics["loss"] = metrics["loss"] + weighted_motion_loss
            metrics.update({f"motion_{name}": value for name, value in motion_metrics.items()})
        self.log_step_metrics(metrics, multi_task_batch_inputs)
        return metrics

    def build_eval_output(self, batch: ModelBatchInputs, outputs: ModelOutputs) -> EvalOutput:
        """Produce the Sparse4D eval data and the motion eval data.

        Args:
            batch: Model inputs of the evaluation step.
            outputs: Raw head outputs returned by :meth:`forward`.

        Returns:
            The eval output of the detection and the segmentation suites, and of the motion
            suites when a motion head is attached.
        """
        eval_output = super().build_eval_output(batch, outputs)
        if self.motion_head is None:
            return eval_output
        frames = motion_eval_frames(
            self.motion_head,
            self.bbox_head,
            batch,
            outputs,
            eval_output.detection3d,
            self.motion_eval_queries,
        )
        return eval_output.model_copy(update={"motion": MotionEvalOutput(frames=frames)})

    def deployment_graphs(self) -> Sequence[DeploymentGraph]:
        """Declare the Sparse4D graphs and, with a motion head, ``motion_head``.

        The detection graph then also returns the query features the motion graph reads, and the
        motion graph shares the anchor encoder of the detection head.

        Returns:
            The graphs in that order, the model outputs are the seg head's, then the det head's,
            then the motion head's.
        """
        graphs = super().deployment_graphs()
        if self.motion_head is None:
            return graphs
        motion_head = MotionHeadExportModule(self.motion_head, self.bbox_head)
        return (*graphs, motion_head.build_deployment_graph())

    def _deployment_inputs(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> dict[str, GraphTensor]:
        """Add the empty motion history to the Sparse4D inputs of the first frame of a stream."""
        tensors = super()._deployment_inputs(multi_task_batch_inputs)
        if self.motion_head is not None:
            device = tensors["voxels"].device
            tensors.update(motion_deployment_inputs(self.motion_head, self.bbox_head, device))
        return tensors

    def det3d_export_output_names(self) -> tuple[str, ...]:
        """Frame outputs of the detection graph, with the query features a motion head reads."""
        names = super().det3d_export_output_names()
        if self.motion_head is None:
            return names
        return (*names, *MOTION_DETECTION_OUTPUT_NAMES)
