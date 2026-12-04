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

"""Packing of the TransFusion head outputs into the runtime detection interface, and back."""

from jaxtyping import Float, Float32, Int64
import torch
import torch.nn.functional as F

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    TransFusionHeadOutputs,
)
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.models.detection3d.heads.transfusions.transfusion_head import TransFusionHead


def export_detection3d_outputs(
    head: TransFusionHead, outputs: TransFusionHeadOutputs
) -> tuple[
    Float32[torch.Tensor, "10 num_proposals"],
    Float32[torch.Tensor, " num_proposals"],
    Float32[torch.Tensor, " num_proposals"],
]:
    """Pack raw head outputs into the runtime detection interface.

    The runtime consumes the raw regression channels and decodes them with
    its own parameters, so no metric-space decoding happens in the graph.

    Args:
        head: TransFusion detection head producing the output dictionary.
        outputs: Raw prediction tensors from the head forward pass.

    Returns:
        Tuple of ``bbox_pred`` with the concatenated regression channels of
        shape ``(10, num_proposals)``, ``score`` of shape ``(num_proposals,)``,
        and ``label_pred`` of shape ``(num_proposals,)``.
    """
    num_proposals = head.num_proposals
    if outputs.separate_head_outputs is None:
        raise ValueError("BEVFusion export requires separate head outputs.")

    separate_head_outputs = outputs.separate_head_outputs
    if separate_head_outputs.vel is None:
        raise ValueError("BEVFusion export requires a velocity branch in the detection head.")

    # The per-proposal class heatmap of the prediction heads, not the dense BEV heatmap. An
    # auxiliary head concatenates every decoder layer along the proposal axis, so only the trailing
    # ``num_proposals`` columns belonging to the last layer are exported.
    query_labels = outputs.query_labels
    heatmap = separate_head_outputs.heatmap[..., -num_proposals:].sigmoid()
    one_hot = (
        F.one_hot(query_labels, num_classes=head.num_classes).permute(0, 2, 1).to(heatmap.dtype)
    )
    score = (heatmap * outputs.query_heatmap_score * one_hot)[0].max(dim=0).values

    bbox_pred = torch.cat(
        [
            separate_head_outputs.center[0, :, -num_proposals:],
            separate_head_outputs.height[0, :, -num_proposals:],
            separate_head_outputs.dim[0, :, -num_proposals:],
            separate_head_outputs.rot[0, :, -num_proposals:],
            separate_head_outputs.vel[0, :, -num_proposals:],
        ],
        dim=0,
    )
    return bbox_pred, score, query_labels[0]


def decode_exported_detection3d_outputs(
    head: TransFusionHead,
    bbox_pred: Float[torch.Tensor, "10 num_proposals"],
    score: Float[torch.Tensor, " num_proposals"],
    label_pred: Int64[torch.Tensor, " num_proposals"],
) -> ModelPredictions:
    """Decode what :func:`export_detection3d_outputs` packed into the final detections.

    The packed score is the proposal's score for its label, so it goes back into the
    per-class scores the head post-processes, zero for every other class.

    Args:
        head: TransFusion detection head whose post-processing decodes the proposals.
        bbox_pred: The concatenated regression channels of one sample, in any float precision.
        score: The score of every proposal, in any float precision.
        label_pred: The class of every proposal.

    Returns:
        The detections of the sample, as :meth:`TransFusionHead.decode_outputs` gives them
        for the head outputs the tensors were packed from.
    """
    # An fp16 engine may hand over half precision; the boxes decode in float32, as
    # TransFusionHead.decode_outputs() decodes them.
    bbox_pred, score = bbox_pred.float(), score.float()
    num_proposals = score.shape[0]
    batch_scores = score.new_zeros((1, head.num_classes, num_proposals))
    batch_scores[0, label_pred, torch.arange(num_proposals, device=score.device)] = score
    centers, heights, dims, rots, vels = bbox_pred.unsqueeze(0).split([2, 1, 3, 2, 2], dim=1)
    return head.decode_proposals(
        batch_scores=batch_scores, rots=rots, dims=dims, centers=centers, heights=heights, vels=vels
    )
