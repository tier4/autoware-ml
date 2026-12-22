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

"""Shared eval-output builder for the 3D segmentation suites.

Both segmentation suites consume one contract, a
:class:`~autoware_ml.metrics.eval_output.Segmentation3DEvalOutput` with one frame per
sample carrying that frame's points (coordinates, predicted and target labels, per-class
scores), the per-frame metadata the configured filters need and, for the cross-task
partial detection metric, the frame's detection ground truth boxes.

Metadata and boxes are copied from the batch when the dataset supplies them. A filter or
metric that needs a missing part fails loud through the suite's requirements, so absence
is never silent.
"""

from __future__ import annotations

import torch

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.eval_output import Segmentation3DEvalFrame, Segmentation3DEvalOutput


def segmentation3d_eval_output(
    predictions: ModelPredictions, batch_inputs: ModelBatchInputs
) -> Segmentation3DEvalOutput:
    """Pair the point predictions of a batch with its labels for the segmentation suites.

    Args:
        predictions: Decoded predictions of the batch. Row ``i`` of the segmentation labels
            and probabilities is for the ``i``-th point their ``point_mask`` selects.
        batch_inputs: Batch inputs holding the points and their labels.

    Returns:
        One frame per sample of the batch, with the predicted points of the sample.

    Raises:
        ValueError: If the predictions carry no 3D segmentation, or the batch no point cloud
            or no segmentation labels.
        IndexError: If the point mask of the predictions has not one entry per point of the
            batch.
    """
    segmentation3d = predictions.segmentation3d_predictions
    if segmentation3d is None:
        raise ValueError("The segmentation eval output requires 3D segmentation predictions.")
    gt_batch = batch_inputs.multi_task_gt_batch
    point_batch = gt_batch.point_cloud_gt_batch
    label_batch = gt_batch.segmentation3d_gt_batch
    if point_batch is None or label_batch is None:
        raise ValueError(
            "The segmentation eval output requires the points of the batch and their labels."
        )
    mask = segmentation3d.point_mask
    return segmentation3d_frames_eval_output(
        coord=point_batch.points[mask, :3],
        pred_labels=segmentation3d.pred_labels,
        target_labels=label_batch.gt_semantic_masks.long()[mask],
        scores=segmentation3d.pred_probs,
        frame_ids=point_batch.batch_indices.long()[mask],
        num_frames=point_batch.batch_size,
        batch_inputs=batch_inputs,
    )


def segmentation3d_frames_eval_output(
    coord: torch.Tensor,
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    scores: torch.Tensor,
    frame_ids: torch.Tensor,
    num_frames: int,
    batch_inputs: ModelBatchInputs,
) -> Segmentation3DEvalOutput:
    """Split batch-concatenated per-point tensors into one frame per sample.

    Args:
        coord: ``(N, 3+)`` point coordinates (base_link).
        pred_labels: ``(N,)`` predicted class per point.
        target_labels: ``(N,)`` ground-truth class per point.
        scores: ``(N, C)`` softmax probabilities per point.
        frame_ids: ``(N,)`` frame index of every point.
        num_frames: Number of frames in the batch.
        batch_inputs: Model inputs of the batch. The frame metadata (ego pose, scene token,
            lanelet map path) and the detection ground truth are attached to each frame when
            the batch carries them.

    Returns:
        The frames of the batch.
    """
    gt_batch = batch_inputs.multi_task_gt_batch
    frame_meta_batch = gt_batch.frame_meta_batch
    if frame_meta_batch is not None and frame_meta_batch.ego2globals.shape[0] != num_frames:
        raise ValueError(
            f"The frame metadata carries {frame_meta_batch.ego2globals.shape[0]} ego2global "
            f"entries for {num_frames} frames, per-frame metadata must align one-to-one or "
            "points get another frame's context."
        )
    gt_boxes = None
    gt_box_labels = None
    if gt_batch.detection3d_gt_batch is not None:
        gt_boxes = gt_batch.detection3d_gt_batch.valid_bboxes_3d()
        gt_box_labels = gt_batch.detection3d_gt_batch.valid_labels_3d()
        if len(gt_boxes) != num_frames:
            raise ValueError(
                f"The detection ground truth holds {len(gt_boxes)} samples for {num_frames} "
                "frames, per-frame boxes must align one-to-one."
            )
    for name, tensor in (
        ("coord", coord),
        ("pred_labels", pred_labels),
        ("target_labels", target_labels),
        ("scores", scores),
    ):
        if tensor.shape[0] != frame_ids.numel():
            raise ValueError(
                f"{name} carries {tensor.shape[0]} rows for {frame_ids.numel()} frame ids, "
                "every per-point array must describe the same points."
            )
    # frame_ids are the batch indices of the concatenated points, so they are non-decreasing.
    # One split then replaces a full O(frames x N) equality scan per frame.
    if frame_ids.numel() and not bool((frame_ids[1:] >= frame_ids[:-1]).all()):
        raise ValueError("frame_ids must be non-decreasing (per-frame point blocks).")
    if frame_ids.numel() and int(frame_ids.max()) >= num_frames:
        raise ValueError(
            f"frame_ids reach {int(frame_ids.max())} for {num_frames} frames, a malformed "
            "offset would silently drop the trailing frames' points."
        )
    counts = torch.bincount(frame_ids, minlength=num_frames).tolist()
    coord_split = torch.split(coord, counts)
    pred_split = torch.split(pred_labels, counts)
    target_split = torch.split(target_labels, counts)
    scores_split = torch.split(scores, counts)

    # A sample padding a streaming lane or lying between key frames keeps its frame, the suites
    # leave it out.
    padding = gt_batch.padding_mask.tolist()
    key_frames = gt_batch.key_frame_mask().tolist()
    return Segmentation3DEvalOutput(
        frames=tuple(
            Segmentation3DEvalFrame(
                coord=coord_split[index],
                pred=pred_split[index],
                target=target_split[index],
                scores=scores_split[index],
                is_padding=bool(padding[index]),
                key_frame=bool(key_frames[index]),
                frame_meta=None if frame_meta_batch is None else frame_meta_batch.sample(index),
                gt_boxes=None if gt_boxes is None else gt_boxes[index],
                gt_box_labels=None if gt_box_labels is None else gt_box_labels[index],
            )
            for index in range(num_frames)
        )
    )
