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

"""Unit tests for the PTv3 joint det3d_seg3d model's supervision masking and fusion."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.detection3d.head_outputs import Detection3DHeadOutputs
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.models.detection3d.ptv3 import PTv3Det3DFeatureFusion
from autoware_ml.models.detection3d.tests.head_output_fixtures import build_transfusion_outputs
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    build_bev_neck,
    build_ptv3_encoder,
    build_seg3d_head,
)
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.multi.ptv3_det3d_seg3d import PTv3Det3DSeg3DModel
from autoware_ml.models.segmentation3d.encoders.voxel import SweepSplitVoxelFeatureEncoder
from autoware_ml.models.segmentation3d.heads.ptv3 import current_frame_mask
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_detection3d_gt_batch,
    build_point_cloud_batch,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.utils.point_cloud.structures import Point


def _make_masking_model(recorded_calls: list) -> SimpleNamespace:
    """Build a duck-typed det3d_seg3d model recording bbox_head.loss inputs."""

    def bbox_loss(outputs, gt_bboxes_3d, gt_labels_3d, gt_valid_bboxes, gt_annotated_class_masks):
        det3d_outputs = outputs.transfusion_head_outputs
        recorded_calls.append((det3d_outputs, gt_bboxes_3d, gt_labels_3d))
        return {"loss": det3d_outputs.separate_head_outputs.heatmap.sum() * 0.0 + 1.0}

    def seg3d_loss(seg3d_logits, segment, weights):
        zero = seg3d_logits.sum() * 0.0
        return {"loss_ce": zero, "loss_lovasz": zero, "loss": zero}

    return SimpleNamespace(
        seg3d_head=SimpleNamespace(
            loss=seg3d_loss, ignore_index=-1, training=False, mixed_voxel_weight=0.0, num_sets=0
        ),
        bbox_head=SimpleNamespace(loss=bbox_loss),
        partial_annotations=None,
        segmentation3d_loss_weight=1.0,
        detection3d_loss_weight=1.0,
        _detection3d_gt_batch=PTv3Det3DSeg3DModel._detection3d_gt_batch,
        _detection3d_frame_mask=PTv3Det3DSeg3DModel._detection3d_frame_mask,
        _mask_list=PTv3Det3DSeg3DModel._mask_list,
    )


def _make_inputs(has_boxes: list[bool]) -> ModelBatchInputs:
    """Detection supervision is carried by the ground truth itself: frames
    without boxes are detection-unsupervised. Every frame carries two points
    that map to their own voxels."""
    num_frames = len(has_boxes)
    num_points = 2 * num_frames
    point_cloud = build_point_cloud_batch(
        [torch.zeros((2, 5), dtype=torch.float32) for _ in range(num_frames)],
        timestamp_difference_dim=4,
    )
    detection = build_detection3d_gt_batch(
        [
            torch.full((1, 9), float(index)) if with_boxes else torch.zeros((0, 9))
            for index, with_boxes in enumerate(has_boxes)
        ],
        [
            torch.tensor([index]) if with_boxes else torch.zeros((0,), dtype=torch.long)
            for index, with_boxes in enumerate(has_boxes)
        ],
    )
    labels = Segmentation3DGTBatch(
        gt_semantic_masks=torch.tensor([0, 1] * num_frames, dtype=torch.int64),
        batch_indices=point_cloud.batch_indices,
    )
    voxels = VoxelsData(
        voxels=torch.zeros((num_points, 1, 5), dtype=torch.float32),
        coords=torch.zeros((num_points, 3), dtype=torch.int32),
        num_points=torch.ones(num_points, dtype=torch.int32),
        batch_indices=point_cloud.batch_indices,
        point_voxel_indices=torch.arange(num_points, dtype=torch.long),
        num_dropped_voxels=torch.tensor(0),
    )
    return build_batch_inputs(
        point_cloud=point_cloud, detection=detection, segmentation=labels, voxels=voxels
    )


def _make_outputs(batch_size: int) -> ModelOutputs:
    det3d_outputs = build_transfusion_outputs(
        {
            name: torch.randn(batch_size, channels, 8, requires_grad=True)
            for name, channels in (
                ("heatmap", 2),
                ("center", 2),
                ("height", 1),
                ("dim", 3),
                ("rot", 2),
            )
        }
    )
    return ModelOutputs(
        detection3d_head_outputs=Detection3DHeadOutputs(
            center_head_outputs=None, transfusion_head_outputs=det3d_outputs
        ),
        segmentation3d_head_outputs=Segmentation3DHeadOutputs(
            logits=torch.randn(4, 3, requires_grad=True)
        ),
    )


def test_compute_metrics_masks_detection3d_loss_to_frames_with_boxes() -> None:
    recorded_calls: list = []
    model = _make_masking_model(recorded_calls)
    batch = _make_inputs([True, False])
    outputs = _make_outputs(batch_size=2)

    metrics = PTv3Det3DSeg3DModel.compute_metrics(model, batch, outputs)

    assert len(recorded_calls) == 1
    det3d_outputs, gt_boxes, gt_labels = recorded_calls[0]
    heatmap = det3d_outputs.separate_head_outputs.heatmap
    assert heatmap.shape[0] == 1
    reference = outputs.detection3d().transfusion_head().separate_head_outputs.heatmap
    assert torch.equal(heatmap[0], reference[0])
    assert len(gt_boxes) == 1 and float(gt_boxes[0][0, 0]) == 0.0
    assert len(gt_labels) == 1
    assert "det3d_loss" in metrics and "loss" in metrics


def test_compute_metrics_keeps_every_frame_when_all_have_boxes() -> None:
    recorded_calls: list = []
    model = _make_masking_model(recorded_calls)
    batch = _make_inputs([True, True])
    outputs = _make_outputs(batch_size=2)

    PTv3Det3DSeg3DModel.compute_metrics(model, batch, outputs)

    det3d_outputs, gt_boxes, _ = recorded_calls[0]
    assert torch.equal(
        det3d_outputs.separate_head_outputs.heatmap,
        outputs.detection3d().transfusion_head().separate_head_outputs.heatmap,
    )
    assert len(gt_boxes) == 2


def test_compute_metrics_keeps_det3d_branch_in_graph_without_supervised_frames() -> None:
    recorded_calls: list = []
    model = _make_masking_model(recorded_calls)
    batch = _make_inputs([False, False])
    outputs = _make_outputs(batch_size=2)

    metrics = PTv3Det3DSeg3DModel.compute_metrics(model, batch, outputs)

    assert not recorded_calls
    assert float(metrics["det3d_loss"].detach()) == 0.0
    # The zero detection loss must stay connected to the detection outputs so
    # DDP reducers see gradients (of zero) for every detection parameter.
    assert metrics["det3d_loss"].grad_fn is not None
    assert float(metrics["loss"].detach()) == 0.0


class _IndexedBBoxHead(nn.Module):
    """A detection head that decodes two boxes per sample, filled with the index of the sample."""

    def decode_outputs(self, outputs: Detection3DHeadOutputs) -> ModelPredictions:
        """Give every sample of the head outputs its two boxes.

        Args:
            outputs: Head outputs, read for the number of samples only.

        Returns:
            The boxes of every sample, all of class 0.
        """
        num_samples = outputs.transfusion_head().separate_head_outputs.heatmap.shape[0]
        return ModelPredictions(
            detection3d_predictions=[
                Detection3DSamplePredictions(
                    bboxes_3d=torch.full((2, 9), float(index)),
                    scores_3d=torch.full((2,), float(index)),
                    labels_3d=torch.zeros(2, dtype=torch.long),
                )
                for index in range(num_samples)
            ]
        )


def _make_eval_model() -> PTv3Det3DSeg3DModel:
    """Build the joint model with a detection head whose boxes are known.

    Returns:
        The model on the CPU.
    """
    return PTv3Det3DSeg3DModel(
        encoder=build_ptv3_encoder(),
        voxel_encoder=SweepSplitVoxelFeatureEncoder(),
        seg3d_head=build_seg3d_head(),
        bev_neck=build_bev_neck(),
        bbox_head=_IndexedBBoxHead(),
        log_dict_configs=LogDictConfigs(prog_bar=False),
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
    )


def test_build_eval_output_neutralizes_unflagged_frames_keeping_one_entry_per_frame() -> None:
    """Test that a frame without detection annotations keeps its entry, without boxes.

    Torchmetrics syncs a list state with one all_gather per entry, so every rank must contribute
    one entry per frame whatever frames it holds.

    Input: two frames, the second with detection annotations, and two boxes predicted on each.
    Expected: one entry per frame and task, the first without boxes and the second with both.
    Check: the number of entries, and the boxes and scores of both detection entries.
    """
    model = _make_eval_model()
    outputs = _make_outputs(batch_size=2)
    batch = _make_inputs([False, True])

    predictions = model.decode_outputs(batch, outputs)
    eval_out = model.build_eval_output(batch, predictions)

    assert eval_out.segmentation3d is not None and eval_out.detection3d is not None
    assert len(eval_out.segmentation3d.frames) == 2
    frames = eval_out.detection3d.frames
    assert len(frames) == 2
    # Unflagged frame: empty predictions with preserved trailing dims.
    assert frames[0].predictions.bboxes_3d.shape == (0, 9)
    assert frames[0].predictions.scores_3d.shape == (0,)
    # Flagged frame: predictions kept as-is.
    assert frames[1].predictions.bboxes_3d.shape == (2, 9)
    assert float(frames[1].predictions.scores_3d[0]) == 1.0


def test_build_eval_output_without_flagged_frames_keeps_neutral_entries() -> None:
    """Test that a batch without detection annotations still gives one detection entry.

    Input: one frame without detection annotations, and two boxes predicted on it.
    Expected: one segmentation entry, and one detection entry without boxes.
    Check: the number of entries and the shape of the boxes.
    """
    model = _make_eval_model()
    outputs = _make_outputs(batch_size=1)
    batch = _make_inputs([False])

    predictions = model.decode_outputs(batch, outputs)
    eval_out = model.build_eval_output(batch, predictions)

    assert eval_out.segmentation3d is not None and eval_out.detection3d is not None
    assert len(eval_out.segmentation3d.frames) == 1
    (frame,) = eval_out.detection3d.frames
    assert frame.predictions.bboxes_3d.shape == (0, 9)


class TestBuildEvalOutputRequiresBothTasks(unittest.TestCase):
    """The eval output of the joint model needs the predictions of both of its tasks."""

    def test_refuses_predictions_that_miss_a_task(self) -> None:
        """Test that predictions of one task only are refused, whichever task is missing.

        Input: a two-frame batch and the decoded predictions with the segmentation removed,
            then with the detection removed.
        Expected: ValueError naming the two tasks, both times.
        Check: the error message.
        """
        model = _make_eval_model()
        batch = _make_inputs([False, True])
        predictions = model.decode_outputs(batch, _make_outputs(batch_size=2))

        for incomplete in (
            ModelPredictions(detection3d_predictions=predictions.detection3d_predictions),
            ModelPredictions(segmentation3d_predictions=predictions.segmentation3d_predictions),
        ):
            with self.assertRaisesRegex(
                ValueError, "requires the 3D detection and 3D segmentation predictions"
            ):
                model.build_eval_output(batch, incomplete)

    def test_refuses_another_number_of_detection_samples_than_the_batch(self) -> None:
        """Test that detection predictions of another number of samples are not cut short.

        Input: a two-frame batch and predictions that hold the boxes of three samples, then
            of one sample.
        Expected: ValueError, instead of an eval output of the samples both have.
        Check: that both calls raise.
        """
        model = _make_eval_model()
        batch = _make_inputs([False, True])
        predictions = model.decode_outputs(batch, _make_outputs(batch_size=2))
        detection3d = list(predictions.detection3d_predictions)

        for samples in ([*detection3d, detection3d[0]], detection3d[:1]):
            misaligned = predictions.model_copy(update={"detection3d_predictions": samples})
            with self.subTest(num_samples=len(samples)), self.assertRaises(ValueError):
                model.build_eval_output(batch, misaligned)


class TestBuildEvalOutputKeepsThePredictions(unittest.TestCase):
    """The eval output of the joint model is built beside the predictions, not in them."""

    def test_the_boxes_of_an_unannotated_frame_stay_in_the_predictions(self) -> None:
        """Test that emptying the boxes of a frame for the metrics leaves the predictions alone.

        Input: the decoded predictions of two frames with two boxes each, the first frame
            without detection annotation.
        Expected: the metrics read no box of the first frame, the predictions still hold two.
        Check: the number of boxes per frame in the eval output and in the predictions.
        """
        model = _make_eval_model()
        batch = _make_inputs([False, True])
        predictions = model.decode_outputs(batch, _make_outputs(batch_size=2))

        frames = model.build_eval_output(batch, predictions).detection3d.frames

        self.assertEqual([len(frame.predictions.scores_3d) for frame in frames], [0, 2])
        samples = predictions.detection3d_predictions
        self.assertEqual([len(sample.scores_3d) for sample in samples], [2, 2])


def test_seg3d_head_loss_returns_connected_zero_when_all_targets_ignored() -> None:
    """A batch can carry zero seg supervision (e.g. seg-masked det-val frames);
    CE over zero valid targets is nan, so the head must short-circuit to a
    graph-connected zero."""
    head = build_seg3d_head(num_classes=3, dec_depths=(0,))
    logits = torch.randn(5, 3, requires_grad=True)
    all_ignored = torch.full((5,), -1, dtype=torch.long)

    metrics = head.loss(logits, all_ignored, torch.zeros(5))

    assert float(metrics["loss_ce"].detach()) == 0.0
    assert float(metrics["loss"].detach()) == 0.0
    assert metrics["loss"].grad_fn is not None
    # Sanity: valid targets still produce a real loss.
    assert torch.isfinite(head.loss(logits, torch.tensor([0, 1, 2, 0, 1]), torch.ones(5))["loss"])


def test_det3d_feature_fusion_reads_pooling_chain_non_destructively() -> None:
    torch.manual_seed(0)
    fusion = PTv3Det3DFeatureFusion(in_channels=16, skip_channels=8, out_channels=16).eval()
    parent_feat = torch.randn(6, 8)
    parent = Point(
        feat=parent_feat.clone(),
        grid_coord=torch.randint(0, 8, (6, 3)),
        offset=torch.tensor([6], dtype=torch.long),
    )
    deepest = Point(
        feat=torch.randn(3, 16),
        pooling_parent=parent,
        pooling_inverse=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
    )

    fused, grid_coord, offset = fusion(deepest)

    assert fused.shape == (6, 16)
    assert torch.equal(grid_coord, parent.grid_coord)
    assert torch.equal(offset, parent.offset)
    # Nothing popped, nothing mutated: the segmentation decoder still sees the
    # intact chain afterwards.
    assert "pooling_parent" in deepest
    assert "pooling_inverse" in deepest
    assert torch.equal(parent.feat, parent_feat)


def test_current_frame_mask_reads_the_time_lag_column() -> None:
    points = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.1]])

    assert current_frame_mask(points, time_lag_column=4).tolist() == [True, False]


def test_current_frame_mask_keeps_every_point_without_a_time_lag_column() -> None:
    points = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.5]])

    assert current_frame_mask(points, time_lag_column=-1).tolist() == [True, True]
