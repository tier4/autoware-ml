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

"""Export-contract tests for combined PTv3 segmentation+detection export."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.detection3d.head_outputs import Detection3DHeadOutputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.deployment.evaluation.evaluator import evaluate_predictions
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.graphs import GraphTensor, run_deployment_in_torch
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_same_detection3d_predictions,
    assert_same_segmentation3d_predictions,
)
from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.detection3d.tests.head_output_fixtures import (
    build_transfusion_outputs,
    random_transfusion_branches,
)
from autoware_ml.models.tests.batch_inputs_fixtures import (
    build_batch_inputs,
    build_detection3d_gt_batch,
    build_point_cloud_batch,
)
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    CLASS_NAMES,
    build_batch,
    build_bev_neck,
    build_inputs,
    build_preprocessor,
    build_ptv3_encoder,
    build_seg3d_head,
    build_seg3d_model,
    build_trans_model,
    build_transfusion_head,
    whole_level_patch_sizes,
)
from autoware_ml.models.multi.ptv3_det3d_seg3d import PTv3Det3DSeg3DModel
from autoware_ml.models.segmentation3d.encoders.voxel import SweepSplitVoxelFeatureEncoder
from autoware_ml.models.segmentation3d.ptv3_base import (
    DET3D_HEAD_GRAPH,
    ENCODER_GRAPH,
    SEG3D_HEAD_GRAPH,
    seg3d_head_export_input_names,
)
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor, DataPreprocessorModule
from autoware_ml.utils.checkpoints import apply_matching_weights

JOINT_EXPORT_OUTPUT_NAMES = [
    "pred_labels",
    "pred_probs",
    "dense_heatmap",
    "query_heatmap_score",
    "query_labels",
    "heatmap",
    "center",
    "height",
    "dim",
    "rot",
    "vel",
]


class _DummyBBoxHead(torch.nn.Module):
    def decode_outputs(self, outputs: object) -> ModelPredictions:
        del outputs
        return ModelPredictions(
            detection3d_predictions=[
                Detection3DSamplePredictions(
                    bboxes_3d=torch.zeros((0, 9), dtype=torch.float32),
                    scores_3d=torch.zeros((0,), dtype=torch.float32),
                    labels_3d=torch.zeros((0,), dtype=torch.long),
                )
            ]
        )


def _save_segmentation3d_checkpoint(tmp_path: Path) -> Path:
    checkpoint_path = tmp_path / "ptv3_segmentation3d.ckpt"
    torch.save({"state_dict": build_seg3d_model().state_dict()}, checkpoint_path)
    return checkpoint_path


def test_seg3d_head_export_input_names_follow_dec_depths_rule() -> None:
    """The split seg-head contract: base set for depths-0, per-block-stage metadata otherwise."""
    base_names = [
        "point_feat_0",
        "point_feat_1",
        "point_feat_2",
        "point_feat_3",
        "point_feat_4",
        "pooling_cluster_0",
        "pooling_cluster_1",
        "pooling_cluster_2",
        "pooling_cluster_3",
    ]
    assert seg3d_head_export_input_names(5, [0, 0, 0, 0]) == base_names
    assert seg3d_head_export_input_names(5, [0, 0, 1, 1]) == base_names + [
        "serialized_pooling_1_patch_order",
        "serialized_pooling_1_serialized_inverse",
        "serialized_pooling_1_grid_coord",
        "serialized_pooling_2_patch_order",
        "serialized_pooling_2_serialized_inverse",
        "serialized_pooling_2_grid_coord",
    ]
    assert seg3d_head_export_input_names(2, [1]) == [
        "point_feat_0",
        "point_feat_1",
        "pooling_cluster_0",
        "patch_order",
        "serialized_inverse",
        "grid_coord",
    ]
    with pytest.raises(ValueError, match="entries"):
        seg3d_head_export_input_names(5, [0, 0, 0])


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution export tests require CUDA spconv",
)
def test_ptv3_seg3d_split_export_supports_decoder_blocks() -> None:
    """A blocks decoder (dec_depths (1,) at stage 0) exports and runs as a split seg head."""
    model = build_seg3d_model().cuda().eval()
    batch = build_inputs(device=torch.device("cuda"))

    specs = model.build_export_specs(batch)

    # The encoder-only encoder graph never consumes pooling clusters; the
    # tracer would prune them, so the declared interface must not list them.
    assert not any("_cluster" in name for name in specs["ptv3_encoder"].input_names)
    with torch.no_grad():
        encoder_outputs = specs["ptv3_encoder"].module(*specs["ptv3_encoder"].args)
    assert len(encoder_outputs) == 2

    spec = specs["ptv3_seg3d_head"]
    assert spec.input_names == [
        "point_feat_0",
        "point_feat_1",
        "pooling_cluster_0",
        "patch_order",
        "serialized_inverse",
        "grid_coord",
    ]
    assert spec.dynamic_axes["serialized_inverse"] == {1: "num_voxels"}
    assert spec.dynamic_axes["patch_order"] == {1: "padded_voxels"}
    assert spec.dynamic_axes["grid_coord"] == {0: "num_voxels"}

    with torch.no_grad():
        pred_labels, pred_probs = spec.module(*spec.args)

    num_voxels = batch.voxels_data.voxels.shape[0]
    assert pred_labels.shape == (num_voxels,)
    assert pred_probs.shape == (num_voxels, 3)
    assert pred_labels.dtype == torch.long


def test_ptv3_det3d_seg3d_eval_output_scatters_segmentation3d_to_original_points() -> None:
    """Test that every point gets the segmentation prediction of the voxel it lies in.

    Input: four labelled points in two voxels of different classes, and a detection head that
        predicts no box.
    Expected: one segmentation frame with the class of its voxel per point, next to the labels
        and coordinates of the points in their order, and one detection frame.
    Check: the fields of the segmentation frame and the number of detection frames.
    """
    model = _build_det3d_seg3d_model(bbox_head=_DummyBBoxHead())
    det3d_outputs = build_transfusion_outputs(
        {
            name: torch.zeros((1, channels, 8))
            for name, channels in (
                ("heatmap", 2),
                ("center", 2),
                ("height", 1),
                ("dim", 3),
                ("rot", 2),
            )
        }
    )
    outputs = ModelOutputs(
        detection3d_head_outputs=Detection3DHeadOutputs(
            center_head_outputs=None, transfusion_head_outputs=det3d_outputs
        ),
        segmentation3d_head_outputs=Segmentation3DHeadOutputs(
            logits=torch.tensor([[3.0, 0.0], [0.0, 3.0]], dtype=torch.float32)
        ),
    )
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.5, 0.0],
            [1.0, 1.0, 0.0, 0.5, 0.0],
            [2.0, 2.0, 0.0, 0.5, 0.0],
            [3.0, 3.0, 0.0, 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    segment = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    point_cloud = build_point_cloud_batch([points], timestamp_difference_dim=4)
    batch = build_batch_inputs(
        point_cloud=point_cloud,
        detection=build_detection3d_gt_batch(
            [torch.zeros((0, 9), dtype=torch.float32)], [torch.zeros((0,), dtype=torch.long)]
        ),
        segmentation=Segmentation3DGTBatch(
            gt_semantic_masks=segment, batch_indices=point_cloud.batch_indices
        ),
        voxels=VoxelsData(
            voxels=torch.zeros((2, 2, 5), dtype=torch.float32),
            coords=torch.zeros((2, 3), dtype=torch.int32),
            num_points=torch.full((2,), 2, dtype=torch.int32),
            batch_indices=torch.zeros(2, dtype=torch.int32),
            point_voxel_indices=torch.tensor([0, 1, 1, 0], dtype=torch.long),
            num_dropped_voxels=torch.tensor(0),
        ),
    )

    predictions = model.decode_outputs(batch, outputs)
    eval_out = model.build_eval_output(batch, predictions)

    assert eval_out.segmentation3d is not None and eval_out.detection3d is not None
    (frame,) = eval_out.segmentation3d.frames
    assert frame.pred.tolist() == [0, 1, 1, 0]
    assert torch.equal(frame.target, segment)
    assert torch.equal(frame.coord, points[:, :3])
    assert frame.scores is not None and frame.scores.shape == (4, 2)
    assert frame.gt_boxes is not None and frame.gt_boxes.shape == (0, 9)
    assert len(eval_out.detection3d.frames) == 1


def _save_detection3d_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    *,
    drift_encoder: bool = False,
) -> Path:
    state_dict = model.state_dict()
    if drift_encoder:
        state_dict = dict(state_dict)
        key = next(
            key
            for key, value in state_dict.items()
            if key.startswith("encoder.") and torch.is_tensor(value) and value.is_floating_point()
        )
        state_dict[key] = state_dict[key].clone()
        state_dict[key].flatten()[0].add_(1.0)
    torch.save(
        {
            "state_dict": state_dict,
            "autoware_ml_checkpoint_recipe": {
                "type": "ptv3_detection3d",
                "freeze_encoder": True,
            },
        },
        checkpoint_path,
    )
    return checkpoint_path


def _build_det3d_seg3d_model(
    patch_sizes: Sequence[int] = (4, 4),
    bbox_head: torch.nn.Module | None = None,
    preprocessor_modules: Sequence[DataPreprocessorModule] = (),
    metric_suites: Sequence[MetricSuite] = (),
) -> PTv3Det3DSeg3DModel:
    """Return a small joint PTv3 model over the test encoder.

    Args:
        patch_sizes: Attention window of every level, the input level first.
        bbox_head: Detection head of the model, ``None`` for a small TransFusion head.
        preprocessor_modules: Runtime preprocessing of the model, none by default.
        metric_suites: Metric suites of the model, none by default.

    Returns:
        The joint model on the CPU.
    """
    return PTv3Det3DSeg3DModel(
        log_dict_configs=LogDictConfigs(prog_bar=False),
        metric_suites=metric_suites,
        data_preprocessor=DataPreprocessor(preprocessor_modules=preprocessor_modules),
        encoder=build_ptv3_encoder(patch_sizes=patch_sizes),
        voxel_encoder=SweepSplitVoxelFeatureEncoder(),
        seg3d_head=build_seg3d_head(patch_sizes=patch_sizes),
        bev_neck=build_bev_neck(),
        bbox_head=build_transfusion_head() if bbox_head is None else bbox_head,
        grid_size=1.0,
        point_cloud_range=[0.0, 0.0, -2.0, 8.0, 8.0, 2.0],
    )


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution export tests require CUDA spconv",
)
def test_ptv3_det3d_seg3d_deployment_is_the_seg3d_and_det3d_graphs_over_one_encoder(
    tmp_path: Path,
) -> None:
    """Test that the joint model's deployment is the seg3d and det3d graphs over one encoder.

    Input: the joint model loaded with the single-task models' weights, and one batch.
    Expected: three graphs named encoder, seg3d head, det3d head, the det head reading nothing
        the seg head emits; each head's outputs match the single-task model's own deployment.
    Check: the graph names and output names, the deployed outputs against the seg-only and
        det-only deployments, and the derived spec names.
    """
    segmentation3d_checkpoint = _save_segmentation3d_checkpoint(tmp_path)
    detection3d_model = build_trans_model(freeze_encoder=True)
    apply_matching_weights(detection3d_model, (segmentation3d_checkpoint,))
    detection3d_checkpoint = tmp_path / "ptv3_trans_detection3d.ckpt"
    _save_detection3d_checkpoint(detection3d_checkpoint, detection3d_model)
    model = _build_det3d_seg3d_model().cuda()
    apply_matching_weights(
        model,
        (detection3d_checkpoint, segmentation3d_checkpoint),
        map_location=torch.device("cuda"),
        device=torch.device("cuda"),
        set_eval=True,
    )
    seg_model = build_seg3d_model().cuda().eval()
    apply_matching_weights(
        seg_model, (segmentation3d_checkpoint,), map_location=torch.device("cuda")
    )
    detection3d_model = detection3d_model.cuda().eval()

    graphs = {graph.name: graph for graph in model.deployment_declaration().graphs}
    assert set(graphs) == {ENCODER_GRAPH, SEG3D_HEAD_GRAPH, DET3D_HEAD_GRAPH}
    seg_graph, det_graph = graphs[SEG3D_HEAD_GRAPH], graphs[DET3D_HEAD_GRAPH]
    assert seg_graph.output_names == ("pred_labels", "pred_probs")
    assert det_graph.output_names == tuple(JOINT_EXPORT_OUTPUT_NAMES[2:])
    assert not set(det_graph.input_names) & set(seg_graph.output_names)

    batch = build_inputs(device=torch.device("cuda"))
    cuda = torch.device("cuda")
    joint = run_deployment_in_torch(model.deployment_declaration(), batch, cuda)
    assert list(joint) == JOINT_EXPORT_OUTPUT_NAMES
    seg_only = run_deployment_in_torch(seg_model.deployment_declaration(), batch, cuda)
    det_only = run_deployment_in_torch(detection3d_model.deployment_declaration(), batch, cuda)
    assert torch.equal(joint["pred_labels"], seg_only["pred_labels"])
    torch.testing.assert_close(joint["pred_probs"], seg_only["pred_probs"])
    for name in JOINT_EXPORT_OUTPUT_NAMES[2:]:
        torch.testing.assert_close(joint[name], det_only[name], msg=name)

    specs = model.build_export_specs(batch)
    assert set(specs) == set(graphs)
    assert specs[DET3D_HEAD_GRAPH].output_names == JOINT_EXPORT_OUTPUT_NAMES[2:]


def _joint_tensors(outputs: ModelOutputs) -> dict[str, GraphTensor]:
    """Return forward()'s segmentation and detection outputs under the joint graphs' names.

    Args:
        outputs: The outputs of ``forward()``.

    Returns:
        The seg3d head graph's outputs, then the det3d head graph's, by name.
    """
    probs = torch.softmax(outputs.segmentation3d().logits, dim=1)
    det3d_names = JOINT_EXPORT_OUTPUT_NAMES[2:]
    head_outputs = outputs.detection3d().transfusion_head()
    tensors = {"pred_labels": probs.argmax(dim=1), "pred_probs": probs}
    tensors.update(zip(det3d_names, head_outputs.export_tensors(det3d_names)))
    return tensors


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution export tests require CUDA spconv",
)
def test_ptv3_det3d_seg3d_deployment_reproduces_forward() -> None:
    """Test that the joint deployment reproduces forward() for both heads.

    Input: a joint model whose window at every level is that level's voxel count, and one
        batch.
    Expected: every segmentation and detection output of the deployment matches forward()'s
        to 1e-5.
    Check: assert_deployment_reproduces_forward().
    """
    cuda = torch.device("cuda")
    batch = build_inputs(device=cuda)
    model = _build_det3d_seg3d_model(whole_level_patch_sizes(batch)).cuda().eval()
    assert_deployment_reproduces_forward(model, batch, cuda, _joint_tensors, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution tests require CUDA spconv",
)
def test_ptv3_det3d_seg3d_detection3d_outputs_invariant_to_seg3d_head() -> None:
    """The core stage-4 guarantee: with a fixed encoder, changing the seg head
    must not change detection outputs (the det branch taps the encoder only)."""
    torch.manual_seed(0)
    model = _build_det3d_seg3d_model().cuda().eval()
    batch = build_inputs(device=torch.device("cuda"))

    with torch.no_grad():
        reference = model(batch)
        for parameter in model.seg3d_head.parameters():
            parameter.add_(1.0)
        perturbed = model(batch)

    names = ["dense_heatmap", "query_heatmap_score", "query_labels", "heatmap", "center"]
    names += ["height", "dim", "rot", "vel"]
    reference_tensors = reference.detection3d().transfusion_head().export_tensors(names)
    perturbed_tensors = perturbed.detection3d().transfusion_head().export_tensors(names)
    for name, value, perturbed_value in zip(names, reference_tensors, perturbed_tensors):
        assert torch.equal(value, perturbed_value), name
    assert not torch.equal(reference.segmentation3d().logits, perturbed.segmentation3d().logits)


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution tests require CUDA spconv",
)
def test_ptv3_det3d_seg3d_seg3d_logits_invariant_to_det3d_branch_pass() -> None:
    """The BEV neck must read the encoder chain non-destructively: seg logits
    are identical whether or not the detection branch ran first."""
    torch.manual_seed(0)
    model = _build_det3d_seg3d_model().cuda().eval()
    batch = build_inputs(device=torch.device("cuda"))

    with torch.no_grad():
        joint_logits = model(batch).segmentation3d().logits
        point = model.encode_batch(batch)
        seg3d_only_logits = model.seg3d_head(point)

    torch.testing.assert_close(joint_logits, seg3d_only_logits)


class TestJointDeployedPredictions(unittest.TestCase):
    """The outputs of the two deployed heads are decoded and scored as forward()'s are."""

    def setUp(self) -> None:
        """Build the joint model with both metric suites, and random outputs for one batch.

        The outputs are held typed, as ``forward()`` returns them, and under the names of the
        two deployed head graphs. The detection head keeps every proposal.
        """
        torch.manual_seed(0)
        self.model = _build_det3d_seg3d_model(
            bbox_head=build_transfusion_head(score_threshold_configs=None),
            preprocessor_modules=[build_preprocessor()],
            metric_suites=[
                Detection3DMetricSuite(components=[MeanAP()], class_names=CLASS_NAMES, ranges=()),
                Segmentation3DConfusionMatrixMetricSuite(
                    components=[IoU()], num_classes=3, class_names=("road", "car", "tree")
                ),
            ],
        ).eval()
        self.collated = build_batch()
        self.batch = self.model.on_after_batch_transfer(self.collated, dataloader_idx=0)
        det3d_outputs = build_transfusion_outputs(
            random_transfusion_branches(len(CLASS_NAMES), self.model.bbox_head.num_proposals)
        )
        logits = torch.randn(self.batch.voxels_data.voxels.shape[0], 3)
        self.outputs = ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None, transfusion_head_outputs=det3d_outputs
            ),
            segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits),
        )
        names = self.model.bbox_head.export_output_names
        probs = logits.softmax(dim=1)
        self.deployed_outputs = {"pred_labels": probs.argmax(dim=1), "pred_probs": probs}
        self.deployed_outputs.update(zip(names, det3d_outputs.export_tensors(names)))

    def test_deployed_predictions_equal_the_predictions_of_the_typed_outputs(self) -> None:
        """Test that the named outputs of both heads give the predictions the typed ones give.

        Input: the random outputs of both heads, typed and by name.
        Expected: ``decode_deployed_outputs()`` gives the predictions ``decode_outputs()``
            gives: the same boxes, and the same labels and probabilities for the same points.
        Check: every tensor of the detection sample and of the segmentation predictions,
            exactly.
        """
        reference = self.model.decode_outputs(self.batch, self.outputs)

        deployed = self.model.decode_deployed_outputs(self.batch, self.deployed_outputs)

        (sample,) = deployed.detection3d_predictions
        (expected,) = reference.detection3d_predictions
        assert_same_detection3d_predictions(sample, expected)
        assert_same_segmentation3d_predictions(
            deployed.segmentation3d_predictions, reference.segmentation3d_predictions
        )

    def test_the_evaluation_of_the_deployed_outputs_gives_the_metrics_of_a_test_run(self) -> None:
        """Test that the deployed evaluation scores both tasks as Lightning's test loop does.

        Input: the evaluation of two batches over the named outputs, and a test run of the same
            two batches over the typed outputs.
        Expected: the evaluation scores two samples and reports every metric of both suites
            with the value the test run logs; the headline metrics have a value above zero.
        Check: the sample count, the names and values of the headline metrics, and the whole
            metric mapping against the logged one.
        """
        (result,) = evaluate_predictions(
            self.model,
            {
                EvaluationBackend.TENSORRT: lambda batch: self.model.decode_deployed_outputs(
                    batch, self.deployed_outputs
                )
            },
            self.model.deployment_reset,
            [self.collated, self.collated],
            EvalStage.TEST,
            num_samples=-1,
        )

        self.model.on_test_epoch_start()
        for index in range(2):
            self.model.on_test_batch_end(self.outputs, self.batch, index)
        with patch.object(self.model, "log_dict") as log_dict_mock:
            self.model.on_test_epoch_end()
        (logged,) = log_dict_mock.call_args.args

        self.assertEqual(result.num_samples, 2)
        self.assertEqual(
            {(key.prefix, key.name) for key in result.headline_keys},
            {("det3d", "mAP"), ("seg3d", "mIoU"), ("seg3d", "fwIoU")},
        )
        for key in result.headline_keys:
            self.assertGreater(result.metrics.metric_value(key), 0.0)
        np.testing.assert_equal(result.metrics.to_log_dict("test"), logged)
