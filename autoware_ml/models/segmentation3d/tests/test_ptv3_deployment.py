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

"""Unit tests for the PTv3 deployment graphs."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import unittest

import torch

from autoware_ml.dataclasses.models.detection3d.head_outputs import Detection3DHeadOutputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs
from autoware_ml.deployment.graphs import GraphTensor
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_same_segmentation3d_predictions,
    assert_same_detection3d_predictions,
    assert_specs_export_onnx_with_the_declared_io,
)
from autoware_ml.models.detection3d.tests.head_output_fixtures import (
    build_transfusion_outputs,
    random_transfusion_branches,
)
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    CLASS_NAMES,
    build_inputs,
    build_seg3d_model,
    build_trans_model,
    whole_level_patch_sizes,
)
from autoware_ml.models.segmentation3d.ptv3_base import (
    DET3D_HEAD_GRAPH,
    ENCODER_EXPORT_INPUT_NAMES,
    ENCODER_GRAPH,
    SEG3D_HEAD_GRAPH,
    SEG3D_HEAD_OUTPUT_NAMES,
    encoder_graph_input_names,
    voxel_count_axis_ranges,
)
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE

REQUIRES_SPARSE_CUDA = unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(), "PTv3 export needs spconv and CUDA"
)


class TestVoxelCountAxisRanges(unittest.TestCase):
    """Unit tests for voxel_count_axis_ranges."""

    def test_every_axis_takes_the_counts_of_its_level(self) -> None:
        """Test that each axis name gets the counts of the level it refers to.

        Input: the counts of three levels with attention windows of 512, 512 and 256.
        Expected: the input axes hold level 0; a pooling's ``in_voxels`` the level above it
            and its ``out_voxels`` the level it produces, one more for the CSR offsets;
            a padded axis rounds up to whole windows of its level.
        Check: the returned mapping.
        """
        ranges = voxel_count_axis_ranges(
            {
                "min": [1000, 125, 16],
                "opt": [4000, 2000, 1000],
                "max": [8000, 5000, 3000],
            },
            [512, 512, 256],
        )

        self.assertEqual(
            ranges,
            {
                "num_voxels": (1000, 4000, 8000),
                "padded_voxels": (1024, 4096, 8192),
                "serialized_pooling_0_in_voxels": (1000, 4000, 8000),
                "serialized_pooling_0_out_voxels": (125, 2000, 5000),
                "serialized_pooling_0_out_voxels_plus_one": (126, 2001, 5001),
                "serialized_pooling_0_padded_voxels": (512, 2048, 5120),
                "serialized_pooling_1_in_voxels": (125, 2000, 5000),
                "serialized_pooling_1_out_voxels": (16, 1000, 3000),
                "serialized_pooling_1_out_voxels_plus_one": (17, 1001, 3001),
                "serialized_pooling_1_padded_voxels": (256, 1024, 3072),
            },
        )


class TestDeclarationKeepsTheModelMode(unittest.TestCase):
    """Declaring the graphs changes nothing on the model."""

    def test_declaring_the_graphs_leaves_the_live_voxel_encoder_in_training_mode(self) -> None:
        """Test that declaring the graphs does not switch the module the graphs share with the model.

        Input: the segmentation and the detection model in training mode.
        Expected: the voxel encoder, the one live module the encoder graph wraps, is still in
            training mode after the declaration; the framework switches modes at export only.
        Check: ``voxel_encoder.training`` after ``deployment_declaration()``.
        """
        for model in (build_seg3d_model(), build_trans_model()):
            model.train()
            model.deployment_declaration()
            self.assertTrue(model.voxel_encoder.training, type(model).__name__)


class TestSerializedGridCoords(unittest.TestCase):
    """The grid coordinates the serialized points export for the stages a head can rebuild."""

    def test_every_stage_exports_the_grid_coordinates_of_its_voxels(self) -> None:
        """Test that point_grid_coord_i holds the voxel coordinates of encoder stage i.

        Input: a segmentation model with three encoder stages and one serialized batch.
        Expected: point_grid_coord_0 is the input level's voxel coordinates and
            point_grid_coord_1 the coordinates of the level pooled once, both as exported for
            the encoder's pooling.
        Check: the two exported tensors against the input and the pooled coordinates.
        """
        model = build_seg3d_model(
            patch_sizes=(4, 4, 4), enc_channels=(8, 16, 32), dec_depths=(1, 1)
        ).eval()

        tensors = model.serialize_points(build_inputs())

        torch.testing.assert_close(tensors["point_grid_coord_0"], tensors["grid_coord"])
        torch.testing.assert_close(
            tensors["point_grid_coord_1"], tensors["serialized_pooling_0_grid_coord"]
        )


@REQUIRES_SPARSE_CUDA
class TestSeg3dDeployment(unittest.TestCase):
    """The segmentation model's deployment graphs and the export specs derived from them."""

    def setUp(self) -> None:
        """Build the segmentation model and one batch on the GPU."""
        self.model = build_seg3d_model().cuda().eval()
        self.batch = build_inputs(device=torch.device("cuda"))

    def test_seg3d_declaration_and_specs(self) -> None:
        """Test that the segmentation model declares the encoder and the seg3d head graphs.

        Input: the segmentation model's deployment declaration, its export specs and one
            serialized batch.
        Expected: the graphs are the encoder and the seg3d head, named as the runtime names
            them; every graph input is a serialized tensor or an encoder output; the encoder
            spec takes the encoder graph's inputs with the voxel count dynamic, and both specs'
            modules run on their args.
        Check: the graph names, the encoder's leading input names, the head's output names, the
            input names against the serialized tensors, the spec input names, the dynamic axis
            of ``voxels``, and the shapes of the level features and of the head's labels and
            probabilities.
        """
        graphs = {graph.name: graph for graph in self.model.deployment_declaration().graphs}
        self.assertEqual(set(graphs), {ENCODER_GRAPH, SEG3D_HEAD_GRAPH})
        encoder, head = graphs[ENCODER_GRAPH], graphs[SEG3D_HEAD_GRAPH]
        self.assertEqual(encoder.input_names[:5], ENCODER_EXPORT_INPUT_NAMES)
        self.assertFalse(any(name.endswith("_cluster") for name in encoder.input_names))
        self.assertEqual(head.output_names, ("pred_labels", "pred_probs"))
        tensors = self.model.serialize_points(self.batch)
        self.assertLessEqual(set(encoder.input_names), set(tensors))
        self.assertLessEqual(set(head.input_names), set(tensors) | set(encoder.output_names))

        specs = self.model.build_export_specs(self.batch)
        self.assertEqual(set(specs), set(graphs))
        encoder_spec, head_spec = specs[ENCODER_GRAPH], specs[SEG3D_HEAD_GRAPH]
        self.assertEqual(
            encoder_spec.input_names,
            list(encoder_graph_input_names(len(self.model.encoder.stride))),
        )
        self.assertEqual(encoder_spec.dynamic_axes["voxels"], {0: "num_voxels"})
        with torch.no_grad():
            level_feats = encoder_spec.module(*encoder_spec.args)
            pred_labels, pred_probs = head_spec.module(*head_spec.args)
        num_voxels = self.batch.voxels_data.voxels.shape[0]
        self.assertEqual(len(level_feats), len(self.model.encoder.stride) + 1)
        self.assertEqual(pred_labels.shape, (num_voxels,))
        self.assertEqual(pred_probs.shape[0], num_voxels)

    def test_seg3d_specs_export_onnx_with_the_declared_io_contract(self) -> None:
        """Test that each derived spec exports an ONNX with the graph's declared names and axes.

        Input: the segmentation model's specs, exported with the base config's ONNX settings.
        Expected: each ONNX carries the graph's input and output names and its dynamic axes,
            the seg3d head's outputs included.
        Check: the seg3d head's outputs among its declared axes, then
            assert_specs_export_onnx_with_the_declared_io().
        """
        graphs = {graph.name: graph for graph in self.model.deployment_graphs()}
        self.assertLessEqual(
            set(SEG3D_HEAD_OUTPUT_NAMES), set(graphs[SEG3D_HEAD_GRAPH].onnx_dynamic_axes)
        )
        assert_specs_export_onnx_with_the_declared_io(self.model, self.batch)


class TestSeg3dDeployedPredictions(unittest.TestCase):
    """The deployed segmentation outputs are decoded as forward()'s logits are."""

    def test_deployed_predictions_equal_the_predictions_of_the_logits(self) -> None:
        """Test that the deployed labels and probabilities give the predictions the logits give.

        Input: random voxel logits as forward()'s outputs, and their softmax and its argmax
            under the deployed names, as the exported head computes them.
        Expected: ``decode_deployed_outputs()`` gives the predictions ``decode_outputs()``
            gives, without the sweep point of the fixture: 7 of its 8 points.
        Check: the number of points, and the labels, probabilities and point mask, exactly.
        """
        torch.manual_seed(0)
        model = build_seg3d_model().eval()
        batch = build_inputs()
        logits = torch.randn(batch.voxels_data.voxels.shape[0], 3)
        reference = model.decode_outputs(
            batch,
            ModelOutputs(segmentation3d_head_outputs=Segmentation3DHeadOutputs(logits=logits)),
        ).segmentation3d_predictions
        probs = logits.softmax(dim=1)
        deployed = model.decode_deployed_outputs(
            batch, {"pred_labels": probs.argmax(dim=1), "pred_probs": probs}
        ).segmentation3d_predictions
        self.assertEqual(deployed.pred_labels.shape[0], 7)
        assert_same_segmentation3d_predictions(deployed, reference)

    def test_every_point_takes_the_label_and_the_scores_of_its_own_voxel(self) -> None:
        """Test that the labels and scores are gathered through each point's voxel.

        Input: the fixture batch with its second point moved into the voxel of the first, so
            the voxel rows are not the point order; for voxel ``v`` the label ``v`` and the
            scores ``(v, v + 0.25, v + 0.5)``, which are not the argmax and softmax of any
            logits.
        Expected: every predicted point, the 7 of the 8 that are not the sweep point, carries
            the label and the scores of the voxel the batch assigns it to.
        Check: the labels and the scores against the voxel rows of the points the mask selects.
        """
        model = build_seg3d_model().eval()
        batch = build_inputs()
        point_voxel_indices = batch.voxels_data.point_voxel_indices.clone()
        point_voxel_indices[1] = point_voxel_indices[0]
        batch = batch.model_copy(
            update={
                "voxels_data": batch.voxels_data._replace(point_voxel_indices=point_voxel_indices)
            }
        )
        num_voxels = batch.voxels_data.voxels.shape[0]
        pred_labels = torch.arange(num_voxels)
        pred_probs = pred_labels[:, None] + torch.tensor([0.0, 0.25, 0.5])
        deployed = model.decode_deployed_outputs(
            batch, {"pred_labels": pred_labels, "pred_probs": pred_probs}
        ).segmentation3d_predictions
        voxel_rows = point_voxel_indices[deployed.point_mask]
        self.assertEqual(voxel_rows.shape[0], 7)
        torch.testing.assert_close(deployed.pred_labels, voxel_rows, rtol=0, atol=0)
        torch.testing.assert_close(deployed.pred_probs, pred_probs[voxel_rows], rtol=0, atol=0)

    def test_half_precision_probabilities_are_given_in_float32(self) -> None:
        """Test that half precision probabilities become float32 predictions.

        Input: the fixture batch with fp16 probabilities of 0.25, 0.25 and 0.5 for every voxel.
        Expected: the same probabilities in float32 for the 7 predicted points.
        Check: the probabilities, whose dtype the comparison includes.
        """
        batch = build_inputs()
        num_voxels = batch.voxels_data.voxels.shape[0]
        row = torch.tensor([[0.25, 0.25, 0.5]])
        deployed = (
            build_seg3d_model()
            .eval()
            .decode_deployed_outputs(
                batch,
                {
                    "pred_labels": torch.full((num_voxels,), 2),
                    "pred_probs": row.expand(num_voxels, 3).half(),
                },
            )
            .segmentation3d_predictions
        )
        torch.testing.assert_close(deployed.pred_probs, row.expand(7, 3), rtol=0, atol=0)

    def test_points_outside_the_voxel_grid_get_no_deployed_prediction(self) -> None:
        """Test that a point no voxel holds is left out of the deployed predictions.

        Input: the fixture batch with its first point assigned to no voxel (index -1), and for
            voxel ``v`` the label ``v``.
        Expected: predictions for the 6 points that are neither that point nor the sweep
            point, each with the label of its own voxel.
        Check: the mask of the first point, the number of predicted points and their labels.
        """
        model = build_seg3d_model().eval()
        batch = build_inputs()
        point_voxel_indices = batch.voxels_data.point_voxel_indices.clone()
        point_voxel_indices[0] = -1
        batch = batch.model_copy(
            update={
                "voxels_data": batch.voxels_data._replace(point_voxel_indices=point_voxel_indices)
            }
        )
        pred_labels = torch.arange(batch.voxels_data.voxels.shape[0])
        pred_probs = pred_labels[:, None] + torch.tensor([0.0, 0.25, 0.5])
        deployed = model.decode_deployed_outputs(
            batch, {"pred_labels": pred_labels, "pred_probs": pred_probs}
        ).segmentation3d_predictions
        self.assertFalse(deployed.point_mask[0])
        self.assertEqual(deployed.pred_labels.shape[0], 6)
        torch.testing.assert_close(
            deployed.pred_labels, point_voxel_indices[deployed.point_mask], rtol=0, atol=0
        )


class TestDet3dDeployedPredictions(unittest.TestCase):
    """The deployed detection head outputs are decoded as forward()'s are."""

    def test_deployed_predictions_equal_the_predictions_of_the_head_outputs(self) -> None:
        """Test that the named head outputs give the predictions the typed head outputs give.

        Input: random head outputs of a head that keeps every proposal, with and without the
            velocity branch, typed as forward() returns them and as copies under the det3d
            head graph's names.
        Expected: ``decode_deployed_outputs()`` gives the predictions ``decode_outputs()``
            gives: the same boxes, scores and labels.
        Check: that ``vel`` is among the names exactly for the velocity head, that the sample
            holds boxes, and every tensor of the sample, exactly.
        """
        batch = build_inputs()
        for use_velocity in (True, False):
            with self.subTest(use_velocity=use_velocity):
                torch.manual_seed(0)
                model = build_trans_model(
                    score_threshold_configs=None, use_velocity=use_velocity
                ).eval()
                branches = random_transfusion_branches(
                    len(CLASS_NAMES), model.bbox_head.num_proposals
                )
                if not use_velocity:
                    del branches["vel"]
                head_outputs = build_transfusion_outputs(branches)
                names = model.bbox_head.export_output_names
                self.assertEqual("vel" in names, use_velocity)
                reference = model.decode_outputs(
                    batch,
                    ModelOutputs(
                        detection3d_head_outputs=Detection3DHeadOutputs(
                            center_head_outputs=None, transfusion_head_outputs=head_outputs
                        )
                    ),
                )
                deployed = model.decode_deployed_outputs(
                    batch,
                    {
                        name: tensor.clone()
                        for name, tensor in zip(names, head_outputs.export_tensors(names))
                    },
                )
                (sample,) = deployed.detection3d_predictions
                (expected,) = reference.detection3d_predictions
                assert_same_detection3d_predictions(sample, expected)


@REQUIRES_SPARSE_CUDA
class TestDet3dDeployment(unittest.TestCase):
    """The detection model's deployment graphs and their specs."""

    def setUp(self) -> None:
        """Build the detection model and one batch on the GPU."""
        self.model = build_trans_model().cuda().eval()
        self.batch = build_inputs(device=torch.device("cuda"))

    def test_det3d_declaration_and_specs(self) -> None:
        """Test that the detection model declares the encoder and the det3d head graphs.

        Input: the detection model's deployment declaration and its export specs.
        Expected: the graphs and the specs are the encoder and the det3d head; the head spec
            emits the configured export output names, one tensor each, the labels as int64 and
            the dense heatmap as one map per class.
        Check: the graph names, the spec names, the head spec's output names, and the count,
            the ``query_labels`` dtype and the ``dense_heatmap`` leading dims of a run.
        """
        graphs = {graph.name: graph for graph in self.model.deployment_declaration().graphs}
        self.assertEqual(set(graphs), {ENCODER_GRAPH, DET3D_HEAD_GRAPH})
        specs = self.model.build_export_specs(self.batch)
        self.assertEqual(set(specs), set(graphs))
        head_spec = specs[DET3D_HEAD_GRAPH]
        self.assertEqual(head_spec.output_names, list(self.model.bbox_head.export_output_names))
        with torch.no_grad():
            outputs = dict(zip(head_spec.output_names, head_spec.module(*head_spec.args)))
        self.assertEqual(len(outputs), len(head_spec.output_names))
        self.assertEqual(outputs["query_labels"].dtype, torch.int64)
        self.assertEqual(outputs["dense_heatmap"].shape[:2], (1, len(CLASS_NAMES)))

    def test_det3d_specs_export_onnx_with_the_declared_io_contract(self) -> None:
        """Test that the encoder and the det3d head specs export ONNX with their graphs' names.

        Input: the detection model's specs, exported with the base config's ONNX settings.
        Expected: each ONNX carries the graph's input and output names and its dynamic axes.
        Check: assert_specs_export_onnx_with_the_declared_io().
        """
        assert_specs_export_onnx_with_the_declared_io(self.model, self.batch)


@REQUIRES_SPARSE_CUDA
class TestDeploymentReproducesForward(unittest.TestCase):
    """The deployed PTv3 models against forward() on one batch."""

    def setUp(self) -> None:
        """Build one batch and the windows under which forward() attends like the export."""
        self.device = torch.device("cuda")
        self.batch = build_inputs(device=self.device)
        self.patch_sizes = whole_level_patch_sizes(self.batch)

    @staticmethod
    def _seg3d_tensors(outputs: ModelOutputs) -> dict[str, GraphTensor]:
        """Return forward()'s labels and probabilities under the seg3d head graph's names.

        Args:
            outputs: The outputs of ``forward()``.

        Returns:
            The label and the class probabilities of every voxel.
        """
        probs = torch.softmax(outputs.segmentation3d().logits, dim=1)
        return {"pred_labels": probs.argmax(dim=1), "pred_probs": probs}

    @staticmethod
    def _det3d_tensors(outputs: ModelOutputs, names: Sequence[str]) -> dict[str, GraphTensor]:
        """Return forward()'s detection head outputs under the det3d head graph's names.

        Args:
            outputs: The outputs of ``forward()``.
            names: The det3d head graph's output names.

        Returns:
            The head outputs by name.
        """
        head_outputs = outputs.detection3d().transfusion_head()
        return dict(zip(names, head_outputs.export_tensors(names)))

    def test_seg3d_deployment_reproduces_forward(self) -> None:
        """Test that the segmentation deployment reproduces forward().

        Input: a segmentation model whose window at every level is that level's voxel count,
            and one batch.
        Expected: the deployed labels equal forward()'s and the probabilities match to 1e-5.
        Check: assert_deployment_reproduces_forward().
        """
        model = build_seg3d_model(patch_sizes=self.patch_sizes).cuda().eval()
        assert_deployment_reproduces_forward(
            model, self.batch, self.device, self._seg3d_tensors, rtol=1e-5, atol=1e-5
        )

    def test_det3d_deployed_predictions_match_the_predictions_of_forward(self) -> None:
        """Test that the outputs of a deployed run decode into forward()'s predictions.

        Input: a detection model that keeps every proposal, whose window at every level is
            that level's voxel count, and one batch run through forward() and the deployment.
        Expected: ``decode_deployed_outputs()`` of the deployment's outputs gives the boxes
            ``decode_outputs()`` gives of forward()'s: the same labels, and boxes and scores
            within 1e-4.
        Check: that the sample holds boxes, and its boxes, scores and labels within 1e-4.
        """
        # The untrained head scores below the fixture's threshold, which would leave no box.
        model = build_trans_model(patch_sizes=self.patch_sizes, score_threshold_configs=None)
        model = model.cuda().eval()
        names = model.bbox_head.export_output_names
        check = assert_deployment_reproduces_forward(
            model,
            self.batch,
            self.device,
            partial(self._det3d_tensors, names=names),
            rtol=1e-5,
            atol=1e-5,
        )
        (expected,) = model.decode_outputs(
            self.batch, check.forward_outputs
        ).detection3d_predictions
        (sample,) = model.decode_deployed_outputs(
            self.batch, check.deployment_outputs
        ).detection3d_predictions
        assert_same_detection3d_predictions(sample, expected, rtol=1e-4, atol=1e-4)

    def test_det3d_deployment_reproduces_forward(self) -> None:
        """Test that the detection deployment reproduces forward().

        Input: a detection model whose window at every level is that level's voxel count, and
            one batch.
        Expected: every head output of the deployment matches forward()'s to 1e-5.
        Check: assert_deployment_reproduces_forward().
        """
        model = build_trans_model(patch_sizes=self.patch_sizes).cuda().eval()
        graphs = {graph.name: graph for graph in model.deployment_graphs()}
        names = graphs[DET3D_HEAD_GRAPH].output_names
        assert_deployment_reproduces_forward(
            model,
            self.batch,
            self.device,
            partial(self._det3d_tensors, names=names),
            rtol=1e-5,
            atol=1e-5,
        )
