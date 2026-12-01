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
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import onnx
from onnx import TensorProto
import torch
from torch import nn

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.deployment.graphs import GraphTensor
from autoware_ml.deployment.tests.deployment_assertions import (
    assert_deployment_reproduces_forward,
    assert_specs_export_onnx_with_the_declared_io,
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
)
from autoware_ml.models.segmentation3d.encoders.ptv3 import replace_submconv3d_for_export
from autoware_ml.models.segmentation3d.ptv3 import PTv3Segmentation3DModel
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.ops.spconv.contract import (
    IMPLICIT_GEMM_INPUTS,
    IMPLICIT_GEMM_OP,
    OUTPUT_TYPE_ATTR,
)
from autoware_ml.ops.spconv.onnx_fusion import fuse_sparse_graph
from autoware_ml.ops.spconv.onnx_int8 import sparse_int8_transform
from autoware_ml.quantization.config import Precision, QuantizationConfig
from autoware_ml.quantization.core.calibration import Calibrator
from autoware_ml.quantization.core.quantizer_state import validate_quantizer_amax
from autoware_ml.quantization.core.replace import replace_quantizable_modules
from autoware_ml.quantization.plan import prepare_quantized_tree
from autoware_ml.quantization.rules import QuantRules
from autoware_ml.utils.deploy import apply_onnx_transforms, export_to_onnx

if IS_SPCONV_AVAILABLE:
    import spconv.pytorch as spconv

    from autoware_ml.ops.spconv.sparse_conv import ExportableSubMConv3d

REQUIRES_SPARSE_CUDA = unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(), "PTv3 export needs spconv and CUDA"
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

    def test_seg3d_graphs_fold_the_cpe_bias_into_the_plugin_nodes(self) -> None:
        """Test that the exported encoder and head carry the cpe bias inside the plugin nodes.

        Input: the segmentation model's specs, exported with the base config's ONNX settings
            and rewritten by the transforms the graphs declare.
        Expected: both graphs declare the sparse fusion and then the INT8 rewrite, which
            reads the folded bias, on the model's own encoder and head; every
            ``ImplicitGemm`` node of both ONNX files takes the seven-input form.
        Check: the declared transforms, that each file has plugin nodes, and their input count.
        """
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
        )
        live_modules = {ENCODER_GRAPH: self.model.encoder, SEG3D_HEAD_GRAPH: self.model.seg3d_head}
        with tempfile.TemporaryDirectory() as directory:
            for name, spec in self.model.build_export_specs(self.batch).items():
                fuse, int8 = spec.onnx_transforms
                self.assertIs(fuse, fuse_sparse_graph, name)
                self.assertIs(int8.func, sparse_int8_transform, name)
                self.assertIs(int8.keywords["module"], live_modules[name], name)
                path = Path(directory) / f"{name}.onnx"
                export_to_onnx(spec, onnx_cfg, path)
                path = apply_onnx_transforms(path, spec.onnx_transforms)
                gemm_nodes = [
                    node for node in onnx.load(path).graph.node if node.op_type == IMPLICIT_GEMM_OP
                ]
                self.assertTrue(gemm_nodes, name)
                self.assertTrue(
                    all(len(node.input) == IMPLICIT_GEMM_INPUTS for node in gemm_nodes), name
                )


class TestQuantizationRules(unittest.TestCase):
    """The PTv3 models declare which of their layers can be quantized."""

    def test_seg3d_rules_name_the_encoder_and_the_head(self) -> None:
        """Test that the segmentation model declares its encoder and its segmentation head.

        Input: the quantization rules of the segmentation model.
        Expected: both submodules, each of which the model has, with the linear layers at the
            default precision and the sparse convolutions pinned to INT8.
        Check: the declared names, that each resolves, and the kinds resolved under FP8.
        """
        model = build_seg3d_model()
        rules = model.build_quantization_rules()
        self.assertEqual(set(rules.quantize_submodules), {"encoder", "seg3d_head"})
        for name in rules.quantize_submodules:
            model.get_submodule(name)
            self.assertEqual(
                rules.resolved_kinds(name, Precision.FP8),
                {"linear": Precision.FP8, "spconv": Precision.INT8},
            )

    def test_det3d_rules_name_the_encoder(self) -> None:
        """Test that the detection model declares its encoder.

        Input: the quantization rules of the detection model.
        Expected: the encoder only, with the linear layers at the default precision and the
            sparse convolutions pinned to INT8.
        Check: the declared kinds resolved under FP8.
        """
        rules = build_trans_model().build_quantization_rules()
        self.assertEqual(set(rules.quantize_submodules), {"encoder"})
        self.assertEqual(
            rules.resolved_kinds("encoder", Precision.FP8),
            {"linear": Precision.FP8, "spconv": Precision.INT8},
        )


@unittest.skipUnless(IS_SPCONV_AVAILABLE, "the cpe convolutions are spconv modules")
class TestQuantizedExportCopy(unittest.TestCase):
    """The export copy of a quantized cpe convolution is a floating-point wrapper."""

    def test_export_replacement_leaves_the_quantizers_of_a_quantized_convolution_behind(
        self,
    ) -> None:
        """Test that the export wrapper takes the weight and bias of a quantized convolution.

        Input: a submanifold convolution with a bias, converted to its quantized class and
            calibrated, inside a container.
        Expected: the container holds an ``ExportableSubMConv3d`` with the same weight and
            bias and no quantizer state.
        Check: the class, the two parameters and the ``state_dict`` keys of the wrapper.
        """
        holder = nn.Sequential(spconv.SubMConv3d(4, 8, kernel_size=3, indice_key="cpe", bias=True))
        replace_quantizable_modules(holder, kinds=("spconv",), precision=Precision.INT8)
        conv = holder[0]
        conv.input_quantizer.amax = torch.tensor(1.5)
        conv.weight_quantizer.amax = torch.full((8, 1, 1, 1, 1), 0.5)
        self.assertTrue(any("quantizer" in key for key in conv.state_dict()))

        replace_submconv3d_for_export(holder)

        exported = holder[0]
        self.assertIsInstance(exported, ExportableSubMConv3d)
        self.assertTrue(torch.equal(exported.weight, conv.weight))
        self.assertTrue(torch.equal(exported.bias, conv.bias))
        self.assertFalse(any("quantizer" in key for key in exported.state_dict()))


@REQUIRES_SPARSE_CUDA
class TestSparseInt8Export(unittest.TestCase):
    """The calibrated cpe convolutions of both graphs deploy as INT8 plugin nodes."""

    @staticmethod
    def _run_forward(model: PTv3Segmentation3DModel, batch: ModelBatchInputs) -> None:
        """Run the model on a preprocessed batch, for calibration.

        Args:
            model: The model being calibrated.
            batch: The preprocessed batch.
        """
        model(batch)

    def test_calibrated_cpe_convolutions_export_int8_plugin_nodes(self) -> None:
        """Test that every calibrated cpe convolution becomes an INT8 plugin node.

        Input: the segmentation model with the sparse convolutions of its encoder and head
            quantized, max-calibrated on one batch, exported at opset 19 with the graphs'
            transforms.
        Expected: in both ONNX files every ``ImplicitGemm`` node reads INT8 features from its
            own QuantizeLinear and INT8 filters, and there are as many such nodes as quantized
            convolutions.
        Check: the producer, the filter type and ``output_type`` of each node, and the node
            count of each file against the quantized modules of its submodule.
        """
        model = build_seg3d_model().cuda().eval()
        batch = build_inputs(device=torch.device("cuda"))
        config = QuantizationConfig.from_dict(
            {"enabled": True, "calibration": "max", "ptq": {"calibrate_samples": 1}}
        )
        sparse_only = QuantRules(
            quantize_submodules={"encoder": {"spconv": "int8"}, "seg3d_head": {"spconv": "int8"}}
        )
        prepare_quantized_tree(model, config, rules=sparse_only)
        Calibrator(model).calibrate(
            [batch], num_batches=1, calibration=config.calibration, forward_fn=self._run_forward
        )
        validate_quantizer_amax(model)
        live_modules = {ENCODER_GRAPH: model.encoder, SEG3D_HEAD_GRAPH: model.seg3d_head}

        onnx_cfg = OmegaConf.create(
            {"opset_version": 19, "dynamo": False, "do_constant_folding": False}
        )
        with tempfile.TemporaryDirectory() as directory:
            for name, spec in model.build_export_specs(batch).items():
                path = Path(directory) / f"{name}.onnx"
                export_to_onnx(spec, onnx_cfg, path)
                graph = onnx.load(apply_onnx_transforms(path, spec.onnx_transforms)).graph
                producers = {output: node for node in graph.node for output in node.output}
                filter_types = {init.name: init.data_type for init in graph.initializer}
                gemm_nodes = [node for node in graph.node if node.op_type == IMPLICIT_GEMM_OP]
                quantized = [
                    module
                    for module in live_modules[name].modules()
                    if hasattr(module, "weight_quantizer")
                ]
                self.assertGreater(len(quantized), 0, name)
                self.assertEqual(len(gemm_nodes), len(quantized), name)
                for node in gemm_nodes:
                    self.assertIn(OUTPUT_TYPE_ATTR, {a.name for a in node.attribute}, node.name)
                    self.assertEqual(producers[node.input[0]].op_type, "QuantizeLinear", node.name)
                    self.assertEqual(filter_types[node.input[1]], TensorProto.INT8, node.name)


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
