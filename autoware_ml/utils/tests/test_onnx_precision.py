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

"""Tests for export-time ONNX precision conversion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.utils.onnx_precision import (
    DeclaredPrecision,
    Fp32Declaration,
    Fp32Module,
    Fp32Sequential,
    OnnxPrecision,
    OpFp32Inputs,
    convert_onnx_precision,
    declared_fp32,
    _mixed_type_nodes,
    _remove_dead_nodes,
    _node_in_scopes,
    _sort_nodes,
    declared_onnx_precisions,
    resolve_onnx_precision,
    should_convert_precision,
    validate_module_onnx_precision,
)


def _make_fp32_model() -> onnx.ModelProto:
    """A minimal fp32 graph exercising the conversion pitfalls.

    MatMul with an fp32 weight initializer, followed by a pre-existing no-op Cast(to=FLOAT)
    (the pattern torch exports for ``.to(query.dtype)``), whose output is both a graph output
    and an internal input to a second MatMul — mirroring PTv3's dual-use point_feat_0.
    """
    weight = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="weight")
    nodes = [
        helper.make_node("MatMul", ["x", "weight"], ["mm0"], name="mm0"),
        helper.make_node("Cast", ["mm0"], ["feat"], name="noop_cast", to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["feat", "weight"], ["out"], name="mm1"),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4])],
        outputs=[
            helper.make_tensor_value_info("feat", TensorProto.FLOAT, [None, 4]),
            helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 4]),
        ],
        initializer=[weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_resolve_precision_defaults_to_fp32() -> None:
    assert resolve_onnx_precision(OmegaConf.create({})) is OnnxPrecision.FP32
    assert not should_convert_precision(OmegaConf.create({}))


def test_resolve_precision_reads_config_string() -> None:
    """The enum's values are the spellings used in deploy.onnx.precision."""
    cfg = OmegaConf.create({"precision": "fp16"})
    assert resolve_onnx_precision(cfg) is OnnxPrecision.FP16
    assert should_convert_precision(cfg)


def test_resolve_precision_rejects_unsupported() -> None:
    with pytest.raises(ValueError, match="int8"):
        resolve_onnx_precision(OmegaConf.create({"precision": "int8"}))


def test_validate_module_precision_requirement() -> None:
    class PrecisionAwareModule(nn.Module):
        required_onnx_precision = "fp16"

    module = PrecisionAwareModule()
    validate_module_onnx_precision(module, OmegaConf.create({"precision": "fp16"}))
    with pytest.raises(ValueError, match="requires deploy.onnx.precision='fp16'"):
        validate_module_onnx_precision(module, OmegaConf.create({"precision": "fp32"}))


class _Fp32Attention(nn.Module):
    """A submodule that declares fp32 numerics."""

    required_onnx_precision = "fp32"


class TestDeclaredOnnxPrecisions(unittest.TestCase):
    def test_declared_precisions_name_every_declaring_submodule(self) -> None:
        """
        Input: a module with a submodule declaring fp32 next to one declaring nothing, then the
          declaration changed to a precision outside OnnxPrecision.
        Expected: one fp32 entry naming the declaring class, then a ValueError.
        """
        module = nn.Sequential(nn.Linear(2, 2), _Fp32Attention())

        self.assertEqual(
            declared_onnx_precisions(module),
            [DeclaredPrecision("_Fp32Attention", OnnxPrecision.FP32)],
        )
        module[1].required_onnx_precision = "int8"
        with self.assertRaisesRegex(ValueError, "int8"):
            declared_onnx_precisions(module)


def test_fp16_conversion(tmp_path) -> None:
    onnx_path = tmp_path / "tiny.onnx"
    onnx.save(_make_fp32_model(), onnx_path.as_posix())

    result = convert_onnx_precision(onnx_path, OnnxPrecision.FP16)
    model = onnx.load(result.as_posix())

    initializer_types = {i.name: i.data_type for i in model.graph.initializer}
    assert initializer_types["weight"] == TensorProto.FLOAT16

    # The graph boundary stays fp32: reduced precision is internal, behind cast layers, so
    # consumers keep their fp32 buffers.
    for value_info in list(model.graph.input) + list(model.graph.output):
        assert value_info.type.tensor_type.elem_type == TensorProto.FLOAT

    # 'feat' is both a graph output and an internal input of the second MatMul. The output must
    # be produced by an fp16->fp32 cast, while the internal consumer must read the pre-cast fp16
    # tensor - otherwise a strongly typed parse rejects the mixed Float/Half MatMul.
    producers = {output: node for node in model.graph.node for output in node.output}
    feat_producer = producers["feat"]
    assert feat_producer.op_type == "Cast"
    assert next(a.i for a in feat_producer.attribute if a.name == "to") == TensorProto.FLOAT
    internal_consumers = [
        n for n in model.graph.node if "feat" in n.input and n is not feat_producer
    ]
    assert not internal_consumers, "internal consumers must be rewired to the fp16 tensor"
    mm1 = next(n for n in model.graph.node if n.name == "mm1")
    assert mm1.input[0] == feat_producer.input[0]

    onnx.checker.check_model(model)


def test_fp16_conversion_rejects_subgraphs(tmp_path) -> None:
    """Models with If/Loop/Scan subgraphs are refused: the cast fixups only handle the top level."""
    const = helper.make_node(
        "Constant",
        [],
        ["y"],
        value=helper.make_tensor("v", TensorProto.FLOAT, [1], [1.0]),
    )
    branch = helper.make_graph(
        [const],
        "branch",
        inputs=[],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    if_node = helper.make_node(
        "If", ["cond"], ["y"], name="if0", then_branch=branch, else_branch=branch
    )
    graph = helper.make_graph(
        [if_node],
        "with_subgraph",
        inputs=[helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx_path = tmp_path / "subgraph.onnx"
    onnx.save(model, onnx_path.as_posix())

    with pytest.raises(NotImplementedError, match="if0"):
        convert_onnx_precision(onnx_path, OnnxPrecision.FP16)


class TestFp16ConversionOfInputCasts(unittest.TestCase):
    def test_noop_cast_of_an_input_with_two_consumers(self) -> None:
        """
        Input: an fp32 graph input read by a Cast(to=FLOAT), the export of ``x.float()``, whose
          output feeds a Shape and a MatMul.
        Expected: the conversion succeeds, the cast is gone, the MatMul reads fp16 and the graph
          I/O stays fp32.
        """
        weight = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="weight")
        nodes = [
            helper.make_node("Cast", ["x"], ["x_float"], name="noop_cast", to=TensorProto.FLOAT),
            helper.make_node("Shape", ["x_float"], ["shape"], name="shape"),
            helper.make_node("MatMul", ["x_float", "weight"], ["out"], name="mm"),
        ]
        graph = helper.make_graph(
            nodes,
            "input_cast",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4])],
            outputs=[
                helper.make_tensor_value_info("shape", TensorProto.INT64, [2]),
                helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 4]),
            ],
            initializer=[weight],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        with tempfile.TemporaryDirectory() as directory:
            onnx_path = Path(directory) / "input_cast.onnx"
            onnx.save(model, onnx_path.as_posix())
            converted = onnx.load(convert_onnx_precision(onnx_path, OnnxPrecision.FP16).as_posix())

        onnx.checker.check_model(converted)
        self.assertNotIn("noop_cast", [node.name for node in converted.graph.node])
        producers = {output: node for node in converted.graph.node for output in node.output}
        matmul = next(node for node in converted.graph.node if node.name == "mm")
        input_cast = producers[matmul.input[0]]
        self.assertEqual(input_cast.input[0], "x")
        self.assertEqual(helper.get_node_attr_value(input_cast, "to"), TensorProto.FLOAT16)
        self.assertEqual(converted.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(converted.graph.output[1].type.tensor_type.elem_type, TensorProto.FLOAT)


class TestFp32Module(unittest.TestCase):
    def test_an_fp32_module_runs_in_fp32_under_autocast(self) -> None:
        """
        Input: one linear layer in an ``Fp32Sequential`` and in a plain ``nn.Sequential``, run on
          bf16 inputs under CPU autocast.
        Expected: the fp32 module returns fp32 and the plain one bf16, with the same parameter
          names.
        """
        layer = nn.Linear(4, 4)
        fp32 = Fp32Sequential(layer)
        plain = nn.Sequential(layer)
        inputs = torch.randn(2, 4).bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(fp32(inputs).dtype, torch.float32)
            self.assertEqual(plain(inputs).dtype, torch.bfloat16)
        self.assertEqual(
            [name for name, _ in fp32.named_parameters()],
            [name for name, _ in plain.named_parameters()],
        )


def _positions_model() -> onnx.ModelProto:
    """An fp32 graph with a position flow, a feature flow and a custom op reading both.

    ``anchor`` moves by an initializer offset into the custom op and an output, and goes through
    a matrix product of the module ``enc.pos``, called twice. ``feat`` goes through a matrix
    product and a softmax into the weights of the custom op, and into its features.
    """
    eye = np.eye(4, dtype=np.float32)
    nodes = [
        helper.make_node("Add", ["anchor", "offset"], ["moved"], name="/Add"),
        helper.make_node("MatMul", ["anchor", "pos_weight"], ["pos"], name="/enc/pos/MatMul"),
        helper.make_node("MatMul", ["pos", "pos_weight"], ["pos_out"], name="/enc_1/pos/MatMul"),
        helper.make_node("MatMul", ["feat", "weight"], ["proj"], name="/proj/MatMul"),
        helper.make_node("Softmax", ["proj"], ["weights"], name="/Softmax", axis=-1),
        helper.make_node(
            "Plug", ["moved", "weights", "feat"], ["plugged"], name="/Plug", domain="test.ops"
        ),
    ]
    float_values = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 4])
        for name in ("anchor", "feat", "moved", "pos_out", "plugged")
    ]
    graph = helper.make_graph(
        nodes,
        "positions",
        inputs=float_values[:2],
        outputs=float_values[2:],
        initializer=[
            numpy_helper.from_array(np.full((2, 4), 0.25, dtype=np.float32), name="offset"),
            numpy_helper.from_array(eye, name="pos_weight"),
            numpy_helper.from_array(eye, name="weight"),
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("test.ops", 1)]
    )


class _AnchorModule(nn.Module):
    """Broadcasts a metric parameter over the batch, the pattern of the Sparse4D anchors."""

    fp32_parameters = ("anchor",)

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.full((3, 4), 97.03))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.anchor[None].expand(feat.shape[0], -1, -1) + feat


class TestFp32Conversion(unittest.TestCase):
    DECLARATION = Fp32Declaration(
        scopes=("model.enc.pos",),
        inputs=("anchor",),
        op_inputs=(OpFp32Inputs("Plug", (0, 1)),),
    )

    def _convert(self, declaration: Fp32Declaration) -> onnx.ModelProto:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "positions.onnx"
            onnx.save(_positions_model(), path.as_posix())
            convert_onnx_precision(path, OnnxPrecision.FP16, declaration)
            return onnx.load(path.as_posix())

    def test_the_declared_values_stay_fp32_in_an_fp16_graph(self) -> None:
        """
        Input: the positions graph converted to fp16 with ``anchor`` as fp32 input, ``enc.pos``
          as fp32 scope and the first two inputs of ``Plug`` as fp32.
        Expected: the move of the anchor, its offset and the matrix products of the scope, both
          calls, stay fp32. The feature product runs in fp16. ``Plug`` reads the fp32 move with no
          cast in between, the weights cast up and fp16 features, and the graph I/O stays fp32.
        """
        model = self._convert(self.DECLARATION)
        graph = onnx.shape_inference.infer_shapes(model).graph
        types = {
            value.name: value.type.tensor_type.elem_type
            for value in (*graph.value_info, *graph.input, *graph.output)
        }
        types.update({init.name: init.data_type for init in model.graph.initializer})
        nodes = {node.name: node for node in graph.node}
        self.assertEqual(types["offset"], TensorProto.FLOAT)
        self.assertEqual(types[nodes["/Add"].output[0]], TensorProto.FLOAT)
        for name in ("/enc/pos/MatMul", "/enc_1/pos/MatMul"):
            self.assertEqual({types[value] for value in nodes[name].input}, {TensorProto.FLOAT})
        self.assertEqual(types[nodes["/proj/MatMul"].input[0]], TensorProto.FLOAT16)
        plug = nodes["/Plug"]
        producers = {value: node.name for node in graph.node for value in node.output}
        self.assertEqual(producers[plug.input[0]], "/Add")
        self.assertEqual(
            [types[value] for value in plug.input],
            [TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT16],
        )
        for value in (*model.graph.input, *model.graph.output):
            self.assertEqual(value.type.tensor_type.elem_type, TensorProto.FLOAT)

    def test_op_inputs_declared_in_several_entries_merge_per_op_type(self) -> None:
        """
        Input: the same positions graph with the two fp32 inputs of ``Plug`` declared as two
          entries, (0,) and (1,), instead of one (0, 1).
        Expected: the same node types as the single declaration, so the fp32 move reaches ``Plug``
          with no cast in between. Before the merge the second entry replaced the first, and the
          move reached ``Plug`` in fp16.
        """
        split = Fp32Declaration(
            scopes=self.DECLARATION.scopes,
            inputs=self.DECLARATION.inputs,
            op_inputs=(OpFp32Inputs("Plug", (0,)), OpFp32Inputs("Plug", (1,))),
        )
        model = self._convert(split)
        graph = onnx.shape_inference.infer_shapes(model).graph
        types = {
            value.name: value.type.tensor_type.elem_type
            for value in (*graph.value_info, *graph.input, *graph.output)
        }
        types.update({init.name: init.data_type for init in model.graph.initializer})
        plug = {node.name: node for node in graph.node}["/Plug"]
        self.assertEqual(
            [types[value] for value in plug.input],
            [TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT16],
        )

    def test_a_declared_input_the_graph_lacks_is_refused(self) -> None:
        """
        Input: a declaration naming an fp32 input the graph does not have.
        Expected: a ValueError naming it.
        """
        with self.assertRaisesRegex(ValueError, "missing_input"):
            self._convert(Fp32Declaration(inputs=("missing_input",)))

    def test_a_declared_parameter_keeps_its_fp32_value(self) -> None:
        """
        Input: a module declaring its parameter ``anchor`` fp32 and reading it through an
          unsqueeze, exported without constant folding, then converted to fp16 with a
          declaration that also names a parameter of another graph.
        Expected: the parameter keeps its name and its fp32 value, the parameter the graph does
          not read is skipped.
        """
        module = _AnchorModule().eval()
        declaration = declared_fp32(module, ())
        declaration = declaration._replace(parameters=(*declaration.parameters, "other.anchor"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anchor.onnx"
            torch.onnx.export(
                module,
                (torch.zeros(2, 3, 4),),
                path.as_posix(),
                input_names=["feat"],
                output_names=["out"],
                opset_version=17,
                dynamo=False,
                do_constant_folding=False,
            )
            convert_onnx_precision(path, OnnxPrecision.FP16, declaration)
            initializers = {
                init.name: init for init in onnx.load(path.as_posix()).graph.initializer
            }
            anchor = initializers["anchor"]
            self.assertEqual(anchor.data_type, TensorProto.FLOAT)
            np.testing.assert_array_equal(
                numpy_helper.to_array(anchor), module.anchor.detach().numpy()
            )

    def test_an_fp16_export_with_fp32_parameters_refuses_constant_folding(self) -> None:
        """
        Input: a module declaring an fp32 parameter, validated for fp16 exports with folding on,
          by default and off, and for an fp32 export with folding on.
        Expected: only the fp16 exports that fold constants are refused, naming the parameter
          and the setting, as folding renames the parameter and the conversion would round it.
        """
        module = _AnchorModule()
        for cfg in (
            {"precision": "fp16", "dynamo": False, "do_constant_folding": True},
            {"precision": "fp16", "dynamo": False},
        ):
            with self.subTest(cfg=cfg):
                with self.assertRaisesRegex(ValueError, r"\['anchor'\].*do_constant_folding"):
                    validate_module_onnx_precision(module, OmegaConf.create(cfg))
        for cfg in (
            {"precision": "fp16", "dynamo": False, "do_constant_folding": False},
            {"precision": "fp32", "do_constant_folding": True},
        ):
            with self.subTest(cfg=cfg):
                validate_module_onnx_precision(module, OmegaConf.create(cfg))

    def test_an_fp16_export_with_fp32_scopes_or_parameters_needs_the_torchscript_exporter(
        self,
    ) -> None:
        """
        Input: a module with an fp32 scope and one with an fp32 parameter, validated for an fp16
          export with the default torch.export exporter, and a plain module validated the same way.
        Expected: both declaring modules are refused, naming their scope or parameter and
          dynamo: false, as the torch.export node names do not match the scopes. The plain module
          passes.
        """
        cfg = OmegaConf.create({"precision": "fp16"})
        with self.assertRaisesRegex(ValueError, r"\['0'\].*dynamo: false"):
            validate_module_onnx_precision(nn.Sequential(Fp32Sequential(nn.Linear(2, 2))), cfg)
        with self.assertRaisesRegex(ValueError, r"\['anchor'\].*dynamo: false"):
            validate_module_onnx_precision(_AnchorModule(), cfg)
        validate_module_onnx_precision(nn.Sequential(nn.Linear(2, 2)), cfg)


class _Undeclared(nn.Module):
    """Declares a parameter name the module does not have."""

    fp32_parameters = ("fake_anchor",)

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(3))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.anchor + feat


class _BareStringDeclaration(_AnchorModule):
    """Declares its fp32 parameter as a bare string instead of a tuple."""

    fp32_parameters = "anchor"


class TestDeclaredFp32(unittest.TestCase):
    def test_a_declared_parameter_the_module_lacks_is_refused(self) -> None:
        """
        Input: a module declaring 'fake_anchor' while its parameter is 'anchor'.
        Expected: declared_fp32 raises a ValueError naming the misspelled parameter, instead of
          leaving the real parameter in fp16 without an error.
        """
        with self.assertRaisesRegex(ValueError, "'fake_anchor'"):
            declared_fp32(_Undeclared(), ())

    def test_a_bare_string_declaration_is_refused(self) -> None:
        """
        Input: a module whose fp32_parameters is the string 'anchor', not a tuple.
        Expected: declared_fp32 raises a TypeError, as a string would otherwise be read one
          character at a time.
        """
        with self.assertRaisesRegex(TypeError, "must be a tuple"):
            declared_fp32(_BareStringDeclaration(), ())


class _ScaleModule(Fp32Module):
    """Takes a Python scalar, so a call has no tensor argument."""

    def forward(self, scale: float) -> torch.Tensor:
        return torch.full((2,), scale)


class _PairModule(Fp32Module):
    """Takes its features in a list, as a detection head does."""

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        return feats[0] + feats[1]


class TestFp32ModuleInputs(unittest.TestCase):
    def test_a_call_without_tensor_arguments_runs(self) -> None:
        """
        Input: an Fp32Module called with a Python float and no tensor argument.
        Expected: the call returns the forward output. Before the fix the device lookup raised a
          bare StopIteration.
        """
        output = _ScaleModule()(3.0)
        self.assertEqual(output.tolist(), [3.0, 3.0])

    def test_tensors_inside_a_list_are_cast_to_fp32(self) -> None:
        """
        Input: two fp16 tensors passed in a list to an Fp32Module.
        Expected: the forward sees fp32 tensors and the sum is fp32. Before the fix only top-level
          tensor arguments were cast, so the sum stayed fp16.
        """
        feats = [torch.ones(2, dtype=torch.float16), torch.ones(2, dtype=torch.float16)]
        self.assertEqual(_PairModule()(feats).dtype, torch.float32)


class TestNodeInScopes(unittest.TestCase):
    def test_the_root_scope_matches_every_node(self) -> None:
        """
        Input: the root module as the only scope, the empty name, and a node of a submodule.
        Expected: the node is in scope. Before the fix the empty name matched only nodes with no
          module segment, so the nodes of a root Fp32Module stayed fp16.
        """
        self.assertTrue(_node_in_scopes("/0/Gemm", [""]))


def _add_graph(weight_type: int) -> onnx.ModelProto:
    """An fp32 Add of the input ``x`` and an initializer ``w`` of the given element type."""
    weight = numpy_helper.from_array(
        np.ones(2, dtype=np.float16 if weight_type == 10 else np.float32), "w"
    )
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "w"], ["y"], name="add")],
        "add_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        initializer=[weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class TestGraphChecks(unittest.TestCase):
    def test_an_add_of_fp32_and_fp16_values_is_mixed(self) -> None:
        """
        Input: an Add of an fp32 input and an fp16 initializer, then the same Add with an fp32
          initializer.
        Expected: the fp16 Add is reported by name, the fp32 one is not.
        """
        self.assertEqual(_mixed_type_nodes(_add_graph(TensorProto.FLOAT16)), ["add"])
        self.assertEqual(_mixed_type_nodes(_add_graph(TensorProto.FLOAT)), [])

    def test_a_node_reading_a_value_no_node_provides_is_refused(self) -> None:
        """
        Input: an Add reading ``missing``, which is neither an input, an initializer nor a node
          output.
        Expected: sorting the graph raises a ValueError naming the value.
        """
        model = _add_graph(TensorProto.FLOAT)
        model.graph.node[0].input[1] = "missing"
        with self.assertRaisesRegex(ValueError, "missing"):
            _sort_nodes(model)


class TestRemoveDeadNodes(unittest.TestCase):
    def test_a_dead_node_goes_and_a_node_without_outputs_stays(self) -> None:
        """
        Input: a graph with a node whose output nothing reads and a node without outputs.
        Expected: the unread node is removed, the node without outputs is kept, as no value of it
          can be unread. Before the fix both were removed, as any() of no outputs is False.
        """
        model = _add_graph(TensorProto.FLOAT)
        model.graph.node.append(helper.make_node("Identity", ["x"], ["unread"], name="dead"))
        model.graph.node.append(helper.make_node("Identity", ["x"], [], name="no_outputs"))
        _remove_dead_nodes(model)
        self.assertEqual([node.name for node in model.graph.node], ["add", "no_outputs"])
