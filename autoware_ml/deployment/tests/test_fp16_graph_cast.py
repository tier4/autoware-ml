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

"""Unit tests for the fp16 cast of graphs with plugin ops and fp32-only ops."""

from __future__ import annotations

import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

from autoware_ml.deployment.tests.onnx_cast_fixtures import (
    OnnxCastTestCase,
    cast_targets,
    float_scalar,
    producer,
)

_OPSET_IMPORTS = [helper.make_opsetid("", 17), helper.make_opsetid("autoware", 1)]


class TestCastGraphToFp16Sea(OnnxCastTestCase):
    """The fp16 sea: internals go fp16, the graph I/O and the fp32 plugin slots stay fp32."""

    def test_cast_graph_to_fp16_converts_internals_and_keeps_io(self) -> None:
        """Test that weights and internal casts go fp16 while the graph I/O stays fp32.

        Input: an fp32 input through a plugin op, divided by an int32 input cast to FLOAT.
        Expected: the weight and the int-to-float cast in fp16, one cast back to FLOAT for
            the output, fp32 graph input and output.
        Check: the initializer type, the cast targets and the I/O element types.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        n = helper.make_tensor_value_info("n", TensorProto.INT32, [2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x", "w"], ["mid"], domain="autoware"),
                helper.make_node("Cast", ["n"], ["n_float"], to=TensorProto.FLOAT),
                helper.make_node("Unsqueeze", ["n_float", "axes"], ["n_col"]),
                helper.make_node("Div", ["mid", "n_col"], ["y"]),
            ],
            "plugin_graph",
            [x, n],
            [y],
            [
                helper.make_tensor("w", TensorProto.FLOAT, [4], np.ones(4, dtype=np.float32)),
                helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
            ],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        weights = {i.name: i.data_type for i in converted.graph.initializer}
        self.assertEqual(weights["w"], TensorProto.FLOAT16)
        casts = cast_targets(converted)
        self.assertEqual(casts["n_float"], TensorProto.FLOAT16)
        self.assertEqual(casts["y"], TensorProto.FLOAT)
        self.assertEqual(converted.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(converted.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)

    def test_cast_graph_to_fp16_rewires_internal_consumers_of_kept_fp32_outputs(self) -> None:
        """Test that an fp32 graph output read inside the graph is read there in fp16.

        Input: a plugin op whose output ``feat`` is a graph output and an input of a ``Mul``.
        Expected: one cast produces ``feat`` from an internal fp16 tensor, which the ``Mul``
            reads.
        Check: the producer of ``feat``, the ``Mul`` input and the output element type.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        feat = helper.make_tensor_value_info("feat", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x", "w"], ["feat"], domain="autoware"),
                helper.make_node("Mul", ["feat", "w"], ["y"]),
            ],
            "reused_output_graph",
            [x],
            [feat, y],
            [helper.make_tensor("w", TensorProto.FLOAT, [4], np.ones(4, dtype=np.float32))],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        boundary_casts = [
            node
            for node in converted.graph.node
            if node.op_type == "Cast" and node.output[0] == "feat"
        ]
        self.assertEqual(len(boundary_casts), 1)
        mul = next(node for node in converted.graph.node if node.op_type == "Mul")
        self.assertEqual(mul.input[0], boundary_casts[0].input[0])
        self.assertNotEqual(boundary_casts[0].input[0], "feat")
        self.assertEqual(converted.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)

    def test_cast_graph_to_fp16_rejects_control_flow_subgraphs(self) -> None:
        """Test that a graph with control flow is refused.

        Input: a graph whose only node is an ``If`` with two constant branches.
        Expected: the cast is refused; subgraph bodies are not converted.
        Check: ``NotImplementedError`` mentioning control flow.
        """
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        branch = helper.make_graph(
            [helper.make_node("Identity", ["c"], ["branch_out"])],
            "branch",
            [],
            [helper.make_tensor_value_info("branch_out", TensorProto.FLOAT, [1])],
            [helper.make_tensor("c", TensorProto.FLOAT, [1], np.ones(1, dtype=np.float32))],
        )
        graph = helper.make_graph(
            [helper.make_node("If", ["cond"], ["y"], then_branch=branch, else_branch=branch)],
            "control_flow_graph",
            [cond],
            [y],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        with self.assertRaisesRegex(NotImplementedError, "control-flow"):
            self.cast_to_fp16(model)

    def test_seven_input_implicit_gemm_scale_and_bias_stay_fp32(self) -> None:
        """Test that the weight scale and the bias of a seven-input ImplicitGemm stay fp32.

        Input: an ``autoware::ImplicitGemm`` with an empty fp32 weight scale initializer in
            slot 5 and, in slot 6, a bias computed by a ``Mul`` of the fp16 sea.
        Expected: the weight in fp16, the weight scale initializer untouched, the bias read
            through a cast to FLOAT and the features through a cast to FLOAT16.
        Check: the initializer types, the node's slots 0, 5 and 6 and their cast targets.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [8, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 6])
        inits = [
            helper.make_tensor("w", TensorProto.FLOAT, [6, 27, 4], np.ones((6, 27, 4), np.float32)),
            helper.make_tensor("pairs", TensorProto.INT32, [27, 8], np.zeros((27, 8), np.int32)),
            helper.make_tensor("splits", TensorProto.INT32, [4], np.zeros(4, np.int32)),
            helper.make_tensor("argsort", TensorProto.INT32, [4], np.zeros(4, np.int32)),
            helper.make_tensor("weight_scale", TensorProto.FLOAT, [0], np.zeros(0, np.float32)),
            helper.make_tensor("bias_raw", TensorProto.FLOAT, [6], np.ones(6, np.float32)),
            helper.make_tensor("two", TensorProto.FLOAT, [1], np.array([2.0], np.float32)),
        ]
        nodes = [
            helper.make_node("Mul", ["bias_raw", "two"], ["bias"], name="mul"),
            helper.make_node(
                "ImplicitGemm",
                ["x", "w", "pairs", "splits", "argsort", "weight_scale", "bias"],
                ["y"],
                domain="autoware",
                name="gemm",
            ),
        ]
        graph = helper.make_graph(nodes, "implicit_gemm", [x], [y], inits)

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        dtypes = {i.name: i.data_type for i in converted.graph.initializer}
        self.assertEqual(dtypes["w"], TensorProto.FLOAT16)
        self.assertEqual(dtypes["weight_scale"], TensorProto.FLOAT)
        gemm = next(n for n in converted.graph.node if n.op_type == "ImplicitGemm")
        casts = cast_targets(converted)
        self.assertEqual(gemm.input[5], "weight_scale")
        self.assertEqual(casts[gemm.input[6]], TensorProto.FLOAT)
        self.assertEqual(casts[gemm.input[0]], TensorProto.FLOAT16)


class TestCastGraphToFp16Islands(OnnxCastTestCase):
    """The fp32-only ops stay fp32 islands, with one cast per float edge to the fp16 sea."""

    def test_cast_graph_to_fp16_keeps_a_float_range_fp32(self) -> None:
        """Test that a float ``Range`` keeps its fp32 inputs and feeds the sea through a cast.

        Input: a ``Range`` over fp32 initializers, one of which a sea ``Mul`` also reads,
            added to a plugin op's output.
        Expected: the ``Range`` reads the fp32 initializers, the ``Mul`` an fp16 twin of the
            shared one, and the ``Add`` reads the ``Range`` through a cast.
        Check: the initializer types, the node inputs, the producer of the ``Add`` input and
            the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["mid"], domain="autoware", name="plugin"),
                helper.make_node("Range", ["start", "limit", "delta"], ["r"], name="range"),
                helper.make_node("Mul", ["r", "delta"], ["scaled"], name="mul"),
                helper.make_node("Add", ["mid", "scaled"], ["y"], name="add"),
            ],
            "range_graph",
            [x],
            [y],
            [
                float_scalar("start", 0.0),
                float_scalar("limit", 4.0),
                float_scalar("delta", 1.0),
            ],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        inits = {i.name: i.data_type for i in converted.graph.initializer}
        for name in ("start", "limit", "delta"):
            self.assertEqual(inits[name], TensorProto.FLOAT)
        self.assertEqual(inits["delta__fp16"], TensorProto.FLOAT16)
        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(nodes["range"].input, ["start", "limit", "delta"])
        self.assertEqual(nodes["mul"].input[1], "delta__fp16")
        range_reader = producer(converted, nodes["mul"].input[0])
        self.assertEqual(range_reader.op_type, "Cast")
        self.assertEqual(range_reader.input, ["r"])
        self.assertEqual(cast_targets(converted)[nodes["mul"].input[0]], TensorProto.FLOAT16)
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_leaves_an_integer_range_alone(self) -> None:
        """Test that no cast is put on the integer edges of a ``Range``.

        Input: a ``Range`` over int64 initializers whose result a sea ``Cast`` lifts to FLOAT.
        Expected: the ``Range`` and its inputs untouched; the only reader of its result is the
            original cast, now to FLOAT16.
        Check: the initializer types, the node inputs and the casts reading the result.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["mid"], domain="autoware", name="plugin"),
                helper.make_node("Range", ["start", "limit", "delta"], ["r"], name="range"),
                helper.make_node("Cast", ["r"], ["r_float"], to=TensorProto.FLOAT, name="lift"),
                helper.make_node("Add", ["mid", "r_float"], ["y"], name="add"),
            ],
            "integer_range_graph",
            [x],
            [y],
            [
                helper.make_tensor("start", TensorProto.INT64, [], [0]),
                helper.make_tensor("limit", TensorProto.INT64, [], [4]),
                helper.make_tensor("delta", TensorProto.INT64, [], [1]),
            ],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        self.assertEqual({i.data_type for i in converted.graph.initializer}, {TensorProto.INT64})
        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(nodes["range"].input, ["start", "limit", "delta"])
        readers = [node.name for node in converted.graph.node if "r" in node.input]
        self.assertEqual(readers, ["lift"])
        self.assertEqual(cast_targets(converted)["r_float"], TensorProto.FLOAT16)
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_splits_a_cast_feeding_both_the_island_and_the_sea(self) -> None:
        """Test that a cast to FLOAT read by an island and by the sea is split in two.

        Input: an int64 input cast to FLOAT, read as the limit of a ``Range`` and by a plugin
            op.
        Expected: the original cast stays FLOAT for the ``Range``; the plugin op reads an fp16
            twin cast from the same int64 source, not from the fp32 cast.
        Check: both cast targets, the twin's input, the readers' inputs and the ONNX checker.
        """
        limit = helper.make_tensor_value_info("limit", TensorProto.INT64, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["num"])
        graph = helper.make_graph(
            [
                helper.make_node("Cast", ["limit"], ["lifted"], to=TensorProto.FLOAT, name="lift"),
                helper.make_node("Range", ["start", "lifted", "delta"], ["r"], name="range"),
                helper.make_node(
                    "PluginOp", ["lifted"], ["sea_out"], domain="autoware", name="plugin"
                ),
                helper.make_node("Add", ["r", "sea_out"], ["y"], name="join"),
            ],
            "split_cast",
            [limit],
            [y],
            [float_scalar("start", 0.0), float_scalar("delta", 1.0)],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        casts = cast_targets(converted)
        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(casts["lifted"], TensorProto.FLOAT)
        self.assertEqual(casts["lifted__fp16"], TensorProto.FLOAT16)
        self.assertEqual(nodes["lifted__fp16"].input, ["limit"])
        self.assertEqual(nodes["plugin"].input, ["lifted__fp16"])
        self.assertEqual(nodes["range"].input[1], "lifted")
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_keeps_node_order_when_an_island_reads_a_sea_graph_output(
        self,
    ) -> None:
        """Test that the nodes stay in topological order when an island reads a sea output.

        Input: a plugin op whose output ``limit`` is an fp32 graph output and the limit of a
            ``Range``.
        Expected: every node reads tensors produced before it, and both graph outputs keep
            their names.
        Check: the ONNX checker, a walk over the node order and the output names.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [])
        limit = helper.make_tensor_value_info("limit", TensorProto.FLOAT, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["num"])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["limit"], domain="autoware", name="plugin"),
                helper.make_node("Range", ["start", "limit", "delta"], ["y"], name="range"),
            ],
            "sea_output_read_by_island",
            [x],
            [limit, y],
            [float_scalar("start", 0.0), float_scalar("delta", 1.0)],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        onnx.checker.check_model(converted, full_check=True)
        produced: set[str] = {i.name for i in converted.graph.initializer}
        produced |= {i.name for i in converted.graph.input}
        for node in converted.graph.node:
            self.assertFalse(set(node.input) - produced, f"{node.name} reads before it is produced")
            produced |= set(node.output)
        self.assertEqual({output.name for output in converted.graph.output}, {"limit", "y"})

    def test_cast_graph_to_fp16_refuses_an_island_edge_the_graph_does_not_type(self) -> None:
        """Test that an island input of unknown type is refused instead of taken for FLOAT.

        Input: a ``Range`` whose limit a plugin op produces without a ``value_info`` entry.
        Expected: the cast is refused, naming the tensor.
        Check: ``ValueError`` matching ``cannot type tensor 'limit'``.
        """
        graph = self._range_after_plugin_graph()

        with self.assertRaisesRegex(ValueError, "cannot type tensor 'limit'"):
            self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

    def test_cast_graph_to_fp16_casts_a_declared_plugin_edge_into_an_island(self) -> None:
        """Test that a plugin output declared FLOAT gets its cast into the island.

        Input: the ``Range`` after a plugin op, with ``value_info`` declaring the limit FLOAT.
        Expected: the ``Range`` reads the limit through a cast to FLOAT.
        Check: the ``Range`` input name and the target of that cast.
        """
        graph = self._range_after_plugin_graph()
        graph.value_info.append(helper.make_tensor_value_info("limit", TensorProto.FLOAT, None))

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_OPSET_IMPORTS))

        range_node = next(node for node in converted.graph.node if node.name == "range")
        self.assertEqual(range_node.input[1], "limit__fp32")
        self.assertEqual(cast_targets(converted)["limit__fp32"], TensorProto.FLOAT)

    @staticmethod
    def _range_after_plugin_graph() -> onnx.GraphProto:
        """Return a graph whose ``Range`` reads its limit from an undeclared plugin output."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["num"])
        return helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["limit"], domain="autoware", name="plugin"),
                helper.make_node("Range", ["start", "limit", "delta"], ["y"], name="range"),
            ],
            "untyped_plugin_edge",
            [x],
            [y],
            [float_scalar("start", 0.0), float_scalar("delta", 1.0)],
        )


if __name__ == "__main__":
    unittest.main()
