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

"""Unit tests for the fp16 cast of graphs with Q/DQ nodes."""

from __future__ import annotations

import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.deployment.tests.onnx_cast_fixtures import (
    OnnxCastTestCase,
    cast_targets,
    producer,
)

_QDQ_OPSET_IMPORTS = [helper.make_opsetid("", 19), helper.make_opsetid("autoware", 1)]

#: Not representable in fp16, so a round trip through fp16 would show.
_SCALE = np.float32(1e-4)


def _qdq(data: str, output: str, tag: str) -> list[onnx.NodeProto]:
    """Return a Q/DQ pair named ``q<tag>`` / ``dq<tag>`` reading the initializers ``s`` and ``zp``.

    Args:
        data: Tensor the quantize reads.
        output: Tensor the dequantize writes.
        tag: Suffix of the two node names and of the quantized tensor.

    Returns:
        The quantize node and the dequantize node.
    """
    return [
        helper.make_node("QuantizeLinear", [data, "s", "zp"], [f"q{tag}"], name=f"q{tag}"),
        helper.make_node("DequantizeLinear", [f"q{tag}", "s", "zp"], [output], name=f"dq{tag}"),
    ]


def _qdq_initializers() -> list[onnx.TensorProto]:
    """Return the scalar scale ``s`` and the int8 zero point ``zp`` that ``_qdq`` reads."""
    return [
        helper.make_tensor("s", TensorProto.FLOAT, [], [_SCALE]),
        helper.make_tensor("zp", TensorProto.INT8, [], [0]),
    ]


def _square_weight(name: str, size: int) -> onnx.TensorProto:
    """Return an fp32 identity matrix initializer.

    Args:
        name: Initializer name.
        size: Number of rows and columns.

    Returns:
        The initializer.
    """
    return numpy_helper.from_array(np.eye(size, dtype=np.float32), name=name)


def _conv_qdq_model(opset: int) -> onnx.ModelProto:
    """Return a plugin op followed by a ``Conv`` with Q/DQ on its input and on its weight.

    Args:
        opset: Version of the default opset.

    Returns:
        The fp32 model.
    """
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    weight = helper.make_tensor(
        "w", TensorProto.FLOAT, [2, 2, 1, 1], np.eye(2, dtype=np.float32).flatten()
    )
    graph = helper.make_graph(
        [
            helper.make_node("PluginOp", ["x"], ["mid"], domain="autoware", name="plugin"),
            *_qdq("mid", "dq", tag=""),
            *_qdq("w", "wdq", tag="_w"),
            helper.make_node("Conv", ["dq", "wdq"], ["conv_out"], name="conv"),
            helper.make_node("Relu", ["conv_out"], ["y"], name="relu"),
        ],
        f"conv_qdq_graph_{opset}",
        [x],
        [y],
        [weight, *_qdq_initializers()],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset), helper.make_opsetid("autoware", 1)],
    )


class TestCastGraphToFp16LinearIslands(OnnxCastTestCase):
    """The Q/DQ of a Gemm/MatMul stay an fp32 island: no cast inside, one at each edge."""

    def test_cast_graph_to_fp16_keeps_qdq_islands_fp32_without_inner_casts(self) -> None:
        """Test that the Q/DQ around a ``Gemm`` stay fp32 while other Q/DQ go fp16.

        Input: plugin op -> Q/DQ -> ``Gemm`` (Q/DQ weight, bias) -> ``Relu`` -> Q/DQ ->
            ``Mul``, every Q/DQ reading the same scale of 1e-4.
        Expected: scale, weight and bias of the island fp32 and unchanged, no cast between
            the DQs and the ``Gemm``, one cast after the ``Gemm``, the second Q/DQ pair on an
            fp16 twin of the scale, and no fp16 -> fp32 cast pair anywhere.
        Check: initializer types and the scale value, node inputs, the producer of the
            ``Relu`` input, a walk over the casts and the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        ones = np.ones(4, dtype=np.float32)
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x", "g"], ["mid"], domain="autoware", name="plugin"),
                *_qdq("mid", "dq", tag=""),
                *_qdq("w", "wdq", tag="_w"),
                helper.make_node("Gemm", ["dq", "wdq", "b"], ["gemm_out"], name="gemm"),
                helper.make_node("Relu", ["gemm_out"], ["relu_out"], name="relu"),
                *_qdq("relu_out", "dq2", tag="2"),
                helper.make_node("Mul", ["dq2", "g2"], ["y"], name="mul"),
            ],
            "qdq_island_graph",
            [x],
            [y],
            [
                _square_weight("w", 4),
                helper.make_tensor("b", TensorProto.FLOAT, [4], np.zeros(4, dtype=np.float32)),
                helper.make_tensor("g", TensorProto.FLOAT, [4], ones),
                helper.make_tensor("g2", TensorProto.FLOAT, [4], ones),
                *_qdq_initializers(),
            ],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

        inits = {i.name: i for i in converted.graph.initializer}
        self.assertEqual(inits["s"].data_type, TensorProto.FLOAT)
        self.assertEqual(numpy_helper.to_array(inits["s"]), _SCALE)
        self.assertEqual(inits["w"].data_type, TensorProto.FLOAT)
        self.assertEqual(inits["b"].data_type, TensorProto.FLOAT)
        self.assertEqual(inits["g2"].data_type, TensorProto.FLOAT16)
        self.assertEqual(inits["g"].data_type, TensorProto.FLOAT16)

        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(nodes["gemm"].input[0], nodes["dq"].output[0])
        self.assertEqual(nodes["gemm"].input[1], nodes["dq_w"].output[0])
        for name in ("q", "dq", "q_w", "dq_w"):
            self.assertEqual(nodes[name].input[1], "s")
        relu_source = producer(converted, nodes["relu"].input[0])
        self.assertEqual(relu_source.op_type, "Cast")
        self.assertEqual(relu_source.input[0], nodes["gemm"].output[0])
        self.assertEqual(nodes["q2"].input[0], nodes["relu"].output[0])
        for name in ("q2", "dq2"):
            self.assertEqual(nodes[name].input[1], "s__fp16")
        self.assertEqual(inits["s__fp16"].data_type, TensorProto.FLOAT16)

        casts = cast_targets(converted)
        for node in converted.graph.node:
            if node.op_type == "Cast" and casts[node.output[0]] == TensorProto.FLOAT:
                self.assertNotEqual(
                    casts.get(node.input[0]), TensorProto.FLOAT16, f"round trip at {node.name}"
                )
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_keeps_fp8_qdq_islands_fp32_without_inner_casts(self) -> None:
        """Test that TensorRT-domain FP8 Q/DQ around a ``MatMul`` stay fp32.

        Input: plugin op -> FP8 Q/DQ -> ``MatMul`` (FP8 Q/DQ weight) -> ``Mul``, the scale of
            1e-4 coming from a ``Constant`` node, as modelopt's FP8 export writes it.
        Expected: the scale ``Constant`` and the weight fp32 and unchanged, no cast between
            the DQs and the ``MatMul``, the sea's initializer in fp16.
        Check: the ``Constant`` attribute type and value, initializer types and node inputs.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        scale_tensor = helper.make_tensor("s_value", TensorProto.FLOAT, [], [_SCALE])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x", "g"], ["mid"], domain="autoware", name="plugin"),
                helper.make_node("Constant", [], ["s"], name="s_const", value=scale_tensor),
                helper.make_node(
                    "TRT_FP8QuantizeLinear", ["mid", "s"], ["q"], domain="trt", name="q"
                ),
                helper.make_node(
                    "TRT_FP8DequantizeLinear", ["q", "s"], ["dq"], domain="trt", name="dq"
                ),
                helper.make_node(
                    "TRT_FP8QuantizeLinear", ["w", "s"], ["wq"], domain="trt", name="wq"
                ),
                helper.make_node(
                    "TRT_FP8DequantizeLinear", ["wq", "s"], ["wdq"], domain="trt", name="wdq"
                ),
                helper.make_node("MatMul", ["dq", "wdq"], ["mm_out"], name="matmul"),
                helper.make_node("Mul", ["mm_out", "g"], ["y"], name="mul"),
            ],
            "fp8_island_graph",
            [x],
            [y],
            [
                _square_weight("w", 4),
                helper.make_tensor("g", TensorProto.FLOAT, [4], np.ones(4, dtype=np.float32)),
            ],
        )
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("autoware", 1),
                helper.make_opsetid("trt", 1),
            ],
        )

        converted = self.cast_to_fp16(model)

        nodes = {n.name: n for n in converted.graph.node}
        scale_attr = next(a for a in nodes["s_const"].attribute if a.name == "value")
        self.assertEqual(scale_attr.t.data_type, TensorProto.FLOAT)
        self.assertEqual(numpy_helper.to_array(scale_attr.t), _SCALE)
        inits = {i.name: i for i in converted.graph.initializer}
        self.assertEqual(inits["w"].data_type, TensorProto.FLOAT)
        self.assertEqual(inits["g"].data_type, TensorProto.FLOAT16)
        self.assertEqual(nodes["matmul"].input[0], nodes["dq"].output[0])
        self.assertEqual(nodes["matmul"].input[1], nodes["wdq"].output[0])
        for name in ("q", "dq", "wq", "wdq"):
            self.assertEqual(nodes[name].input[1], nodes["s_const"].output[0])

    def test_cast_graph_to_fp16_islands_a_layout_hop_between_dq_and_matmul(self) -> None:
        """Test that layout ops between a DQ and its ``MatMul`` join the island.

        Input: a weight Q/DQ reaching a ``MatMul`` through ``Reshape -> Transpose``, the
            ``MatMul`` followed by a ``Relu``.
        Expected: no cast on the way from the DQ to the ``MatMul``, the int64 shape
            untouched, scale and weight fp32, and one cast between ``MatMul`` and ``Relu``.
        Check: node inputs, initializer types, the producer of the ``Relu`` input and the
            ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["mid"], domain="autoware", name="plugin"),
                *_qdq("mid", "dq", tag=""),
                *_qdq("w", "wdq", tag="_w"),
                helper.make_node("Reshape", ["wdq", "new_shape"], ["w_r"], name="reshape"),
                helper.make_node("Transpose", ["w_r"], ["w_t"], name="transpose", perm=[1, 0]),
                helper.make_node("MatMul", ["dq", "w_t"], ["mm"], name="matmul"),
                helper.make_node("Relu", ["mm"], ["y"], name="relu"),
            ],
            "layout_hop_island",
            [x],
            [y],
            [
                _square_weight("w", 4),
                helper.make_tensor("new_shape", TensorProto.INT64, [2], [4, 4]),
                *_qdq_initializers(),
            ],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

        nodes = {n.name: n for n in converted.graph.node}
        inits = {i.name: i for i in converted.graph.initializer}
        self.assertEqual(nodes["reshape"].input, ["wdq", "new_shape"])
        self.assertEqual(nodes["transpose"].input, ["w_r"])
        self.assertEqual(nodes["matmul"].input, ["dq", "w_t"])
        self.assertEqual(inits["new_shape"].data_type, TensorProto.INT64)
        self.assertEqual(inits["s"].data_type, TensorProto.FLOAT)
        self.assertEqual(inits["w"].data_type, TensorProto.FLOAT)
        relu_source = producer(converted, nodes["relu"].input[0])
        self.assertEqual(relu_source.op_type, "Cast")
        self.assertEqual(relu_source.input[0], "mm")
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_splits_a_cast_feeding_both_the_island_and_the_sea(self) -> None:
        """Test that a cast to FLOAT read by a linear island and by the sea is split in two.

        Input: an int64 input cast to FLOAT, read by a ``MatMul`` with a Q/DQ weight and by a
            plugin op.
        Expected: the original cast stays FLOAT for the ``MatMul``; the plugin op reads an
            fp16 twin cast from the int64 source.
        Check: both cast targets, the twin's input, the readers' inputs and the ONNX checker.
        """
        idx = helper.make_tensor_value_info("idx", TensorProto.INT64, [4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 4])
        graph = helper.make_graph(
            [
                helper.make_node("Cast", ["idx"], ["lifted"], to=TensorProto.FLOAT, name="lift"),
                *_qdq("w", "wdq", tag="_w"),
                helper.make_node("MatMul", ["wdq", "lifted"], ["island_out"], name="island_mul"),
                helper.make_node(
                    "PluginOp", ["lifted"], ["sea_out"], domain="autoware", name="plugin"
                ),
                helper.make_node("Add", ["island_out", "sea_out"], ["y"], name="join"),
            ],
            "split_cast_qdq",
            [idx],
            [y],
            [_square_weight("w", 4), *_qdq_initializers()],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

        casts = cast_targets(converted)
        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(casts["lifted"], TensorProto.FLOAT)
        self.assertEqual(casts["lifted__fp16"], TensorProto.FLOAT16)
        self.assertEqual(nodes["lifted__fp16"].input, ["idx"])
        self.assertEqual(nodes["plugin"].input, ["lifted__fp16"])
        self.assertEqual(nodes["island_mul"].input[1], "lifted")
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_keeps_node_order_when_a_linear_island_reads_a_sea_graph_output(
        self,
    ) -> None:
        """Test that the nodes stay in topological order when a linear island reads a sea output.

        Input: a plugin op whose output ``shared`` is an fp32 graph output and an input of a
            ``MatMul`` with a Q/DQ weight.
        Expected: every node reads tensors produced before it, and both graph outputs keep
            their names.
        Check: the ONNX checker, a walk over the node order and the output names.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 4])
        shared = helper.make_tensor_value_info("shared", TensorProto.FLOAT, [4, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 4])
        graph = helper.make_graph(
            [
                helper.make_node("PluginOp", ["x"], ["shared"], domain="autoware", name="plugin"),
                *_qdq("w", "wdq", tag="_w"),
                helper.make_node("MatMul", ["wdq", "shared"], ["y"], name="island_mul"),
            ],
            "sea_output_read_by_linear_island",
            [x],
            [shared, y],
            [_square_weight("w", 4), *_qdq_initializers()],
        )

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

        onnx.checker.check_model(converted, full_check=True)
        produced: set[str] = {i.name for i in converted.graph.initializer}
        produced |= {i.name for i in converted.graph.input}
        for node in converted.graph.node:
            self.assertFalse(set(node.input) - produced, f"{node.name} reads before it is produced")
            produced |= set(node.output)
        self.assertEqual({output.name for output in converted.graph.output}, {"shared", "y"})


class TestCastGraphToFp16IslandEdgeTypes(OnnxCastTestCase):
    """Island boundary casts go by edge type: integer edges are not cast, untyped ones are refused."""

    def test_cast_graph_to_fp16_never_casts_a_shape_read_from_a_sea_dq(self) -> None:
        """Test that the int64 result of a ``Shape`` after a Q/DQ pair is not cast.

        Input: Q/DQ -> ``Shape`` -> ``ConstantOfShape``, without ``value_info``.
        Expected: no cast reads the shape, and ``ConstantOfShape`` reads it directly.
        Check: the inputs of the casts, the ``ConstantOfShape`` input and the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                *_qdq("x", "dq", tag=""),
                helper.make_node("Shape", ["dq"], ["shp"], name="shape"),
                helper.make_node(
                    "ConstantOfShape",
                    ["shp"],
                    ["y"],
                    name="cos",
                    value=helper.make_tensor("v", TensorProto.FLOAT, [1], [1.0]),
                ),
            ],
            "shape_from_qdq",
            [x],
            [y],
            _qdq_initializers(),
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
        onnx.checker.check_model(model, full_check=True)

        converted = self.cast_to_fp16(model)

        onnx.checker.check_model(converted, full_check=True)
        cast_inputs = [node.input[0] for node in converted.graph.node if node.op_type == "Cast"]
        self.assertNotIn("shp", cast_inputs)
        cos = next(node for node in converted.graph.node if node.name == "cos")
        self.assertEqual(cos.input[0], "shp")

    def test_cast_graph_to_fp16_never_casts_a_shape_read_by_an_island_reshape(self) -> None:
        """Test that the int64 shape input of a ``Reshape`` inside an island is not cast.

        Input: ``Shape(x)`` feeding ``Reshape(DQ(x), shape) -> MatMul -> Relu``, without
            ``value_info``.
        Expected: the ``Reshape`` reads the DQ and the shape directly, and the ``MatMul``
            result reaches the ``Relu`` through a cast to FLOAT16.
        Check: the inputs of the casts, the ``Reshape`` inputs and the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["shp"], name="shape"),
                *_qdq("x", "dq", tag=""),
                helper.make_node("Reshape", ["dq", "shp"], ["r"], name="reshape"),
                helper.make_node("MatMul", ["r", "w"], ["mm"], name="matmul"),
                helper.make_node("Relu", ["mm"], ["y"], name="relu_sea"),
            ],
            "shape_into_island",
            [x],
            [y],
            [*_qdq_initializers(), _square_weight("w", 3)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
        onnx.checker.check_model(model, full_check=True)

        converted = self.cast_to_fp16(model)

        onnx.checker.check_model(converted, full_check=True)
        casts_by_input = {
            node.input[0]: cast_targets(converted)[node.output[0]]
            for node in converted.graph.node
            if node.op_type == "Cast"
        }
        self.assertNotIn("shp", casts_by_input)
        reshape = next(node for node in converted.graph.node if node.name == "reshape")
        self.assertEqual(reshape.input, ["dq", "shp"])
        self.assertEqual(casts_by_input.get("mm"), TensorProto.FLOAT16)

    def test_cast_graph_to_fp16_leaves_integer_outputs_of_the_sea_alone(self) -> None:
        """Test that the int64 indices of a ``MaxPool`` between Q/DQ pairs are not cast.

        Input: Q/DQ -> ``MaxPool`` with indices -> Q/DQ, the indices lifted to FLOAT by a
            ``Cast`` that is a graph output. fp16 holds integers exactly only up to 2048.
        Expected: the original cast reads the int64 indices directly and is their only reader.
        Check: the cast's input, the readers of ``indices`` and the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])
        idx_f = helper.make_tensor_value_info("idx_f", TensorProto.FLOAT, [1, 1, 2, 2])
        graph = helper.make_graph(
            [
                *_qdq("x", "dq", tag=""),
                helper.make_node(
                    "MaxPool",
                    ["dq"],
                    ["pooled", "indices"],
                    name="pool",
                    kernel_shape=[2, 2],
                    strides=[2, 2],
                ),
                *_qdq("pooled", "y", tag="2"),
                helper.make_node(
                    "Cast", ["indices"], ["idx_f"], to=TensorProto.FLOAT, name="idx_cast"
                ),
            ],
            "maxpool_indices",
            [x],
            [y, idx_f],
            _qdq_initializers(),
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
        onnx.checker.check_model(model, full_check=True)

        converted = self.cast_to_fp16(model)

        onnx.checker.check_model(converted, full_check=True)
        idx_cast = next(node for node in converted.graph.node if node.name == "idx_cast")
        self.assertEqual(idx_cast.input[0], "indices")
        readers = [node.name for node in converted.graph.node if "indices" in node.input]
        self.assertEqual(readers, ["idx_cast"])

    def test_cast_graph_to_fp16_refuses_a_linear_island_edge_the_graph_does_not_type(self) -> None:
        """Test that a ``MatMul`` input of unknown type is refused instead of taken for FLOAT.

        Input: a ``MatMul`` reading a DQ and an undeclared plugin output ``pairs``.
        Expected: the cast is refused, naming the tensor.
        Check: ``ValueError`` matching ``cannot type tensor 'pairs'``.
        """
        graph = self._matmul_after_plugin_graph()

        with self.assertRaisesRegex(ValueError, "cannot type tensor 'pairs'"):
            self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

    def test_cast_graph_to_fp16_casts_a_declared_plugin_edge_into_a_linear_island(self) -> None:
        """Test that a plugin output declared FLOAT gets its cast into a linear island.

        Input: the ``MatMul`` reading a DQ and a plugin output, with ``value_info`` declaring
            the plugin output FLOAT.
        Expected: the ``MatMul`` reads the plugin output through a cast and the DQ directly.
        Check: both ``MatMul`` input names.
        """
        graph = self._matmul_after_plugin_graph()
        graph.value_info.append(helper.make_tensor_value_info("pairs", TensorProto.FLOAT, None))

        converted = self.cast_to_fp16(helper.make_model(graph, opset_imports=_QDQ_OPSET_IMPORTS))

        matmul = next(node for node in converted.graph.node if node.name == "matmul")
        self.assertEqual(matmul.input, ["dq", "pairs__fp32"])

    @staticmethod
    def _matmul_after_plugin_graph() -> onnx.GraphProto:
        """Return a graph whose ``MatMul`` reads a DQ and an undeclared plugin output."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        return helper.make_graph(
            [
                helper.make_node("IndexOp", ["x"], ["pairs"], domain="autoware", name="index"),
                *_qdq("x", "dq", tag=""),
                helper.make_node("MatMul", ["dq", "pairs"], ["y"], name="matmul"),
            ],
            "untyped_plugin_edge_qdq",
            [x],
            [y],
            _qdq_initializers(),
        )


class TestCastGraphToFp16ConvQdq(OnnxCastTestCase):
    """Conv-side Q/DQ go fp16 with the sea, which needs opset 19 and no fp16 underflow."""

    def test_cast_graph_to_fp16_retypes_conv_qdq_to_fp16_with_no_island(self) -> None:
        """Test that the Q/DQ around a ``Conv`` go fp16 without any cast between them.

        Input: plugin op -> Q/DQ -> ``Conv`` (Q/DQ weight) -> ``Relu`` at opset 19.
        Expected: scale and weight in fp16, the zero point still int8, and the only casts
            the ones at the graph input and output.
        Check: initializer types, node inputs, the cast outputs and the ONNX checker.
        """
        converted = self.cast_to_fp16(_conv_qdq_model(opset=19))

        inits = {i.name: i for i in converted.graph.initializer}
        self.assertEqual(inits["s"].data_type, TensorProto.FLOAT16)
        self.assertEqual(inits["w"].data_type, TensorProto.FLOAT16)
        self.assertEqual(inits["zp"].data_type, TensorProto.INT8)
        nodes = {n.name: n for n in converted.graph.node}
        self.assertEqual(nodes["conv"].input, ["dq", "wdq"])
        self.assertEqual(nodes["q"].input[0], "mid")
        self.assertEqual(sorted(cast_targets(converted)), ["x__fp16", "y"])
        onnx.checker.check_model(converted, full_check=True)

    def test_cast_graph_to_fp16_refuses_fp16_qdq_below_opset_19(self) -> None:
        """Test that conv-side Q/DQ are refused below the opset that allows fp16 Q/DQ.

        Input: the conv Q/DQ graph at opset 17.
        Expected: the cast is refused, naming the opset it needs.
        Check: ``ValueError`` matching ``opset 19``.
        """
        with self.assertRaisesRegex(ValueError, "opset 19"):
            self.cast_to_fp16(_conv_qdq_model(opset=17))

    def test_conv_qdq_scale_that_underflows_fp16_is_refused(self) -> None:
        """Test that a conv-side scale that becomes zero in fp16 is refused.

        Input: a per-channel weight Q/DQ before a ``Conv`` with the scales ``[0.01, 1e-9]``.
        Expected: the cast is refused; 1e-9 is below fp16's smallest subnormal.
        Check: ``ValueError`` matching ``underflow``.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
        graph = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["w", "s", "zp"], ["wq"], axis=0, name="q"),
                helper.make_node("DequantizeLinear", ["wq", "s", "zp"], ["wdq"], axis=0, name="dq"),
                helper.make_node("Conv", ["x", "wdq"], ["y"], name="conv"),
            ],
            "conv_qdq_underflow",
            [x],
            [y],
            [
                helper.make_tensor("s", TensorProto.FLOAT, [2], np.array([0.01, 1e-9], np.float32)),
                helper.make_tensor("zp", TensorProto.INT8, [2], np.zeros(2, np.int8)),
                helper.make_tensor(
                    "w", TensorProto.FLOAT, [2, 2, 1, 1], np.ones((2, 2, 1, 1), np.float32)
                ),
            ],
        )

        with self.assertRaisesRegex(ValueError, "underflow"):
            self.cast_to_fp16(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]))


if __name__ == "__main__":
    unittest.main()
