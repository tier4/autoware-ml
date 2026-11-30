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

"""Unit tests for reading the element types of an ONNX graph's tensors."""

from __future__ import annotations

import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.deployment.onnx.dtypes import is_float, tensor_types


class TestTensorTypes(unittest.TestCase):
    """Element types come from the graph's declarations, its Q/DQ parameters and inference."""

    def test_is_float_counts_fp32_and_fp16_only(self) -> None:
        """Test that only fp32 and fp16 count as float.

        Input: the element types FLOAT, FLOAT16, DOUBLE, INT64 and ``None``.
        Expected: ``True`` for the first two, ``False`` for the rest.
        Check: the return value for each.
        """
        self.assertTrue(is_float(TensorProto.FLOAT))
        self.assertTrue(is_float(TensorProto.FLOAT16))
        self.assertFalse(is_float(TensorProto.DOUBLE))
        self.assertFalse(is_float(TensorProto.INT64))
        self.assertFalse(is_float(None))

    def test_tensor_types_reads_declarations_and_infers_standard_ops(self) -> None:
        """Test that declared tensors and the outputs of standard ops are typed.

        Input: ``Shape(x) -> shape``, ``Constant -> one``, ``Add(x, one) -> y`` with an fp32
            graph input and output and an int64 initializer nobody reads.
        Expected: FLOAT for ``x``, ``one`` and ``y``, INT64 for the initializer and ``shape``.
        Check: the entries of the returned mapping.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["shape"], name="shape"),
                helper.make_node(
                    "Constant",
                    [],
                    ["one"],
                    name="one_const",
                    value=numpy_helper.from_array(np.float32(1.0), "one_value"),
                ),
                helper.make_node("Add", ["x", "one"], ["y"], name="add"),
            ],
            "declared",
            [x],
            [y],
            [helper.make_tensor("axes", TensorProto.INT64, [1], [0])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        types = tensor_types(model)

        self.assertEqual(types["x"], TensorProto.FLOAT)
        self.assertEqual(types["one"], TensorProto.FLOAT)
        self.assertEqual(types["y"], TensorProto.FLOAT)
        self.assertEqual(types["axes"], TensorProto.INT64)
        self.assertEqual(types["shape"], TensorProto.INT64)

    def test_tensor_types_types_qdq_outputs_from_their_parameters(self) -> None:
        """Test that Q/DQ outputs are typed from the zero point and the scale.

        Input: ``QuantizeLinear -> DequantizeLinear -> Relu`` with an fp32 scale and an int8
            zero point, and a TensorRT-domain FP8 pair with a scale only.
        Expected: INT8 after the quantize, FLOAT after the dequantize and the ``Relu``,
            FLOAT8E4M3FN after the FP8 quantize and FLOAT after the FP8 dequantize.
        Check: the entries of the returned mapping.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["q"], name="q"),
                helper.make_node("DequantizeLinear", ["q", "s", "zp"], ["dq"], name="dq"),
                helper.make_node("Relu", ["dq"], ["act"], name="relu"),
                helper.make_node("TRT_FP8QuantizeLinear", ["act", "s"], ["q8"], domain="trt"),
                helper.make_node("TRT_FP8DequantizeLinear", ["q8", "s"], ["y"], domain="trt"),
            ],
            "quantized",
            [x],
            [y],
            [
                helper.make_tensor("s", TensorProto.FLOAT, [], [0.1]),
                helper.make_tensor("zp", TensorProto.INT8, [], [0]),
            ],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("trt", 1)]
        )

        types = tensor_types(model)

        self.assertEqual(types["q"], TensorProto.INT8)
        self.assertEqual(types["dq"], TensorProto.FLOAT)
        self.assertEqual(types["act"], TensorProto.FLOAT)
        self.assertEqual(types["q8"], TensorProto.FLOAT8E4M3FN)
        self.assertEqual(types["y"], TensorProto.FLOAT)

    def test_tensor_types_leaves_an_undeclared_custom_op_output_out(self) -> None:
        """Test that a custom op's output is typed by ``value_info`` only.

        Input: a custom-domain node producing ``pairs``, without and then with a
            ``value_info`` entry declaring it INT32.
        Expected: no entry for ``pairs`` at first, INT32 once declared.
        Check: membership in the returned mapping, then the entry.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("IndexOp", ["x"], ["pairs"], domain="autoware", name="index"),
                helper.make_node("Relu", ["x"], ["y"], name="relu"),
            ],
            "custom",
            [x],
            [y],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("autoware", 1)]
        )

        self.assertNotIn("pairs", tensor_types(model))

        model.graph.value_info.append(
            helper.make_tensor_value_info("pairs", TensorProto.INT32, None)
        )
        self.assertEqual(tensor_types(model)["pairs"], TensorProto.INT32)


if __name__ == "__main__":
    unittest.main()
