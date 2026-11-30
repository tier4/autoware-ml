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

"""Unit tests for the choice of the fp16 conversion from the graph."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.deployment.onnx.convert import convert_onnx_precision
from autoware_ml.utils.onnx_precision import OnnxPrecision


class TestFp16ConversionDispatch(unittest.TestCase):
    """The fp16 conversion sends Q/DQ and plugin graphs to the island cast, others to the plain one."""

    def setUp(self) -> None:
        """Give each test its own directory for the ONNX file."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def test_fp16_conversion_keeps_the_qdq_of_a_quantized_linear_layer_exact(self) -> None:
        """Test that a graph with Q/DQ nodes is converted by the Q/DQ-aware cast.

        Input: ``QuantizeLinear -> DequantizeLinear -> Gemm`` with a scale of 1e-4, which fp16
            cannot represent.
        Expected: the scale and the weight still fp32 with the scale's value unchanged, the
            ``Gemm`` reading the dequantize directly, fp32 graph I/O.
        Check: the initializer types and value, the ``Gemm`` input, the I/O element types and
            the ONNX checker.
        """
        graph = helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["q"], name="q"),
                helper.make_node("DequantizeLinear", ["q", "s", "zp"], ["dq"], name="dq"),
                helper.make_node("Gemm", ["dq", "w"], ["out"], name="gemm"),
            ],
            "qdq_gemm",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])],
            initializer=[
                helper.make_tensor("s", TensorProto.FLOAT, [], [np.float32(1e-4)]),
                helper.make_tensor("zp", TensorProto.INT8, [], [0]),
                numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w"),
            ],
        )
        onnx_path = self.tmp_path / "qdq.onnx"
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]),
            onnx_path.as_posix(),
        )

        convert_onnx_precision(onnx_path, OnnxPrecision.FP16)

        model = onnx.load(onnx_path.as_posix())
        inits = {i.name: i for i in model.graph.initializer}
        self.assertEqual(inits["s"].data_type, TensorProto.FLOAT)
        self.assertEqual(numpy_helper.to_array(inits["s"]), np.float32(1e-4))
        self.assertEqual(inits["w"].data_type, TensorProto.FLOAT)
        nodes = {n.name: n for n in model.graph.node}
        self.assertEqual(nodes["gemm"].input[0], nodes["dq"].output[0])
        for value_info in list(model.graph.input) + list(model.graph.output):
            self.assertEqual(value_info.type.tensor_type.elem_type, TensorProto.FLOAT)
        onnx.checker.check_model(model, full_check=True)

    def test_fp16_conversion_keeps_the_fp32_slots_of_a_plugin_graph(self) -> None:
        """Test that a graph with a plugin op is converted by the plugin-aware cast.

        Input: an ``autoware::ImplicitGemm`` in its seven-input form, with fp32 weight, weight
            scale and bias initializers, followed by a ``Relu``.
        Expected: the weight in fp16, the weight scale and the bias still fp32 (the plain
            conversion halves every initializer), fp32 graph output.
        Check: the initializer types and the output element type.
        """
        inits = [
            numpy_helper.from_array(np.ones((6, 27, 4), dtype=np.float32), name="w"),
            numpy_helper.from_array(np.zeros((27, 8), dtype=np.int32), name="pairs"),
            numpy_helper.from_array(np.zeros(4, dtype=np.int32), name="splits"),
            numpy_helper.from_array(np.zeros(4, dtype=np.int32), name="argsort"),
            numpy_helper.from_array(np.ones(6, dtype=np.float32), name="weight_scale"),
            numpy_helper.from_array(np.ones(6, dtype=np.float32), name="bias"),
        ]
        graph = helper.make_graph(
            [
                helper.make_node(
                    "ImplicitGemm",
                    ["x", "w", "pairs", "splits", "argsort", "weight_scale", "bias"],
                    ["mid"],
                    domain="autoware",
                    name="gemm",
                ),
                helper.make_node("Relu", ["mid"], ["out"], name="relu"),
            ],
            "plugin",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [8, 4])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [8, 6])],
            initializer=inits,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("autoware", 1)]
        )
        onnx_path = self.tmp_path / "plugin.onnx"
        onnx.save(model, onnx_path.as_posix())

        converted_path = convert_onnx_precision(onnx_path, OnnxPrecision.FP16)

        self.assertEqual(converted_path, onnx_path)
        converted = onnx.load(onnx_path.as_posix())
        dtypes = {i.name: i.data_type for i in converted.graph.initializer}
        self.assertEqual(dtypes["w"], TensorProto.FLOAT16)
        self.assertEqual(dtypes["weight_scale"], TensorProto.FLOAT)
        self.assertEqual(dtypes["bias"], TensorProto.FLOAT)
        self.assertEqual(converted.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)

    def test_fp16_conversion_of_a_plain_graph_keeps_io_fp32(self) -> None:
        """Test that a graph without Q/DQ nodes and plugin ops is still converted to fp16.

        Input: a single ``MatMul`` with an fp32 weight.
        Expected: the weight in fp16 and the graph input and output fp32.
        Check: the initializer type and the I/O element types.
        """
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["out"], name="matmul")],
            "plain",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])],
            initializer=[numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")],
        )
        onnx_path = self.tmp_path / "plain.onnx"
        onnx.save(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
            onnx_path.as_posix(),
        )

        convert_onnx_precision(onnx_path, OnnxPrecision.FP16)

        converted = onnx.load(onnx_path.as_posix())
        self.assertEqual(converted.graph.initializer[0].data_type, TensorProto.FLOAT16)
        for value_info in list(converted.graph.input) + list(converted.graph.output):
            self.assertEqual(value_info.type.tensor_type.elem_type, TensorProto.FLOAT)

    def test_conversion_refuses_a_precision_without_a_conversion(self) -> None:
        """Test that a precision other than fp16 is refused.

        Input: a request to convert to fp32.
        Expected: no conversion exists for it.
        Check: ``ValueError`` matching ``No conversion implemented``.
        """
        with self.assertRaisesRegex(ValueError, "No conversion implemented"):
            convert_onnx_precision(self.tmp_path / "missing.onnx", OnnxPrecision.FP32)


if __name__ == "__main__":
    unittest.main()
