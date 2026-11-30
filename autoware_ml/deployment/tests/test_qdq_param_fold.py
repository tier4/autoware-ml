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

"""Unit tests for folding Q/DQ scales and zero points into initializers."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.deployment.onnx.qdq import fold_qdq_params


def _zero_point_chain() -> list[onnx.NodeProto]:
    """Return the ``Constant -> Cast`` chain modelopt's symbolics emit for an int8 zero point."""
    return [
        helper.make_node(
            "Constant",
            [],
            ["zp_float"],
            name="zp_const",
            value=numpy_helper.from_array(np.float32(0.0), "zp_value"),
        ),
        helper.make_node("Cast", ["zp_float"], ["zp"], name="zp_cast", to=TensorProto.INT8),
    ]


def _save_qdq_graph_with_helper_params(directory: Path) -> Path:
    """Save a Q/DQ pair whose scale is a ``Constant`` and whose zero point is a helper chain.

    Args:
        directory: Directory that receives the file.

    Returns:
        Path of the saved ONNX file.
    """
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
    nodes = [
        helper.make_node(
            "Constant",
            [],
            ["scale"],
            name="scale_const",
            value=numpy_helper.from_array(np.float32(0.25), "scale_value"),
        ),
        *_zero_point_chain(),
        helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"], name="q"),
        helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["y"], name="dq"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "qdq_helpers", [x], [y]),
        opset_imports=[helper.make_opsetid("", 19)],
    )
    path = directory / "qdq_helpers.onnx"
    onnx.save(model, str(path))
    return path


class TestFoldQdqParams(unittest.TestCase):
    """Folding the constant helper chains of Q/DQ scales and zero points into initializers."""

    def setUp(self) -> None:
        """Give each test its own directory for the ONNX files."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def test_fold_qdq_params_moves_scale_and_zero_point_onto_the_nodes(self) -> None:
        """Test that constant scale and zero-point chains become initializers of the same value.

        Input: a Q/DQ pair reading a ``Constant`` scale (0.25) and a ``Constant -> Cast``
            int8 zero point.
        Expected: initializers ``scale`` (float32 0.25) and ``zp`` (int8 0, the Cast applied),
            only the two Q/DQ nodes left, reading the same names.
        Check: initializer names, dtypes and values, node op types and inputs, the ONNX checker.
        """
        path = _save_qdq_graph_with_helper_params(self.tmp_path)

        fold_qdq_params(path)

        model = onnx.load(str(path))
        initializers = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
        self.assertEqual(set(initializers), {"scale", "zp"})
        self.assertEqual(initializers["scale"].dtype, np.float32)
        self.assertEqual(initializers["scale"], np.float32(0.25))
        self.assertEqual(initializers["zp"].dtype, np.int8)
        self.assertEqual(initializers["zp"], 0)
        self.assertEqual(
            [node.op_type for node in model.graph.node], ["QuantizeLinear", "DequantizeLinear"]
        )
        self.assertEqual(
            [node.input for node in model.graph.node], [["x", "scale", "zp"], ["q", "scale", "zp"]]
        )
        onnx.checker.check_model(model, full_check=True)

    def test_fold_qdq_params_is_idempotent(self) -> None:
        """Test that a second fold changes nothing.

        Input: the helper-chain Q/DQ graph, folded once and then again.
        Expected: the same model after both folds.
        Check: the serialized models are equal.
        """
        path = _save_qdq_graph_with_helper_params(self.tmp_path)
        fold_qdq_params(path)
        once = onnx.load(str(path)).SerializeToString()

        fold_qdq_params(path)

        self.assertEqual(onnx.load(str(path)).SerializeToString(), once)

    def test_fold_qdq_params_leaves_a_graph_without_qdq_alone(self) -> None:
        """Test that a graph without Q/DQ nodes is not rewritten.

        Input: a single ``Relu`` saved to a file.
        Expected: the file is untouched.
        Check: the file bytes before and after the fold are equal.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        plain = helper.make_model(
            helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "plain", [x], [y])
        )
        path = self.tmp_path / "plain.onnx"
        onnx.save(plain, str(path))
        before = path.read_bytes()

        fold_qdq_params(path)

        self.assertEqual(path.read_bytes(), before)

    def test_fold_qdq_params_keeps_computed_params_and_shared_helper_nodes(self) -> None:
        """Test that a computed scale stays and a folded tensor's other reader keeps working.

        Input: a Q/DQ pair whose scale is a graph input and whose zero-point chain is also
            read by an ``Identity`` that produces a graph output.
        Expected: only ``zp`` becomes an initializer, its chain is dropped, and the
            ``Identity`` reads the initializer.
        Check: initializer names, the remaining node names and inputs, the ONNX checker.
        """
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        dynamic_scale = helper.make_tensor_value_info("dynamic_scale", TensorProto.FLOAT, [])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        shared = helper.make_tensor_value_info("shared_out", TensorProto.INT8, [])
        nodes = [
            *_zero_point_chain(),
            helper.make_node("Identity", ["zp"], ["shared_out"], name="shared"),
            helper.make_node("QuantizeLinear", ["x", "dynamic_scale", "zp"], ["q"], name="q"),
            helper.make_node("DequantizeLinear", ["q", "dynamic_scale", "zp"], ["y"], name="dq"),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, "mixed", [x, dynamic_scale], [y, shared]),
            opset_imports=[helper.make_opsetid("", 19)],
        )
        path = self.tmp_path / "mixed.onnx"
        onnx.save(model, str(path))

        fold_qdq_params(path)

        folded = onnx.load(str(path))
        self.assertEqual([init.name for init in folded.graph.initializer], ["zp"])
        self.assertEqual([node.name for node in folded.graph.node], ["shared", "q", "dq"])
        self.assertEqual(folded.graph.node[0].input, ["zp"])
        onnx.checker.check_model(folded, full_check=True)


if __name__ == "__main__":
    unittest.main()
