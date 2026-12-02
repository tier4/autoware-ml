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

"""Helpers of the tests that cast an ONNX graph to fp16 and read the result."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper

from autoware_ml.deployment.onnx.precision import cast_graph_to_fp16


def cast_targets(model: onnx.ModelProto) -> dict[str, int]:
    """Return the element type each ``Cast`` of a model casts to, by the cast's output name.

    Args:
        model: Model to read.

    Returns:
        ``to`` attribute by output name.
    """
    return {
        node.output[0]: next(a.i for a in node.attribute if a.name == "to")
        for node in model.graph.node
        if node.op_type == "Cast"
    }


def producer(model: onnx.ModelProto, tensor_name: str) -> onnx.NodeProto:
    """Return the node that produces a tensor.

    Args:
        model: Model to search.
        tensor_name: Output name to look for.

    Returns:
        The producing node.
    """
    return next(node for node in model.graph.node if tensor_name in node.output)


def float_scalar(name: str, value: float) -> onnx.TensorProto:
    """Return an fp32 scalar initializer.

    Args:
        name: Initializer name.
        value: Its value.

    Returns:
        The initializer.
    """
    return helper.make_tensor(name, TensorProto.FLOAT, [], [value])


class OnnxCastTestCase(unittest.TestCase):
    """Shared setup for the test cases that write their graph to an ONNX file."""

    def setUp(self) -> None:
        """Give each test its own directory for the ONNX files."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)

    def cast_to_fp16(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Save a model, cast the file to fp16 and load the result.

        Args:
            model: The fp32 model.

        Returns:
            The model after the cast.
        """
        path = self.tmp_path / f"{model.graph.name}.onnx"
        onnx.save(model, str(path))
        cast_graph_to_fp16(path)
        return onnx.load(str(path))
