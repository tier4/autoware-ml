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

"""Element types of an ONNX graph's tensors, for passes that rewrite dtypes."""

from __future__ import annotations

import onnx
from onnx import TensorProto, helper, shape_inference

from autoware_ml.deployment.onnx.inspect import DEQUANTIZE_OPS, QUANTIZE_OPS

_FLOAT_TYPES = (TensorProto.FLOAT, TensorProto.FLOAT16)


def is_float(elem_type: int | None) -> bool:
    """Return whether an element type is fp32 or fp16; other float types do not count.

    Args:
        elem_type: ``TensorProto`` element type, or ``None`` for a tensor without one.

    Returns:
        ``True`` for ``FLOAT`` and ``FLOAT16``.
    """
    return elem_type in _FLOAT_TYPES


def _declared_types(graph: onnx.GraphProto) -> dict[str, int]:
    """Return the element types the graph states: its I/O, value_info, initializers, Constants.

    Args:
        graph: Graph to read.

    Returns:
        Element type by tensor name.
    """
    types: dict[str, int] = {}
    for info in list(graph.input) + list(graph.output) + list(graph.value_info):
        elem_type = info.type.tensor_type.elem_type
        if elem_type:
            types[info.name] = elem_type
    for init in graph.initializer:
        types[init.name] = init.data_type
    for node in graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                types[node.output[0]] = attribute.t.data_type
            elif attribute.name in ("value_float", "value_floats"):
                types[node.output[0]] = TensorProto.FLOAT
            elif attribute.name in ("value_int", "value_ints"):
                types[node.output[0]] = TensorProto.INT64
    return types


def _qdq_output_type(node: onnx.NodeProto, types: dict[str, int]) -> int | None:
    """Return the element type a quantize / dequantize node produces.

    Args:
        node: Node of any op type.
        types: Element types settled so far, by tensor name.

    Returns:
        The type of the node's output (a quantize from its ``output_dtype`` or zero point, a
        dequantize from its scale), or ``None`` for another op or an untyped parameter.
    """
    if node.op_type in QUANTIZE_OPS:
        declared = next((a.i for a in node.attribute if a.name == "output_dtype"), 0)
        zero_point = node.input[2] if len(node.input) > 2 else ""
        if declared:
            return declared
        if zero_point:
            return types.get(zero_point)
        if node.op_type.startswith("TRT_FP8"):
            return TensorProto.FLOAT8E4M3FN
        # QuantizeLinear's default without a zero point.
        return TensorProto.UINT8
    if node.op_type in DEQUANTIZE_OPS and len(node.input) > 1:
        return types.get(node.input[1])
    return None


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    """Return the element type of every tensor whose type the graph settles.

    Quantize / dequantize outputs are typed here because shape inference has no schema for the
    TensorRT-domain FP8 ones; inference then carries the types through the standard ops. The
    outputs of other custom ops are typed only by ``value_info``.

    Args:
        model: Model to read; it is not modified.

    Returns:
        Element type by tensor name. A missing name means the type is not settled.
    """
    types = _declared_types(model.graph)
    seeds: list[onnx.ValueInfoProto] = []
    for node in model.graph.node:
        if not node.output or node.output[0] in types:
            continue
        produced = _qdq_output_type(node, types)
        if produced:
            types[node.output[0]] = produced
            seeds.append(helper.make_tensor_value_info(node.output[0], produced, None))

    seeded = onnx.ModelProto()
    seeded.CopyFrom(model)
    seeded.graph.value_info.extend(seeds)
    inferred = shape_inference.infer_shapes(seeded, strict_mode=False)
    for info in inferred.graph.value_info:
        elem_type = info.type.tensor_type.elem_type
        if elem_type and info.name not in types:
            types[info.name] = elem_type
    return types
