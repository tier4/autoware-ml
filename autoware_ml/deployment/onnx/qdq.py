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

"""Q/DQ scales and zero points as initializers instead of constant helper chains.

modelopt's symbolics emit a quantizer's scale as a ``Constant`` and its zero point as
``Constant -> Cast``. Passes that read or retype the scales look at initializers, and Netron
shows an initializer on the node, a ``Constant`` chain not.
"""

from __future__ import annotations

import logging
from pathlib import Path

from jaxtyping import Shaped
import numpy as np
import onnx
from onnx import helper, numpy_helper

from autoware_ml.deployment.onnx.inspect import QDQ_OPS

logger = logging.getLogger(__name__)

#: The only ops the pass evaluates or deletes; the tracer occasionally adds an ``Identity``.
_FOLDABLE_OPS = frozenset({"Constant", "Cast", "Identity"})

#: Parameter chains are two or three ops deep; longer ones are left alone.
_MAX_CHAIN_DEPTH = 8

#: Scale and zero point; modelopt's TensorRT-domain FP8 Q/DQ have the scale only.
_PARAM_SLOTS = slice(1, 3)

_Value = Shaped[np.ndarray, "*shape"]


def _constant_value(node: onnx.NodeProto) -> _Value | None:
    """Return the value of a ``Constant`` node.

    Args:
        node: A ``Constant`` node.

    Returns:
        The value, or ``None`` for an attribute form not read here (sparse, string).
    """
    for attribute in node.attribute:
        if attribute.name == "value":
            return numpy_helper.to_array(attribute.t)
        if attribute.name == "value_float":
            return np.array(attribute.f, dtype=np.float32)
        if attribute.name == "value_floats":
            return np.array(list(attribute.floats), dtype=np.float32)
        if attribute.name == "value_int":
            return np.array(attribute.i, dtype=np.int64)
        if attribute.name == "value_ints":
            return np.array(list(attribute.ints), dtype=np.int64)
    return None


def _evaluate(
    name: str,
    producer_of: dict[str, onnx.NodeProto],
    depth: int = 0,
) -> _Value | None:
    """Evaluate the helper chain that produces a tensor.

    Args:
        name: Tensor to evaluate.
        producer_of: Producing node of every node output, by tensor name.
        depth: Number of nodes already walked from the Q/DQ parameter.

    Returns:
        The value, or ``None`` when the chain is not constant helpers only and stays as it is.
    """
    node = producer_of.get(name)
    if node is None or depth > _MAX_CHAIN_DEPTH or node.op_type not in _FOLDABLE_OPS:
        return None
    if node.op_type == "Constant":
        return _constant_value(node)
    if not node.input:
        return None
    if node.op_type == "Identity":
        return _evaluate(node.input[0], producer_of, depth + 1)

    value = _evaluate(node.input[0], producer_of, depth + 1)
    target = next((a.i for a in node.attribute if a.name == "to"), 0)
    if value is None or not target:
        return None
    try:
        return value.astype(helper.tensor_dtype_to_np_dtype(target))
    except (KeyError, TypeError, ValueError):
        # FP8 and bfloat16 have no numpy dtype.
        return None


def _constant_params(graph: onnx.GraphProto) -> dict[str, _Value]:
    """Return the Q/DQ scales and zero points that constant helper chains produce.

    Args:
        graph: Graph to read.

    Returns:
        Evaluated value by tensor name. Initializers, graph inputs, graph outputs and computed
        parameters are left out.
    """
    producer_of = {out: node for node in graph.node for out in node.output}
    kept = {init.name for init in graph.initializer}
    kept |= {value.name for value in graph.input}
    # A graph output must stay a node output.
    kept |= {value.name for value in graph.output}

    folded: dict[str, _Value] = {}
    for node in graph.node:
        if node.op_type not in QDQ_OPS:
            continue
        for name in node.input[_PARAM_SLOTS]:
            if not name or name in kept or name in folded:
                continue
            value = _evaluate(name, producer_of)
            if value is not None:
                folded[name] = value
    return folded


def fold_qdq_params(onnx_path: Path) -> None:
    """Rewrite the constant scales and zero points of Q/DQ nodes as initializers, in place.

    Idempotent. The values stay bit-identical (a ``Cast`` in a chain is applied), a helper node
    that another node still reads is kept, and a graph without Q/DQ nodes is not rewritten.

    Args:
        onnx_path: ONNX file to rewrite.
    """
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph
    folded = _constant_params(graph)
    if not folded:
        return

    graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in folded.items())
    # The producers of the folded tensors go first (a name cannot be defined twice), then every
    # helper left unread.
    kept = [node for node in graph.node if not (node.output and set(node.output) <= folded.keys())]
    graph_outputs = {value.name for value in graph.output}
    while True:
        read = {name for node in kept for name in node.input} | graph_outputs
        alive = [
            node
            for node in kept
            if node.op_type not in _FOLDABLE_OPS or any(out in read for out in node.output)
        ]
        if len(alive) == len(kept):
            break
        kept = alive

    removed = len(graph.node) - len(kept)
    del graph.node[:]
    graph.node.extend(kept)
    onnx.save(model, str(onnx_path))
    logger.info(
        "Folded %d Q/DQ scale/zero-point tensor(s) of %s into initializers, dropping %d "
        "helper node(s).",
        len(folded),
        onnx_path.name,
        removed,
    )
