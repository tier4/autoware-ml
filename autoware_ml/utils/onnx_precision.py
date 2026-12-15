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

"""Explicit-precision conversion for exported ONNX models.

``deploy.onnx.precision`` controls the float dtypes baked into the exported ONNX.
The TensorRT stage always builds strongly typed, so those dtypes are what the
engine uses: the exported ONNX alone decides the engine's numerics.

All float network inputs/outputs always stay FP32, so inference code works
with all model precisions without interface changes.

A model keeps parts of an fp16 graph in fp32 by declaring them, see :class:`Fp32Module`,
:class:`OpFp32Inputs` and :func:`declared_fp32`.
"""

from __future__ import annotations

import collections
import copy
import logging
import re
from collections.abc import Sequence
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, defs, helper, numpy_helper
from torch.utils._pytree import tree_flatten, tree_map

# cspell:ignore onnxconverter
from onnxconverter_common import float16

logger = logging.getLogger(__name__)


class OnnxPrecision(StrEnum):
    """
    Float precision baked into an exported ONNX.

    Attributes:
      FP32: Export the model unchanged.
      FP16: Convert weights and internal tensors to half precision, keeping graph I/O fp32.
    """

    FP32 = auto()
    FP16 = auto()


def resolve_onnx_precision(onnx_cfg: Any) -> OnnxPrecision:
    """Read and validate ``deploy.onnx.precision`` (default fp32, the historical behavior)."""
    precision = str(onnx_cfg.get("precision", OnnxPrecision.FP32))
    try:
        return OnnxPrecision(precision)
    except ValueError:
        raise ValueError(
            f"Unsupported deploy.onnx.precision '{precision}'. Supported values: "
            f"{', '.join(OnnxPrecision)}. Precisions that require calibration (e.g. int8) "
            "are out of scope for export-time conversion."
        ) from None


class DeclaredPrecision(NamedTuple):
    """
    Precision a submodule of an export module declares through ``required_onnx_precision``.

    Attributes:
      module_type: Class name of the declaring submodule.
      precision: The declared precision.
    """

    module_type: str
    precision: OnnxPrecision


def declared_onnx_precisions(module: nn.Module) -> list[DeclaredPrecision]:
    """
    Read the precision every submodule of an export module declares.

    Args:
      module: The export module.

    Returns:
      One entry per declaring submodule, in module order.

    Raises:
      ValueError: If a submodule declares a precision outside :class:`OnnxPrecision`.
    """
    declared = []
    for submodule in module.modules():
        required = getattr(submodule, "required_onnx_precision", None)
        if required is not None:
            declared.append(DeclaredPrecision(type(submodule).__name__, OnnxPrecision(required)))
    return declared


def validate_module_onnx_precision(module: Any, onnx_cfg: Any) -> None:
    """Reject export modules whose declared precision needs another export config.

    Raises:
      ValueError: If a submodule requires another precision, or an fp16 export declares fp32
        scopes or parameters under the torch.export exporter (dynamo), whose node names do not
        match the scopes, or with constant folding, which renames the fp32 parameters. Without
        this refusal the declared values would silently round to fp16.
    """
    actual = resolve_onnx_precision(onnx_cfg)
    for declared in declared_onnx_precisions(module):
        if declared.precision != actual:
            raise ValueError(
                f"{declared.module_type} requires deploy.onnx.precision='{declared.precision}', "
                f"but the effective module config uses '{actual}'. Align the model's export "
                "options with deploy.onnx.precision."
            )
    if actual != OnnxPrecision.FP16:
        return
    declaration = declared_fp32(module, ())
    if declaration.scopes or declaration.parameters:
        if onnx_cfg.get("dynamo", True):
            raise ValueError(
                f"The fp32 scopes {list(declaration.scopes)} and parameters "
                f"{list(declaration.parameters)} need the TorchScript exporter in an fp16 export. "
                "Export with dynamo: false."
            )
        if onnx_cfg.get("do_constant_folding", True):
            raise ValueError(
                f"The fp32 parameters {list(declaration.parameters)} keep fp32 in an fp16 export "
                "only without constant folding, which renames them. Export with "
                "do_constant_folding: false."
            )


class Fp32Module(nn.Module):
    """Module that computes in fp32, in mixed precision training and in an fp16 export.

    Its forward runs with autocast off on fp32 inputs, so metric positions keep their resolution
    under autocast. The fp16 conversion of an export reads the same declaration through
    :func:`declared_fp32` and keeps every node the module exports in fp32.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the module with autocast off on its inputs cast to fp32."""
        leaves = tree_flatten((args, kwargs))[0]
        device_type = next((v.device.type for v in leaves if isinstance(v, torch.Tensor)), "cpu")
        with torch.autocast(device_type, enabled=False):
            args, kwargs = tree_map(_as_fp32, (args, kwargs))
            return super().__call__(*args, **kwargs)


def _as_fp32(value: Any) -> Any:
    """Cast a floating tensor of another dtype to fp32 and pass everything else through."""
    if (
        isinstance(value, torch.Tensor)
        and value.is_floating_point()
        and value.dtype != torch.float32
    ):
        return value.float()
    return value


class Fp32Sequential(Fp32Module, nn.Sequential):
    """``nn.Sequential`` that computes in fp32, see :class:`Fp32Module`."""


class OpFp32Inputs(NamedTuple):
    """Inputs of a custom ONNX op that are fp32 in every graph precision.

    Attributes:
      op_type: ONNX op type of the nodes.
      indices: Positions of their fp32 inputs.
    """

    op_type: str
    indices: tuple[int, ...]


class Fp32Declaration(NamedTuple):
    """Values an fp16 ONNX keeps in fp32.

    Every node fed by an fp32 input or parameter stays fp32 too, except matrix products outside
    the scopes, which run in fp16 as under autocast.

    Attributes:
      scopes: Qualified names of the :class:`Fp32Module` submodules, every node they export
        stays fp32.
      inputs: Graph inputs whose values stay fp32.
      parameters: Qualified names of parameters whose values stay fp32. A parameter the graph
        does not read declares nothing for it.
      op_inputs: Inputs of custom ops that read fp32.
    """

    scopes: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    op_inputs: tuple[OpFp32Inputs, ...] = ()


def declared_fp32(module: nn.Module, fp32_inputs: Sequence[str]) -> Fp32Declaration:
    """Collect the fp32 declaration of an export module.

    Submodules declare fp32 parameters through an ``fp32_parameters`` attribute and the fp32
    inputs of the custom ops they emit through ``onnx_fp32_op_inputs``.

    Args:
      module: The export module.
      fp32_inputs: Graph inputs that carry fp32 values, from the deployment graph.

    Returns:
      The :class:`Fp32Module` submodules, the fp32 graph inputs and parameters and the fp32
      inputs of the custom ops.

    Raises:
      TypeError: If a submodule's ``fp32_parameters`` is a bare string instead of a tuple.
      ValueError: If a declared parameter is not a parameter of its submodule, which would
        otherwise leave the parameter in fp16 without an error.
    """
    scopes: list[str] = []
    parameters: list[str] = []
    op_inputs: list[OpFp32Inputs] = []
    for name, submodule in module.named_modules():
        if isinstance(submodule, Fp32Module):
            scopes.append(name)
        prefix = f"{name}." if name else ""
        declared_parameters = getattr(submodule, "fp32_parameters", ())
        if isinstance(declared_parameters, str):
            raise TypeError(
                f"{type(submodule).__name__}.fp32_parameters must be a tuple of names, not the "
                f"string {declared_parameters!r}."
            )
        for parameter in declared_parameters:
            try:
                module.get_parameter(prefix + parameter)
            except AttributeError:
                raise ValueError(
                    f"{type(submodule).__name__} declares the fp32 parameter '{parameter}', "
                    "which it does not have as an nn.Parameter."
                ) from None
            parameters.append(prefix + parameter)
        for declared in getattr(submodule, "onnx_fp32_op_inputs", ()):
            if declared not in op_inputs:
                op_inputs.append(declared)
    return Fp32Declaration(tuple(scopes), tuple(fp32_inputs), tuple(parameters), tuple(op_inputs))


def should_convert_precision(onnx_cfg: Any) -> bool:
    """Return whether the exported ONNX needs a precision conversion pass."""
    return resolve_onnx_precision(onnx_cfg) != OnnxPrecision.FP32


def convert_onnx_precision(
    onnx_path: str | Path,
    precision: OnnxPrecision,
    fp32: Fp32Declaration = Fp32Declaration(),
) -> Path:
    """Convert an exported fp32 ONNX to the requested explicit precision, in place.

    Args:
      onnx_path: The exported fp32 ONNX.
      precision: The target precision.
      fp32: Values the converted graph keeps in fp32.

    Returns:
      The path of the converted ONNX.

    Raises:
      ValueError: If no conversion exists for the precision, a declared fp32 input is missing
        or the converted graph mixes element types inside a node.
    """
    if precision == OnnxPrecision.FP16:
        return _convert_to_fp16(Path(onnx_path), fp32)
    raise ValueError(f"No conversion implemented for precision '{precision}'.")


def _convert_to_fp16(onnx_path: Path, fp32: Fp32Declaration) -> Path:
    model = onnx.load(onnx_path.as_posix())

    # The cast-fixup passes below only handle the top-level graph. No autoware-ml model uses
    # subgraphs, so refuse them explicitly instead of converting them incorrectly.
    subgraph_nodes = [
        node.name or node.op_type
        for node in model.graph.node
        for attribute in node.attribute
        if attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
    ]
    if subgraph_nodes:
        raise NotImplementedError(
            "fp16 conversion does not support models with subgraphs (If/Loop/Scan); "
            f"found: {', '.join(subgraph_nodes)}"
        )

    n_dropped = _drop_noop_input_casts(model)
    fp32_model = copy.deepcopy(model)
    fp32_nodes = _fp32_nodes(fp32_model, fp32)

    # keep_io_types keeps the graph boundary fp32 via cast layers inside the model, so engine
    # I/O and consumers' buffers stay fp32 regardless of the internal precision.
    #
    # The block lists stay empty and the declared fp32 nodes are raised afterwards: the converter
    # places the boundary casts of blocked nodes incorrectly around ops it cannot shape-infer.
    converted = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=[],
        disable_shape_infer=True,  # custom plugin ops break ONNX shape inference
    )

    n_rewired = _rewire_dual_use_outputs(converted)
    n_recast = _retarget_stray_float_casts(converted)
    n_raised = _raise_fp32_nodes(fp32_model, converted, fp32_nodes, fp32.op_inputs)
    mixed = _mixed_type_nodes(converted)
    if mixed:
        raise ValueError(
            f"The fp16 conversion of {onnx_path} mixes element types inside {len(mixed)} "
            f"node(s), a strongly typed build rejects them: {mixed[:5]}"
        )
    logger.info(
        "Converted %s to fp16 with fp32 graph I/O (dropped %d no-op input cast(s), rewired %d "
        "dual-use output consumer(s), retargeted %d pre-existing float cast(s), kept %d "
        "declared fp32 node(s))",
        onnx_path,
        n_dropped,
        n_rewired,
        n_recast,
        n_raised,
    )

    onnx.save(converted, onnx_path.as_posix())
    return onnx_path


def _drop_noop_input_casts(model: Any) -> int:
    """Remove ``Cast(to=FLOAT)`` nodes that read an fp32 graph input.

    Such casts do nothing in the fp32 export, e.g. ``anchor.float()`` on an fp32 input. The
    converter pairs each of them with the fp16 cast that keep_io_types puts behind the input, and
    ``remove_unnecessary_cast_node`` of onnxconverter-common 1.16 fails with an AttributeError when
    the no-op cast feeds more than one node. Their consumers read the graph input instead.

    Args:
      model: The fp32 model, changed in place.

    Returns:
      The number of removed casts.
    """
    float_inputs = {
        value.name
        for value in model.graph.input
        if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    }
    # A cast that produces a graph output must stay, it is the only producer of that name.
    graph_outputs = {output.name for output in model.graph.output}
    noop_casts = [
        node
        for node in model.graph.node
        if node.op_type == "Cast"
        and node.input[0] in float_inputs
        and node.output[0] not in graph_outputs
        and helper.get_node_attr_value(node, "to") == onnx.TensorProto.FLOAT
    ]
    for cast in noop_casts:
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                if name == cast.output[0]:
                    node.input[index] = cast.input[0]
        model.graph.node.remove(cast)
    return len(noop_casts)


def _rewire_dual_use_outputs(model: Any) -> int:
    """Rewire internal consumers of fp32 graph outputs to the pre-cast fp16 tensor.

    A graph output can double as an internal input (e.g. PTv3's point_feat_0 feeds the next
    encoder stage). keep_io_types casts such outputs back to fp32, which would re-enter the fp16
    interior as fp32 and fail a strongly typed parse; internal consumers must read the fp16
    tensor the output cast was fed from instead.
    """
    graph_outputs = {output.name for output in model.graph.output}
    producers = {output: node for node in model.graph.node for output in node.output}
    n_rewired = 0
    for name in graph_outputs:
        producer = producers.get(name)
        if producer is None or producer.op_type != "Cast":
            continue
        cast_target = next((a.i for a in producer.attribute if a.name == "to"), None)
        if cast_target != onnx.TensorProto.FLOAT:
            continue
        pre_cast_tensor = producer.input[0]
        consumers = [
            (node, index)
            for node in model.graph.node
            if node is not producer
            for index, node_input in enumerate(node.input)
            if node_input == name
        ]
        for node, index in consumers:
            node.input[index] = pre_cast_tensor
        n_rewired += len(consumers)
    return n_rewired


def _retarget_stray_float_casts(model: Any) -> int:
    """Retarget pre-existing ``Cast(to=FLOAT)`` nodes (and float ConstantOfShape values) to fp16.

    ``float16.convert_float_to_float16`` leaves the ``to`` attribute of Cast nodes untouched.
    Exports commonly contain fp32->fp32 no-op casts (e.g. the post-softmax ``.to(query.dtype)``
    in attention). After conversion these would cast fp16->fp32, feeding the wrong precision to
    consumers. Casts that produce a graph output are the fp32 boundary and stay untouched.
    """
    graph_outputs = {output.name for output in model.graph.output}
    n_recast = 0
    for node in model.graph.node:
        if node.op_type == "Cast":
            if any(output in graph_outputs for output in node.output):
                continue
            for attribute in node.attribute:
                if attribute.name == "to" and attribute.i == onnx.TensorProto.FLOAT:
                    attribute.i = onnx.TensorProto.FLOAT16
                    n_recast += 1
        elif node.op_type == "ConstantOfShape":
            for attribute in node.attribute:
                if attribute.name == "value" and attribute.t.data_type == onnx.TensorProto.FLOAT:
                    value = onnx.numpy_helper.to_array(attribute.t)
                    attribute.t.CopyFrom(onnx.numpy_helper.from_array(value.astype("float16")))
    return n_recast


# Matrix products run in fp16 outside the fp32 scopes, as autocast runs them in low precision
_MATRIX_OPS = frozenset({"MatMul", "Gemm", "Conv", "Einsum"})
_FLOAT_TYPES = frozenset(
    {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE}
)


def _value_types(model: Any) -> dict[str, int]:
    """Element type of every typed value of the graph, from shape inference and the constants."""
    inferred = onnx.shape_inference.infer_shapes(model).graph
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*inferred.input, *inferred.value_info, *inferred.output)
    }
    types.update(
        {initializer.name: initializer.data_type for initializer in model.graph.initializer}
    )
    for node in model.graph.node:
        for attribute in node.attribute:
            if node.op_type == "Constant" and attribute.name == "value":
                types[node.output[0]] = attribute.t.data_type
    return types


def _node_in_scopes(node_name: str, scopes: Sequence[str]) -> bool:
    """Whether an exported node belongs to one of the qualified module names.

    The exporter names a node after the modules called on the way to it, relative to the module
    whose method the export runs, with a ``_<n>`` suffix on modules called more than once:
    ``/anchor_encoder_2/pos_fc/pos_fc.0/Gemm``. A scope matches when a tail of its qualified
    name starts the module path of the node.
    """
    segments = node_name.strip("/").split("/")[:-1]
    paths = (".".join(segments), ".".join(re.sub(r"_\d+$", "", s) for s in segments))
    for scope in scopes:
        if not scope:
            # The root module is in scope, so every node it exports is.
            return True
        parts = scope.split(".")
        for start in range(len(parts)):
            tail = ".".join(parts[start:])
            if any(path == tail or path.startswith(f"{tail}.") for path in paths):
                return True
    return False


def _fp32_nodes(model: Any, fp32: Fp32Declaration) -> set[str]:
    """Names of the nodes of the fp32 export that stay fp32 after the conversion.

    These are the nodes of the declared scopes and every node fed by an fp32 value outside the
    matrix products and the custom ops, which follow the precision of the graph.

    The declared parameters a graph does not read are not exported with it, for example those
    of the heads another graph of the model runs. The export refuses constant folding for a
    module with fp32 parameters, see :func:`validate_module_onnx_precision`, so a declared
    parameter is either an initializer of the graph under its name or unused by it.

    Raises:
      ValueError: If a declared input is not an input of the graph.
    """
    graph = model.graph
    missing = sorted(set(fp32.inputs) - {value.name for value in graph.input})
    if missing:
        raise ValueError(f"The declared fp32 inputs {missing} are not inputs of the graph.")
    types = _value_types(model)
    custom_ops = {declared.op_type for declared in fp32.op_inputs}
    consumers: dict[str, list[Any]] = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    nodes = {node.name for node in graph.node if _node_in_scopes(node.name, fp32.scopes)}
    values = {*fp32.inputs, *fp32.parameters} | {
        output
        for node in graph.node
        if node.name in nodes
        for output in node.output
        if types.get(output) == TensorProto.FLOAT
    }
    queue = list(values)
    while queue:
        for node in consumers[queue.pop()]:
            if node.name in nodes or node.op_type in _MATRIX_OPS or node.op_type in custom_ops:
                continue
            nodes.add(node.name)
            for output in node.output:
                if types.get(output) == TensorProto.FLOAT and output not in values:
                    values.add(output)
                    queue.append(output)
    return nodes


def _raise_fp32_nodes(
    fp32_model: Any,
    model: Any,
    fp32_nodes: set[str],
    op_inputs: Sequence[OpFp32Inputs],
) -> int:
    """Return the declared fp32 nodes of the fp16 conversion to fp32, with explicit casts.

    The constants and initializers of the raised nodes get their fp32 values back from the fp32
    export, fp16 inputs get a cast up and fp16 readers of their outputs a cast down. The fp32
    inputs of custom ops read the fp32 value.

    Args:
      fp32_model: The fp32 export, the source of the fp32 constants.
      model: Its fp16 conversion, changed in place.
      fp32_nodes: Names of the nodes to raise.
      op_inputs: The fp32 inputs of custom ops.

    Returns:
      The number of raised nodes.
    """
    if not fp32_nodes and not op_inputs:
        return 0
    graph = model.graph
    types = _value_types(model)
    fp32_initializers = {init.name: init for init in fp32_model.graph.initializer}
    fp32_constants = {
        node.output[0]: node for node in fp32_model.graph.node if node.op_type == "Constant"
    }
    initializers = {init.name: init for init in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    consumers: dict[str, list[Any]] = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    added: list[Any] = []
    up: dict[str, str] = {}

    def readers_fp32(name: str) -> bool:
        return all(reader.name in fp32_nodes for reader in consumers[name])

    def fp32_value(name: str) -> str:
        """Name of an fp32 tensor that holds the value of ``name``."""
        if types.get(name) != TensorProto.FLOAT16:
            return name
        if name in up:
            return up[name]
        producer = producers.get(name)
        if name in initializers and name in fp32_initializers:
            if readers_fp32(name):
                initializers[name].CopyFrom(fp32_initializers[name])
                up[name] = name
            else:
                restored = copy.deepcopy(fp32_initializers[name])
                restored.name = f"{name}_fp32"
                graph.initializer.append(restored)
                up[name] = restored.name
        elif producer is not None and producer.op_type == "Constant" and name in fp32_constants:
            if readers_fp32(name):
                producer.CopyFrom(fp32_constants[name])
                up[name] = name
            else:
                restored = copy.deepcopy(fp32_constants[name])
                restored.name = f"{producer.name}_fp32"
                restored.output[0] = f"{name}_fp32"
                added.append(restored)
                up[name] = restored.output[0]
        elif (
            producer is not None
            and producer.op_type == "Cast"
            and types.get(producer.input[0]) == TensorProto.FLOAT
        ):
            # Read the fp32 value the converter cast down, e.g. a graph input
            up[name] = producer.input[0]
        else:
            cast = helper.make_node(
                "Cast", [name], [f"{name}_to_fp32"], name=f"{name}_to_fp32", to=TensorProto.FLOAT
            )
            added.append(cast)
            up[name] = cast.output[0]
        types[up[name]] = TensorProto.FLOAT
        return up[name]

    for node in graph.node:
        if node.name not in fp32_nodes:
            continue
        for index, name in enumerate(node.input):
            if name:
                node.input[index] = fp32_value(name)
        if node.op_type == "Constant" and node.output[0] in fp32_constants:
            node.CopyFrom(fp32_constants[node.output[0]])
        for attribute in node.attribute:
            if (
                node.op_type == "Cast"
                and attribute.name == "to"
                and attribute.i == TensorProto.FLOAT16
            ):
                attribute.i = TensorProto.FLOAT
            if (
                node.op_type == "ConstantOfShape"
                and attribute.name == "value"
                and attribute.t.data_type == TensorProto.FLOAT16
            ):
                value = numpy_helper.to_array(attribute.t).astype(np.float32)
                attribute.t.CopyFrom(numpy_helper.from_array(value))
        for output in node.output:
            if types.get(output) == TensorProto.FLOAT16:
                types[output] = TensorProto.FLOAT

    fp32_inputs: dict[str, set[int]] = collections.defaultdict(set)
    for declared in op_inputs:
        fp32_inputs[declared.op_type].update(declared.indices)
    down: dict[str, str] = {}
    for node in graph.node:
        if node.name in fp32_nodes:
            continue
        contract = fp32_inputs.get(node.op_type, set())
        for index, name in enumerate(node.input):
            if index in contract:
                node.input[index] = fp32_value(name)
                continue
            producer = producers.get(name)
            if (
                producer is None
                or producer.name not in fp32_nodes
                or types.get(name) != TensorProto.FLOAT
                or node.op_type == "Cast"
            ):
                continue
            if name not in down:
                cast = helper.make_node(
                    "Cast",
                    [name],
                    [f"{name}_to_fp16"],
                    name=f"{name}_to_fp16",
                    to=TensorProto.FLOAT16,
                )
                added.append(cast)
                down[name] = cast.output[0]
            node.input[index] = down[name]

    graph.node.extend(added)
    for value in graph.value_info:
        if types.get(value.name) == TensorProto.FLOAT:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    _remove_dead_nodes(model)
    _sort_nodes(model)
    return len(fp32_nodes)


def _remove_dead_nodes(model: Any) -> None:
    """Drop the nodes with outputs that nothing reads, e.g. casts the raise bypassed.

    The sweep covers the whole graph, so it also drops nodes that were dead in the export
    already. Nodes without outputs are kept, they have no value that could be unread.
    """
    graph = model.graph
    outputs = {output.name for output in graph.output}
    while True:
        read = {name for node in graph.node for name in node.input} | outputs
        dead = [
            node
            for node in graph.node
            if node.output and not any(out in read for out in node.output)
        ]
        if not dead:
            return
        for node in dead:
            graph.node.remove(node)


def _sort_nodes(model: Any) -> None:
    """Order the nodes topologically, the raise appends its casts at the end.

    Raises:
      ValueError: If a node reads a value no node, input or initializer provides.
    """
    graph = model.graph
    available = {value.name for value in graph.input} | {i.name for i in graph.initializer} | {""}
    ordered: list[Any] = []
    pending = list(graph.node)
    while pending:
        ready = [node for node in pending if all(name in available for name in node.input)]
        if not ready:
            node = pending[0]
            raise ValueError(
                f"{node.name} reads {[n for n in node.input if n not in available]}, which no "
                "node provides."
            )
        for node in ready:
            ordered.append(node)
            available.update(node.output)
        pending = [node for node in pending if node not in ready]
    del graph.node[:]
    graph.node.extend(ordered)


def _mixed_type_nodes(model: Any) -> list[str]:
    """Standard nodes whose inputs of one type parameter have different float element types.

    A strongly typed TensorRT build rejects such a node. Custom ops are left to their contracts.
    """
    types = _value_types(model)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    mixed = []
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            continue
        schema = defs.get_schema(node.op_type, opset)
        groups: dict[str, set[int]] = collections.defaultdict(set)
        for index, name in enumerate(node.input):
            element_type = types.get(name)
            if name and element_type in _FLOAT_TYPES:
                formal = schema.inputs[min(index, len(schema.inputs) - 1)]
                groups[formal.type_str].add(element_type)
        if any(len(element_types) > 1 for element_types in groups.values()):
            mixed.append(node.name)
    return mixed
