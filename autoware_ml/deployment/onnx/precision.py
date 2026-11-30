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

"""FP16 cast for exported graphs that carry Q/DQ nodes or runtime plugin ops.

The graph goes fp16 (the *sea*) except for fp32 *islands*: the Q/DQ pairs feeding a
Gemm/MatMul and the ops TensorRT only parses in fp32. Conv-side Q/DQ go fp16 with the sea.
Each float edge between the two gets one Cast, the plugin inputs a plugin reads as fp32 stay
fp32, and the graph I/O stays fp32.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper

from autoware_ml.deployment.onnx.dtypes import is_float, tensor_types
from autoware_ml.deployment.onnx.inspect import DEQUANTIZE_OPS, QDQ_OPS, QUANTIZE_OPS
from autoware_ml.ops.spconv.contract import (
    AUTOWARE_DOMAIN,
    IMPLICIT_GEMM_FP32_INPUT_SLOTS,
    IMPLICIT_GEMM_OP,
)

logger = logging.getLogger(__name__)

#: Ops whose Q/DQ stay fp32. TensorRT 10.8 and 10.16 emit NaN from a strongly typed fp16
#: Q/DQ -> INT8 Gemm when the fp16 combined scale ``s_x * s_w[c]`` is subnormal; fp32-typed
#: Q/DQ take another kernel and are exact. Conv kernels evaluate identically with fp16 Q/DQ.
_LINEAR_OPS = frozenset({"Gemm", "MatMul"})

#: Layout ops between a DQ and its linear op (modelopt's FP8 export spells a Linear as weight
#: DQ -> Transpose -> MatMul). They join the island because a Cast between a DQ and its
#: consumer defeats TensorRT's Q/DQ fusion.
_LAYOUT_OPS = frozenset({"Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Identity"})

#: Float input slots of the island ops that also read integers (a quantized tensor, a zero
#: point, a Reshape shape), so that an untyped integer edge is never cast. An island op
#: without a row is checked on every input.
_ISLAND_FLOAT_INPUT_SLOTS: dict[str, tuple[int, ...]] = {
    "QuantizeLinear": (0, 1),
    "TRT_FP8QuantizeLinear": (0, 1),
    "DequantizeLinear": (1,),
    "TRT_FP8DequantizeLinear": (1,),
    "Transpose": (0,),
    "Reshape": (0,),
    "Flatten": (0,),
    "Squeeze": (0,),
    "Unsqueeze": (0,),
    "Identity": (0,),
}

#: QuantizeLinear / DequantizeLinear accept an fp16 input and scale from opset 19.
_FP16_QDQ_MIN_OPSET = 19

#: Ops TensorRT's parser rejects in fp16 (``Range``: "only supports int32, int64, fp32");
#: each is an fp32 island of its own.
_FP32_ONLY_OPS = frozenset({"Range"})

#: Plugin input slots that stay fp32 in the sea, keyed by ``(domain, op_type)`` and then by
#: input count (one op can have several input forms). Casting them to fp16 fails the engine
#: build with "could not find any supported formats consistent with input types".
_PLUGIN_FP32_INPUT_SLOTS: dict[tuple[str, str], dict[int, tuple[int, ...]]] = {
    (AUTOWARE_DOMAIN, IMPLICIT_GEMM_OP): IMPLICIT_GEMM_FP32_INPUT_SLOTS,
}

_CONTROL_FLOW_OPS = frozenset({"If", "Loop", "Scan"})


@dataclass
class _Fp16Cast:
    """One graph being cast: its indexes, the casts to splice in and the steps of the cast.

    ``types``, the island, the pinned plugin slots and the producers / consumers describe the
    graph before any rewrite and stay valid during it: every step only retypes tensors or
    redirects edges to the casts it adds.
    """

    model: onnx.ModelProto
    #: Element type of every tensor the graph settles, by name.
    types: dict[str, int]
    #: Names of the nodes that stay fp32.
    island: set[str]
    producer_of: dict[str, onnx.NodeProto]
    consumers_of: dict[str, list[onnx.NodeProto]]
    node_by_name: dict[str, onnx.NodeProto]
    #: ``(node name, input slot)`` of the plugin inputs that stay fp32, and the tensors there.
    pinned_fp32_slots: set[tuple[str, int]]
    pinned_fp32_names: set[str]
    #: fp32 graph outputs that sea nodes produce; a cast ends up owning each of these names.
    sea_graph_outputs: set[str]
    #: ``(anchor node name, cast)``: spliced after the anchor, or first for ``None``.
    inserted: list[tuple[str | None, onnx.NodeProto]] = field(default_factory=list)
    #: Names the casts added so far own; a second cast of one tensor reuses the first.
    cast_names: set[str] = field(default_factory=set)

    @classmethod
    def index(cls, model: onnx.ModelProto) -> _Fp16Cast:
        """Index a model for the cast, naming its unnamed nodes.

        Args:
            model: Model to cast; it is modified in place by the steps.

        Returns:
            The cast of ``model``, with nothing rewritten yet.
        """
        graph = model.graph
        cls._assign_missing_node_names(graph)
        island = cls._island_names(graph)
        producer_of = {out: node for node in graph.node for out in node.output}
        consumers_of: dict[str, list[onnx.NodeProto]] = {}
        pinned_fp32_slots: set[tuple[str, int]] = set()
        pinned_fp32_names: set[str] = set()
        for node in graph.node:
            for name in node.input:
                consumers_of.setdefault(name, []).append(node)
            for slot in cls._plugin_fp32_slots(node):
                if node.input[slot]:
                    pinned_fp32_slots.add((node.name, slot))
                    pinned_fp32_names.add(node.input[slot])
        sea_graph_outputs = {
            output.name
            for output in graph.output
            if output.type.tensor_type.elem_type == TensorProto.FLOAT
            and output.name in producer_of
            and producer_of[output.name].name not in island
        }
        return cls(
            model=model,
            types=tensor_types(model),
            island=island,
            producer_of=producer_of,
            consumers_of=consumers_of,
            node_by_name={node.name: node for node in graph.node},
            pinned_fp32_slots=pinned_fp32_slots,
            pinned_fp32_names=pinned_fp32_names,
            sea_graph_outputs=sea_graph_outputs,
        )

    @staticmethod
    def _plugin_fp32_slots(node: onnx.NodeProto) -> tuple[int, ...]:
        """Return the input slots of a node that its plugin reads as fp32.

        Args:
            node: Node of any op type.

        Returns:
            The slots, empty for a node that is not a plugin op with such inputs.
        """
        by_input_count = _PLUGIN_FP32_INPUT_SLOTS.get((node.domain, node.op_type), {})
        return by_input_count.get(len(node.input), ())

    @staticmethod
    def _assign_missing_node_names(graph: onnx.GraphProto) -> None:
        """Name the unnamed nodes; the island and the cast anchors are keyed by node name.

        Args:
            graph: Graph whose nodes are named in place.
        """
        taken = {node.name for node in graph.node if node.name}
        for index, node in enumerate(graph.node):
            if node.name:
                continue
            candidate = f"{node.op_type}_{index}"
            while candidate in taken:
                candidate += "_"
            node.name = candidate
            taken.add(candidate)

    @classmethod
    def _island_names(cls, graph: onnx.GraphProto) -> set[str]:
        """Return the names of the nodes that stay fp32.

        Args:
            graph: Graph with every node named.

        Returns:
            Names of the standard-domain ``_FP32_ONLY_OPS`` nodes and of the linear islands.
        """
        fp32_only = {
            node.name for node in graph.node if node.op_type in _FP32_ONLY_OPS and not node.domain
        }
        return fp32_only | cls._linear_island_names(graph)

    @classmethod
    def _linear_island_names(cls, graph: onnx.GraphProto) -> set[str]:
        """Return the names of the nodes of the linear Q/DQ islands.

        A linear island is a DQ whose output reaches a Gemm/MatMul, directly or through layout
        ops, with its Q, the producers of their scales and zero points, the layout ops and the
        linear op: the pattern TensorRT fuses into one INT8 kernel.

        Args:
            graph: Graph with every node named.

        Returns:
            Names of the island nodes.
        """
        producer_of = {out: node for node in graph.node for out in node.output}
        consumers_of: dict[str, list[onnx.NodeProto]] = {}
        for node in graph.node:
            for name in node.input:
                consumers_of.setdefault(name, []).append(node)

        island: set[str] = set()
        for node in graph.node:
            if node.op_type not in DEQUANTIZE_OPS or not node.output:
                continue
            readers = cls._linear_readers(node.output[0], consumers_of)
            if not readers:
                continue
            pair = [node]
            quantize = producer_of.get(node.input[0])
            if quantize is not None and quantize.op_type in QUANTIZE_OPS:
                pair.append(quantize)
            for member in pair:
                readers.extend(
                    producer_of[name] for name in member.input[1:] if name in producer_of
                )
            island.update(member.name for member in pair + readers)
        return island

    @staticmethod
    def _linear_readers(
        name: str, consumers_of: dict[str, list[onnx.NodeProto]]
    ) -> list[onnx.NodeProto]:
        """Return the linear ops a DQ output reaches and the layout ops on the way.

        Args:
            name: Output of a dequantize node.
            consumers_of: Consumers of every tensor, by tensor name.

        Returns:
            The Gemm/MatMul nodes reading the tensor, directly or through layout ops, and those
            layout ops; empty when it reaches no linear op.
        """
        hops: list[onnx.NodeProto] = []
        linear: list[onnx.NodeProto] = []
        frontier: list[tuple[str, list[onnx.NodeProto]]] = [(name, [])]
        while frontier:
            tensor, path = frontier.pop()
            for consumer in consumers_of.get(tensor, []):
                if consumer.op_type in _LINEAR_OPS:
                    linear.append(consumer)
                    hops.extend(path)
                elif consumer.op_type in _LAYOUT_OPS and consumer.input[0] == tensor:
                    frontier.append((consumer.output[0], path + [consumer]))
        return hops + linear

    def _fp32_input_slots(self, node: onnx.NodeProto) -> list[int]:
        """Return the input slots a node reads as fp32.

        Args:
            node: Node of the graph.

        Returns:
            The float input slots of an island node, the pinned slots of a plugin node, and
            nothing for another sea node.
        """
        if not self._in_island(node):
            return list(self._plugin_fp32_slots(node))
        every_slot = range(len(node.input))
        float_slots = _ISLAND_FLOAT_INPUT_SLOTS.get(node.op_type, every_slot)
        return [slot for slot in every_slot if slot in float_slots]

    @staticmethod
    def _replace_input(node: onnx.NodeProto, old: str, new: str) -> None:
        """Make a node read ``new`` wherever it reads ``old``.

        Args:
            node: Node to rewire in place.
            old: Tensor name to replace.
            new: Tensor name to read instead.
        """
        for index, name in enumerate(node.input):
            if name == old:
                node.input[index] = new

    @property
    def graph(self) -> onnx.GraphProto:
        """The graph being cast."""
        return self.model.graph

    def _in_island(self, node: onnx.NodeProto) -> bool:
        """Return whether a node stays fp32.

        Args:
            node: Node of the graph.

        Returns:
            ``True`` for an island node.
        """
        return node.name in self.island

    def _reads_as_fp32(self, node: onnx.NodeProto, name: str) -> bool:
        """Return whether a node reads a tensor as fp32.

        Args:
            node: Consumer of ``name``.
            name: Tensor name.

        Returns:
            ``True`` for an island node and for a plugin node reading it in a pinned slot.
        """
        return self._in_island(node) or any(
            (node.name, slot) in self.pinned_fp32_slots
            for slot, value in enumerate(node.input)
            if value == name
        )

    def _sea_users(self, name: str) -> list[onnx.NodeProto]:
        """Return the nodes that read a tensor as fp16.

        Args:
            name: Tensor name, as the graph had it before the cast.

        Returns:
            Its consumers, without the island nodes and the pinned plugin slots.
        """
        return [
            node for node in self.consumers_of.get(name, []) if not self._reads_as_fp32(node, name)
        ]

    def _settled_type(self, name: str, node: onnx.NodeProto, role: str) -> int:
        """Return the element type a tensor on an island edge had before the cast.

        Args:
            name: Tensor name.
            node: Island node that reads or writes it.
            role: What the tensor is to ``node``, for the error message.

        Returns:
            The ``TensorProto`` element type.

        Raises:
            ValueError: If the graph does not settle the type.
        """
        dtype = self.types.get(name)
        if dtype is None:
            raise ValueError(
                f"cast_graph_to_fp16 cannot type tensor {name!r}, {role} of fp32 node "
                f"{node.name!r} ({node.op_type}): it is not a graph input, initializer or "
                "Constant, and ONNX shape inference does not reach it, typically a "
                "custom-domain producer without value_info. Declare it with a value_info "
                f"entry, or give {node.op_type!r} a row in _ISLAND_FLOAT_INPUT_SLOTS; an "
                "integer edge taken for FLOAT would be cast."
            )
        return dtype

    def _add_cast(self, source: str, target: str, to: int, anchor: str | None) -> bool:
        """Queue ``target = Cast(source)`` for splicing.

        Args:
            source: Tensor to cast.
            target: Name of the cast and of its output.
            to: Element type to cast to.
            anchor: Name of the node the cast goes after, ``None`` for the front of the graph.

        Returns:
            ``False`` when ``target`` already exists and nothing was queued.
        """
        if target in self.cast_names or target in self.node_by_name:
            return False
        self.inserted.append(
            (anchor, helper.make_node("Cast", [source], [target], to=to, name=target))
        )
        self.cast_names.add(target)
        return True

    def check_supported(self, onnx_name: str) -> None:
        """Refuse a graph the cast would convert wrongly.

        Args:
            onnx_name: File name of the graph, for the error message.

        Raises:
            NotImplementedError: For a graph with control flow.
            ValueError: For conv-side Q/DQ in a graph below opset 19.
        """
        control_flow = sorted(
            {node.op_type for node in self.graph.node if node.op_type in _CONTROL_FLOW_OPS}
        )
        if control_flow:
            raise NotImplementedError(
                "cast_graph_to_fp16 does not handle control-flow subgraphs "
                f"({', '.join(control_flow)} in {onnx_name}): their bodies would keep fp32 "
                "tensors against the converted fp16 graph."
            )
        sea_standard_qdq = [
            node
            for node in self.graph.node
            if node.op_type in QDQ_OPS and not node.domain and not self._in_island(node)
        ]
        default_opset = next(
            (o.version for o in self.model.opset_import if o.domain in ("", "ai.onnx")), 0
        )
        if sea_standard_qdq and default_opset < _FP16_QDQ_MIN_OPSET:
            raise ValueError(
                f"cast_graph_to_fp16 retypes {len(sea_standard_qdq)} conv-side Q/DQ node(s) of "
                f"{onnx_name} to fp16, which QuantizeLinear/DequantizeLinear only allow from "
                f"opset {_FP16_QDQ_MIN_OPSET}; the graph is opset {default_opset}. Export with "
                f"deploy.onnx.opset_version >= {_FP16_QDQ_MIN_OPSET}."
            )

    def retype_initializers(self) -> None:
        """Turn the fp32 initializers the sea reads into fp16.

        An initializer read only as fp32 stays; one read both ways keeps its fp32 values and
        gets an fp16 twin for the sea.

        Raises:
            ValueError: If a Q/DQ scale of the sea underflows to zero in fp16.
        """
        twins = []
        qdq_scale_names = {
            node.input[1]
            for node in self.graph.node
            if node.op_type in QDQ_OPS and len(node.input) > 1
        }
        for init in self.graph.initializer:
            if init.data_type != TensorProto.FLOAT:
                continue
            users = self.consumers_of.get(init.name, [])
            sea_users = self._sea_users(init.name)
            if not sea_users:
                continue
            values = numpy_helper.to_array(init)
            half_values = values.astype("float16")
            underflows = (values > 0) & (half_values == 0)
            # A scale under fp16's smallest subnormal (~6e-8) flushes to zero, which is not a
            # Q/DQ any more; only a recalibration can fix it.
            if init.name in qdq_scale_names and underflows.any():
                raise ValueError(
                    f"Q/DQ scale {init.name!r} has {int(underflows.sum())} positive entries "
                    "that underflow to zero in fp16 (min "
                    f"{float(values[values > 0].min()):.3e}). Keep this module fp32 or "
                    "recalibrate it."
                )
            if len(sea_users) == len(users):
                init.CopyFrom(numpy_helper.from_array(half_values, init.name))
                continue
            twin = numpy_helper.from_array(half_values, init.name + "__fp16")
            twins.append(twin)
            for node in sea_users:
                self._replace_input(node, init.name, twin.name)
        self.graph.initializer.extend(twins)

    def retype_constant_attributes(self) -> None:
        """Turn the fp32 tensor attributes of sea nodes (Constant, ConstantOfShape) into fp16."""
        for node in self.graph.node:
            if self._in_island(node):
                continue
            for attribute in node.attribute:
                if (
                    attribute.type == attribute.TENSOR
                    and attribute.t.data_type == TensorProto.FLOAT
                ):
                    attribute.t.CopyFrom(
                        numpy_helper.from_array(
                            numpy_helper.to_array(attribute.t).astype("float16"), attribute.t.name
                        )
                    )

    def _island_float_inputs(self) -> set[str]:
        """Return the tensors read as fp32: by an island node or in a pinned plugin slot.

        Returns:
            The tensors in the float input slots of the island nodes and in the pinned slots.
        """
        names = {
            node.input[slot]
            for node in self.graph.node
            if self._in_island(node)
            for slot in self._fp32_input_slots(node)
        }
        return names | self.pinned_fp32_names

    def retarget_sea_casts(self) -> set[str]:
        """Make the sea's casts to FLOAT target fp16, except those feeding an fp32 reader.

        A cast read both ways stays fp32 and gets an fp16 twin of the same source for the sea:
        a cast chained off the fp32 one would round twice.

        Returns:
            The outputs of the casts kept fp32; the boundary casts must not cast them again.

        Raises:
            ValueError: If the twin's name is already taken.
        """
        island_float_inputs = self._island_float_inputs()
        kept_fp32: set[str] = set()
        for node in list(self.graph.node):
            if self._in_island(node) or node.op_type != "Cast":
                continue
            to_float = [a for a in node.attribute if a.name == "to" and a.i == TensorProto.FLOAT]
            if not to_float:
                continue
            produced = node.output[0]
            if produced not in island_float_inputs:
                to_float[0].i = TensorProto.FLOAT16
                continue
            kept_fp32.add(produced)
            sea_users = self._sea_users(produced)
            if not sea_users:
                continue
            twin_name = produced + "__fp16"
            if not self._add_cast(node.input[0], twin_name, TensorProto.FLOAT16, node.name):
                raise ValueError(
                    f"Cannot split cast {node.name!r} between its fp32 and fp16 readers: "
                    f"{twin_name!r} already exists."
                )
            for user in sea_users:
                self._replace_input(user, produced, twin_name)
        return kept_fp32

    def cast_graph_inputs(self) -> None:
        """Feed each fp32 graph input to the sea through one fp16 cast."""
        for graph_input in self.graph.input:
            if graph_input.type.tensor_type.elem_type != TensorProto.FLOAT:
                continue
            sea_users = self._sea_users(graph_input.name)
            if not sea_users:
                continue
            cast_name = graph_input.name + "__fp16"
            self._add_cast(graph_input.name, cast_name, TensorProto.FLOAT16, None)
            for node in sea_users:
                self._replace_input(node, graph_input.name, cast_name)

    def _cast_input_to_fp32(self, node: onnx.NodeProto, slot: int) -> None:
        """Make a node read one sea-produced input through an fp32 cast.

        Args:
            node: Island node, or plugin node with a pinned slot.
            slot: Input slot of ``node`` to cast.
        """
        name = node.input[slot]
        # A sea graph output is renamed by resite_sea_graph_outputs; read its fp16 tensor.
        source = name + "__fp16" if name in self.sea_graph_outputs else name
        cast_name = name + "__fp32"
        self._add_cast(source, cast_name, TensorProto.FLOAT, self.producer_of[name].name)
        node.input[slot] = cast_name

    def cast_island_boundaries(self, kept_fp32: set[str]) -> None:
        """Add one fp32 cast per float edge into an island and one fp16 cast per edge out.

        A pinned plugin slot fed by the sea gets its fp32 cast like an island input. Integer
        and boolean edges are not cast.

        Args:
            kept_fp32: Outputs of the sea casts that :meth:`retarget_sea_casts` kept fp32.

        Raises:
            ValueError: If the graph does not settle the type of an island edge.
        """
        for node in list(self.graph.node):
            # An op without a row has no declared float slots, so each input must be typed.
            must_be_typed = self._in_island(node) and node.op_type not in _ISLAND_FLOAT_INPUT_SLOTS
            for slot in self._fp32_input_slots(node):
                name = node.input[slot]
                if not name:
                    continue
                if must_be_typed:
                    self._settled_type(name, node, f"input {slot}")
                if name in self.types and not is_float(self.types[name]):
                    continue
                source = self.producer_of.get(name)
                # fp32 already: an initializer, a graph input, an island output or a kept cast.
                if source is None or self._in_island(source) or name in kept_fp32:
                    continue
                self._cast_input_to_fp32(node, slot)
            if not self._in_island(node):
                continue
            for out in node.output:
                sea_users = self._sea_users(out) if out else []
                if not sea_users or self._settled_type(out, node, "output") != TensorProto.FLOAT:
                    continue
                cast_name = out + "__fp16"
                self._add_cast(out, cast_name, TensorProto.FLOAT16, node.name)
                for user in sea_users:
                    self._replace_input(user, out, cast_name)

    def resite_sea_graph_outputs(self) -> None:
        """Make each sea node behind an fp32 graph output write an internal fp16 tensor.

        A cast then owns the output name, and the internal consumers of the output read the
        fp16 tensor.
        """
        for graph_output in self.graph.output:
            name = graph_output.name
            if name not in self.sea_graph_outputs:
                continue
            producer = self.producer_of[name]
            internal = name + "__fp16"
            for index, output in enumerate(producer.output):
                if output == name:
                    producer.output[index] = internal
            for node in self.consumers_of.get(name, []):
                self._replace_input(node, name, internal)
            self._add_cast(internal, name, TensorProto.FLOAT, producer.name)

    def splice_casts(self) -> None:
        """Insert the queued casts after their anchors and drop the now stale ``value_info``."""
        graph = self.graph
        after: dict[str | None, list[onnx.NodeProto]] = {}
        for anchor, cast in self.inserted:
            after.setdefault(anchor, []).append(cast)
        rebuilt = list(after.get(None, ()))
        for node in graph.node:
            rebuilt.append(node)
            rebuilt.extend(after.get(node.name, ()))
        del graph.node[:]
        graph.node.extend(rebuilt)
        del graph.value_info[:]


def cast_graph_to_fp16(onnx_path: Path) -> None:
    """Cast a graph to fp16 in place around its fp32 islands, keeping the graph I/O fp32.

    Casts are decided per tensor edge, so integer and boolean edges are never cast, and an
    island edge of unknown type is refused rather than taken for FLOAT. The Q/DQ scales should
    already be initializers (:func:`autoware_ml.deployment.onnx.qdq.fold_qdq_params`): a
    scale left as a ``Constant`` is not checked for fp16 underflow.

    Args:
        onnx_path: ONNX file to rewrite.

    Raises:
        NotImplementedError: For a graph with control flow.
        ValueError: For conv-side Q/DQ below opset 19, a Q/DQ scale that underflows in fp16,
            or an island edge of unknown type.
    """
    cast = _Fp16Cast.index(onnx.load(str(onnx_path)))
    cast.check_supported(onnx_path.name)
    cast.retype_initializers()
    cast.retype_constant_attributes()
    kept_fp32 = cast.retarget_sea_casts()
    cast.cast_graph_inputs()
    cast.cast_island_boundaries(kept_fp32)
    cast.resite_sea_graph_outputs()
    cast.splice_casts()
    onnx.save(cast.model, str(onnx_path))
    logger.info(
        "Cast %s to fp16 around %d fp32 node(s); graph I/O kept fp32.",
        onnx_path.name,
        len(cast.island),
    )
