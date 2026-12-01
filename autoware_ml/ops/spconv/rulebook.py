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

"""Precomputed rulebooks for the down-sampling sparse convolutions of a deployed graph.

The rulebook of a down-sampling layer (which input voxel feeds which output voxel, per kernel
offset) has a data-dependent size, which the engine has to wait for on the host. The rulebooks
depend only on the voxel coordinates, so they can be computed outside the graph and passed to
it as inputs. Submanifold layers keep their in-graph rulebooks: their output voxels are their
input voxels.

A runtime that feeds such a graph binds the ``rulebook/<indice_key>/<slot>`` inputs and reads
the ``rulebook_stages`` metadata to generate them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path

from jaxtyping import Int32
import onnx
import torch

from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.utils.onnx_meta import meta_value_to_str

if IS_SPCONV_AVAILABLE:
    from spconv.core import ConvAlgo
    from spconv.pytorch.conv import SparseConvolution
    from spconv.pytorch.core import ImplicitGemmIndiceData
    from spconv.tools import CUDAKernelTimer

    from autoware_ml.ops.spconv.sparse_conv import resolve_output_spatial_shape
    from autoware_ml.ops.spconv.sparse_functional import get_indice_pairs_implicit_gemm

logger = logging.getLogger(__name__)

#: One tensor of a rulebook; all four are int32.
RulebookTensor = Int32[torch.Tensor, "*shape"]

#: The four tensors of one rulebook, in the order ``GetIndicePairsImplicitGemm`` emits them.
RULEBOOK_SLOTS = ("out_indices", "pair_fwd", "pair_mask", "mask_argsort")
INPUT_NAMESPACE = "rulebook"
#: ``metadata_props`` keys, named as the runtime reads them: the geometry of each layer, the
#: order of the convolutions' spatial columns in the graph's ``coors``, and whether the pair
#: masks are sorted.
LAYERS_METADATA_KEY = "rulebook_stages"
COORS_PERMUTATION_METADATA_KEY = "rulebook_coors_permutation"
DO_SORT_METADATA_KEY = "rulebook_do_sort"


@dataclass(frozen=True)
class DownsampleLayer:
    """One down-sampling sparse convolution whose rulebook is precomputed.

    Attributes:
        indice_key: The key the layer looks its rulebook up under; also names the layer's
            graph inputs.
        algo: The layer's convolution algorithm, which the rulebook layout depends on.
        kernel_size: Kernel size per spatial axis.
        stride: Stride per spatial axis.
        padding: Padding per spatial axis.
        dilation: Dilation per spatial axis.
        output_padding: Output padding per spatial axis.
        spatial_shape: Spatial shape of the layer's input.
        out_spatial_shape: Spatial shape of the layer's output.
    """

    indice_key: str
    algo: ConvAlgo
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    dilation: tuple[int, ...]
    output_padding: tuple[int, ...]
    spatial_shape: tuple[int, ...]
    out_spatial_shape: tuple[int, ...]

    @property
    def kernel_volume(self) -> int:
        """Number of kernel offsets, the leading dimension of ``pair_fwd``."""
        volume = 1
        for size in self.kernel_size:
            volume *= size
        return volume

    @property
    def onnx_base(self) -> str:
        """Prefix of the graph-input names of this layer's four tensors."""
        return f"{INPUT_NAMESPACE}/{self.indice_key}"

    def input_name(self, slot: str) -> str:
        """Give the graph-input name of one rulebook tensor.

        Args:
            slot: One of :data:`RULEBOOK_SLOTS`.

        Returns:
            ``rulebook/<indice_key>/<slot>``.
        """
        return f"{self.onnx_base}/{slot}"

    @property
    def input_names(self) -> tuple[str, ...]:
        """This layer's four graph-input names, in :data:`RULEBOOK_SLOTS` order."""
        return tuple(self.input_name(slot) for slot in RULEBOOK_SLOTS)

    def metadata(self) -> dict[str, object]:
        """Describe the layer for the ``rulebook_stages`` metadata, with spconv's key names.

        Returns:
            The input-name prefix, the algorithm, the kernel geometry and the input shape.
        """
        return {
            "onnx_base": self.onnx_base,
            "algo": int(self.algo.value),
            "ksize": list(self.kernel_size),
            "stride": list(self.stride),
            "padding": list(self.padding),
            "dilation": list(self.dilation),
            "spatial_shape": list(self.spatial_shape),
        }


def downsample_layers(
    layers: Sequence[SparseConvolution], sparse_shape: Sequence[int]
) -> tuple[DownsampleLayer, ...]:
    """Describe the down-sampling layers of a sparse encoder, with their input shapes.

    Args:
        layers: Every sparse convolution of the encoder in forward order: the spatial shape
            cascades through all of them.
        sparse_shape: Spatial shape of the encoder's input.

    Returns:
        The down-sampling layers, in forward order.

    Raises:
        ValueError: On a down-sampling layer without an indice key or sharing one, or on a
            transposed layer.
    """
    described: list[DownsampleLayer] = []
    spatial_shape = [int(size) for size in sparse_shape]
    for layer in layers:
        out_spatial_shape = resolve_output_spatial_shape(
            spatial_shape,
            subm=layer.subm,
            transposed=layer.transposed,
            kernel_size=list(layer.kernel_size),
            stride=list(layer.stride),
            padding=list(layer.padding),
            dilation=list(layer.dilation),
            output_padding=list(layer.output_padding),
        )
        if not layer.subm:
            if layer.transposed:
                raise ValueError("Rulebook precompute supports forward down-sampling layers only.")
            if layer.indice_key is None:
                raise ValueError(
                    "A down-sampling sparse convolution needs an indice_key for its rulebook "
                    "to be precomputed: the layer looks the rulebook up by that key."
                )
            if any(other.indice_key == layer.indice_key for other in described):
                raise ValueError(
                    f"Two down-sampling layers share indice_key {layer.indice_key!r}; each "
                    "needs its own rulebook."
                )
            described.append(
                DownsampleLayer(
                    indice_key=layer.indice_key,
                    algo=layer.algo,
                    kernel_size=tuple(int(k) for k in layer.kernel_size),
                    stride=tuple(int(s) for s in layer.stride),
                    padding=tuple(int(p) for p in layer.padding),
                    dilation=tuple(int(d) for d in layer.dilation),
                    output_padding=tuple(int(p) for p in layer.output_padding),
                    spatial_shape=tuple(spatial_shape),
                    out_spatial_shape=tuple(int(size) for size in out_spatial_shape),
                )
            )
        spatial_shape = [int(size) for size in out_spatial_shape]
    return tuple(described)


def rulebook_input_names(layers: Sequence[DownsampleLayer]) -> tuple[str, ...]:
    """List the graph-input names of the rulebooks.

    Args:
        layers: The down-sampling layers.

    Returns:
        The names layer by layer, in :data:`RULEBOOK_SLOTS` order within a layer.
    """
    return tuple(name for layer in layers for name in layer.input_names)


def rulebook_dynamic_axes(layers: Sequence[DownsampleLayer]) -> dict[str, dict[int, str]]:
    """Give the ONNX dynamic axes of the rulebook inputs.

    Args:
        layers: The down-sampling layers.

    Returns:
        For every rulebook input, the axis that holds the layer's output voxel count.
    """
    axes: dict[str, dict[int, str]] = {}
    for layer in layers:
        count = f"{layer.indice_key}_num"
        axes[layer.input_name("out_indices")] = {0: count}
        axes[layer.input_name("pair_fwd")] = {1: count}
        axes[layer.input_name("pair_mask")] = {0: count}
        axes[layer.input_name("mask_argsort")] = {0: count}
    return axes


def precompute_rulebooks(
    coords: Int32[torch.Tensor, "num_voxels 4"],
    batch_size: int,
    layers: Sequence[DownsampleLayer],
    *,
    do_sort: bool,
) -> dict[str, RulebookTensor]:
    """Generate the rulebook of every layer, feeding each layer's output voxels to the next.

    Makes the ``GetIndicePairsImplicitGemm`` call the layer in the graph makes.

    Args:
        coords: ``[batch, *spatial]`` voxel coordinates in the convolutions' column order.
        batch_size: Number of samples in ``coords``.
        layers: The down-sampling layers, from :func:`downsample_layers`.
        do_sort: Whether the pair masks are sorted; it has to match the graph the
            rulebooks feed.

    Returns:
        Graph-input name to tensor, for every layer and slot.
    """
    timer = CUDAKernelTimer(False)
    tensors: dict[str, RulebookTensor] = {}
    current = coords.int().contiguous()
    with torch.no_grad():
        for layer in layers:
            # The arguments of SparseConvolution's own call for a down-sampling layer: subm
            # and transposed False, is_train True, no allocator.
            rulebook = get_indice_pairs_implicit_gemm(
                current,
                batch_size,
                list(layer.spatial_shape),
                layer.algo,
                list(layer.kernel_size),
                list(layer.stride),
                list(layer.padding),
                list(layer.dilation),
                list(layer.output_padding),
                False,
                False,
                True,
                None,
                timer,
                do_sort,
            )
            for slot, tensor in zip(RULEBOOK_SLOTS, rulebook[: len(RULEBOOK_SLOTS)], strict=True):
                tensors[layer.input_name(slot)] = tensor.int().contiguous()
            current = tensors[layer.input_name("out_indices")]
    return tensors


def rulebook_indice_data(
    layer: DownsampleLayer, tensors: Mapping[str, RulebookTensor]
) -> ImplicitGemmIndiceData:
    """Wrap one layer's tensors as the indice data the layer finds under its indice key.

    Args:
        layer: The down-sampling layer.
        tensors: Rulebook tensors by graph-input name; it may hold every layer's.

    Returns:
        The indice data, without the layer's input indices: the layer checks the geometry.
    """
    out_indices = tensors[layer.input_name("out_indices")]
    return ImplicitGemmIndiceData(
        out_indices,
        None,
        tensors[layer.input_name("pair_fwd")],
        None,
        tensors[layer.input_name("pair_mask")],
        None,
        tensors[layer.input_name("mask_argsort")],
        mask_argsort_bwd_splits=None,
        masks=[None],
        spatial_shape=list(layer.spatial_shape),
        out_spatial_shape=list(layer.out_spatial_shape),
        is_subm=False,
        algo=layer.algo,
        ksize=list(layer.kernel_size),
        stride=list(layer.stride),
        padding=list(layer.padding),
        dilation=list(layer.dilation),
        out_voxel_num=int(out_indices.shape[0]),
    )


def embed_rulebook_metadata(
    onnx_path: str | Path,
    *,
    layers: Sequence[DownsampleLayer],
    coors_permutation: Sequence[int],
    do_sort: bool,
) -> Path:
    """Record in an exported graph what a runtime needs to generate its rulebooks.

    Args:
        onnx_path: Exported ONNX file, rewritten in place.
        layers: The down-sampling layers whose rulebooks the graph takes as inputs.
        coors_permutation: For each spatial column of the convolutions, the column of the
            graph's ``coors`` it comes from: ``(1, 2, 0)`` maps ``[z, y, x]`` onto
            ``[y, x, z]``.
        do_sort: Whether the pair masks are sorted.

    Returns:
        ``onnx_path``.
    """
    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path))
    props = {prop.key: prop.value for prop in model.metadata_props}
    props[LAYERS_METADATA_KEY] = json.dumps(
        [layer.metadata() for layer in layers], separators=(",", ":")
    )
    props[COORS_PERMUTATION_METADATA_KEY] = meta_value_to_str(
        [int(column) for column in coors_permutation]
    )
    props[DO_SORT_METADATA_KEY] = meta_value_to_str(bool(do_sort))
    onnx.helper.set_model_props(model, props)
    onnx.save(model, str(onnx_path))
    logger.info(
        "Rulebook metadata in %s: %d down-sampling layer(s) recorded.", onnx_path.name, len(layers)
    )
    return onnx_path
