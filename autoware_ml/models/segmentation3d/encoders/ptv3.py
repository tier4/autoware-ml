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

"""Reusable PTv3 encoder components.

This module contains the reusable encoder-decoder blocks used by PTv3.
"""

from __future__ import annotations

import importlib
import math
from copy import deepcopy
from dataclasses import dataclass
from collections.abc import Sequence
from functools import partial
from typing import Any

import spconv.pytorch as spconv
import torch
import torch.nn as nn
from jaxtyping import Float, Int64
from torch.onnx.operators import shape_as_tensor

from autoware_ml.models.common.activation_checkpointing import (
    checkpoint_function,
    checkpointing_active,
)
from autoware_ml.ops.indexing.operators import argsort
from autoware_ml.ops.segment.segment_csr import segment_csr
from autoware_ml.ops.spconv.sparse_conv import ExportableSubMConv3d
from autoware_ml.ops.submanifold_conv import SubMConv3d
from autoware_ml.utils.point_cloud.batching import offset_to_bincount
from autoware_ml.utils.point_cloud.structures import Point, pooled_sparse_shape


def load_flash_attn_module() -> Any:
    """Import the ``flash_attn`` package used by serialized attention blocks.

    Returns:
        Imported ``flash_attn`` module.

    Raises:
        ImportError: Raised when ``flash_attn`` is not installed.
    """
    return importlib.import_module("flash_attn")


def is_sparse_conv_module(module: nn.Module) -> bool:
    """Return whether a module consumes sparse convolution tensors.

    Args:
        module: Module inspected for sparse-convolution semantics.

    Returns:
        ``True`` when the module expects sparse convolution tensors.
    """
    return spconv.modules.is_spconv_module(module) or isinstance(
        module, (SubMConv3d, ExportableSubMConv3d)
    )


def replace_submconv3d_for_export(module: nn.Module) -> None:
    """Replace native submanifold convolution layers with exportable spconv wrappers.

    :class:`SubMConv3d` of either library is converted: both carry spconv's
    constructor attributes and the KRSC weight layout, so the parameters move over
    unchanged. Export runs on spconv even when training ran on t4sparse.

    Args:
        module: Module hierarchy traversed in-place.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, ExportableSubMConv3d):
            continue
        if isinstance(child, (spconv.SubMConv3d, SubMConv3d)):
            exportable_child = ExportableSubMConv3d(
                child.in_channels,
                child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
                indice_key=child.indice_key,
                algo=child.algo,
                fp32_accum=child.fp32_accum,
                name=getattr(child, "name", None),
            )
            exportable_child = exportable_child.to(
                device=child.weight.device, dtype=child.weight.dtype
            )
            exportable_child.load_state_dict(child.state_dict())
            # A fresh module starts in training mode; the export copy it joins is in eval mode.
            exportable_child.train(child.training)
            module._modules[name] = exportable_child
            continue
        replace_submconv3d_for_export(child)


class PointModule(nn.Module):
    """Base class for modules that operate on :class:`Point` containers.

    Subclasses consume and return :class:`Point` objects, allowing PTv3 blocks
    to compose sparse, dense, and point-wise operations behind one interface.
    """


@dataclass
class SerializedPoolingMeta:
    """Pooling metadata for one encoder stage, fed to the exported graph as inputs."""

    indices: torch.Tensor  # [N] gather order grouping N input voxels into contiguous parent runs
    indptr: torch.Tensor  # [M+1] CSR run boundaries over `indices`; length defines M pooled voxels
    cluster: torch.Tensor  # [N] input voxel -> pooled voxel id, used by unpooling
    head_indices: torch.Tensor  # [M] representative input voxel per pooled voxel
    grid_coord: torch.Tensor  # [M, 3] integer voxel coordinates of pooled voxels
    patch_order: torch.Tensor  # [O, padded M] serialization order padded to whole attention windows
    serialized_inverse: torch.Tensor  # [O, M] inverse of the (unpadded) serialization order


def build_patch_order(serialized_order: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Pad every serialization order to whole attention windows.

    The trailing slots of the last window are filled with real tokens, so attention needs no
    mask. Values are positions in ``serialized_order``, ``|`` separates windows::

        patch_size 4, count 8:  0 1 2 3 | 4 5 6 7   whole windows, nothing to fill
        patch_size 4, count 6:  0 1 2 3 | 4 5 2 3   2 3 borrowed from the previous window
        patch_size 8, count 3:  0 1 2 1 2 0 1 2     below one window: cycles through the sample

    The deployed runtime (``autoware_ptv3``) reimplements this; its tests share the golden
    vectors in ``test_ptv3_encoder.py``.

    Args:
        serialized_order: ``[num_orders, count]`` permutations.
        patch_size: Attention window of the blocks at this level.

    Returns:
        ``[num_orders, ceil(count / patch_size) * patch_size]`` gather order.
    """
    count = int(serialized_order.shape[1])
    padded = math.ceil(count / patch_size) * patch_size
    if padded == count:
        return serialized_order
    # A multiple of `count` large enough to keep `slot - patch_size + cycle` non-negative.
    cycle = math.ceil(patch_size / count) * count
    tail = (
        torch.arange(count, padded, device=serialized_order.device, dtype=serialized_order.dtype)
        - patch_size
        + cycle
    ) % count
    return torch.cat([serialized_order, serialized_order[:, tail]], dim=1)


def expand_stage_flags(
    value: Sequence[Any] | Any | None, stage_count: int, default: Any, name: str
) -> list[Any]:
    """Broadcast a per-stage option into an explicit one-entry-per-stage list.

    Accepts ``None`` (use ``default`` everywhere), a scalar (same value
    everywhere), or an explicit sequence of exactly ``stage_count`` entries.

    Args:
        value: Configured option value.
        stage_count: Number of stages the option must cover.
        default: Value used when ``value`` is ``None``.
        name: Option name, used in the error message.

    Returns:
        List of ``stage_count`` per-stage values.

    Raises:
        ValueError: Raised when an explicit sequence has the wrong length.
    """
    if value is None:
        return [default] * stage_count
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return [value] * stage_count
    values = list(value)
    if len(values) != stage_count:
        raise ValueError(f"{name} must have {stage_count} entries, got {len(values)}.")
    return values


def _pooling_depth(stride: int) -> int:
    """Return how many serialized-code bit triplets are removed by one pooling stride."""
    depth = (math.ceil(stride) - 1).bit_length()
    if stride != (1 << depth):
        raise ValueError(f"SerializedPooling stride must be a power of two, got {stride}.")
    return depth


def build_serialized_pooling_meta(
    grid_coord: torch.Tensor,
    serialized_code: torch.Tensor,
    serialized_order: torch.Tensor,
    stride: int,
    patch_size: int,
) -> tuple[SerializedPoolingMeta, torch.Tensor, torch.Tensor]:
    """Build ONNX-facing serialized-pooling metadata for one encoder stage.

    Args:
        grid_coord: Input-level voxel coordinates.
        serialized_code: Input-level codes, ``[num_orders, count]``.
        serialized_order: Input-level orders, ``[num_orders, count]``.
        stride: Pooling stride of this stage.
        patch_size: Attention window of the pooled level's blocks; sizes its ``patch_order``.

    Returns:
        The stage's metadata, then the pooled level's codes and orders for the next stage.
    """
    depth = _pooling_depth(stride)
    pooled_code = serialized_code >> (depth * 3)

    indices = serialized_order[0]
    sorted_code = pooled_code[0].index_select(0, indices)
    run_start = torch.cat(
        [
            torch.ones_like(sorted_code[:1], dtype=torch.bool),
            sorted_code[1:] != sorted_code[:-1],
        ],
        dim=0,
    )
    run_start_indices = torch.nonzero(run_start, as_tuple=False).flatten()
    input_count = shape_as_tensor(indices).to(indices.device)[:1]
    indptr = torch.cat([run_start_indices, input_count], dim=0)

    cluster_sorted = torch.cumsum(run_start.to(dtype=indices.dtype), dim=0) - 1
    cluster = torch.zeros_like(cluster_sorted)
    cluster.scatter_(0, indices, cluster_sorted)

    head_indices = indices.index_select(0, indptr[:-1])
    next_grid_coord = grid_coord.index_select(0, head_indices) >> depth
    next_serialized_code = pooled_code.index_select(1, head_indices)
    next_serialized_order = torch.stack([argsort(code) for code in next_serialized_code], dim=0)
    next_serialized_inverse = torch.zeros_like(next_serialized_order).scatter_(
        dim=1,
        index=next_serialized_order,
        src=torch.arange(
            0,
            next_serialized_code.shape[1],
            device=next_serialized_order.device,
        ).repeat(next_serialized_code.shape[0], 1),
    )

    return (
        SerializedPoolingMeta(
            indices=indices,
            indptr=indptr,
            cluster=cluster,
            head_indices=head_indices,
            grid_coord=next_grid_coord,
            patch_order=build_patch_order(next_serialized_order, patch_size),
            serialized_inverse=next_serialized_inverse,
        ),
        next_serialized_code,
        next_serialized_order,
    )


class PointSequential(PointModule):
    """Compose modules that operate on point, sparse, or dense tensors.

    The container dispatches each child according to whether it expects a
    :class:`Point`, a sparse-convolution tensor, or a dense tensor.
    """

    def __init__(self, *modules: nn.Module) -> None:
        """Initialize the sequential point-module container.

        Args:
            *modules: Modules appended to the sequential container.
        """
        super().__init__()
        for index, module in enumerate(modules):
            self.add_module(str(index), module)

    def add(self, module: nn.Module, name: str | None = None) -> None:
        """Append a module to the sequence.

        Args:
            module: Module to append.
            name: Optional module name used inside the container.
        """
        self.add_module(name or str(len(self._modules)), module)

    def forward(self, input_data: Point | spconv.SparseConvTensor | torch.Tensor) -> Any:
        """Apply the contained modules to point, sparse, or dense inputs.

        Args:
            input_data: Point container, sparse tensor, or dense tensor.

        Returns:
            Output produced by the sequential module stack.
        """
        for module in self._modules.values():
            if isinstance(module, PointModule):
                input_data = module(input_data)
            elif is_sparse_conv_module(module):
                # spconv needs the features and the weights in one dtype, autocast leaves them
                # apart in eval.
                weight_dtype = module.weight.dtype
                if isinstance(input_data, Point):
                    sparse_feat = input_data.sparse_conv_feat
                    if sparse_feat.features.dtype != weight_dtype:
                        sparse_feat = sparse_feat.replace_feature(
                            sparse_feat.features.to(weight_dtype)
                        )
                    input_data.sparse_conv_feat = module(sparse_feat)
                    input_data.feat = input_data.sparse_conv_feat.features
                else:
                    if input_data.features.dtype != weight_dtype:
                        input_data = input_data.replace_feature(
                            input_data.features.to(weight_dtype)
                        )
                    input_data = module(input_data)
            else:
                if isinstance(input_data, Point):
                    input_data.feat = module(input_data.feat)
                    if "sparse_conv_feat" in input_data:
                        input_data.sparse_conv_feat = input_data.sparse_conv_feat.replace_feature(
                            input_data.feat
                        )
                elif isinstance(input_data, spconv.SparseConvTensor):
                    if input_data.indices.shape[0] != 0:
                        input_data = input_data.replace_feature(module(input_data.features))
                else:
                    input_data = module(input_data)
        return input_data


class DropPath(nn.Module):
    """Apply stochastic depth to residual branches during training.

    This layer randomly drops the residual path for whole samples while keeping
    the expected activation magnitude unchanged.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        """Initialize the stochastic depth layer.

        Args:
            drop_prob: Probability of dropping the residual branch.
        """
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth during training.

        Args:
            x: Input tensor.

        Returns:
            Tensor after stochastic-depth masking.
        """
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor.div_(keep_prob)


class RelativePositionEncoding(nn.Module):
    """Encode relative point offsets into attention biases.

    The table is indexed by clipped relative coordinates and summed across
    spatial axes to produce per-head attention bias values.
    """

    def __init__(self, patch_size: int, num_heads: int) -> None:
        """Initialize the relative position encoding table.

        Args:
            patch_size: Window size used by serialized attention.
            num_heads: Number of attention heads.
        """
        super().__init__()
        self.patch_size = patch_size
        self.pos_bnd = int((4 * patch_size) ** (1 / 3) * 2)
        self.rpe_num = 2 * self.pos_bnd + 1
        self.table = nn.Parameter(torch.zeros(3 * self.rpe_num, num_heads))
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self, coord: torch.Tensor) -> torch.Tensor:
        """Encode relative coordinates into attention biases.

        Args:
            coord: Relative coordinate tensor.

        Returns:
            Relative attention bias tensor.
        """
        index = coord.clamp(-self.pos_bnd, self.pos_bnd) + self.pos_bnd
        index = index + torch.arange(3, device=coord.device) * self.rpe_num
        output = self.table.index_select(0, index.reshape(-1))
        output = output.view(index.shape + (-1,)).sum(3)
        return output.permute(0, 3, 1, 2)


def rope_span(head_dim: int) -> int:
    """Return how many leading head dimensions an axis-split 3D RoPE can rotate.

    The span splits into three equal per-axis chunks, and each chunk pairs
    dimension ``i`` with ``i + chunk // 2`` as the two components one shared
    ``(cos, sin)`` rotates together, so it must be a multiple of six.

    Args:
        head_dim: Per-head channel count.

    Returns:
        Length of the rotated prefix; the remaining ``head_dim % 6``
        dimensions are left unrotated.
    """
    return (head_dim // 6) * 6


class Point3DRoPE(nn.Module):
    """Apply axis-split 3D rotary position embedding to attention queries/keys.

    Any trailing ``head_dim % 6`` dimensions are passed through unrotated. That
    keeps tensor-core-friendly head dimensions usable.

    The rotation is emitted as one gather plus two elementwise ops over the full
    head dimension, with the unrotated tail carrying ``cos=1``/``sin=0``. That
    avoids ``Split``/``Concat`` in the exported graph and makes the cost
    independent of how much of the head is rotated.
    """

    def __init__(self, head_dim: int, base: float) -> None:
        """Initialize the axis-split rotary embedding.

        Args:
            head_dim: Per-head channel count. Must be at least six.
            base: Geometric base of the frequency ladder, shared by all three
                axes. LitePT's CUDA operator exposes this as ``rope_freq``.
                This is a hyperparameter and needs tuning.

        Raises:
            ValueError: Raised when ``head_dim`` is too small to rotate.
        """
        super().__init__()
        rotated = rope_span(head_dim)
        if rotated == 0:
            raise ValueError(f"head_dim must be at least 6 for axis-split 3D RoPE, got {head_dim}.")
        self.head_dim = int(head_dim)
        self.rotated = rotated
        self.chunk = rotated // 3
        self.base = float(base)

        half = self.chunk // 2
        self.register_buffer("inv_freq", self.inverse_frequencies(), persistent=False)

        # Constant rotate-half permutation and signs over the full head dim.
        # The unrotated tail maps to itself; its zero sine cancels the term.
        permutation = torch.arange(self.head_dim)
        sign = torch.zeros(self.head_dim)
        for axis in range(3):
            start = axis * self.chunk
            permutation[start : start + half] = torch.arange(start + half, start + self.chunk)
            permutation[start + half : start + self.chunk] = torch.arange(start, start + half)
            sign[start : start + half] = -1.0
            sign[start + half : start + self.chunk] = 1.0
        self.register_buffer("permutation", permutation, persistent=False)
        self.register_buffer("sign", sign, persistent=False)
        # Per head channel: the coordinate axis and the frequency column it reads in the
        # lookup tables; the unrotated tail reads the extra zero-frequency column.
        frequency_count = self.inv_freq.numel()
        self.lookup_width = frequency_count + 1
        lookup_axis = torch.zeros(self.head_dim, dtype=torch.long)
        lookup_column = torch.full((self.head_dim,), frequency_count, dtype=torch.long)
        for axis in range(3):
            start = axis * self.chunk
            lookup_axis[start : start + self.chunk] = axis
            lookup_column[start : start + self.chunk] = torch.arange(self.chunk) % frequency_count
        self.register_buffer("lookup_axis", lookup_axis, persistent=False)
        self.register_buffer("lookup_column", lookup_column, persistent=False)
        self.register_buffer("cos_table", None, persistent=False)
        self.register_buffer("sin_table", None, persistent=False)

    def inverse_frequencies(self) -> Float[torch.Tensor, " frequencies"]:
        """Return the float32 frequency ladder of one axis."""
        return 1.0 / (self.base ** (torch.arange(0, self.chunk, 2).float() / self.chunk))

    def bound_to_grid(self, extent: int) -> None:
        """Look the cosines and sines up per coordinate instead of computing them.

        Args:
            extent: Exclusive upper bound of every grid coordinate passed afterwards.
        """
        # Float32 from the base, whatever dtype the module was cast to: half precision holds
        # neither the positions nor the frequencies.
        inv_freq = self.inverse_frequencies().to(self.inv_freq.device)
        position = torch.arange(extent, dtype=torch.float32, device=inv_freq.device)
        frequency = torch.cat([inv_freq, inv_freq.new_zeros(1)])
        angle = position.unsqueeze(1) * frequency.unsqueeze(0)
        self.cos_table = angle.cos().flatten()
        self.sin_table = angle.sin().flatten()

    def tables(self, grid_coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build full-width cosine/sine tables for one set of voxel positions.

        After ``bound_to_grid`` the values are looked up instead of computed.

        Args:
            grid_coord: Integer voxel coordinates of shape ``(N, 3)``.

        Returns:
            Cosine and sine tensors of shape ``(N, 1, head_dim)``, broadcastable
            over the head axis.
        """
        if self.cos_table is not None:
            index = grid_coord.long()[:, self.lookup_axis] * self.lookup_width + self.lookup_column
            return self.cos_table[index].unsqueeze(1), self.sin_table[index].unsqueeze(1)
        position = grid_coord.to(self.inv_freq.dtype)
        angles = [
            (position[:, axis : axis + 1] * self.inv_freq.unsqueeze(0)).repeat(1, 2)
            for axis in range(3)
        ]
        angle = torch.cat(angles, dim=-1)
        if self.rotated < self.head_dim:
            tail = angle.new_zeros((angle.shape[0], self.head_dim - self.rotated))
            angle = torch.cat([angle, tail], dim=-1)
        return angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, grid_coord: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate queries and keys by their voxel positions.

        Args:
            query: Query tensor of shape ``(N, num_heads, head_dim)``.
            key: Key tensor of shape ``(N, num_heads, head_dim)``.
            grid_coord: Integer voxel coordinates of shape ``(N, 3)``.

        Returns:
            Rotated ``(query, key)`` with the input shapes and dtype.
        """
        cos, sin = self.tables(grid_coord)
        cos = cos.to(query.dtype)
        sin = (sin * self.sign).to(query.dtype)
        rotated_query = query * cos + query.index_select(-1, self.permutation) * sin
        rotated_key = key * cos + key.index_select(-1, self.permutation) * sin
        return rotated_query, rotated_key


class SerializedAttention(PointModule):
    """Apply windowed self-attention over serialized point tokens.

    PTv3 groups points according to a serialization order and then performs
    local self-attention inside fixed-size windows over that ordering.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        order_index: int,
        enable_rpe: bool,
        enable_flash: bool,
        upcast_attention: bool,
        upcast_softmax: bool,
        rope_base: float | None = None,
    ) -> None:
        """Initialize serialized attention.

        Args:
            channels: Input and output feature dimension.
            num_heads: Number of attention heads.
            patch_size: Maximum serialized window size.
            qkv_bias: Whether to use learnable bias in the QKV projection.
            qk_scale: Optional manual scale for query-key attention.
            attn_drop: Dropout applied to attention weights.
            proj_drop: Dropout applied after the output projection.
            order_index: Serialization order index consumed by this block.
            enable_rpe: Whether to use relative positional encoding.
            enable_flash: Whether to use flash attention.
            upcast_attention: Whether to upcast Q/K before attention.
            upcast_softmax: Whether to upcast logits before softmax.
            rope_base: Frequency base for axis-split 3D rotary embedding over
                voxel coordinates. ``None`` disables RoPE, which is the PTv3
                default and leaves the attention path unchanged.
        """
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        if enable_flash and enable_rpe:
            raise ValueError(
                "Flash attention does not support relative positional encoding in PTv3."
            )
        if enable_flash and upcast_attention:
            raise ValueError("Flash attention requires upcast_attention=false in PTv3.")
        if enable_flash and upcast_softmax:
            raise ValueError("Flash attention requires upcast_softmax=false in PTv3.")

        self.channels = channels
        self.num_heads = num_heads
        self.enable_flash = enable_flash
        self.patch_size_max = patch_size
        self.patch_size = patch_size if enable_flash else 0
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.order_index = order_index
        self.upcast_attention = upcast_attention
        self.upcast_softmax = upcast_softmax
        self.enable_rpe = enable_rpe
        self.export_mode = False
        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop_p = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.softmax = nn.Softmax(dim=-1)
        self.rpe = RelativePositionEncoding(patch_size, num_heads) if enable_rpe else None
        self.rope = Point3DRoPE(channels // num_heads, rope_base) if rope_base is not None else None
        self.flash_attn = None

    @torch.no_grad()
    def _get_padding_and_inverse(
        self, point: Point
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute padded token indices and inverse mapping for windowed attention.

        Every sample is padded on its own, so no window crosses a sample boundary.

        Args:
            point: Serialized point container.

        Returns:
            Tuple containing padded ordering indices, inverse indices, and
            optional cumulative sequence lengths for flash attention.
        """
        device = point.offset.device
        patch_size = self.patch_size
        pads, unpads, seqlens = [], [], []
        start = padded_start = 0
        for end in point.offset.tolist():
            order = torch.arange(start, end, device=device)
            # A sample below one window keeps its own shorter window instead of being padded.
            padded = (
                build_patch_order(order[None], patch_size)[0] if end - start > patch_size else order
            )
            pads.append(padded)
            unpads.append(torch.arange(padded_start, padded_start + end - start, device=device))
            seqlens.append(
                torch.arange(
                    padded_start, padded_start + padded.numel(), step=patch_size, device=device
                )
            )
            start, padded_start = end, padded_start + padded.numel()
        pad, unpad = torch.cat(pads), torch.cat(unpads)
        if not self.enable_flash:
            return pad, unpad, None
        seqlens.append(torch.tensor([padded_start], device=device))
        return pad, unpad, torch.cat(seqlens).to(torch.int32)

    @torch.no_grad()
    def disable_flash(self) -> None:
        """Disable flash attention for export-oriented execution paths."""
        self.enable_flash = False
        self.patch_size = 0
        self.flash_attn = None

    def forward(self, point: Point) -> Point:
        """Apply serialized self-attention to point features.

        Args:
            point: Point container with serialized ordering metadata.

        Returns:
            Point container with updated features.
        """
        head_count = self.num_heads
        if not self.enable_flash:
            # Export keeps the window static so no shape depends on the voxel count;
            # samples smaller than one window are handled by the cyclic fill in
            # `build_patch_order` rather than by shrinking the window.
            self.patch_size = (
                self.patch_size_max
                if self.export_mode
                else int(offset_to_bincount(point.offset).min().item())
            )
        patch_size = self.patch_size
        channel_count = self.channels
        if self.export_mode:
            # `patch_order` is precomputed outside the graph (`build_patch_order`). With a
            # single export sample `unpad` is the identity, so the inverse is used as is.
            cu_seqlens = None
            order = point.patch_order[self.order_index]
            inverse = point.serialized_inverse[self.order_index]
        else:
            pad, unpad, cu_seqlens = self._get_padding_and_inverse(point)
            order = point.serialized_order[self.order_index][pad]
            inverse = unpad[point.serialized_inverse[self.order_index]]
        # Gathering before the projection lets TensorRT feed attention straight from it. With
        # RoPE a rotation kernel stays in between, and gathering first only splits the
        # preceding LayerNorm into two kernels.
        if self.rope is None:
            qkv = self.qkv(point.feat[order])
        else:
            qkv = self.qkv(point.feat)[order]
        head_dim = channel_count // head_count

        # With RoPE the projection has to be split before attention so queries
        # and keys can be rotated by their voxel positions; without it the
        # packed layout is handed to each branch untouched, as PTv3 expects.
        roped: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if self.rope is not None:
            query, key, value = qkv.reshape(-1, 3, head_count, head_dim).unbind(dim=1)
            query, key = self.rope(query, key, point.grid_coord[order])
            roped = (query, key, value)

        if not self.enable_flash:
            if roped is None:
                qkv = qkv.reshape(-1, patch_size, 3, head_count, head_dim)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
            else:
                q, k, v = (
                    tensor.reshape(-1, patch_size, head_count, head_dim).permute(0, 2, 1, 3)
                    for tensor in roped
                )
            if self.upcast_attention:
                q = q.float()
                k = k.float()
            attention = (q * self.scale) @ k.transpose(-2, -1)
            if self.rpe is not None:
                grid_coord = point.grid_coord[order].reshape(-1, patch_size, 3)
                rel_pos = grid_coord.unsqueeze(2) - grid_coord.unsqueeze(1)
                attention = attention + self.rpe(rel_pos)
            if self.upcast_softmax:
                attention = attention.float()
            attention = self.softmax(attention)
            attention = self.attn_drop(attention).to(qkv.dtype)
            feat = (attention @ v).transpose(1, 2).reshape(-1, channel_count)
        else:
            if cu_seqlens is None:
                raise ValueError("Flash attention needs the cumulative sequence lengths")
            if self.flash_attn is None:
                self.flash_attn = load_flash_attn_module()
            packed = (
                qkv.reshape(-1, 3, head_count, head_dim)
                if roped is None
                else torch.stack(roped, dim=1)
            )
            # flash attention takes fp16 or bf16; keep the autocast dtype, and use bf16 outside
            # autocast: without a gradient scaler fp16 returns the q/k gradients as zeros.
            flash_dtype = (
                packed.dtype if packed.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            )
            feat = self.flash_attn.flash_attn_varlen_qkvpacked_func(
                packed.to(flash_dtype),
                cu_seqlens,
                max_seqlen=patch_size,
                dropout_p=self.attn_drop_p if self.training else 0.0,
                softmax_scale=self.scale,
                deterministic=True,
            ).reshape(-1, channel_count)
            feat = feat.to(qkv.dtype)
        feat = feat[inverse]
        point.feat = self.proj_drop(self.proj(feat))
        return point


class MLP(nn.Module):
    """Apply the feed-forward sublayer used inside each PTv3 block.

    The module expands the channel dimension, applies GELU activation, and
    projects features back to the original dimension with dropout.
    """

    def __init__(self, channels: int, mlp_ratio: float, drop: float) -> None:
        """Initialize the feed-forward network.

        Args:
            channels: Input and output feature dimension.
            mlp_ratio: Hidden-layer expansion ratio.
            drop: Dropout applied between linear layers.
        """
        super().__init__()
        hidden_channels = int(channels * mlp_ratio)
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_channels, channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward network.

        Args:
            x: Input tensor.

        Returns:
            Tensor after the MLP stack.
        """
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Cpe(PointSequential):
    """Encode point positions conditioned on their sparse neighbourhood.

    PTv3's conditional positional encoding applies a 3x3x3 submanifold convolution,
    a linear projection, and layer normalization to the block input.
    """

    def __init__(self, channels: int, indice_key: str) -> None:
        """Initialize the positional encoding.

        Args:
            channels: Input and output feature dimension.
            indice_key: Sparse convolution indice key for the submanifold convolution.
        """
        super().__init__(
            SubMConv3d(channels, channels, kernel_size=3, bias=True, indice_key=indice_key),
            nn.Linear(channels, channels),
            nn.LayerNorm(channels),
        )

    @torch.no_grad()
    def fold_linear(self) -> None:
        """Fold the linear layer into the convolution before it.

        The submanifold convolution is linear in its weights, so ``Linear(W1, b1)(conv_W(x) + b0)``
        equals ``conv_{W1 W}(x) + W1 b0 + b1``, with ``W1`` applied along the output channels of
        the KRSC weight ``[C_out, kd, kh, kw, C_in]``. The encoding then runs as the convolution
        followed by its layer norm. Meant for an export copy, the parameters change in place.
        """
        conv, linear, _ = self.children()
        conv_weight = conv.weight.double()
        linear_weight = linear.weight.double()
        folded_conv_weight = (
            linear_weight @ conv_weight.reshape(conv_weight.shape[0], -1)
        ).reshape(conv_weight.shape)
        folded_conv_bias = linear.bias.double() + linear_weight @ conv.bias.double()
        conv.weight.copy_(folded_conv_weight.to(conv.weight.dtype))
        conv.bias.copy_(folded_conv_bias.to(conv.bias.dtype))
        self.add_module("1", nn.Identity())


class Block(PointModule):
    """Compose positional encoding, attention, and MLP for one PTv3 block.

    Each block first injects sparse-convolutional positional information and
    then applies serialized attention and an MLP with residual connections.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        mlp_ratio: float,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        pre_norm: bool,
        order_index: int,
        cpe_indice_key: str,
        enable_rpe: bool,
        enable_flash: bool,
        upcast_attention: bool,
        upcast_softmax: bool,
        enable_conv: bool = True,
        enable_attn: bool = True,
        rope_base: float | None = None,
        activation_checkpointing: bool = False,
    ) -> None:
        """Initialize one PTv3 attention block.

        Args:
            channels: Input and output feature dimension.
            num_heads: Number of attention heads.
            patch_size: Maximum serialized window size.
            mlp_ratio: Hidden-layer expansion ratio for the MLP.
            qkv_bias: Whether to use learnable bias in the QKV projection.
            qk_scale: Optional manual scale for query-key attention.
            attn_drop: Dropout applied to attention weights.
            proj_drop: Dropout applied after output projections.
            drop_path: Stochastic-depth probability.
            pre_norm: Whether to apply pre-normalization.
            order_index: Serialization order index consumed by this block.
            cpe_indice_key: Sparse convolution indice key for positional encoding.
            enable_rpe: Whether to use relative positional encoding.
            enable_flash: Whether to use flash attention.
            upcast_attention: Whether to upcast Q/K before attention.
            upcast_softmax: Whether to upcast logits before softmax.
            enable_conv: Whether the block carries the submanifold-convolution
                positional encoding. When disabled the block normalizes its
                input instead, which is how LitePT's attention-only stages
                behave.
            enable_attn: Whether the block carries attention and its MLP. When
                disabled the block is convolution-only, as in LitePT's early
                stages.
            rope_base: Frequency base for axis-split 3D rotary embedding, or
                ``None`` to disable it.
            activation_checkpointing: Recompute the attention and MLP activations of the
                block in the backward pass instead of keeping them, trading roughly a third
                more compute for most of the block's activation memory. Training only. Worth
                it only when training does not fit in GPU memory otherwise, see
                ``docs/models/ptv3.md``.

        Raises:
            ValueError: Raised when the block would carry no operation at all.
        """
        super().__init__()
        if not enable_conv and not enable_attn:
            raise ValueError("A block must enable at least one of convolution or attention.")
        self.pre_norm = pre_norm
        self.activation_checkpointing = bool(activation_checkpointing)
        self.enable_conv = bool(enable_conv)
        self.enable_attn = bool(enable_attn)

        if self.enable_conv:
            self.cpe = Cpe(channels, cpe_indice_key)
            self.norm0 = None
        else:
            # No convolution to inject position, so the block normalizes on
            # entry and relies on RoPE plus serialization locality instead.
            self.cpe = None
            self.norm0 = PointSequential(nn.LayerNorm(channels))

        if self.enable_attn:
            self.norm1 = PointSequential(nn.LayerNorm(channels))
            self.attn = SerializedAttention(
                channels=channels,
                num_heads=num_heads,
                patch_size=patch_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                order_index=order_index,
                enable_rpe=enable_rpe,
                enable_flash=enable_flash,
                upcast_attention=upcast_attention,
                upcast_softmax=upcast_softmax,
                rope_base=rope_base,
            )
            self.norm2 = PointSequential(nn.LayerNorm(channels))
            self.mlp = PointSequential(MLP(channels, mlp_ratio, proj_drop))
        else:
            self.norm1 = None
            self.attn = None
            self.norm2 = None
            self.mlp = None
        self.drop_path = PointSequential(DropPath(drop_path) if drop_path > 0 else nn.Identity())

    def forward(self, point: Point) -> Point:
        """Apply convolutional positional encoding, attention, and MLP.

        Args:
            point: Point container processed by the block.

        Returns:
            Point container with updated features.
        """
        if self.enable_conv:
            shortcut = point.feat
            point = self.cpe(point)
            point.feat = shortcut + point.feat
        else:
            point = self.norm0(point)

        if self.enable_attn:
            if checkpointing_active(self, self.activation_checkpointing):
                # Only the features are differentiable inputs. The window metadata comes from a
                # copy of the point taken now, so the recomputation in the backward pass reads
                # it as the forward did, and the checkpoint restores the dropout RNG state.
                point.feat = checkpoint_function(
                    partial(self._attention_and_mlp, Point(point)), self, point.feat
                )
            else:
                point.feat = self._attention_and_mlp(point, point.feat)
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

    def _attention_and_mlp(
        self, point: Point, feat: Float[torch.Tensor, "num_points channels"]
    ) -> Float[torch.Tensor, "num_points channels"]:
        """Run the attention and MLP sublayers on ``feat`` and return the new features.

        Works on a shallow copy of ``point``: under activation checkpointing this function
        runs again during the backward pass, and the copy keeps that recomputation from
        rewriting the features of the caller's container. The tensors are shared, not copied.

        Args:
            point: Point container carrying the serialization and window metadata.
            feat: Input features of the sublayers.

        Returns:
            Features after both residual sublayers.
        """
        point = Point(point)
        point.feat = feat
        point = self._attention_sublayer(point)
        point = self._mlp_sublayer(point)
        return point.feat

    def _attention_sublayer(self, point: Point) -> Point:
        """Apply the residual serialized attention sublayer.

        Args:
            point: Point container carrying the serialization and window metadata.

        Returns:
            Point container with the attention residual added to its features.
        """
        shortcut = point.feat
        if self.pre_norm:
            point = self.norm1(point)
        point = self.drop_path(self.attn(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm1(point)
        return point

    def _mlp_sublayer(self, point: Point) -> Point:
        """Apply the residual MLP sublayer.

        Args:
            point: Point container processed by the sublayer.

        Returns:
            Point container with the MLP residual added to its features.
        """
        shortcut = point.feat
        if self.pre_norm:
            point = self.norm2(point)
        point = self.drop_path(self.mlp(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm2(point)
        return point


class FullPrecisionLinear(nn.Linear):
    """``nn.Linear`` that always computes in fp32 under CUDA autocast.

    Used for the projections that feed a BatchNorm. Batch normalisation makes the
    network invariant to the scale of the layer in front of it, so nothing keeps
    that layer's output small. Under bf16 the output mean drifts far from zero
    relative to its spread, the 8-bit mantissa quantizes the per-point variation
    away and the gradients explode. Run in fp32 to avoid this. Outside autocast
    this is a plain linear layer.
    """

    def forward(
        self, input: Float[torch.Tensor, "num_points in_channels"]
    ) -> Float[torch.Tensor, "num_points out_channels"]:
        """Apply the projection, in fp32 when CUDA autocast is enabled.

        Args:
            input: Input features, in whatever precision autocast produced.

        Returns:
            fp32 projection of ``input`` under autocast, otherwise the plain projection.
        """
        if input.is_cuda and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                return super().forward(input.float())
        return super().forward(input)


class SerializedPooling(PointModule):
    """Pool serialized point groups into a coarser hierarchy level.

    The pooling stage aggregates features and coordinates per serialized group
    and records the inverse mapping required by the decoder.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        shuffle_orders: bool,
        export_stage_index: int | None = None,
    ) -> None:
        """Initialize serialized pooling.

        Args:
            in_channels: Input feature dimension.
            out_channels: Output feature dimension.
            stride: Hierarchical stride factor.
            shuffle_orders: Whether to shuffle serialization orders after pooling.
            export_stage_index: Pooling metadata index consumed in export mode.
        """
        super().__init__()
        self.stride = stride
        self.pooling_depth = _pooling_depth(stride)
        self.shuffle_orders = shuffle_orders
        self.export_mode = False
        self.export_stage_index = export_stage_index
        self.proj = FullPrecisionLinear(in_channels, out_channels)
        self.norm = PointSequential(nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01))
        self.act = PointSequential(nn.GELU())

    def forward(self, point: Point) -> Point:
        """Pool serialized point features into a coarser hierarchy level.

        Args:
            point: Point container at the current hierarchy level.

        Returns:
            Coarser point container with pooled features.
        """
        pooling_depth = self.pooling_depth
        if not self.export_mode and pooling_depth > int(point.serialized_depth.item()):
            pooling_depth = 0

        if self.export_mode:
            if self.shuffle_orders:
                raise ValueError("export_mode requires shuffle_orders=False.")
            if self.export_stage_index is None:
                raise ValueError("export_mode requires an export_stage_index.")
            if "serialized_pooling" not in point:
                raise ValueError("export_mode requires serialized_pooling metadata.")
            if self.export_stage_index >= len(point.serialized_pooling):
                raise ValueError("serialized_pooling metadata does not cover this stage.")
            metadata = point.serialized_pooling[self.export_stage_index]
            indices = metadata.indices
            idx_ptr = metadata.indptr
            cluster = metadata.cluster
        else:
            code = point.serialized_code >> (pooling_depth * 3)
            pooled_code0, cluster, counts = torch.unique(
                code[0], sorted=True, return_inverse=True, return_counts=True
            )
            indices = torch.argsort(cluster)
            del pooled_code0
            idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        if self.export_mode:
            head_indices = metadata.head_indices
            pooled_inverse = metadata.serialized_inverse
            grid_coord = metadata.grid_coord
        else:
            head_indices = indices[idx_ptr[:-1]]
            pooled_code = code[:, head_indices]
            pooled_order = torch.argsort(pooled_code, dim=1)
            n_pooled = shape_as_tensor(pooled_code)[1]
            pooled_inverse = torch.zeros_like(pooled_order).scatter_(
                1,
                pooled_order,
                torch.arange(n_pooled, device=pooled_order.device, dtype=pooled_order.dtype)
                .unsqueeze(0)
                .expand_as(pooled_order),
            )
            grid_coord = point.grid_coord[head_indices] >> pooling_depth
            if self.shuffle_orders:
                permutation = torch.randperm(pooled_code.shape[0], device=pooled_code.device)
                pooled_code = pooled_code[permutation]
                pooled_order = pooled_order[permutation]
                pooled_inverse = pooled_inverse[permutation]

        scatter_feat = segment_csr(self.proj(point.feat[indices]), idx_ptr, "max")
        if self.export_mode:
            scatter_coord = grid_coord.to(dtype=point.coord.dtype)
        else:
            scatter_coord = segment_csr(point.coord[indices], idx_ptr, "mean")
        pooled = Point(
            feat=scatter_feat,
            coord=scatter_coord,
            grid_coord=grid_coord,
            serialized_inverse=pooled_inverse,
            serialized_depth=point.serialized_depth - pooling_depth,
            batch=point.batch[head_indices],
            # Rounded up, not floored: a size that is not a multiple of the stride would
            # otherwise leave the last occupied slice outside the declared shape and let
            # spconv's hash keys alias (see pooled_sparse_shape).
            sparse_shape=pooled_sparse_shape(point.sparse_shape, pooling_depth),
            pooling_inverse=cluster,
            pooling_parent=point,
            offset=(
                point.batch.new_tensor([head_indices.numel()], dtype=torch.long)
                if point.batch[head_indices].numel() == 0
                or point.batch[head_indices][-1].item() == 0
                else torch.cumsum(point.batch[head_indices].bincount(), dim=0).long()
            ),
        )
        if self.export_mode:
            pooled["serialized_pooling"] = point.serialized_pooling
            pooled["patch_order"] = metadata.patch_order
        else:
            pooled["serialized_code"] = pooled_code
            pooled["serialized_order"] = pooled_order
        pooled = self.norm(pooled)
        pooled = self.act(pooled)
        pooled.sparsify()
        return pooled


class SerializedUnpooling(PointModule):
    """Restore one hierarchy level and fuse skip features in the decoder.

    The decoder projects coarse features, projects skip features from the
    parent level, and merges them through the saved pooling inverse.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """Initialize serialized unpooling.

        Args:
            in_channels: Decoder feature dimension.
            skip_channels: Skip-connection feature dimension.
            out_channels: Output feature dimension after fusion.
        """
        super().__init__()
        self.proj = PointSequential(
            FullPrecisionLinear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
            nn.GELU(),
        )
        self.proj_skip = PointSequential(
            FullPrecisionLinear(skip_channels, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01),
            nn.GELU(),
        )

    def forward(self, point: Point) -> Point:
        """Unpool one hierarchy level and fuse skip features.

        Args:
            point: Point container at the coarse hierarchy level.

        Returns:
            Point container fused with skip features.
        """
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        point = self.proj(point)
        parent = self.proj_skip(parent)
        parent.feat = parent.feat + point.feat[inverse]
        return parent


class Embedding(PointModule):
    """Embed raw point features with the PTv3 sparse-convolution stem.

    This stem converts input features into the first encoder channel width
    before the hierarchical PTv3 stages are applied.
    """

    def __init__(
        self,
        in_channels: int,
        embed_channels: int,
        kernel_size: int = 0,
        stem_type: str = "linear",
    ) -> None:
        """Initialize the embedding stem.

        Args:
            in_channels: Input feature dimension.
            embed_channels: Output embedding dimension.
            kernel_size: Submanifold-conv stem kernel size (ignored for the
                linear stem). The default of 5 preserves the original 5x5x5 stem;
                3 rides spconv's implicit-GEMM path like the network's other convs.
            stem_type: Stem variant. ``"conv"`` (default) uses a submanifold conv;
                ``"linear"`` uses a Utonia-style (PT-v3m3) per-point ``nn.Linear``.
        """
        super().__init__()
        if stem_type == "linear":
            # Utonia-style stem: drop the submanifold conv for a per-point Linear.
            stem = nn.Linear(in_channels, embed_channels)
        elif stem_type == "conv":
            stem = SubMConv3d(
                in_channels, embed_channels, kernel_size=kernel_size, bias=False, indice_key="stem"
            )
        else:
            raise ValueError(f"Unknown stem_type: {stem_type!r} (expected 'conv' or 'linear')")
        self.stem = PointSequential(
            stem,
            nn.BatchNorm1d(embed_channels, eps=1e-3, momentum=0.01),
            nn.GELU(),
        )

    def forward(self, point: Point) -> Point:
        """Embed raw point features with a sparse convolution stem.

        Args:
            point: Point container with raw per-point features.

        Returns:
            Point container with embedded features.
        """
        return self.stem(point)


def set_block_serialization_order(stages: PointSequential, order_count: int) -> None:
    """Reassign block order indices after a serialization-order change.

    Args:
        stages: Stage container whose :class:`Block` children are updated.
        order_count: Number of serialization orders available.
    """
    for stage in stages._modules.values():
        block_index = 0
        for module in stage._modules.values():
            # Convolution-only blocks read no serialization order, so they must
            # not consume an index either - otherwise the attention blocks that
            # follow them in the same stage would be shifted off their order.
            if isinstance(module, Block) and module.attn is not None:
                module.attn.order_index = block_index % order_count
                block_index += 1


def bound_rope_to_grid(module: nn.Module, extent: int) -> None:
    """Bound every rotary embedding inside a module to one grid.

    Args:
        module: Module whose rotary embeddings all see the same grid.
        extent: Exclusive upper bound of every grid coordinate passed afterwards.
    """
    for child in module.modules():
        if isinstance(child, Point3DRoPE):
            child.bound_to_grid(extent)


def prepare_point_module_for_export(module: nn.Module) -> None:
    """Switch a PTv3 point-module hierarchy into export mode in place.

    Args:
        module: Module hierarchy whose attention, pooling, sparse-conv, and
            positional-encoding children are reconfigured for ONNX export.
    """
    replace_submconv3d_for_export(module)
    pooling_stage_index = 0
    for child in module.modules():
        if isinstance(child, SerializedAttention):
            child.disable_flash()
            child.export_mode = True
        if isinstance(child, SerializedPooling):
            child.export_mode = True
            child.export_stage_index = pooling_stage_index
            pooling_stage_index += 1
        if hasattr(child, "shuffle_orders"):
            child.shuffle_orders = False
        if isinstance(child, Cpe):
            child.fold_linear()


def deepcopy_without_flash(module: nn.Module) -> nn.Module:
    """Deep-copy a module while detaching loaded flash-attention handles.

    Args:
        module: Module to copy.

    Returns:
        Evaluation-mode deep copy of the module.
    """
    loaded_flash_modules: list[tuple[SerializedAttention, Any]] = []
    for child in module.modules():
        if isinstance(child, SerializedAttention) and child.flash_attn is not None:
            loaded_flash_modules.append((child, child.flash_attn))
            child.flash_attn = None
    try:
        return deepcopy(module).eval()
    finally:
        for child, flash_attn in loaded_flash_modules:
            child.flash_attn = flash_attn


class PointTransformerV3Encoder(PointModule):
    """Implement the hierarchical PTv3 encoder.

    The encoder serializes points and applies hierarchical attention blocks
    with sparse pooling. It returns the deepest :class:`Point`, whose
    ``pooling_parent``/``pooling_inverse`` chain carries every finer stage,
    so decoders and BEV necks can consume any hierarchy level.
    """

    def __init__(
        self,
        in_channels: int,
        order: Sequence[str],
        stride: Sequence[int],
        enc_depths: Sequence[int],
        enc_channels: Sequence[int],
        enc_num_head: Sequence[int],
        enc_patch_size: Sequence[int],
        mlp_ratio: float,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        pre_norm: bool,
        shuffle_orders: bool,
        enable_rpe: bool,
        enable_flash: bool,
        upcast_attention: bool,
        upcast_softmax: bool,
        stem_kernel_size: int = 0,
        stem_type: str = "linear",
        enc_conv: Sequence[bool] | bool = True,
        enc_attn: Sequence[bool] | bool = True,
        enc_rope_base: Sequence[float | None] | float | None = None,
        activation_checkpointing: bool = False,
    ) -> None:
        """Initialize the PTv3 encoder.

        Args:
            in_channels: Input feature dimension, the width of the voxel feature
                encoder feeding the embedding stem.
            order: Serialization orders used by the encoder.
            stride: Pooling strides between encoder stages.
            enc_depths: Number of blocks per encoder stage.
            enc_channels: Encoder channel widths per stage.
            enc_num_head: Attention head counts per encoder stage.
            enc_patch_size: Attention patch sizes per encoder stage.
            mlp_ratio: Hidden-layer expansion ratio for each block MLP.
            qkv_bias: Whether to use learnable bias in QKV projections.
            qk_scale: Optional manual attention scale.
            attn_drop: Dropout applied to attention weights.
            proj_drop: Dropout applied after output projections.
            drop_path: Stochastic-depth probability.
            pre_norm: Whether to apply pre-normalization.
            shuffle_orders: Whether to shuffle serialization orders.
            enable_rpe: Whether to use relative positional encoding.
            enable_flash: Whether to use flash attention.
            upcast_attention: Whether to upcast Q/K before attention.
            upcast_softmax: Whether to upcast logits before softmax.
            stem_kernel_size: Embedding-stem submanifold-conv kernel size.
            stem_type: Embedding-stem variant, ``"conv"`` (default) or
                ``"linear"``. See :class:`Embedding`.
            enc_conv: Per-stage flag for the submanifold-convolution positional
                encoding, or one flag for every stage.
            enc_attn: Per-stage flag for attention and its MLP, or one flag for
                every stage.
            enc_rope_base: Rotary-embedding frequency base, either one value for
                every stage or one per stage. ``None`` disables RoPE.
            activation_checkpointing: Recompute the attention and MLP activations of every
                block in the backward pass, see :class:`Block`.
        """
        super().__init__()
        self.in_channels = in_channels
        self.order = list(order)
        self.stride = list(stride)
        self.shuffle_orders = shuffle_orders
        self.enc_channels = list(enc_channels)
        self.enc_patch_sizes = list(enc_patch_size)
        stage_count = len(enc_depths)
        self.enc_conv = expand_stage_flags(enc_conv, stage_count, True, "enc_conv")
        self.enc_attn = expand_stage_flags(enc_attn, stage_count, True, "enc_attn")
        self.enc_rope_base = expand_stage_flags(enc_rope_base, stage_count, None, "enc_rope_base")
        self.embedding = Embedding(
            in_channels, enc_channels[0], kernel_size=stem_kernel_size, stem_type=stem_type
        )

        enc_drop_path = [value.item() for value in torch.linspace(0, drop_path, sum(enc_depths))]
        self.enc = PointSequential()
        for stage_index in range(stage_count):
            encoder = PointSequential()
            if stage_index > 0:
                encoder.add(
                    SerializedPooling(
                        enc_channels[stage_index - 1],
                        enc_channels[stage_index],
                        stride[stage_index - 1],
                        shuffle_orders,
                    ),
                    name="down",
                )
            for block_index in range(enc_depths[stage_index]):
                encoder.add(
                    Block(
                        channels=enc_channels[stage_index],
                        num_heads=enc_num_head[stage_index],
                        patch_size=enc_patch_size[stage_index],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path[sum(enc_depths[:stage_index]) + block_index],
                        pre_norm=pre_norm,
                        order_index=block_index % len(self.order),
                        cpe_indice_key=f"stage{stage_index}",
                        enable_rpe=enable_rpe,
                        enable_flash=enable_flash,
                        upcast_attention=upcast_attention,
                        upcast_softmax=upcast_softmax,
                        enable_conv=self.enc_conv[stage_index],
                        enable_attn=self.enc_attn[stage_index],
                        rope_base=self.enc_rope_base[stage_index],
                        activation_checkpointing=activation_checkpointing,
                    ),
                    name=f"block{block_index}",
                )
            self.enc.add(encoder, name=f"enc{stage_index}")

    def forward(self, data_dict: dict[str, torch.Tensor]) -> Point:
        """Serialize inputs, run the encoder, and return the deepest point stage.

        Args:
            data_dict: Input tensors required by the PTv3 encoder.

        Returns:
            Deepest point container with the full pooling chain attached.
        """
        point = Point(data_dict)
        depth = data_dict.get("serialization_depth", None)
        point.serialization(self.order, self.shuffle_orders, depth=depth)
        point.sparsify()
        point = self.embedding(point)
        return self.enc(point)

    def set_serialization_order(self, order: Sequence[str]) -> None:
        """Update serialization order and reassign block order indices.

        Args:
            order: Serialization orders used by the encoder.
        """
        self.order = list(order)
        set_block_serialization_order(self.enc, len(self.order))

    def bound_rope_to_sparse_shape(self, sparse_shape: Int64[torch.Tensor, " 3"]) -> None:
        """Bound the rotary embedding of every stage to that stage's grid.

        Args:
            sparse_shape: Grid shape of the input stage; every input grid coordinate
                is smaller along its axis.
        """
        depth = 0
        for stage_index, stage in enumerate(self.enc.children()):
            if stage_index > 0:
                depth += _pooling_depth(self.stride[stage_index - 1])
            bound_rope_to_grid(stage, int(pooled_sparse_shape(sparse_shape, depth).max()))

    def prepare_for_export(self, order: Sequence[str]) -> PointTransformerV3Encoder:
        """Return an isolated encoder copy configured for ONNX export.

        Args:
            order: Serialization orders used by the export graph.

        Returns:
            Export-ready PTv3 encoder copy.
        """
        export_encoder = deepcopy_without_flash(self)
        export_encoder.set_serialization_order(order)
        export_encoder.shuffle_orders = False
        prepare_point_module_for_export(export_encoder)
        return export_encoder

    def export_forward(self, data_dict: dict[str, torch.Tensor]) -> Point:
        """Run the encoder with precomputed serialization metadata for export.

        Args:
            data_dict: Input tensors and precomputed serialization metadata.

        Returns:
            Deepest point container with the full pooling chain attached.
        """
        point = Point(data_dict)
        point["serialized_depth"] = data_dict["serialized_depth"]
        point["patch_order"] = data_dict["patch_order"]
        point["serialized_inverse"] = data_dict["serialized_inverse"]
        if "serialized_pooling" in data_dict:
            point["serialized_pooling"] = data_dict["serialized_pooling"]
        point["sparse_shape"] = data_dict["sparse_shape"]
        point.sparsify()
        point = self.embedding(point)
        return self.enc(point)


class LitePTEncoder(PointTransformerV3Encoder):
    """Configure the PTv3 encoder as LitePT: convolution early, attention late.

    LitePT is a PTv3-compatible model that reduces latency by turning off early
    attention and late convolution blocks. It is fully compatible with PTv3's
    export contract, task models and heads.

    Defaults follow the published LitePT parametrization, whose channel widths
    are 18 per head at every stage so the rotary embedding rotates the whole
    head - see :class:`Point3DRoPE`.
    """

    def __init__(
        self,
        in_channels: int,
        order: Sequence[str] = ("z", "z-trans", "hilbert", "hilbert-trans"),
        stride: Sequence[int] = (2, 2, 2, 2),
        enc_depths: Sequence[int] = (2, 2, 2, 6, 2),
        enc_channels: Sequence[int] = (36, 72, 144, 252, 504),
        enc_num_head: Sequence[int] = (2, 4, 8, 14, 28),
        enc_patch_size: Sequence[int] = (1024, 1024, 1024, 1024, 1024),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.3,
        pre_norm: bool = True,
        shuffle_orders: bool = True,
        enable_rpe: bool = False,
        enable_flash: bool = True,
        upcast_attention: bool = False,
        upcast_softmax: bool = False,
        stem_kernel_size: int = 0,
        stem_type: str = "linear",
        enc_conv: Sequence[bool] = (True, True, True, False, False),
        enc_attn: Sequence[bool] = (False, False, False, True, True),
        enc_rope_base: Sequence[float | None] | float | None = 100.0,
        activation_checkpointing: bool = False,
    ) -> None:
        """Initialize the LitePT encoder.

        Args:
            in_channels: Input feature dimension, the width of the voxel feature
                encoder feeding the embedding stem.
            order: Serialization orders used by the encoder.
            stride: Pooling strides between encoder stages.
            enc_depths: Number of blocks per encoder stage.
            enc_channels: Encoder channel widths per stage.
            enc_num_head: Attention head counts per encoder stage.
            enc_patch_size: Attention patch sizes per encoder stage.
            mlp_ratio: Hidden-layer expansion ratio for each block MLP.
            qkv_bias: Whether to use learnable bias in QKV projections.
            qk_scale: Optional manual attention scale.
            attn_drop: Dropout applied to attention weights.
            proj_drop: Dropout applied after output projections.
            drop_path: Stochastic-depth probability.
            pre_norm: Whether to apply pre-normalization.
            shuffle_orders: Whether to shuffle serialization orders.
            enable_rpe: Whether to use relative positional encoding. LitePT
                uses rotary embedding instead and leaves this off.
            enable_flash: Whether to use flash attention.
            upcast_attention: Whether to upcast Q/K before attention.
            upcast_softmax: Whether to upcast logits before softmax.
            stem_kernel_size: Embedding-stem submanifold-conv kernel size.
            stem_type: Embedding-stem variant. LitePT's reference uses a
                kernel-5 submanifold stem; the linear stem is kept here because
                it exports cleanly at no measured accuracy cost.
            enc_conv: Per-stage convolution flags.
            enc_attn: Per-stage attention flags.
            enc_rope_base: Rotary-embedding frequency base per stage.
            activation_checkpointing: See :class:`PointTransformerV3Encoder`.
        """
        super().__init__(
            in_channels=in_channels,
            order=order,
            stride=stride,
            enc_depths=enc_depths,
            enc_channels=enc_channels,
            enc_num_head=enc_num_head,
            enc_patch_size=enc_patch_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            pre_norm=pre_norm,
            shuffle_orders=shuffle_orders,
            enable_rpe=enable_rpe,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
            stem_kernel_size=stem_kernel_size,
            stem_type=stem_type,
            enc_conv=enc_conv,
            enc_attn=enc_attn,
            enc_rope_base=enc_rope_base,
            activation_checkpointing=activation_checkpointing,
        )


def collect_encoder_stage_points(deepest: Point) -> list[Point]:
    """Return encoder stage outputs from finest to deepest.

    Args:
        deepest: Deepest encoder point whose ``pooling_parent`` chain links
            every finer stage output.

    Returns:
        Stage points ordered ``[stage_0, ..., stage_deepest]``.
    """
    stages = [deepest]
    while "pooling_parent" in stages[-1]:
        stages.append(stages[-1]["pooling_parent"])
    stages.reverse()
    return stages
