# Copyright 2023 OpenMMLab.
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

"""Sparse 3D voxel middle encoder.

SECOND/VoxelNet-style sparse 3D convolution backbone that consumes per-voxel features
and produces a dense BEV feature map. Built on the framework's export-aware spconv wrappers.

The sparse grid order is ``(Y, X, Z)`` (= the``SparseEncoder`` "(H, W, D)") so the final
``conv_out`` (stride on the last axis) collapses Z. The shared voxelization emits coordinates as
``[batch, z, y, x]``, so coordinates are reordered to ``[batch, y, x, z]`` here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import logging

from jaxtyping import Float32, Int32
import torch
import torch.nn as nn
from spconv.pytorch import SparseConvTensor, SparseSequential, SubMConv3d, SparseConv3d
from spconv.pytorch.conv import SparseConvolution
from spconv.pytorch.core import ImplicitGemmIndiceData
from spconv.pytorch.modules import SparseModule

from autoware_ml.models.detection3d.encoders.bev_middle_encoder import BEVMiddleEncoder
from autoware_ml.ops.spconv.rulebook import DownsampleLayer, downsample_layers
from autoware_ml.ops.spconv.sparse_conv import ExportableSparseConv3d, ExportableSubMConv3d
from autoware_ml.utils.bn_fusion import fuse_model_bn

logger = logging.getLogger(__name__)


def _copy_sparse_convolution_weights(
    source: SparseConvolution,
    target: SparseConvolution,
) -> None:
    """Copy trained sparse convolution weights into an export wrapper."""
    target.weight.data.copy_(source.weight.data)
    if source.bias is not None:
        if target.bias is None:
            raise ValueError("Cannot copy sparse convolution bias into a bias-free target.")
        target.bias.data.copy_(source.bias.data)


def _convert_sparse_convolution(module: nn.Module, do_sort: bool) -> nn.Module:
    """Convert one native spconv layer into the export-aware equivalent.

    Args:
        module: A module of the export copy.
        do_sort: Whether the wrapper's pair-mask generation argsorts its result.

    Returns:
        The export wrapper of a native sparse convolution, any other module unchanged.
    """
    if isinstance(module, SubMConv3d):
        converted = ExportableSubMConv3d(
            module.in_channels,
            module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            indice_key=module.indice_key,
            algo=module.algo,
            fp32_accum=module.fp32_accum,
            large_kernel_fast_algo=getattr(module, "large_kernel_fast_algo", False),
        )
        _copy_sparse_convolution_weights(module, converted)
        converted.export_do_sort = do_sort
        return converted.to(device=module.weight.device, dtype=module.weight.dtype)

    if isinstance(module, SparseConv3d):
        if module.inverse or module.transposed:
            raise NotImplementedError(
                "SparseEncoder export supports only forward sparse convolutions."
            )
        converted = ExportableSparseConv3d(
            module.in_channels,
            module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            indice_key=module.indice_key,
            algo=module.algo,
            fp32_accum=module.fp32_accum,
            record_voxel_count=module.record_voxel_count,
            large_kernel_fast_algo=getattr(module, "large_kernel_fast_algo", False),
        )
        _copy_sparse_convolution_weights(module, converted)
        converted.export_do_sort = do_sort
        return converted.to(device=module.weight.device, dtype=module.weight.dtype)

    return module


def fold_sparse_encoder_bn(encoder: nn.Module) -> int:
    """Fold every (sparse convolution, BatchNorm1d) pair of an export copy in place.

    Args:
        encoder: The export copy, before its convolutions are replaced by the wrappers, which
            are then built with the bias the fold introduces.

    Returns:
        Number of folded pairs.

    Raises:
        RuntimeError: If a BatchNorm1d is left: a norm the module structure does not pair
            with a convolution (see ``bn_fusion_pairs``).
    """
    fused = len(fuse_model_bn(encoder))
    remaining = [
        name for name, module in encoder.named_modules() if isinstance(module, nn.BatchNorm1d)
    ]
    if remaining:
        raise RuntimeError(
            f"{len(remaining)} BatchNorm1d layer(s) survived the export fold "
            f"({fused} pair(s) folded): {remaining[:5]}. The deployed sparse graph must "
            "carry no BatchNormalization node; a convolution and its norm must be adjacent "
            "children of an in-order container or declared in bn_fusion_pairs."
        )
    logger.info("Folded %d sparse Conv-BN pair(s) into the export copy.", fused)
    return fused


def _replace_sparse_convolutions(module: nn.Module, do_sort: bool) -> None:
    """Replace native sparse convolution children in-place on an export copy.

    Args:
        module: The export copy, or one of its submodules.
        do_sort: Whether the wrappers' pair-mask generation argsorts its result.
    """
    for name, child in list(module.named_children()):
        converted = _convert_sparse_convolution(child, do_sort)
        if converted is not child:
            module.add_module(name, converted)
        else:
            _replace_sparse_convolutions(child, do_sort)


def _norm(channels: int, eps: float, momentum: float) -> nn.BatchNorm1d:
    """Build the BatchNorm applied to sparse voxel features."""
    return nn.BatchNorm1d(channels, eps=eps, momentum=momentum)


class SparseBasicBlock(SparseModule):
    """Residual submanifold-convolution block (ResNet basic block, sparse).

    Inherits ``spconv``'s ``SparseModule`` so ``SparseSequential`` passes the
    full ``SparseConvTensor`` (not just its ``.features``).
    """

    #: Lets ``utils/bn_fusion.py`` fold each BatchNorm into the convolution before it.
    bn_fusion_pairs = (("conv1", "bn1"), ("conv2", "bn2"))

    def __init__(self, channels: int, indice_key: str, eps: float, momentum: float) -> None:
        super().__init__()
        self.conv1 = SubMConv3d(
            channels, channels, kernel_size=3, padding=1, bias=False, indice_key=indice_key
        )
        self.bn1 = _norm(channels, eps, momentum)
        self.conv2 = SubMConv3d(
            channels, channels, kernel_size=3, padding=1, bias=False, indice_key=indice_key
        )
        self.bn2 = _norm(channels, eps, momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        """Apply the residual sparse convolution block.

        Args:
            x: Input sparse convolution tensor.

        Returns:
            Output sparse tensor with the residual update applied.
        """
        identity = x.features
        out = self.conv1(x)
        out = out.replace_feature(self.relu(self.bn1(out.features)))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(self.relu(out.features + identity))
        return out


class SparseEncoder(BEVMiddleEncoder):
    """Sparse 3D voxel encoder producing a dense BEV feature map.

    Args:
        in_channels: Voxel feature channels (the voxel encoder's output dim).
        sparse_shape: Sparse grid shape in ``(Y, X, Z)`` order.
        base_channels: Channels after the input submanifold conv.
        encoder_channels: Per-stage channel tuples. The last entry of each
            non-final stage triggers a stride-2 downsample to that channel count.
        encoder_paddings: Per-stage paddings. The downsample conv of stage ``i``
            uses ``encoder_paddings[i][-1]`` (scalar or ``(Y, X, Z)`` tuple).
        output_channels: Channels of the final ``conv_out`` (before Z flatten).
        dense_output_shapes: Dense output shape ``(Y, X, Z)`` after ``conv_out``.
        norm_eps: BatchNorm epsilon.
        norm_momentum: BatchNorm momentum.
        export_do_sort: Whether the exported pair-mask generation argsorts its result.
            Sorting only changes memory locality, so this is a per-target latency choice.
            Export copy only; training uses spconv's default.
        export_precompute_rulebooks: Whether the deployed graph takes the rulebooks of the
            down-sampling layers as inputs (``rulebook/<indice_key>/<slot>``) instead of
            generating them, which keeps their data-dependent shapes out of the graph. The
            runtime then has to supply them, and
            ``deploy.tensorrt.modules.<graph>.input_shapes`` needs an entry for each.
    """

    def __init__(
        self,
        in_channels: int,
        sparse_shape: Sequence[int],
        base_channels: int = 16,
        encoder_channels: Sequence[Sequence[int]] = (
            (16, 16, 32),
            (32, 32, 64),
            (64, 64, 128),
            (128, 128),
        ),
        encoder_paddings: Sequence[Sequence] = ((0, 0, 1), (0, 0, 1), (0, 0, (1, 1, 0)), (0, 0)),
        output_channels: int = 128,
        dense_output_shapes: Sequence[int] = (180, 180, 2),
        norm_eps: float = 1e-3,
        norm_momentum: float = 0.01,
        export_do_sort: bool = True,
        export_precompute_rulebooks: bool = False,
    ) -> None:
        super().__init__()
        self.sparse_shape = list(sparse_shape)
        self.export_do_sort = export_do_sort
        self.export_precompute_rulebooks = export_precompute_rulebooks
        self.output_channels = output_channels
        self.dense_output_shapes = list(dense_output_shapes)
        num_stages = len(encoder_channels)

        self.conv_input = SparseSequential(
            SubMConv3d(
                in_channels, base_channels, kernel_size=3, padding=1, bias=False, indice_key="subm1"
            ),
            _norm(base_channels, norm_eps, norm_momentum),
            nn.ReLU(inplace=True),
        )

        self.encoder_layers = SparseSequential()
        current_channels = base_channels
        for stage_index, stage_channels in enumerate(encoder_channels):
            is_last_stage = stage_index == num_stages - 1
            blocks: list[nn.Module] = []
            for block_index, out_channels in enumerate(stage_channels):
                is_last_block = block_index == len(stage_channels) - 1
                if is_last_block and not is_last_stage:
                    # Stride-2 downsample to the next stage's channel count.
                    blocks.append(
                        SparseConv3d(
                            current_channels,
                            out_channels,
                            kernel_size=3,
                            stride=2,
                            padding=encoder_paddings[stage_index][block_index],
                            bias=False,
                            indice_key=f"spconv{stage_index + 1}",
                        )
                    )
                    blocks.append(
                        nn.BatchNorm1d(out_channels, eps=norm_eps, momentum=norm_momentum),
                    )
                    blocks.append(nn.ReLU(inplace=True))
                    current_channels = out_channels
                else:
                    blocks.append(
                        SparseBasicBlock(
                            out_channels,
                            indice_key=f"subm{stage_index + 1}",
                            eps=norm_eps,
                            momentum=norm_momentum,
                        )
                    )
                    current_channels = out_channels
            self.encoder_layers.add_module(
                f"encoder_layer{stage_index + 1}", SparseSequential(*blocks)
            )

        self.conv_out = SparseSequential(
            SparseConv3d(
                current_channels,
                output_channels,
                kernel_size=(1, 1, 3),
                stride=(1, 1, 2),
                padding=0,
                bias=False,
                indice_key="spconv_down2",
            ),
            _norm(output_channels, norm_eps, norm_momentum),
            nn.ReLU(inplace=True),
        )
        # Fixed by the layers above, and read on every frame when the rulebooks are precomputed.
        self._downsample_layers = self.describe_downsample_layers()

    #: Voxel columns ``[batch, z, y, x]`` -> ``[batch, y, x, z]``, the ``sparse_shape`` order.
    CONV_COORDS_PERMUTATION: tuple[int, ...] = (0, 2, 3, 1)

    @property
    def bev_output_shape(self) -> tuple[int, int]:
        """Return the expected ``(height, width)`` of the dense BEV output."""
        return self.dense_output_shapes[0], self.dense_output_shapes[1]

    @property
    def coors_permutation(self) -> tuple[int, ...]:
        """For each spatial column of the convolutions, its column in batch-less ``[z, y, x]``."""
        return tuple(column - 1 for column in self.CONV_COORDS_PERMUTATION[1:])

    def conv_coords(
        self, coords: Int32[torch.Tensor, "num_voxels 4"]
    ) -> Int32[torch.Tensor, "num_voxels 4"]:
        """Reorder voxel coordinates into the column order of the convolutions.

        Args:
            coords: Voxel coordinates in ``[batch_idx, z, y, x]`` order.

        Returns:
            The coordinates in ``[batch_idx, y, x, z]`` order, as int32.
        """
        return coords[:, list(self.CONV_COORDS_PERMUTATION)].contiguous().int()

    def downsample_layers(self) -> tuple[DownsampleLayer, ...]:
        """Return the down-sampling layers, described once at construction.

        Returns:
            The down-sampling layers in forward order, with their input shapes.
        """
        return self._downsample_layers

    def describe_downsample_layers(self) -> tuple[DownsampleLayer, ...]:
        """Describe the down-sampling layers from the layers as they are now.

        Returns:
            The down-sampling layers in forward order, which is the registration order
            ``modules()`` yields for this encoder.
        """
        layers = [module for module in self.modules() if isinstance(module, SparseConvolution)]
        return downsample_layers(layers, self.sparse_shape)

    def check_export_geometry(self, export: SparseEncoder) -> None:
        """Check that an export copy's layers describe the rulebooks of this encoder.

        The deployed function precomputes the rulebooks from this encoder's geometry, sorting
        and coordinate order, while the exported graph runs the layers of the export copy.

        Args:
            export: The export copy of this encoder.

        Raises:
            RuntimeError: When the layers, the sorting or the coordinate order of the export
                copy differ from this encoder's.
        """
        differences = {
            name: (expected, actual)
            for name, expected, actual in (
                (
                    "downsample_layers",
                    self.downsample_layers(),
                    export.describe_downsample_layers(),
                ),
                ("export_do_sort", self.export_do_sort, export.export_do_sort),
                ("coors_permutation", self.coors_permutation, export.coors_permutation),
            )
            if expected != actual
        }
        if differences:
            raise RuntimeError(
                "The export copy of the sparse encoder describes other rulebook geometry than "
                f"the encoder the rulebooks are precomputed with: {differences}."
            )

    def forward(
        self,
        voxel_features: Float32[torch.Tensor, "num_voxels num_voxel_channels"],
        coords: Int32[torch.Tensor, "num_voxels 4"],
        batch_size: int,
        precomputed_rulebooks: Mapping[str, ImplicitGemmIndiceData] | None = None,
    ) -> Float32[torch.Tensor, "batch_size channels height width"]:
        """Encode voxel features into a dense BEV map.

        Args:
            voxel_features: Per-voxel features, where num_voxel_channels can be 4
            (without intensity) or 5 (both intensity and time_lag).
            coords: Voxel coordinates of shape in `[batch_idx, z, y, x]`. coords must be in this
                order to align with autoware.
            batch_size: Number of samples in the batch.
            precomputed_rulebooks: Rulebooks of the down-sampling layers by indice key,
                generated outside the graph (:mod:`autoware_ml.ops.spconv.rulebook`). Those
                layers reuse them instead of generating their own.

        Returns:
            Dense BEV feature map of shape
            ``(batch_size, output_channels * Z, Y, X)``.
        """
        coords = self.conv_coords(coords)
        sp_tensor = SparseConvTensor(voxel_features, coords, self.sparse_shape, batch_size)
        if precomputed_rulebooks is not None:
            sp_tensor.indice_dict.update(precomputed_rulebooks)
        x = self.conv_input(sp_tensor)
        x = self.encoder_layers(x)
        out = self.conv_out(x)
        return self._to_dense(out, batch_size)

    def _to_dense(self, sparse_tensor: SparseConvTensor, batch_size: int) -> torch.Tensor:
        """Scatter the sparse output into a dense ``(B, C*Z, Y, X)`` tensor."""
        height, width, depth = self.dense_output_shapes  # (Y, X, Z)
        features = sparse_tensor.features
        channels = features.shape[1]
        indices = sparse_tensor.indices.to(features.device).long()
        b, h, w, d = indices.unbind(1)
        linear_idx = ((b * height + h) * width + w) * depth + d
        dense = features.new_zeros((batch_size * height * width * depth, channels))
        dense.scatter_(0, linear_idx.unsqueeze(1).expand(-1, channels), features)
        dense = dense.view(batch_size, height, width, depth, channels)
        # (B, Y, X, Z, C) -> (B, C, Z, Y, X) -> (B, C*Z, Y, X)
        dense = dense.permute(0, 4, 3, 1, 2).contiguous()
        return dense.view(batch_size, channels * depth, height, width)

    def prepare_for_export(self, fold_batch_norm: bool = False) -> SparseEncoder:
        """Return an export-ready copy with sparse convolution wrappers.

        Args:
            fold_batch_norm: Fold each BatchNorm into the sparse convolution before it, for a
                graph whose convolutions become plugin nodes.

        Returns:
            Deep copy of the encoder with native spconv layers replaced by the
            deployment-aware wrappers from :mod:`autoware_ml.ops.spconv`.

        Raises:
            RuntimeError: If ``fold_batch_norm`` leaves a BatchNorm1d in the copy.
        """
        encoder = deepcopy(self)
        if fold_batch_norm:
            fold_sparse_encoder_bn(encoder)
        _replace_sparse_convolutions(encoder, self.export_do_sort)
        # eval() last: the freshly constructed export wrappers start in train
        # mode and are inference-only.
        return encoder.eval()
