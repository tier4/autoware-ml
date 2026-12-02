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

"""Abstract base class and shared export modules for PTv3-based task models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Float32, Int32, Int64
from spconv.core import ConvAlgo
from spconv.pytorch.core import ImplicitGemmIndiceData
from torch.onnx.operators import shape_as_tensor

from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.deployment.graphs import (
    DeploymentGraph,
    ExportModule,
    GraphExecutor,
    GraphTensor,
)
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.models.segmentation3d.encoders.ptv3 import (
    Block,
    PointTransformerV3Encoder,
    SerializedPooling,
    SerializedPoolingMeta,
    _pooling_depth,
    build_patch_order,
    build_serialized_pooling_meta,
    collect_encoder_stage_points,
)
from autoware_ml.models.segmentation3d.encoders.voxel import VoxelFeatureEncoder
from autoware_ml.utils.point_cloud.batching import batch_to_offset
from autoware_ml.utils.point_cloud.structures import (
    Point,
    bit_length_tensor,
    pooled_sparse_shape,
    serialize_point_cloud_batch,
)

_BLOCK_STAGE_META_FIELDS = ("patch_order", "serialized_inverse", "grid_coord")

SERIALIZED_POOLING_FIELDS = tuple(field.name for field in fields(SerializedPoolingMeta))
# The encoder-only encoder graph never consumes `cluster` (it only drives the
# heads' unpooling), so the split encoder export excludes it.
ENCODER_EXPORT_POOLING_FIELDS = tuple(
    name for name in SERIALIZED_POOLING_FIELDS if name != "cluster"
)
SERIALIZED_POOLING_INPUT_SIZED_FIELDS = frozenset({"indices", "cluster"})
SERIALIZED_POOLING_OUTPUT_PLUS_ONE_FIELDS = frozenset({"indptr"})
SERIALIZED_POOLING_ORDER_FIELDS = frozenset({"serialized_inverse"})
SERIALIZED_POOLING_PADDED_FIELDS = frozenset({"patch_order"})
# Voxel-level export inputs shared by every PTv3 graph, ahead of the pooling metadata.
ENCODER_EXPORT_INPUT_NAMES = (
    "voxels",
    "num_points_per_voxel",
    "grid_coord",
    "patch_order",
    "serialized_inverse",
)
ENCODER_GRAPH = "ptv3_encoder"
SEG3D_HEAD_GRAPH = "ptv3_seg3d_head"
DET3D_HEAD_GRAPH = "ptv3_det3d_head"
#: Per-voxel argmax labels and softmax scores.
SEG3D_HEAD_OUTPUT_NAMES = ("pred_labels", "pred_probs")
#: Index pairs of a 3x3x3 submanifold convolution: the pair table, the neighbour mask of every
#: voxel and the order that sorts the masks. Their layout belongs to the sparse-conv backend.
SUBM_PAIR_FIELDS = ("subm_pairs", "subm_pair_mask", "subm_mask_argsort")


def validate_serialization_geometry(
    encoder: nn.Module, grid_size: float, point_cloud_range: Sequence[float]
) -> None:
    """Raise if the configured geometry cannot cover the encoder's pooling hierarchy."""
    pooling_depth = sum(
        m.pooling_depth for m in encoder.modules() if isinstance(m, SerializedPooling)
    )
    extent = max(point_cloud_range[i + 3] - point_cloud_range[i] for i in range(3))
    if int(bit_length_tensor(extent / grid_size).item()) < pooling_depth:
        raise ValueError(
            f"point_cloud_range {tuple(point_cloud_range)} with grid_size {grid_size} cannot "
            f"cover the encoder's cumulative pooling depth {pooling_depth}."
        )


def split_block_parameters(
    module: nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split trainable parameters into non-block and attention-block groups.

    Args:
        module: Module hierarchy whose parameters are grouped structurally.

    Returns:
        ``(default_params, block_params)`` where block parameters belong to
        :class:`Block` submodules and default parameters are all the rest.
    """
    block_parameter_ids = {
        id(parameter)
        for child in module.modules()
        if isinstance(child, Block)
        for parameter in child.parameters()
        if parameter.requires_grad
    }
    default_params: list[torch.nn.Parameter] = []
    block_params: list[torch.nn.Parameter] = []
    for parameter in module.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in block_parameter_ids:
            block_params.append(parameter)
        else:
            default_params.append(parameter)
    return default_params, block_params


class PTv3BaseModel(ModuleBaseModel):
    """Abstract base class for all PTv3 task models.

    Provides shared encoder management, export geometry computation, and
    export helpers. Detection and segmentation subclasses inherit from this
    class (potentially with additional base classes via MRO).
    """

    EXPORT_ORDER = ("z", "z-trans")

    def __init__(
        self,
        encoder: PointTransformerV3Encoder,
        voxel_encoder: VoxelFeatureEncoder,
        grid_size: float | None,
        point_cloud_range: Sequence[float] | None,
        log_dict_configs: LogDictConfigs,
        freeze_encoder: bool = False,
        export_subm_pairs: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the PTv3 base model.

        Args:
            encoder: PTv3 encoder module.
            voxel_encoder: Voxel feature encoder feeding the embedding stem.
            grid_size: Voxel grid size used to derive sparse shape and
                serialization depth for export.
            point_cloud_range: Six-element sequence ``[x_min, y_min, z_min,
                x_max, y_max, z_max]`` used to derive sparse shape for export.
            log_dict_configs: Logging configuration for training and validation.
            freeze_encoder: When ``True``, the encoder is permanently kept
                in eval mode with its parameters frozen.
            export_subm_pairs: When ``True``, the encoder graph outputs the 3x3x3
                submanifold index pairs the segmentation head graph convolves with,
                so the head does not build them again.
            **kwargs: Keyword arguments forwarded to :class:`ModuleBaseModel` (and
                further up the MRO chain).
        """
        super().__init__(log_dict_configs=log_dict_configs, **kwargs)
        if encoder.in_channels != voxel_encoder.out_channels:
            raise ValueError(
                f"The encoder reads {encoder.in_channels} point features but the voxel encoder "
                f"describes a voxel with {voxel_encoder.out_channels}."
            )
        self.encoder = encoder
        self.voxel_encoder = voxel_encoder
        self.grid_size = grid_size
        self.point_cloud_range = (
            tuple(float(v) for v in point_cloud_range) if point_cloud_range is not None else None
        )
        if self.grid_size is not None and self.point_cloud_range is not None:
            validate_serialization_geometry(encoder, self.grid_size, self.point_cloud_range)
        self.export_subm_pairs = bool(export_subm_pairs)
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True) -> PTv3BaseModel:
        """Keep the frozen encoder in eval mode during training.

        Args:
            mode: When ``True``, set the model to training mode; otherwise to
                evaluation mode.

        Returns:
            This model instance.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Record encoder-freeze provenance in saved checkpoints.

        Args:
            checkpoint: Mutable checkpoint dictionary to annotate.
        """
        checkpoint["autoware_ml_checkpoint_recipe"] = {
            "type": "ptv3",
            "freeze_encoder": self.freeze_encoder,
        }

    def encode_batch(self, batch_inputs: ModelBatchInputs) -> Point:
        """Run the voxel encoder and the PTv3 encoder on the voxels of the batch.

        Args:
            batch_inputs: Model inputs holding the point cloud and its voxels.

        Returns:
            Deepest encoder point with the full pooling chain attached, see :meth:`encode`.

        Raises:
            ValueError: If the batch carries no point cloud or no voxels.
        """
        voxels_data, time_lag_column = self.voxel_inputs(batch_inputs)
        return self.encode(
            voxels=voxels_data.voxels,
            num_points=voxels_data.num_points,
            voxel_coords=voxels_data.batch_xyz_coords(),
            num_dropped_voxels=voxels_data.num_dropped_voxels,
            time_lag_column=time_lag_column,
        )

    @staticmethod
    def voxel_inputs(batch_inputs: ModelBatchInputs) -> tuple[VoxelsData, int]:
        """Read the voxels and the time-lag column the encoder consumes from the typed batch.

        Args:
            batch_inputs: Model inputs holding the point cloud and its voxels.

        Returns:
            The voxels of the batch and the point column holding the time lag.

        Raises:
            ValueError: If the batch carries no point cloud or no voxels.
        """
        point_batch = batch_inputs.multi_task_gt_batch.point_cloud_gt_batch
        if point_batch is None:
            raise ValueError("PTv3 needs the points of the batch.")
        if batch_inputs.voxels_data is None:
            raise ValueError("PTv3 needs the voxels of a voxelizer in the model inputs.")
        return batch_inputs.voxels_data, point_batch.timestamp_difference_dim

    def build_encoder_inputs(
        self, voxels: torch.Tensor, num_points: torch.Tensor, voxel_coords: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Turn preprocessed voxels into the PTv3 encoder input dictionary.

        Args:
            voxels: Padded voxel points ``(num_voxels, max_points, channels)``.
            num_points: Valid point count per voxel ``(num_voxels,)``.
            voxel_coords: Voxel coordinates ``(num_voxels, 4)`` laid out as
                ``(batch, x, y, z)`` with voxels grouped by batch index.

        Returns:
            Dictionary with ``coord``, ``feat``, ``grid_coord`` and ``offset``.
        """
        feat = self.voxel_encoder(voxels, num_points)
        return {
            "coord": feat[:, :3],
            "feat": feat,
            "grid_coord": voxel_coords[:, 1:],
            "offset": batch_to_offset(voxel_coords[:, 0].long()),
        }

    def encode(
        self,
        voxels: torch.Tensor,
        num_points: torch.Tensor,
        voxel_coords: torch.Tensor,
        num_dropped_voxels: torch.Tensor,
        time_lag_column: int,
    ) -> Point:
        """Run the voxel encoder and the PTv3 encoder on preprocessed voxels.

        Args:
            voxels: Padded voxel points ``(num_voxels, max_points, channels)``.
            num_points: Valid point count per voxel ``(num_voxels,)``.
            voxel_coords: Voxel coordinates ``(num_voxels, 4)`` with a leading batch column.
            num_dropped_voxels: Occupied voxels the voxelizer discarded.
            time_lag_column: Point column holding the time lag.

        Returns:
            Deepest encoder point with the full pooling chain attached.

        Raises:
            ValueError: If the points do not follow the layout the voxel encoder reads.
            RuntimeError: If the voxelizer dropped occupied voxels.
        """
        self.validate_voxel_inputs(voxels, num_dropped_voxels, time_lag_column)
        return self.encoder(self.build_encoder_inputs(voxels, num_points, voxel_coords))

    def validate_voxel_inputs(
        self,
        voxels: Float32[torch.Tensor, "num_voxels max_points channels"],
        num_dropped_voxels: Int64[torch.Tensor, ""],
        time_lag_column: int,
    ) -> None:
        """Refuse voxels the voxel encoder cannot read.

        Args:
            voxels: Padded voxel points.
            num_dropped_voxels: Occupied voxels the voxelizer discarded.
            time_lag_column: Point column holding the time lag.

        Raises:
            ValueError: If the points do not follow the layout the voxel encoder reads.
            RuntimeError: If the voxelizer dropped occupied voxels.
        """
        self.voxel_encoder.check_points(voxels, time_lag_column)
        if int(num_dropped_voxels) > 0:
            raise RuntimeError(
                f"The voxelizer dropped {int(num_dropped_voxels)} occupied voxels. Increase "
                "'max_voxels' and 'eval_max_voxels' of the data preprocessing so every voxel "
                "is kept."
            )

    def compute_export_geometry(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute sparse shape and serialization depth for export.

        Args:
            device: Device of the voxels of the example batch.

        Returns:
            ``(sparse_shape, serialization_depth)`` as long tensors on ``device``.
        """
        point_cloud_range = torch.tensor(self.point_cloud_range, dtype=torch.float32, device=device)
        axis_extents = (point_cloud_range[3:] - point_cloud_range[:3]) / self.grid_size
        serialization_depth = bit_length_tensor(torch.max(axis_extents))
        sparse_shape = torch.round(axis_extents).to(dtype=torch.long)
        return sparse_shape, serialization_depth

    def deployment_forward(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        executors: Mapping[str, GraphExecutor],
        device: torch.device,
    ) -> Mapping[str, GraphTensor]:
        """Serialize the points, run ``ptv3_encoder``, then every head graph the model declares.

        Args:
            multi_task_batch_inputs: The preprocessed single-sample batch, holding the voxels.
            executors: The executors of this run, one per declared graph, by graph name.
            device: Device the graphs run on; each executor moves its inputs there.

        Returns:
            Every head's outputs by name, in the order the heads are declared.
        """
        tensors = self.serialize_points(multi_task_batch_inputs)
        encoder = executors[ENCODER_GRAPH]
        tensors.update(encoder.run(**{name: tensors[name] for name in encoder.input_names}))
        outputs: dict[str, GraphTensor] = {}
        for name, head in executors.items():
            if name != ENCODER_GRAPH:
                outputs.update(head.run(**{key: tensors[key] for key in head.input_names}))
        return outputs

    def serialize_points(self, multi_task_batch_inputs: ModelBatchInputs) -> dict[str, GraphTensor]:
        """Serialize the voxels of a single-sample batch and precompute every pooling tensor.

        The serialization runs on the device of the batch's voxels.

        Args:
            multi_task_batch_inputs: The preprocessed single-sample batch, holding the voxels.

        Returns:
            The inputs of every PTv3 graph by name, including those of heads the model does
            not have.

        Raises:
            ValueError: If the batch carries no voxels or more than one sample, or its points do
                not follow the layout the voxel encoder reads.
            RuntimeError: If the voxelizer dropped occupied voxels.
        """
        # Checked on the batch, not on the voxels: an empty second sample leaves no voxel behind.
        if multi_task_batch_inputs.batch_size() != 1:
            raise ValueError(
                "PTv3 export supports only single-sample batches, got "
                f"{multi_task_batch_inputs.batch_size()} samples."
            )
        voxels_data, time_lag_column = self.voxel_inputs(multi_task_batch_inputs)
        voxels, num_points = voxels_data.voxels, voxels_data.num_points
        self.validate_voxel_inputs(voxels, voxels_data.num_dropped_voxels, time_lag_column)
        encoder_inputs = self.build_encoder_inputs(
            voxels, num_points, voxels_data.batch_xyz_coords()
        )
        _, serialization_depth = self.compute_export_geometry(voxels.device)
        patch_sizes = export_patch_sizes(self)
        point, _ = serialize_point_cloud_batch(
            encoder_inputs, self.EXPORT_ORDER, serialization_depth
        )
        metadata = build_serialized_pooling_metadata(
            point["grid_coord"],
            point["serialized_code"],
            point["serialized_order"],
            self.encoder.stride,
            patch_sizes,
        )
        produced: dict[str, GraphTensor] = {
            "voxels": voxels,
            "num_points_per_voxel": num_points,
            "grid_coord": encoder_inputs["grid_coord"],
            "patch_order": build_patch_order(point["serialized_order"], patch_sizes[0]),
            "serialized_inverse": point["serialized_inverse"],
        }
        for stage_index, meta in enumerate(metadata):
            for field in ENCODER_EXPORT_POOLING_FIELDS:
                produced[f"serialized_pooling_{stage_index}_{field}"] = getattr(meta, field)
            # The heads read the cluster under the name of their input.
            produced[f"pooling_cluster_{stage_index}"] = meta.cluster
        # The detection head reads the skip stage's grid coordinates.
        skip_stage = len(metadata) - 1
        produced[f"point_grid_coord_{skip_stage}"] = (
            encoder_inputs["grid_coord"] if skip_stage == 0 else metadata[skip_stage - 1].grid_coord
        )
        return produced


def build_serialized_pooling_metadata(
    grid_coord: torch.Tensor,
    serialized_code: torch.Tensor,
    serialized_order: torch.Tensor,
    strides: Sequence[int],
    patch_sizes: Sequence[int],
) -> list[SerializedPoolingMeta]:
    """Build serialized-pooling metadata for every encoder pooling stage.

    Args:
        grid_coord: Input-level voxel coordinates.
        serialized_code: Input-level codes, ``[num_orders, count]``.
        serialized_order: Input-level orders, ``[num_orders, count]``.
        strides: One pooling stride per stage.
        patch_sizes: Attention window per *level* (``len(strides) + 1`` entries, the input
            level first); pooling stage ``i`` produces level ``i + 1``.
    """
    if len(patch_sizes) != len(strides) + 1:
        raise ValueError(
            f"patch_sizes must have one entry per level ({len(strides) + 1}), "
            f"got {len(patch_sizes)}."
        )
    metadata = []
    for stride, patch_size in zip(strides, patch_sizes[1:]):
        meta, serialized_code, serialized_order = build_serialized_pooling_meta(
            grid_coord, serialized_code, serialized_order, stride, patch_size
        )
        metadata.append(meta)
        grid_coord = meta.grid_coord
    return metadata


def export_patch_sizes(model: PTv3BaseModel) -> list[int]:
    """Return the attention window of every level.

    The encoder and decoder blocks of a level share one ``patch_order``, so their windows
    must agree.

    Args:
        model: PTv3 model to export.

    Returns:
        One window per level, the input level first.

    Raises:
        ValueError: If the encoder and decoder windows disagree.
    """
    patch_sizes = list(model.encoder.enc_patch_sizes)
    head = getattr(model, "seg3d_head", None)
    if head is not None and list(head.dec_patch_sizes) != patch_sizes[: len(head.dec_patch_sizes)]:
        raise ValueError(
            f"enc_patch_size {patch_sizes} and dec_patch_size {list(head.dec_patch_sizes)} "
            "disagree; the deployed graphs share one patch_order per level."
        )
    return patch_sizes


def _serialized_pooling_dynamic_axis(input_name: str) -> dict[int, str]:
    _, _, stage_index, field = input_name.split("_", 3)
    stage_prefix = f"serialized_pooling_{stage_index}"
    if field in SERIALIZED_POOLING_INPUT_SIZED_FIELDS:
        return {0: f"{stage_prefix}_in_voxels"}
    if field in SERIALIZED_POOLING_OUTPUT_PLUS_ONE_FIELDS:
        return {0: f"{stage_prefix}_out_voxels_plus_one"}
    if field in SERIALIZED_POOLING_ORDER_FIELDS:
        return {1: f"{stage_prefix}_out_voxels"}
    if field in SERIALIZED_POOLING_PADDED_FIELDS:
        return {1: f"{stage_prefix}_padded_voxels"}
    return {0: f"{stage_prefix}_out_voxels"}


def stage_voxel_axis_name(stage_index: int) -> str:
    """Return the dynamic-axis name for the voxel count of one encoder stage."""
    if stage_index == 0:
        return "num_voxels"
    return f"serialized_pooling_{stage_index - 1}_out_voxels"


def stage_feature_names(stage_count: int) -> list[str]:
    """Return the per-stage encoder feature tensor names, finest to deepest."""
    return [f"point_feat_{stage_index}" for stage_index in range(stage_count)]


def pooling_cluster_names(stage_count: int) -> list[str]:
    """Return the per-pooling cluster tensor names consumed by the decoder."""
    return [f"pooling_cluster_{stage_index}" for stage_index in range(stage_count - 1)]


def build_stage_feature_dynamic_axes(stage_count: int) -> dict[str, dict[int, str]]:
    """Build dynamic axes for per-stage encoder feature tensors."""
    return {
        name: {0: stage_voxel_axis_name(stage_index)}
        for stage_index, name in enumerate(stage_feature_names(stage_count))
    }


def build_pooling_cluster_dynamic_axes(stage_count: int) -> dict[str, dict[int, str]]:
    """Build dynamic axes for per-pooling cluster tensors."""
    return {
        name: {0: f"serialized_pooling_{stage_index}_in_voxels"}
        for stage_index, name in enumerate(pooling_cluster_names(stage_count))
    }


def subm_pair_names(stages: Iterable[int]) -> list[str]:
    """Return the names of the submanifold index pairs of the given stages, stage by stage."""
    return [f"{field}_{stage}" for stage in stages for field in SUBM_PAIR_FIELDS]


def build_subm_pair_dynamic_axes(stages: Iterable[int]) -> dict[str, dict[int, str]]:
    """Build dynamic axes for the submanifold index pairs of the given stages.

    Both axes of the pair table are dynamic, since the backends pad it differently.
    """
    dynamic_axes: dict[str, dict[int, str]] = {}
    for stage in stages:
        pairs, mask, mask_argsort = subm_pair_names([stage])
        dynamic_axes[pairs] = {0: f"{pairs}_rows", 1: f"{pairs}_cols"}
        dynamic_axes[mask] = {0: stage_voxel_axis_name(stage)}
        dynamic_axes[mask_argsort] = {0: stage_voxel_axis_name(stage)}
    return dynamic_axes


def encoder_subm_pairs(stage_point: Point, stage_index: int) -> tuple[torch.Tensor, ...]:
    """Return the index pairs the encoder's 3x3x3 submanifold convolutions built on one stage.

    Args:
        stage_point: The encoder's output point of the stage.
        stage_index: Index of the stage.

    Returns:
        The pair table, the neighbour masks and their sort order.

    Raises:
        ValueError: If the encoder builds no 3x3x3 submanifold pairs on the stage.
    """
    data = None
    if "sparse_conv_feat" in stage_point:
        data = stage_point.sparse_conv_feat.find_indice_pair(f"stage{stage_index}")
    if data is None or not data.is_subm or list(data.ksize) != [3, 3, 3]:
        raise ValueError(f"The encoder builds no 3x3x3 submanifold pairs on stage {stage_index}.")
    return data.pair_fwd, data.pair_mask_fwd_splits, data.mask_argsort_fwd_splits


def seed_subm_pairs(
    deepest: Point,
    indice_keys: Mapping[int, str],
    pairs: Mapping[int, Sequence[torch.Tensor]],
) -> None:
    """Cache index pairs under the head's indice keys, so its convolutions reuse them.

    Args:
        deepest: Deepest point of the linked stage chain.
        indice_keys: Indice key of the 3x3x3 submanifold convolutions of each stage.
        pairs: The pair table, the neighbour masks and their sort order of each stage.
    """
    stages = collect_encoder_stage_points(deepest)
    for stage, (pair_fwd, pair_mask, mask_argsort) in pairs.items():
        sparse = stages[stage].sparse_conv_feat
        sparse.indice_dict[indice_keys[stage]] = ImplicitGemmIndiceData(
            sparse.indices,
            sparse.indices,
            pair_fwd,
            None,
            pair_mask,
            None,
            mask_argsort,
            mask_argsort_bwd_splits=None,
            masks=[None],
            is_subm=True,
            spatial_shape=sparse.spatial_shape,
            out_spatial_shape=sparse.spatial_shape,
            algo=ConvAlgo.MaskImplicitGemm,
            ksize=[3, 3, 3],
            stride=[1, 1, 1],
            padding=[1, 1, 1],
            dilation=[1, 1, 1],
            out_voxel_num=sparse.indices.shape[0],
        )


def build_point_feature_dynamic_axes(tensor_names: Sequence[str]) -> dict[str, dict[int, str]]:
    """Build dynamic axes for tensors indexed by the decoded point/voxel count."""
    return {tensor_name: {0: "num_voxels"} for tensor_name in tensor_names}


def build_ptv3_input_dynamic_axes(input_names: Sequence[str]) -> dict[str, dict[int, str]]:
    """Build dynamic axes for generated PTv3 encoder export inputs."""
    dynamic_axes: dict[str, dict[int, str]] = {}
    for input_name in input_names:
        if input_name in {"voxels", "num_points_per_voxel", "grid_coord"}:
            dynamic_axes[input_name] = {0: "num_voxels"}
        elif input_name == "patch_order":
            dynamic_axes[input_name] = {1: "padded_voxels"}
        elif input_name == "serialized_inverse":
            dynamic_axes[input_name] = {1: "num_voxels"}
        elif input_name.startswith("serialized_pooling_"):
            dynamic_axes[input_name] = _serialized_pooling_dynamic_axis(input_name)
    return dynamic_axes


def build_ptv3_encoder_dynamic_axes(
    input_names: Sequence[str], stage_count: int
) -> dict[str, dict[int, str]]:
    """Build dynamic axes for the split PTv3 encoder export graph."""
    dynamic_axes = build_ptv3_input_dynamic_axes(input_names)
    dynamic_axes.update(build_stage_feature_dynamic_axes(stage_count))
    return dynamic_axes


def make_serialized_pooling_from_flat_inputs(
    serialized_pooling_inputs: Sequence[GraphTensor], field_names: Sequence[str]
) -> list[SerializedPoolingMeta]:
    """Reconstruct per-stage metadata objects from flattened ONNX graph inputs.

    Fields absent from ``field_names`` are filled with empty placeholders;
    only fields the target graph never consumes may be omitted.

    Args:
        serialized_pooling_inputs: The metadata tensors of every pooling stage, stage by stage.
        field_names: The metadata fields each stage carries, in order.

    Returns:
        One metadata object per pooling stage.

    Raises:
        ValueError: If the tensors do not split into whole stages.
    """
    num_fields = len(field_names)
    if len(serialized_pooling_inputs) % num_fields != 0:
        raise ValueError("serialized-pooling inputs are not divisible by metadata field count.")
    metadata: list[SerializedPoolingMeta] = []
    for index in range(0, len(serialized_pooling_inputs), num_fields):
        values = dict(zip(field_names, serialized_pooling_inputs[index : index + num_fields]))
        placeholder = values[field_names[0]].new_zeros(0)
        for field in SERIALIZED_POOLING_FIELDS:
            values.setdefault(field, placeholder)
        metadata.append(SerializedPoolingMeta(**values))
    return metadata


class PTv3EncoderExportModule(ExportModule):
    """The ``ptv3_encoder`` graph: voxels and serialization in, per-stage point features out."""

    def __init__(
        self,
        encoder: PointTransformerV3Encoder,
        voxel_encoder: VoxelFeatureEncoder,
        serialization_orders: Sequence[str],
        sparse_shape: Int64[torch.Tensor, " 3"],
        serialized_depth: Int64[torch.Tensor, ""],
        subm_pair_stages: Sequence[int] = (),
    ) -> None:
        """Initialize the encoder export module.

        Args:
            encoder: The model's encoder; the graph traces its export copy.
            voxel_encoder: Voxel feature encoder feeding the embedding stem.
            serialization_orders: Space-filling curves the export serializes the voxels along.
            sparse_shape: Static sparse shape baked at export time.
            serialized_depth: Serialization depth baked at export time.
            subm_pair_stages: Stages whose 3x3x3 submanifold index pairs the graph also outputs,
                for a head to reuse.
        """
        super().__init__()
        self.encoder = encoder.prepare_for_export(serialization_orders)
        self.subm_pair_stages = tuple(subm_pair_stages)
        self.voxel_encoder = voxel_encoder
        self.register_buffer("_sparse_shape", sparse_shape.to(dtype=torch.long), persistent=False)
        self.register_buffer("_serialized_depth", serialized_depth, persistent=False)

    def forward(
        self,
        voxels: Float32[torch.Tensor, "num_voxels max_points channels"],
        num_points_per_voxel: Int32[torch.Tensor, " num_voxels"],
        grid_coord: Int32[torch.Tensor, "num_voxels 3"],
        patch_order: Int64[torch.Tensor, "num_orders padded_voxels"],
        serialized_inverse: Int64[torch.Tensor, "num_orders num_voxels"],
        *serialized_pooling_inputs: GraphTensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the encoder on serialized voxels and return the per-stage features.

        Args:
            voxels: Padded voxel points.
            num_points_per_voxel: Valid point count per voxel.
            grid_coord: Voxel coordinates.
            patch_order: The level-0 serialization orders padded to whole attention windows.
            serialized_inverse: Inverse of those orders.
            serialized_pooling_inputs: Every pooling stage's metadata without ``cluster``,
                stage by stage.

        Returns:
            The point features of every stage, finest to deepest, then the index pairs of every
            stage in ``subm_pair_stages``.
        """
        feat = self.voxel_encoder(voxels, num_points_per_voxel)
        point = self.encoder.export_forward(
            {
                "coord": feat[:, :3],
                "feat": feat,
                "grid_coord": grid_coord,
                "offset": shape_as_tensor(grid_coord)[:1].to(grid_coord.device),
                "serialized_depth": self._serialized_depth,
                "patch_order": patch_order,
                "serialized_inverse": serialized_inverse,
                "serialized_pooling": make_serialized_pooling_from_flat_inputs(
                    serialized_pooling_inputs, ENCODER_EXPORT_POOLING_FIELDS
                ),
                "sparse_shape": self._sparse_shape,
            }
        )
        stages = collect_encoder_stage_points(point)
        pairs = [
            tensor
            for stage in self.subm_pair_stages
            for tensor in encoder_subm_pairs(stages[stage], stage)
        ]
        return (*(stage.feat for stage in stages), *pairs)

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``ptv3_encoder`` graph.

        Returns:
            The graph from the voxels and their serialization to the per-stage point features.
        """
        num_pooling_stages = len(self.encoder.stride)
        stage_count = num_pooling_stages + 1
        input_names = encoder_graph_input_names(num_pooling_stages)
        dynamic_axes = build_ptv3_encoder_dynamic_axes(input_names, stage_count)
        dynamic_axes.update(build_subm_pair_dynamic_axes(self.subm_pair_stages))
        return DeploymentGraph(
            ENCODER_GRAPH,
            module=self,
            input_names=input_names,
            output_names=(
                *stage_feature_names(stage_count),
                *subm_pair_names(self.subm_pair_stages),
            ),
            onnx_dynamic_axes=dynamic_axes,
        )


def link_stage_points(
    stage_feats: Sequence[torch.Tensor],
    clusters: Sequence[torch.Tensor],
    block_stage_metadata: Mapping[int, tuple[torch.Tensor, ...]] | None = None,
) -> Point:
    """Rebuild the encoder pooling chain from per-stage tensors.

    Args:
        stage_feats: Per-stage features ordered finest to deepest.
        clusters: Per-pooling cluster tensors mapping each finer-stage voxel
            to its pooled voxel.
        block_stage_metadata: For every stage whose decoder has attention
            blocks, ``(patch_order, serialized_inverse, grid_coord,
            sparse_shape)`` used to rebuild the serialization and sparse-conv
            views the blocks read. Single-sample export is assumed for the
            derived batch offsets.

    Returns:
        Deepest point whose ``pooling_parent``/``pooling_inverse`` chain links
        every finer stage.
    """
    if len(clusters) != len(stage_feats) - 1:
        raise ValueError(
            f"Expected {len(stage_feats) - 1} cluster tensors for {len(stage_feats)} stages, "
            f"got {len(clusters)}."
        )
    points = [Point(feat=feat) for feat in stage_feats]
    for stage_index in range(1, len(points)):
        points[stage_index]["pooling_parent"] = points[stage_index - 1]
        points[stage_index]["pooling_inverse"] = clusters[stage_index - 1]
    for stage_index, metadata in (block_stage_metadata or {}).items():
        patch_order, serialized_inverse, grid_coord, sparse_shape = metadata
        point = points[stage_index]
        point["patch_order"] = patch_order
        point["serialized_inverse"] = serialized_inverse
        point["grid_coord"] = grid_coord
        point["offset"] = shape_as_tensor(grid_coord)[:1].to(grid_coord.device)
        point["batch"] = torch.zeros_like(grid_coord[:, 0]).long()
        point["sparse_shape"] = sparse_shape
        point.sparsify()
    return points[-1]


def _block_stage_indices(dec_depths: Sequence[int]) -> list[int]:
    """Return the decoder stages that contain blocks of any kind."""
    return [stage for stage, depth in enumerate(dec_depths) if depth > 0]


def seg3d_head_export_input_names(stage_count: int, dec_depths: Sequence[int]) -> list[str]:
    """Return the split seg-head export input names for a decoder configuration.

    The rule is the deployment contract: per-stage features and pooling
    clusters always; for every stage with decoder blocks, that stage's
    serialization metadata (the same tensors, under the same names, that the
    encoder graph consumes - stage 0 uses the unprefixed base inputs).

    Args:
        stage_count: Number of encoder stages.
        dec_depths: Decoder block counts per stage (``stage_count - 1`` entries).
    """
    if len(dec_depths) != stage_count - 1:
        raise ValueError(
            f"dec_depths must have {stage_count - 1} entries for {stage_count} stages, "
            f"got {len(dec_depths)}."
        )
    names = [*stage_feature_names(stage_count), *pooling_cluster_names(stage_count)]
    for stage in _block_stage_indices(dec_depths):
        prefix = "" if stage == 0 else f"serialized_pooling_{stage - 1}_"
        names += [prefix + field for field in _BLOCK_STAGE_META_FIELDS]
    return names


def build_seg3d_head_input_dynamic_axes(
    stage_count: int, dec_depths: Sequence[int]
) -> dict[str, dict[int, str]]:
    """Build dynamic axes for the split seg-head export inputs."""
    dynamic_axes = build_stage_feature_dynamic_axes(stage_count)
    dynamic_axes.update(build_pooling_cluster_dynamic_axes(stage_count))
    for stage in _block_stage_indices(dec_depths):
        if stage == 0:
            dynamic_axes.update(build_ptv3_input_dynamic_axes(list(_BLOCK_STAGE_META_FIELDS)))
        else:
            prefix = f"serialized_pooling_{stage - 1}_"
            for field in _BLOCK_STAGE_META_FIELDS:
                dynamic_axes[prefix + field] = _serialized_pooling_dynamic_axis(prefix + field)
    return dynamic_axes


class PTv3Seg3DHeadExportModule(ExportModule):
    """Export-only segmentation head decoding per-stage encoder features."""

    def __init__(
        self,
        seg3d_head: nn.Module,
        serialization_orders: Sequence[str],
        sparse_shape: torch.Tensor,
        strides: Sequence[int],
        reuse_subm_pairs: bool = False,
    ) -> None:
        """Initialize the segmentation head export module.

        Args:
            seg3d_head: The model's decoder head; the graph traces its export copy.
            serialization_orders: Space-filling curves the export serializes the voxels along.
            sparse_shape: Static base sparse shape baked at export time;
                block stages use it pooled by their cumulative pooling depth
                (rounded up, see :func:`pooled_sparse_shape`).
            strides: Encoder pooling strides (one per pooling stage).
            reuse_subm_pairs: Whether the graph takes the 3x3x3 submanifold index pairs of its
                convolutions as inputs instead of building them.
        """
        super().__init__()
        self.seg3d_head = seg3d_head.prepare_for_export(serialization_orders)
        self.subm_pair_keys = self.seg3d_head.subm_pair_keys() if reuse_subm_pairs else {}
        self.stage_count = len(strides) + 1
        self.dec_depths = list(self.seg3d_head.dec_depths)
        cumulative_depth = 0
        stage_depths = [0]
        for stride in strides:
            cumulative_depth += _pooling_depth(int(stride))
            stage_depths.append(cumulative_depth)
        for stage in _block_stage_indices(self.dec_depths):
            self.register_buffer(
                f"_sparse_shape_{stage}",
                pooled_sparse_shape(sparse_shape, stage_depths[stage]),
                persistent=False,
            )

    def forward(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode per-stage features and return labels and class probabilities.

        Args:
            tensors: ``stage_count`` per-stage feature tensors, then
                ``stage_count - 1`` pooling cluster tensors, then the
                per-block-stage serialization tensors in the order defined by
                :func:`seg3d_head_export_input_names`, then the index pairs of
                every stage in ``subm_pair_keys``.
        """
        stage_feats = tensors[: self.stage_count]
        clusters = tensors[self.stage_count : 2 * self.stage_count - 1]
        extras = list(tensors[2 * self.stage_count - 1 :])

        block_stage_metadata: dict[int, tuple[torch.Tensor, ...]] = {}
        for stage in _block_stage_indices(self.dec_depths):
            # Every stage, including the finest, receives its serialization directly.
            patch_order = extras.pop(0)
            serialized_inverse = extras.pop(0)
            grid_coord = extras.pop(0)
            block_stage_metadata[stage] = (
                patch_order,
                serialized_inverse,
                grid_coord,
                getattr(self, f"_sparse_shape_{stage}"),
            )
        pairs = {stage: [extras.pop(0) for _ in SUBM_PAIR_FIELDS] for stage in self.subm_pair_keys}

        point = link_stage_points(stage_feats, clusters, block_stage_metadata)
        seed_subm_pairs(point, self.subm_pair_keys, pairs)
        logits = self.seg3d_head(point)
        probs = torch.softmax(logits, dim=1)
        return probs.argmax(dim=1), probs

    def build_deployment_graph(self) -> DeploymentGraph:
        """Declare this module as the ``ptv3_seg3d_head`` graph.

        Returns:
            The graph from the per-stage features to ``pred_labels`` and ``pred_probs``.
        """
        dynamic_axes = build_seg3d_head_input_dynamic_axes(self.stage_count, self.dec_depths)
        dynamic_axes.update(build_subm_pair_dynamic_axes(self.subm_pair_keys))
        dynamic_axes.update(build_point_feature_dynamic_axes(SEG3D_HEAD_OUTPUT_NAMES))
        return DeploymentGraph(
            SEG3D_HEAD_GRAPH,
            module=self,
            input_names=(
                *seg3d_head_export_input_names(self.stage_count, self.dec_depths),
                *subm_pair_names(self.subm_pair_keys),
            ),
            output_names=SEG3D_HEAD_OUTPUT_NAMES,
            onnx_dynamic_axes=dynamic_axes,
        )


def encoder_graph_input_names(num_pooling_stages: int) -> tuple[str, ...]:
    """Return the ``ptv3_encoder`` graph's input names.

    Args:
        num_pooling_stages: Number of encoder pooling stages.

    Returns:
        The voxel-level inputs, then every pooling stage's metadata without ``cluster``.
    """
    return (
        *ENCODER_EXPORT_INPUT_NAMES,
        *(
            f"serialized_pooling_{stage}_{field}"
            for stage in range(num_pooling_stages)
            for field in ENCODER_EXPORT_POOLING_FIELDS
        ),
    )
