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

"""PTv3 segmentation decoder head.

The head owns the PTv3 decoder: it unpools the deepest encoder stage back to
full resolution through the encoder skip chain and classifies each point.
Keeping the decoder inside the segmentation head (instead of a shared
encoder) lets seg-only finetuning train the full decoder while a frozen
encoder guarantees the detection branch is untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Float32, Int, Int64, Shaped

from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.geometry.voxels import VoxelsData
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.segmentation3d.predictions import Segmentation3DPredictions
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.losses.segmentation3d.lovasz import LovaszLoss
from autoware_ml.models.segmentation3d.encoders.ptv3 import (
    Block,
    PointSequential,
    SerializedUnpooling,
    deepcopy_without_flash,
    expand_stage_flags,
    prepare_point_module_for_export,
    set_block_serialization_order,
)
from autoware_ml.models.segmentation3d.ptv3_base import SEG3D_HEAD_OUTPUT_NAMES
from autoware_ml.utils.point_cloud.structures import Point


@dataclass(frozen=True)
class SegmentationRowLosses:
    """Unweighted cross entropy of every row and the targets the Lovasz term scores.

    Attributes:
        cross_entropy: Cross entropy of every row against its class or label set target, zero
            where the row is ignored.
        lovasz_targets: Class target of every row, the ignore index where the row names a
            label set, because the Lovasz term needs one class per row.
    """

    cross_entropy: Float[torch.Tensor, " num_rows"]
    lovasz_targets: Int64[torch.Tensor, " num_rows"]


class PTv3Seg3DDecoderHead(nn.Module):
    """Decode PTv3 encoder stages into point-wise segmentation logits.

    The head mirrors the original PTv3 decoder (serialized unpooling with
    skip fusion, plus optional attention blocks) and appends a linear
    classifier. It also owns the segmentation losses, so task models delegate
    to :meth:`loss` the same way detection models delegate to
    ``bbox_head.loss``.

    Note: :class:`SerializedUnpooling` pops the ``pooling_parent`` chain and
    overwrites parent features in place, so any consumer of raw encoder
    stages (e.g. a detection BEV neck) must read them before this head runs.
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        order: Sequence[str],
        enc_channels: Sequence[int],
        dec_depths: Sequence[int],
        dec_channels: Sequence[int],
        dec_num_head: Sequence[int],
        dec_patch_size: Sequence[int],
        mlp_ratio: float,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        drop_path: float,
        pre_norm: bool,
        enable_rpe: bool,
        enable_flash: bool,
        upcast_attention: bool,
        upcast_softmax: bool,
        mixed_voxel_weight: float,
        lovasz_weight: float = 1.0,
        dec_conv: Sequence[bool] | bool = True,
        dec_attn: Sequence[bool] | bool = True,
        dec_rope_base: Sequence[float | None] | float | None = None,
        class_names: Sequence[str] | None = None,
        class_sets: Mapping[str, Sequence[str]] | None = None,
        activation_checkpointing: bool = False,
    ) -> None:
        """Initialize the PTv3 segmentation decoder head.

        Args:
            num_classes: Number of semantic classes.
            ignore_index: Label value ignored by the losses.
            order: Serialization orders used by decoder blocks.
            enc_channels: Encoder channel widths per stage (skip dimensions).
            dec_depths: Number of blocks per decoder stage.
            dec_channels: Decoder channel widths per stage.
            dec_num_head: Attention head counts per decoder stage.
            dec_patch_size: Attention patch sizes per decoder stage.
            mlp_ratio: Hidden-layer expansion ratio for each block MLP.
            qkv_bias: Whether to use learnable bias in QKV projections.
            qk_scale: Optional manual attention scale.
            attn_drop: Dropout applied to attention weights.
            proj_drop: Dropout applied after output projections.
            drop_path: Stochastic-depth probability.
            pre_norm: Whether to apply pre-normalization.
            enable_rpe: Whether to use relative positional encoding.
            enable_flash: Whether to use flash attention.
            upcast_attention: Whether to upcast Q/K before attention.
            upcast_softmax: Whether to upcast logits before softmax.
            mixed_voxel_weight: Largest extra weight a voxel gains in the cross entropy
                when its points carry different classes.
            lovasz_weight: Weight applied to the Lovasz loss term.
            dec_conv: Per-stage flag for the submanifold-convolution positional
                encoding in decoder blocks, or one flag for every stage.
            dec_attn: Per-stage flag for attention and its MLP in decoder
                blocks, or one flag for every stage.
            dec_rope_base: Rotary-embedding frequency base, either one value for
                every stage or one per stage. ``None`` disables RoPE.
            class_names: Class names in index order, needed to resolve ``class_sets``.
            class_sets: Label sets of the taxonomy, set name to member class names, in the
                order the taxonomy indexes them. A target ``num_classes + k`` names a point
                that belongs to one of the classes of set ``k``; such targets are trained on
                the summed probability of the set (see :meth:`loss`).
            activation_checkpointing: Recompute the attention and MLP activations of the
                decoder blocks in the backward pass, see the encoder ``Block``.
        """
        super().__init__()
        self.order = list(order)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.set_membership: Bool[torch.Tensor, "num_sets num_classes"] | None
        self.register_buffer(
            "set_membership",
            self.build_set_membership(self.num_classes, class_names, class_sets, self.ignore_index),
            persistent=False,
        )
        self.dec_depths = list(dec_depths)
        self.dec_patch_sizes = list(dec_patch_size)
        stage_count = len(enc_channels)
        decoder_stage_count = stage_count - 1
        self.dec_conv = expand_stage_flags(dec_conv, decoder_stage_count, True, "dec_conv")
        self.dec_attn = expand_stage_flags(dec_attn, decoder_stage_count, True, "dec_attn")
        self.dec_rope_base = expand_stage_flags(
            dec_rope_base, decoder_stage_count, None, "dec_rope_base"
        )

        dec_drop_path = [value.item() for value in torch.linspace(0, drop_path, sum(dec_depths))]
        self.dec = PointSequential()
        decoder_channels = list(dec_channels) + [enc_channels[-1]]
        for stage_index in reversed(range(stage_count - 1)):
            decoder = PointSequential()
            decoder.add(
                SerializedUnpooling(
                    decoder_channels[stage_index + 1],
                    enc_channels[stage_index],
                    decoder_channels[stage_index],
                ),
                name="up",
            )
            stage_drop = dec_drop_path[
                sum(dec_depths[:stage_index]) : sum(dec_depths[: stage_index + 1])
            ]
            stage_drop.reverse()
            for block_index in range(dec_depths[stage_index]):
                decoder.add(
                    Block(
                        channels=decoder_channels[stage_index],
                        num_heads=dec_num_head[stage_index],
                        patch_size=dec_patch_size[stage_index],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=stage_drop[block_index],
                        pre_norm=pre_norm,
                        order_index=block_index % len(self.order),
                        # The decoder must not share indice caches with the
                        # encoder: a frozen (eval) encoder caches pairs without
                        # backward metadata, and spconv reuses them by key.
                        cpe_indice_key=f"dec_stage{stage_index}",
                        enable_rpe=enable_rpe,
                        enable_flash=enable_flash,
                        upcast_attention=upcast_attention,
                        upcast_softmax=upcast_softmax,
                        enable_conv=self.dec_conv[stage_index],
                        enable_attn=self.dec_attn[stage_index],
                        rope_base=self.dec_rope_base[stage_index],
                        activation_checkpointing=activation_checkpointing,
                    ),
                    name=f"block{block_index}",
                )
            self.dec.add(decoder, name=f"dec{stage_index}")

        self.classifier = nn.Linear(decoder_channels[0], self.num_classes)
        self.cross_entropy = nn.CrossEntropyLoss(ignore_index=self.ignore_index, reduction="none")
        self.lovasz = LovaszLoss(ignore_index=self.ignore_index, loss_weight=lovasz_weight)
        self.mixed_voxel_weight = float(mixed_voxel_weight)

    @property
    def num_sets(self) -> int:
        """Number of label sets the targets may name after the classes."""
        return 0 if self.set_membership is None else int(self.set_membership.shape[0])

    def forward(self, point: Point) -> torch.Tensor:
        """Decode the deepest encoder stage into point-wise logits.

        Args:
            point: Deepest encoder point with its pooling chain attached.

        Returns:
            Segmentation logits of shape ``(num_points, num_classes)`` at the
            finest (input) hierarchy level.
        """
        decoded = self.dec(point)
        return self.classifier(decoded.feat)

    def loss(
        self,
        seg3d_logits: Float[torch.Tensor, "num_rows num_classes"],
        segment: Int64[torch.Tensor, " num_rows"],
        weights: Float[torch.Tensor, " num_rows"],
    ) -> dict[str, torch.Tensor]:
        """Compute segmentation losses against the targets of every row.

        Cross entropy scores each row on its own, so it takes the weights. Lovasz optimizes
        the intersection over union of a whole set of rows and has no per row term to weigh,
        so it takes the targets alone.

        A target in ``[0, num_classes)`` is a class; ``num_classes + k`` names label set ``k``
        of the taxonomy, a row known to belong to one of the set's classes. Such a row
        contributes the cross entropy of the summed probability of its set, so a corpus
        annotated at a coarser specification supervises exactly what it knows; it takes no
        part in the Lovasz term, which needs one class per row.

        Args:
            seg3d_logits: Row-wise segmentation logits.
            segment: Target of every row.
            weights: Weight of every row, zero where the row carries no supervision.

        Returns:
            Dictionary with ``loss_ce``, ``loss_lovasz``, and their sum ``loss``.
        """
        # Whether the head has label sets is fixed when it is built, so a head without sets
        # takes the plain path and never inspects its targets for set indices, which would
        # synchronize the device with the host on every step
        if self.set_membership is None:
            row_losses = self._plain_row_losses(seg3d_logits, segment)
        else:
            row_losses = self._set_row_losses(seg3d_logits, segment)
        # Dividing the weighted sum by the summed weights gives the weighted mean over the
        # supervised rows, and zero instead of nan when a batch has no supervision.
        loss_ce = (row_losses.cross_entropy * weights).sum() / weights.sum().clamp(min=1e-6)
        loss_lovasz = self.lovasz(seg3d_logits, row_losses.lovasz_targets)
        return {
            "loss_ce": loss_ce,
            "loss_lovasz": loss_lovasz,
            "loss": loss_ce + loss_lovasz,
        }

    def _plain_row_losses(
        self,
        seg3d_logits: Float[torch.Tensor, "num_rows num_classes"],
        segment: Int64[torch.Tensor, " num_rows"],
    ) -> SegmentationRowLosses:
        """Compute the row losses of a head without label sets, every target being a class.

        A target past the classes that is not the ignore index fails in the cross entropy,
        as it does in a head that predates label sets.

        Args:
            seg3d_logits: Row-wise segmentation logits.
            segment: Class target of every row.

        Returns:
            Cross entropy of every row and the unchanged targets.
        """
        return SegmentationRowLosses(
            cross_entropy=self.cross_entropy(seg3d_logits, segment), lovasz_targets=segment
        )

    def _set_row_losses(
        self,
        seg3d_logits: Float[torch.Tensor, "num_rows num_classes"],
        segment: Int64[torch.Tensor, " num_rows"],
    ) -> SegmentationRowLosses:
        """Compute the row losses of a head with label sets.

        A class row scores the negative log probability of its class. A set row scores the
        negative logsumexp of the log probabilities of its set's classes, the log of their
        summed probability. The set term is computed for the set rows only, and skipped when
        a batch has none, as in a batch of a finely annotated dataset.

        Args:
            seg3d_logits: Row-wise segmentation logits.
            segment: Class or label set target of every row.

        Returns:
            Negative log likelihood of every row and the class targets, the ignore index where
            the row names a label set.
        """
        # The ignore index may lie past the classes too (for example 255), so it names no set
        is_set: Bool[torch.Tensor, " num_rows"] = (segment >= self.num_classes) & (
            segment != self.ignore_index
        )
        log_probs: Float32[torch.Tensor, "num_rows num_classes"] = torch.log_softmax(
            seg3d_logits.float(), dim=1
        )
        class_targets = torch.where(is_set, torch.full_like(segment, self.ignore_index), segment)
        row_losses = nn.functional.nll_loss(
            log_probs, class_targets, ignore_index=self.ignore_index, reduction="none"
        )
        set_rows: Int64[torch.Tensor, " num_set_rows"] = is_set.nonzero(as_tuple=True)[0]
        if set_rows.numel():
            membership = self.set_membership[segment[set_rows] - self.num_classes]
            set_log_probs = torch.logsumexp(
                log_probs[set_rows].masked_fill(~membership, float("-inf")), dim=1
            )
            row_losses = row_losses.index_put((set_rows,), -set_log_probs)
        return SegmentationRowLosses(cross_entropy=row_losses, lovasz_targets=class_targets)

    @staticmethod
    def build_set_membership(
        num_classes: int,
        class_names: Sequence[str] | None,
        class_sets: Mapping[str, Sequence[str]] | None,
        ignore_index: int,
    ) -> Bool[torch.Tensor, "num_sets num_classes"] | None:
        """Build the ``[num_sets, num_classes]`` membership table of the label sets.

        The sets are checked like the taxonomy checks them (see
        :meth:`LabelTaxonomy.validate_class_sets`), so the head accepts exactly the sets a
        taxonomy does.

        Args:
            num_classes: Number of classes of the level.
            class_names: Class names in index order.
            class_sets: Set name to member class names, in set index order.
            ignore_index: Target of the rows that carry no supervision.

        Returns:
            Boolean table with row ``k`` marking the classes of set ``k``, or ``None`` when the
            taxonomy has no label sets.

        Raises:
            ValueError: Raised when sets are given without class names, a set lists fewer than
                two distinct classes or an unknown class, a set name collides with a class, or
                the ignore index collides with a class or set index.
        """
        if not class_sets:
            return None
        if class_names is None or len(class_names) != num_classes:
            num_names = None if class_names is None else len(class_names)
            raise ValueError(
                "class_sets need the class_names of the level to resolve their members, got "
                f"{num_names} names for {num_classes} classes."
            )
        LabelTaxonomy.validate_class_sets(class_names, class_sets, ignore_index)
        indices = {name: index for index, name in enumerate(class_names)}
        membership = torch.zeros(len(class_sets), num_classes, dtype=torch.bool)
        for row, members in enumerate(class_sets.values()):
            membership[row, [indices[member] for member in members]] = True
        return membership

    def check_taxonomy(self, taxonomy: LabelTaxonomy) -> None:
        """Check that the head was built for the classes and label sets of a taxonomy.

        The loss path is fixed when the head is built: a head without label sets never looks
        for set targets, so a set target of the taxonomy would reach the cross entropy as an
        out of range class, an index error on the CPU and a device-side assert on CUDA. Called
        once where the model is built next to the taxonomy, it costs no step anything.

        Args:
            taxonomy: Segmentation taxonomy whose targets the head trains on.

        Raises:
            ValueError: Raised when the number of classes, the ignore index or the label sets
                of the head differ from those of the taxonomy.
        """
        if self.num_classes != len(taxonomy.class_names):
            raise ValueError(
                f"The segmentation head predicts {self.num_classes} classes, the taxonomy has "
                f"{len(taxonomy.class_names)}: {list(taxonomy.class_names)}."
            )
        if self.ignore_index != taxonomy.ignore_index:
            raise ValueError(
                f"The segmentation head ignores the target {self.ignore_index}, the taxonomy "
                f"labels ignored points with {taxonomy.ignore_index}."
            )
        expected = self.build_set_membership(
            self.num_classes, taxonomy.class_names, taxonomy.class_sets, taxonomy.ignore_index
        )
        built = None if self.set_membership is None else self.set_membership.cpu()
        if (expected is None) != (built is None) or (
            expected is not None and not torch.equal(expected, built)
        ):
            raise ValueError(
                f"The segmentation head was built with {self.num_sets} label sets that differ "
                f"from the label sets of the taxonomy {dict(taxonomy.class_sets)}. Build the "
                "head with class_names and class_sets of the taxonomy, as "
                "tasks/segmentation3d/ptv3/seg3d_head.yaml does."
            )

    def set_serialization_order(self, order: Sequence[str]) -> None:
        """Update serialization order and reassign block order indices.

        Args:
            order: Serialization orders used by decoder blocks.
        """
        self.order = list(order)
        set_block_serialization_order(self.dec, len(self.order))

    def prepare_for_export(self, order: Sequence[str]) -> PTv3Seg3DDecoderHead:
        """Return an isolated head copy configured for ONNX export.

        Args:
            order: Serialization orders used by the export graph.

        Returns:
            Export-ready decoder head copy.
        """
        export_head = deepcopy_without_flash(self)
        export_head.set_serialization_order(order)
        prepare_point_module_for_export(export_head)
        return export_head


def current_frame_mask(points: torch.Tensor, time_lag_column: int) -> torch.Tensor:
    """Return the mask of points captured in the current frame.

    Loaders give the current frame points a time lag of exactly ``0`` and every
    sweep point a nonzero one. Points without a time lag column (``-1``) were loaded
    from the current frame alone.

    Args:
        points: Point array of shape ``(num_points, num_features)``.
        time_lag_column: Column holding the time lag, ``-1`` when the points have none.

    Returns:
        Boolean mask of shape ``(num_points,)``.
    """
    if time_lag_column < 0:
        return torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    return points[:, time_lag_column] == 0


def assigned_point_mask(point_voxel_indices: torch.Tensor) -> torch.Tensor:
    """Return the mask of points that fall inside the voxel grid.

    Points with no voxel lie outside the grid, which happens at the upper bound when
    the range is not a multiple of the voxel size. They are left out of the loss and
    the scoring.
    """
    return point_voxel_indices >= 0


def gather_voxel_rows(
    voxel_values: Shaped[torch.Tensor, " num_voxels *channels"],
    point_voxel_indices: Int[torch.Tensor, " num_points"],
    mask: Bool[torch.Tensor, " num_points"],
) -> Shaped[torch.Tensor, " num_selected *channels"]:
    """Gather the voxel values of the selected points through their voxel row.

    Args:
        voxel_values: One row per voxel, such as its logits, its label or its scores.
        point_voxel_indices: Voxel row of every point.
        mask: Points to gather, all of which must have a voxel.

    Returns:
        The row of every selected point's voxel.
    """
    return voxel_values[point_voxel_indices[mask]]


def voxelized_points(
    batch_inputs: ModelBatchInputs,
) -> tuple[PointCloudGTBatch, VoxelsData, Segmentation3DGTBatch | None]:
    """Read the points of the batch, their voxels and, when labelled, their labels.

    Args:
        batch_inputs: Model inputs of the batch.

    Returns:
        The point cloud, the voxels a voxelizer built from it and the point labels, None for
        a batch without labels.

    Raises:
        ValueError: If the batch carries no point cloud or no voxels.
    """
    point_batch = batch_inputs.multi_task_gt_batch.point_cloud_gt_batch
    if point_batch is None or batch_inputs.voxels_data is None:
        raise ValueError("PTv3 segmentation needs the points of the batch and their voxels.")
    return (
        point_batch,
        batch_inputs.voxels_data,
        batch_inputs.multi_task_gt_batch.segmentation3d_gt_batch,
    )


def _point_labels(label_batch: Segmentation3DGTBatch | None) -> torch.Tensor:
    """Read the point labels of a labelled batch.

    Raises:
        ValueError: If the batch carries no labels.
    """
    if label_batch is None:
        raise ValueError("PTv3 segmentation needs the semantic labels of the batch.")
    return label_batch.gt_semantic_masks


def voxel_supervision(
    point_voxel_indices: torch.Tensor,
    segment: torch.Tensor,
    *,
    num_voxels: int,
    num_classes: int,
    ignore_index: int,
    sample: bool,
    mixed_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce the points of every voxel to the label and the weight supervising it.

    A voxel predicts one class for all of its points, so it gets one label. When sampling,
    the label is drawn from the label distribution of the voxel, so over many steps every
    class is supervised in proportion to its points. Otherwise the majority label is used.
    A voxel whose points are all ignored stays ignored.

    A voxel whose points disagree gets a larger weight, which grows with the share of points
    its label leaves out. A single class voxel has weight 1.

    Args:
        point_voxel_indices: Voxel row of every point.
        segment: Segmentation label of every point.
        num_voxels: Number of voxels of the batch.
        num_classes: Number of labels a point can carry: the classes the head predicts plus
            the label sets of the taxonomy, which take the indices after the classes.
        ignore_index: Label of the points that carry no supervision.
        sample: Whether to draw the label instead of taking the majority.
        mixed_weight: Weight a voxel gains when its points disagree completely.

    Returns:
        Label and weight of every voxel, both of shape ``(num_voxels,)``.
    """
    labelled = assigned_point_mask(point_voxel_indices) & (segment != ignore_index)
    counts = torch.zeros((num_voxels, num_classes), dtype=torch.float32, device=segment.device)
    # Only labelled points index the table because the ignore index can lie outside the classes.
    counts.index_put_(
        (point_voxel_indices[labelled], segment[labelled]),
        torch.ones_like(segment[labelled], dtype=torch.float32),
        accumulate=True,
    )
    totals = counts.sum(dim=1)
    supervised = totals > 0
    labels = torch.full((num_voxels,), ignore_index, dtype=torch.long, device=segment.device)
    if sample:
        drawn = torch.multinomial(counts + (~supervised).unsqueeze(1).to(counts.dtype), 1)
        labels = torch.where(supervised, drawn.squeeze(1), labels)
    else:
        labels = torch.where(supervised, counts.argmax(dim=1), labels)
    purity = counts.max(dim=1).values / totals.clamp(min=1.0)
    weights = torch.where(supervised, 1.0 + mixed_weight * (1.0 - purity), torch.zeros_like(purity))
    return labels, weights


def segmentation3d_point_loss(
    head: PTv3Seg3DDecoderHead, seg3d_logits: torch.Tensor, batch_inputs: ModelBatchInputs
) -> dict[str, torch.Tensor]:
    """Compute the segmentation losses with one term per voxel.

    Every voxel adds one cross entropy term, so dense areas near the sensor do not dominate
    the loss. Voxels whose points disagree weigh more. Samples that pad a streaming lane take
    no part.

    Args:
        head: Segmentation head owning the losses.
        seg3d_logits: Voxel-level segmentation logits.
        batch_inputs: Model inputs with the voxels and the point labels.

    Returns:
        Dictionary with the segmentation losses.
    """
    point_batch, voxels_data, label_batch = voxelized_points(batch_inputs)
    point_labels = _point_labels(label_batch)
    supervised = batch_inputs.multi_task_gt_batch.supervised_mask().to(point_labels.device)
    point_labels = point_labels.masked_fill(
        ~supervised[point_batch.batch_indices.long()], head.ignore_index
    )
    labels, weights = voxel_supervision(
        voxels_data.point_voxel_indices,
        point_labels,
        num_voxels=seg3d_logits.shape[0],
        num_classes=seg3d_logits.shape[1] + head.num_sets,
        ignore_index=head.ignore_index,
        sample=head.training,
        mixed_weight=head.mixed_voxel_weight,
    )
    return head.loss(seg3d_logits, labels, weights)


def _predicted_point_mask(
    point_batch: PointCloudGTBatch, voxels_data: VoxelsData
) -> Bool[torch.Tensor, " num_points"]:
    """Mask the points PTv3 predicts for: the current-frame points inside the voxel grid.

    Args:
        point_batch: The points of the batch.
        voxels_data: The voxels a voxelizer built from them.

    Returns:
        The mask over the points of the batch.
    """
    current = current_frame_mask(point_batch.points, point_batch.timestamp_difference_dim)
    return current & assigned_point_mask(voxels_data.point_voxel_indices)


def segmentation3d_predict_outputs(
    seg3d_logits: Float[torch.Tensor, "num_voxels num_classes"], batch_inputs: ModelBatchInputs
) -> Segmentation3DPredictions:
    """Format segmentation predictions for the current-frame points.

    Args:
        seg3d_logits: Voxel-level segmentation logits.
        batch_inputs: Model inputs with the points and their voxels.

    Returns:
        The predicted label and the class probabilities of every current-frame point inside
        the voxel grid, in batch order, and the mask of those points.
    """
    point_batch, voxels_data, _ = voxelized_points(batch_inputs)
    predicted = _predicted_point_mask(point_batch, voxels_data)
    point_logits = gather_voxel_rows(seg3d_logits, voxels_data.point_voxel_indices, predicted)
    # The metrics decode outside autocast, where the softmax would keep half precision,
    # whose rows miss a sum of one by more than the point cloud suite accepts.
    point_probs = torch.softmax(point_logits, dim=1, dtype=torch.float32)
    return Segmentation3DPredictions(
        pred_labels=point_probs.argmax(dim=1), pred_probs=point_probs, point_mask=predicted
    )


def segmentation3d_predict_deployed_outputs(
    outputs: Mapping[str, Shaped[torch.Tensor, "*shape"]], batch_inputs: ModelBatchInputs
) -> Segmentation3DPredictions:
    """Format the labels and probabilities of the deployed head for the current-frame points.

    The deployed head returns the label and the softmax probabilities of every voxel, so they
    are gathered as they are, for the points :func:`segmentation3d_predict_outputs` predicts for.

    Args:
        outputs: The deployed head outputs by name: ``pred_labels``, the predicted class of
            every voxel, and ``pred_probs``, the softmax probability of every class per voxel.
        batch_inputs: Model inputs with the points and their voxels.

    Returns:
        The predicted label and the class probabilities of every current-frame point inside
        the voxel grid, in batch order, and the mask of those points.

    Raises:
        KeyError: If ``outputs`` misses ``pred_labels`` or ``pred_probs``.
    """
    pred_labels_name, pred_probs_name = SEG3D_HEAD_OUTPUT_NAMES
    pred_labels: Int64[torch.Tensor, " num_voxels"] = outputs[pred_labels_name]
    pred_probs: Float[torch.Tensor, "num_voxels num_classes"] = outputs[pred_probs_name]
    point_batch, voxels_data, _ = voxelized_points(batch_inputs)
    predicted = _predicted_point_mask(point_batch, voxels_data)
    point_voxel_indices = voxels_data.point_voxel_indices
    return Segmentation3DPredictions(
        pred_labels=gather_voxel_rows(pred_labels, point_voxel_indices, predicted),
        # The field is float32, and an engine built elsewhere may bind half precision outputs.
        pred_probs=gather_voxel_rows(pred_probs, point_voxel_indices, predicted).float(),
        point_mask=predicted,
    )
