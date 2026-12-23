# Copyright (c) Horizon Robotics. All rights reserved.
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

"""Losses of the Sparse4D head over its matched and its denoising queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float

from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Sparse4DDenoisingOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.losses.detection3d.focal import SigmoidFocalLoss
from autoware_ml.losses.detection3d.gaussian_focal import GaussianFocalLoss
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.utils.distributed import reduce_mean_count
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DTargets
from autoware_ml.models.detection3d.heads.sparse4d.refinement import QualityChannel


class Sparse4DLayerLosses(NamedTuple):
    """Weighted losses of the matched queries of one decoder layer.

    Attributes:
        cls: Classification loss.
        bbox: Box regression loss.
        cns: Centerness loss.
        yns: Yawness loss.
    """

    cls: Float[torch.Tensor, ""]
    bbox: Float[torch.Tensor, ""]
    cns: Float[torch.Tensor, ""]
    yns: Float[torch.Tensor, ""]


class Sparse4DDenoisingLayerLosses(NamedTuple):
    """Weighted losses of the denoising queries of one decoder layer.

    Attributes:
        cls: Classification loss.
        bbox: Box regression loss.
    """

    cls: Float[torch.Tensor, ""]
    bbox: Float[torch.Tensor, ""]


class Sparse4DLosses(NamedTuple):
    """Losses of one step and the counts they were normalized by.

    Attributes:
        layers: Losses of the matched queries of every decoder layer.
        denoising_layers: Losses of the denoising queries of every decoder layer, empty without
            denoising queries.
        num_pos: Matched queries per layer, averaged over the layers.
        num_followed: Temporal slots that follow an instance.
        dn_num_pos: Positive denoising queries, None without denoising queries.
    """

    layers: list[Sparse4DLayerLosses]
    denoising_layers: list[Sparse4DDenoisingLayerLosses]
    num_pos: Float[torch.Tensor, ""]
    num_followed: Float[torch.Tensor, ""]
    dn_num_pos: Float[torch.Tensor, ""] | None

    def total(self) -> Float[torch.Tensor, ""]:
        """Sum of every loss term of every layer."""
        terms = [term for layer in self.layers for term in layer]
        terms += [term for layer in self.denoising_layers for term in layer]
        return sum(terms)

    def named(self, last_layer_only: bool = False) -> dict[str, Float[torch.Tensor, ""]]:
        """Name every loss term and count for logging, the total under ``loss``.

        Args:
            last_layer_only: Name the terms of the last layer only.

        Returns:
            The terms by name, ``layer_<index>_loss_<term>`` and ``layer_-1_loss_<term>`` for the
            last layer, ``layer_<index>_loss_dn_<term>`` for the denoising queries.
        """
        named: dict[str, Float[torch.Tensor, ""]] = {}
        for losses, kind in ((self.layers, "loss"), (self.denoising_layers, "loss_dn")):
            for layer_index, layer in enumerate(losses):
                last = layer_index == len(losses) - 1
                if last_layer_only and not last:
                    continue
                prefix = "layer_-1" if last else f"layer_{layer_index}"
                for term, value in layer._asdict().items():
                    named[f"{prefix}_{kind}_{term}"] = value
        named["num_followed"] = self.num_followed
        named["num_pos"] = self.num_pos
        if self.dn_num_pos is not None:
            named["dn_num_pos"] = self.dn_num_pos
        named["loss"] = self.total()
        return named


class Sparse4DCriterion(nn.Module):
    """Losses of the Sparse4D head.

    Every layer takes a focal classification loss over every query and an L1 box loss, a
    centerness and a yawness loss over the matched queries confident enough to regress.
    Denoising queries are graded against their source box without matching.
    """

    def __init__(
        self,
        reg_weights: Sequence[float] = (2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        loss_cls_weight: float = 2.0,
        loss_box_weight: float = 0.25,
        loss_cns_weight: float = 1.0,
        loss_yns_weight: float = 1.0,
        cls_threshold_to_reg: float = 0.05,
    ) -> None:
        """Initialize the criterion.

        Args:
            reg_weights: Regression loss weight of every anchor channel.
            loss_cls_weight: Classification loss weight.
            loss_box_weight: Regression loss weight.
            loss_cns_weight: Centerness loss weight.
            loss_yns_weight: Yawness loss weight.
            cls_threshold_to_reg: Matched queries whose best class score is at most this value
                get no regression and quality loss. They still count as positives.

        Raises:
            ValueError: If the weights do not cover the anchor channels.
        """
        super().__init__()
        if len(reg_weights) != NORMALIZED_BOX3D_DIM:
            raise ValueError(
                f"reg_weights needs {NORMALIZED_BOX3D_DIM} entries, got {len(reg_weights)}."
            )
        self.loss_cls_weight = loss_cls_weight
        self.loss_box_weight = loss_box_weight
        self.loss_cns_weight = loss_cns_weight
        self.loss_yns_weight = loss_yns_weight
        self.cls_threshold_to_reg = cls_threshold_to_reg
        self.reg_weights: Float[torch.Tensor, " anchor_dim"]
        self.register_buffer(
            "reg_weights", torch.tensor(list(reg_weights), dtype=torch.float32), persistent=False
        )
        self.loss_cls = SigmoidFocalLoss()
        self.loss_yns = GaussianFocalLoss()

    def forward(
        self,
        outputs: Sparse4DHeadOutputs,
        targets: Sequence[Sparse4DTargets],
        num_followed: int,
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None = None,
    ) -> Sparse4DLosses:
        """Compute the matched losses of every layer and the denoising losses.

        Args:
            outputs: Raw head outputs.
            targets: Targets of every decoder layer.
            num_followed: Temporal slots that follow an instance.
            gt_annotated_class_masks: Per sample and class mask ``(B, num_classes)``, True where
                the class is annotated in the sample. None supervises every class.

        Returns:
            The losses of every layer and the counts they were normalized by.
        """
        class_weights = self._class_weights(outputs.classification, gt_annotated_class_masks)
        # The counts of every layer in one reduction, the host reads them back once
        avg_factors = self._normalizer(
            outputs.classification.new_tensor(
                [float(layer_targets.num_pos) for layer_targets in targets], dtype=torch.float32
            )
        ).tolist()
        layers = [
            self._layer_losses(
                outputs.classification[:, layer_index],
                outputs.prediction[:, layer_index],
                outputs.quality[:, layer_index],
                layer_targets,
                class_weights,
                avg_factor,
            )
            for layer_index, (layer_targets, avg_factor) in enumerate(
                zip(targets, avg_factors, strict=True)
            )
        ]
        new_scalar = outputs.classification.new_tensor
        denoising_layers: list[Sparse4DDenoisingLayerLosses] = []
        dn_num_pos = None
        if outputs.denoising is not None:
            denoising_layers, dn_avg_factor = self._denoising_losses(
                outputs.denoising, class_weights
            )
            dn_num_pos = new_scalar(dn_avg_factor, dtype=torch.float32)
        num_pos = sum(layer_targets.num_pos for layer_targets in targets)
        return Sparse4DLosses(
            layers=layers,
            denoising_layers=denoising_layers,
            num_pos=new_scalar(num_pos / max(len(targets), 1), dtype=torch.float32),
            num_followed=new_scalar(float(num_followed), dtype=torch.float32),
            dn_num_pos=dn_num_pos,
        )

    def _layer_losses(
        self,
        cls_logits: Float[torch.Tensor, "batch_size num_queries num_classes"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        quality: Float[torch.Tensor, "batch_size num_queries 2"],
        targets: Sparse4DTargets,
        class_weights: Float[torch.Tensor, "batch_size num_classes"],
        avg_factor: float,
    ) -> Sparse4DLayerLosses:
        """Compute the weighted losses of the matched queries of one layer.

        Args:
            cls_logits: Class logits ``(B, N, num_classes)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            quality: Quality logits ``(B, N, 2)``.
            targets: Matching targets of the layer.
            class_weights: Classification weights of every sample and class ``(B, num_classes)``.
            avg_factor: Normalization factor, the matched queries over the ranks.

        Returns:
            The weighted losses of the layer.
        """
        # A matched query is vouched for by its box, the others skip the unannotated classes
        cls_weights = torch.where(targets.matched[..., None], 1.0, class_weights[:, None])
        loss_cls = self.loss_cls(
            cls_logits.flatten(end_dim=1).float(),
            targets.cls_targets.flatten(end_dim=1),
            weights=cls_weights.flatten(end_dim=1),
            avg_factor=avg_factor,
        )
        confident = (
            cls_logits.detach().float().max(dim=-1).values.sigmoid() > self.cls_threshold_to_reg
        )
        reg_mask = targets.matched & confident
        box_error = (pred_anchor.float() - targets.box_targets).abs() * self.reg_weights
        loss_box = (box_error * reg_mask[..., None]).sum() / avg_factor
        loss_cns, loss_yns = self._quality_losses(
            quality, pred_anchor, targets.box_targets, reg_mask, avg_factor
        )
        return Sparse4DLayerLosses(
            cls=self.loss_cls_weight * loss_cls,
            bbox=self.loss_box_weight * loss_box,
            cns=self.loss_cns_weight * loss_cns,
            yns=self.loss_yns_weight * loss_yns,
        )

    def _quality_losses(
        self,
        quality: Float[torch.Tensor, "batch_size num_queries 2"],
        pred_anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        box_targets: Float[torch.Tensor, "batch_size num_queries anchor_dim"],
        reg_mask: Bool[torch.Tensor, "batch_size num_queries"],
        avg_factor: float,
    ) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, ""]]:
        """Supervise the centerness and the yawness of the regressed queries.

        Args:
            quality: Quality logits ``(B, N, 2)``.
            pred_anchor: Predicted anchor states ``(B, N, 10)``.
            box_targets: Anchor state targets ``(B, N, 10)``.
            reg_mask: Queries that get regression and quality losses ``(B, N)``.
            avg_factor: Normalization factor of the centerness and the yawness loss.

        Returns:
            The unweighted centerness and yawness loss.
        """
        # Mask by weight, not indexing, so DDP always sees the quality layers
        quality = quality.float()
        weights = reg_mask.to(quality.dtype)
        anchor = pred_anchor.detach().float()
        center = slice(NormalizedBox3DChannel.X, NormalizedBox3DChannel.Z + 1)
        yaw = slice(NormalizedBox3DChannel.SIN_YAW, NormalizedBox3DChannel.COS_YAW + 1)
        center_distance = torch.linalg.vector_norm(
            anchor[..., center] - box_targets[..., center], dim=-1
        )
        loss_cns = (
            F.binary_cross_entropy_with_logits(
                quality[..., QualityChannel.CENTERNESS],
                torch.exp(-center_distance),
                reduction="none",
            )
            * weights
        ).sum() / avg_factor
        yaw_agrees = (F.cosine_similarity(anchor[..., yaw], box_targets[..., yaw], dim=-1) > 0).to(
            quality.dtype
        ) * weights
        loss_yns = self.loss_yns(
            quality[..., QualityChannel.YAWNESS], yaw_agrees, weights=weights, avg_factor=avg_factor
        )
        return loss_cns, loss_yns

    @staticmethod
    def _class_weights(
        classification: Float[torch.Tensor, "batch_size num_layers num_queries num_classes"],
        gt_annotated_class_masks: Bool[torch.Tensor, "batch_size num_classes"] | None,
    ) -> Float[torch.Tensor, "batch_size num_classes"]:
        """Classification weights of every sample and class, zero for the unannotated classes.

        Args:
            classification: Class logits of every layer, they give the batch and the classes.
            gt_annotated_class_masks: Per sample and class mask ``(B, num_classes)``, True where
                the class is annotated in the sample. None supervises every class.

        Returns:
            Weights ``(B, num_classes)``, one for the annotated classes and zero for the others.

        Raises:
            ValueError: If the mask does not cover every sample and class.
        """
        shape = (classification.shape[0], classification.shape[-1])
        if gt_annotated_class_masks is None:
            return torch.ones(shape, device=classification.device)
        if tuple(gt_annotated_class_masks.shape) != shape:
            raise ValueError(
                f"gt_annotated_class_masks must have shape {shape}, "
                f"got {tuple(gt_annotated_class_masks.shape)}."
            )
        return gt_annotated_class_masks.to(device=classification.device, dtype=torch.float32)

    def _normalizer(self, count: Float[torch.Tensor, "*counts"]) -> Float[torch.Tensor, "*counts"]:
        """Positive counts the losses are divided by.

        Training averages the counts over the ranks (see :func:`reduce_mean_count`). Evaluation
        averages no gradient, so it uses the counts of the rank, and the ranks of a test run,
        which may serve different numbers of batches, never wait for each other in a step.

        Args:
            count: Counts of this rank.

        Returns:
            The counts to divide by, at least one over the ranks they cover.
        """
        return reduce_mean_count(count) if self.training else count.clamp(min=1.0)

    def _denoising_losses(
        self,
        denoising: Sparse4DDenoisingOutputs,
        class_weights: Float[torch.Tensor, "batch_size num_classes"],
    ) -> tuple[list[Sparse4DDenoisingLayerLosses], float]:
        """Compute the classification and regression losses of the denoising queries.

        Args:
            denoising: Denoising outputs and targets of the batch.
            class_weights: Classification weights of every sample and class ``(B, num_classes)``.

        Returns:
            The weighted losses of every layer and the positive count they were normalized by.
        """
        positive = denoising.cls_targets.sum(dim=-1) > 0
        dn_avg_factor = float(self._normalizer(positive.sum().float()))
        # A positive is vouched for by its source box, a negative skips the unannotated classes
        cls_weights = torch.where(positive[..., None], 1.0, class_weights[:, None])
        cls_weights = (cls_weights * denoising.cls_weights[..., None]).flatten(end_dim=1)
        box_weights = self.reg_weights * positive[..., None]
        layers = []
        for layer_index in range(denoising.classification.shape[1]):
            loss_cls = self.loss_cls(
                denoising.classification[:, layer_index].flatten(end_dim=1).float(),
                denoising.cls_targets.flatten(end_dim=1),
                weights=cls_weights,
                avg_factor=dn_avg_factor,
            )
            box_error = (
                denoising.prediction[:, layer_index].float() - denoising.box_targets
            ).abs() * box_weights
            layers.append(
                Sparse4DDenoisingLayerLosses(
                    cls=self.loss_cls_weight * loss_cls,
                    bbox=self.loss_box_weight * box_error.sum() / dn_avg_factor,
                )
            )
        return layers, dn_avg_factor
