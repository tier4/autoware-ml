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

"""PTv3 segmentation decoder head with an auxiliary supertype classifier.

A second linear classifier reads the same decoded features as the class classifier and is trained
with a cross entropy over supertypes (groups of classes) of its own. The class prediction is the
unchanged flat softmax, so metrics, inference and export do not change; the supertype term only
adds supervision to the shared decoder. It is the long-tail design that adds gradient, unlike a
factorised head whose supertype and subtype terms sum back to the flat cross entropy (an earlier
sweep of that factorisation on the target dataset moved nothing beyond seed noise).

Ported from the parked experiment of exp/foundation_model_training (commit 8a7353fb) to the
voxel-level loss and the label sets of this branch: a label set target supervises the supertype
when all of its classes share one supertype, and is ignored by the supertype term otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead


class PTv3CoarseAuxiliarySeg3DDecoderHead(PTv3Seg3DDecoderHead):
    """PTv3 segmentation decoder head with an auxiliary supertype classifier."""

    def __init__(
        self,
        *,
        parent_groups: Mapping[str, Sequence[str]],
        coarse_loss_weight: float = 0.4,
        **kwargs: Any,
    ) -> None:
        """Initialize the head.

        Args:
            parent_groups: Supertype name to its member class names. Every class belongs to
                exactly one supertype; a class listed nowhere is a supertype of its own.
            coarse_loss_weight: Weight of the supertype cross entropy added to the loss.
            **kwargs: Arguments of :class:`PTv3Seg3DDecoderHead`, ``class_names`` required.

        Raises:
            ValueError: If the class names are missing, a group lists an unknown class, a class
                is in two groups, or the weight is negative.
        """
        super().__init__(**kwargs)
        class_names = kwargs.get("class_names")
        if class_names is None or len(class_names) != self.num_classes:
            raise ValueError("The coarse auxiliary head needs the class_names of every class.")
        if coarse_loss_weight < 0.0:
            raise ValueError(f"coarse_loss_weight must not be negative, got {coarse_loss_weight}.")
        self.coarse_loss_weight = float(coarse_loss_weight)
        parent_of_class = _parent_of_class(list(class_names), parent_groups)
        self.num_parents = int(max(parent_of_class)) + 1
        self.parent_of_class: torch.Tensor
        self.register_buffer(
            "parent_of_class", torch.tensor(parent_of_class, dtype=torch.long), persistent=False
        )
        self.parent_of_target: torch.Tensor
        self.register_buffer(
            "parent_of_target", self._parent_of_target(parent_of_class), persistent=False
        )
        self.coarse_classifier = nn.Linear(self.classifier.in_features, self.num_parents)
        self._coarse_logits: torch.Tensor | None = None

    def _parent_of_target(self, parent_of_class: Sequence[int]) -> torch.Tensor:
        """Supertype of every target index: the classes, then the label sets.

        A label set inside one supertype maps to it, a set spanning several to the ignore index.
        """
        parents = list(parent_of_class)
        if self.set_membership is not None:
            for members in self.set_membership.cpu():
                set_parents = {parent_of_class[index] for index in members.nonzero().flatten()}
                parents.append(set_parents.pop() if len(set_parents) == 1 else self.ignore_index)
        return torch.tensor(parents, dtype=torch.long)

    def forward(self, point: Any) -> torch.Tensor:
        """Decode the deepest encoder stage into class logits, keeping the supertype logits.

        Args:
            point: Deepest encoder point with its pooling chain attached.

        Returns:
            Class logits of every voxel; the supertype logits of the same pass are kept for
            :meth:`loss`.
        """
        decoded = self.dec(point)
        self._coarse_logits = self.coarse_classifier(decoded.feat) if self.training else None
        return self.classifier(decoded.feat)

    def loss(
        self, seg3d_logits: torch.Tensor, segment: torch.Tensor, weights: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Add the weighted supertype cross entropy of the last training pass to the losses.

        Args:
            seg3d_logits: Row-wise class logits.
            segment: Class or label set target of every row.
            weights: Weight of every row.

        Returns:
            The losses of the flat head plus ``loss_coarse``, which is included in ``loss``.
        """
        losses = super().loss(seg3d_logits, segment, weights)
        coarse_logits, self._coarse_logits = self._coarse_logits, None
        if coarse_logits is None or coarse_logits.shape[0] != segment.shape[0]:
            losses["loss_coarse"] = seg3d_logits.new_zeros(())
            return losses
        valid = segment != self.ignore_index
        target = torch.full_like(segment, self.ignore_index)
        target[valid] = self.parent_of_target[segment[valid]]
        row_losses = nn.functional.cross_entropy(
            coarse_logits.float(), target, ignore_index=self.ignore_index, reduction="none"
        )
        row_weights = weights * (target != self.ignore_index)
        loss_coarse = self.coarse_loss_weight * (
            (row_losses * row_weights).sum() / row_weights.sum().clamp(min=1e-6)
        )
        losses["loss_coarse"] = loss_coarse
        losses["loss"] = losses["loss"] + loss_coarse
        return losses


def _parent_of_class(
    class_names: Sequence[str], parent_groups: Mapping[str, Sequence[str]]
) -> list[int]:
    """Supertype index of every class; a class in no group is a supertype of its own.

    Raises:
        ValueError: If a group lists an unknown class or a class is in two groups.
    """
    index = {name: position for position, name in enumerate(class_names)}
    parent = [-1] * len(class_names)
    for group_index, (group, members) in enumerate(parent_groups.items()):
        for member in members:
            if member not in index:
                raise ValueError(f"Supertype {group!r} lists {member!r}, which is no class.")
            if parent[index[member]] != -1:
                raise ValueError(f"Class {member!r} belongs to two supertypes.")
            parent[index[member]] = group_index
    next_parent = len(parent_groups)
    for position, value in enumerate(parent):
        if value == -1:
            parent[position] = next_parent
            next_parent += 1
    return parent
