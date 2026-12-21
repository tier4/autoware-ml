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


"""Loss combination of the joint segmentation and detection models."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from jaxtyping import Float


def combine_seg3d_det3d_losses(
    seg3d_losses: Mapping[str, Float[torch.Tensor, ""]],
    det3d_losses: Mapping[str, Float[torch.Tensor, ""]],
    segmentation3d_loss_weight: float,
    detection3d_loss_weight: float,
) -> dict[str, Float[torch.Tensor, ""]]:
    """Weight the segmentation and the detection loss and sum them into the step loss.

    Args:
        seg3d_losses: Segmentation losses, ``loss`` with its ``loss_ce`` and ``loss_lovasz``.
        det3d_losses: Detection losses by name, ``loss`` among them.
        segmentation3d_loss_weight: Weight of the segmentation loss.
        detection3d_loss_weight: Weight of the detection loss.

    Returns:
        The segmentation terms, the weighted losses, their sum as ``loss`` and the detection
        losses prefixed with ``det3d_``.
    """
    weighted_seg3d_loss = segmentation3d_loss_weight * seg3d_losses["loss"]
    weighted_det3d_loss = detection3d_loss_weight * det3d_losses["loss"]
    return {
        "seg3d_loss_ce": seg3d_losses["loss_ce"],
        "seg3d_loss_lovasz": seg3d_losses["loss_lovasz"],
        "seg3d_loss": seg3d_losses["loss"],
        "weighted_seg3d_loss": weighted_seg3d_loss,
        "weighted_det3d_loss": weighted_det3d_loss,
        "loss": weighted_det3d_loss + weighted_seg3d_loss,
        **{f"det3d_{name}": value for name, value in det3d_losses.items()},
    }
