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

"""Anchors a head starts from, filled from the data or from weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float


class Anchors(nn.Module):
    """Anchors of a head, a parameter when they train and a buffer otherwise.

    The anchors start empty. Weights fill them while the model is built, otherwise
    :class:`~autoware_ml.callbacks.anchor_filling.AnchorFilling` fills them from the data before
    training. The ``ready`` buffer records whether they are filled, so checkpoints carry it with
    the anchors. The anchors and their flag load together or not at all.
    """

    anchors: torch.Tensor
    ready: torch.Tensor

    def __init__(self, shape: Sequence[int], trainable: bool) -> None:
        """Initialize the empty anchors.

        Args:
            shape: Shape of the anchors.
            trainable: Whether the anchors train with the head.
        """
        super().__init__()
        anchors = torch.zeros(tuple(shape))
        if trainable:
            self.anchors = nn.Parameter(anchors)
        else:
            self.register_buffer("anchors", anchors)
        self.register_buffer("ready", torch.tensor(False))
        self.register_load_state_dict_pre_hook(Anchors.check_whole_state)

    @torch.no_grad()
    def fill(self, anchors: Float[np.ndarray, "..."]) -> None:
        """Fill the anchors and mark them ready.

        Args:
            anchors: Anchors of the shape of :attr:`anchors`.

        Raises:
            ValueError: If the anchors have another shape.
        """
        if tuple(anchors.shape) != tuple(self.anchors.shape):
            raise ValueError(
                f"The anchors have the shape {tuple(anchors.shape)}, the head expects "
                f"{tuple(self.anchors.shape)}."
            )
        self.anchors.copy_(torch.from_numpy(np.asarray(anchors)))
        self.ready.fill_(True)

    def check_whole_state(self, state_dict: Mapping[str, Any], prefix: str, *_: Any) -> None:
        """Load state dict pre hook, refusing the anchors without their ready flag or the reverse.

        Args:
            state_dict: State dict handed to ``load_state_dict``, after any key filtering.
            prefix: Key prefix of the module.

        Raises:
            ValueError: If only one of ``anchors`` and ``ready`` is given.
        """
        keys = [prefix + "anchors", prefix + "ready"]
        missing = [key for key in keys if key not in state_dict]
        if len(missing) == 1:
            raise ValueError(
                f"The anchors and their ready flag load together, the state dict misses {missing}. "
                "Anchors skipped for their shape would stay empty behind a ready flag, and weights "
                "without the flag would have their anchors rebuilt."
            )


def empty_anchors(module: nn.Module) -> list[str]:
    """Names of the anchor modules of a module that are still empty.

    Args:
        module: Model or head holding anchor modules.

    Returns:
        The module names, in module order.
    """
    return [
        name
        for name, child in module.named_modules()
        if isinstance(child, Anchors) and not bool(child.ready)
    ]
