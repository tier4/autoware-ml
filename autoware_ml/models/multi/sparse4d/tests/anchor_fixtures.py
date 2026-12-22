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


"""Anchors given up front, for the tests of the heads."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float

from autoware_ml.models.common.anchors import Anchors


class FixedAnchor(Anchors):
    """Empty anchors that know the values they are filled with."""

    def __init__(self, anchors: Float[np.ndarray, "..."], trainable: bool = True) -> None:
        """Initialize the empty anchors.

        Args:
            anchors: The anchors :func:`fill_anchors` fills them with.
            trainable: Whether the anchors train with the head.
        """
        super().__init__(np.shape(anchors), trainable)
        self.fixed = np.asarray(anchors, dtype=np.float32)


@torch.no_grad()
def fill_anchors(module: nn.Module) -> nn.Module:
    """Fill every fixed anchor module, as the anchor filling callback does before training.

    Args:
        module: Head or model holding fixed anchors.

    Returns:
        The same module.
    """
    for child in module.modules():
        if isinstance(child, FixedAnchor):
            child.fill(child.fixed)
    return module
