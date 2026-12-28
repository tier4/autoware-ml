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

"""Small layers shared by the Sparse4D blocks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from jaxtyping import Float


def rotate_2d(
    vectors: Float[torch.Tensor, "batch_size num_vectors 2"],
    linear: Float[torch.Tensor, "batch_size 2 2"],
) -> Float[torch.Tensor, "batch_size num_vectors 2"]:
    """``vectors @ linear.T`` per sample, exact under TF32 as products and a sum."""
    return (vectors.unsqueeze(-2) * linear[:, None]).sum(-1)


def linear_relu_ln(
    embed_dims: int, in_loops: int, out_loops: int, input_dims: int
) -> Sequence[nn.Module]:
    """Stack ``Linear + ReLU`` blocks terminated by LayerNorm per outer loop."""
    layers: list[nn.Module] = []
    current_dims = input_dims
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.append(nn.Linear(current_dims, embed_dims))
            layers.append(nn.ReLU(inplace=True))
            current_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers
