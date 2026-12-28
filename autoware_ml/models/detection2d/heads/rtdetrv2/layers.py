# Copyright (c) 2023 lyuwenyu. All Rights Reserved.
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

"""Blocks of the RT-DETRv2 head, ported from the official code (lyuwenyu/RT-DETR@df2a96c):
rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py.

:class:`RTDETRv2MLP` is the prediction block of the query selection and the refinement decoder,
and :class:`RTDETRv2MemoryProjection` the token projection of the query selection.
"""

from __future__ import annotations

from jaxtyping import Float
import torch.nn as nn
from torch import Tensor


class RTDETRv2MLP(nn.Module):
    """Linear layers with a ReLU between each two, the official ``MLP``."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        """Initialize the MLP.

        Args:
            input_dim: Input dimension.
            hidden_dim: Output dimension of every layer but the last.
            output_dim: Output dimension.
            num_layers: Number of linear layers.
        """
        super().__init__()
        dims = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim, *dims], [*dims, output_dim])
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Float[Tensor, "*batch input_dim"]) -> Float[Tensor, "*batch output_dim"]:
        """Apply the layers.

        Args:
            x: Input features.

        Returns:
            Output features.
        """
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return self.layers[-1](x)


class RTDETRv2MemoryProjection(nn.Module):
    """Linear projection and layer norm of the memory tokens, the official ``enc_output``."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize the projection.

        Args:
            hidden_dim: Token dimension, kept by the projection.
        """
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Float[Tensor, "*batch hidden_dim"]) -> Float[Tensor, "*batch hidden_dim"]:
        """Project and normalize the tokens.

        Args:
            x: Encoder tokens.

        Returns:
            The projected and normalized tokens.
        """
        return self.norm(self.proj(x))
