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

"""Layers that compute in the dtype of their input, for modules that set their dtypes explicitly.

A module casts its input to its compute dtype and every layer follows the input, its fp32
parameters cast to that dtype. Training with autocast off and the ONNX export then run the same
code, the parameter casts export as constant casts. The parameter names are those of the torch
layers, so checkpoints of the torch layers load unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float


def resolve_dtype(name: str) -> torch.dtype:
    """Return the floating dtype of a config name such as ``bfloat16`` or ``float32``.

    Raises:
        ValueError: If the name is no floating torch dtype.
    """
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"{name!r} is no floating torch dtype, e.g. bfloat16 or float32.")
    return dtype


def _in_dtype(
    parameter: Float[torch.Tensor, "..."] | None, input: Float[torch.Tensor, "..."]
) -> Float[torch.Tensor, "..."] | None:
    """Return a parameter in the dtype of the input, itself when it already has it."""
    if parameter is None or parameter.dtype == input.dtype:
        return parameter
    return parameter.to(input.dtype)


class Linear(nn.Linear):
    """``nn.Linear`` computing in the dtype of its input."""

    def forward(
        self, input: Float[torch.Tensor, "*batch in_features"]
    ) -> Float[torch.Tensor, "*batch out_features"]:
        """Apply the layer in the input dtype."""
        return F.linear(input, _in_dtype(self.weight, input), _in_dtype(self.bias, input))


class Conv2d(nn.Conv2d):
    """``nn.Conv2d`` computing in the dtype of its input."""

    def forward(
        self, input: Float[torch.Tensor, "batch_size in_channels height width"]
    ) -> Float[torch.Tensor, "batch_size out_channels out_height out_width"]:
        """Apply the convolution in the input dtype."""
        return self._conv_forward(input, _in_dtype(self.weight, input), _in_dtype(self.bias, input))


class LayerNorm(nn.LayerNorm):
    """``nn.LayerNorm`` returning the dtype of its input, with fp32 statistics."""

    def forward(
        self, input: Float[torch.Tensor, "*batch channels"]
    ) -> Float[torch.Tensor, "*batch channels"]:
        """Normalize in fp32 and cast back to the input dtype."""
        if input.dtype == torch.float32:
            return super().forward(input)
        normalized = F.layer_norm(
            input.float(), self.normalized_shape, self.weight, self.bias, self.eps
        )
        return normalized.to(input.dtype)


class MultiheadAttention(nn.Module):
    """Batch-first multi-head attention computing in the dtype of its inputs.

    ``nn.MultiheadAttention(batch_first=True)`` takes its inputs in the dtype of its parameters
    only, so this layer holds the same parameters under the same names and casts them to the
    dtype of the query. The attention core is ``scaled_dot_product_attention``, a fused kernel in
    training and the MatMul-Softmax-MatMul pattern TensorRT fuses in the export.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        """Initialize the attention as ``nn.MultiheadAttention`` does.

        Args:
            embed_dim: Token dimension.
            num_heads: Number of heads, dividing the token dimension.
            dropout: Dropout on the attention weights in training.

        Raises:
            ValueError: If the heads do not divide the token dimension.
        """
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}.")
        self.num_heads = num_heads
        self.dropout = dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim))
        self.out_proj = Linear(embed_dim, embed_dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def _heads(
        self, tokens: Float[torch.Tensor, "batch_size length channels"]
    ) -> Float[torch.Tensor, "batch_size num_heads length head_channels"]:
        """Split ``(B, L, C)`` into ``(B, H, L, C / H)``."""
        return tokens.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def forward(
        self,
        query: Float[torch.Tensor, "batch_size num_queries channels"],
        key: Float[torch.Tensor, "batch_size num_keys channels"],
        value: Float[torch.Tensor, "batch_size num_keys channels"],
        attn_mask: Bool[torch.Tensor, "num_queries num_keys"] | None = None,
        key_padding_mask: Bool[torch.Tensor, "batch_size num_keys"] | None = None,
    ) -> Float[torch.Tensor, "batch_size num_queries channels"]:
        """Attend in the query dtype.

        Args:
            query: Query tokens.
            key: Key tokens.
            value: Value tokens.
            attn_mask: Optional mask ``(N, K)``, True blocks a query from a key.
            key_padding_mask: Optional mask ``(B, K)``, True hides a key from its row.

        Returns:
            The attended tokens ``(B, N, C)``.
        """
        dtype = query.dtype
        weight_q, weight_k, weight_v = self.in_proj_weight.to(dtype).chunk(3)
        bias_q, bias_k, bias_v = self.in_proj_bias.to(dtype).chunk(3)
        # The attention takes the keys a query may read, the masks name the hidden ones
        allowed = None if attn_mask is None else ~attn_mask
        if key_padding_mask is not None:
            visible = ~key_padding_mask[:, None, None, :]
            allowed = visible if allowed is None else allowed & visible
        attended = F.scaled_dot_product_attention(
            self._heads(F.linear(query, weight_q, bias_q)),
            self._heads(F.linear(key, weight_k, bias_k)),
            self._heads(F.linear(value, weight_v, bias_v)),
            attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(attended.transpose(1, 2).flatten(2))
