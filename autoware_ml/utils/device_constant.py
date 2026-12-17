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

"""Small constant tensors kept on their device, built once per process."""

from __future__ import annotations

import functools

import torch
from jaxtyping import Shaped


# shortcut: 64 entries, a bound on the constants of one process; raise it when more are in use
@functools.lru_cache(maxsize=64)
def _cached_constant(
    key: str, values: tuple, dtype: torch.dtype, device: torch.device
) -> Shaped[torch.Tensor, "..."]:
    """Build a constant tensor once per process, see :func:`device_constant`.

    ``key`` is the repr of ``values``. Equal floats do not share it: 0.0 and -0.0 differ, and so
    do NaN values, which never compare equal.
    """
    # A tensor made in inference mode cannot be saved for backward, so the cache never holds one
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=dtype, device=device)


def device_constant(
    values: tuple, dtype: torch.dtype, device: torch.device
) -> Shaped[torch.Tensor, "..."]:
    """Return a small constant tensor on the device, built once per process and then reused.

    ``torch.tensor(values, device="cuda")`` copies the values from host memory, and that copy
    waits until the GPU has finished all queued work. Called every step, it stalls the CPU each
    time and leaves the GPU idle until the next kernels are launched. A cached constant is copied
    only once.

    Use it where code that runs every step turns fixed values into a tensor, such as a grid
    origin, a grid size or corner offsets. An ``nn.Module`` can keep its own constants in a
    registered buffer instead. Values that change between calls gain nothing from the cache, and
    large tensors do not belong in it.

    Every caller with the same values, dtype and device gets the same tensor, so never modify it
    in place. While TorchScript tracing for ONNX export it builds a fresh tensor, so the constant
    becomes part of the traced graph.

    Example:
        origin = device_constant(self.grid_origin, points.dtype, points.device)
        cells = ((points - origin) / voxel_size).floor()

    Args:
        values: Values of the constant, nested tuples for more than one dimension.
        dtype: Data type of the constant.
        device: Device of the constant.

    Returns:
        The constant on the device, shared by every caller.
    """
    if torch.jit.is_tracing():
        return torch.tensor(values, dtype=dtype, device=device)
    return _cached_constant(repr(values), values, dtype, device)
