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
    """Return a small constant tensor on the device, made once per process outside tracing.

    Building it in every call copies it from the host, and a copy from pageable host memory waits
    for all queued GPU work. A tensor made while TorchScript tracing belongs to that trace, so the
    trace gets a fresh one. torch.export takes the cached tensor.

    Args:
        values: Values of the constant, nested tuples for more than one dimension.
        dtype: Data type of the constant.
        device: Device of the constant.

    Returns:
        The constant on the device. Callers must not modify it in place.
    """
    if torch.jit.is_tracing():
        return torch.tensor(values, dtype=dtype, device=device)
    return _cached_constant(repr(values), values, dtype, device)
