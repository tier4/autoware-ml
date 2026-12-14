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

"""The device a deployed model runs on."""

from __future__ import annotations

import torch


def pinned_cuda_device(device: str | torch.device) -> torch.device:
    """Return ``device`` as a CUDA device with its index fixed.

    torch resolves a bare ``"cuda"`` to the current device on every use, so whoever has to stay
    on one device, as a TensorRT engine and a latency measurement do, fixes the index once.

    Args:
        device: A CUDA device; ``"cuda"`` is the current device at the call.

    Returns:
        The device with an index.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Expected a CUDA device, got {device}.")
    if device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device
