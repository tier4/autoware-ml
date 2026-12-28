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

"""Lookups on the precision plugin of a trainer, shared by the callbacks that read it."""

from __future__ import annotations

from lightning.pytorch import Trainer
from lightning.pytorch.plugins.precision import FSDPPrecision, MixedPrecision
import torch


def grad_scaler_of(trainer: Trainer) -> torch.amp.GradScaler | None:
    """Return the trainer's gradient scaler.

    Args:
        trainer: The running trainer.

    Returns:
        The scaler, or ``None`` when the precision plugin has none, as in ``bf16-mixed``
        and ``32-true`` training.
    """
    plugin = trainer.precision_plugin
    if not isinstance(plugin, MixedPrecision | FSDPPrecision):
        return None
    return plugin.scaler
