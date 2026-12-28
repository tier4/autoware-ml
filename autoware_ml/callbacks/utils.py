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

"""Helpers shared by the callbacks."""

from __future__ import annotations

import itertools

from lightning.pytorch import Callback, Trainer
from lightning.pytorch.strategies import DeepSpeedStrategy, FSDPStrategy, ModelParallelStrategy

# Strategies that keep only a shard of the parameters and gradients on each rank
SHARDED_STRATEGIES = (DeepSpeedStrategy, FSDPStrategy, ModelParallelStrategy)


def callbacks_before(trainer: Trainer, callback: Callback) -> list[Callback]:
    """List the callbacks whose hooks the trainer runs before those of the given one.

    Args:
        trainer: The trainer.
        callback: One of the callbacks of the trainer.

    Returns:
        The callbacks listed before it, in order.
    """
    return list(itertools.takewhile(lambda other: other is not callback, trainer.callbacks))
