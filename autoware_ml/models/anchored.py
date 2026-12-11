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


"""Modules whose anchors come from the data, and the models that hold them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import lightning as L
import numpy as np
import torch
from jaxtyping import Float32

from autoware_ml.datamodule.anchors.base import AnchorRecipe
from autoware_ml.datamodule.data_module import DataModule


class AnchoredMixin:
    """Anchor state of a module whose anchors a recipe derives from the data.

    A head inherits it ahead of ``nn.Module``. The anchors are trained parameters or buffers of
    the head, so checkpoints carry them. A model trained from scratch fills them once from the
    anchor cache, a model loaded from weights keeps the ones the weights hold. Weights load while
    the model is built, before Lightning fills the anchors in ``configure_model``, so the
    ``anchors_ready`` buffer records per module which of the two filled them. A state dict loads
    the anchors and their flag together or none of them. :class:`AnchoredModelMixin` fills the
    modules of a model.
    """

    # Names of the state tensors that load_anchors fills
    anchor_names: ClassVar[tuple[str, ...]]
    anchors_ready: torch.Tensor

    def __init__(self, anchor_recipe: AnchorRecipe) -> None:
        """Initialize the module and its anchor state.

        Args:
            anchor_recipe: Recipe of the anchors.
        """
        super().__init__()
        self.anchor_recipe = anchor_recipe
        self.register_buffer("anchors_ready", torch.tensor(False))
        self.register_load_state_dict_pre_hook(AnchoredMixin.check_whole_anchor_state)

    def load_anchors(self, arrays: Mapping[str, Float32[np.ndarray, "..."]]) -> None:
        """Copy the anchor arrays of the recipe into the module.

        Args:
            arrays: Named anchor arrays of the recipe.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement load_anchors.")

    @torch.no_grad()
    def initialize_anchors(self, arrays: Mapping[str, Float32[np.ndarray, "..."]]) -> None:
        """Fill the anchors and mark them ready.

        Args:
            arrays: Named anchor arrays of the recipe.
        """
        self.load_anchors(arrays)
        self.anchors_ready.fill_(True)

    @staticmethod
    def anchor_tensor(
        arrays: Mapping[str, Float32[np.ndarray, "..."]], key: str, shape: Sequence[int]
    ) -> Float32[torch.Tensor, "..."]:
        """One anchor array of a recipe as a float tensor of the expected shape.

        Args:
            arrays: Named anchor arrays of the recipe.
            key: Name of the array.
            shape: Shape the module expects.

        Returns:
            The array as a float32 tensor.

        Raises:
            ValueError: If the array has another shape.
        """
        array = arrays[key]
        if tuple(array.shape) != tuple(shape):
            raise ValueError(
                f"Anchors {key} have the shape {array.shape}, the module expects {shape}."
            )
        return torch.from_numpy(np.asarray(array, dtype=np.float32))

    def check_whole_anchor_state(self, state_dict: Mapping[str, Any], prefix: str, *_: Any) -> None:
        """Load state dict pre hook, refusing part of the anchors and their flag.

        Args:
            state_dict: State dict handed to ``load_state_dict``, after any key filtering.
            prefix: Key prefix of the module.

        Raises:
            ValueError: If some but not all of ``anchors_ready`` and the anchor tensors are given.
        """
        keys = [prefix + name for name in ("anchors_ready", *self.anchor_names)]
        missing = [key for key in keys if key not in state_dict]
        if 0 < len(missing) < len(keys):
            raise ValueError(
                f"The anchors and anchors_ready load together, the state dict misses {missing}. "
                "An anchor tensor skipped for its shape would stay unfilled behind a ready flag, "
                "and weights without the flag would have their anchors rebuilt."
            )


class AnchoredModelMixin(L.LightningModule):
    """Lightning hooks of a model with anchored modules, filling them from the anchor cache.

    A model whose modules derive anchors from the data inherits it ahead of its base model.
    Lightning calls ``prepare_data`` once per node, after the datamodule built its record tables,
    and ``configure_model`` on every rank before the strategy wraps the model and the weight
    averaging copies it.
    """

    def pending_anchored_modules(self) -> list[AnchoredMixin]:
        """Modules whose anchors are not filled yet, neither from the cache nor from weights."""
        return [
            module
            for module in self.modules()
            if isinstance(module, AnchoredMixin) and not bool(module.anchors_ready)
        ]

    def anchor_datamodule(self) -> DataModule:
        """Datamodule whose splits the anchor recipes read.

        Raises:
            ValueError: If the trainer runs without a DataModule.
        """
        datamodule = self.trainer.datamodule
        if not isinstance(datamodule, DataModule):
            raise ValueError(
                f"{type(self).__name__} derives anchors from the data, so the trainer needs a "
                f"DataModule, got {type(datamodule).__name__}."
            )
        return datamodule

    def prepare_data(self) -> None:
        """Build the anchors the modules still lack into the anchor cache, once per node."""
        super().prepare_data()
        modules = self.pending_anchored_modules()
        if not modules:
            return
        datamodule = self.anchor_datamodule()
        for module in modules:
            module.anchor_recipe.prepare(datamodule)

    def configure_model(self) -> None:
        """Fill the modules that still lack anchors from the anchor cache, on every rank.

        Loaded weights carry their anchors, so their modules are skipped. A resumed run fills them
        from the cache too, the checkpoint restore then overwrites them.
        """
        super().configure_model()
        modules = self.pending_anchored_modules()
        if not modules:
            return
        datamodule = self.anchor_datamodule()
        for module in modules:
            module.initialize_anchors(module.anchor_recipe.load(datamodule))
