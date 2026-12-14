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

"""Anchors a head derives from a split of the data, cached like the record tables."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Float, Float32

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.datamodule.base_dataset import BaseDataset
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.tasks import TaskType

logger = logging.getLogger(__name__)


class AnchorBase(nn.Module):
    """Anchors a head derives from one split of the data, the training split by default.

    A head takes its anchors as a submodule and reads the ``anchors`` tensor, a parameter when
    they train and a buffer otherwise, so checkpoints carry them either way. The base model
    builds the anchors that are still empty into the cache once per node before training, keyed
    by the anchor settings, the split and its data, and fills them on every rank. Weights load
    while the model is built, before the fill, so the ``ready`` buffer records whether the weights
    filled the anchors. The anchors and their flag load together or not at all. A subclass
    implements :meth:`hash_repr` and :meth:`build`.
    """

    name: ClassVar[str]
    task_types: ClassVar[tuple[TaskType, ...]]
    anchors: torch.Tensor
    ready: torch.Tensor

    def __init__(
        self,
        cache_path: str,
        shape: Sequence[int],
        trainable: bool,
        split: SplitType = SplitType.TRAIN,
    ) -> None:
        """Initialize the empty anchors.

        Args:
            cache_path: Directory of the cached anchors.
            shape: Shape of the anchors.
            trainable: Whether the anchors train with the head.
            split: Split whose data the anchors are derived from.
        """
        super().__init__()
        self.cache_path = Path(cache_path)
        self.split = SplitType(split)
        anchors = torch.zeros(tuple(shape))
        if trainable:
            self.anchors = nn.Parameter(anchors)
        else:
            self.register_buffer("anchors", anchors)
        self.register_buffer("ready", torch.tensor(False))
        self.register_load_state_dict_pre_hook(AnchorBase.check_whole_state)

    def hash_repr(self) -> str:
        """Canonical text of the anchor settings, part of the cache key."""
        raise NotImplementedError(f"{type(self).__name__} must implement hash_repr.")

    def build(
        self, datasets: Sequence[tuple[BaseDatabase, BaseDataset]]
    ) -> Float[np.ndarray, "..."]:
        """Derive the anchors from the datasets of the split.

        Args:
            datasets: Database and bound dataset of every source building the tasks the anchors
                read.

        Returns:
            The anchors, of the shape of :attr:`anchors`.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement build.")

    def datasets(self, datamodule: DataModule) -> list[tuple[BaseDatabase, BaseDataset]]:
        """Database and bound dataset of every source of the split building the anchor tasks.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            The pairs in source order.

        Raises:
            ValueError: If no dataset of the split builds every task the anchors read.
        """
        selected = [
            (database, dataset)
            for database, dataset in datamodule.split_datasets(self.split)
            if all(task_type in dataset.dataset_tasks for task_type in self.task_types)
        ]
        if not selected:
            raise ValueError(
                f"No {self.split.value} dataset builds the {[str(task) for task in self.task_types]} "
                f"tasks the {self.name} anchors read."
            )
        return selected

    def cache_file(self, datamodule: DataModule) -> Path:
        """Cache file of the anchors on their split.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            ``<cache_path>/<name>_<hash>.npy``, the hash over the anchor settings, the split, the
            splitter, and every database with the settings of the tasks the anchors read.
        """
        data = "; ".join(
            database.database_hash
            + ": "
            + ", ".join(
                f"{task_type}={dataset.dataset_tasks[task_type].hash_repr()}"
                for task_type in self.task_types
            )
            for database, dataset in self.datasets(datamodule)
        )
        key = f"{self.hash_repr()} | {self.split.value} | {datamodule.splitter} | {data}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_path / f"{self.name}_{digest}.npy"

    def prepare(self, datamodule: DataModule) -> None:
        """Build the anchors into the cache unless they are there.

        Args:
            datamodule: Datamodule serving the split.
        """
        path = self.cache_file(datamodule)
        if path.exists():
            logger.info(f"Anchors {path} already exist, skip building them")
            return
        anchors = np.asarray(self.build(self.datasets(datamodule)), dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Renamed into place, so a concurrent reader never sees a partial file. A plain exclusive
        # open keeps the umask permissions of the record tables.
        partial_path = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.partial")
        with open(partial_path, "xb") as partial_file:
            np.save(partial_file, anchors)
        os.replace(partial_path, path)
        logger.info(f"Saved anchors {anchors.shape} to {path}")

    def load(self, datamodule: DataModule) -> Float32[np.ndarray, "..."]:
        """Read the cached anchors.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            The anchors.

        Raises:
            FileNotFoundError: If the anchors were not built.
        """
        path = self.cache_file(datamodule)
        if not path.exists():
            raise FileNotFoundError(f"No anchors at {path}, the model builds them in prepare_data.")
        return np.load(path)

    @torch.no_grad()
    def fill(self, datamodule: DataModule) -> None:
        """Fill the anchors from the cache and mark them ready.

        Args:
            datamodule: Datamodule serving the split.

        Raises:
            ValueError: If the cached anchors have another shape.
        """
        anchors = self.load(datamodule)
        if tuple(anchors.shape) != tuple(self.anchors.shape):
            raise ValueError(
                f"The {self.name} anchors have the shape {anchors.shape}, the head expects "
                f"{tuple(self.anchors.shape)}."
            )
        self.anchors.copy_(torch.from_numpy(anchors))
        self.ready.fill_(True)

    def check_whole_state(self, state_dict: Mapping[str, Any], prefix: str, *_: Any) -> None:
        """Load state dict pre hook, refusing the anchors without their ready flag or the reverse.

        Args:
            state_dict: State dict handed to ``load_state_dict``, after any key filtering.
            prefix: Key prefix of the module.

        Raises:
            ValueError: If only one of ``anchors`` and ``ready`` is given.
        """
        keys = [prefix + "anchors", prefix + "ready"]
        missing = [key for key in keys if key not in state_dict]
        if len(missing) == 1:
            raise ValueError(
                f"The anchors and their ready flag load together, the state dict misses {missing}. "
                "Anchors skipped for their shape would stay empty behind a ready flag, and weights "
                "without the flag would have their anchors rebuilt."
            )
