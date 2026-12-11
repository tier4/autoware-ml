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

"""Anchors the heads derive from a split of the data, cached like the record tables."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
from jaxtyping import Float, Float32

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.datamodule.base_dataset import BaseDataset
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.tasks import TaskType

logger = logging.getLogger(__name__)


class AnchorRecipe:
    """Anchors a head derives from one split of the data, the training split by default.

    The model builds missing anchors into the cache before training, keyed by the recipe, the
    split and its data, and fills its heads from there. A checkpoint carries the anchors of its
    heads. A recipe implements :meth:`hash_repr` and :meth:`build`, the cache calls both.
    """

    name: ClassVar[str]
    task_types: ClassVar[tuple[TaskType, ...]]

    def __init__(self, cache_path: str, split: SplitType = SplitType.TRAIN) -> None:
        """Initialize the recipe.

        Args:
            cache_path: Directory of the cached anchors.
            split: Split whose data the anchors are derived from.
        """
        self.cache_path = Path(cache_path)
        self.split = SplitType(split)

    def hash_repr(self) -> str:
        """Canonical text of the recipe settings, part of the cache key."""
        raise NotImplementedError(f"{type(self).__name__} must implement hash_repr.")

    def build(
        self, datasets: Sequence[tuple[BaseDatabase, BaseDataset]]
    ) -> dict[str, Float[np.ndarray, "..."]]:
        """Derive the anchors from the datasets of the split.

        Args:
            datasets: Database and bound dataset of every source building the tasks of the recipe.

        Returns:
            Named anchor arrays.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement build.")

    def datasets(self, datamodule: DataModule) -> list[tuple[BaseDatabase, BaseDataset]]:
        """Database and bound dataset of every source of the split building the recipe tasks.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            The pairs in source order.

        Raises:
            ValueError: If no dataset of the split builds every task of the recipe.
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
        """Cache file of the anchors of the recipe on its split.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            ``<cache_path>/<name>_<hash>.npz``, the hash over the recipe, the split, the splitter,
            and every database with the settings of the tasks the recipe reads.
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
        return self.cache_path / f"{self.name}_{digest}.npz"

    def prepare(self, datamodule: DataModule) -> None:
        """Build the anchors into the cache unless they are there.

        Args:
            datamodule: Datamodule serving the split.
        """
        path = self.cache_file(datamodule)
        if path.exists():
            logger.info(f"Anchors {path} already exist, skip building them")
            return
        arrays = self.build(self.datasets(datamodule))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Renamed into place, so a concurrent reader never sees a partial file
        float_arrays = {key: value.astype(np.float32) for key, value in arrays.items()}
        # A plain exclusive open keeps the umask permissions of the record tables
        partial_path = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.partial")
        with open(partial_path, "xb") as partial_file:
            np.savez(partial_file, **float_arrays)
        os.replace(partial_path, path)
        logger.info(f"Saved anchors {[value.shape for value in arrays.values()]} to {path}")

    def load(self, datamodule: DataModule) -> dict[str, Float32[np.ndarray, "..."]]:
        """Read the cached anchors.

        Args:
            datamodule: Datamodule serving the split.

        Returns:
            Named anchor arrays.

        Raises:
            FileNotFoundError: If the anchors were not built.
        """
        path = self.cache_file(datamodule)
        if not path.exists():
            raise FileNotFoundError(f"No anchors at {path}, the model builds them in prepare_data.")
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
