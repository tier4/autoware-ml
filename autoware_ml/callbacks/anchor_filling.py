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

"""Fill the empty anchors of a model from the datasets of a split before training."""

from __future__ import annotations

import hashlib
import itertools
import logging
import os
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, WeightAveraging
from lightning.pytorch.trainer.states import TrainerFn

from autoware_ml.anchors.anchor_builder import AnchorBuilder
from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.datamodule.base_dataset import BaseDataset
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.models.common.anchors import Anchors
from autoware_ml.types.dataset import SplitType

logger = logging.getLogger(__name__)


class AnchorFilling(Callback):
    """Build the anchors the model still lacks from a split, cache them and fill the model.

    Lightning calls :meth:`setup` after the datamodule bound its datasets and before it
    configures, restores and wraps the model, so every rank fills the same anchors before
    training. A weight averaging callback copies the model in its own setup, so it comes after
    this one. Anchors filled by weights are left alone, and a resumed run takes its anchors from
    the checkpoint. The anchors are cached under ``cache_path``, keyed by the builder settings,
    the split, the splitter, and every database with the settings of the dataset tasks the
    builder reads, and built on the first rank of every node only.
    """

    def __init__(
        self,
        cache_path: str,
        builders: Mapping[str, AnchorBuilder],
        split: SplitType = SplitType.TRAIN,
        resume_checkpoint: str | None = None,
    ) -> None:
        """Initialize the callback.

        Args:
            cache_path: Directory of the cached anchors.
            builders: Builder of every anchor module of the model, by its module path, such as
                ``bbox_head.instance_bank.anchor``.
            split: Split whose datasets the anchors are derived from.
            resume_checkpoint: Checkpoint the run resumes from, None for a new run.
        """
        self.cache_path = Path(cache_path)
        self.builders = dict(builders)
        self.split = SplitType(split)
        self.resume_checkpoint = resume_checkpoint

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Fill every anchor module of the model that is still empty.

        Args:
            trainer: Trainer running the model.
            pl_module: Model holding the anchor modules.
            stage: Stage being set up, anchors are filled for fitting only.

        Raises:
            ValueError: If a weight averaging callback comes first, or the trainer runs without a
                DataModule.
            TypeError: If a module path does not name an Anchors module.
        """
        if stage != TrainerFn.FITTING:
            return
        earlier = itertools.takewhile(lambda callback: callback is not self, trainer.callbacks)
        averaging = [
            type(callback).__name__ for callback in earlier if isinstance(callback, WeightAveraging)
        ]
        if averaging:
            raise ValueError(
                f"{averaging} copy the model before {type(self).__name__} fills its anchors, list "
                "them after it."
            )
        # A resumed run restores the anchors from its checkpoint after this hook
        if self.resume_checkpoint is not None:
            if trainer.local_rank == 0:
                logger.info(
                    f"The anchors of {list(self.builders)} come from the resumed checkpoint "
                    f"{self.resume_checkpoint}, skip building them"
                )
            return
        pending = []
        for path, builder in self.builders.items():
            anchors = pl_module.get_submodule(path)
            if not isinstance(anchors, Anchors):
                raise TypeError(f"{path} is a {type(anchors).__name__}, not an Anchors module.")
            if not bool(anchors.ready):
                pending.append((anchors, builder))
            elif trainer.local_rank == 0:
                logger.info(f"The {path} anchors are already filled by weights, skip building them")
        if not pending:
            return
        datamodule = trainer.datamodule
        if not isinstance(datamodule, DataModule):
            raise ValueError(
                "The anchors are derived from the data, so the trainer needs a DataModule, got "
                f"{type(datamodule).__name__}."
            )
        for anchors, builder in pending:
            sources = self.sources(datamodule, builder)
            cache_file = self.cache_file(datamodule, builder, sources)
            if trainer.local_rank == 0:
                self.prepare(cache_file, builder, [dataset for _, dataset in sources])
            trainer.strategy.barrier()
            if trainer.local_rank == 0:
                logger.info(f"Loading the {builder.name} anchors from {cache_file}")
            anchors.fill(np.load(cache_file))

    def sources(
        self, datamodule: DataModule, builder: AnchorBuilder
    ) -> list[tuple[BaseDatabase, BaseDataset]]:
        """Database and bound dataset of every source of the split with the builder tasks.

        Args:
            datamodule: Datamodule serving the split.
            builder: Builder of the anchors.

        Returns:
            The pairs in source order.

        Raises:
            ValueError: If no dataset of the split has every dataset task the builder reads.
        """
        selected = [
            (database, dataset)
            for database, dataset in datamodule.split_datasets(self.split)
            if all(task_type in dataset.dataset_tasks for task_type in builder.task_types)
        ]
        if not selected:
            raise ValueError(
                f"No {self.split.value} dataset has the "
                f"{[str(task) for task in builder.task_types]} tasks the {builder.name} anchors "
                "read."
            )
        return selected

    def cache_file(
        self,
        datamodule: DataModule,
        builder: AnchorBuilder,
        sources: list[tuple[BaseDatabase, BaseDataset]],
    ) -> Path:
        """Cache file of the anchors of a builder.

        Args:
            datamodule: Datamodule serving the split.
            builder: Builder of the anchors.
            sources: Database and bound dataset of every source the builder reads.

        Returns:
            ``<cache_path>/<name>_<hash>.npy``, the hash over the builder settings, the split,
            the splitter, and every database with the settings of the tasks the builder reads.
        """
        data = "; ".join(
            database.database_hash
            + ": "
            + ", ".join(
                f"{task_type}={dataset.dataset_tasks[task_type].hash_repr()}"
                for task_type in builder.task_types
            )
            for database, dataset in sources
        )
        key = f"{builder.hash_repr()} | {self.split.value} | {datamodule.splitter} | {data}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_path / f"{builder.name}_{digest}.npy"

    @staticmethod
    def prepare(cache_file: Path, builder: AnchorBuilder, datasets: list[BaseDataset]) -> None:
        """Build the anchors into the cache unless they are there.

        Args:
            cache_file: Cache file of the anchors.
            builder: Builder of the anchors.
            datasets: Bound datasets the builder reads.
        """
        if cache_file.exists():
            logger.info(f"Anchors {cache_file} already exist, skip building them")
            return
        logger.info(f"Building the {builder.name} anchors into {cache_file}")
        anchors = np.asarray(builder.build(datasets), dtype=np.float32)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        # Renamed into place, so a concurrent reader never sees a partial file. A plain exclusive
        # open keeps the umask permissions of the record tables.
        partial_file = cache_file.with_name(f"{cache_file.stem}.{uuid.uuid4().hex}.partial")
        with open(partial_file, "xb") as file:
            np.save(file, anchors)
        os.replace(partial_file, cache_file)
        logger.info(f"Saved anchors {anchors.shape} to {cache_file}")
