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

"""Dataloader configuration and the datamodule shared by every task."""

import logging
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import lightning as L
from torch.utils.data import DataLoader

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.datamodule.base_dataset import ConcatDataset
from autoware_ml.datamodule.samplers import (
    DistributedWeightedRandomSampler,
    FrameSamplingConfig,
    compute_frame_sampling_weights,
)
from autoware_ml.datamodule.sources import DatasetSource, split_database_records
from autoware_ml.datamodule.splitters.splitter_interface import SplitterInterface
from autoware_ml.resume.data_loader import (
    ResumableDataLoader,
    ResumableDistributedSampler,
    ResumableTrainLoaderMixin,
)
from autoware_ml.datamodule.training_split import TrainingSplit
from autoware_ml.types.dataset import SplitType

logger = logging.getLogger(__name__)

# Splits every Lightning stage reads
STAGE_SPLITS: dict[str | None, tuple[SplitType, ...]] = {
    None: (SplitType.TRAIN, SplitType.VAL, SplitType.TEST, SplitType.PREDICT),
    "fit": (SplitType.TRAIN, SplitType.VAL),
    "validate": (SplitType.VAL,),
    "test": (SplitType.TEST,),
    "predict": (SplitType.PREDICT,),
}

# Split of the scenario lists every datamodule split reads its records from. Prediction runs
# on the scenarios of the test split.
_RECORD_SPLIT = {
    SplitType.TRAIN: SplitType.TRAIN,
    SplitType.VAL: SplitType.VAL,
    SplitType.TEST: SplitType.TEST,
    SplitType.PREDICT: SplitType.TEST,
}


@dataclass
class DataLoaderConfig:
    """Store configuration values for one dataloader.

    Attributes:
        batch_size: Number of samples per batch.
        num_workers: Number of worker processes used by the dataloader.
        pin_memory: Whether to pin host memory before device transfer.
        persistent_workers: Whether worker processes stay alive across epochs.
        shuffle: Whether the dataloader shuffles samples.
        drop_last: Whether to drop the final incomplete batch.
        stream_consistent_augmentation: Whether a streaming datamodule augments every frame of
            a stream alike, with one draw per stream and epoch, instead of every frame on its
            own. It only shares the draws between frames: whether the cameras of a frame
            share one is an option of the image transform, see ``per_camera_augmentation`` of
            ``ResizeCropFlipRotImage``.
        scene_split_num: Number of consecutive streams, their lengths differing by at most one,
            a streaming datamodule splits every scene into, 1 streams whole scenes.
    """

    batch_size: int = 1
    num_workers: int = 1
    pin_memory: bool = False
    persistent_workers: bool = False
    shuffle: bool = False
    drop_last: bool = False
    stream_consistent_augmentation: bool = False
    scene_split_num: int = 1

    def to_dataloader_kwargs(self) -> dict[str, Any]:
        """Convert to keyword arguments accepted by ``DataLoader``.

        Returns:
            Dictionary of DataLoader constructor keyword arguments.
        """
        return {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers and self.num_workers > 0,
            "drop_last": self.drop_last,
        }


class DataModule(ResumableTrainLoaderMixin, L.LightningDataModule):
    """LightningDataModule shared by every task and database.

    Every dataset source names a database and the dataset of each split it serves. A split is
    served by the sources declaring a dataset for it, concatenated in declaration order, and
    the repeat of a source sets its share of the training epoch. Preparation builds the record
    table of each database once. Setup splits each table by its scenario lists and binds the
    dataset of every source to the records of its database.
    """

    # Whether the datamodule streams the frames of a scene in time order
    streams_scenes: ClassVar[bool] = False

    def __init__(
        self,
        splitter: SplitterInterface,
        sources: Mapping[str, DatasetSource],
        train_dataloader: DataLoaderConfig | None,
        validation_dataloader: DataLoaderConfig | None,
        test_dataloader: DataLoaderConfig | None,
        predict_dataloader: DataLoaderConfig | None,
        train_frame_sampling: FrameSamplingConfig | None,
        resumable_train_sampler: bool = False,
        allow_resume_layout_change: bool = False,
    ) -> None:
        """
        Initialize the datamodule.

        Args:
          splitter: Splitter assigning the records of a database to its splits.
          sources: Dataset sources by name, in the order their samples are concatenated.
          train_dataloader: Dataloader settings of the training split.
          validation_dataloader: Dataloader settings of the validation split.
          test_dataloader: Dataloader settings of the test split.
          predict_dataloader: Dataloader settings of the predict split.
          train_frame_sampling: Repeat factor sampling of the training split, None when its
            samples are drawn uniformly.
          resumable_train_sampler: Serve the training split through a sampler whose position
            is saved in the checkpoint, so a resumed run continues mid-epoch instead of
            restarting it (see ``autoware_ml/resume/data_loader.py``). Off by default.
          allow_resume_layout_change: Let a resumed run use another number of GPUs, batch size
            or gradient accumulation than the checkpoint. Not recommended: changing the global
            batch changes the optimization. Off by default, such a resume fails.

        Raises:
          ValueError: If there is no source, if a database serves the frames between its key
            frames without the scenes being streamed, since such frames carry no annotations, or
            if a source serves cameras from such a database, whose frames between key frames hold
            no camera frames.
        """
        super().__init__()

        self.splitter = splitter
        if not len(sources):
            raise ValueError("The datamodule needs at least one dataset source.")

        self.sources: dict[str, DatasetSource] = dict(sources)
        for database in self.databases():
            if database.serves_non_key_frames and not self.streams_scenes:
                raise ValueError(
                    f"Database {database.version} serves the frames between its key frames, "
                    "which carry no annotations and only feed a stream. Serve it with the "
                    "streaming datamodule."
                )
        for name, source in self.sources.items():
            if source.database.serves_non_key_frames and any(
                dataset.serves_cameras for dataset in source.datasets.values()
            ):
                raise ValueError(
                    f"Source {name} serves cameras from database {source.database.version}, "
                    "whose frames between key frames hold no camera frames."
                )
        self.datasets: dict[SplitType, ConcatDataset] = {}
        self.train_dataloader_config = train_dataloader
        self.validation_dataloader_config = validation_dataloader
        self.test_dataloader_config = test_dataloader
        self.predict_dataloader_config = predict_dataloader
        self.train_frame_sampling = train_frame_sampling
        self.resumable_train_sampler = resumable_train_sampler
        self.allow_resume_layout_change = allow_resume_layout_change

    def serves_non_key_frames(self, stage: str) -> bool:
        """
        Whether a split of a stage reads a database serving the frames between its key frames.

        Args:
          stage: Lightning stage, one of fit, validate, test or predict.

        Returns:
          bool: True when the stage streams frames that carry no annotations.
        """
        return any(
            source.database.serves_non_key_frames
            for split in STAGE_SPLITS[stage]
            for source in self.split_sources(split).values()
        )

    def databases(self) -> Sequence[BaseDatabase]:
        """
        Every distinct database of every source, in declaration order.

        Returns:
          Sequence[BaseDatabase]: Databases the datamodule reads, one per database hash.
        """
        databases: dict[str, BaseDatabase] = {}
        for source in self.sources.values():
            databases.setdefault(source.database.database_hash, source.database)
        return tuple(databases.values())

    def split_sources(self, split: SplitType) -> Mapping[str, DatasetSource]:
        """
        Sources serving one split, in declaration order.

        Args:
          split: Split asked for.

        Returns:
          Mapping[str, DatasetSource]: The sources declaring a dataset for the split, by name.
        """
        return {
            name: source
            for name, source in self.sources.items()
            if source.dataset(split) is not None
        }

    def setup(self, stage: str | None = None) -> None:
        """Build the dataset of every split the stage needs, see :meth:`setup_splits`.

        Args:
            stage: Lightning stage, one of None, fit, validate, test or predict.
        """
        self.setup_splits(STAGE_SPLITS[stage])

    def setup_splits(self, splits: Sequence[SplitType]) -> None:
        """Build the dataset of every given split.

        Each database of a split is read and split once. Every source of the split binds a copy
        of its dataset to the records of its database, and the bound datasets are concatenated
        in declaration order.

        Args:
            splits: Splits to build.

        Raises:
            ValueError: If a split is served by sources but holds no record. Lightning runs on
                an empty split without failing: an empty validation split skips validation, and
                the checkpoint callbacks save after validation only, so a training run would
                end without a checkpoint, and a test on an empty split returns nothing. The run
                stops here instead, naming the sources to fix. Also if a database serving the
                frames between its key frames serves the training or validation split, whose
                frames are all annotated.
        """
        split_records: dict[str, Mapping[SplitType, Any]] = {}
        for split in splits:
            sources = self.split_sources(split)
            if split in (SplitType.TRAIN, SplitType.VAL):
                unlabelled = [
                    name
                    for name, source in sources.items()
                    if source.database.serves_non_key_frames
                ]
                if unlabelled:
                    raise ValueError(
                        f"Sources {unlabelled} serve the frames between key frames to split "
                        f"{split}. Models train and validate on annotated frames only, such a "
                        "database serves the test and predict splits."
                    )
            if not sources:
                logger.info(f"No dataset source serves split {split}, skipping it.")
                continue

            datasets = []
            repeats = []
            record_counts: dict[str, int] = {}
            for name, source in sources.items():
                database = source.database
                if database.database_hash not in split_records:
                    logger.info(f"Splitting the records of database {database.version}...")
                    split_records[database.database_hash] = split_database_records(
                        database, self.splitter
                    )
                records = split_records[database.database_hash][_RECORD_SPLIT[split]]
                record_counts[name] = len(records)
                repeat = source.repeat if split == SplitType.TRAIN else 1
                dataset = source.dataset(split)
                bound = dataset.bind(records)
                logger.info(
                    f"Source {name} serves {len(records)} records of database "
                    f"{database.version} to split {split}, det3d {bound.det3d_supervised}, "
                    f"seg3d {bound.seg3d_supervised}, repeated {repeat} times."
                )
                datasets.append(bound)
                repeats.append(repeat)

            if sum(record_counts.values()) == 0:
                raise ValueError(
                    f"Split {split.value} holds no record: "
                    + ", ".join(
                        f"source {name} serves {count} records of database "
                        f"{sources[name].database.version}"
                        for name, count in record_counts.items()
                    )
                    + ". Give the scenarios of these databases scenes in this split."
                )
            self.datasets[split] = ConcatDataset(datasets=datasets, repeats=repeats)
            logger.info(f"Split {split} serves {len(self.datasets[split])} samples.")

    def training_split(self) -> TrainingSplit:
        """
        Box supervised training sources, the data the anchor recipes of a model read.

        Returns:
          TrainingSplit: The sources and the splitter of their records.
        """
        sources = [
            source
            for source in self.split_sources(SplitType.TRAIN).values()
            if source.train_dataset.det3d_supervised
        ]
        return TrainingSplit(sources, self.splitter)

    def prepare_data(self) -> None:
        """
        Build the record table of every database that has no cache yet.

        Lightning calls this in a single process of the main node.
        """
        logger.info("Preparing the record tables of every database...")
        for database in self.databases():
            database.process_scenario_records()
        logger.info("Finished preparing the record tables.")

    def build_dataloader(self, split: SplitType, config: DataLoaderConfig | None) -> DataLoader:
        """
        Build the dataloader of one split.

        Args:
          split: Split the dataloader serves.
          config: Dataloader settings of the split.

        Returns:
          DataLoader: Dataloader over the concatenated sources of the split.

        Raises:
          ValueError: If the split has no dataset or no dataloader settings, if frame
            sampling is on while the training dataloader shuffles, or if the settings split
            scenes, which only the streaming datamodule does.
        """
        dataset = self.datasets.get(split)
        if dataset is None:
            raise ValueError(
                f"Split {split} has no dataset. Declare a source serving it and call setup()."
            )
        if config is None:
            raise ValueError(f"Split {split} has no dataloader settings.")
        if config.stream_consistent_augmentation:
            raise ValueError(
                f"Split {split} sets stream_consistent_augmentation, which only the streaming "
                "datamodule reads. Compose "
                "/datamodule/streaming@datamodule: default_streaming_datamodule."
            )
        if config.scene_split_num != 1:
            raise ValueError(
                f"Split {split} sets scene_split_num, which only the streaming datamodule "
                "reads. Compose /datamodule/streaming@datamodule: default_streaming_datamodule."
            )

        if split == SplitType.TRAIN and self.resumable_train_sampler:
            return self._build_resumable_train_dataloader(dataset, config)
        kwargs = config.to_dataloader_kwargs()
        if split == SplitType.TRAIN and self.train_frame_sampling is not None:
            if config.shuffle:
                raise ValueError(
                    "The training dataloader cannot shuffle when frame sampling is on, the "
                    "weighted sampler draws the order. Set shuffle to false."
                )
            weights = compute_frame_sampling_weights(dataset, self.train_frame_sampling)
            kwargs["sampler"] = DistributedWeightedRandomSampler(
                dataset,
                weights,
                seed=self.train_frame_sampling.seed,
                drop_last=config.drop_last,
            )
        return DataLoader(dataset=dataset, collate_fn=dataset.collate_fn, **kwargs)

    def _build_resumable_train_dataloader(
        self, dataset: ConcatDataset, config: DataLoaderConfig
    ) -> ResumableDataLoader:
        """
        Build the training dataloader around the resumable sampler.

        The sampler partitions the epoch across ranks itself and draws the same order the
        default loader would (shuffled, or weighted when frame sampling is on), and its
        position goes into the checkpoint through :meth:`state_dict`.

        Args:
          dataset: Concatenated training sources.
          config: Dataloader settings of the training split.

        Returns:
          ResumableDataLoader: Dataloader over the training sources.
        """
        kwargs = config.to_dataloader_kwargs()
        shuffle = bool(kwargs.pop("shuffle"))
        weights, seed = None, None
        if self.train_frame_sampling is not None:
            if shuffle:
                raise ValueError(
                    "The training dataloader cannot shuffle when frame sampling is on, the "
                    "weighted sampler draws the order. Set shuffle to false."
                )
            weights = compute_frame_sampling_weights(dataset, self.train_frame_sampling)
            seed = self.train_frame_sampling.seed
        loader = ResumableDataLoader(
            dataset=dataset,
            sampler=ResumableDistributedSampler(
                dataset, shuffle=shuffle, weights=weights, seed=seed
            ),
            collate_fn=dataset.collate_fn,
            allow_layout_change=self.allow_resume_layout_change,
            **kwargs,
        )
        return self._attach_train_loader(loader)

    def train_dataloader(self) -> DataLoader:
        """Create the dataloader of the training split."""
        return self.build_dataloader(SplitType.TRAIN, self.train_dataloader_config)

    def val_dataloader(self) -> DataLoader:
        """Create the dataloader of the validation split."""
        return self.build_dataloader(SplitType.VAL, self.validation_dataloader_config)

    def test_dataloader(self) -> DataLoader:
        """Create the dataloader of the test split."""
        return self.build_dataloader(SplitType.TEST, self.test_dataloader_config)

    def predict_dataloader(self) -> DataLoader:
        """Create the dataloader of the predict split."""
        return self.build_dataloader(SplitType.PREDICT, self.predict_dataloader_config)
