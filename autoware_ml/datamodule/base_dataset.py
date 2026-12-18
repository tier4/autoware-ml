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

"""Dataset interface, the concatenation of several corpora and padding slots."""

from __future__ import annotations

import bisect
import copy
import itertools
import time
from abc import abstractmethod
from pathlib import Path
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Self

from lightning.pytorch.utilities.rank_zero import rank_zero_only
import polars as pl
from torch.utils.data import Dataset

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch, ModelGTSample
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.metrics.geometry.lanelet import LaneletMapProvider
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.types.tasks import TaskType


class PaddingSlot(int):
    """Sample index of a padding slot, holding the index of the frame the slot repeats.

    The streaming sampler ends its shorter lanes with one, so every rank serves the same
    number of batches. A dataset loads the frame behind the index as usual and flags the
    sample ``is_padding``, so the slot carries real tensors that a model leaves out of its
    loss and metrics. Being an ``int``, the index passes through the dataloader workers and
    Lightning's batch index bookkeeping unchanged.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Show the index as a padding slot."""
        return f"PaddingSlot({int(self)})"


class StreamSlot(int):
    """Sample index of a frame of a stream, with the seed its stream is augmented by.

    The streaming sampler hands every frame of a stream the same seed, and a dataset makes
    its pipeline draw the augmentation of the stream from it before it transforms the frame,
    so the frames a temporal model reads one after another are rotated, scaled and flipped
    alike in every dataloader worker. As an ``int`` with one attribute, the index passes
    through the dataloader workers unchanged.

    Attributes:
        stream_seed: Integers naming the stream, see
            ``TransformsCompose.__call__``.
    """

    stream_seed: tuple[int, ...]

    def __new__(cls, index: int, stream_seed: Sequence[int]) -> "StreamSlot":
        """Create the index of a frame with the seed of its stream."""
        slot = super().__new__(cls, index)
        slot.stream_seed = tuple(stream_seed)
        return slot

    def __reduce__(self) -> tuple[type, tuple[int, tuple[int, ...]]]:
        """Pickle the index together with its seed, a plain ``int`` would drop it."""
        return type(self), (int(self), self.stream_seed)

    def at(self, index: int) -> StreamSlot:
        """The same slot on another index, for a dataset serving it from one of its sources."""
        return type(self)(index, self.stream_seed)

    def __repr__(self) -> str:
        """Show the index with the seed of its stream."""
        return f"{type(self).__name__}({int(self)}, stream_seed={self.stream_seed})"


class StreamPaddingSlot(StreamSlot, PaddingSlot):
    """Padding slot of a stream, it repeats the last frame under the augmentation of the stream."""


class BaseDataset(Dataset):
    """Dataset interface every database specific dataset implements.

    A dataset config names the database it reads, through the root path, and the annotations
    of that corpus supervising the run. The datamodule declares it once, without records, and
    binds it to the records of its dataset source in setup. Binding returns a copy serving
    those records. A dataset built with its records directly is bound from the start.

    The dataset also owns the map provider of its corpus, when the corpus ships lanelet maps.
    The evaluation filters and collision metrics read the map of a scene through it, so the
    provider follows the database the dataset reads instead of the task being evaluated.
    """

    def __init__(
        self,
        database_root_path: str,
        *,
        max_num_3d_gt_bboxes: int | None = None,
        max_num_2d_gt_bboxes: int | None = None,
        dataset_records_dataframe: pl.DataFrame | None = None,
        transforms: TransformsCompose | None,
        det3d_supervised: bool = True,
        seg3d_supervised: bool = True,
        map_provider: LaneletMapProvider | None = None,
    ) -> None:
        """
        Initialize the dataset.

        Args:
          database_root_path: Root directory of the database the dataset reads.
          max_num_3d_gt_bboxes: Number of 3D boxes every sample is padded to in a batch, extra
              boxes are dropped. Required when the samples carry 3D boxes, None otherwise.
          max_num_2d_gt_bboxes: Number of 2D boxes every camera of a sample is padded to in a
              batch, extra boxes are dropped. Required when the samples carry 2D boxes, None
              otherwise.
          dataset_records_dataframe: Polars DataFrame of the dataset records. None until the
              dataset is bound to the records of its source.
          transforms: Global transforms to be applied to the dataset records.
          det3d_supervised: Whether the boxes of this corpus are used. If False, every sample
              gets an empty box set.
          seg3d_supervised: Whether the semantic masks of this corpus are used. If False, every
              point gets the ignore index.
          map_provider: Resolves a scene token of this corpus to its lanelet map. None when
              the corpus has no maps, which leaves every map-backed metric filter without a
              provider.
        """
        super().__init__()
        self.database_root_path = Path(database_root_path)
        self.max_num_3d_gt_bboxes = max_num_3d_gt_bboxes
        self.max_num_2d_gt_bboxes = max_num_2d_gt_bboxes
        self.transforms = transforms
        self.dataset_records_dataframe = dataset_records_dataframe
        self.det3d_supervised = det3d_supervised
        self.seg3d_supervised = seg3d_supervised
        self.map_provider = map_provider
        # The dataset task every bound dataset reads its records through, by task. A dataset that
        # reads its records without dataset tasks builds none.
        self.dataset_tasks: Mapping[TaskType, BaseDatasetTask] = MappingProxyType({})

    @property
    def is_bound(self) -> bool:
        """Whether the dataset serves records."""
        return self.dataset_records_dataframe is not None

    def bind(self, dataset_records_dataframe: pl.DataFrame) -> Self:
        """
        Return a copy of this dataset serving the given records.

        This dataset stays as declared, so the datamodule binds it to the records of every
        split its source serves.

        Args:
          dataset_records_dataframe: Records of the database of the source in one split.

        Returns:
          Self: Bound copy of the dataset.
        """
        dataset = copy.copy(self)
        dataset._serve_records(dataset_records_dataframe)
        return dataset

    def _serve_records(self, dataset_records_dataframe: pl.DataFrame) -> None:
        """
        Keep the records to serve. Subclasses override it to prepare their readers.

        Args:
          dataset_records_dataframe: Records of the database of the source in one split.
        """
        self.dataset_records_dataframe = dataset_records_dataframe

    def _build_dataset_tasks(
        self,
        task_builders: Mapping[TaskType, Callable[..., BaseDatasetTask]],
        dataset_records_dataframe: pl.DataFrame,
    ) -> None:
        """
        Build the task datasets reading the records, and summarise them on rank zero.

        Args:
          task_builders: Factory of every task dataset, by task.
          dataset_records_dataframe: Records the task datasets read.
        """
        self.dataset_tasks = MappingProxyType(
            {
                task_type: build_task(
                    database_root_path=str(self.database_root_path),
                    dataset_records_dataframe=dataset_records_dataframe,
                )
                for task_type, build_task in task_builders.items()
            }
        )
        # Every rank binds the records of every stage, so only rank zero summarises them.
        if rank_zero_only.rank == 0:
            for dataset_task in self.dataset_tasks.values():
                dataset_task.log_dataset_info()

    @property
    def samples_per_record(self) -> int:
        """Number of samples every record serves."""
        return 1

    @property
    def serves_cameras(self) -> bool:
        """Whether the samples carry camera images, which the transforms load."""
        return self.transforms is not None and self.transforms.requires("image_samples")

    def record_index(self, sample_index: int) -> int:
        """Index of the record a sample is served from.

        Args:
          sample_index: Sample index.

        Returns:
          int: Record index.
        """
        return sample_index // self.samples_per_record

    def __len__(self) -> int:
        """Return the number of samples, one per record and served source.

        Returns:
          int: Number of samples.
        """
        if self.dataset_records_dataframe is None:
            raise ValueError(
                "The dataset is not bound to records, so it has no samples. The datamodule "
                "binds it in setup()."
            )
        return len(self.dataset_records_dataframe) * self.samples_per_record

    def scene_index_groups(self) -> list[list[int]]:
        """Sample indices of every scene, each scene in time order.

        Scene streaming feeds a temporal model one scene after another, frame by frame. The
        records are grouped by their scenario and ordered by their sample time, so the row
        order of the record table does not matter.

        Returns:
          list[list[int]]: One list of sample indices per scenario, the scenarios in the order
            they first appear in the record table.

        Raises:
          ValueError: If the dataset is not bound to records, or if every record serves
            several samples, one per lidar or camera source.
        """
        if self.dataset_records_dataframe is None:
            raise ValueError(
                "The dataset is not bound to records, so it has no scenes. The datamodule "
                "binds it in setup()."
            )
        if self.samples_per_record != 1:
            raise ValueError(
                "Scene streaming serves one sample per record, but every record of this dataset "
                f"serves {self.samples_per_record} sources."
            )
        scenario_ids = self.dataset_records_dataframe.get_column(
            DatasetTableSchema.SCENARIO_ID.name
        ).to_list()
        timestamps = self.dataset_records_dataframe.get_column(
            DatasetTableSchema.TIMESTAMP_SECONDS.name
        ).to_list()
        groups: defaultdict[str, list[int]] = defaultdict(list)
        for index, scenario_id in enumerate(scenario_ids):
            groups[scenario_id].append(index)
        return [sorted(group, key=timestamps.__getitem__) for group in groups.values()]

    def __getitem__(self, index: int) -> ModelGTSample:
        """Load and transform one dataset sample.

        Args:
            index: Sample index, a ``PaddingSlot`` for a padding slot of a streaming lane. A
                ``StreamSlot`` is augmented as the other frames of its stream.

        Returns:
            Transformed ModelGTSample instance, stamped with its loading time and whether it
            fills a padding slot.
        """
        start_time = time.perf_counter()
        model_gt_sample = self.get_data_sample(int(index))
        stream_seed = index.stream_seed if isinstance(index, StreamSlot) else None
        transformed_gt_sample = self.apply_transforms(model_gt_sample, stream_seed)
        return transformed_gt_sample._replace(
            io_processing_time=time.perf_counter() - start_time,
            is_padding=isinstance(index, PaddingSlot),
        )

    @abstractmethod
    def get_data_sample(self, index: int) -> ModelGTSample:
        """Return raw metadata for a given dataset index.

        Args:
            index: Index of the sample.

        Returns:
            ModelGTSample instance consumed by the transform pipeline.
        """

    def apply_transforms(
        self, model_gt_sample: ModelGTSample, stream_seed: Sequence[int] | None = None
    ) -> ModelGTSample:
        """Apply the transform pipeline of the dataset to a metadata sample.

        Args:
            model_gt_sample: ModelGTSample instance.
            stream_seed: Integers naming the stream of the sample, which is then augmented as
                the other frames of the stream. None for a sample augmented on its own.

        Returns:
            Transformed ModelGTSample instance.
        """
        if self.transforms is None:
            return model_gt_sample
        return self.transforms(model_gt_sample, stream_seed=stream_seed)

    def collate_fn(self, batch: Sequence[ModelGTSample]) -> ModelGTBatch:
        """
        Collate a batch of ModelGTSample into a ModelGTBatch.

        Args:
          batch: List of ModelGTSample instances to be collated.

        Returns:
          ModelGTBatch: Collated GT batch.
        """
        return ModelGTBatch.collate_gt_samples(
            gt_samples=batch,
            max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
            max_num_2d_gt_bboxes=self.max_num_2d_gt_bboxes,
        )


class ConcatDataset(Dataset):
    """Serve one split assembled from several corpora.

    Every index maps to one sample of one source. A source with repeat N contributes its
    samples N times, so a small corpus can keep a share of the epoch next to a large one.
    """

    def __init__(self, datasets: Sequence[BaseDataset], repeats: Sequence[int]) -> None:
        """
        Initialize the concatenated dataset.

        Args:
          datasets: Dataset of every source of the split, in declaration order.
          repeats: How many times each source contributes its samples to one epoch.
        """
        super().__init__()
        if len(datasets) != len(repeats):
            raise ValueError(
                f"Expected one repeat per source, got {len(datasets)} sources and "
                f"{len(repeats)} repeats."
            )
        if not len(datasets):
            raise ValueError("A concatenated dataset needs at least one source.")
        self.datasets = tuple(datasets)
        self.repeats = tuple(repeats)
        # End index of the block of every source, its samples times its repeat
        self.ends = tuple(
            itertools.accumulate(
                len(dataset) * repeat for dataset, repeat in zip(datasets, repeats, strict=True)
            )
        )
        # Padding size of the 3D boxes, the largest one a source sets
        self.max_num_3d_gt_bboxes = max(
            (d.max_num_3d_gt_bboxes for d in self.datasets if d.max_num_3d_gt_bboxes is not None),
            default=None,
        )
        # Padding size of the 2D boxes of every camera, the largest one a source sets
        self.max_num_2d_gt_bboxes = max(
            (d.max_num_2d_gt_bboxes for d in self.datasets if d.max_num_2d_gt_bboxes is not None),
            default=None,
        )

    def __len__(self) -> int:
        """Return the number of samples of the split, repeated sources included.

        Returns:
          int: Number of samples.
        """
        return self.ends[-1]

    def scene_index_groups(self) -> list[list[int]]:
        """Split indices of every scene of every source, each scene in time order.

        Every repeat of a source serves its scenes once more, as scenes of their own.

        Returns:
          list[list[int]]: One list of split indices per scene and repeat, the sources in
            declaration order.
        """
        groups: list[list[int]] = []
        starts = (0, *self.ends[:-1])
        for dataset, repeat, start in zip(self.datasets, self.repeats, starts, strict=True):
            groups.extend(self._repeated_scene_index_groups(dataset, repeat, start))
        return groups

    @staticmethod
    def _repeated_scene_index_groups(
        dataset: BaseDataset, repeat: int, start: int
    ) -> list[list[int]]:
        """Split indices of every scene of every repeat of one source.

        Args:
          dataset: Dataset of the source.
          repeat: How many times the source serves its scenes.
          start: Split index of the first sample of the source.

        Returns:
          list[list[int]]: One list of split indices per scene, repeat after repeat.
        """
        offsets = [start + repeat_index * len(dataset) for repeat_index in range(repeat)]
        return [
            [offset + index for index in group]
            for offset, group in itertools.product(offsets, dataset.scene_index_groups())
        ]

    def locate(self, index: int) -> tuple[int, int]:
        """Find the source and the sample behind one index of the split.

        Args:
          index: Sample index of the split.

        Returns:
          tuple[int, int]: Index of the source and index of the sample in that source.
        """
        if not 0 <= index < len(self):
            raise IndexError(f"Sample index {index} is out of range for {len(self)} samples.")
        source_index = bisect.bisect_right(self.ends, index)
        start = self.ends[source_index - 1] if source_index else 0
        return source_index, (index - start) % len(self.datasets[source_index])

    def __getitem__(self, index: int) -> ModelGTSample:
        """Load and transform the sample behind one index of the split.

        Args:
            index: Sample index, a ``PaddingSlot`` for a padding slot of a streaming lane.

        Returns:
            Transformed ModelGTSample instance, flagged as padding for a padding slot.
        """
        source_index, sample_index = self.locate(index)
        if isinstance(index, StreamSlot):
            sample_index = index.at(sample_index)
        elif isinstance(index, PaddingSlot):
            sample_index = PaddingSlot(sample_index)
        return self.datasets[source_index][sample_index]

    def collate_fn(self, batch: Sequence[ModelGTSample]) -> ModelGTBatch:
        """
        Collate a batch of ModelGTSample into a ModelGTBatch.

        A batch mixes the sources of the split, so the boxes are padded to the largest budget
        of any source.

        Args:
          batch: List of ModelGTSample instances to be collated.

        Returns:
          ModelGTBatch: Collated GT batch.
        """
        return ModelGTBatch.collate_gt_samples(
            gt_samples=batch,
            max_num_3d_gt_bboxes=self.max_num_3d_gt_bboxes,
            max_num_2d_gt_bboxes=self.max_num_2d_gt_bboxes,
        )
