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

"""Datamodule streaming the frames of every scene in time order, for temporal models."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

from torch.utils.data import DataLoader

from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.datamodule.samplers import FrameSamplingConfig, GroupStreamingSampler
from autoware_ml.datamodule.sources import DatasetSource
from autoware_ml.datamodule.splitters.splitter_interface import SplitterInterface
from autoware_ml.resume.data_loader import ResumableDataLoader
from autoware_ml.types.dataset import SplitType

logger = logging.getLogger(__name__)


class StreamingDataModule(DataModule):
    """DataModule feeding every batch position the frames of one scene after another.

    A temporal model carries a memory across batches, one per batch position, so every
    dataloader draws from a ``GroupStreamingSampler``, which lays out the lanes and
    reshuffles the scenes of the training split every epoch from ``seed``. The samples it adds
    only to pad a lane are flagged in ``ModelGTBatch.padding_mask``.

    Whatever else would reorder the frames is refused: frame sampling, a shuffling dataloader
    (which ``DataLoader`` itself refuses next to a sampler) and ``trainer.overfit_batches``, for
    which Lightning swaps the sampler of the training and validation loaders for a sequential
    one.
    """

    streams_scenes = True

    def __init__(
        self,
        splitter: SplitterInterface,
        sources: Mapping[str, DatasetSource],
        train_dataloader: DataLoaderConfig | None,
        validation_dataloader: DataLoaderConfig | None,
        test_dataloader: DataLoaderConfig | None,
        predict_dataloader: DataLoaderConfig | None,
        train_frame_sampling: FrameSamplingConfig | None,
        seed: int,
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
          train_frame_sampling: Must be None. Taken so that the datamodule composes from the
            same config as ``DataModule``.
          seed: Seed of the per-epoch scene shuffle of the training split; pass the
            experiment seed so every run draws its own order.
          resumable_train_sampler: Serve the training split through a loader whose position
            is saved in the checkpoint, so a resumed run continues every lane mid-epoch (see
            ``autoware_ml/resume/data_loader.py``). The temporal memory restarts empty there.
          allow_resume_layout_change: Must be false: another number of ranks or batch size
            lays out other lanes, so a saved position inside an epoch names no frame of the new
            layout. A position at the end of an epoch carries no lane state and is accepted in
            any layout (the next epoch lays out its lanes afresh), so a run can move to more or
            fewer nodes at an epoch boundary.

        Raises:
          ValueError: If frame sampling is set, which would draw the frames of a scene apart.
        """
        if allow_resume_layout_change:
            raise ValueError(
                "Scene streaming cuts the epoch into lanes per rank and batch position, so a "
                "resume in another layout cannot continue them. Set "
                "allow_resume_layout_change to false."
            )
        if train_frame_sampling is not None:
            raise ValueError(
                "Scene streaming serves the frames of every scene in time order, so it cannot "
                "be combined with frame sampling. Set train_frame_sampling to null."
            )
        super().__init__(
            splitter=splitter,
            sources=sources,
            train_dataloader=train_dataloader,
            validation_dataloader=validation_dataloader,
            test_dataloader=test_dataloader,
            predict_dataloader=predict_dataloader,
            train_frame_sampling=None,
            resumable_train_sampler=resumable_train_sampler,
            allow_resume_layout_change=False,
        )
        self.seed = seed

    def build_dataloader(self, split: SplitType, config: DataLoaderConfig | None) -> DataLoader:
        """
        Build the streaming dataloader of one split.

        Args:
          split: Split the dataloader serves.
          config: Dataloader settings of the split, whose batch size is the number of lanes
            of every rank, whose ``stream_consistent_augmentation`` augments every frame of a
            stream alike and whose ``scene_split_num`` splits every scene into streams.

        Returns:
          DataLoader: Dataloader over the concatenated sources of the split, drawing from a
            ``GroupStreamingSampler`` that reshuffles the scenes of the training split only.

        Raises:
          ValueError: If the split has no dataset or no dataloader settings, if the dataloader
            shuffles, or if Lightning would swap the sampler for ``trainer.overfit_batches``.
        """
        dataset = self.datasets.get(split)
        if dataset is None:
            raise ValueError(
                f"Split {split} has no dataset. Declare a source serving it and call setup()."
            )
        if config is None:
            raise ValueError(f"Split {split} has no dataloader settings.")
        self._validate_frame_order(split)

        sampler = GroupStreamingSampler(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == SplitType.TRAIN,
            seed=self.seed,
            consistent_augmentation=config.stream_consistent_augmentation,
            scene_split_num=config.scene_split_num,
        )
        if split == SplitType.TRAIN and self.resumable_train_sampler:
            kwargs = config.to_dataloader_kwargs()
            kwargs.pop("shuffle")
            return self._attach_train_loader(
                ResumableDataLoader(
                    dataset=dataset,
                    collate_fn=dataset.collate_fn,
                    sampler=sampler,
                    allow_layout_change=False,
                    **kwargs,
                )
            )
        return DataLoader(
            dataset=dataset,
            collate_fn=dataset.collate_fn,
            sampler=sampler,
            **config.to_dataloader_kwargs(),
        )

    def _attach_train_loader(self, loader: ResumableDataLoader) -> ResumableDataLoader:
        """Track the training loader; drop a saved position that ends an epoch in another layout.

        Args:
          loader: Freshly built training loader.

        Returns:
          The same loader.

        Raises:
          ValueError: If the saved position lies inside an epoch and the layout changed.
        """
        state = self._train_loader_state
        sampler = loader.resumable_sampler
        if state is not None and not state.has_layout(
            loader.samples_per_batch, int(sampler.num_replicas)
        ):
            saved_rounds = math.ceil(sampler.total_frames / (state.batch_size * state.num_replicas))
            if state.batches_yielded < saved_rounds:
                raise ValueError(
                    f"The checkpoint stopped at batch {state.batches_yielded} of {saved_rounds} of "
                    f"epoch {state.epoch} with {state.num_replicas} rank(s) x {state.batch_size} "
                    f"lane(s); streamed lanes cannot move to {int(sampler.num_replicas)} x "
                    f"{loader.samples_per_batch} inside an epoch. Resume from an epoch-end "
                    "checkpoint to change the layout."
                )
            logger.info(
                "Resuming at the end of epoch %d in another layout (%d x %d lanes instead of "
                "%d x %d); the next epoch lays out its lanes afresh.",
                state.epoch,
                int(sampler.num_replicas),
                loader.samples_per_batch,
                state.num_replicas,
                state.batch_size,
            )
            self._train_loader_state = None
        return super()._attach_train_loader(loader)

    def _validate_frame_order(self, split: SplitType) -> None:
        """
        Reject a dataloader whose frames would not reach the lanes in the sampler's order.

        Args:
          split: Split the dataloader serves.

        Raises:
          ValueError: If a training or validation loader serves a trainer with
            ``overfit_batches``, for which Lightning swaps the scene sampler for a sequential
            one.
        """
        if (
            split in (SplitType.TRAIN, SplitType.VAL)
            and self.trainer is not None
            and self.trainer.overfit_batches > 0
        ):
            raise ValueError(
                "trainer.overfit_batches makes Lightning swap the scene sampler of the "
                "training and validation loaders for a sequential one, which feeds every "
                "lane each batch_size-th sample as if it were one stream. Shorten a "
                "streaming run with limit_train_batches / limit_val_batches instead."
            )
