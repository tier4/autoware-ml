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

"""Training dataloader that resumes exactly where a preempted run stopped.

Lightning restores the loop counters of a mid-epoch checkpoint but not the data
position: it runs the remaining number of batches from a fresh iterator, so the
head of the epoch is seen twice and its tail never. The two classes here close
that gap.

* :class:`LoaderPosition` is the position of the loader in an epoch, as stored in
  the checkpoint.
* :class:`ResumableDistributedSampler` draws the order of an epoch from
  ``(seed, epoch)`` alone, so any process can rebuild it, and can skip the first
  samples of the next iteration.
* :class:`ResumableDataLoader` counts the batches it hands out and exposes that
  count through ``state_dict``/``load_state_dict``. Loading a state arms a skip
  that the next ``__iter__`` at the same epoch consumes.

The datamodule stores the loader state in the checkpoint through its own
``state_dict`` hook (:class:`ResumableTrainLoaderMixin`), which Lightning restores
before any dataloader is built, so the position survives even when the trainer
builds the dataloaders early (it does, to estimate the number of optimizer steps
for the scheduler).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, TypeVar

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

if TYPE_CHECKING:
    import lightning as L

logger = logging.getLogger(__name__)

# How to get past a refused resume in another layout, for every component that checks it.
LAYOUT_CHANGE_HINT = (
    "Resume with the same number of GPUs, batch size and gradient accumulation, or set "
    "datamodule.allow_resume_layout_change=true (not recommended: another global batch "
    "changes the optimization, see docs/user-guide/preemption_resume.md)."
)


@dataclass(frozen=True)
class LoaderPosition:
    """Position of the training dataloader in an epoch.

    Attributes:
        epoch: Epoch the position belongs to.
        batches_yielded: Batches handed to the training loop in that epoch.
        batch_size: Samples per batch of the loader that saved the position.
        num_replicas: Number of ranks of the run that saved the position.
    """

    epoch: int
    batches_yielded: int
    batch_size: int
    num_replicas: int

    def __post_init__(self) -> None:
        """Reject counters and layouts no loader can have.

        Raises:
            TypeError: Raised for a field that is not an integer.
            ValueError: Raised for a negative counter or a non-positive layout value.
        """
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(
                    f"Loader position field '{field.name}' must be an integer, got {value!r}."
                )
        for name in ("epoch", "batches_yielded"):
            if getattr(self, name) < 0:
                raise ValueError(f"Loader position {name} must be non-negative, got {self}.")
        for name in ("batch_size", "num_replicas"):
            if getattr(self, name) < 1:
                raise ValueError(f"Loader position {name} must be positive, got {self}.")

    def to_dict(self) -> LoaderPositionState:
        """Return the position as the plain mapping stored in the checkpoint."""
        return LoaderPositionState(
            epoch=self.epoch,
            batches_yielded=self.batches_yielded,
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
        )

    @classmethod
    def from_dict(cls, state_dict: object) -> LoaderPosition:
        """Build a position from the mapping stored in the checkpoint, validating it.

        Args:
            state_dict: Mapping produced by :meth:`to_dict`, as read back from a checkpoint.

        Returns:
            The position.

        Raises:
            TypeError: Raised when the state is not a mapping or a field is not an integer.
            KeyError: Raised when the mapping misses a field.
            ValueError: Raised for a negative counter or a non-positive layout value.
        """
        if not isinstance(state_dict, Mapping):
            raise TypeError(
                f"Resumable dataloader state must be a mapping, got {type(state_dict).__name__}."
            )
        names = [field.name for field in dataclasses.fields(cls)]
        missing = [name for name in names if name not in state_dict]
        if missing:
            raise KeyError(f"Resumable dataloader state misses {missing}.")
        return cls(**{name: state_dict[name] for name in names})

    def has_layout(self, batch_size: int, num_replicas: int) -> bool:
        """Return whether the position was saved with this batch size and rank count.

        Args:
            batch_size: Samples per batch of the resuming loader.
            num_replicas: Number of ranks of the resuming run.

        Returns:
            ``True`` when both match the saving run.
        """
        return self.batch_size == batch_size and self.num_replicas == num_replicas

    def batches_to_skip(self, batch_size: int, num_replicas: int) -> int:
        """Translate the position into batches of a loader with the given layout.

        A changed batch size or rank count is converted through the number of
        samples the whole run consumed, rounded down to a full batch. The loader
        refuses such a position before it gets here (see
        :meth:`ResumableDataLoader.resume_from`); the conversion is kept for an
        opt-in layout change.

        Args:
            batch_size: Samples per batch of the resuming loader.
            num_replicas: Number of ranks of the resuming run.

        Returns:
            Number of batches the resuming loader skips.
        """
        if self.has_layout(batch_size, num_replicas):
            return self.batches_yielded
        consumed = self.batches_yielded * self.batch_size * self.num_replicas
        return consumed // (batch_size * num_replicas)


class LoaderPositionState(TypedDict):
    """Checkpoint mapping of a :class:`LoaderPosition`."""

    epoch: int
    batches_yielded: int
    batch_size: int
    num_replicas: int


SampleT_co = TypeVar("SampleT_co", covariant=True)


class ResumableDistributedSampler(DistributedSampler[int]):
    """Deterministic per epoch sampler that can skip the head of an epoch.

    The order of epoch ``e`` depends only on ``seed + e``: a uniform permutation,
    the identity, or a weighted multinomial draw when ``weights`` are given (the
    repeat factor frame sampling). The epoch is partitioned across ranks the way
    :class:`~torch.utils.data.distributed.DistributedSampler` does, and every
    rank sees the same number of samples.
    """

    def __init__(
        self,
        dataset: Dataset[object],
        *,
        shuffle: bool = True,
        weights: Sequence[float] | None = None,
        replacement: bool = True,
        seed: int | None = None,
        drop_last: bool = False,
    ) -> None:
        """Initialize the sampler.

        Args:
            dataset: Dataset sampled by the dataloader.
            shuffle: Whether to permute the samples of every epoch. Ignored when
                ``weights`` are given, a weighted draw is random by construction.
            weights: Optional per sample sampling weights; when given the epoch is
                a multinomial draw of ``len(dataset)`` samples.
            replacement: Whether the weighted draw samples with replacement.
            seed: Base seed of the epoch order. Defaults to Lightning's global seed.
            drop_last: Whether to drop tail samples instead of padding so that the
                epoch divides evenly across ranks.

        Raises:
            TypeError: Raised for a dataset without a length.
            ValueError: Raised for weights of the wrong length or with no mass.
        """
        if not isinstance(dataset, Sized):
            raise TypeError(f"ResumableDistributedSampler needs a sized dataset, got {dataset!r}.")
        self.dataset_size = len(dataset)
        num_replicas, rank = self.distributed_layout()
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=self.default_seed() if seed is None else seed,
            drop_last=drop_last,
        )
        self.weights: torch.Tensor | None = None
        if weights is not None:
            if len(weights) != self.dataset_size:
                raise ValueError(
                    f"Expected {self.dataset_size} sampler weights, got {len(weights)}."
                )
            self.weights = torch.as_tensor(weights, dtype=torch.double)
            if torch.any(self.weights < 0):
                raise ValueError("Sampler weights must be non-negative.")
            if float(self.weights.sum().item()) <= 0.0:
                raise ValueError("At least one sampler weight must be positive.")
        self.replacement = replacement
        self._skip_samples = 0

    @staticmethod
    def default_seed() -> int:
        """Return the seed Lightning uses for the distributed samplers it injects."""
        return int(os.environ.get("PL_GLOBAL_SEED", "0"))

    @staticmethod
    def distributed_layout() -> tuple[int, int]:
        """Return the number of ranks and this process's rank, ``(1, 0)`` without DDP."""
        if not (dist.is_available() and dist.is_initialized()):
            return 1, 0
        return dist.get_world_size(), dist.get_rank()

    def skip_samples(self, count: int) -> None:
        """Skip the first samples of this rank's share on the next iteration only.

        Args:
            count: Number of samples to skip.
        """
        self._skip_samples = max(0, int(count))

    def epoch_indices(self) -> list[int]:
        """Return this rank's complete sample order for the current epoch."""
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        if self.weights is not None:
            indices = torch.multinomial(
                self.weights, self.total_size, replacement=self.replacement, generator=generator
            ).tolist()
        else:
            if self.shuffle:
                indices = torch.randperm(self.dataset_size, generator=generator).tolist()
            else:
                indices = list(range(self.dataset_size))
            if self.drop_last:
                indices = indices[: self.total_size]
            elif indices:
                padding = self.total_size - len(indices)
                if padding > 0:
                    indices += (indices * math.ceil(padding / len(indices)))[:padding]
        return indices[self.rank : self.total_size : self.num_replicas]

    def __iter__(self) -> Iterator[int]:
        """Yield this rank's sample indices, minus a pending skip."""
        indices = self.epoch_indices()
        skip, self._skip_samples = self._skip_samples, 0
        return iter(indices[skip:])


class ResumableDataLoader(DataLoader[SampleT_co]):
    """Dataloader whose position in the epoch survives a checkpoint.

    The loader counts the batches it has handed to the training loop; a
    checkpoint written after batch ``k`` records ``k``. On resume the count is
    turned into a sample skip on the sampler, so the interrupted epoch continues
    with batch ``k + 1`` and finishes with exactly the batches it still owed.

    Attributes:
        trainer_batches_done: Returns the batches of the current epoch the trainer
            holds as trained, set by :class:`ResumableTrainLoaderMixin`; ``None``
            outside a trainer. A trainer resumed mid-epoch without a loader position
            fails the iteration instead of restarting the epoch.
    """

    def __init__(
        self,
        dataset: Dataset[SampleT_co],
        *,
        sampler: ResumableDistributedSampler,
        batch_size: int,
        allow_layout_change: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the loader.

        Args:
            dataset: Dataset to load.
            sampler: The resumable sampler drawing the order.
            batch_size: Samples per batch.
            allow_layout_change: Accept a saved position of another batch size or number of
                ranks and convert it. Off by default: a resume then fails instead.
            **kwargs: Remaining :class:`~torch.utils.data.DataLoader` arguments.

        Raises:
            TypeError: Raised when the sampler is not resumable.
        """
        if not isinstance(sampler, ResumableDistributedSampler):
            raise TypeError(
                "ResumableDataLoader needs a ResumableDistributedSampler, got "
                f"{type(sampler).__name__}."
            )
        if kwargs.pop("shuffle", False):
            raise ValueError("Pass shuffle to the sampler, not to the ResumableDataLoader.")
        self._resumable_sampler = sampler
        super().__init__(dataset, batch_size=batch_size, sampler=sampler, **kwargs)
        self._batches_yielded = 0
        self._resume_position: LoaderPosition | None = None
        self.allow_layout_change = allow_layout_change
        # Called with the batch a resumed iterator starts at, on its first fetch. Lightning
        # counts the restored position in batches of the saved layout; after a resume on
        # another number of ranks or another batch size the trainer has to be told where the
        # loader really is.
        self.resume_listener: Callable[[int], None] | None = None
        self.trainer_batches_done: Callable[[], int] | None = None

    @property
    def resumable_sampler(self) -> ResumableDistributedSampler:
        """Return the sampler drawing the epoch order."""
        return self._resumable_sampler

    @property
    def batches_yielded(self) -> int:
        """Return the number of batches handed out so far in the current epoch."""
        return self._batches_yielded

    @property
    def samples_per_batch(self) -> int:
        """Return the batch size, 1 for a loader without automatic batching."""
        return int(self.batch_size or 1)

    def position(self) -> LoaderPosition:
        """Return the position of the loader in the current epoch."""
        return LoaderPosition(
            epoch=int(self.resumable_sampler.epoch),
            batches_yielded=int(self._batches_yielded),
            batch_size=self.samples_per_batch,
            num_replicas=int(self.resumable_sampler.num_replicas),
        )

    def resume_from(self, position: LoaderPosition) -> None:
        """Arm the loader to continue from a saved position.

        The sampler is moved to the saved epoch right away, because the trainer
        builds the first iterator before it sets the epoch on the samplers.

        Args:
            position: Position saved by an earlier run.

        Raises:
            ValueError: Raised when the position was saved with another batch size or number
                of ranks and the loader does not allow a layout change.
        """
        batch_size = self.samples_per_batch
        num_replicas = int(self.resumable_sampler.num_replicas)
        if not self.allow_layout_change and not position.has_layout(batch_size, num_replicas):
            raise ValueError(
                f"The checkpoint was saved with batch_size={position.batch_size} on "
                f"{position.num_replicas} ranks, this run uses batch_size={batch_size} on "
                f"{num_replicas} ranks. {LAYOUT_CHANGE_HINT}"
            )
        self._resume_position = position
        self.resumable_sampler.set_epoch(position.epoch)

    def state_dict(self) -> LoaderPositionState:
        """Return the position of the loader in the current epoch as a plain mapping."""
        return self.position().to_dict()

    def load_state_dict(self, state_dict: object) -> None:
        """Arm the loader to continue from a saved position mapping.

        Args:
            state_dict: Mapping produced by :meth:`state_dict`.

        Raises:
            KeyError: Raised when the state misses a required key.
            TypeError: Raised when the state or one of its fields has the wrong type.
            ValueError: Raised when a field is out of range.
        """
        self.resume_from(LoaderPosition.from_dict(state_dict))

    def pending_start_batch(self, epoch: int) -> int:
        """Return the batch a pending resume position continues epoch ``epoch`` at.

        Args:
            epoch: Epoch the trainer is about to iterate.

        Returns:
            Index of the first batch the next iterator yields, 0 when no position is pending
            or it belongs to another epoch.
        """
        position = self._resume_position
        if position is None or position.epoch != epoch:
            return 0
        return position.batches_to_skip(self.samples_per_batch, self.resumable_sampler.num_replicas)

    def pending_position_converted(self, epoch: int) -> bool:
        """Return whether a pending resume position of epoch ``epoch`` has another layout.

        Args:
            epoch: Epoch the trainer is about to iterate.

        Returns:
            ``True`` when the next iterator converts a position saved with another batch size
            or number of ranks.
        """
        position = self._resume_position
        if position is None or position.epoch != epoch:
            return False
        return not position.has_layout(self.samples_per_batch, self.resumable_sampler.num_replicas)

    def _consume_resume_position(self) -> int:
        """Apply a pending resume position to the sampler, once.

        Returns:
            Number of batches of the epoch the position already consumed, 0 when no
            position is pending or it belongs to another epoch.

        Raises:
            RuntimeError: Raised when the trainer resumed this epoch after some of its
                batches and no position of it is pending.
        """
        position, self._resume_position = self._resume_position, None
        epoch = self.resumable_sampler.epoch
        if position is not None and position.epoch != epoch:
            logger.info(
                "Dropping a dataloader position saved at epoch %d, iterating epoch %d.",
                position.epoch,
                epoch,
            )
            position = None
        if position is None:
            batches_done = 0 if self.trainer_batches_done is None else self.trainer_batches_done()
            if batches_done > 0:
                raise RuntimeError(
                    f"The trainer resumed epoch {epoch} after batch {batches_done}, but the "
                    "checkpoint holds no position of the training dataloader for that epoch "
                    "(it was written without the resumable training sampler). Resume from an "
                    "end-of-epoch checkpoint instead of restarting the epoch."
                )
            return 0
        batch_size = self.samples_per_batch
        num_replicas = self.resumable_sampler.num_replicas
        start = position.batches_to_skip(batch_size, num_replicas)
        if not position.has_layout(batch_size, num_replicas):
            logger.warning(
                "Resuming a dataloader saved with batch_size=%d on %d ranks into batch_size=%d "
                "on %d ranks; continuing from batch %d of the epoch instead of %d.",
                position.batch_size,
                position.num_replicas,
                batch_size,
                num_replicas,
                start,
                position.batches_yielded,
            )
        self.resumable_sampler.skip_samples(start * batch_size)
        logger.info("Resuming the training dataloader at batch %d of epoch %d.", start, epoch)
        if self.resume_listener is not None:
            self.resume_listener(start)
        return start

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        """Iterate the epoch, skipping the batches a loaded position already consumed.

        ``DataLoader.__iter__`` is declared to return torch's private iterator class, which
        a counting generator cannot be; the batches are whatever ``collate_fn`` returns.
        """
        self._batches_yielded = self._consume_resume_position()
        for batch in super().__iter__():
            self._batches_yielded += 1
            yield batch


class ResumableTrainLoaderMixin:
    """Datamodule hooks that carry the training loader position through a checkpoint.

    Lightning restores the datamodule state before any dataloader is built, so a
    loaded position is kept until :meth:`_attach_train_loader` hands it to the
    training loader. Mix it into a :class:`~lightning.LightningDataModule` before
    the Lightning base class, which provides ``trainer``.

    Attributes:
        trainer: Trainer the datamodule is attached to, None before it is attached; set by
            :class:`~lightning.LightningDataModule`.
    """

    trainer: L.Trainer | None

    _train_loader: ResumableDataLoader[object] | None = None
    _train_loader_state: LoaderPosition | None = None

    def _attach_train_loader(
        self, loader: ResumableDataLoader[SampleT_co]
    ) -> ResumableDataLoader[SampleT_co]:
        """Track the training loader and arm it with a loaded position.

        Args:
            loader: Freshly built training loader.

        Returns:
            The same loader.
        """
        if self._train_loader_state is not None:
            loader.resume_from(self._train_loader_state)
        loader.resume_listener = self._align_trainer_batch_progress
        loader.trainer_batches_done = self._trainer_batches_done
        self._train_loader = loader
        return loader

    def _align_trainer_batch_progress(self, batch: int) -> None:
        """Move the trainer's position in the epoch to where the resumed loader continues.

        Lightning restores its batch counter from the checkpoint in batches of the saved layout
        and ends the epoch once its fetch count, seeded from that counter, reaches the loader's
        length. After a resume on another number of ranks or another batch size the loader
        skips a different number of batches, so the epoch ran out of batches before Lightning
        saw its last one: the end-of-epoch validation and the epoch's scheduler step were
        skipped, and an epoch-wise learning rate lagged one epoch from then on. Called from the
        first fetch of the resumed iterator, after the epoch loop's reset has settled the
        restored counters.

        Args:
            batch: Index of the first batch the resumed iterator yields.
        """
        trainer = self.trainer
        if trainer is None:
            return
        # Private Lightning API (lightning==2.6.1): the batch progress counters and the data
        # fetcher's fetch count are loop internals. Guarded by test_resume_layout_change.py.
        current = trainer.fit_loop.epoch_loop.batch_progress.current
        if current.ready != batch:
            logger.warning(
                "Moving the trainer's position in the epoch from batch %d to the resumed "
                "dataloader's batch %d.",
                current.ready,
                batch,
            )
        current.ready = current.started = current.processed = current.completed = batch
        data_fetcher = trainer.fit_loop._data_fetcher
        if data_fetcher is not None:
            data_fetcher.fetched = batch

    def _trainer_batches_done(self) -> int:
        """Return the batches of the current epoch the attached trainer holds as trained.

        Returns:
            The trainer's batch count of the epoch, 0 without an attached trainer.
        """
        trainer = self.trainer
        if trainer is None:
            return 0
        # Private Lightning API (lightning==2.6.1): the epoch loop's batch progress, which the
        # loop has reset to the restored count when the first batch is fetched. Guarded by
        # test_mid_epoch_checkpoint_without_a_loader_position_fails_the_resume in
        # tests/test_periodic_checkpoint.py.
        return int(trainer.fit_loop.epoch_loop.batch_progress.current.ready)

    def state_dict(self) -> dict[str, LoaderPositionState]:
        """Return the training loader position for the checkpoint.

        Returns:
            The loader state, empty when no resumable training loader was built.
        """
        if self._train_loader is None:
            return {}
        return {"train_dataloader": self._train_loader.state_dict()}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Remember the training loader position of a resumed checkpoint.

        Lightning calls this only for a checkpoint that holds the datamodule state, which
        :meth:`state_dict` writes only with the loader position in it.

        Args:
            state_dict: Mapping produced by :meth:`state_dict`.

        Raises:
            KeyError: Raised when the state misses the loader position.
        """
        self._train_loader_state = LoaderPosition.from_dict(state_dict["train_dataloader"])
        if self._train_loader is not None:
            self._train_loader.resume_from(self._train_loader_state)
