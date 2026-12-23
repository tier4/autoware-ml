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

"""Data samplers shared by Autoware-ML datamodules.

A detection corpus is dominated by cars, and a frame that carries a rare class is drawn as
often as one that does not. Repeat factor sampling gives every frame a weight from the
rarest category it carries, so frames with rare objects come up more often within an epoch
of the same length. The weights come straight from the record table, before any transform.
The scene streaming sampler feeds temporal models scenes frame by frame, one stream per batch
position. The test samplers split the test split over the ranks without repeating a frame.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from autoware_ml.databases.schemas.box3d_schemas import Box3DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.datamodule.base_dataset import (
    BaseDataset,
    ConcatDataset,
    PaddingSlot,
    StreamPaddingSlot,
    StreamSlot,
)
from autoware_ml.transforms.boxes3d.filters import parse_exclusion_rules
from autoware_ml.types.geometry import Box3DFieldIndex

logger = logging.getLogger(__name__)

LOW_PEDESTRIAN_CATEGORY = "low_pedestrian"


@dataclass(frozen=True)
class FrameSamplingConfig:
    """
    Settings of the repeat factor sampling.

    Attributes:
      repeat_sampling_factor: Category fraction below which a category is oversampled. The
        repeat factor of a category is the square root of this over its fraction, at least one.
      object_bev_range: BEV range [x_min, y_min, x_max, y_max] a box center has to fall in for
        the box to be counted.
      pedestrian_class_name: Class whose short boxes count as low pedestrians.
      low_pedestrian_height_threshold: Height in meters below which a pedestrian counts as a
        low pedestrian, for example a child or a person bending down.
      low_pedestrian_bev_range: BEV range the center of a low pedestrian has to fall in.
      taxonomy: Detection taxonomy of the run, its classes are the categories a box is counted
        into.
      filter_attributes: Class and attribute pairs of boxes that are not detection targets,
        same as the attribute filter transform.
      seed: Seed of the draw, every epoch adds its number.
    """

    repeat_sampling_factor: float
    object_bev_range: Sequence[float]
    pedestrian_class_name: str
    low_pedestrian_height_threshold: float
    low_pedestrian_bev_range: Sequence[float]
    taxonomy: LabelTaxonomy
    filter_attributes: Sequence[Sequence[str]]
    seed: int

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 < self.repeat_sampling_factor <= 1.0:
            raise ValueError(
                f"repeat_sampling_factor must be in (0, 1], got {self.repeat_sampling_factor}."
            )
        for name in ("object_bev_range", "low_pedestrian_bev_range"):
            bev_range = getattr(self, name)
            if len(bev_range) != 4 or bev_range[0] >= bev_range[2] or bev_range[1] >= bev_range[3]:
                raise ValueError(
                    f"{name} must be [x_min, y_min, x_max, y_max] with min below max, got "
                    f"{bev_range}."
                )
        if self.pedestrian_class_name not in self.taxonomy.class_names:
            raise ValueError(
                f"The pedestrian class {self.pedestrian_class_name!r} is not a trained class."
            )
        if LOW_PEDESTRIAN_CATEGORY in self.taxonomy.class_names:
            raise ValueError(
                f"The low pedestrian category {LOW_PEDESTRIAN_CATEGORY!r} clashes with a "
                "trained class."
            )
        parse_exclusion_rules(self.filter_attributes)

    @property
    def excluded(self) -> frozenset[tuple[str, str]]:
        """Class and attribute pairs of the boxes that are not counted."""
        return parse_exclusion_rules(self.filter_attributes)

    @property
    def categories(self) -> tuple[str, ...]:
        """Sampling categories, the trained classes and the low pedestrian bucket."""
        return (*self.taxonomy.class_names, LOW_PEDESTRIAN_CATEGORY)


def compute_frame_sampling_weights(
    dataset: ConcatDataset, config: FrameSamplingConfig
) -> list[float]:
    """
    Weight of every sample of a training split.

    Each category gets a repeat factor from its share of the frames and of the boxes. A sample's
    weight is the largest factor of its categories. Samples from sources whose boxes are not
    used have weight 1.

    Args:
      dataset: Concatenated training split, repeats included.
      config: Repeat factor settings.

    Returns:
      list[float]: One weight per sample index of the split.
    """
    source_samples = [
        _source_sample_categories(source, config) if source.det3d_supervised else None
        for source in dataset.datasets
    ]

    num_supervised_samples = 0
    frame_counts = dict.fromkeys(config.categories, 0)
    box_counts = dict.fromkeys(config.categories, 0)
    for samples, repeat in zip(source_samples, dataset.repeats, strict=True):
        if samples is None:
            continue
        num_supervised_samples += len(samples) * repeat
        for categories in samples:
            for category, count in categories.items():
                frame_counts[category] += repeat
                box_counts[category] += count * repeat
    total_boxes = sum(box_counts.values())
    if total_boxes == 0:
        raise ValueError("Repeat factor sampling needs a training split with at least one box.")

    factors = {}
    for category in config.categories:
        if frame_counts[category] == 0:
            factors[category] = 1.0
            continue
        frame_fraction = frame_counts[category] / num_supervised_samples
        box_fraction = box_counts[category] / total_boxes
        category_fraction = math.sqrt(frame_fraction * box_fraction)
        factors[category] = max(1.0, math.sqrt(config.repeat_sampling_factor / category_fraction))

    weights: list[float] = []
    for source, samples, repeat in zip(
        dataset.datasets, source_samples, dataset.repeats, strict=True
    ):
        if samples is None:
            weights.extend([1.0] * (len(source) * repeat))
            continue
        source_weights = [
            max((factors[category] for category in categories), default=1.0)
            for categories in samples
        ]
        weights.extend(source_weights * repeat)
    return weights


def _source_sample_categories(
    source: BaseDataset, config: FrameSamplingConfig
) -> list[dict[str, int]]:
    """
    Category counts of every sample of one source.

    Args:
      source: Source dataset carrying the record table.
      config: Repeat factor settings.

    Returns:
      list[dict[str, int]]: Per sample, the number of counted boxes of every category present.
    """
    boxes_column = source.dataset_records_dataframe.get_column(DatasetTableSchema.BOXES_3D.name)
    record_counts = [_record_category_counts(boxes, config) for boxes in boxes_column.to_list()]
    return [record_counts[source.record_index(index)] for index in range(len(source))]


def _record_category_counts(
    boxes: Sequence[Mapping[str, Any]], config: FrameSamplingConfig
) -> dict[str, int]:
    """
    Category counts of one record.

    A box counts when it is valid, of a trained class, not excluded by an attribute rule,
    seen by the lidar and centered inside the object range. A short pedestrian close to the
    vehicle counts as a low pedestrian instead of a pedestrian.

    Args:
      boxes: Boxes of the record as the record table stores them.
      config: Repeat factor settings.

    Returns:
      dict[str, int]: Number of counted boxes per category present in the record.
    """
    excluded = config.excluded
    counts: dict[str, int] = {}
    for box in boxes:
        # A box keeps its fine name, the taxonomy folds it onto its class
        label_name = box[Box3DDatasetSchema.BOX3D_LABEL_NAME.name]
        class_name = config.taxonomy.class_name(label_name)
        if class_name is None:
            continue
        if not box[Box3DDatasetSchema.BOX3D_VALID.name]:
            continue
        if box[Box3DDatasetSchema.BOX3D_NUM_LIDAR_POINTS.name] <= 0:
            continue
        attributes = box[Box3DDatasetSchema.BOX3D_ATTRIBUTES.name]
        if any((label_name, attribute) in excluded for attribute in attributes):
            continue
        params = box[Box3DDatasetSchema.BOX3D_PARAMS.name]
        if not _center_in_range(params, config.object_bev_range):
            continue
        category = class_name
        if (
            class_name == config.pedestrian_class_name
            and params[Box3DFieldIndex.HEIGHT] < config.low_pedestrian_height_threshold
            and _center_in_range(params, config.low_pedestrian_bev_range)
        ):
            category = LOW_PEDESTRIAN_CATEGORY
        counts[category] = counts.get(category, 0) + 1
    return counts


def _center_in_range(params: Sequence[float], bev_range: Sequence[float]) -> bool:
    """Whether the box center lies inside [x_min, y_min, x_max, y_max]."""
    x, y = params[Box3DFieldIndex.X], params[Box3DFieldIndex.Y]
    return bev_range[0] <= x <= bev_range[2] and bev_range[1] <= y <= bev_range[3]


def _world_size_and_rank() -> tuple[int, int]:
    """Return the world size and the rank of this process, (1, 0) outside a process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()
    return 1, 0


class DistributedWeightedRandomSampler(DistributedSampler):
    """Weighted random sampler that partitions one sampled epoch across ranks."""

    def __init__(
        self,
        dataset: Dataset,
        weights: Sequence[float],
        *,
        replacement: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        """Initialize the sampler.

        Args:
            dataset: Dataset sampled by the dataloader.
            weights: Per-sample non-negative sampling weights.
            replacement: Whether to sample indices with replacement.
            seed: Base seed used with ``set_epoch`` for deterministic shuffling.
            drop_last: Whether to drop tail samples when dataset length is not
                divisible by world size.
        """
        if len(weights) != len(dataset):
            raise ValueError(f"Expected {len(dataset)} sampler weights, got {len(weights)}.")
        num_replicas, rank = _world_size_and_rank()
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=False,
            seed=seed,
            drop_last=drop_last,
        )
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        if torch.any(self.weights < 0):
            raise ValueError("Sampler weights must be non-negative.")
        if float(self.weights.sum().item()) <= 0.0:
            raise ValueError("At least one sampler weight must be positive.")
        self.replacement = replacement

    def __iter__(self):
        """Yield the weighted sample indices for this rank."""
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=self.replacement,
            generator=generator,
        ).tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)


class BatchShardSampler(DistributedSampler):
    """Split the batches of the test split over the ranks, every frame served exactly once.

    The split is cut into the batches one rank would serve, and every rank takes a consecutive
    run of them. The batches keep their frames, so the model sees the same batches on any number
    of ranks, and joining the ranks in order gives the frames in the order of one rank. The
    numbers of batches of the ranks differ by at most one: a test step runs no collective, so no
    rank waits for another before the epoch ends.

    As a ``DistributedSampler`` it is never replaced by Lightning, whose own sampler repeats
    frames until every rank serves as many.
    """

    def __init__(self, dataset: Dataset, batch_size: int) -> None:
        """Take the batches of this rank.

        Args:
            dataset: Test split sampled by the dataloader.
            batch_size: Batch size of the dataloader.

        Raises:
            ValueError: If the split has fewer batches than there are ranks, since a rank without
                a batch never reaches the metric sync the others wait in.
        """
        num_replicas, rank = _world_size_and_rank()
        # The parent's num_samples and total_size count repeated frames; __len__ and __iter__
        # below replace them.
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=False)
        num_batches = math.ceil(len(dataset) / batch_size)
        if num_batches < num_replicas:
            raise ValueError(
                f"The test split holds {num_batches} batch(es) of {batch_size} for "
                f"{num_replicas} ranks, every rank needs one. Test on fewer devices."
            )
        first_batch, end_batch = (
            position * num_batches // num_replicas for position in (rank, rank + 1)
        )
        self.indices = range(first_batch * batch_size, min(end_batch * batch_size, len(dataset)))

    def __iter__(self) -> Iterator[int]:
        """Yield the indices of this rank in the order of the split."""
        return iter(self.indices)

    def __len__(self) -> int:
        """Return the number of frames of this rank."""
        return len(self.indices)


class GroupStreamingSampler(DistributedSampler):
    """Feed every batch position the frames of one scene after another, in time order.

    A lane is one position of a rank's batch. Across iterations a lane walks its frames
    one after another, so a temporal model can keep one memory per lane; it tells from
    the frame metadata of the batch where a lane starts a new stream and resets that
    lane's memory there.

    Every scene is first split into ``scene_split_num`` consecutive parts whose lengths differ by
    at most one, a scene shorter than that into single frames, and every part is a scene of its
    own from then on. Adjacent parts of a scene in one lane continue one stream, since a model
    resets its memory only on a scene change or a time gap.

    Every epoch the scenes are joined, in order or shuffled by ``seed + epoch``, and their
    frames are cut into ``num_lanes`` (``num_replicas * batch_size``) lanes whose lengths
    differ by at most one; rank ``r`` serves lanes ``r * batch_size`` to
    ``(r + 1) * batch_size - 1``. A cut can fall inside a scene, and the lane after it
    starts a new stream there.

    Every lane is padded to ``rounds_per_epoch``, ``ceil(total_frames / num_lanes)`` rounds,
    in every split it serves. Every rank then serves the same number of batches, so none waits forever
    in a DDP collective (the gradient sync of every training step, or an ``all_reduce`` a
    model may run in its validation loss), and the epoch length never changes (Lightning
    derives the validation interval and the total step count once, from the first epoch). A
    lane one frame shorter than the others ends with a ``PaddingSlot`` holding the index of
    its last frame, which the batch flags in ``ModelGTBatch.padding_mask``. Fewer than
    ``num_lanes`` slots of an epoch are padding, and no frame is dropped or served twice as a
    real sample, in training, evaluation and prediction alike.

    With ``consistent_augmentation`` every frame of a scene is a ``StreamSlot`` carrying the
    seed of the scene, the run, the epoch and the scene, from which a dataset draws one
    augmentation for the whole scene, as Sparse4D keeps the augmentation of a sequence. The
    parts of a split scene share that seed, since adjacent parts continue one stream. The next
    scene and the same scene in the next epoch carry another seed.

    As a ``DistributedSampler`` it is never wrapped by Lightning, whose wrapper would keep
    only every ``num_replicas``-th index of each rank and make its lanes skip frames.

    Class Attributes:
        MAX_STREAM_SEED: Largest seed a stream can carry, the largest a NumPy random state is seeded by.
    """

    MAX_STREAM_SEED = 2**32 - 1

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        *,
        shuffle: bool,
        seed: int,
        consistent_augmentation: bool,
        scene_split_num: int = 1,
    ) -> None:
        """Initialize the streaming sampler.

        Args:
            dataset: Dataset exposing ``scene_index_groups()``, the indices of
                every scene in frame order.
            batch_size: Number of dataloader lanes fed in parallel. Must match
                the dataloader batch size.
            shuffle: Whether to shuffle the scene order every epoch.
            seed: Base seed for the per-epoch scene shuffle, the experiment seed.
            consistent_augmentation: Whether every frame of a scene carries the seed of its
                scene, so a dataset augments the frames of a scene alike.
            scene_split_num: Number of consecutive parts every scene is split into, 1 streams
                whole scenes.

        Raises:
            ValueError: If ``consistent_augmentation`` is set and ``seed`` is outside 0 to
                ``MAX_STREAM_SEED``, the seed being part of every stream seed, which a pipeline
                hands to ``np.random.seed``, or if ``scene_split_num`` is below 1.
        """
        if consistent_augmentation and not 0 <= seed <= self.MAX_STREAM_SEED:
            raise ValueError(
                f"GroupStreamingSampler with consistent_augmentation needs a seed from 0 to "
                f"{self.MAX_STREAM_SEED}, the range a NumPy random state is seeded by, but got {seed}."
            )
        if scene_split_num < 1:
            raise ValueError(f"scene_split_num must be at least 1, got {scene_split_num}.")
        num_replicas, rank = _world_size_and_rank()
        # The parent's num_samples and total_size count the dataset, not the lanes; __len__ and
        # __iter__ below replace them.
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed)
        parts = [
            (scene, part)
            for scene, group in enumerate(dataset.scene_index_groups())
            for part in self._split_scene(group, scene_split_num)
        ]
        self.scene_groups: list[Sequence[int]] = [part for _, part in parts]
        # The scene of every part seeds its augmentation, so parts that continue one stream in
        # a lane are augmented alike
        self.part_scenes: list[int] = [scene for scene, _ in parts]
        if not self.scene_groups:
            raise ValueError("GroupStreamingSampler requires at least one scene group.")
        self.batch_size = batch_size
        self.consistent_augmentation: bool = consistent_augmentation
        self.total_frames = sum(len(group) for group in self.scene_groups)
        self._validate_lanes()

    @property
    def num_lanes(self) -> int:
        """Lanes over every rank, ``num_replicas * batch_size``."""
        return self.num_replicas * self.batch_size

    @property
    def rounds_per_epoch(self) -> int:
        """Rounds every rank serves per epoch in every split, the longest lane's length."""
        return math.ceil(self.total_frames / self.num_lanes)

    @staticmethod
    def _split_scene(group: Sequence[int], num_parts: int) -> list[Sequence[int]]:
        """Cut a scene into ``num_parts`` consecutive parts whose lengths differ by at most one."""
        # Every part ends at the rounded up share of its index, a scene shorter than the number
        # of parts gives single frames
        bounds = [-(-len(group) * part // num_parts) for part in range(num_parts + 1)]
        return [group[begin:end] for begin, end in zip(bounds[:-1], bounds[1:]) if end > begin]

    def _validate_lanes(self) -> None:
        """Reject a split with fewer frames than lanes, which would leave a lane empty."""
        if self.total_frames < self.num_lanes:
            raise ValueError(
                f"GroupStreamingSampler cannot fill {self.num_replicas} rank(s) x "
                f"{self.batch_size} lane(s) from {self.total_frames} frame(s); "
                "reduce batch_size or world size."
            )

    def _scene_order(self, epoch: int) -> Sequence[int]:
        """Order the scenes for one epoch: as listed, or shuffled by the epoch's seed."""
        if not self.shuffle:
            return range(len(self.scene_groups))
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch)
        return torch.randperm(len(self.scene_groups), generator=generator).tolist()

    def _scene_frames(self, scene_index: int, epoch: int) -> Sequence[int]:
        """Frames of one scene for an epoch, stream slots of one seed when it is augmented alike.

        The seed is the run, the epoch and the scene, so every worker and rank and a resumed
        run draw the same augmentation for the scene, and the next epoch draws another one. Every
        part of a split scene carries the seed of the whole scene.
        """
        frames = self.scene_groups[scene_index]
        if not self.consistent_augmentation:
            return frames
        stream_seed = (self.seed, epoch, self.part_scenes[scene_index])
        return [StreamSlot(index, stream_seed) for index in frames]

    def _cut_lanes(self, scene_order: Sequence[int], epoch: int) -> Sequence[Sequence[int]]:
        """Cut the joined frames of the epoch into ``num_lanes`` lanes of (almost) equal length.

        The epoch is part of the stream seed of every frame, so it is always given.
        """
        frames = [
            index for scene_index in scene_order for index in self._scene_frames(scene_index, epoch)
        ]
        bounds = [lane * len(frames) // self.num_lanes for lane in range(self.num_lanes + 1)]
        return [frames[start:end] for start, end in zip(bounds[:-1], bounds[1:])]

    @staticmethod
    def _pad_lane(lane: Sequence[int], rounds: int) -> Sequence[int]:
        """End a lane with padding slots holding its last frame, up to a length of ``rounds``."""
        last = lane[-1]
        padding = (
            StreamPaddingSlot(last, last.stream_seed)
            if isinstance(last, StreamSlot)
            else PaddingSlot(last)
        )
        return [*lane, *[padding] * (rounds - len(lane))]

    def _log_epoch(self, epoch: int) -> None:
        """Log the padding slots that keep the lanes of an epoch aligned."""
        logger.info(
            "GroupStreamingSampler epoch %d: %d frames in %d rank(s) x %d lane(s) of %d "
            "rounds, %d padding slot(s).",
            epoch,
            self.total_frames,
            self.num_replicas,
            self.batch_size,
            self.rounds_per_epoch,
            self.rounds_per_epoch * self.num_lanes - self.total_frames,
        )

    def __iter__(self):
        """Yield this rank's lanes for the current epoch, one frame of every lane a round."""
        lanes = self._cut_lanes(self._scene_order(self.epoch), self.epoch)
        first_lane = self.rank * self.batch_size
        rank_lanes = [
            self._pad_lane(lane, self.rounds_per_epoch)
            for lane in lanes[first_lane : first_lane + self.batch_size]
        ]
        self._log_epoch(self.epoch)
        return iter([index for round_frames in zip(*rank_lanes) for index in round_frames])

    def __len__(self) -> int:
        """Return the per-rank sample count, the same in every epoch and every split."""
        return self.rounds_per_epoch * self.batch_size


class WholeSceneStreamingSampler(GroupStreamingSampler):
    """Stream the test split with every scene whole in one lane, whatever the number of lanes.

    A lane cut inside a scene restarts the memory of the model there, so the predictions would
    depend on the number of ranks. This sampler moves every cut to the nearest scene boundary.
    The lanes hold consecutive scenes in the order of the split. With one lane per rank, joining
    the ranks in order gives the frames in the order of a single lane.

    The lanes of one rank are padded to the longest of them with a ``PaddingSlot``, the lanes of
    different ranks are not: a test step runs no collective, so the ranks may serve different
    numbers of batches.
    """

    def __init__(
        self, dataset: Dataset, batch_size: int, *, seed: int, consistent_augmentation: bool
    ) -> None:
        """Cut the scenes of the split into lanes.

        Args:
            dataset: Dataset exposing ``scene_index_groups()``.
            batch_size: Number of dataloader lanes of every rank.
            seed: Base seed of the stream seeds, the experiment seed.
            consistent_augmentation: Whether every frame of a scene carries the seed of its scene.

        Raises:
            ValueError: If the split has fewer scenes than there are lanes.
        """
        super().__init__(
            dataset,
            batch_size,
            shuffle=False,
            seed=seed,
            consistent_augmentation=consistent_augmentation,
        )
        self.lane_scenes = self._cut_scenes()

    def _validate_lanes(self) -> None:
        """Reject a split with fewer scenes than lanes, which would leave a lane empty."""
        if len(self.scene_groups) < self.num_lanes:
            raise ValueError(
                f"{type(self).__name__} cannot fill {self.num_replicas} rank(s) x "
                f"{self.batch_size} lane(s) from {len(self.scene_groups)} whole scene(s); "
                "reduce the batch size or the number of devices."
            )

    def _cut_scenes(self) -> list[range]:
        """Give every lane consecutive scenes, cutting at the boundary nearest to an even share."""
        scene_ends = [0, *accumulate(len(group) for group in self.scene_groups)]
        cuts = [0]
        for lane in range(1, self.num_lanes):
            even_share = lane * self.total_frames / self.num_lanes
            # Every lane keeps at least one scene, the lanes after this cut included
            candidates = range(cuts[-1] + 1, len(self.scene_groups) - self.num_lanes + lane + 1)
            cuts.append(min(candidates, key=lambda scene: abs(scene_ends[scene] - even_share)))
        cuts.append(len(self.scene_groups))
        return [range(start, end) for start, end in zip(cuts[:-1], cuts[1:])]

    @property
    def rounds_per_epoch(self) -> int:
        """Rounds this rank serves, the length of the longest of its lanes."""
        first_lane = self.rank * self.batch_size
        return max(
            sum(len(self.scene_groups[scene]) for scene in scenes)
            for scenes in self.lane_scenes[first_lane : first_lane + self.batch_size]
        )

    def _cut_lanes(self, scene_order: Sequence[int], epoch: int) -> Sequence[Sequence[int]]:
        """Join the frames of the scenes of every lane. The scenes are never reordered."""
        return [
            [index for scene in scenes for index in self._scene_frames(scene, epoch)]
            for scenes in self.lane_scenes
        ]

    def _log_epoch(self, epoch: int) -> None:
        """Log the share of this rank."""
        logger.info(
            "%s: rank %d of %d serves %d lane(s) of %d rounds, %d whole scene(s) in the split.",
            type(self).__name__,
            self.rank,
            self.num_replicas,
            self.batch_size,
            self.rounds_per_epoch,
            len(self.scene_groups),
        )
