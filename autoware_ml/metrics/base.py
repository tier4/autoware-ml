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

"""Core metric framework shared across tasks.

Metrics are built on ``torchmetrics``. The design separates two concerns:

* A **suite** (:class:`MetricSuite`, a ``torchmetrics.Metric``) owns the
  accumulated state and its cross-GPU reduction via ``add_state``. It knows
  nothing about which metrics run. It only builds a task ``state`` object and
  hands it to whatever metrics were injected, once overall and once per range.
* A **metric** (:class:`Metric`) is a small, self-contained, injectable object
  that computes its own numbers from that state in ``evaluate`` and declares the
  stages it runs in.

This module holds only the task-agnostic pieces: the lifecycle ``EvalStage``,
the radial ``MetricRange`` used for distance buckets, and the two base classes.
Every metric value travels in a :class:`~autoware_ml.metrics.report.MetricReport`,
whose typed keys place it in a filter slice, a range window and a suite prefix.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Generic, TypeVar

from jaxtyping import Bool, Float
import numpy as np
import torch.distributed
from torch import Tensor
import torchmetrics
from torchmetrics.utilities.distributed import gather_all_tensors

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics.eval_output import EvalOutput, MetricRequirements
from autoware_ml.metrics.report import MetricReport
from autoware_ml.utils.distributed import gather_from_ranks

logger = logging.getLogger(__name__)


def rank_zero() -> bool:
    """True on the single process that should emit log lines (or when not DDP).

    Returns:
        Whether this process should log.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


class EvalStage(str, Enum):
    """Stage a metric reports for. Metrics run at validation and test only."""

    VAL = "val"
    TEST = "test"


@dataclass(frozen=True)
class MetricRange:
    """Radial distance window in meters used to bucket metrics by range.

    Attributes:
        name: Human-readable label, kept for config clarity (not used in keys).
        min_distance: Inclusive lower bound in meters.
        max_distance: Exclusive upper bound in meters, or ``None`` for unbounded.
    """

    name: str
    min_distance: float
    max_distance: float | None


def number_token(value: float) -> str:
    """Key-safe token for a plain number, e.g. ``99p5`` for 99.5.

    Args:
        value: Number to encode.

    Returns:
        The token, with ``.`` written as ``p`` and a ``minus`` prefix for negatives.
    """
    return f"{float(value):g}".replace("-", "minus").replace(".", "p")


def _distance_token(distance: float) -> str:
    return f"{number_token(distance)}m"


def range_suffix(metric_range: MetricRange) -> str:
    """Collision-free key suffix for a range, e.g. ``0m_50m`` or ``90m_inf``.

    Args:
        metric_range: Radial distance window in meters.

    Returns:
        The ``<min>m_<max>m`` suffix, an unbounded maximum encoded as ``inf``.
    """
    lower = _distance_token(metric_range.min_distance)
    if metric_range.max_distance is None:
        return f"{lower}_inf"
    return f"{lower}_{_distance_token(metric_range.max_distance)}"


class MetricFilter(ABC):
    """An optional, per-metric selector applied before a metric runs.

    A filter is an *axis*, not a metric: it decides which accumulated elements
    (detection boxes, segmentation points) a metric sees, exactly as the range
    bins do. ``name`` prefixes the metric's keys (empty for the identity filter).
    ``cache_key`` groups components that share a filter so the suite builds the
    filtered sub-state once. ``needs_frame_meta`` tells whether the filter reads
    the frame metadata
    (:class:`~autoware_ml.dataclasses.batch.frame_meta.FrameMetaSample`), e.g. the
    ego pose. A filter that does makes its suite require the frame metadata,
    checked loud at the first batch. ``accepts_tensors`` tells whether
    ``keep_points`` takes the points as the tensor the model produced; a filter that
    leaves it unset gets them as a NumPy array.
    """

    name: str = ""
    needs_frame_meta: bool = False
    accepts_tensors: bool = False

    @property
    def cache_key(self) -> str:
        """Value key grouping equivalent filters. Identity groups share ``""``."""
        return self.name

    @abstractmethod
    def keep_points(
        self,
        points: Float[np.ndarray, "num_points 3"] | Float[Tensor, "num_points 3"],
        frame_meta: FrameMetaSample | None,
    ) -> Bool[np.ndarray, " num_points"] | Bool[Tensor, " num_points"]:
        """Boolean mask over the points to retain.

        The suites hand a filter that sets ``accepts_tensors`` the points as the tensor
        the model produced, so it can mask them on their device, and any other filter a
        NumPy array copied to the host. The suites take the mask as an array or as a
        tensor on any device. A filter that accepts tensors returns the mask the way the
        points came in: an array for an array, and for a tensor a tensor on its device.

        Args:
            points: Point positions in base_link, an array, or a tensor when the filter
                sets ``accepts_tensors``.
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            Boolean mask over the points, true for those to keep.
        """

    @abstractmethod
    def keep_boxes(
        self,
        boxes: Float[np.ndarray, "num_boxes num_box_params"],
        frame_meta: FrameMetaSample | None,
    ) -> Bool[np.ndarray, " num_boxes"]:
        """Boolean mask over the detection boxes to retain.

        The full box rows are given, so a filter can test the whole footprint of a
        box and not only its center.

        Args:
            boxes: Box rows ``[cx, cy, cz, dx, dy, dz, yaw, ...]`` in base_link.
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            Boolean mask over the boxes, true for those to keep.
        """

    def available(self, frame_meta: FrameMetaSample | None) -> bool:
        """Whether this filter can evaluate the given frame.

        A filter that needs external data absent for some frames (e.g. a lanelet
        map missing for a scene) returns ``False`` so the suite excludes that
        frame from this filter's bucket (the unfiltered metrics still see it)
        and counts the exclusion. The default filter always applies. This is an
        explicit availability check by design: a resource that *should* exist but
        is corrupt must still fail loud inside the keep methods, never be caught here.

        Args:
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            Whether the frame enters this filter's bucket.
        """
        return True

    def require_frame_meta(self, frame_meta: FrameMetaSample | None) -> FrameMetaSample:
        """The frame metadata, for a filter that cannot work without it.

        Args:
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            The frame metadata.

        Raises:
            ValueError: If the frame carries no metadata.
        """
        if frame_meta is None:
            raise ValueError(
                f"Filter {self.name!r} reads the frame metadata, which the eval output "
                "copies from the batch: the dataset must supply it."
            )
        return frame_meta


class IdentityFilter(MetricFilter):
    """The default filter. Keeps everything, adds no key prefix."""

    name = ""
    accepts_tensors = True

    def keep_points(
        self,
        points: Float[np.ndarray, "num_points 3"] | Float[Tensor, "num_points 3"],
        frame_meta: FrameMetaSample | None,
    ) -> Bool[np.ndarray, " num_points"] | Bool[Tensor, " num_points"]:
        """All-true mask over the given points.

        Args:
            points: Point positions in base_link, an array or a tensor.
            frame_meta: Metadata of the frame, unused here.

        Returns:
            Boolean mask of true values, one per point.
        """
        if isinstance(points, Tensor):
            return torch.ones(len(points), dtype=torch.bool, device=points.device)
        return np.ones((len(points),), dtype=bool)

    def keep_boxes(
        self,
        boxes: Float[np.ndarray, "num_boxes num_box_params"],
        frame_meta: FrameMetaSample | None,
    ) -> Bool[np.ndarray, " num_boxes"]:
        """All-true mask over the given boxes.

        Args:
            boxes: Box rows in base_link.
            frame_meta: Metadata of the frame, unused here.

        Returns:
            Boolean mask of true values, one per box.
        """
        return np.ones((len(boxes),), dtype=bool)


IDENTITY = IdentityFilter()


StateT = TypeVar("StateT")


class Metric(ABC, Generic[StateT]):
    """One injectable metric. Owns its computation and holds no accumulated state.

    A metric is a stateless strategy: it reads the synced ``state`` the suite
    builds and returns its slice of the report. ``stages`` declares when it runs
    and is configurable, so the same metric can be light at validation and full
    at test purely from config.
    ``filter`` is an optional region/selection axis (default ``None`` means
    whole-scene) by which the suite groups components and prefixes their keys.
    ``needs_ttc`` declares that the metric reads the per-box collision TTC, so
    a suite only runs its collision provider at stages where such a metric is
    active (TTC is expensive and test-only in practice). ``ttc_score_floor`` is
    the lowest prediction score whose TTC the metric ever reads: propagating a
    detection head's low-score tail costs more than everything else in the suite
    together, and a metric that only counts confident predictions does not need
    it. The default reads every prediction, so a metric that does not think
    about the floor stays correct. ``needs_boxes`` declares that the metric reads
    per-frame detection ground truth, so a suite can demand those annotations
    instead of caching empty placeholders. ``range_invariant`` declares that the
    metric's values do not depend on the radial window (a frame count, say), so
    the suite reports it once per filter slice instead of once per range.
    ``reads_frames`` declares that the metric reads the frames of its state in
    ``evaluate``. The point cloud suite caches the points of the split only for such
    a metric. The default is the safe one, a metric that reads none turns it off.
    """

    needs_ttc: bool = False
    ttc_score_floor: float = 0.0
    needs_boxes: bool = False
    range_invariant: bool = False
    reads_frames: bool = True

    def __init__(
        self,
        stages: tuple[str, ...] | list[str] = ("val", "test"),
        filter: MetricFilter | None = None,
    ) -> None:
        """Store the stages this metric runs in and its optional filter.

        Args:
            stages: Stage names this metric reports for. Each must name an
                :class:`EvalStage` value (``"val"`` or ``"test"``), an unknown
                name raises ``ValueError``.
            filter: Optional selection axis (e.g. a lanelet ``RegionFilter``).
                ``None`` means the whole-scene metric.
        """
        self.stages: frozenset[EvalStage] = frozenset(EvalStage(stage) for stage in stages)
        self.filter: MetricFilter = filter if filter is not None else IDENTITY

    @abstractmethod
    def evaluate(self, state: StateT, stage: EvalStage) -> MetricReport:
        """Compute this metric's values from the suite's synced ``state``.

        The metric records its values under bare names. The suite places them in
        the filter slice and range window it evaluated the state for.

        Args:
            state: State for one (filter, range) bucket.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.
        """


class MetricSuite(torchmetrics.Metric, ABC, Generic[StateT]):
    """Task state-engine that composes injected metrics.

    The suite owns the accumulated state (via ``add_state``), its cross-GPU sync
    (``_sync_dist``), and the per-range dispatch. It does not decide which metrics
    run: that list is injected. At ``compute`` it builds the state once overall
    and once per range, then asks each stage-applicable metric to ``evaluate``.

    Subclasses implement the task-specific parts only: ``add_state`` (in their
    ``__init__``), ``update``, ``state_for`` and ``requirements``. A suite that reports no
    filtered slices sets ``supports_filters`` to False and refuses a filtered component.
    """

    prefix: str = ""
    supports_filters: ClassVar[bool] = True

    full_state_update: bool = False

    def __init__(
        self,
        components: list[Metric[StateT]],
        ranges: tuple[MetricRange, ...] = (),
        prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Store the injected component metrics and ranges.

        Args:
            components: Metrics that compose this suite, run against its state.
                Empty logs nothing, which is almost always a misconfiguration.
            ranges: Radial windows. Every metric key is also emitted per range
                with a distance suffix.
            prefix: Overrides the class-level log prefix. Needed when two suites
                of the same class run side by side (e.g. an occlusion-split
                detection suite) so their keys land in distinct namespaces.
                The eval mixin fails loud on a prefix collision.
            **kwargs: Forwarded to ``torchmetrics.Metric`` (for example
                ``sync_on_compute``).

        Raises:
            ValueError: If a component sets a filter and the suite reports no filtered slices.
        """
        super().__init__(**kwargs)
        if prefix is not None:
            self.prefix = str(prefix)
        self.components = list(components)
        filtered = [
            type(component).__name__
            for component in self.components
            if component.filter is not IDENTITY
        ]
        if filtered and not self.supports_filters:
            raise ValueError(
                f"{type(self).__name__} reports no filtered slices, {filtered} set a filter."
            )
        self.ranges = tuple(ranges)
        self._stage = EvalStage.TEST
        # Availability-gated filters (lanelet region / collision area) register here so
        # the base can log per-filter frame coverage, empty means nothing to gate.
        self._coverage_filters: list[MetricFilter] = []
        # Frames accumulated by this suite, DDP-summed. The whole-scene source of
        # ``frame_count``: filter slices read ``region_frames_covered`` instead.
        self.add_state(
            "frames_seen", default=torch.zeros((), dtype=torch.long), dist_reduce_fx="sum"
        )
        if not self.components:
            logger.warning(
                "%s was constructed with no components, so it will log nothing.",
                type(self).__name__,
            )

        suffixes = [range_suffix(metric_range) for metric_range in self.ranges]
        duplicates = sorted(suffix for suffix in set(suffixes) if suffixes.count(suffix) > 1)
        if duplicates:
            raise ValueError(f"Range metric suffixes must be unique: {duplicates}")

    def _sync_dist(
        self,
        dist_sync_fn: Callable[..., list[Tensor]] = gather_all_tensors,
        process_group: Any | None = None,
    ) -> None:
        """Combine the states of every rank, called by torchmetrics before ``compute``.

        torchmetrics gathers a list state with one collective per element, so ranks that saw
        different numbers of frames would wait for each other forever. Here all the list states
        of the suite travel in one collective and are joined in the order of the ranks. The test
        samplers give every rank a consecutive part of the split, so that is the order one
        process accumulates the frames in.

        Args:
            dist_sync_fn: Gathers one tensor state from every rank.
            process_group: Process group to sync over, the group of the metric when ``None``.
        """
        group = process_group or self.process_group
        frame_states = {}
        for name, reduction in self._reductions.items():
            state = getattr(self, name)
            if isinstance(state, list):
                frame_states[name] = [element.cpu().numpy() for element in state]
                continue
            stacked = torch.stack(dist_sync_fn(state, group=group))
            setattr(self, name, stacked if reduction is None else reduction(stacked))
        if not frame_states:
            return
        rank_states = gather_from_ranks(frame_states, group)
        for name in frame_states:
            setattr(
                self,
                name,
                [
                    torch.from_numpy(element).to(self.device)
                    for states in rank_states
                    for element in states[name]
                ],
            )

    def bind_stage(self, stage: EvalStage) -> None:
        """Fix the stage this suite instance serves (the mixin clones per stage).

        Accumulation and required-key checks are stage-aware: a validation clone
        must not demand data that only test-stage components consume.

        Args:
            stage: Evaluation stage this instance accumulates and reports for.
        """
        self._stage = EvalStage(stage)

    def active_components(self) -> list[Metric[StateT]]:
        """Components that report at this suite instance's stage.

        Returns:
            Components whose configured stages include the bound stage.
        """
        return [component for component in self.components if self._stage in component.stages]

    def _filterable_components(self) -> list[Metric[StateT]]:
        """Components whose filters define this suite's filter axis.

        Subclasses that serve additional component lists from the same
        accumulation (e.g. a grouped view) override this so those filters are
        registered too.
        """
        return self.components

    def _register_component_filters(self) -> None:
        """Collect the distinct non-identity filters and their coverage counters.

        Fills ``_component_filters`` (the ordered distinct filters) and
        ``_filter_indices`` (filter cache key to its position). When any filter
        exists, the per-filter frame-coverage counters are registered and wired
        into the coverage log, so an availability-gated slice reported over fewer
        scenes than the whole-scene metrics is never silent. Subclasses call this
        once from ``__init__`` and build their own mask or bucket states on top.
        """
        self._component_filters: list[MetricFilter] = []
        self._filter_indices: dict[str, int] = {}
        for component in self._filterable_components():
            metric_filter = component.filter
            if metric_filter is IDENTITY:
                continue
            if not metric_filter.name:
                raise ValueError(
                    f"{type(metric_filter).__name__} on {type(component).__name__} has an "
                    "empty name, it would silently be applied as the identity."
                )
            if metric_filter.cache_key not in self._filter_indices:
                self._filter_indices[metric_filter.cache_key] = len(self._component_filters)
                self._component_filters.append(metric_filter)
        if self._component_filters:
            self._coverage_filters = self._component_filters
            self.add_state(
                "region_frames_seen",
                default=torch.zeros(len(self._component_filters), dtype=torch.long),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "region_frames_covered",
                default=torch.zeros(len(self._component_filters), dtype=torch.long),
                dist_reduce_fx="sum",
            )

    def _filter_index(self, metric_filter: MetricFilter) -> int | None:
        """Registered position of a filter, ``None`` for the identity.

        An unregistered filter is a configuration bug (its masks were never
        accumulated) and raises.
        """
        if not metric_filter.name:
            return None
        if metric_filter.cache_key not in self._filter_indices:
            raise ValueError(f"Unregistered filter {metric_filter.cache_key!r}.")
        return self._filter_indices[metric_filter.cache_key]

    def _stage_filter_keys(self) -> set[str]:
        """Cache keys of filters used by components active at this stage."""
        return {
            component.filter.cache_key
            for component in self._filterable_components()
            if self._stage in component.stages and component.filter.name
        }

    def _filters_need_frame_meta(self) -> bool:
        """Whether a filter active at this stage reads the frame metadata."""
        return any(
            component.filter.needs_frame_meta
            for component in self._filterable_components()
            if self._stage in component.stages
        )

    @abstractmethod
    def requirements(self) -> MetricRequirements:
        """What this suite needs from the eval output at its stage.

        The mixin checks it against the first batch, so a model whose output lacks
        a part a configured metric reads fails loud with both named.

        Returns:
            The requirements.
        """

    @abstractmethod
    def update(self, eval_output: EvalOutput) -> None:
        """Accumulate one batch into the suite's state.

        Args:
            eval_output: The typed eval output the model built for one batch.
        """

    @abstractmethod
    def state_for(self, metric_range: MetricRange | None, metric_filter: MetricFilter) -> StateT:
        """Build the state the metrics consume, for a range window and a filter.

        Args:
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's elements.

        Returns:
            State restricted to the requested (filter, range) bucket.
        """

    def compute(self) -> MetricReport:
        """Build state and run metrics across the filter and range axes.

        Components are grouped by filter so each filtered sub-state (and its
        memoized matching) is built once and shared by every component using it.

        Returns:
            The report across all components, filter slices and range windows.
        """
        self._log_coverage()
        return self._compute_report(self.active_components(), self.state_for)

    def _compute_report(self, components: list[Metric[StateT]], state_builder) -> MetricReport:
        """Run ``components`` across the filter and range axes of ``state_builder``.

        ``state_builder(range, filter)`` supplies the state. Parameterizing it
        lets a suite serve a second taxonomy view (e.g. behaviour groups) from
        the same accumulation.
        """
        report = MetricReport()
        for metric_filter, group_components in self._filter_groups(components):
            # Groups are keyed by cache_key but keys carry the filter's display
            # name: two same-name filters with different parameters must not
            # silently overwrite each other across groups, the merge rejects that.
            report.merge(self._run_group(metric_filter, group_components, state_builder))
        return report

    @staticmethod
    def _filter_groups(
        components: list[Metric[StateT]],
    ) -> list[tuple[MetricFilter, list[Metric[StateT]]]]:
        """Group the components that select the same elements.

        Args:
            components: Components of one view.

        Returns:
            Per ``cache_key``, the first filter carrying it and the components of the group.
        """
        groups: dict[str, tuple[MetricFilter, list[Metric[StateT]]]] = {}
        for component in components:
            metric_filter = component.filter
            groups.setdefault(metric_filter.cache_key, (metric_filter, []))[1].append(component)
        return list(groups.values())

    def _range_windows(self, component: Metric[StateT]) -> tuple[MetricRange | None, ...]:
        """The range windows a component reports at this stage.

        Args:
            component: Component to look up.

        Returns:
            ``None`` for the whole range and then every configured range, ``None`` alone for
            a range-invariant component, nothing for one that does not run at this stage.
        """
        if self._stage not in component.stages:
            return ()
        return (None,) if component.range_invariant else (None, *self.ranges)

    def _note_frame(self) -> None:
        """Tally one accumulated frame. Subclasses call this once per frame in ``update``."""
        self.frames_seen += 1

    def frame_count(self, metric_filter: MetricFilter) -> int:
        """Frames the given filter's slice holds, after the DDP sync.

        The identity filter sees every accumulated frame. A registered filter sees
        the frames it covered, read from the coverage counter the suite already
        keeps, so a slice's frame count and its coverage log never disagree.

        Args:
            metric_filter: Filter whose slice is being built.

        Returns:
            The number of frames in the slice.
        """
        index = self._filter_index(metric_filter)
        if index is None:
            return int(self.frames_seen.item())
        return int(self.region_frames_covered[index].item())

    def _note_frame_coverage(self, index: int, available: bool) -> None:
        """Tally one frame for an availability-gated filter.

        ``region_frames_seen`` / ``region_frames_covered`` are DDP-summed counters
        the suite registers alongside its filters. The caller invokes this only for
        filters active at this stage, so ``seen`` counts the frames the slice could
        have used and ``covered`` the frames it did.
        """
        self.region_frames_seen[index] += 1
        if available:
            self.region_frames_covered[index] += 1

    def _frame_available(
        self, index: int, metric_filter: MetricFilter, frame_meta: FrameMetaSample | None
    ) -> bool:
        """Whether the filter covers one frame, tallying its coverage.

        Coverage is tallied for the filter at ``index`` either way, so a slice
        reported over fewer scenes is never silent.

        Args:
            index: Position of the filter in the registered component filters.
            metric_filter: The filter asked about the frame.
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            Whether the frame enters the filter's slice.
        """
        available = self._filter_available(metric_filter, frame_meta)
        self._note_frame_coverage(index, available)
        return available

    @staticmethod
    def _filter_available(metric_filter: MetricFilter, frame_meta: FrameMetaSample | None) -> bool:
        """Whether the filter covers one frame, checking its metadata first.

        The check lives here and not only in the filters, so a filter that sets
        ``needs_frame_meta`` and forgets ``require_frame_meta`` cannot count a
        frame without metadata as covered.

        Args:
            metric_filter: The filter asked about the frame.
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.

        Returns:
            Whether the frame enters the filter's slice.

        Raises:
            ValueError: If the filter reads the metadata and the frame carries none.
        """
        if metric_filter.needs_frame_meta:
            metric_filter.require_frame_meta(frame_meta)
        return metric_filter.available(frame_meta)

    @staticmethod
    def _keep_points(
        metric_filter: MetricFilter,
        xyz: Float[Tensor, "num_points 3"],
        frame_meta: FrameMetaSample | None,
        host_xyz: Callable[[], Float[np.ndarray, "num_points 3"]],
    ) -> Bool[Tensor, " num_points"]:
        """The filter's keep-mask of a frame's points, as a boolean tensor on their device.

        A filter that accepts tensors gets ``xyz`` as it is; any other gets the host array
        ``host_xyz`` returns, which the caller makes once per frame.

        Args:
            metric_filter: The filter to ask.
            xyz: The frame's point positions, on the model's device.
            frame_meta: Metadata of the frame, ``None`` when the dataset attached none.
            host_xyz: Returns ``xyz`` as a NumPy array on the host.

        Returns:
            Boolean mask over the points, on the device of ``xyz``.
        """
        points = xyz if metric_filter.accepts_tensors else host_xyz()
        return torch.as_tensor(
            metric_filter.keep_points(points, frame_meta), dtype=torch.bool, device=xyz.device
        )

    def _log_coverage(self) -> None:
        """Log per-filter frame coverage once per epoch.

        Availability-gated filters exclude frames whose scene has no lanelet map.
        Coverage is always reported (``covered / seen``) so it is clear how much of
        the data a slice used. When frames were dropped it escalates to a warning,
        so a slice reported over fewer scenes than the whole-scene metrics is never
        silent.
        """
        if not self._coverage_filters or not rank_zero():
            return
        seen = self.region_frames_seen.tolist()
        covered = self.region_frames_covered.tolist()
        for metric_filter, n_seen, n_covered in zip(
            self._coverage_filters, seen, covered, strict=True
        ):
            if not n_seen:
                continue
            if n_covered < n_seen:
                logger.warning(
                    "Filter %r ran on %d/%d frames, %d frame(s) in scenes without a "
                    "lanelet map were excluded from its slice (whole-scene metrics keep them).",
                    metric_filter.name,
                    n_covered,
                    n_seen,
                    n_seen - n_covered,
                )
            else:
                logger.info(
                    "Filter %r ran on %d/%d frames (full map coverage).",
                    metric_filter.name,
                    n_covered,
                    n_seen,
                )

    def _run_group(
        self, metric_filter: MetricFilter, components: list[Metric[StateT]], state_builder
    ) -> MetricReport:
        windows: list[tuple[MetricRange | None, str]] = [(None, "")]
        windows += [(metric_range, range_suffix(metric_range)) for metric_range in self.ranges]
        report = MetricReport()
        for metric_range, suffix in windows:
            state = state_builder(metric_range, metric_filter)
            for component in components:
                if metric_range not in self._range_windows(component):
                    continue
                # Keys are placed under the component's OWN filter name: filters
                # are grouped by cache_key (equal masks), but two same-mask
                # filters may carry different display names.
                report.merge(
                    component.evaluate(state, self._stage),
                    range_suffix=suffix,
                    filter_name=component.filter.name,
                )
        return report

    def runs_at(self, stage: EvalStage) -> bool:
        """Whether any component reports at ``stage``.

        Lets the mixin skip both accumulation and reporting for a suite that is
        inert at this stage, so a heavy test-only suite never fills during
        validation.

        Args:
            stage: Evaluation stage to probe.

        Returns:
            Whether at least one component reports at ``stage``.
        """
        return any(stage in component.stages for component in self.components)

    def result(self, stage: EvalStage) -> MetricReport:
        """Set the reporting stage and compute. torchmetrics syncs inside compute.

        Call once per epoch on a freshly ``reset`` suite. The mixin clones a suite
        per stage, so a single instance only ever reports for one stage.

        Args:
            stage: Evaluation stage to report for.

        Returns:
            The suite's report, keys placed in their filter slice and range window.
        """
        self._stage = stage
        return self.compute()
