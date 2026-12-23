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

"""Test-only point segmentation suite for spatial metrics.

The confusion matrix is enough for IoU, accuracy and precision-recall, but not for the
driving-aware metrics: they need where the errors are (spatial clusters, neighbourhood
tolerance, points inside a detection box) and how confident the model was.

The suite reads per point, per frame: coordinates, predicted and target labels as int16,
the probability of the reported prediction and the normalized entropy, plus the frame's
detection GT boxes. The two uncertainty scalars are reduced from the softmax at update, the
full ``(N, C)`` distribution is never kept.

A :class:`FrameStatisticsMetric` gets every frame of its buckets at update and adds it to
its statistics, which are all the suite keeps of that frame. A metric that implements
``evaluate`` alone reads every frame at epoch end, and only for such a metric the suite
caches the points of the whole split.

A grouped view folds the labels onto the behaviour taxonomy when a frame is sliced and
reads its own uncertainty scalars, reduced at update from the group-marginalized
distribution, under a ``grouped/`` key prefix.

With ``frame_workers`` above zero, worker processes slice the frames and compute their
statistics while the model runs on the next batch. The suite adds each frame's statistics to
the totals in the order the frames arrived, so the report does not depend on the number of
workers.

Test only and single rank, statistics and cache are CPU held. Validation uses the
confusion suite.
"""

from __future__ import annotations

import dataclasses
import hashlib
import multiprocessing
import pickle
from abc import abstractmethod
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel, ConfigDict, model_validator

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics.base import (
    IDENTITY,
    EvalStage,
    Metric,
    MetricFilter,
    MetricRange,
    MetricSuite,
)
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.class_groups import fold_labels, fold_labels_tensor
from autoware_ml.metrics.eval_output import MIN_BOX_PARAMS, EvalOutput, MetricRequirements
from autoware_ml.metrics.report import MetricReport

StatisticsT = TypeVar("StatisticsT")


def _reduce_scores(
    scores: Float[torch.Tensor, "num_points num_classes"], pred: Int[torch.Tensor, " num_points"]
) -> tuple[Float[torch.Tensor, " num_points"], Float[torch.Tensor, " num_points"]]:
    """Per-point confidence and normalized entropy, on the device of the scores.

    Args:
        scores: ``(N, C)`` softmax probabilities per point. Logits would read as
            probabilities here and both outputs would be wrong, so ``update``
            rejects rows that do not sum to one.
        pred: ``(N,)`` reported class per point, indexing the score columns.

    Returns:
        The probability the distribution gives the reported class, and the
        entropy normalized by ``log`` of the distribution's width.
    """
    probs = scores.clamp(1e-12, 1.0)
    entropy = -(probs * probs.log()).sum(dim=1) / float(np.log(scores.shape[1]))
    confidence = (
        scores.gather(1, pred.unsqueeze(1)).squeeze(1) if pred.shape[0] else scores.new_zeros(0)
    )
    return confidence, entropy


class FramePoints(BaseModel):
    """
    The points of one frame, with the detection ground truth boxes of that frame.

    Attributes:
      coord: Point coordinates in the frame of the points, ``x``, ``y``, ``z`` first.
      pred: Predicted class of every point.
      target: Ground truth class of every point, the ignore index included.
      confidence: Probability the model gives the reported class of every point, reduced from
        the full distribution at update.
      entropy: Predictive entropy of every point normalized to ``[0, 1]``, reduced likewise.
      gt_boxes: Detection ground truth boxes of the frame, 7 or more parameters each. Empty
        for a frame without objects.
      gt_box_labels: Class index of every detection ground truth box.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    coord: Float[np.ndarray, "num_points num_coord"]
    pred: Int[np.ndarray, " num_points"]
    target: Int[np.ndarray, " num_points"]
    confidence: Float[np.ndarray, " num_points"]
    entropy: Float[np.ndarray, " num_points"]
    gt_boxes: Float[np.ndarray, "num_gt_boxes num_box_params"]
    gt_box_labels: Int[np.ndarray, " num_gt_boxes"]

    @model_validator(mode="after")
    def _check_points_and_boxes(self) -> FramePoints:
        """Check that every per-point array describes the same points, and the boxes agree."""
        num_points = self.coord.shape[0]
        if self.coord.shape[1] < 3:
            raise ValueError(
                f"coord needs x, y and z per point, got {self.coord.shape[1]} columns."
            )
        for name, array in (
            ("pred", self.pred),
            ("target", self.target),
            ("confidence", self.confidence),
            ("entropy", self.entropy),
        ):
            if array.shape[0] != num_points:
                raise ValueError(
                    f"{name} carries {array.shape[0]} rows for {num_points} points, every "
                    "per-point array must describe the same points."
                )
        if self.gt_boxes.shape[1] < MIN_BOX_PARAMS:
            raise ValueError(
                f"gt_boxes need at least {MIN_BOX_PARAMS} parameters per box, got "
                f"{self.gt_boxes.shape[1]}."
            )
        if self.gt_box_labels.shape[0] != self.gt_boxes.shape[0]:
            raise ValueError(
                f"gt_box_labels describe {self.gt_box_labels.shape[0]} boxes, gt_boxes "
                f"{self.gt_boxes.shape[0]}."
            )
        return self


@dataclass(frozen=True)
class PointClassView:
    """The class taxonomy the points of a state are labelled in.

    Attributes:
        num_classes: Number of classes of the view.
        ignore_index: Target label excluded from every metric.
        class_names: Ordered class names of the view for metric keys, or ``None``.
    """

    num_classes: int
    ignore_index: int
    class_names: tuple[str, ...] | None


@dataclass
class PointCloudSeg3DState:
    """One (filter, range) bucket of the suite, handed to each point-level metric.

    In a grouped suite the per-point labels and uncertainty scalars are already
    folded onto the behaviour taxonomy, so ``class_names`` are the grouped names
    and metrics read the frames unchanged. ``num_frames`` is the suite's frame
    count for the bucket's filter: a frame the filter could not cover is not part
    of the bucket.

    ``statistics`` holds what the suite added up at update for each
    :class:`FrameStatisticsMetric` of the bucket, keyed by the ``id`` of the metric.
    ``frames`` is empty unless a component of the suite reads the raw points at
    epoch end, and then holds one entry for every frame of the bucket.
    """

    frames: list[FramePoints]
    num_classes: int
    ignore_index: int
    class_names: tuple[str, ...] | None
    num_frames: int
    statistics: dict[int, Any] | None = None

    @property
    def class_view(self) -> PointClassView:
        """The taxonomy the frames and statistics of this state are labelled in."""
        return PointClassView(
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            class_names=self.class_names,
        )


class FrameStatisticsMetric(Metric[PointCloudSeg3DState], Generic[StatisticsT]):
    """A point metric that reports from statistics it adds up frame by frame.

    The suite hands every frame of a bucket to ``add_frame`` at update and keeps the
    statistics alone, so the points of a frame are released once its statistics are
    computed. A metric that implements ``evaluate`` itself reads every frame at epoch
    end instead, and the suite then holds the points of the whole split for it.

    ``add_frame`` gets one frame on empty statistics, possibly in a worker process, so
    it must not depend on other frames or keep anything on the metric. The suite adds
    the result to the bucket's totals with ``merge_statistics``, in the order the frames
    were evaluated, so a floating-point sum comes out the same for every number of
    workers. The default ``merge_statistics`` adds the statistics field by field.
    """

    reads_frames = False

    @abstractmethod
    def new_statistics(self, view: PointClassView) -> StatisticsT:
        """Build the statistics of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            The empty statistics.
        """

    @abstractmethod
    def add_frame(self, statistics: StatisticsT, frame: FramePoints, view: PointClassView) -> None:
        """Add one frame of the bucket to its statistics, in place.

        Args:
            statistics: Empty statistics, as ``new_statistics`` built them.
            frame: Points and boxes of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """

    def merge_statistics(
        self, statistics: StatisticsT, frame_statistics: StatisticsT
    ) -> StatisticsT:
        """Add the statistics of one frame to the statistics of the bucket.

        The default adds the two field by field with :func:`add_statistics`. Override it
        when the statistics are not a sum over frames.

        Args:
            statistics: Statistics of the bucket so far, changed in place where possible.
            frame_statistics: What ``add_frame`` made of one frame on empty statistics.

        Returns:
            The statistics of the bucket with the frame added.
        """
        return add_statistics(statistics, frame_statistics)

    @abstractmethod
    def report(self, statistics: StatisticsT, view: PointClassView) -> MetricReport:
        """Compute this metric's values from the statistics of one bucket.

        Args:
            statistics: Statistics of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            This metric's report.
        """

    def evaluate(self, state: PointCloudSeg3DState, stage: EvalStage) -> MetricReport:
        """Report from the statistics of the state, or add up the frames of one without.

        The suite hands out statistics with every state, a state built by hand may hold
        frames alone.

        Args:
            state: State for one (filter, range) bucket.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.

        Raises:
            KeyError: If the state holds statistics, but none of this metric.
        """
        view = state.class_view
        if state.statistics is not None:
            return self.report(state.statistics[id(self)], view)
        statistics = self.new_statistics(view)
        for frame in state.frames:
            frame_statistics = self.new_statistics(view)
            self.add_frame(frame_statistics, frame, view)
            statistics = self.merge_statistics(statistics, frame_statistics)
        return self.report(statistics, view)


def add_statistics(total: Any, part: Any) -> Any:
    """Add the statistics ``part`` to ``total``, field by field.

    Arrays add element-wise in place, numbers add, lists are extended and dictionaries
    and dataclasses add value by value. Both sides must have the same structure.

    Args:
        total: Statistics so far, changed in place where the type allows.
        part: Statistics of the same structure to add.

    Returns:
        ``total`` with ``part`` added, the same object unless it is a number.

    Raises:
        TypeError: If the two sides differ in type or hold a type that has no sum.
        ValueError: If two arrays have different shapes or two dictionaries different keys.
    """
    if type(total) is not type(part) and not (
        isinstance(total, (int, float, np.number)) and isinstance(part, (int, float, np.number))
    ):
        raise TypeError(
            f"Cannot add statistics of type {type(part).__name__} to {type(total).__name__}."
        )
    if dataclasses.is_dataclass(total) and not isinstance(total, type):
        for field in dataclasses.fields(total):
            setattr(
                total,
                field.name,
                add_statistics(getattr(total, field.name), getattr(part, field.name)),
            )
        return total
    if isinstance(total, np.ndarray):
        if total.shape != part.shape:
            raise ValueError(
                f"Cannot add statistics arrays of shapes {total.shape} and {part.shape}."
            )
        total += part
        return total
    if isinstance(total, list):
        total.extend(part)
        return total
    if isinstance(total, dict):
        if total.keys() != part.keys():
            raise ValueError("Cannot add statistics dictionaries with different keys.")
        for key in total:
            total[key] = add_statistics(total[key], part[key])
        return total
    if isinstance(total, (int, float, np.number)) and not isinstance(total, bool):
        return total + part
    raise TypeError(f"Statistics of type {type(total).__name__} have no sum.")


_StatisticsKey = tuple[str, int, "MetricRange | None"]


@dataclass
class _BucketPlan:
    """One bucket of a view and the frame-statistics metrics that report it.

    Attributes:
        column: Mask column of the bucket's filter, ``None`` for the whole scene.
        metric_range: Radial window of the bucket, ``None`` for no clipping.
        positions: Positions of the metrics among the view's components.
    """

    column: int | None
    metric_range: MetricRange | None
    positions: list[int]


@dataclass
class _ViewPlan:
    """The frame-statistics metrics of one taxonomy view and how to slice a frame for them.

    Attributes:
        view: Class taxonomy of the view.
        fold_lut: LUT folding the trained labels onto the view, ``None`` for the per-class
            view.
        metrics: The metrics by their position among the view's components.
        buckets: The buckets they report. Metrics that share a filter and a range window
            share a bucket, so the frame is sliced once for them.
    """

    view: PointClassView
    fold_lut: Int[np.ndarray, " num_trained_classes"] | None
    metrics: dict[int, FrameStatisticsMetric[Any]]
    buckets: list[_BucketPlan]


@dataclass
class FrameStatisticsPlan:
    """What the frame-statistics metrics of one stage make of a frame.

    Holds no statistics, so its pickle is the same for every frame and a worker process
    unpickles it once.

    Attributes:
        views: One plan per taxonomy view, by the name of the view.
    """

    views: dict[str, _ViewPlan]

    def frame_statistics(
        self,
        coord: Float[np.ndarray, "num_points num_coord"],
        pred: Int[np.ndarray, " num_points"],
        target: Int[np.ndarray, " num_points"],
        scalars: dict[
            str, tuple[Float[np.ndarray, " num_points"], Float[np.ndarray, " num_points"]]
        ],
        boxes: Float[np.ndarray, "num_gt_boxes num_box_params"],
        labels: Int[np.ndarray, " num_gt_boxes"],
        point_masks: Bool[np.ndarray, "num_points num_filters"] | None,
        box_masks: Bool[np.ndarray, "num_gt_boxes num_filters"] | None,
        available: list[bool],
    ) -> dict[_StatisticsKey, Any]:
        """The statistics of one frame, for every bucket a frame-statistics metric reports.

        The frame is sliced once for every (view, filter, range window) that such a metric
        reports, and each metric of the bucket adds the slice to empty statistics. A frame
        a filter could not cover is left out of that filter's buckets.

        Args:
            coord: Point coordinates of the frame.
            pred: Predicted class of every point.
            target: Ground truth class of every point.
            scalars: Per view name, the confidence and the entropy of every point.
            boxes: Detection ground truth boxes of the frame.
            labels: Class index of every detection ground truth box.
            point_masks: One keep-mask column per filter for the points, ``None`` when
                the stage reads no filter.
            box_masks: The same for the boxes.
            available: Per filter, whether it covered this frame.

        Returns:
            Per (view, position of the metric, range window), the frame's statistics.
        """
        statistics: dict[_StatisticsKey, Any] = {}
        for view_name, view_plan in self.views.items():
            confidence_values, entropy_values = scalars[view_name]
            for bucket in view_plan.buckets:
                column = bucket.column
                if column is not None and not (available and available[column]):
                    continue
                sliced = slice_frame(
                    coord,
                    pred,
                    target,
                    confidence_values,
                    entropy_values,
                    boxes,
                    labels,
                    bucket.metric_range,
                    None if column is None or point_masks is None else point_masks[:, column],
                    None if column is None or box_masks is None else box_masks[:, column],
                    fold_lut=view_plan.fold_lut,
                )
                for position in bucket.positions:
                    metric = view_plan.metrics[position]
                    frame_statistics = metric.new_statistics(view_plan.view)
                    metric.add_frame(frame_statistics, sliced, view_plan.view)
                    statistics[(view_name, position, bucket.metric_range)] = frame_statistics
        return statistics


@dataclass
class _StagePlan:
    """The frame-statistics plan of one stage, with its pickle for the worker processes.

    Attributes:
        stage: Stage the plan was built for.
        plan: The plan.
        plan_pickle: The pickled plan, empty when the suite has no worker processes.
        digest: Digest of ``plan_pickle``.
    """

    stage: EvalStage
    plan: FrameStatisticsPlan
    plan_pickle: bytes
    digest: str


# Frames a suite leaves in the pool per worker before it waits for the oldest one. Each
# holds the arrays of one frame, so this bounds the memory of the queue.
_PENDING_FRAMES_PER_WORKER = 4
# Worker pools by worker count, shared by every suite of the process. Each is started on
# first use and stopped when the interpreter exits.
_FRAME_POOLS: dict[int, ProcessPoolExecutor] = {}
# The plans a worker process has unpickled, by the digest of their pickle.
_WORKER_PLANS: dict[str, FrameStatisticsPlan] = {}


def _start_frame_worker() -> None:
    """Keep a worker on one thread: the pool already uses the other cores."""
    torch.set_num_threads(1)


def frame_pool(workers: int) -> ProcessPoolExecutor:
    """The process pool of ``workers`` processes that computes frame statistics.

    The workers are spawned rather than forked: the test process holds CUDA and
    dataloader threads, which a forked child would inherit in an unknown state.

    Args:
        workers: Number of worker processes.

    Returns:
        The pool, started on the first call for this worker count.
    """
    pool = _FRAME_POOLS.get(workers)
    if pool is None:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_frame_worker,
        )
        _FRAME_POOLS[workers] = pool
    return pool


@contextmanager
def _dropping_a_broken_pool(workers: int) -> Iterator[None]:
    """Forget the pool of ``workers`` processes when the enclosed call finds it broken.

    A pool breaks for good when one of its processes is killed. The error still reaches
    the caller, the next suite starts a new pool.

    Args:
        workers: Number of worker processes of the pool.
    """
    try:
        yield
    except BrokenProcessPool:
        _FRAME_POOLS.pop(workers, None)
        raise


def _frame_statistics_in_worker(
    digest: str, plan_pickle: bytes, frame: tuple[Any, ...]
) -> dict[_StatisticsKey, Any]:
    """Run :meth:`FrameStatisticsPlan.frame_statistics` in a worker process.

    Args:
        digest: Digest of ``plan_pickle``, under which the worker keeps the plan.
        plan_pickle: The pickled plan, unpickled once per worker.
        frame: Arguments of ``frame_statistics``.

    Returns:
        The frame's statistics.
    """
    plan = _WORKER_PLANS.get(digest)
    if plan is None:
        plan = pickle.loads(plan_pickle)
        _WORKER_PLANS[digest] = plan
    return plan.frame_statistics(*frame)


_PER_CLASS_VIEW = "per_class"
_GROUPED_VIEW = "grouped"


class Segmentation3DPointCloudMetricSuite(MetricSuite[PointCloudSeg3DState]):
    """Adds every test frame to the statistics of the point-level metrics, per bucket.

    Point-level metrics (error clusters, neighbourhood-tolerant error, partial
    detection, calibration, entropy) are injected as components. The raw points of
    the split are cached only when a component reads them at epoch end.
    """

    prefix = "seg3d_pt"

    _FRAME_FIELDS = (
        "coord",
        "pred",
        "target",
        "confidence",
        "entropy",
        "gt_boxes",
        "gt_box_labels",
    )

    def __init__(
        self,
        components: list[Metric[PointCloudSeg3DState]],
        num_classes: int,
        ignore_index: int = -1,
        class_names: tuple[str, ...] | None = None,
        ranges: tuple[MetricRange, ...] = (
            MetricRange("0-50m", 0.0, 50.0),
            MetricRange("50-90m", 50.0, 90.0),
            MetricRange("90-121m", 90.0, 121.0),
            MetricRange("0-121m", 0.0, 121.0),
        ),
        class_table: Segmentation3DClassTable | None = None,
        grouped_components: list[Metric[PointCloudSeg3DState]] | None = None,
        frame_workers: int = 0,
        **kwargs: Any,
    ) -> None:
        """Validate the taxonomy setup and register the states of the raw point cache.

        Args:
            components: Injected point-level metrics, as in :class:`MetricSuite`.
            num_classes: Number of trained classes the score columns carry.
            ignore_index: Target label excluded from every metric.
            class_names: Ordered class names of length ``num_classes`` for metric keys, or
                ``None``.
            ranges: Radial windows every key is also emitted for.
            class_table: Behaviour groups of the classes of ``class_names``, defining the
                folded view. Comes together with ``grouped_components``.
            grouped_components: Metrics reading the behaviour-group view under the
                ``grouped/`` key prefix.
            frame_workers: Worker processes that compute the frame statistics. ``0``
                computes them in the calling process. The report is the same for every
                value.
            **kwargs: Forwarded to :class:`MetricSuite`.
        """
        super().__init__(components=components, ranges=ranges, **kwargs)
        self._frame_workers = int(frame_workers)
        if self._frame_workers < 0:
            raise ValueError(f"frame_workers must be >= 0, got {frame_workers}.")
        self.num_classes = int(num_classes)
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2 (entropy is normalized by log C).")
        self.ignore_index = int(ignore_index)
        self.class_names = tuple(class_names) if class_names is not None else None
        if self.class_names is not None and len(self.class_names) != self.num_classes:
            # Too few names would mix named and class_{index} keys in one report.
            raise ValueError(
                f"class_names names {len(self.class_names)} classes, num_classes is "
                f"{self.num_classes}."
            )
        # The behaviour-group view is served from the same accumulation: labels
        # are folded when a frame is sliced, and only the grouped uncertainty scalars
        # (which need the full softmax) are reduced at update alongside the
        # per-class ones. grouped_components read that view under grouped/.
        self._grouped_components = list(grouped_components) if grouped_components else []
        if (class_table is None) != (not self._grouped_components):
            raise ValueError(
                "class_table and grouped_components come together: the groups define "
                "the folded view, the components read it."
            )
        if class_table is not None:
            class_table.check_class_names(self.class_names)
        self._group_lut, self._grouped_names = (
            (class_table.group_index, class_table.group_names) if class_table else (None, None)
        )
        if self._group_lut is not None:
            if len(self._grouped_names) < 2:
                raise ValueError("class_table must keep >= 2 groups (entropy normalization).")
            # Column-folding matrix marginalizing scores over grouped members.
            fold = np.zeros((self.num_classes, len(self._grouped_names)), dtype=np.float32)
            fold[np.arange(self.num_classes), self._group_lut] = 1.0
            self._score_fold = fold
            self.add_state("grouped_confidence", default=[], dist_reduce_fx=None)
            self.add_state("grouped_entropy", default=[], dist_reduce_fx=None)
        for name in self._FRAME_FIELDS:
            self.add_state(name, default=[], dist_reduce_fx=None)
        # What the frame-statistics components added up so far, per view, position of
        # the component in its view and range window. Host held and not a registered
        # state: the suite is single process, see _require_single_process.
        self._statistics: dict[_StatisticsKey, Any] = {}
        # Frames handed to the worker pool whose statistics are not added yet, oldest
        # first, and the plan of the stage.
        self._pending: deque[Future[dict[_StatisticsKey, Any]]] = deque()
        self._plan: _StagePlan | None = None

        # Filters, resolved to per-point keep-masks at update time (see the
        # detection suite for the same DDP-safe pattern).
        self._register_component_filters()
        if self._component_filters:
            self.add_state("region_masks", default=[], dist_reduce_fx=None)
            self.add_state("box_region_masks", default=[], dist_reduce_fx=None)
            # Per frame, per filter: did the filter cover this frame? An uncovered
            # frame (scene without a lanelet map) is omitted from the slice
            # entirely, not kept with an empty mask, so per-frame counts over a
            # slice only see the frames it could use.
            self.add_state("region_available", default=[], dist_reduce_fx=None)

    def _filterable_components(self) -> list[Metric[PointCloudSeg3DState]]:
        """Both views' components: the grouped ones read the same masks."""
        return [*self.components, *self._grouped_components]

    def _active_grouped_components(self) -> list[Metric[PointCloudSeg3DState]]:
        return [
            component for component in self._grouped_components if self._stage in component.stages
        ]

    def _needs_boxes(self) -> bool:
        """Whether a component reporting at this stage reads the detection GT.

        Stage-scoped like the filter keys: a test-only box reader must not make
        another stage demand annotations it never reports on.
        """
        return any(
            component.needs_boxes
            for component in (*self.active_components(), *self._active_grouped_components())
        )

    def _keeps_raw_points(self) -> bool:
        """Whether a component reporting at this stage reads the points at epoch end."""
        return any(
            component.reads_frames
            for component in (*self.active_components(), *self._active_grouped_components())
        )

    def _statistics_views(
        self,
    ) -> list[tuple[str, list[Metric[PointCloudSeg3DState]], PointClassView, np.ndarray | None]]:
        """The per-class view and, when configured, the grouped one.

        Returns:
            Per view its name, its components, its taxonomy and the LUT folding the
            trained labels onto it, ``None`` for the per-class view.
        """
        views: list[
            tuple[str, list[Metric[PointCloudSeg3DState]], PointClassView, np.ndarray | None]
        ] = [
            (
                _PER_CLASS_VIEW,
                self.components,
                PointClassView(self.num_classes, self.ignore_index, self.class_names),
                None,
            )
        ]
        if self._group_lut is not None:
            views.append(
                (
                    _GROUPED_VIEW,
                    self._grouped_components,
                    PointClassView(
                        len(self._grouped_names), self.ignore_index, self._grouped_names
                    ),
                    self._group_lut,
                )
            )
        return views

    def reset(self) -> None:
        """Drop the statistics and the frames still in the pool with the registered states."""
        super().reset()
        for future in self._pending:
            future.cancel()
        self._pending = deque()
        self._statistics = {}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse a call of the suite itself, which would drop the statistics.

        torchmetrics computes the value of the batch by resetting the metric in the
        middle of ``forward`` and restoring its registered states afterwards. The
        statistics are not a registered state, so they would not come back.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Segmentation3DPointCloudMetricSuite reports once per epoch: call update() for "
            "every batch and result() at the end, not the suite itself."
        )

    def runs_at(self, stage) -> bool:
        """Whether any component, per-class or grouped, reports at ``stage``.

        Args:
            stage: Evaluation stage to probe.

        Returns:
            Whether at least one component reports at ``stage``.
        """
        return super().runs_at(stage) or any(
            stage in component.stages for component in self._grouped_components
        )

    def requirements(self) -> MetricRequirements:
        """The segmentation frames with their scores, plus what the config reads.

        Returns:
            The requirements at this suite instance's stage.
        """
        return MetricRequirements(
            segmentation3d=True,
            scores=True,
            frame_meta=self._filters_need_frame_meta(),
            gt_boxes=self._needs_boxes(),
        )

    @staticmethod
    def _require_single_process() -> None:
        """The statistics and the raw point cache are CPU-held and single-process.

        The statistics are not synced across ranks, and the cache's list states would
        need one collective per frame and would replicate the full multi-gigabyte
        cache onto every rank. Run the test stage on one device instead of silently
        reporting one rank's share (or paying or crashing on that sync).
        """
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError(
                "Segmentation3DPointCloudMetricSuite holds its statistics and raw "
                "per-point data on one process, run the test stage on a single device."
            )

    def compute(self) -> MetricReport:
        """Per-class components on the trained view, grouped ones under ``grouped/``.

        Also guards the sync path: a rank that saw no batches never ran update.

        Returns:
            The suite's report, the grouped view's keys under the ``grouped`` view.
        """
        self._require_single_process()
        self._add_pending_statistics(wait_for_all=True)
        report = super().compute()
        grouped_active = self._active_grouped_components()
        if grouped_active:
            report.merge(
                self._compute_report(grouped_active, self._grouped_state_for), view="grouped"
            )
        return report

    def update(self, eval_output: EvalOutput) -> None:
        """Add one batch of frames to the statistics, and to the cache if it is read.

        The softmax is reduced on its own device, so only the per-point scalars cross to
        the CPU.

        Args:
            eval_output: The typed eval output the model built for one batch.
        """
        self._require_single_process()
        output = eval_output.segmentation3d
        if output is None:
            raise ValueError(
                "The point cloud suite needs the segmentation3d frames, the eval output "
                "carries none."
            )
        active = self._stage_filter_keys()
        needs_boxes = self._needs_boxes()
        keeps_raw_points = self._keeps_raw_points()
        for frame in output.frames:
            if not frame.scored:
                continue
            if frame.scores is None:
                raise ValueError(
                    "The point cloud suite reads the per-class scores of every point, the "
                    "segmentation predictions of the model must carry them."
                )
            coord = frame.coord.detach().to(dtype=torch.float32)
            pred = frame.pred.detach().reshape(-1).to(dtype=torch.long)
            target = frame.target.detach().reshape(-1).to(dtype=torch.long)
            scores = frame.scores.detach().to(dtype=torch.float32)
            num_points = coord.shape[0]
            if num_points and scores.shape[1] != self.num_classes:
                raise ValueError(
                    f"scores carry {scores.shape[1]} columns for {self.num_classes} "
                    "classes, entropy normalization and the cache would silently drift."
                )
            if num_points:
                row_sums = scores.sum(dim=1)
                if float(scores.min()) < 0.0 or not torch.allclose(
                    row_sums, torch.ones_like(row_sums), atol=1e-3
                ):
                    raise ValueError(
                        "scores must be softmax probabilities, the confidence and the "
                        "grouped fold read them as such."
                    )
            if num_points:
                pred_min, pred_max = (int(v) for v in torch.aminmax(pred))
                if pred_min < 0 or pred_max >= scores.shape[1]:
                    raise ValueError("predicted labels must index the score columns.")
                target_min, target_max = (int(v) for v in torch.aminmax(target))
                if target_min < -(2**15) or target_max >= 2**15:
                    raise ValueError("target labels exceed the int16 cache range.")
            boxes = frame.gt_boxes
            labels = frame.gt_box_labels
            if needs_boxes and (boxes is None or labels is None):
                raise ValueError(
                    "a configured component reads detection ground truth, the segmentation "
                    "frames must carry gt_boxes and gt_box_labels (empty tensors for a frame "
                    "without objects)."
                )
            confidence_values, entropy = _reduce_scores(scores, pred)
            coord_cpu = coord.cpu()
            pred_cpu = pred.to(torch.int16).cpu()
            target_cpu = target.to(torch.int16).cpu()
            confidence_cpu = confidence_values.cpu()
            entropy_cpu = entropy.to(torch.float32).cpu()
            boxes_cpu = (
                torch.zeros((0, 7), dtype=torch.float32)
                if boxes is None
                else boxes.detach().to(dtype=torch.float32).cpu()
            )
            labels_cpu = (
                torch.zeros((0,), dtype=torch.long)
                if labels is None
                else labels.detach().to(dtype=torch.long).cpu()
            )
            grouped_confidence_cpu = None
            grouped_entropy_cpu = None
            if self._group_lut is not None:
                folded_scores = scores @ torch.as_tensor(self._score_fold, device=scores.device)
                folded_pred = fold_labels_tensor(pred, self._group_lut)
                grouped_confidence, grouped_entropy = _reduce_scores(folded_scores, folded_pred)
                grouped_confidence_cpu = grouped_confidence.cpu()
                grouped_entropy_cpu = grouped_entropy.to(torch.float32).cpu()

            # The one validation of the frame, before anything is kept. slice_frame only slices
            # and folds these arrays for each bucket, so it builds its FramePoints unchecked.
            scalars = {_PER_CLASS_VIEW: (confidence_cpu, entropy_cpu)}
            if grouped_confidence_cpu is not None and grouped_entropy_cpu is not None:
                scalars[_GROUPED_VIEW] = (grouped_confidence_cpu, grouped_entropy_cpu)
            for view_confidence, view_entropy in scalars.values():
                FramePoints(
                    coord=coord_cpu.numpy(),
                    pred=pred_cpu.numpy(),
                    target=target_cpu.numpy(),
                    confidence=view_confidence.numpy(),
                    entropy=view_entropy.numpy(),
                    gt_boxes=boxes_cpu.numpy(),
                    gt_box_labels=labels_cpu.numpy(),
                )

            self._note_frame()
            point_masks = box_masks = None
            available: list[bool] = []
            if self._component_filters and active:
                # The points go in on the device the model left them on, so a filter that
                # accepts tensors masks them there; any other gets the host copy. Filters
                # convert to float64 themselves.
                point_masks, box_masks, available = self._filter_masks(
                    frame.frame_meta, coord, coord_cpu, boxes_cpu.numpy(), active
                )
            if keeps_raw_points:
                self.coord.append(coord_cpu)
                self.pred.append(pred_cpu)
                self.target.append(target_cpu)
                self.confidence.append(confidence_cpu)
                self.entropy.append(entropy_cpu)
                if grouped_confidence_cpu is not None and grouped_entropy_cpu is not None:
                    self.grouped_confidence.append(grouped_confidence_cpu)
                    self.grouped_entropy.append(grouped_entropy_cpu)
                self.gt_boxes.append(boxes_cpu)
                self.gt_box_labels.append(labels_cpu)
                if point_masks is not None and box_masks is not None:
                    self.region_masks.append(point_masks)
                    self.box_region_masks.append(box_masks)
                    self.region_available.append(torch.tensor(available, dtype=torch.bool))
            self._add_frame_statistics(
                coord_cpu,
                pred_cpu,
                target_cpu,
                scalars,
                boxes_cpu,
                labels_cpu,
                point_masks,
                box_masks,
                available,
            )

    def _add_frame_statistics(
        self,
        coord: Float[torch.Tensor, "num_points num_coord"],
        pred: Int[torch.Tensor, " num_points"],
        target: Int[torch.Tensor, " num_points"],
        scalars: dict[
            str, tuple[Float[torch.Tensor, " num_points"], Float[torch.Tensor, " num_points"]]
        ],
        boxes: Float[torch.Tensor, "num_gt_boxes num_box_params"],
        labels: Int[torch.Tensor, " num_gt_boxes"],
        point_masks: Bool[torch.Tensor, "num_points num_filters"] | None,
        box_masks: Bool[torch.Tensor, "num_gt_boxes num_filters"] | None,
        available: list[bool],
    ) -> None:
        """Add one frame to the statistics of every bucket a frame-statistics metric reports.

        :meth:`FrameStatisticsPlan.frame_statistics` computes the statistics of the frame
        alone, here or in a worker process, and they are added to the totals of the
        buckets in frame order. With worker processes that happens at a later frame or at
        compute, when the frame is the oldest one in the pool.

        Args:
            coord: Point coordinates of the frame, on the CPU as every other argument.
            pred: Predicted class of every point.
            target: Ground truth class of every point.
            scalars: Per view name, the confidence and the entropy of every point.
            boxes: Detection ground truth boxes of the frame.
            labels: Class index of every detection ground truth box.
            point_masks: One keep-mask column per filter for the points, ``None`` when
                the stage reads no filter.
            box_masks: The same for the boxes.
            available: Per filter, whether it covered this frame.
        """
        stage_plan = self._statistics_plan()
        frame = (
            coord.numpy(),
            pred.numpy(),
            target.numpy(),
            {
                name: (confidence_values.numpy(), entropy_values.numpy())
                for name, (confidence_values, entropy_values) in scalars.items()
            },
            boxes.numpy(),
            labels.numpy(),
            None if point_masks is None else point_masks.cpu().numpy(),
            None if box_masks is None else box_masks.cpu().numpy(),
            available,
        )
        if not self._frame_workers:
            self._merge_frame_statistics(stage_plan.plan.frame_statistics(*frame))
            return
        with _dropping_a_broken_pool(self._frame_workers):
            self._pending.append(
                frame_pool(self._frame_workers).submit(
                    _frame_statistics_in_worker, stage_plan.digest, stage_plan.plan_pickle, frame
                )
            )
        self._add_pending_statistics(wait_for_all=False)

    def _statistics_plan(self) -> _StagePlan:
        """The frame-statistics plan of this stage, built once per stage.

        Returns:
            The plan, pickled when the suite has worker processes.
        """
        if self._plan is None or self._plan.stage != self._stage:
            views = {}
            for name, components, view, fold_lut in self._statistics_views():
                metrics = {
                    position: component
                    for position, component in enumerate(components)
                    if isinstance(component, FrameStatisticsMetric)
                    and self._stage in component.stages
                }
                buckets: dict[tuple[int | None, MetricRange | None], _BucketPlan] = {}
                for position, metric in metrics.items():
                    column = self._filter_index(metric.filter)
                    for metric_range in self._range_windows(metric):
                        buckets.setdefault(
                            (column, metric_range), _BucketPlan(column, metric_range, [])
                        ).positions.append(position)
                views[name] = _ViewPlan(view, fold_lut, metrics, list(buckets.values()))
            plan = FrameStatisticsPlan(views)
            plan_pickle = pickle.dumps(plan) if self._frame_workers else b""
            self._plan = _StagePlan(
                self._stage, plan, plan_pickle, hashlib.sha256(plan_pickle).hexdigest()
            )
        return self._plan

    def _merge_frame_statistics(self, frame_statistics: dict[_StatisticsKey, Any]) -> None:
        """Add the statistics of one frame to the totals of its buckets.

        Args:
            frame_statistics: Per (view, position of the metric, range window), what the
                metric made of the frame.
        """
        views = self._statistics_plan().plan.views
        for key, statistics in frame_statistics.items():
            view_name, position, _ = key
            metric = views[view_name].metrics[position]
            if key not in self._statistics:
                self._statistics[key] = metric.new_statistics(views[view_name].view)
            self._statistics[key] = metric.merge_statistics(self._statistics[key], statistics)

    def _add_pending_statistics(self, wait_for_all: bool) -> None:
        """Add the statistics the pool has finished to the totals, in frame order.

        Only the oldest frame is ever taken, so the totals grow in the order the frames
        arrived whatever order the workers finish in. Without ``wait_for_all`` this
        waits only while more frames are in the pool than ``_PENDING_FRAMES_PER_WORKER``
        allows, which bounds the frames held in memory.

        Args:
            wait_for_all: Whether to wait for every frame in the pool.
        """
        limit = 0 if wait_for_all else _PENDING_FRAMES_PER_WORKER * self._frame_workers
        while self._pending and (len(self._pending) > limit or self._pending[0].done()):
            with _dropping_a_broken_pool(self._frame_workers):
                frame_statistics = self._pending[0].result()
            self._merge_frame_statistics(frame_statistics)
            # Taken out last: a frame that failed stays, so every later report fails too
            # instead of leaving it out, until the suite is reset.
            self._pending.popleft()

    def _bucket_statistics(
        self,
        view_name: str,
        metric_range: MetricRange | None,
        metric_filter: MetricFilter,
    ) -> dict[int, Any]:
        """Statistics of one bucket, for every frame-statistics metric that reports it.

        Args:
            view_name: Name of the taxonomy view.
            metric_range: Radial window of the bucket, or ``None`` for no clipping.
            metric_filter: Spatial filter of the bucket.

        Returns:
            Per metric ``id``, what it added up over the bucket's frames, empty
            statistics for a bucket no frame reached.
        """
        statistics: dict[int, Any] = {}
        for name, components, view, _ in self._statistics_views():
            if name != view_name:
                continue
            for index, component in enumerate(components):
                if not isinstance(component, FrameStatisticsMetric):
                    continue
                if component.filter.cache_key != metric_filter.cache_key:
                    continue
                key = (view_name, index, metric_range)
                statistics[id(component)] = (
                    self._statistics[key]
                    if key in self._statistics
                    else component.new_statistics(view)
                )
        return statistics

    def _build_frames(
        self,
        confidences: list[torch.Tensor],
        entropies: list[torch.Tensor],
        metric_range: MetricRange | None,
        metric_filter: MetricFilter,
        fold_lut: np.ndarray | None = None,
    ) -> list[FramePoints]:
        """Slice every cached frame for one bucket, on one view of the taxonomy.

        A frame the bucket's filter could not cover (a scene without a lanelet
        map) is left out of the slice, so the slice holds exactly the frames
        its filter ran on. Nothing is cached, and the slice is empty, unless a
        component of this stage reads the raw points.

        Args:
            confidences: Per-frame confidence vectors of the view being built.
            entropies: Per-frame entropy vectors of the view being built.
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's points.
            fold_lut: Trained-index to grouped-index LUT, or ``None`` per class.

        Returns:
            One sliced :class:`FramePoints` per cached frame the filter covered.
        """
        column = self._filter_index(metric_filter)
        return [
            self._frame(
                self.coord[index],
                self.pred[index],
                self.target[index],
                confidences[index],
                entropies[index],
                self.gt_boxes[index],
                self.gt_box_labels[index],
                metric_range,
                None if column is None else self.region_masks[index][:, column].cpu().numpy(),
                None if column is None else self.box_region_masks[index][:, column].cpu().numpy(),
                fold_lut=fold_lut,
            )
            for index in range(len(self.coord))
            if column is None or bool(self.region_available[index][column])
        ]

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter = IDENTITY
    ) -> PointCloudSeg3DState:
        """Build the state of one bucket: its statistics, and its frames if cached.

        Args:
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's points.

        Returns:
            The state for the bucket.
        """
        return PointCloudSeg3DState(
            frames=self._build_frames(self.confidence, self.entropy, metric_range, metric_filter),
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            class_names=self.class_names,
            num_frames=self.frame_count(metric_filter),
            statistics=self._bucket_statistics(_PER_CLASS_VIEW, metric_range, metric_filter),
        )

    def _grouped_state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter = IDENTITY
    ) -> PointCloudSeg3DState:
        """The behaviour-group view of the same bucket.

        Labels are folded through the group LUT after slicing, and the uncertainty
        scalars come from the group-marginalized softmax reduced at update.
        """
        return PointCloudSeg3DState(
            frames=self._build_frames(
                self.grouped_confidence,
                self.grouped_entropy,
                metric_range,
                metric_filter,
                fold_lut=self._group_lut,
            ),
            num_classes=len(self._grouped_names),
            ignore_index=self.ignore_index,
            class_names=self._grouped_names,
            num_frames=self.frame_count(metric_filter),
            statistics=self._bucket_statistics(_GROUPED_VIEW, metric_range, metric_filter),
        )

    def _frame(
        self,
        coord: torch.Tensor,
        pred: torch.Tensor,
        target: torch.Tensor,
        confidence_values: torch.Tensor,
        entropy_values: torch.Tensor,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        metric_range: MetricRange | None,
        region_mask: np.ndarray | None,
        box_region_mask: np.ndarray | None,
        fold_lut: np.ndarray | None = None,
    ) -> FramePoints:
        """Slice one frame for a bucket. ``fold_lut`` maps labels onto the grouped view."""
        return slice_frame(
            coord.numpy(),
            pred.numpy(),
            target.numpy(),
            confidence_values.numpy(),
            entropy_values.numpy(),
            boxes.numpy(),
            labels.numpy(),
            metric_range,
            region_mask,
            box_region_mask,
            fold_lut=fold_lut,
        )

    def _filter_masks(
        self,
        frame_meta: FrameMetaSample | None,
        coord: Float[torch.Tensor, "num_points dims"],
        coord_cpu: Float[torch.Tensor, "num_points dims"],
        boxes_np: np.ndarray,
        active: Any,
    ) -> tuple[
        Bool[torch.Tensor, "num_points num_filters"],
        Bool[torch.Tensor, "num_boxes num_filters"],
        list[bool],
    ]:
        """Resolve every configured filter to one keep-mask column, for points and boxes.

        A filter the stage does not read, and a scene the filter has no map for, keep
        nothing and are flagged unavailable, so the frame drops out of that slice
        instead of leaking into it.

        Args:
            frame_meta: Metadata of the frame, read by the filters.
            coord: ``(N, 3+)`` point coordinates of the frame, on any device.
            coord_cpu: The same coordinates on the CPU, read by the filters that do not
                accept tensors.
            boxes_np: ``(M, 7+)`` detection GT boxes of the frame.
            active: Cache keys of the filters this stage reads.

        Returns:
            The ``(N, F)`` point mask, the ``(M, F)`` box mask, one column per filter,
            both on the CPU, and per filter whether it covered this frame.
        """
        num_points = coord.shape[0]
        xyz = coord[:, :3]
        host_xyz = coord_cpu[:, :3].numpy()
        columns = []
        box_columns = []
        available = []
        for index, metric_filter in enumerate(self._component_filters):
            is_available = metric_filter.cache_key in active and self._frame_available(
                index, metric_filter, frame_meta
            )
            available.append(is_available)
            if not is_available:
                columns.append(torch.zeros(num_points, dtype=torch.bool, device=coord.device))
                box_columns.append(torch.zeros(boxes_np.shape[0], dtype=torch.bool))
                continue
            # Points go in as xyz only, boxes as full rows for footprint-overlap membership.
            columns.append(self._keep_points(metric_filter, xyz, frame_meta, lambda: host_xyz))
            box_columns.append(
                torch.as_tensor(metric_filter.keep_boxes(boxes_np, frame_meta), dtype=torch.bool)
            )
        return (
            self._stack_masks(columns, num_points),
            self._stack_masks(box_columns, boxes_np.shape[0]),
            available,
        )

    def _stack_masks(
        self, columns: list[Bool[torch.Tensor, " num_rows"]], num_rows: int
    ) -> Bool[torch.Tensor, "num_rows num_filters"]:
        """Stack one keep-mask column per filter into a ``(num_rows, F)`` tensor on the CPU.

        The columns of a frame's points come stacked off their device in one copy.

        Args:
            columns: One boolean column per configured filter, all on one device.
            num_rows: Rows the masks cover, points or boxes of the frame.

        Returns:
            The stacked mask, on the CPU.
        """
        if not num_rows:
            return torch.zeros((0, len(self._component_filters)), dtype=torch.bool)
        return torch.stack(columns, dim=1).cpu()


def _range_mask(
    xy: Float[np.ndarray, "num_rows 2"], metric_range: MetricRange
) -> Bool[np.ndarray, " num_rows"]:
    distance = np.linalg.norm(xy, axis=1)
    keep = distance >= metric_range.min_distance
    if metric_range.max_distance is not None:
        keep &= distance < metric_range.max_distance
    return keep


def slice_frame(
    coord_np: Float[np.ndarray, "num_points num_coord"],
    pred_np: Int[np.ndarray, " num_points"],
    target_np: Int[np.ndarray, " num_points"],
    confidence_np: Float[np.ndarray, " num_points"],
    entropy_np: Float[np.ndarray, " num_points"],
    boxes_np: Float[np.ndarray, "num_gt_boxes num_box_params"],
    labels_np: Int[np.ndarray, " num_gt_boxes"],
    metric_range: MetricRange | None,
    region_mask: Bool[np.ndarray, " num_points"] | None,
    box_region_mask: Bool[np.ndarray, " num_gt_boxes"] | None,
    fold_lut: Int[np.ndarray, " num_trained_classes"] | None = None,
) -> FramePoints:
    """The points and boxes of a frame that one bucket's filter and range window keep.

    Args:
        coord_np: Point coordinates of the frame.
        pred_np: Predicted class of every point.
        target_np: Ground truth class of every point.
        confidence_np: Probability the model gives the reported class of every point.
        entropy_np: Normalized entropy of every point.
        boxes_np: Detection ground truth boxes of the frame.
        labels_np: Class index of every detection ground truth box.
        metric_range: Radial window in meters, or ``None`` for no clipping.
        region_mask: Keep-mask of the bucket's filter for the points, ``None`` for the
            whole scene.
        box_region_mask: The same for the boxes.
        fold_lut: LUT mapping the labels onto the grouped view, ``None`` per class.

    Returns:
        The sliced frame. It shares the given arrays, frozen, when nothing was sliced away.
    """
    keep = np.ones(coord_np.shape[0], dtype=bool) if region_mask is None else region_mask
    if metric_range is not None:
        keep = keep & _range_mask(coord_np[:, :2], metric_range)
    # Boxes are clipped by the same filter (footprint membership resolved at
    # update) and by the radial range on their centers.
    if boxes_np.shape[0]:
        box_keep = (
            np.ones(boxes_np.shape[0], dtype=bool) if box_region_mask is None else box_region_mask
        )
        if metric_range is not None:
            box_keep = box_keep & _range_mask(boxes_np[:, :2], metric_range)
        boxes_np, labels_np = boxes_np[box_keep], labels_np[box_keep]

    # Nothing sliced away (e.g. the whole-scene, no-range state) shares the given
    # arrays instead of copying them, so those are frozen below: an accidental
    # in-place edit in a component must not reach the other buckets or the cache.
    whole = bool(keep.all())
    if not whole:
        coord_np = coord_np[keep]
        pred_np = pred_np[keep]
        target_np = target_np[keep]
        confidence_np = confidence_np[keep]
        entropy_np = entropy_np[keep]
    if fold_lut is not None:
        pred_np = fold_labels(pred_np, fold_lut)
        target_np = fold_labels(target_np, fold_lut)
    # Validated once at update: slicing and folding keep every dtype, rank and row count,
    # and this runs for every frame of every bucket.
    frame = FramePoints.model_construct(
        coord=coord_np,
        pred=pred_np,
        target=target_np,
        confidence=confidence_np,
        entropy=entropy_np,
        gt_boxes=boxes_np,
        gt_box_labels=labels_np,
    )
    if whole:
        for array in (
            frame.coord,
            frame.pred,
            frame.target,
            frame.confidence,
            frame.entropy,
            frame.gt_boxes,
            frame.gt_box_labels,
        ):
            array.flags.writeable = False
    return frame


def valid_point_mask(
    frame: FramePoints, num_classes: int, ignore_index: int
) -> Bool[np.ndarray, " num_points"]:
    """Mask of points with an in-range target and prediction (ignore excluded).

    Args:
        frame: Points of one frame.
        num_classes: Number of trained classes.
        ignore_index: Target value excluded from evaluation.

    Returns:
        Boolean mask over the frame's points.
    """
    return (
        (frame.target != ignore_index)
        & (frame.target >= 0)
        & (frame.target < num_classes)
        & (frame.pred >= 0)
        & (frame.pred < num_classes)
    )


def class_token(index: int, class_names: tuple[str, ...] | None) -> str:
    """Per-class key token, falling back to ``class_{index}`` when names are absent.

    Args:
        index: Class index.
        class_names: Class names in index order, or ``None``.

    Returns:
        The class token.
    """
    if class_names is not None and index < len(class_names):
        return class_names[index]
    return f"class_{index}"


def normalized_entropy(
    scores: Float[np.ndarray, "num_points num_classes"],
) -> Float[np.ndarray, " num_points"]:
    """Per-point Shannon entropy of the softmax distribution, normalized to [0, 1].

    Args:
        scores: Softmax scores ``(N, C)``.

    Returns:
        Per-point normalized entropy ``(N,)``.
    """
    num_classes = scores.shape[1]
    probs = np.clip(scores, 1e-12, 1.0)
    entropy = -np.sum(probs * np.log(probs), axis=1)
    return entropy / np.log(num_classes)


def confidence(
    scores: Float[np.ndarray, "num_points num_classes"],
) -> Float[np.ndarray, " num_points"]:
    """Per-point max softmax probability.

    Matches :attr:`FramePoints.confidence` for an argmax prediction, which is what a
    reference implementation of the reduction at update needs.

    Args:
        scores: Softmax scores ``(N, C)``.

    Returns:
        Per-point maximum probability ``(N,)``.
    """
    return scores.max(axis=1)
