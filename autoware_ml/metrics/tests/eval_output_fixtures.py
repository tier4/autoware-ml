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

"""Builders of the typed eval output the metric tests feed to the suites."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Sequence

import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.eval_output import (
    Detection3DEvalFrame,
    Detection3DEvalOutput,
    EvalOutput,
    Segmentation3DEvalFrame,
    Segmentation3DEvalOutput,
)
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_cloud import (
    FramePoints,
    FrameStatisticsMetric,
    PointClassView,
    PointCloudSeg3DState,
)


def frame_meta(
    lanelet_map_path: str | None, scene_token: str = "scene", ego2global: torch.Tensor | None = None
) -> FrameMetaSample:
    """Metadata of one frame, the ego at the map origin unless a pose is given.

    Args:
        lanelet_map_path: Path of the scene's lanelet map, ``None`` for a scene without one.
        scene_token: Scene identifier of the frame.
        ego2global: 4x4 pose of the frame in the map, the identity when ``None``.

    Returns:
        The frame metadata.
    """
    return FrameMetaSample(
        ego2global=torch.eye(4, dtype=torch.float32) if ego2global is None else ego2global,
        scene_token=scene_token,
        timestamp=0.0,
        key_frame=True,
        lanelet_map_path=lanelet_map_path,
    )


def prediction(
    bboxes_3d: torch.Tensor, scores_3d: torch.Tensor, labels_3d: torch.Tensor
) -> Detection3DSamplePredictions:
    """Decoded predictions of one frame, cast to the dtypes the typed output takes.

    Args:
        bboxes_3d: ``(N, 7+)`` boxes.
        scores_3d: ``(N,)`` scores.
        labels_3d: ``(N,)`` class indices.

    Returns:
        The predictions of the frame.
    """
    return Detection3DSamplePredictions(
        bboxes_3d=bboxes_3d.to(torch.float32),
        scores_3d=scores_3d.to(torch.float32),
        labels_3d=labels_3d.to(torch.long),
    )


def empty_prediction(num_box_params: int = 9) -> Detection3DSamplePredictions:
    """Predictions of a frame without a single box.

    Args:
        num_box_params: Parameters per box, 7 or 9.

    Returns:
        The empty predictions.
    """
    return prediction(
        torch.zeros((0, num_box_params)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)
    )


def detection_frame(
    predictions: Detection3DSamplePredictions,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_num_points: torch.Tensor | None = None,
    is_padding: bool = False,
    meta: FrameMetaSample | None = None,
    key_frame: bool = True,
) -> Detection3DEvalFrame:
    """One detection frame, the ground truth cast to the dtypes the typed output takes.

    Args:
        predictions: Decoded predictions of the frame.
        gt_boxes: ``(M, 7+)`` ground truth boxes.
        gt_labels: ``(M,)`` ground truth class indices.
        gt_num_points: ``(M,)`` lidar points per box, or ``None``.
        is_padding: Whether the frame only pads a streaming lane.
        meta: Metadata of the frame, or ``None``.
        key_frame: Whether the frame is a key frame of its scene.

    Returns:
        The frame.
    """
    return Detection3DEvalFrame(
        predictions=predictions,
        gt_boxes=gt_boxes.to(torch.float32),
        gt_labels=gt_labels.to(torch.long),
        gt_num_points=gt_num_points,
        is_padding=is_padding,
        key_frame=key_frame,
        frame_meta=meta,
    )


def detection_eval_output(frames: Sequence[Detection3DEvalFrame]) -> EvalOutput:
    """An eval output holding detection frames only.

    Args:
        frames: The frames of the batch.

    Returns:
        The eval output.
    """
    return EvalOutput(detection3d=Detection3DEvalOutput(frames=frames))


def segmentation_frame(
    pred: torch.Tensor,
    target: torch.Tensor,
    coord: torch.Tensor,
    scores: torch.Tensor | None = None,
    meta: FrameMetaSample | None = None,
    gt_boxes: torch.Tensor | None = None,
    gt_box_labels: torch.Tensor | None = None,
    is_padding: bool = False,
    key_frame: bool = True,
) -> Segmentation3DEvalFrame:
    """One segmentation frame.

    Args:
        pred: ``(N,)`` predicted class per point.
        target: ``(N,)`` ground truth class per point.
        coord: ``(N, 3+)`` point coordinates.
        scores: ``(N, C)`` per-class probabilities, or ``None`` when no metric reads them.
        meta: Metadata of the frame, or ``None``.
        gt_boxes: ``(M, 7+)`` detection ground truth boxes, or ``None``.
        gt_box_labels: ``(M,)`` detection ground truth class indices, or ``None``.
        is_padding: Whether the frame only pads a streaming lane.
        key_frame: Whether the frame is a key frame of its scene.

    Returns:
        The frame.
    """
    return Segmentation3DEvalFrame(
        coord=coord,
        pred=pred,
        target=target,
        scores=scores,
        is_padding=is_padding,
        key_frame=key_frame,
        frame_meta=meta,
        gt_boxes=None if gt_boxes is None else gt_boxes.to(torch.float32),
        gt_box_labels=None if gt_box_labels is None else gt_box_labels.to(torch.long),
    )


def segmentation_eval_output(frames: Sequence[Segmentation3DEvalFrame]) -> EvalOutput:
    """An eval output holding segmentation frames only.

    Args:
        frames: The frames of the batch.

    Returns:
        The eval output.
    """
    return EvalOutput(segmentation3d=Segmentation3DEvalOutput(frames=frames))


class RawPointsReader(Metric[PointCloudSeg3DState]):
    """A point metric that implements ``evaluate`` alone and reads the frames of its state.

    The point cloud suite caches the raw points of every frame only for such a metric, so
    a test that reads the cache or the cached frames of a bucket adds one.
    """

    def evaluate(self, state: PointCloudSeg3DState, stage: EvalStage) -> MetricReport:
        """Count the points of the bucket's frames.

        Args:
            state: State for one (filter, range) bucket.
            stage: Evaluation stage being reported.

        Returns:
            The number of points under ``raw_points``.
        """
        report = MetricReport()
        report.record("raw_points", float(sum(frame.coord.shape[0] for frame in state.frames)))
        return report


class AddedFrameCounter(FrameStatisticsMetric[list[int]]):
    """A frame-statistics metric that reports how many frames it was handed.

    Its statistics are the point counts of the frames added to a bucket, so a frame
    handed over without points still counts as one.
    """

    def new_statistics(self, view: PointClassView) -> list[int]:
        """Build the statistics of a bucket no frame was added to.

        Args:
            view: Class taxonomy of the bucket.

        Returns:
            An empty list.
        """
        return []

    def add_frame(self, statistics: list[int], frame: FramePoints, view: PointClassView) -> None:
        """Note the number of points of one frame.

        Args:
            statistics: Empty point counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        statistics.append(int(frame.coord.shape[0]))

    def report(self, statistics: list[int], view: PointClassView) -> MetricReport:
        """Report the number of frames added to the bucket.

        Args:
            statistics: Point counts of every frame of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            The number of frames under ``added_frames``.
        """
        report = MetricReport()
        report.record("added_frames", float(len(statistics)))
        return report


class SlowFrameOrderRecorder(AddedFrameCounter):
    """A frame-statistics metric that reports the point count of every frame in the order added.

    It takes longer over a frame with more points, so a large frame handed to a worker
    process finishes after the smaller frames that follow it.
    """

    seconds_per_point = 0.02

    def add_frame(self, statistics: list[int], frame: FramePoints, view: PointClassView) -> None:
        """Wait in proportion to the frame's points, then note their number.

        Args:
            statistics: Empty point counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.
        """
        time.sleep(self.seconds_per_point * frame.coord.shape[0])
        super().add_frame(statistics, frame, view)

    def report(self, statistics: list[int], view: PointClassView) -> MetricReport:
        """Report the number of frames and the point count at every position.

        Args:
            statistics: Point counts of every frame of the bucket, in the order added.
            view: Class taxonomy of the bucket.

        Returns:
            ``added_frames`` and one ``points_of_frame_{position}`` per frame.
        """
        report = super().report(statistics, view)
        for position, points in enumerate(statistics):
            report.record(f"points_of_frame_{position}", float(points))
        return report


class FailingFrameMetric(AddedFrameCounter):
    """A frame-statistics metric that fails on every frame."""

    def add_frame(self, statistics: list[int], frame: FramePoints, view: PointClassView) -> None:
        """Fail.

        Args:
            statistics: Empty point counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.

        Raises:
            ValueError: Always.
        """
        raise ValueError("this metric fails on every frame")


class LargestFrameMetric(AddedFrameCounter):
    """A frame-statistics metric whose totals are a maximum over the frames, not a sum."""

    def merge_statistics(self, statistics: list[int], frame_statistics: list[int]) -> list[int]:
        """Keep the larger of the two point counts.

        Args:
            statistics: The largest point count so far, empty before the first frame.
            frame_statistics: The point count of one frame.

        Returns:
            The largest point count.
        """
        return [max(statistics + frame_statistics)]

    def report(self, statistics: list[int], view: PointClassView) -> MetricReport:
        """Report the point counts the statistics hold, added up.

        Args:
            statistics: The largest point count of the bucket.
            view: Class taxonomy of the bucket.

        Returns:
            ``largest_frame``, the point count of the largest frame.
        """
        report = MetricReport()
        report.record("largest_frame", float(sum(statistics)))
        return report


class WorkerKillingMetric(AddedFrameCounter):
    """A frame-statistics metric that kills the worker process it runs in."""

    def add_frame(self, statistics: list[int], frame: FramePoints, view: PointClassView) -> None:
        """Kill this process, as the system does when memory runs out.

        Args:
            statistics: Empty point counts, as ``new_statistics`` built them.
            frame: Points of the frame the bucket's filter and range kept.
            view: Class taxonomy of the bucket.

        Raises:
            RuntimeError: If this is not a worker process.
        """
        if multiprocessing.parent_process() is None:
            raise RuntimeError("only a worker process may be killed")
        os.kill(os.getpid(), signal.SIGKILL)
