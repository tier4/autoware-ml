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

"""Distributed (multi-rank) tests for the metric sync paths.

These spawn real CPU process groups with the gloo backend, so the actual
collectives run: torchmetrics list-state gather for detection samples and
``all_reduce`` for the segmentation confusion matrices. No GPU is required.

The correctness property checked is the design guarantee: after sync every rank
holds the global state, so each rank's report must equal the single-process
report computed over the union of all per-rank shards. The single-process
reference is built on rank 0 with ``sync_on_compute=False`` so it issues no
collectives and cannot deadlock the group.
"""

from __future__ import annotations

import pytest
import torch

from autoware_ml.dataclasses.models.detection2d.predictions import Detection2DSamplePredictions
from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection2d.suite import Detection2DMetricSuite
from autoware_ml.metrics.detection2d.voc_map import VOCMeanAP
from autoware_ml.metrics.detection3d.heading_ap import HeadingAP
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.detection3d.tp_errors import TpErrors
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.accuracy import Accuracy
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.precision_recall_f1 import PrecisionRecallF1
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.eval_output import Detection2DEvalFrame, Detection2DEvalOutput, EvalOutput
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
    segmentation_eval_output,
    segmentation_frame,
)
from autoware_ml.utils.tests.distributed_fixtures import (
    GLOO_AVAILABLE,
    spawn_gloo_workers,
)


def _det3d_suite(thresholds=(0.5, 1.0, 2.0, 4.0), **kwargs):
    return Detection3DMetricSuite(
        components=[
            MeanAP(thresholds=thresholds),
            HeadingAP(thresholds=thresholds),
            Nds(thresholds=thresholds, tp_threshold=thresholds[0]),
            TpErrors(thresholds=thresholds, tp_threshold=thresholds[0]),
        ],
        **kwargs,
    )


def _seg3d_suite(**kwargs):
    return Segmentation3DConfusionMatrixMetricSuite(
        components=[IoU(), Accuracy(), PrecisionRecallF1()], **kwargs
    )


pytestmark = pytest.mark.skipif(not GLOO_AVAILABLE, reason="gloo backend unavailable")

_WORLD_SIZES = [2, 8]
_SEG3D_RANGES = (MetricRange("0-50m", 0.0, 50.0), MetricRange("50-90m", 50.0, 90.0))


def _seg3d_shard(rank: int) -> EvalOutput:
    """Deterministic per-rank points, two near (10 m) and one far (60 m)."""
    return segmentation_eval_output(
        [
            segmentation_frame(
                pred=torch.tensor([0, 1, rank % 2]),
                target=torch.tensor([0, 1, 0]),
                coord=torch.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [60.0, 0.0, 0.0]]),
            )
        ]
    )


def _det3d_shard(rank: int) -> EvalOutput:
    """One frame per rank with a single matching prediction at x = rank."""
    boxes = torch.zeros((1, 7), dtype=torch.float32)
    boxes[0, 0] = float(rank)
    return detection_eval_output(
        [
            detection_frame(
                predictions=prediction(boxes.clone(), torch.tensor([0.9]), torch.tensor([0])),
                gt_boxes=boxes.clone(),
                gt_labels=torch.tensor([0]),
            )
        ]
    )


def _det2d_shard(rank: int) -> EvalOutput:
    """Two images per rank: a car found at x = 10 * rank, and an image without boxes."""
    box = torch.tensor([[10.0 * rank, 0.0, 10.0 * rank + 19.0, 19.0]])
    found = Detection2DEvalFrame(
        predictions=Detection2DSamplePredictions(
            bboxes_2d=box + 1.0, scores_2d=torch.tensor([0.9]), labels_2d=torch.tensor([0])
        ),
        gt_bboxes=box,
        gt_labels=torch.tensor([0]),
    )
    empty = Detection2DEvalFrame(
        predictions=Detection2DSamplePredictions(
            bboxes_2d=torch.zeros((0, 4)),
            scores_2d=torch.zeros(0),
            labels_2d=torch.zeros(0, dtype=torch.int64),
        ),
        gt_bboxes=torch.zeros((0, 4)),
        gt_labels=torch.zeros(0, dtype=torch.int64),
    )
    return EvalOutput(detection2d=Detection2DEvalOutput(frames=[found, empty]))


def _assert_reports_equal(actual: MetricReport, expected: MetricReport) -> None:
    actual_keys = set(actual.metric_names())
    expected_keys = set(expected.metric_names())
    assert actual_keys == expected_keys, actual_keys ^ expected_keys
    for key in expected.metric_names():
        expected_value = expected.metric_value(key)
        actual_value = actual.metric_value(key)
        if expected_value != expected_value:  # NaN
            assert actual_value != actual_value, (key, actual_value)
        else:
            assert abs(actual_value - expected_value) < 1e-6, (key, actual_value, expected_value)


def _seg3d_worker(rank: int, world_size: int) -> None:
    metric = _seg3d_suite(num_classes=2, ranges=_SEG3D_RANGES)
    metric.update(_seg3d_shard(rank))
    report = metric.result(EvalStage.TEST)  # all_reduce inside compute, then build report

    if rank == 0:
        reference = _seg3d_suite(num_classes=2, ranges=_SEG3D_RANGES, sync_on_compute=False)
        for other in range(world_size):
            reference.update(_seg3d_shard(other))
        _assert_reports_equal(report, reference.result(EvalStage.TEST))


def _det3d_worker(rank: int, world_size: int) -> None:
    metric = _det3d_suite(thresholds=(0.5,))
    metric.update(_det3d_shard(rank))
    report = metric.result(EvalStage.VAL)  # list-state gather inside compute, then build report

    if rank == 0:
        reference = _det3d_suite(thresholds=(0.5,), sync_on_compute=False)
        for other in range(world_size):
            reference.update(_det3d_shard(other))
        _assert_reports_equal(report, reference.result(EvalStage.VAL))


def _det2d_worker(rank: int, world_size: int) -> None:
    metric = Detection2DMetricSuite(components=[VOCMeanAP()], class_names=("car", "pedestrian"))
    metric.update(_det2d_shard(rank))
    report = metric.result(EvalStage.TEST)  # list-state gather inside compute, then build report

    if rank == 0:
        reference = Detection2DMetricSuite(
            components=[VOCMeanAP()], class_names=("car", "pedestrian"), sync_on_compute=False
        )
        for other in range(world_size):
            reference.update(_det2d_shard(other))
        _assert_reports_equal(report, reference.result(EvalStage.TEST))


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_seg3d_metric_sync_matches_single_process(world_size: int) -> None:
    spawn_gloo_workers(_seg3d_worker, world_size=world_size)


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_det3d_metric_sync_matches_single_process(world_size: int) -> None:
    spawn_gloo_workers(_det3d_worker, world_size=world_size)


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_det2d_metric_sync_matches_single_process(world_size: int) -> None:
    spawn_gloo_workers(_det2d_worker, world_size=world_size)
