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
collectives run: one gather for the detection samples, one for the point
statistics, and one per tensor state for the counters and the segmentation
confusion matrices. No GPU is required.

The correctness property checked is the design guarantee: after sync every rank
holds the global state, so each rank's report must equal the single-process
report computed over the union of all per-rank shards. The single-process
reference is built on rank 0 with ``sync_on_compute=False`` so it issues no
collectives and cannot deadlock the group.
"""

from __future__ import annotations

import unittest

import numpy as np
import pytest
import torch

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.detection3d.heading_ap import HeadingAP
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.detection3d.tp_errors import TpErrors
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.accuracy import Accuracy
from autoware_ml.metrics.segmentation3d.calibration import CalibrationError
from autoware_ml.metrics.segmentation3d.confident_error import ConfidentErrorRate
from autoware_ml.metrics.segmentation3d.entropy_auroc import UncertaintyUsefulness
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.partial_detection3d import PartialDetection3DScore
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.precision_recall_f1 import PrecisionRecallF1
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.segmentation3d.tolerant_error import NeighbourhoodTolerantErrorRate
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.tests.eval_output_fixtures import (
    RawPointsReader,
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
    report = metric.result(
        EvalStage.VAL
    )  # the frames are gathered inside compute, then build report

    if rank == 0:
        reference = _det3d_suite(thresholds=(0.5,), sync_on_compute=False)
        for other in range(world_size):
            reference.update(_det3d_shard(other))
        _assert_reports_equal(report, reference.result(EvalStage.VAL))


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_seg3d_metric_sync_matches_single_process(world_size: int) -> None:
    spawn_gloo_workers(_seg3d_worker, world_size=world_size)


@pytest.mark.parametrize("world_size", _WORLD_SIZES)
def test_det3d_metric_sync_matches_single_process(world_size: int) -> None:
    spawn_gloo_workers(_det3d_worker, world_size=world_size)


_DET3D_NAMES = ("ped", "cone")
_SEG3D_NAMES = ("ped", "cone", "road", "sidewalk")
# Frames of a split of seven per rank, uneven as the test samplers cut it
_UNEVEN_SHARDS = {2: ((0, 1, 2), (3, 4, 5, 6)), 3: ((0, 1), (2, 3), (4, 5, 6))}


def _point_suite(**kwargs) -> Segmentation3DPointCloudMetricSuite:
    """Every point metric, for the whole scene and a corridor, per class and grouped."""
    components: list = [FrameCount(stages=["test"])]
    grouped: list = []
    for metric_filter in (None, CorridorFilter(width_m=40.0)):
        for view in (components, grouped):
            view += [
                metric(stages=["test"], filter=metric_filter)
                for metric in (
                    ErrorClusters,
                    NeighbourhoodTolerantErrorRate,
                    CalibrationError,
                    UncertaintyUsefulness,
                    ConfidentErrorRate,
                )
            ]
        components.append(
            PartialDetection3DScore(
                det3d_class_names=_DET3D_NAMES,
                seg3d_class_names=_SEG3D_NAMES,
                class_names=_DET3D_NAMES,
                stages=["test"],
                filter=metric_filter,
            )
        )
    groups = {"ped": "object", "cone": "object", "road": "flat", "sidewalk": "flat"}
    return Segmentation3DPointCloudMetricSuite(
        components=components,
        grouped_components=grouped,
        num_classes=len(_SEG3D_NAMES),
        class_names=_SEG3D_NAMES,
        class_table=Segmentation3DClassTable.from_catalog(
            {name: {"group": group} for name, group in groups.items()}, _SEG3D_NAMES
        ),
        ranges=_SEG3D_RANGES,
        **kwargs,
    )


def _point_frame(seed: int) -> EvalOutput:
    """One frame of random points, 40 of them on each of six boxes."""
    rng = np.random.default_rng(seed)
    boxes = np.zeros((6, 7), dtype=np.float32)
    boxes[:, :2] = rng.uniform(-60.0, 60.0, size=(6, 2))
    boxes[:, 3:6] = 2.0
    box_labels = rng.integers(0, 2, size=6)
    on_boxes = np.repeat(boxes[:, :3], 40, axis=0) + rng.uniform(-0.6, 0.6, size=(240, 3))
    scattered = rng.uniform(-1.0, 1.0, size=(400, 3)) * (80.0, 80.0, 1.0)
    coord = np.concatenate([scattered, on_boxes]).astype(np.float32)
    target = np.concatenate([rng.integers(-1, 4, size=400), np.repeat(box_labels, 40)])
    scores = torch.from_numpy(rng.normal(size=(len(coord), 4)) * 2.0).float().softmax(dim=1)
    return segmentation_eval_output(
        [
            segmentation_frame(
                pred=scores.argmax(dim=1),
                target=torch.from_numpy(target),
                coord=torch.from_numpy(coord),
                scores=scores,
                gt_boxes=torch.from_numpy(boxes),
                gt_box_labels=torch.from_numpy(box_labels),
            )
        ]
    )


def _tied_detection_frame(seed: int) -> EvalOutput:
    """One frame whose scores take three values, so the order of the frames breaks the ties.

    Every fourth frame is empty and every third only pads a lane, which gives the per-frame states
    of the ranks different shapes.
    """
    rng = np.random.default_rng(seed)
    num_boxes = 0 if seed % 4 == 3 else 8
    boxes = torch.zeros((num_boxes, 7))
    boxes[:, :2] = torch.from_numpy(rng.uniform(-40.0, 40.0, size=(num_boxes, 2)))
    boxes[:, 3:6] = 2.0
    shifted = boxes.clone()
    shifted[:, 0] += torch.from_numpy(rng.uniform(0.0, 1.0, size=num_boxes))
    scores = torch.from_numpy(rng.choice([0.25, 0.5, 0.75], size=num_boxes))
    labels = torch.zeros(num_boxes, dtype=torch.long)
    return detection_eval_output(
        [
            detection_frame(
                predictions=prediction(shifted, scores, labels),
                gt_boxes=boxes,
                gt_labels=labels,
                is_padding=seed % 3 == 2,
            )
        ]
    )


_SPLITS = {
    "points": (_point_suite, _point_frame),
    "detections": (
        lambda **kwargs: _det3d_suite(thresholds=(0.5,), **kwargs),
        _tied_detection_frame,
    ),
}


def _uneven_worker(rank: int, world_size: int, split: str) -> None:
    build_suite, build_frame = _SPLITS[split]
    shards = _UNEVEN_SHARDS[world_size]
    suite = build_suite()
    suite.bind_stage(EvalStage.TEST)
    for seed in shards[rank]:
        suite.update(build_frame(seed))
    report = suite.result(EvalStage.TEST)
    # A second sync starts from the frames of this rank again, not from the merged ones
    suite._computed = None
    again = suite.result(EvalStage.TEST)

    reference = build_suite(sync_on_compute=False)
    reference.bind_stage(EvalStage.TEST)
    for seed in range(sum(len(shard) for shard in shards)):
        reference.update(build_frame(seed))
    expected = reference.result(EvalStage.TEST)
    case = unittest.TestCase()
    case.assertGreater(len(expected), 10)
    for actual in (report, again):
        case.assertEqual(actual.metric_names(), expected.metric_names())
        for key in expected.metric_names():
            np.testing.assert_array_equal(
                actual.metric_value(key), expected.metric_value(key), err_msg=str(key)
            )


def _raw_points_worker(rank: int, world_size: int) -> None:
    suite = Segmentation3DPointCloudMetricSuite(
        components=[RawPointsReader(stages=["test"])], num_classes=4
    )
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "raw points"):
        suite.update(_point_frame(rank))


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestUnevenRanks(unittest.TestCase):
    """The report of ranks that evaluated different numbers of frames."""

    def test_the_report_is_that_of_one_process_bit_for_bit(self) -> None:
        """
        Input: seven frames cut into consecutive parts of uneven length for two and three ranks,
        once with random points for every point metric, per class and grouped, whole scene and
        corridor, and once with detections of tied scores, empty frames and padding frames.
        Expected: every rank ends with the state of the whole split in its order, and goes back
        to its own part after the report.
        Check: the reports of two syncs in a row equal the report of one process over the seven
        frames, without a tolerance.
        """
        for split in _SPLITS:
            for world_size in _UNEVEN_SHARDS:
                with self.subTest(split=split, ranks=world_size):
                    spawn_gloo_workers(_uneven_worker, split, world_size=world_size)

    def test_a_raw_point_cache_is_refused_on_several_ranks(self) -> None:
        """
        Input: a suite whose only metric reads the raw points, on two ranks.
        Expected: the cache is not synced, so the first frame is refused on every rank.
        Check: a RuntimeError naming the raw points.
        """
        spawn_gloo_workers(_raw_points_worker)
