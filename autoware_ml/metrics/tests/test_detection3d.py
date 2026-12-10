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

"""Tests for 3D detection AP metrics."""

from __future__ import annotations

import math
import unittest
from typing import Any

import numpy as np
import pytest
import torch

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection3d.heading_ap import HeadingAP
from autoware_ml.metrics.detection3d.matching import cost_center, gt_keep_mask, match_by_cost
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.structures import Detection3DSample
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.detection3d.structures import RecallTarget
from autoware_ml.metrics.detection3d.tp_errors import TpErrors
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.report import MetricKey
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)


def _suite(recall_targets=None, thresholds=(0.5, 1.0, 2.0, 4.0), **kwargs):
    """Build a detection suite with the full standard metric set injected.

    Thresholds now live on the AP-family metrics, so the helper routes them there.
    """
    return Detection3DMetricSuite(
        components=[
            MeanAP(thresholds=thresholds),
            HeadingAP(thresholds=thresholds),
            Nds(thresholds=thresholds, tp_threshold=thresholds[0]),
            TpErrors(
                recall_targets=recall_targets, thresholds=thresholds, tp_threshold=thresholds[0]
            ),
        ],
        **kwargs,
    )


def _prediction(
    centers: list[tuple[float, float]],
    scores: list[float],
    labels: list[int],
) -> Detection3DSamplePredictions:
    boxes = torch.zeros((len(centers), 7), dtype=torch.float32)
    if centers:
        boxes[:, :2] = torch.tensor(centers, dtype=torch.float32)
    return prediction(
        boxes, torch.tensor(scores, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
    )


def _boxes(centers: list[tuple[float, float]]) -> torch.Tensor:
    boxes = torch.zeros((len(centers), 7), dtype=torch.float32)
    if centers:
        boxes[:, :2] = torch.tensor(centers, dtype=torch.float32)
    return boxes


def _detailed_prediction(
    boxes: list[tuple[float, float, float, float, float, float, float, float, float]],
    scores: list[float],
    labels: list[int],
) -> Detection3DSamplePredictions:
    return prediction(
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def _detailed_boxes(
    boxes: list[tuple[float, float, float, float, float, float, float, float, float]],
) -> torch.Tensor:
    return torch.tensor(boxes, dtype=torch.float32)


def _eval_output(
    predictions: list[Detection3DSamplePredictions],
    gt_boxes: list[torch.Tensor],
    gt_labels: list[torch.Tensor],
    gt_num_points: list[torch.Tensor] | None = None,
) -> EvalOutput:
    frames = [
        detection_frame(
            predictions=frame_predictions,
            gt_boxes=boxes,
            gt_labels=labels,
            gt_num_points=None if gt_num_points is None else gt_num_points[index],
        )
        for index, (frame_predictions, boxes, labels) in enumerate(
            zip(predictions, gt_boxes, gt_labels, strict=True)
        )
    ]
    return detection_eval_output(frames)


def _update(
    metric: Detection3DMetricSuite,
    predictions: list[Detection3DSamplePredictions],
    gt_boxes: list[torch.Tensor],
    gt_labels: list[torch.Tensor],
    gt_num_points: list[torch.Tensor] | None = None,
) -> None:
    metric.update(_eval_output(predictions, gt_boxes, gt_labels, gt_num_points))


class _DummyDetection3DModel(MetricEvalMixin):
    """Minimal model exercising the metric lifecycle through the mixin."""

    def __init__(self, metric_suites: list[Detection3DMetricSuite]) -> None:
        super().__init__(metric_suites=metric_suites)
        self.logged_metrics: list[dict[str, float]] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def build_eval_output(self, batch: dict[str, Any], outputs: Any) -> EvalOutput:
        return _eval_output(outputs, batch["gt_boxes"], batch["gt_labels"])

    def log_dict(self, values: dict[str, float], **kwargs: object) -> None:
        del kwargs
        self.logged_metrics.append(values)


def test_center_distance_map_is_one_for_perfect_predictions() -> None:
    metric = _suite(thresholds=(0.5, 1.0))
    _update(
        metric,
        predictions=[_prediction([(0.1, 0.0), (10.0, 10.0)], [0.9, 0.8], [0, 1])],
        gt_boxes=[_boxes([(0.0, 0.0), (10.2, 10.0)])],
        gt_labels=[torch.tensor([0, 1], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )


def test_center_distance_ap_penalizes_tight_threshold_misses() -> None:
    # At threshold 0.5m the prediction (0.75m away) misses; at 1.0m it hits.
    metric_tight = _suite(thresholds=(0.5,))
    _update(
        metric_tight,
        predictions=[_prediction([(0.75, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )
    assert torch.isclose(
        torch.tensor(metric_tight.result(EvalStage.VAL).metric_value(MetricKey(name="mAP"))),
        torch.tensor(0.0),
    )

    metric_loose = _suite(thresholds=(1.0,))
    _update(
        metric_loose,
        predictions=[_prediction([(0.75, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )
    assert torch.isclose(
        torch.tensor(metric_loose.result(EvalStage.VAL).metric_value(MetricKey(name="mAP"))),
        torch.tensor(1.0),
    )


def test_center_distance_ap_ignores_classes_without_ground_truth() -> None:
    metric = _suite(thresholds=(0.5,))
    _update(
        metric,
        predictions=[_prediction([(100.0, 100.0), (0.0, 0.0)], [0.99, 0.9], [1, 0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )


def test_center_distance_map_skips_configured_class_without_ground_truth() -> None:
    """
    Input: classes car and pedestrian, one matched car, one pedestrian prediction, no pedestrian
        ground truth.
    Expected: the pedestrian AP is undefined and the mean covers the car alone, as it would
        without the pedestrian prediction.
    Check: mAP_pedestrian is NaN and mAP is 1.
    """
    metric = _suite(thresholds=(0.5,), class_names=("car", "pedestrian"))
    _update(
        metric,
        predictions=[_prediction([(100.0, 100.0), (0.0, 0.0)], [0.99, 0.9], [1, 0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert math.isnan(metrics.metric_value(MetricKey(name="mAP_pedestrian")))
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )


def test_center_distance_map_reports_class_and_range_breakdowns() -> None:
    metric = _suite(thresholds=(0.5,), class_names=("car", "pedestrian"))
    _update(
        metric,
        predictions=[
            _prediction([(10.0, 0.0), (60.0, 0.0), (100.0, 0.0)], [0.9, 0.8, 0.7], [0, 1, 0]),
        ],
        gt_boxes=[_boxes([(10.0, 0.0), (60.0, 0.0), (100.0, 0.0)])],
        gt_labels=[torch.tensor([0, 1, 0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP_car"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP_pedestrian"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP_car", range_suffix="0m_50m"))),
        torch.tensor(1.0),
    )
    assert torch.isclose(
        torch.tensor(
            metrics.metric_value(MetricKey(name="mAP_pedestrian", range_suffix="50m_90m"))
        ),
        torch.tensor(1.0),
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP_car", range_suffix="90m_121m"))),
        torch.tensor(1.0),
    )


def test_eval_class_range_filters_ground_truth_only_for_total_metric() -> None:
    metric = _suite(
        thresholds=(0.5,),
        class_names=("car",),
        ranges=(MetricRange("0-200m", 0.0, 200.0),),
        max_distances={"car": 50.0},
    )
    _update(
        metric,
        predictions=[_prediction([(100.0, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(100.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )

    # The GT at 100 m is filtered by max_distances (car capped at 50 m) and the
    # phantom prediction remains. Without ground truth the AP is undefined, and
    # the monitored key is always present, never dropped.
    report = metric.result(EvalStage.VAL)
    assert math.isnan(report.metric_value(MetricKey(name="mAP")))
    assert math.isnan(report.metric_value(MetricKey(name="mAP_car")))


def test_eval_class_range_requires_class_names() -> None:
    with pytest.raises(ValueError, match="class_names"):
        _suite(max_distances={"car": 50.0})


def test_min_num_points_filters_gt_num_points() -> None:
    metric = _suite(thresholds=(0.5,), min_num_points=2)
    _update(
        metric,
        predictions=[_prediction([(10.0, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(0.0, 0.0), (10.0, 0.0)])],
        gt_labels=[torch.tensor([0, 0], dtype=torch.long)],
        gt_num_points=[torch.tensor([1, 5], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )


def test_accumulates_predictions_across_multiple_update_calls() -> None:
    metric = _suite(thresholds=(0.5,))
    _update(
        metric,
        predictions=[_prediction([(0.0, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )
    _update(
        metric,
        predictions=[_prediction([(1.0, 0.0)], [0.8], [0])],
        gt_boxes=[_boxes([(1.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )


def test_center_distance_ap_reports_imperfect_precision_recall_curve() -> None:
    metric = _suite(thresholds=(0.5,))
    _update(
        metric,
        predictions=[
            _prediction([(0.0, 0.0), (20.0, 0.0), (10.0, 0.0)], [0.9, 0.8, 0.7], [0, 0, 0])
        ],
        gt_boxes=[_boxes([(0.0, 0.0), (10.0, 0.0)])],
        gt_labels=[torch.tensor([0, 0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert 0.0 < metrics.metric_value(MetricKey(name="mAP")) < 1.0


def test_non_integer_detection3d_range_suffixes_do_not_collide() -> None:
    metric = _suite(
        thresholds=(0.5,),
        ranges=(
            MetricRange("0-50m", 0.0, 50.0),
            MetricRange("0-50.5m", 0.0, 50.5),
        ),
    )
    _update(
        metric,
        predictions=[_prediction([(0.0, 0.0)], [0.9], [0])],
        gt_boxes=[_boxes([(0.0, 0.0)])],
        gt_labels=[torch.tensor([0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.VAL)

    assert MetricKey(name="mAP", range_suffix="0m_50m") in metrics.metric_names()
    assert MetricKey(name="mAP", range_suffix="0m_50p5m") in metrics.metric_names()


def test_metric_eval_mixin_logs_test_map() -> None:
    model = _DummyDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
    model.on_test_epoch_start()
    model.on_test_batch_end(
        {"model_outputs": [_prediction([(0.0, 0.0)], [0.9], [0])]},
        {
            "gt_boxes": [_boxes([(0.0, 0.0)])],
            "gt_labels": [torch.tensor([0], dtype=torch.long)],
        },
        batch_idx=0,
    )
    model.on_test_epoch_end()

    assert model.logged_metrics[-1]["test/det3d/mAP"] == pytest.approx(1.0)


def test_metric_eval_mixin_clones_empty_suites_that_leave_its_own_alone() -> None:
    """Test that clone_metrics() gives empty copies whose updates stay out of the model's suites.

    Input: a model whose test suite accumulated one frame, and the clones of its test suites,
        one of them updated with another frame.
    Expected: one clone, empty before its update; afterwards it holds one frame and reports
        its mAP, and the model's suite still holds its own single frame.
    Check: ``frames_seen`` of the clone and of the model's suite, and the clone's mAP.
    """
    model = _DummyDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
    batch = {"gt_boxes": [_boxes([(0.0, 0.0)])], "gt_labels": [torch.tensor([0])]}
    model.on_test_epoch_start()
    model.on_test_batch_end([_prediction([(0.0, 0.0)], [0.9], [0])], batch, batch_idx=0)

    (clone,) = model.clone_metrics(EvalStage.TEST)
    assert int(clone.frames_seen) == 0
    _update(
        clone,
        predictions=[_prediction([(0.0, 0.0)], [0.9], [0])],
        gt_boxes=batch["gt_boxes"],
        gt_labels=batch["gt_labels"],
    )

    (own,) = model._stage_suites(EvalStage.TEST)
    assert int(clone.frames_seen) == 1
    assert int(own.frames_seen) == 1
    result = clone.result(EvalStage.TEST)
    assert result.metric_value(MetricKey(name="mAP")) == pytest.approx(1.0)


def test_metric_eval_mixin_logs_val_map() -> None:
    model = _DummyDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
    model.on_validation_epoch_start()
    model.on_validation_batch_end(
        {"model_outputs": [_prediction([(0.0, 0.0)], [0.9], [0])]},
        {
            "gt_boxes": [_boxes([(0.0, 0.0)])],
            "gt_labels": [torch.tensor([0], dtype=torch.long)],
        },
        batch_idx=0,
    )
    model.on_validation_epoch_end()

    assert model.logged_metrics[-1]["val/det3d/mAP"] == pytest.approx(1.0)


def test_metric_eval_mixin_rejects_a_missing_eval_output_part() -> None:
    class _BadModel(_DummyDetection3DModel):
        def build_eval_output(self, batch: dict[str, Any], outputs: Any) -> EvalOutput:
            return EvalOutput()  # no detection3d frames for a detection suite

    model = _BadModel(metric_suites=[_suite(thresholds=(0.5,))])
    model.on_validation_epoch_start()
    with pytest.raises(ValueError, match="detection3d frames"):
        model.on_validation_batch_end(
            {"model_outputs": [_prediction([(0.0, 0.0)], [0.9], [0])]},
            {"gt_boxes": [_boxes([(0.0, 0.0)])], "gt_labels": [torch.tensor([0])]},
            batch_idx=0,
        )


def test_detailed_center_distance_metrics_report_ap_aph_and_nds() -> None:
    metric = _suite(
        thresholds=(0.5,),
        class_names=("car",),
        ranges=(MetricRange("0-50m", 0.0, 50.0),),
    )
    boxes = [(float(i), 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 1.0, 0.0) for i in range(10)]
    _update(
        metric,
        predictions=[_detailed_prediction(boxes, [1.0 - 0.01 * i for i in range(10)], [0] * 10)],
        gt_boxes=[_detailed_boxes(boxes)],
        gt_labels=[torch.zeros(10, dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.TEST)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAPH"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="AP_car_0p5m"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="APH_car_0p5m"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="num_match_car_0p5m"))), torch.tensor(10.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="max_f1_car_0p5m"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="optimal_conf_car_0p5m"))),
        torch.tensor(0.91),
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mATE_default"))), torch.tensor(0.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAOE_default"))), torch.tensor(0.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mASE_default"))), torch.tensor(0.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAVE_default"))), torch.tensor(0.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAAE_default"))), torch.tensor(1.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="map_based_nds"))), torch.tensor(0.9)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP_car", range_suffix="0m_50m"))),
        torch.tensor(1.0),
    )


def test_detailed_center_distance_metrics_penalize_heading_for_maph() -> None:
    metric = _suite(thresholds=(0.5,), class_names=("car",), ranges=())
    pred_boxes = [(float(i), 0.0, 0.0, 4.0, 2.0, 1.5, torch.pi / 2, 0.0, 0.0) for i in range(10)]
    gt_boxes = [(float(i), 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0) for i in range(10)]
    _update(
        metric,
        predictions=[
            _detailed_prediction(pred_boxes, [1.0 - 0.01 * i for i in range(10)], [0] * 10)
        ],
        gt_boxes=[_detailed_boxes(gt_boxes)],
        gt_labels=[torch.zeros(10, dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.TEST)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAP"))), torch.tensor(1.0)
    )
    assert (
        0.0
        < metrics.metric_value(MetricKey(name="mAPH"))
        < metrics.metric_value(MetricKey(name="mAP"))
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="mAOE_default"))),
        torch.tensor(torch.pi / 2),
    )


def test_detailed_center_distance_metrics_report_optimal_error_subset() -> None:
    metric = _suite(
        thresholds=(0.5,),
        class_names=("car",),
        ranges=(),
        recall_targets=(RecallTarget(name="default", recall=0.10),),
    )
    _update(
        metric,
        predictions=[
            _detailed_prediction(
                [
                    (0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0),
                    (10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0),
                    (20.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0),
                ],
                [0.9, 0.8, 0.7],
                [0, 0, 0],
            )
        ],
        gt_boxes=[
            _detailed_boxes(
                [
                    (0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0),
                    (20.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0),
                ]
            )
        ],
        gt_labels=[torch.tensor([0, 0], dtype=torch.long)],
    )

    metrics = metric.result(EvalStage.TEST)

    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="num_match_car_0p5m"))), torch.tensor(2.0)
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="tp_error_num_match_car_optimal_0p5m"))),
        torch.tensor(2.0),
    )
    assert torch.isclose(
        torch.tensor(metrics.metric_value(MetricKey(name="optimal_conf_car_0p5m"))),
        torch.tensor(0.7),
    )


def test_match_by_cost_equals_reference_global_greedy() -> None:
    # The vectorized per-frame matcher must reproduce the straightforward
    # single-pass global greedy exactly: frame-local claims make per-frame
    # score order equivalent to global score order.
    rng = np.random.default_rng(11)

    def _random_sample() -> Detection3DSample:
        def _boxes(n):
            boxes = np.zeros((n, 9), dtype=np.float32)
            boxes[:, :2] = rng.uniform(-40, 40, (n, 2))
            boxes[:, 3:6] = rng.uniform(0.5, 5.0, (n, 3))
            boxes[:, 6] = rng.uniform(-np.pi, np.pi, n)
            boxes[:, 7:9] = rng.uniform(-5, 5, (n, 2))
            return torch.from_numpy(boxes)

        num_pred, num_gt = int(rng.integers(0, 12)), int(rng.integers(0, 8))
        return Detection3DSample(
            pred_boxes=_boxes(num_pred),
            pred_scores=torch.from_numpy(rng.uniform(0, 1, num_pred).astype(np.float32)),
            pred_labels=torch.from_numpy(rng.integers(0, 3, num_pred)),
            gt_boxes=_boxes(num_gt),
            gt_labels=torch.from_numpy(rng.integers(0, 3, num_gt)),
        )

    def _reference(samples, label, threshold):
        """Direct port of the retired single-pass global greedy matcher."""
        records, gt_by_sample, claimed = [], [], []
        total_gt = 0
        for sample_index, sample in enumerate(samples):
            gt = sample.gt_boxes[sample.gt_labels == label].numpy().astype(np.float64)
            gt_by_sample.append(gt)
            claimed.append(np.zeros(gt.shape[0], dtype=bool))
            total_gt += gt.shape[0]
            mask = sample.pred_labels == label
            for score, box in zip(
                sample.pred_scores[mask].numpy(), sample.pred_boxes[mask].numpy(), strict=True
            ):
                records.append((float(score), sample_index, box.astype(np.float64)))
        records.sort(key=lambda record: record[0], reverse=True)
        scores = np.array([record[0] for record in records])
        tp = np.zeros(len(records))
        ate = np.full(len(records), np.nan)
        for i, (_, sample_index, box) in enumerate(records):
            gt = gt_by_sample[sample_index]
            if gt.shape[0] == 0:
                continue
            costs = np.linalg.norm(gt[:, :2] - box[:2], axis=1)
            costs[claimed[sample_index]] = np.inf
            best = int(np.argmin(costs))
            if costs[best] <= threshold:
                tp[i] = 1.0
                claimed[sample_index][best] = True
                ate[i] = np.linalg.norm(box[:2] - gt[best, :2])
        return total_gt, scores, tp, ate

    samples = [_random_sample() for _ in range(30)]
    for label in range(3):
        for threshold in (0.5, 2.0, 4.0):
            curve = match_by_cost(samples, label, threshold, cost_center)
            total_gt, scores, tp, ate = _reference(samples, label, threshold)
            assert curve.total_gt == total_gt
            np.testing.assert_allclose(curve.scores, scores)
            np.testing.assert_array_equal(curve.true_positive, tp)
            np.testing.assert_allclose(curve.translation_error, ate, rtol=1e-9)


class TestGtKeepMask(unittest.TestCase):
    """Tests for the ground truth keep mask of one frame."""

    CLASS_NAMES = ("car", "truck", "bus", "pedestrian")

    @staticmethod
    def _box_by_box(
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        class_names: tuple[str, ...],
        max_distances: dict[str, float | None],
    ) -> torch.Tensor:
        """Apply the distance caps one box at a time, as the rule is stated."""
        keep = torch.ones(gt_boxes.shape[0], dtype=torch.bool)
        distances = torch.linalg.vector_norm(gt_boxes[:, :2].to(dtype=torch.float32), dim=1)
        for index, label in enumerate(gt_labels.tolist()):
            if not 0 <= label < len(class_names):
                continue
            cap = max_distances.get(class_names[label])
            if cap is not None and float(distances[index]) > cap:
                keep[index] = False
        return keep

    def test_distance_caps_match_the_box_by_box_rule(self) -> None:
        """Test that the caps drop exactly the boxes a box-by-box check drops.

        Input: 0, 1, 7 and 400 boxes with x and y drawn from -120 to 120 m, labels from -1
        to 5 over four classes, caps for car and truck, a ``None`` cap for pedestrian, and a
        cap for bicycle, which is not in the class list.
        Expected: the mask equals ``_box_by_box``, which skips labels outside the class list
        and classes without a cap.
        Check: the mask's dtype and values for every box count, and that the boxes drawn
        include both kept and dropped ones.
        """
        generator = torch.Generator().manual_seed(0)
        # A cap per class but one, one class with an explicit ``None``, and labels on
        # both sides of the class list, which no cap applies to.
        max_distances = {"car": 50.2, "truck": 90.0, "pedestrian": None, "bicycle": 10.0}
        for num_boxes in (0, 1, 7, 400):
            gt_boxes = torch.zeros((num_boxes, 7), dtype=torch.float32)
            gt_boxes[:, :2] = (torch.rand((num_boxes, 2), generator=generator) - 0.5) * 240.0
            gt_labels = torch.randint(-1, 6, (num_boxes,), generator=generator)
            keep = gt_keep_mask(
                gt_boxes, gt_labels, None, self.CLASS_NAMES, max_distances, min_num_points=0
            )
            expected = self._box_by_box(gt_boxes, gt_labels, self.CLASS_NAMES, max_distances)
            self.assertEqual(keep.dtype, torch.bool)
            self.assertEqual(keep.tolist(), expected.tolist())
        self.assertFalse(bool(expected.all()))
        self.assertTrue(bool(expected.any()))

    def test_distance_cap_is_not_rounded_to_float32(self) -> None:
        """Test that a box is compared with the cap itself, not its float32 rounding.

        Input: two car boxes with a 50.2 m cap, one at 50.2 stored as float32, which rounds
        it up to just beyond the cap, and one at the next float32 below that.
        Expected: the first box is dropped and the second kept, as a float64 comparison
        decides. A float32 comparison would keep both.
        Check: the rounding goes the stated way, and the mask is [False, True].
        """
        beyond = torch.tensor(50.2, dtype=torch.float32)
        within = torch.nextafter(beyond, torch.tensor(0.0))
        self.assertGreater(float(beyond), 50.2)
        self.assertLess(float(within), 50.2)
        gt_boxes = torch.zeros((2, 7), dtype=torch.float32)
        gt_boxes[0, 0] = beyond
        gt_boxes[1, 1] = -within
        gt_labels = torch.zeros(2, dtype=torch.long)

        keep = gt_keep_mask(
            gt_boxes, gt_labels, None, self.CLASS_NAMES, {"car": 50.2}, min_num_points=0
        )

        self.assertEqual(keep.tolist(), [False, True])

    def test_box_at_its_cap_and_labels_below_the_class_list_are_kept(self) -> None:
        """Test that a box exactly at its cap is kept and a negative label gets no cap.

        Input: two car boxes exactly 50 m away, at (50, 0) and (30, 40) m, with a 50 m car
        cap, and four boxes 100 m away with labels -2 to -5, with a cap below 100 m for
        every class.
        Expected: a box at its cap is kept, as the box-by-box rule drops only boxes beyond
        it; labels outside the class list get no cap, so the boxes at 100 m are kept. Read
        as indices from the end, labels -2 to -5 would take the caps of the four classes.
        Check: the mask keeps all six boxes.
        """
        gt_boxes = torch.zeros((6, 7), dtype=torch.float32)
        gt_boxes[:, :2] = torch.tensor(
            [[50.0, 0.0], [30.0, 40.0], [100.0, 0.0], [100.0, 0.0], [0.0, 100.0], [0.0, 100.0]]
        )
        gt_labels = torch.tensor([0, 0, -2, -3, -4, -5])
        max_distances = {"car": 50.0, "truck": 90.0, "bus": 90.0, "pedestrian": 40.0}

        keep = gt_keep_mask(
            gt_boxes, gt_labels, None, self.CLASS_NAMES, max_distances, min_num_points=0
        )

        self.assertEqual(keep.tolist(), [True] * 6)

    def test_distance_caps_combine_with_the_point_count(self) -> None:
        """Test that a box has to pass both its class's cap and the point count.

        Input: four car boxes, at 10 m and 60 m with 5 and with 1 point each, a 50 m cap
        and a minimum of 2 points.
        Expected: only the box within the cap and with enough points is kept.
        Check: the mask is [True, False, False, False].
        """
        gt_boxes = torch.zeros((4, 7), dtype=torch.float32)
        gt_boxes[:, 0] = torch.tensor([10.0, 10.0, 60.0, 60.0])
        gt_labels = torch.zeros(4, dtype=torch.long)
        gt_num_points = torch.tensor([5, 1, 5, 1])

        keep = gt_keep_mask(
            gt_boxes, gt_labels, gt_num_points, self.CLASS_NAMES, {"car": 50.0}, min_num_points=2
        )

        self.assertEqual(keep.tolist(), [True, False, False, False])
