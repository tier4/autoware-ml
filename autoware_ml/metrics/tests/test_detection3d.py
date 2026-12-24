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

from jaxtyping import Shaped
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
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)
from autoware_ml.models.tests.batch_inputs_fixtures import build_batch_inputs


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


#: The ground truth boxes and labels of every frame, by name.
_Batch = dict[str, list[Shaped[torch.Tensor, "*shape"]]]


class _DummyDetection3DModel(MetricEvalMixin):
    """Minimal model exercising the metric lifecycle through the mixin."""

    def __init__(self, metric_suites: list[Detection3DMetricSuite]) -> None:
        super().__init__(metric_suites=metric_suites)
        self.logged_metrics: list[dict[str, float]] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def decode_outputs(
        self,
        batch: _Batch,
        outputs: list[Detection3DSamplePredictions],
    ) -> list[Detection3DSamplePredictions]:
        """Give the outputs back: this model's outputs are its decoded predictions."""
        del batch
        return outputs

    def build_eval_output(
        self,
        batch: _Batch,
        predictions: list[Detection3DSamplePredictions],
    ) -> EvalOutput:
        return _eval_output(predictions, batch["gt_boxes"], batch["gt_labels"])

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


class _DecodingDetection3DModel(_DummyDetection3DModel):
    """A model whose raw outputs are the box centers of every frame, decoded into predictions."""

    num_decoded_batches = 0

    def decode_outputs(
        self,
        batch: _Batch,
        outputs: list[list[tuple[float, float]]],
    ) -> list[Detection3DSamplePredictions]:
        """Turn the centers of every frame into one confident box of class 0 each.

        Args:
            batch: The ground truth of the batch, unused.
            outputs: The box centers of every frame.

        Returns:
            The predictions of every frame.
        """
        del batch
        self.num_decoded_batches += 1
        return [
            _prediction(centers, [0.9] * len(centers), [0] * len(centers)) for centers in outputs
        ]


class TestEvalStepDecodesTheOutputs(unittest.TestCase):
    """The evaluation step scores what ``decode_outputs`` makes of the raw outputs."""

    def test_the_eval_output_is_built_from_the_decoded_predictions(self) -> None:
        """Test that the raw outputs of a batch are decoded before they are paired and scored.

        Input: a test batch whose raw outputs are the center of one box, which is the ground
            truth box, on a model that decodes centers into predictions.
        Expected: the batch is decoded once and the box is scored as a prediction, a perfect mAP.
        Check: the number of decoded batches and the logged test mAP.
        """
        model = _DecodingDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
        model.on_test_epoch_start()
        model.on_test_batch_end(
            {"model_outputs": [[(0.0, 0.0)]]},
            {
                "gt_boxes": [_boxes([(0.0, 0.0)])],
                "gt_labels": [torch.tensor([0], dtype=torch.long)],
            },
            batch_idx=0,
        )
        model.on_test_epoch_end()

        self.assertEqual(model.num_decoded_batches, 1)
        self.assertAlmostEqual(model.logged_metrics[-1]["test/det3d/mAP"], 1.0)

    def test_predictions_of_the_step_are_not_decoded_again(self) -> None:
        """Test that the predictions a test step decoded itself are scored as they are.

        Input: a test batch whose step gave the ground truth box under ``"predictions"``.
        Expected: nothing is decoded, and the box is scored as a prediction, a perfect mAP.
        Check: the number of decoded batches and the logged test mAP.
        """
        model = _DecodingDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
        model.on_test_epoch_start()
        model.on_test_batch_end(
            {"predictions": [_prediction([(0.0, 0.0)], [0.9], [0])]},
            {
                "gt_boxes": [_boxes([(0.0, 0.0)])],
                "gt_labels": [torch.tensor([0], dtype=torch.long)],
            },
            batch_idx=0,
        )
        model.on_test_epoch_end()

        self.assertEqual(model.num_decoded_batches, 0)
        self.assertAlmostEqual(model.logged_metrics[-1]["test/det3d/mAP"], 1.0)


class TestDecodeOutputsIsRequired(unittest.TestCase):
    """The mixin scores the predictions of a model, so the model has to decode its outputs."""

    def test_a_class_without_a_decoding_is_refused_by_name(self) -> None:
        """Test that the mixin alone does not decode, and says which class has to.

        Input: the bare mixin, which no model class completes.
        Expected: NotImplementedError naming the class and ``decode_outputs()``.
        Check: the error message.
        """
        with self.assertRaisesRegex(
            NotImplementedError, r"MetricEvalMixin must implement decode_outputs\(\)"
        ):
            MetricEvalMixin().decode_outputs(build_batch_inputs(), ModelOutputs())


def test_metric_eval_mixin_rejects_a_missing_eval_output_part() -> None:
    class _BadModel(_DummyDetection3DModel):
        def build_eval_output(
            self,
            batch: _Batch,
            predictions: list[Detection3DSamplePredictions],
        ) -> EvalOutput:
            return EvalOutput()  # no detection3d frames for a detection suite

    model = _BadModel(metric_suites=[_suite(thresholds=(0.5,))])
    model.on_validation_epoch_start()
    with pytest.raises(
        ValueError, match="detection3d frames.*in the predictions of _BadModel nor in the batch"
    ):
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
            ignored_gt_boxes=torch.zeros((0, 9)),
            ignored_gt_labels=torch.zeros(0, dtype=torch.long),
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

    @staticmethod
    def _caps(max_distances: list[float]) -> torch.Tensor:
        """Max distance of every class by label, as the class table holds it."""
        return torch.tensor(max_distances, dtype=torch.float64)

    @staticmethod
    def _box_by_box(
        gt_boxes: torch.Tensor, gt_labels: torch.Tensor, max_distances: list[float]
    ) -> torch.Tensor:
        """Apply the distance caps one box at a time, as the rule is stated."""
        keep = torch.ones(gt_boxes.shape[0], dtype=torch.bool)
        distances = torch.linalg.vector_norm(gt_boxes[:, :2].to(dtype=torch.float32), dim=1)
        for index, label in enumerate(gt_labels.tolist()):
            if float(distances[index]) > max_distances[label]:
                keep[index] = False
        return keep

    def test_distance_caps_match_the_box_by_box_rule(self) -> None:
        """Test that the caps drop exactly the boxes a box-by-box check drops.

        Input: 0, 1, 7 and 400 boxes with x and y drawn from -120 to 120 m, labels over four
        classes with caps of 50.2, 90, 121 and 40 m.
        Expected: the mask equals ``_box_by_box``.
        Check: the mask's dtype and values for every box count, and that the boxes drawn
        include both kept and dropped ones.
        """
        generator = torch.Generator().manual_seed(0)
        max_distances = [50.2, 90.0, 121.0, 40.0]
        for num_boxes in (0, 1, 7, 400):
            gt_boxes = torch.zeros((num_boxes, 7), dtype=torch.float32)
            gt_boxes[:, :2] = (torch.rand((num_boxes, 2), generator=generator) - 0.5) * 240.0
            gt_labels = torch.randint(0, 4, (num_boxes,), generator=generator)
            keep = gt_keep_mask(
                gt_boxes, gt_labels, None, self._caps(max_distances), min_num_points=0
            )
            expected = self._box_by_box(gt_boxes, gt_labels, max_distances)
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

        keep = gt_keep_mask(gt_boxes, gt_labels, None, self._caps([50.2]), min_num_points=0)

        self.assertEqual(keep.tolist(), [False, True])

    def test_box_at_its_cap_is_kept(self) -> None:
        """Test that a box exactly at its cap is kept.

        Input: two car boxes exactly 50 m away, at (50, 0) and (30, 40) m, with a 50 m cap.
        Expected: both are kept, as only a box beyond its cap is dropped.
        Check: the mask is [True, True].
        """
        gt_boxes = torch.zeros((2, 7), dtype=torch.float32)
        gt_boxes[:, :2] = torch.tensor([[50.0, 0.0], [30.0, 40.0]])
        gt_labels = torch.zeros(2, dtype=torch.long)

        keep = gt_keep_mask(gt_boxes, gt_labels, None, self._caps([50.0]), min_num_points=0)

        self.assertEqual(keep.tolist(), [True, True])

    def test_box_with_a_nan_center_is_kept(self) -> None:
        """Test that a box whose distance is NaN is not dropped by its cap.

        Input: a car box with a NaN x and a car box at 60 m as the last box, with a 50 m cap.
        Expected: the NaN box is kept, as it is not beyond its cap, and the box at 60 m is
        dropped.
        Check: the mask is [True, False].
        """
        gt_boxes = torch.zeros((2, 7), dtype=torch.float32)
        gt_boxes[0, 0] = float("nan")
        gt_boxes[1, 0] = 60.0
        gt_labels = torch.zeros(2, dtype=torch.long)

        keep = gt_keep_mask(gt_boxes, gt_labels, None, self._caps([50.0]), min_num_points=0)

        self.assertEqual(keep.tolist(), [True, False])

    def test_negative_label_raises_with_distances(self) -> None:
        """Test that a negative label is rejected instead of read as an index from the end.

        Input: three boxes at 20, 20 and 60 m with the labels 0, -1 and 0, and caps of 50 m
        and 10 m for two classes. Read from the end, label -1 would take the 10 m cap.
        Expected: ValueError naming the label.
        Check: the error message carries [-1].
        """
        gt_boxes = torch.zeros((3, 7), dtype=torch.float32)
        gt_boxes[:, 0] = torch.tensor([20.0, 20.0, 60.0])
        gt_labels = torch.tensor([0, -1, 0])

        with self.assertRaisesRegex(ValueError, "must not be negative.*\\[-1\\]"):
            gt_keep_mask(gt_boxes, gt_labels, None, self._caps([50.0, 10.0]), min_num_points=0)

    def test_empty_frame_with_both_filters(self) -> None:
        """Test that a frame without ground truth passes the distance and the point filter.

        Input: no boxes, no labels and no point counts, with a 50 m cap and a minimum of 2
        points.
        Expected: an empty boolean mask.
        Check: the shape and the dtype of the mask.
        """
        keep = gt_keep_mask(
            torch.zeros((0, 7), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.long),
            torch.zeros((0,), dtype=torch.long),
            self._caps([50.0]),
            min_num_points=2,
        )

        self.assertEqual(keep.shape, (0,))
        self.assertEqual(keep.dtype, torch.bool)

    def test_no_distances_keep_every_box(self) -> None:
        """Test that the distance filter is skipped without max distances.

        Input: a box at 500 m and ``None`` as the max distances.
        Expected: the box is kept.
        Check: the mask is [True].
        """
        gt_boxes = torch.zeros((1, 7), dtype=torch.float32)
        gt_boxes[0, 0] = 500.0

        keep = gt_keep_mask(gt_boxes, torch.tensor([2]), None, None, min_num_points=0)

        self.assertEqual(keep.tolist(), [True])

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
            gt_boxes, gt_labels, gt_num_points, self._caps([50.0]), min_num_points=2
        )

        self.assertEqual(keep.tolist(), [True, False, False, False])


class TestCloneMetrics(unittest.TestCase):
    """The copies of a model's suites an evaluation outside the Lightning loop fills."""

    def test_the_clones_are_empty_and_leave_the_suites_of_the_model_alone(self) -> None:
        """Test that clone_metric_suites() gives empty copies that the model's suites do not share.

        Input: a model whose test suite accumulated two frames, and the clone of that suite,
            updated with one frame.
        Expected: one clone, empty before its update; afterwards it holds one frame and
            reports its mAP, and the model's suite still holds its own two frames.
        Check: ``frames_seen`` of the clone and of the model's suite, and the clone's mAP.
        """
        model = _DummyDetection3DModel(metric_suites=[_suite(thresholds=(0.5,))])
        batch = {"gt_boxes": [_boxes([(0.0, 0.0)])], "gt_labels": [torch.tensor([0])]}
        model.on_test_epoch_start()
        for index in range(2):
            model.on_test_batch_end([_prediction([(0.0, 0.0)], [0.9], [0])], batch, index)

        (clone,) = model.clone_metric_suites(EvalStage.TEST)
        self.assertEqual(int(clone.frames_seen), 0)
        _update(
            clone,
            predictions=[_prediction([(0.0, 0.0)], [0.9], [0])],
            gt_boxes=batch["gt_boxes"],
            gt_labels=batch["gt_labels"],
        )

        (own,) = model._stage_suites(EvalStage.TEST)
        self.assertEqual((int(clone.frames_seen), int(own.frames_seen)), (1, 2))
        result = clone.result(EvalStage.TEST)
        self.assertAlmostEqual(result.metric_value(MetricKey(name="mAP")), 1.0)

    def test_only_the_suites_of_the_stage_are_cloned(self) -> None:
        """Test that clone_metric_suites() gives the suites that report at the stage, no others.

        Input: a model with a suite whose only component reports at the test stage, and one
            with mAP at both stages and NDS at the test stage.
        Expected: a clone of each for the test stage, which run every component; for the
            validation stage a clone of the second only, which runs the mAP.
        Check: the prefixes of the clones and the components active at their stage.
        """
        model = _DummyDetection3DModel(
            metric_suites=[
                Detection3DMetricSuite(components=[MeanAP(stages=("test",))], prefix="test_only"),
                Detection3DMetricSuite(components=[MeanAP(), Nds(stages=("test",))], prefix="both"),
            ]
        )
        for stage, expected in (
            (EvalStage.TEST, {"test_only": [MeanAP], "both": [MeanAP, Nds]}),
            (EvalStage.VAL, {"both": [MeanAP]}),
        ):
            with self.subTest(stage=stage.value):
                active = {
                    clone.prefix: [type(component) for component in clone.active_components()]
                    for clone in model.clone_metric_suites(stage)
                }
                self.assertEqual(active, expected)
