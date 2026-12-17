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

"""Tests for the detection (matched-pair) and segmentation (point) confusion metrics."""

from __future__ import annotations

import numpy as np
import torch

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.confusion_report import confusion_cells
from autoware_ml.metrics.detection3d.confusion_matrix import ConfusionMatrix as Det3DConfusion
from autoware_ml.metrics.detection3d.matching import Detection3DState
from autoware_ml.metrics.detection3d.structures import Detection3DSample
from autoware_ml.metrics.segmentation3d.confusion import ConfusionState
from autoware_ml.metrics.segmentation3d.confusion_matrix import ConfusionMatrix as Seg3DConfusion
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.report import MetricKey
from autoware_ml.types.metrics import MatchCost
from autoware_ml.metrics.tests.eval_output_fixtures import (
    segmentation_eval_output,
    segmentation_frame,
)


def test_confusion_cells_key_each_count_by_true_then_predicted_class() -> None:
    matrix = np.array([[5, 1], [2, 7]], dtype=np.int64)
    cells = confusion_cells(matrix, ("road", "obstacle"))
    assert cells.metric_value(MetricKey(name="confusion_road__road")) == 5.0
    assert cells.metric_value(MetricKey(name="confusion_road__obstacle")) == 1.0
    assert cells.metric_value(MetricKey(name="confusion_obstacle__road")) == 2.0
    assert cells.metric_value(MetricKey(name="confusion_obstacle__obstacle")) == 7.0


def _det3d_sample(pred_xy_label, gt_xy_label) -> Detection3DSample:
    def box(x, y):
        return [float(x), float(y), 0.0, 4.0, 2.0, 1.5, 0.0]

    return Detection3DSample(
        pred_boxes=torch.tensor([box(x, y) for x, y, _ in pred_xy_label]),
        pred_scores=torch.tensor([0.9] * len(pred_xy_label)),
        pred_labels=torch.tensor([lbl for _, _, lbl in pred_xy_label], dtype=torch.long),
        gt_boxes=torch.tensor([box(x, y) for x, y, _ in gt_xy_label]),
        gt_labels=torch.tensor([lbl for _, _, lbl in gt_xy_label], dtype=torch.long),
        ignored_gt_boxes=torch.zeros((0, 9)),
        ignored_gt_labels=torch.zeros(0, dtype=torch.long),
    )


def test_det3d_confusion_counts_matched_label_pair() -> None:
    # A car prediction (label 0) sits on a truck GT (label 1) -> confusion[truck, car].
    sample = _det3d_sample([(10.0, 0.0, 0)], [(10.0, 0.0, 1)])
    state = Detection3DState(
        samples=[sample], class_names=("car", "truck"), match_cost=MatchCost.CENTER
    )
    out = Det3DConfusion(match_threshold=2.0).evaluate(state, EvalStage.TEST)
    assert out.metric_value(MetricKey(name="confusion_truck__car")) == 1.0
    assert out.metric_value(MetricKey(name="confusion_truck__truck")) == 0.0
    assert out.metric_value(MetricKey(name="confusion_car__car")) == 0.0


def test_det3d_confusion_drops_unmatched() -> None:
    # Prediction 100 m from the only GT -> no match -> empty matrix.
    sample = _det3d_sample([(100.0, 0.0, 0)], [(10.0, 0.0, 0)])
    state = Detection3DState(
        samples=[sample], class_names=("car", "truck"), match_cost=MatchCost.CENTER
    )
    out = Det3DConfusion(match_threshold=2.0).evaluate(state, EvalStage.TEST)
    assert all(out.metric_value(key) == 0.0 for key in out.metric_names())


def test_seg3d_confusion_reads_state_matrix() -> None:
    state = ConfusionState(
        confusion=torch.tensor([[5, 1], [2, 7]]),
        class_names=("road", "obstacle"),
        num_classes=2,
        num_frames=1,
    )
    out = Seg3DConfusion().evaluate(state, EvalStage.TEST)
    assert out.metric_value(MetricKey(name="confusion_road__obstacle")) == 1.0
    assert out.metric_value(MetricKey(name="confusion_obstacle__road")) == 2.0


def test_seg3d_confusion_grouped_folds_intra_group_pairs() -> None:
    # car<->truck confusion folds into the grouped_vehicle diagonal.
    names = ("car", "truck", "road", "sidewalk")
    table = Segmentation3DClassTable.from_catalog(
        {
            "car": {"group": "grouped_vehicle"},
            "truck": {"group": "grouped_vehicle"},
            "road": {"group": "grouped_flat"},
            "sidewalk": {"group": "grouped_flat"},
        },
        names,
    )
    suite = Segmentation3DConfusionMatrixMetricSuite(
        components=[Seg3DConfusion(stages=["test"])],
        num_classes=4,
        class_names=names,
        ranges=(),
        class_table=table,
        grouped=True,
    )
    suite.update(
        segmentation_eval_output(
            [
                segmentation_frame(
                    pred=torch.tensor([0, 1, 2, 3]),
                    target=torch.tensor([1, 0, 3, 2]),  # all intra-group swaps
                    coord=torch.zeros((4, 3)),
                )
            ]
        )
    )
    report = suite.result(EvalStage.TEST)
    # Both vehicle points land in the grouped_vehicle diagonal, none leak to flat.
    assert report.metric_value(MetricKey(name="confusion_grouped_vehicle__grouped_vehicle")) == 2.0
    assert report.metric_value(MetricKey(name="confusion_grouped_vehicle__grouped_flat")) == 0.0
    assert report.metric_value(MetricKey(name="confusion_grouped_flat__grouped_vehicle")) == 0.0
    assert report.metric_value(MetricKey(name="confusion_grouped_flat__grouped_flat")) == 2.0
    assert MetricKey(name="confusion_car__truck") not in report.metric_names()
