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

"""End-to-end: the detection suite computes per-box reachability TTC at update and
the criticality metrics (B1, B2) consume it."""

from __future__ import annotations

from math import inf
import unittest

import numpy as np
import pytest
import torch
from shapely.geometry import box

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.collision import CollisionTTC
from autoware_ml.metrics.detection3d.collision_weighted_map import CollisionWeightedMeanAP
from autoware_ml.metrics.detection3d.critical_fp_fn import CriticalFPFN
from autoware_ml.metrics.detection3d.matching import Detection3DState
from autoware_ml.metrics.detection3d.structures import Detection3DSample
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.geometry.reachability import ReachabilityParams
from autoware_ml.metrics.tests.conftest import (
    CLASS_NAMES,
    CLASS_TABLE,
    EGO,
    STUB_MAP_PATH,
    collision_box,
    serve_fake_map,
    stubbed_lanelet_map_loader,
)
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    empty_prediction,
    frame_meta,
    prediction,
)


@pytest.fixture(autouse=True)
def _serve_the_road() -> None:
    """Every frame of these tests drives on one long straight road."""
    serve_fake_map(box(-80.0, -60.0, 500.0, 60.0))


def test_suite_computes_ttc_and_criticality_metrics() -> None:
    collision = CollisionTTC(
        CLASS_TABLE,
        vehicle=EGO,
        params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
        max_speed_mps=10.0,
    )
    suite = Detection3DMetricSuite(
        components=[
            CriticalFPFN(confidences=(0.5,), match_threshold=2.0),
            CollisionWeightedMeanAP(thresholds=(2.0,), decay=0.5),
        ],
        class_names=CLASS_NAMES,
        collision=collision,
    )

    # GT: a lead car and a barrier ahead, both reachable in the worst case.
    gt_boxes = torch.tensor(
        [collision_box(25.0, 0.0), collision_box(30.0, 0.0)], dtype=torch.float32
    )
    gt_labels = torch.tensor([0, 8], dtype=torch.long)  # car, barrier
    # Preds: match both GT + a phantom barrier in the path (critical FP).
    preds = prediction(
        torch.tensor(
            [collision_box(25.0, 0.0), collision_box(30.0, 0.0), collision_box(18.0, 0.0)],
            dtype=torch.float32,
        ),
        torch.tensor([0.9, 0.9, 0.9], dtype=torch.float32),
        torch.tensor([0, 8, 8], dtype=torch.long),  # car, barrier, phantom barrier
    )
    suite.update(
        detection_eval_output(
            [
                detection_frame(
                    predictions=preds,
                    gt_boxes=gt_boxes,
                    gt_labels=gt_labels,
                    meta=frame_meta(STUB_MAP_PATH),
                )
            ]
        )
    )

    state = suite.state_for(None)
    sample = state.samples[0]
    assert sample.gt_ttc is not None and sample.pred_ttc is not None
    gt_ttc = sample.gt_ttc.numpy()
    assert gt_ttc[0] != inf  # the lead can brake, so it is reachable
    assert gt_ttc[1] != inf  # barrier ahead reachable

    b1 = CriticalFPFN(confidences=(0.5,), match_threshold=2.0).evaluate(state, EvalStage.TEST)
    assert (
        b1.metric_value(MetricKey(name="critical_fp_conf0p5")) == 1.0
    )  # the phantom barrier in path
    assert b1.metric_value(MetricKey(name="critical_fn_conf0p5")) == 0.0  # both GT are matched

    b2 = CollisionWeightedMeanAP(thresholds=(2.0,), decay=0.5).evaluate(state, EvalStage.TEST)
    assert not np.isnan(
        b2.metric_value(MetricKey(name="cw_mAP"))
    )  # the reachable barrier carries the weight


def test_a_padding_frame_takes_no_part_in_the_metrics() -> None:
    """
    Input: two identical frames, the second flagged in padding_mask as a streaming padding slot.
    Expected: the padding frame is gathered like the other (the ranks must hold as many entries)
    but counts nowhere: not in the frames the metrics see, not in the TTC coverage.
    Check: the per-frame state length, the samples of the state and the TTC frame counters.
    """
    suite = Detection3DMetricSuite(
        components=[CriticalFPFN(confidences=(0.5,), match_threshold=2.0)],
        class_names=CLASS_NAMES,
        collision=CollisionTTC(
            CLASS_TABLE,
            vehicle=EGO,
            params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
        ),
    )
    gt_boxes = torch.tensor([collision_box(25.0, 0.0)], dtype=torch.float32)
    preds = prediction(
        gt_boxes.clone(),
        torch.tensor([0.9], dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
    )
    suite.update(
        detection_eval_output(
            [
                detection_frame(
                    predictions=preds,
                    gt_boxes=gt_boxes,
                    gt_labels=torch.tensor([0]),
                    is_padding=is_padding,
                    meta=frame_meta(STUB_MAP_PATH),
                )
                for is_padding in (False, True)
            ]
        )
    )

    assert len(suite.gt_boxes) == 2
    assert len(suite.state_for(None).samples) == 1
    assert int(suite.ttc_frames_seen) == 1
    assert int(suite.ttc_frames_covered) == 1


def test_collision_provider_requires_the_frame_meta() -> None:
    # The provider's frame context is part of the fail-loud requirements, exactly
    # like the region filters' metadata.
    suite = Detection3DMetricSuite(
        components=[CriticalFPFN(confidences=(0.5,))],
        class_names=CLASS_NAMES,
        collision=CollisionTTC(
            CLASS_TABLE,
            vehicle=EGO,
            params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
        ),
    )
    assert suite.requirements().frame_meta is True
    assert suite.requirements().detection3d is True


def test_the_score_floor_skips_only_what_no_metric_reads() -> None:
    # CriticalFPFN counts nothing below its lowest confidence, so the suite may skip
    # propagating those predictions. The counts must not change, and a skipped box
    # must read nan so a metric that does look at it fails loud.
    collision = CollisionTTC(
        CLASS_TABLE,
        vehicle=EGO,
        params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
        max_speed_mps=10.0,
    )
    # The floor is CriticalFPFN's lowest confidence, 0.5: a score on the floor is still read.
    eval_out = detection_eval_output(
        [
            detection_frame(
                predictions=prediction(
                    torch.tensor(
                        [
                            collision_box(10.0, 0.0),
                            collision_box(12.0, 0.0),
                            collision_box(14.0, 0.0),
                            collision_box(16.0, 0.0),
                        ]
                    ),
                    torch.tensor([0.9, 0.5, 0.49, 0.1]),
                    torch.tensor([0, 0, 0, 0]),
                ),
                # The on-floor prediction matches a ground truth so it is read without being a
                # critical FP.
                gt_boxes=torch.tensor([collision_box(10.0, 0.0), collision_box(12.0, 0.0)]),
                gt_labels=torch.tensor([0, 0]),
                meta=frame_meta(STUB_MAP_PATH),
            )
        ]
    )
    suite = Detection3DMetricSuite(
        components=[CriticalFPFN(confidences=(0.5,))], class_names=CLASS_NAMES, collision=collision
    )
    suite.bind_stage(EvalStage.TEST)

    suite.update(eval_out)
    pred_ttc = suite.pred_ttc[0].numpy()

    assert np.isfinite(pred_ttc[0])  # confident, propagated
    assert np.isfinite(pred_ttc[1])  # exactly on the floor, still propagated
    assert np.isnan(pred_ttc[2])  # just below the floor, skipped
    assert np.isnan(pred_ttc[3])  # below the floor, skipped
    assert suite.result(EvalStage.TEST).metric_value(MetricKey(name="critical_fp_conf0p5")) == 0.0


def test_a_metric_reading_a_skipped_prediction_fails_loud() -> None:
    # Guards the floor contract: a confidence below the declared floor would read a
    # box the suite never propagated.
    metric = CriticalFPFN(confidences=(0.5,))
    metric.ttc_score_floor = 0.9
    state = Detection3DState(
        samples=[
            Detection3DSample(
                pred_boxes=torch.tensor([collision_box(10.0, 0.0)]),
                pred_scores=torch.tensor([0.6]),
                pred_labels=torch.tensor([0]),
                gt_boxes=torch.zeros((0, 9)),
                gt_labels=torch.zeros(0, dtype=torch.long),
                ignored_gt_boxes=torch.zeros((0, 9)),
                ignored_gt_labels=torch.zeros(0, dtype=torch.long),
                pred_ttc=torch.tensor([float("nan")]),
                gt_ttc=torch.zeros(0),
                ttc_covered=True,
            )
        ],
        class_names=CLASS_NAMES,
    )

    with pytest.raises(ValueError, match="missing at this confidence"):
        metric.evaluate(state, EvalStage.TEST)


def test_min_num_points_without_counts_raises() -> None:
    suite = Detection3DMetricSuite(
        components=[CriticalFPFN(confidences=(0.5,))],
        class_names=CLASS_NAMES,
        min_num_points=2,
    )
    with pytest.raises(ValueError, match="gt_num_points"):
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=empty_prediction(),
                        gt_boxes=torch.zeros((0, 9)),
                        gt_labels=torch.zeros(0, dtype=torch.long),
                    )
                ]
            )
        )


class TestTimeToCollisionOfASample(unittest.TestCase):
    """Unit tests for the time-to-collision the detection suite hands out with a sample."""

    def setUp(self) -> None:
        """Serve one long straight road to a suite built with a collision provider."""
        self.enterContext(stubbed_lanelet_map_loader())
        serve_fake_map(box(-80.0, -60.0, 500.0, 60.0))
        collision = CollisionTTC(
            CLASS_TABLE,
            vehicle=EGO,
            params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
            max_speed_mps=10.0,
        )
        self.suite = Detection3DMetricSuite(
            components=[CriticalFPFN(confidences=(0.5,), match_threshold=2.0)],
            class_names=CLASS_NAMES,
            collision=collision,
        )

    def test_time_to_collision_does_not_share_memory_with_the_state(self) -> None:
        """
        Input: a suite after one frame with a lead car ahead, predicted and in the ground
        truth, whose whole-scene time-to-collision is overwritten in place on both sides.
        Expected: the sample carries copies of the cached time-to-collision, so the edit does
        not reach the samples built after it.
        Check: a second whole-scene sample still holds the finite values of the first read.
        """
        boxes = torch.tensor([collision_box(25.0, 0.0)], dtype=torch.float32)
        labels = torch.tensor([0], dtype=torch.long)
        self.suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=prediction(boxes, torch.tensor([0.9]), labels),
                        gt_boxes=boxes,
                        gt_labels=labels,
                        meta=frame_meta(STUB_MAP_PATH),
                    )
                ]
            )
        )
        sample = self.suite.state_for(None).samples[0]
        gt_ttc = sample.gt_ttc.tolist()
        pred_ttc = sample.pred_ttc.tolist()
        self.assertNotEqual(gt_ttc, [inf])

        sample.gt_ttc.fill_(-1.0)
        sample.pred_ttc.fill_(-1.0)

        fresh = self.suite.state_for(None).samples[0]
        self.assertEqual(fresh.gt_ttc.tolist(), gt_ttc)
        self.assertEqual(fresh.pred_ttc.tolist(), pred_ttc)


class TestTimeToCollisionOfAStream(unittest.TestCase):
    """A stream puts unscored frames before the scored ones."""

    def test_a_frame_between_key_frames_before_a_key_frame_keeps_the_ttc_aligned(self) -> None:
        """
        Input: a frame between key frames without boxes, then a key frame with one car 25 m
          ahead on the road, in a suite with a collision provider.
        Expected: the unscored frame takes its own empty TTC entries, so the key frame reads
          the TTC of its own car and only it counts in the coverage.
        Check: the TTC entries of the scored sample and the TTC frame counters.
        """
        suite = Detection3DMetricSuite(
            components=[CriticalFPFN(confidences=(0.5,), match_threshold=2.0)],
            class_names=CLASS_NAMES,
            collision=CollisionTTC(
                CLASS_TABLE,
                vehicle=EGO,
                params=ReachabilityParams(horizon_s=4.0, dt_s=0.1),
            ),
        )
        gt_boxes = torch.tensor([collision_box(25.0, 0.0)], dtype=torch.float32)
        no_boxes = gt_boxes[:0]
        suite.update(
            detection_eval_output(
                [
                    detection_frame(
                        predictions=prediction(
                            no_boxes, torch.zeros(0), torch.zeros(0, dtype=torch.long)
                        ),
                        gt_boxes=no_boxes,
                        gt_labels=torch.zeros(0, dtype=torch.long),
                        meta=frame_meta(STUB_MAP_PATH),
                        key_frame=False,
                    ),
                    detection_frame(
                        predictions=prediction(
                            gt_boxes.clone(), torch.tensor([0.9]), torch.tensor([0])
                        ),
                        gt_boxes=gt_boxes,
                        gt_labels=torch.tensor([0]),
                        meta=frame_meta(STUB_MAP_PATH),
                    ),
                ]
            )
        )

        samples = suite.state_for(None).samples
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].gt_ttc.shape, (1,))
        self.assertEqual(samples[0].pred_ttc.shape, (1,))
        self.assertEqual(int(suite.ttc_frames_seen), 1)
        self.assertEqual(int(suite.ttc_frames_covered), 1)
