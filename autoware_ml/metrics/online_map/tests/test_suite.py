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

"""Tests for the chamfer distance average precision of the map suite."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from jaxtyping import Float64

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.online_map.eval_output import OnlineMapEvalFrame, OnlineMapEvalOutput
from autoware_ml.metrics.online_map.suite import (
    OnlineMapMetricSuite,
    MapVectorAP,
    chamfer_distances,
)

LINE = np.stack([np.linspace(0.0, 10.0, 5), np.zeros(5)], axis=-1)


def shifted(offset: float) -> Float64[np.ndarray, "5 2"]:
    """The reference line moved sideways."""
    return LINE + np.array([0.0, offset])


def frame(
    preds: list[tuple[Float64[np.ndarray, "5 2"], float, int]],
    gts: list[tuple[Float64[np.ndarray, "5 2"], int]],
    scored: bool = True,
) -> dict:
    """One frame of predictions (points, score, label) and ground truth (points, label)."""
    return {
        "pred_points": torch.tensor(np.stack([p for p, _, _ in preds]), dtype=torch.float32),
        "pred_scores": torch.tensor([s for _, s, _ in preds]),
        "pred_labels": torch.tensor([label for _, _, label in preds]),
        "gt_points": torch.tensor(np.stack([g for g, _ in gts]), dtype=torch.float32),
        "gt_labels": torch.tensor([label for _, label in gts]),
        "scored": scored,
    }


def accumulate(frames: list[dict]) -> OnlineMapMetricSuite:
    """A suite with the AP component that kept the frames."""
    suite = OnlineMapMetricSuite(
        components=[MapVectorAP()], class_names=("divider", "boundary", "ped_crossing")
    )
    suite.update(
        EvalOutput(
            online_map=OnlineMapEvalOutput(
                frames=[OnlineMapEvalFrame(**fields) for fields in frames]
            )
        )
    )
    return suite


def evaluate(frames: list[dict]) -> dict[str, float]:
    """Run the AP component over the frames."""
    suite = accumulate(frames)
    state = suite.state_for(None, suite.components[0].filter)
    report = suite.components[0].evaluate(state, EvalStage.VAL)
    return {str(key): report.metric_value(key) for key in report.metric_names()}


class TestOnlineMapMetrics(unittest.TestCase):
    """The chamfer distance average precision of the map suite."""

    def test_the_chamfer_distance_of_a_parallel_line_is_its_offset(self) -> None:
        """
        Input: the reference line against itself and against a copy 1 m to the side.
        Expected: distances 0 and 1.
        """
        distances = chamfer_distances(np.stack([LINE, shifted(1.0)]), LINE[None])

        np.testing.assert_allclose(distances[:, 0], [0.0, 1.0], atol=1e-6)

    def test_precision_counts_the_misses_ranked_above_a_hit(self) -> None:
        """
        Input: one divider, predicted exactly at score 0.8 below a far prediction at 0.9, and in
          a separate evaluation a 0.75 m offset prediction alone.
        Expected: AP 0.5 at every threshold for the first evaluation. In the second the offset
          prediction misses at 0.5 m and hits at 1.0 and 1.5 m.
        """
        first = evaluate([frame([(shifted(20.0), 0.9, 0), (LINE, 0.8, 0)], [(LINE, 0)])])
        second = evaluate([frame([(shifted(0.75), 0.9, 0)], [(LINE, 0)])])

        self.assertAlmostEqual(first["AP_divider_0p5m"], 0.5)
        self.assertAlmostEqual(first["AP_divider_1p5m"], 0.5)
        np.testing.assert_allclose(
            [second[f"AP_divider_{t}"] for t in ("0p5m", "1m", "1p5m")], [0.0, 1.0, 1.0]
        )
        self.assertAlmostEqual(second["AP_divider"], 2.0 / 3.0)

    def test_classes_without_ground_truth_stay_out_of_the_mean(self) -> None:
        """
        Input: an exact divider and a boundary predicted on the divider of the same frame.
        Expected: divider AP 1, no boundary key, mAP equal to the divider AP.
        """
        report = evaluate([frame([(LINE, 0.9, 0), (LINE, 0.8, 1)], [(LINE, 0)])])

        self.assertAlmostEqual(report["AP_divider"], 1.0)
        self.assertNotIn("AP_boundary", report)
        self.assertAlmostEqual(report["mAP"], 1.0)

    def test_a_frame_without_the_scored_flag_is_refused(self) -> None:
        """
        Input: a frame built without saying whether the metrics score it.
        Expected: a validation error, so a padding frame cannot be scored by default.
        """
        fields = frame([(LINE, 0.9, 0)], [(LINE, 0)])
        del fields["scored"]

        with self.assertRaisesRegex(ValueError, "scored"):
            OnlineMapEvalFrame(**fields)

    def test_a_prediction_takes_the_closest_free_ground_truth(self) -> None:
        """
        Input: dividers at 0 and 1 m to the side, an exact prediction of the first at 0.9 and a
          prediction 0.4 m to the side at 0.8.
        Expected: the second prediction matches the free divider 0.6 m away, a miss at 0.5 m and
          a hit at 1.0 m, so AP 0.5 and 1.
        """
        report = evaluate(
            [frame([(LINE, 0.9, 0), (shifted(0.4), 0.8, 0)], [(LINE, 0), (shifted(1.0), 0)])]
        )

        self.assertAlmostEqual(report["AP_divider_0p5m"], 0.5)
        self.assertAlmostEqual(report["AP_divider_1m"], 1.0)

    def test_unscored_frames_are_kept_empty_and_left_out(self) -> None:
        """
        Input: a scored frame with an exact divider and an unscored frame with a far prediction
          of its divider at a higher score.
        Expected: both frames keep an entry, the unscored one empty, and the divider AP is 1.
        """
        frames = [
            frame([(LINE, 0.8, 0)], [(LINE, 0)]),
            frame([(shifted(20.0), 0.9, 0)], [(LINE, 0)], scored=False),
        ]
        suite = accumulate(frames)
        report = evaluate(frames)

        self.assertEqual([labels.numel() for labels in suite.gt_labels], [1, 0])
        self.assertEqual(len(suite.state_for(None, suite.components[0].filter).frames), 1)
        self.assertAlmostEqual(report["AP_divider"], 1.0)

    def test_an_eval_output_without_online_map_frames_is_refused(self) -> None:
        """
        Input: an eval output without online map frames.
        Expected: the requirements name the missing frames and the update raises.
        """
        suite = accumulate([])

        self.assertEqual(
            list(suite.requirements().check_requirements(EvalOutput())), ["online map frames"]
        )
        with self.assertRaisesRegex(ValueError, "needs the online map frames"):
            suite.update(EvalOutput())

    def test_a_label_column_of_another_polyline_count_is_refused(self) -> None:
        """
        Input: one predicted polyline with two labels.
        Expected: a validation error naming the column.
        """
        fields = frame([(LINE, 0.9, 0)], [(LINE, 0)])
        fields["pred_labels"] = torch.tensor([0, 1])

        with self.assertRaisesRegex(ValueError, "pred_labels describes 2 polylines"):
            OnlineMapEvalFrame(**fields)
