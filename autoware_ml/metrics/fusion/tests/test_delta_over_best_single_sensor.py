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

"""Unit tests for the delta of a fused model over its best single-sensor model."""

import math
import unittest

from autoware_ml.metrics.fusion.delta_over_best_single_sensor import (
    delta_over_best_single_sensor,
)
from autoware_ml.metrics.fusion.run_scores import (
    NotCompared,
    comparison_gap,
    match_names,
    select_names,
)
from autoware_ml.metrics.report import MetricReport

# Three slices of one metric plus a calibration error, where lower is better.
FUSED = {
    "test/det3d/mAP": 0.70,
    "test/det3d/mAP_0m_50m": 0.83,
    "test/det3d/mAP_50m_90m": 0.60,
    "test/det3d/ece": 0.05,
}
LIDAR = {
    "test/det3d/mAP": 0.66,
    "test/det3d/mAP_0m_50m": 0.82,
    "test/det3d/mAP_50m_90m": 0.50,
    "test/det3d/ece": 0.04,
}
CAMERA = {
    "test/det3d/mAP": 0.40,
    "test/det3d/mAP_0m_50m": 0.84,
    "test/det3d/mAP_50m_90m": 0.20,
    "test/det3d/ece": 0.09,
}


class TestRunScores(unittest.TestCase):
    """Unit tests for the helpers that read the scores of a run."""

    def test_select_names_keeps_the_order_of_the_runs(self) -> None:
        """Test that the selection keeps the matching names in the order the runs report them.

        Input: the four fused scores, a second run that also reports ``test/det3d/nds``, and
        two patterns, the second listed first in the runs.
        Expected: the names one of the patterns matches, in the order the runs first report
        them, a name of the second run only included, and the whole-name match leaves
        ``mAP_0m_50m`` out of the pattern ``test/det3d/mAP``.
        Check: the returned tuple.
        """
        runs = {"fused": FUSED, "lidar": {**LIDAR, "test/det3d/nds": 0.6}}

        selected = select_names(runs, ["test/det3d/[en]*", "test/det3d/mAP"])

        self.assertEqual(selected, ("test/det3d/mAP", "test/det3d/ece", "test/det3d/nds"))

    def test_select_names_star_also_matches_a_slash(self) -> None:
        """Test that ``*`` matches across a ``/``, unlike in a shell.

        Input: a run with ``test/det3d/mAP`` and ``test/det3d/region_road/mAP``, and the
        pattern ``test/*/mAP``.
        Expected: both names.
        Check: the returned tuple.
        """
        runs = {"fused": {"test/det3d/mAP": 0.7, "test/det3d/region_road/mAP": 0.6}}

        self.assertEqual(
            select_names(runs, ["test/*/mAP"]),
            ("test/det3d/mAP", "test/det3d/region_road/mAP"),
        )

    def test_a_pattern_that_matches_nothing_raises(self) -> None:
        """Test that a pattern without a match, or no pattern at all, fails.

        Input: the pattern ``test/det3d/map*`` in another letter case than ``mAP``, an empty
        list of patterns, and a ``lower_is_better`` pattern no name matches.
        Expected: a ValueError naming the argument and the pattern, and one asking for a
        pattern.
        Check: the exception and its message.
        """
        runs = {"fused": FUSED}
        with self.assertRaisesRegex(ValueError, "names pattern 'test/det3d/map\\*' matches no"):
            select_names(runs, ["test/det3d/map*"])
        with self.assertRaisesRegex(ValueError, "at least one metric name pattern"):
            select_names(runs, [])
        with self.assertRaisesRegex(ValueError, "lower_is_better pattern 'ECE' matches no"):
            match_names(tuple(FUSED), ["ECE"], "lower_is_better")

    def test_comparison_gap_names_the_first_run_without_a_value(self) -> None:
        """Test that the gap names a run that lacks the metric, or holds a NaN or an infinity.

        Input: a complete run next to a run without the metric, one with a NaN and one with
        an infinity.
        Expected: no gap between two complete runs, "not reported by" for the missing metric
        and "not finite in" for the NaN and the infinity, each with the name of the run. A
        missing metric is reported before a non-finite one of an earlier run.
        Check: the returned reason of each case.
        """
        complete = {"mAP": 0.5}
        self.assertIsNone(comparison_gap("mAP", {"a": complete, "b": complete}))
        self.assertEqual(comparison_gap("mAP", {"a": complete, "b": {}}), "not reported by b")
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                self.assertEqual(
                    comparison_gap("mAP", {"a": complete, "b": {"mAP": value}}),
                    "not finite in b",
                )
        self.assertEqual(
            comparison_gap("mAP", {"a": {"mAP": math.nan}, "b": {}}), "not reported by b"
        )


class TestDeltaOverBestSingleSensor(unittest.TestCase):
    """Unit tests for delta_over_best_single_sensor."""

    def test_best_single_sensor_is_chosen_per_slice(self) -> None:
        """Test that every slice is held against the single-sensor model that is best there.

        Input: a fused run, a LiDAR run that leads overall and beyond 50 m, and a camera
        run that leads within 50 m.
        Expected: deltas 0.70 - 0.66, 0.83 - 0.84 and 0.60 - 0.50, against LiDAR, camera
        and LiDAR. The fused model is better in the first and the third slice only.
        Check: the model, the value and the delta of each slice, and ``fused_is_better``.
        """
        result = delta_over_best_single_sensor(
            FUSED, {"lidar": LIDAR, "camera": CAMERA}, names=["test/det3d/mAP*"], lower_is_better=[]
        )

        self.assertEqual(
            [slice_delta.name for slice_delta in result.slices],
            ["test/det3d/mAP", "test/det3d/mAP_0m_50m", "test/det3d/mAP_50m_90m"],
        )
        self.assertEqual(
            [slice_delta.best_single_sensor_model for slice_delta in result.slices],
            ["lidar", "camera", "lidar"],
        )
        for slice_delta, best, delta in zip(
            result.slices, (0.66, 0.84, 0.50), (0.04, -0.01, 0.10), strict=True
        ):
            self.assertEqual(slice_delta.best_single_sensor, best)
            self.assertAlmostEqual(slice_delta.delta, delta, places=12)
        self.assertEqual(
            [slice_delta.fused_is_better for slice_delta in result.slices], [True, False, True]
        )
        self.assertEqual(result.not_compared, ())

    def test_lower_is_better_metric_takes_the_lowest_single_sensor(self) -> None:
        """Test that a lower-is-better metric is held against the lowest single-sensor value.

        Input: calibration errors 0.05 (fused), 0.04 (LiDAR) and 0.09 (camera), once
        declared lower is better next to the overall mAP, which is higher is better, and once
        not declared.
        Expected: declared, the best single sensor of the error is LiDAR at 0.04, the delta
        +0.01 and the fused model is not better, while the mAP keeps the highest model,
        LiDAR at 0.66 rather than the camera at 0.40. Undeclared, the error counts as higher
        is better: the best is the camera at 0.09, the delta -0.04, again not better.
        Check: the model of the mAP, and the model, the delta and ``fused_is_better`` of the
        error in both calls.
        """
        declared_slices = delta_over_best_single_sensor(
            FUSED,
            {"lidar": LIDAR, "camera": CAMERA},
            names=["test/det3d/mAP", "*/ece"],
            lower_is_better=["*/ece"],
        ).slices
        declared = declared_slices[1]
        undeclared = delta_over_best_single_sensor(
            FUSED, {"lidar": LIDAR, "camera": CAMERA}, names=["*/ece"], lower_is_better=[]
        ).slices[0]

        self.assertEqual(declared_slices[0].best_single_sensor_model, "lidar")
        self.assertEqual(declared.best_single_sensor_model, "lidar")
        self.assertAlmostEqual(declared.delta, 0.01, places=12)
        self.assertFalse(declared.fused_is_better)
        self.assertEqual(undeclared.best_single_sensor_model, "camera")
        self.assertAlmostEqual(undeclared.delta, -0.04, places=12)
        self.assertFalse(undeclared.fused_is_better)

    def test_lower_is_better_metric_improves_with_a_negative_delta(self) -> None:
        """Test that a negative delta of a lower-is-better metric counts as an improvement.

        Input: a calibration error of 0.03 for the fused model against 0.04 and 0.09.
        Expected: delta -0.01 against LiDAR, and the fused model is better.
        Check: the delta and ``fused_is_better``.
        """
        slice_delta = delta_over_best_single_sensor(
            {"ece": 0.03},
            {"lidar": {"ece": 0.04}, "camera": {"ece": 0.09}},
            names=["ece"],
            lower_is_better=["ece"],
        ).slices[0]

        self.assertAlmostEqual(slice_delta.delta, -0.01, places=12)
        self.assertTrue(slice_delta.fused_is_better)

    def test_selection_and_direction_have_no_default(self) -> None:
        """Test that a call has to name the metrics and the lower-is-better ones.

        Input: a call without ``names`` and one without ``lower_is_better``.
        Expected: a TypeError for each, since an error metric would otherwise count as higher
        is better without anyone choosing it.
        Check: the exception and the argument it names.
        """
        runs = {"lidar": LIDAR}
        with self.assertRaisesRegex(TypeError, "'names'"):
            delta_over_best_single_sensor(FUSED, runs, lower_is_better=[])
        with self.assertRaisesRegex(TypeError, "'lower_is_better'"):
            delta_over_best_single_sensor(FUSED, runs, names=["*"])

    def test_misspelled_lower_is_better_pattern_raises(self) -> None:
        """Test that a ``lower_is_better`` pattern that matches no selected metric fails.

        Input: the calibration error selected, declared with the pattern ``test/det3d/ECE``
        in upper case.
        Expected: a ValueError, rather than the error counting as higher is better.
        Check: the exception and its message.
        """
        with self.assertRaisesRegex(ValueError, "lower_is_better pattern 'test/det3d/ECE'"):
            delta_over_best_single_sensor(
                FUSED,
                {"lidar": LIDAR},
                names=["test/det3d/ece"],
                lower_is_better=["test/det3d/ECE"],
            )

    def test_first_model_wins_a_tie(self) -> None:
        """Test that the first single-sensor model given is reported on equal values.

        Input: two single-sensor models with the same score, in both orders, for a
        higher-is-better and a lower-is-better metric.
        Expected: the model listed first is the best one each time, and an equal fused
        score is not better.
        Check: ``best_single_sensor_model`` and ``fused_is_better``.
        """
        for lower_is_better in ((), ("score",)):
            for first, second in (("lidar", "camera"), ("camera", "lidar")):
                with self.subTest(lower_is_better=lower_is_better, first=first):
                    slice_delta = delta_over_best_single_sensor(
                        {"score": 0.5},
                        {first: {"score": 0.5}, second: {"score": 0.5}},
                        names=["score"],
                        lower_is_better=lower_is_better,
                    ).slices[0]
                    self.assertEqual(slice_delta.best_single_sensor_model, first)
                    self.assertFalse(slice_delta.fused_is_better)

    def test_metric_without_a_value_in_every_run_is_left_out(self) -> None:
        """Test that a metric a run lacks, or holds as NaN, is left out with its reason.

        Input: a fused run with four metrics. The LiDAR run lacks one, the camera run holds
        a NaN for another and the fused run itself holds a NaN for a third. Both
        single-sensor runs report a fifth metric the fused run lacks.
        Expected: only the complete metric is compared. The four others are listed with
        the run that has no usable value, in the order the runs first report them.
        Check: the compared names and the ``not_compared`` entries.
        """
        fused = {"complete": 0.7, "no_lidar": 0.6, "nan_camera": 0.5, "nan_fused": math.nan}
        lidar = {"complete": 0.6, "nan_camera": 0.4, "nan_fused": 0.3, "no_fused": 0.2}
        camera = {
            "complete": 0.5,
            "no_lidar": 0.4,
            "nan_camera": math.nan,
            "nan_fused": 0.2,
            "no_fused": 0.1,
        }

        result = delta_over_best_single_sensor(
            fused, {"lidar": lidar, "camera": camera}, names=["*"], lower_is_better=[]
        )

        self.assertEqual([slice_delta.name for slice_delta in result.slices], ["complete"])
        self.assertEqual(
            result.not_compared,
            (
                NotCompared(name="no_lidar", reason="not reported by lidar"),
                NotCompared(name="nan_camera", reason="not finite in camera"),
                NotCompared(name="nan_fused", reason="not finite in the fused model"),
                NotCompared(name="no_fused", reason="not reported by the fused model"),
            ),
        )

    def test_noise_floor_marks_small_deltas(self) -> None:
        """Test that only a delta larger than the noise floor counts as above it.

        Input: deltas of about +0.04, -0.01 and +0.10 with a noise floor of 0.05, the same
        deltas without one, and a delta of exactly 0.25 with a floor of 0.25.
        Expected: with the floor only the +0.10 delta is above it, and a delta equal to the
        floor is not. Without a floor every non-zero delta is above it.
        Check: ``above_noise_floor`` of each slice and the recorded floor.
        """
        runs = {"lidar": LIDAR, "camera": CAMERA}
        selection = {"names": ["test/det3d/mAP*"], "lower_is_better": []}
        with_floor = delta_over_best_single_sensor(FUSED, runs, **selection, noise_floor=0.05)
        without_floor = delta_over_best_single_sensor(FUSED, runs, **selection)
        exact = delta_over_best_single_sensor(
            {"m": 0.75}, {"lidar": {"m": 0.5}}, names=["m"], lower_is_better=[], noise_floor=0.25
        )

        self.assertEqual(
            [slice_delta.above_noise_floor for slice_delta in with_floor.slices],
            [False, False, True],
        )
        self.assertEqual(with_floor.noise_floor, 0.05)
        self.assertTrue(all(slice_delta.above_noise_floor for slice_delta in without_floor.slices))
        # 0.75 - 0.5 is exactly 0.25 in binary floating point: equal to the floor, not above.
        self.assertEqual(exact.slices[0].delta, 0.25)
        self.assertFalse(exact.slices[0].above_noise_floor)

    def test_invalid_arguments_raise(self) -> None:
        """Test that a call without a usable single-sensor model or noise floor fails.

        Input: an empty mapping of single-sensor models, a single-sensor model named like the
        fused run, and noise floors of -0.1, NaN and infinity.
        Expected: a ValueError for each.
        Check: the exception and its message.
        """
        selection = {"names": ["*"], "lower_is_better": []}
        with self.assertRaisesRegex(ValueError, "needs a single-sensor model"):
            delta_over_best_single_sensor(FUSED, {}, **selection)
        with self.assertRaisesRegex(ValueError, "must not be named 'the fused model'"):
            delta_over_best_single_sensor(FUSED, {"the fused model": LIDAR}, **selection)
        for noise_floor in (-0.1, math.nan, math.inf):
            with (
                self.subTest(noise_floor=noise_floor),
                self.assertRaisesRegex(ValueError, "noise_floor must be finite and not negative"),
            ):
                delta_over_best_single_sensor(
                    FUSED, {"lidar": LIDAR}, **selection, noise_floor=noise_floor
                )

    def test_scores_of_a_metric_report_are_accepted(self) -> None:
        """Test that the log dictionaries of two metric reports are compared as they are.

        Input: two ``MetricReport`` objects with ``mAP`` under the prefix ``det3d``,
        rendered with ``to_log_dict("test")``.
        Expected: one compared metric named ``test/det3d/mAP`` with the delta 0.25.
        Check: the name and the delta.
        """
        fused_report, lidar_report = MetricReport(), MetricReport()
        fused_report.record("mAP", 0.75)
        lidar_report.record("mAP", 0.5)
        merged_fused, merged_lidar = MetricReport(), MetricReport()
        merged_fused.merge(fused_report, prefix="det3d")
        merged_lidar.merge(lidar_report, prefix="det3d")

        result = delta_over_best_single_sensor(
            merged_fused.to_log_dict("test"),
            {"lidar": merged_lidar.to_log_dict("test")},
            names=["*"],
            lower_is_better=[],
        )

        self.assertEqual(result.slices[0].name, "test/det3d/mAP")
        self.assertEqual(result.slices[0].delta, 0.25)

    def test_markdown_lists_every_compared_metric_the_floor_and_the_left_out(self) -> None:
        """Test that the Markdown holds the whole table, the noise floor and the metrics left out.

        Input: fused 0.75 and 0.1 against LiDAR 0.5 and 0.5 and camera 0.25 and 0.25, with a
        noise floor of 0.3, and a third metric the camera run does not report.
        Expected: the header, the alignment row and one row per compared metric with the
        values to four decimals, the signed delta and the two flags, which differ between the
        rows; then the noise floor and the left-out metric with its reason.
        Check: the rendered lines.
        """
        result = delta_over_best_single_sensor(
            {"mAP": 0.75, "NDS": 0.1, "ATE": 0.3},
            {"lidar": {"mAP": 0.5, "NDS": 0.5, "ATE": 0.4}, "camera": {"mAP": 0.25, "NDS": 0.25}},
            names=["*"],
            lower_is_better=["ATE"],
            noise_floor=0.3,
        )

        self.assertEqual(
            result.to_markdown().splitlines(),
            [
                "| Metric | Fused | Best single sensor | Best single-sensor model | Delta "
                "| Fused is better | Above noise floor |",
                "| --- | ---: | ---: | --- | ---: | --- | --- |",
                "| mAP | 0.7500 | 0.5000 | lidar | +0.2500 | yes | no |",
                "| NDS | 0.1000 | 0.5000 | lidar | -0.4000 | no | yes |",
                "",
                "Noise floor: 0.3000",
                "",
                "Not compared:",
                "",
                "- ATE: not reported by camera",
            ],
        )

    def test_markdown_without_left_out_metrics_ends_at_the_floor(self) -> None:
        """Test that the Markdown has no list of left-out metrics when every metric compared.

        Input: one metric every run reports, with no noise floor.
        Expected: the table, then the noise floor as the last line.
        Check: the last two rendered lines.
        """
        result = delta_over_best_single_sensor(
            {"mAP": 0.75}, {"lidar": {"mAP": 0.5}}, names=["*"], lower_is_better=[]
        )

        self.assertEqual(result.to_markdown().splitlines()[-2:], ["", "Noise floor: 0.0000"])

if __name__ == "__main__":
    unittest.main()
