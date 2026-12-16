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

"""Unit tests for the gain-versus-degradation curve."""

import math
import unittest

from autoware_ml.metrics.fusion.gain_degradation_curve import gain_degradation_curve
from autoware_ml.metrics.fusion.run_scores import NotCompared

# Three levels of LiDAR point dropout. Every value is a multiple of 1/8, exact in binary
# floating point, so the gains can be compared with assertEqual.
FUSED = {
    "dropout 0.0": {"mAP": 0.75, "mAP_car": 0.875},
    "dropout 0.5": {"mAP": 0.625, "mAP_car": 0.75},
    "dropout 0.9": {"mAP": 0.5, "mAP_car": 0.625},
}
LIDAR = {
    "dropout 0.0": {"mAP": 0.625, "mAP_car": 0.875},
    "dropout 0.5": {"mAP": 0.375, "mAP_car": 0.625},
    "dropout 0.9": {"mAP": 0.125, "mAP_car": 0.25},
}


class TestGainDegradationCurve(unittest.TestCase):
    """Unit tests for gain_degradation_curve."""

    def test_gain_is_fused_minus_single_sensor_at_every_level(self) -> None:
        """Test that every point of a curve holds both values and their difference.

        Input: a fused and a LiDAR-only model at three dropout levels, two metrics each.
        Expected: for ``mAP`` the gains 0.125, 0.25 and 0.375, for ``mAP_car`` 0.0, 0.125
        and 0.375, with the levels in the given order and the values of both models kept.
        Check: the levels, the metric names, and the fused value, the single-sensor value
        and the gain of every point.
        """
        result = gain_degradation_curve(FUSED, LIDAR, names=["*"])

        self.assertEqual(result.levels, ("dropout 0.0", "dropout 0.5", "dropout 0.9"))
        self.assertEqual([curve.name for curve in result.curves], ["mAP", "mAP_car"])
        expected_gains = {"mAP": [0.125, 0.25, 0.375], "mAP_car": [0.0, 0.125, 0.375]}
        for curve in result.curves:
            self.assertEqual([point.level for point in curve.points], list(result.levels))
            self.assertEqual([point.gain for point in curve.points], expected_gains[curve.name])
            for point in curve.points:
                self.assertEqual(point.fused, FUSED[point.level][curve.name])
                self.assertEqual(point.single_sensor, LIDAR[point.level][curve.name])
        self.assertEqual(result.not_compared, ())

    def test_gain_change_is_last_level_minus_first_level(self) -> None:
        """Test that the change of a curve is its last gain minus its first gain.

        Input: the three-level curves, whose ``mAP`` gains run from 0.125 to 0.375 and
        whose ``mAP_car`` gains run from 0.0 to 0.375.
        Expected: changes of 0.25 and 0.375.
        Check: ``gain_change`` of both curves.
        """
        result = gain_degradation_curve(FUSED, LIDAR, names=["*"])

        self.assertEqual([curve.gain_change for curve in result.curves], [0.25, 0.375])

    def test_falling_gain_and_levels_out_of_alphabetical_order(self) -> None:
        """Test that a negative gain keeps its sign and the levels keep the order given.

        Input: an error metric ``ece`` that the fused model keeps lower than the LiDAR-only
        model, at levels ``clean``, ``50 % dropped`` and ``90 % dropped`` (given in an order
        that sorting would change): fused 0.125, 0.25, 0.375, LiDAR only 0.25, 0.375, 0.75.
        Expected: gains -0.125, -0.125 and -0.375, a change of -0.25, the levels in the given
        order, and negative cells in the Markdown table.
        Check: ``levels``, the gains, ``gain_change`` and the rendered row.
        """
        fused = {
            "clean": {"ece": 0.125},
            "50 % dropped": {"ece": 0.25},
            "90 % dropped": {"ece": 0.375},
        }
        lidar = {
            "clean": {"ece": 0.25},
            "50 % dropped": {"ece": 0.375},
            "90 % dropped": {"ece": 0.75},
        }

        result = gain_degradation_curve(fused, lidar, names=["ece"])

        self.assertEqual(result.levels, ("clean", "50 % dropped", "90 % dropped"))
        (curve,) = result.curves
        self.assertEqual([point.gain for point in curve.points], [-0.125, -0.125, -0.375])
        self.assertEqual(curve.gain_change, -0.25)
        self.assertEqual(
            result.to_markdown().splitlines()[2], "| ece | -0.1250 | -0.1250 | -0.3750 | -0.2500 |"
        )

    def test_names_select_the_compared_metrics(self) -> None:
        """Test that only the metrics a pattern matches get a curve.

        Input: the three-level runs and the pattern ``mAP_*``.
        Expected: one curve, for ``mAP_car``.
        Check: the names of the curves.
        """
        result = gain_degradation_curve(FUSED, LIDAR, names=["mAP_*"])

        self.assertEqual([curve.name for curve in result.curves], ["mAP_car"])

    def test_metric_without_a_value_at_every_level_is_left_out(self) -> None:
        """Test that a metric missing or NaN at one level of one model gets no curve.

        Input: two levels. The single-sensor model lacks ``missing`` at the second level
        and the fused model holds a NaN for ``nan`` at the second level.
        Expected: a curve for ``complete`` only, and the two others listed with the model
        and the level that has no usable value.
        Check: the curve names and the ``not_compared`` entries.
        """
        fused = {
            "clean": {"complete": 0.5, "missing": 0.5, "nan": 0.5},
            "degraded": {"complete": 0.25, "missing": 0.25, "nan": math.nan},
        }
        single_sensor = {
            "clean": {"complete": 0.5, "missing": 0.5, "nan": 0.5},
            "degraded": {"complete": 0.125, "nan": 0.125},
        }

        result = gain_degradation_curve(fused, single_sensor, names=["*"])

        self.assertEqual([curve.name for curve in result.curves], ["complete"])
        self.assertEqual(
            result.not_compared,
            (
                NotCompared(
                    name="missing", reason="not reported by the single-sensor model at degraded"
                ),
                NotCompared(name="nan", reason="not finite in the fused model at degraded"),
            ),
        )

    def test_curves_and_left_out_metrics_keep_the_report_order(self) -> None:
        """Test that curves and left-out metrics follow the order the runs report the names.

        Input: two levels where every run reports ``mAP_car`` before ``mAP`` and
        ``z_missing`` before ``a_nan``, the two last ones without a usable value at the
        degraded level.
        Expected: the curves ``mAP_car`` then ``mAP``, and the left-out ``z_missing`` then
        ``a_nan``, not the alphabetical order.
        Check: the curve names and the names of the ``not_compared`` entries.
        """
        fused = {
            "clean": {"mAP_car": 0.5, "mAP": 0.5, "z_missing": 0.5, "a_nan": 0.5},
            "degraded": {"mAP_car": 0.25, "mAP": 0.25, "a_nan": math.nan},
        }
        single_sensor = {
            "clean": {"mAP_car": 0.5, "mAP": 0.5, "z_missing": 0.5, "a_nan": 0.5},
            "degraded": {"mAP_car": 0.125, "mAP": 0.125, "z_missing": 0.125, "a_nan": 0.125},
        }

        result = gain_degradation_curve(fused, single_sensor, names=["*"])

        self.assertEqual([curve.name for curve in result.curves], ["mAP_car", "mAP"])
        self.assertEqual([item.name for item in result.not_compared], ["z_missing", "a_nan"])

    def test_metric_only_a_degraded_run_reports_is_listed(self) -> None:
        """Test that a metric the fused model lacks at the clean level is still selected.

        Input: two levels. Only the single-sensor model at the degraded level reports
        ``late``.
        Expected: a curve for ``complete``, and ``late`` listed with the first run that
        lacks it, the fused model at the clean level.
        Check: the curve names and the ``not_compared`` entries.
        """
        fused = {"clean": {"complete": 0.5}, "degraded": {"complete": 0.25}}
        single_sensor = {
            "clean": {"complete": 0.5},
            "degraded": {"complete": 0.125, "late": 0.125},
        }

        result = gain_degradation_curve(fused, single_sensor, names=["*"])

        self.assertEqual([curve.name for curve in result.curves], ["complete"])
        self.assertEqual(
            result.not_compared,
            (NotCompared(name="late", reason="not reported by the fused model at clean"),),
        )

    def test_pattern_matching_no_metric_raises(self) -> None:
        """Test that a names pattern that matches no reported metric is refused.

        Input: the three-level runs and the misspelled pattern ``mPA*``.
        Expected: a ValueError naming the pattern.
        Check: the exception and its message.
        """
        with self.assertRaisesRegex(ValueError, "mPA"):
            gain_degradation_curve(FUSED, LIDAR, names=["mPA*"])

    def test_mismatched_levels_raise(self) -> None:
        """Test that the two models have to list the same levels in the same order.

        Input: a single-sensor model with a level the fused model lacks, and one with the
        same levels in another order.
        Expected: a ValueError for each.
        Check: the exception and its message.
        """
        other_level = {**LIDAR, "dropout 0.99": {"mAP": 0.0, "mAP_car": 0.0}}
        other_order = dict(reversed(list(LIDAR.items())))
        for single_sensor in (other_level, other_order):
            with self.subTest(levels=list(single_sensor)):
                with self.assertRaisesRegex(ValueError, "same degradation levels"):
                    gain_degradation_curve(FUSED, single_sensor, names=["*"])

    def test_fewer_than_two_levels_raise(self) -> None:
        """Test that a curve needs the clean level and one degraded level.

        Input: no level, and the clean level alone.
        Expected: a ValueError for each.
        Check: the exception and its message.
        """
        one_level = {"dropout 0.0": FUSED["dropout 0.0"]}
        for levels in ({}, one_level):
            with self.subTest(levels=list(levels)):
                with self.assertRaisesRegex(ValueError, "at least one degraded level"):
                    gain_degradation_curve(levels, levels, names=["*"])

    def test_markdown_table_has_one_column_per_level(self) -> None:
        """Test that the Markdown table holds the gain at every level and the change.

        Input: the three-level curves.
        Expected: a header naming the three levels and the change, an alignment row, and
        one row per metric with signed gains to four decimals.
        Check: the rendered lines.
        """
        lines = gain_degradation_curve(FUSED, LIDAR, names=["*"]).to_markdown().splitlines()

        self.assertEqual(
            lines[0],
            "| Metric | Gain at dropout 0.0 | Gain at dropout 0.5 | Gain at dropout 0.9 | Change |",
        )
        self.assertEqual(lines[1], "| --- | ---: | ---: | ---: | ---: |")
        self.assertEqual(lines[2], "| mAP | +0.1250 | +0.2500 | +0.3750 | +0.2500 |")
        self.assertEqual(lines[3], "| mAP_car | +0.0000 | +0.1250 | +0.3750 | +0.3750 |")
        self.assertEqual(len(lines), 4)

    def test_markdown_lists_the_metrics_left_out(self) -> None:
        """Test that the Markdown table is followed by the metrics left out and their reasons.

        Input: the three-level curves with ``mAP_car`` missing from the LiDAR-only run at
        ``dropout 0.9``.
        Expected: the ``mAP`` row, then an empty line, ``Not compared:``, an empty line and
        ``mAP_car`` with the model and the level that lack it.
        Check: the last five rendered lines.
        """
        lidar = {**LIDAR, "dropout 0.9": {"mAP": 0.125}}

        lines = gain_degradation_curve(FUSED, lidar, names=["*"]).to_markdown().splitlines()

        self.assertEqual(
            lines[-5:],
            [
                "| mAP | +0.1250 | +0.2500 | +0.3750 | +0.2500 |",
                "",
                "Not compared:",
                "",
                "- mAP_car: not reported by the single-sensor model at dropout 0.9",
            ],
        )


if __name__ == "__main__":
    unittest.main()
