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

"""Unit tests for the missing-modality table."""

import math
import unittest

from autoware_ml.metrics.fusion.missing_modality_table import missing_modality_table
from autoware_ml.metrics.fusion.run_scores import NotCompared

# Every value is a multiple of 1/8, exact in binary floating point, so drops and the shares
# 0.375 / 0.5 and 0.125 / 0.5 can be compared with assertEqual.
BOTH = {"mAP": 0.5, "mAP_car": 0.75}
LIDAR_ONLY = {"mAP": 0.375, "mAP_car": 0.5}
CAMERA_ONLY = {"mAP": 0.125, "mAP_car": 0.25}


class TestMissingModalityTable(unittest.TestCase):
    """Unit tests for missing_modality_table."""

    def test_states_are_held_against_the_score_with_both_sensors(self) -> None:
        """Test that each missing-sensor state reports its score, its drop and the share kept.

        Input: ``mAP`` of 0.5 with both sensors, 0.375 with the LiDAR alone and 0.125 with
        the cameras alone.
        Expected: LiDAR only has a drop of -0.125 and keeps 75 %, cameras only has a drop of
        -0.375 and keeps 25 %.
        Check: the state name, the score, the drop and the retained share of both states.
        """
        row = missing_modality_table(
            BOTH, LIDAR_ONLY, CAMERA_ONLY, trained_with_modality_dropout=False, names=["*"]
        ).rows[0]

        self.assertEqual(row.name, "mAP")
        self.assertEqual(row.both, 0.5)
        self.assertEqual(
            (row.lidar_only.state, row.lidar_only.score, row.lidar_only.drop),
            ("LiDAR only", 0.375, -0.125),
        )
        self.assertEqual(row.lidar_only.retained, 0.75)
        self.assertEqual(
            (row.camera_only.state, row.camera_only.score, row.camera_only.drop),
            ("cameras only", 0.125, -0.375),
        )
        self.assertEqual(row.camera_only.retained, 0.25)
        self.assertEqual(row.variants, ())

    def test_contributions_and_sensor_state_mean(self) -> None:
        """Test that the contributions and the mean over the fixed states follow the row.

        Input: ``mAP_car`` of 0.75 with both sensors, 0.5 with the LiDAR alone and 0.25
        with the cameras alone.
        Expected: the cameras contribute 0.75 - 0.5 = 0.25, the LiDAR contributes
        0.75 - 0.25 = 0.5, and the mean of the three states is 1.5 / 3 = 0.5.
        Check: ``camera_contribution``, ``lidar_contribution`` and ``sensor_state_mean``.
        """
        row = missing_modality_table(
            BOTH, LIDAR_ONLY, CAMERA_ONLY, trained_with_modality_dropout=True, names=["*"]
        ).rows[1]

        self.assertEqual(row.name, "mAP_car")
        self.assertEqual(row.camera_contribution, 0.25)
        self.assertEqual(row.lidar_contribution, 0.5)
        self.assertEqual(row.sensor_state_mean, 0.5)

    def test_variants_are_reported_in_the_given_order(self) -> None:
        """Test that further sensor states join every row, without entering the mean.

        Input: the three fixed states and two variants given out of alphabetical order, the
        rear camera masked (0.5) and the front camera masked (0.4375), for ``mAP`` with 0.5
        on both sensors.
        Expected: two variant scores in the given order with drops 0.0 and -0.0625 and
        shares 1.0 and 0.875. The mean stays that of the three fixed states.
        Check: ``variant_states``, the variants of the row and ``sensor_state_mean``.
        """
        variants = {"rear camera off": {"mAP": 0.5}, "front camera off": {"mAP": 0.4375}}

        table = missing_modality_table(
            BOTH,
            LIDAR_ONLY,
            CAMERA_ONLY,
            trained_with_modality_dropout=False,
            variants=variants,
            names=["mAP"],
        )

        self.assertEqual(table.variant_states, ("rear camera off", "front camera off"))
        (row,) = table.rows
        self.assertEqual(
            [
                (variant.state, variant.score, variant.drop, variant.retained)
                for variant in row.variants
            ],
            [("rear camera off", 0.5, 0.0, 1.0), ("front camera off", 0.4375, -0.0625, 0.875)],
        )
        self.assertEqual(row.sensor_state_mean, (0.5 + 0.375 + 0.125) / 3)

    def test_names_select_the_rows(self) -> None:
        """Test that only the metrics a pattern matches get a row.

        Input: the two-metric runs and the pattern ``mAP_*``.
        Expected: one row, for ``mAP_car``, and nothing listed as left out.
        Check: the row names and ``not_compared``.
        """
        table = missing_modality_table(
            BOTH, LIDAR_ONLY, CAMERA_ONLY, trained_with_modality_dropout=False, names=["mAP_*"]
        )

        self.assertEqual([row.name for row in table.rows], ["mAP_car"])
        self.assertEqual(table.not_compared, ())

    def test_zero_score_with_both_sensors_has_no_retained_share(self) -> None:
        """Test that the retained share is NaN when the score with both sensors is zero.

        Input: a metric that is 0.0 with both sensors and 0.0 and 0.125 with one.
        Expected: the drops are 0.0 and 0.125, both retained shares are NaN, not an error
        and not infinity, and the Markdown row shows ``n/a`` for them.
        Check: the drops, ``math.isnan`` of both shares and the rendered row.
        """
        table = missing_modality_table(
            {"m": 0.0}, {"m": 0.0}, {"m": 0.125}, trained_with_modality_dropout=False, names=["*"]
        )
        row = table.rows[0]

        self.assertEqual((row.lidar_only.drop, row.camera_only.drop), (0.0, 0.125))
        self.assertTrue(math.isnan(row.lidar_only.retained))
        self.assertTrue(math.isnan(row.camera_only.retained))
        self.assertEqual(
            table.to_markdown().splitlines()[-1],
            "| m | 0.0000 | 0.0000 (n/a) | 0.1250 (n/a) | 0.0417 |",
        )

    def test_metric_without_a_value_in_every_state_is_left_out(self) -> None:
        """Test that a metric a state lacks, or holds as NaN, gets no row.

        Input: three metrics with both sensors. The run with the cameras alone lacks one,
        and a variant holds a NaN for another.
        Expected: a row for the complete metric only, and the two others listed with the
        run that has no usable value.
        Check: the row names and the ``not_compared`` entries.
        """
        both = {"complete": 0.5, "no_camera_only": 0.5, "nan_variant": 0.5}
        lidar_only = {"complete": 0.25, "no_camera_only": 0.25, "nan_variant": 0.25}
        camera_only = {"complete": 0.125, "nan_variant": 0.125}
        variants = {
            "front camera off": {"complete": 0.5, "no_camera_only": 0.5, "nan_variant": math.nan}
        }

        table = missing_modality_table(
            both,
            lidar_only,
            camera_only,
            trained_with_modality_dropout=False,
            variants=variants,
            names=["*"],
        )

        self.assertEqual([row.name for row in table.rows], ["complete"])
        self.assertEqual(
            table.not_compared,
            (
                NotCompared(
                    name="no_camera_only", reason="not reported by the run with cameras only"
                ),
                NotCompared(
                    name="nan_variant", reason="not finite in the run with front camera off"
                ),
            ),
        )

    def test_metric_only_a_masked_run_reports_is_listed(self) -> None:
        """Test that a metric the run with both sensors lacks is still selected.

        Input: only the run with the LiDAR alone reports ``late``.
        Expected: a row for ``complete``, and ``late`` listed with the first run that lacks
        it, the run with both sensors.
        Check: the row names and the ``not_compared`` entries.
        """
        table = missing_modality_table(
            {"complete": 0.5},
            {"complete": 0.25, "late": 0.25},
            {"complete": 0.125},
            trained_with_modality_dropout=False,
            names=["*"],
        )

        self.assertEqual([row.name for row in table.rows], ["complete"])
        self.assertEqual(
            table.not_compared,
            (NotCompared(name="late", reason="not reported by the run with both sensors"),),
        )

    def test_pattern_matching_no_metric_raises(self) -> None:
        """Test that a names pattern that matches no reported metric is refused.

        Input: the three runs and the misspelled pattern ``mPA*``.
        Expected: a ValueError naming the pattern.
        Check: the exception and its message.
        """
        with self.assertRaisesRegex(ValueError, "mPA"):
            missing_modality_table(
                BOTH, LIDAR_ONLY, CAMERA_ONLY, trained_with_modality_dropout=False, names=["mPA*"]
            )

    def test_variant_named_like_a_fixed_state_raises(self) -> None:
        """Test that a variant cannot take the name of one of the three fixed states.

        Input: a variant named after each fixed state in turn: ``both sensors``,
        ``LiDAR only`` and ``cameras only``.
        Expected: a ValueError naming the state each time.
        Check: the exception and its message.
        """
        for state in ("both sensors", "LiDAR only", "cameras only"):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, state):
                missing_modality_table(
                    BOTH,
                    LIDAR_ONLY,
                    CAMERA_ONLY,
                    trained_with_modality_dropout=False,
                    variants={state: LIDAR_ONLY},
                    names=["*"],
                )

    def test_training_and_selection_have_to_be_stated(self) -> None:
        """Test that the table cannot be built without stating the training and the metrics.

        Input: a call with ``names`` but without ``trained_with_modality_dropout``, and one
        with the training but without ``names``.
        Expected: a TypeError naming the missing argument, since neither has a default, and
        the training given otherwise is recorded on the table.
        Check: both exceptions and their messages, and the recorded flag of two tables.
        """
        with self.assertRaisesRegex(TypeError, "'trained_with_modality_dropout'"):
            missing_modality_table(  # type: ignore[call-arg]
                BOTH, LIDAR_ONLY, CAMERA_ONLY, names=["*"]
            )
        with self.assertRaisesRegex(TypeError, "'names'"):
            missing_modality_table(  # type: ignore[call-arg]
                BOTH, LIDAR_ONLY, CAMERA_ONLY, trained_with_modality_dropout=False
            )
        for trained in (True, False):
            with self.subTest(trained=trained):
                table = missing_modality_table(
                    BOTH,
                    LIDAR_ONLY,
                    CAMERA_ONLY,
                    trained_with_modality_dropout=trained,
                    names=["*"],
                )
                self.assertIs(table.trained_with_modality_dropout, trained)

    def test_rows_and_left_out_metrics_keep_the_report_order(self) -> None:
        """Test that rows and left-out metrics keep the report order of the run with both sensors.

        Input: the run with both sensors reports ``mAP_car``, ``mAP``, ``z_missing`` and
        ``a_nan`` in this order; the LiDAR-only run lists ``mAP`` before ``mAP_car``, has
        ``a_nan`` as NaN and lacks ``z_missing``.
        Expected: rows ``mAP_car`` then ``mAP``, and ``z_missing`` left out before ``a_nan``,
        neither sorted nor in the order of a masked run.
        Check: the row names and the left-out names in order.
        """
        table = missing_modality_table(
            {"mAP_car": 0.75, "mAP": 0.5, "z_missing": 0.5, "a_nan": 0.5},
            {"mAP": 0.375, "mAP_car": 0.5, "a_nan": math.nan},
            {"mAP_car": 0.25, "mAP": 0.125, "z_missing": 0.25, "a_nan": 0.25},
            trained_with_modality_dropout=False,
            names=["*"],
        )

        self.assertEqual([row.name for row in table.rows], ["mAP_car", "mAP"])
        self.assertEqual([item.name for item in table.not_compared], ["z_missing", "a_nan"])

    def test_markdown_states_the_training_above_the_table(self) -> None:
        """Test that the Markdown holds the training line and one column per sensor state.

        Input: the two-metric table with one variant, trained with modality dropout.
        Expected: the training line, an empty line, a header with the three fixed states,
        the variant and the mean, an alignment row, and one row per metric with each
        missing-sensor score followed by the share kept.
        Check: the rendered lines.
        """
        table = missing_modality_table(
            BOTH,
            LIDAR_ONLY,
            CAMERA_ONLY,
            trained_with_modality_dropout=True,
            variants={"front camera off": {"mAP": 0.4375, "mAP_car": 0.75}},
            names=["*"],
        )

        lines = table.to_markdown().splitlines()

        self.assertEqual(lines[0], "Trained with modality dropout: yes")
        self.assertEqual(lines[1], "")
        self.assertEqual(
            lines[2],
            "| Metric | both sensors | LiDAR only | cameras only | front camera off "
            "| Mean of fixed states |",
        )
        self.assertEqual(lines[3], "| --- | ---: | ---: | ---: | ---: | ---: |")
        self.assertEqual(
            lines[4],
            "| mAP | 0.5000 | 0.3750 (75.0%) | 0.1250 (25.0%) | 0.4375 (87.5%) | 0.3333 |",
        )
        self.assertEqual(
            lines[5],
            "| mAP_car | 0.7500 | 0.5000 (66.7%) | 0.2500 (33.3%) | 0.7500 (100.0%) | 0.5000 |",
        )
        self.assertEqual(len(lines), 6)

    def test_markdown_lists_the_metrics_left_out(self) -> None:
        """Test that the Markdown ends with the metrics left out and their reasons.

        Input: the two-metric table with ``mAP_car`` missing from the cameras-only run,
        trained without modality dropout.
        Expected: the training line saying ``no``, then the ``mAP`` row, an empty line,
        ``Not compared:``, an empty line and ``mAP_car`` with the run that lacks it.
        Check: the first and the last five rendered lines.
        """
        table = missing_modality_table(
            BOTH,
            LIDAR_ONLY,
            {"mAP": 0.125},
            trained_with_modality_dropout=False,
            names=["*"],
        )

        lines = table.to_markdown().splitlines()

        self.assertEqual(lines[0], "Trained with modality dropout: no")
        self.assertEqual(
            lines[-5:],
            [
                "| mAP | 0.5000 | 0.3750 (75.0%) | 0.1250 (25.0%) | 0.3333 |",
                "",
                "Not compared:",
                "",
                "- mAP_car: not reported by the run with cameras only",
            ],
        )


if __name__ == "__main__":
    unittest.main()
