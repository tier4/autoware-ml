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

"""Unit tests for the sensitivity of a fused model to a calibration error or a time offset."""

import math
import unittest

import numpy as np

from autoware_ml.metrics.fusion.perturbation_sensitivity import perturbation_sensitivity
from autoware_ml.metrics.fusion.run_scores import NotCompared

# A camera rotation error at three magnitudes: mAP drops a little, then a lot; the calibration
# error (lower is better) grows. Every value is a multiple of 1/8, exact in binary floating point,
# so the drops compare exactly.
CLEAN = {"test/det3d/mAP": 0.75, "test/det3d/ece": 0.125}
AT_0_5 = {"test/det3d/mAP": 0.75, "test/det3d/ece": 0.125}
AT_1 = {"test/det3d/mAP": 0.625, "test/det3d/ece": 0.125}
AT_2 = {"test/det3d/mAP": 0.25, "test/det3d/ece": 0.375}


def _sensitivity(perturbed, *, names=("*",), lower_is_better=("test/det3d/ece",), max_drop=0.125):
    return perturbation_sensitivity(
        CLEAN,
        perturbed,
        perturbation="camera extrinsics rotation",
        unit="deg",
        names=list(names),
        lower_is_better=list(lower_is_better),
        max_drop=max_drop,
    )


class TestPerturbationSensitivity(unittest.TestCase):
    """Unit tests for perturbation_sensitivity."""

    def test_drops_follow_the_sorted_magnitudes(self) -> None:
        """Test that the magnitudes are sorted and every drop is measured against clean inputs.

        Input: the runs at 2, 0.5 and 1 deg, given in that order.
        Expected: levels (0.5, 1, 2); mAP drops 0, 0.125 and 0.5; the scores of each level.
        Check: the result's levels and the mAP curve's points.
        """
        result = _sensitivity({2.0: AT_2, 0.5: AT_0_5, 1.0: AT_1})

        self.assertEqual(result.levels, (0.5, 1.0, 2.0))
        curve = result.curves[0]
        self.assertEqual(curve.name, "test/det3d/mAP")
        self.assertEqual(curve.clean, 0.75)
        self.assertEqual([point.level for point in curve.points], [0.5, 1.0, 2.0])
        self.assertEqual([point.score for point in curve.points], [0.75, 0.625, 0.25])
        self.assertEqual([point.drop for point in curve.points], [0.0, 0.125, 0.5])

    def test_a_drop_equal_to_the_allowed_drop_is_within_tolerance(self) -> None:
        """Test that the allowed drop itself still passes, so the envelope includes its edge.

        Input: mAP drops 0.125 at 1 deg with an allowed drop of 0.125, and 0.5 at 2 deg.
        Expected: 1 deg within tolerance, 2 deg not; the tolerated level is 1 deg and not a
        lower bound.
        Check: within_tolerance of every point, tolerated_level, tolerance_is_lower_bound.
        """
        curve = _sensitivity({0.5: AT_0_5, 1.0: AT_1, 2.0: AT_2}).curves[0]

        self.assertEqual([point.within_tolerance for point in curve.points], [True, True, False])
        self.assertEqual(curve.tolerated_level, 1.0)
        self.assertFalse(curve.tolerance_is_lower_bound)

    def test_the_envelope_ends_at_the_first_failing_magnitude(self) -> None:
        """Test that a magnitude that passes again after a failing one does not extend the envelope.

        Input: mAP drops 0.25 at 1 deg (over the allowed 0.125) and 0 at 2 deg.
        Expected: the tolerated level stays at 0.5 deg, the last magnitude before the failure.
        Check: tolerated_level of the mAP curve.
        """
        recovered = {"test/det3d/mAP": 0.75, "test/det3d/ece": 0.125}
        dipped = {"test/det3d/mAP": 0.5, "test/det3d/ece": 0.125}

        curve = _sensitivity({0.5: AT_0_5, 1.0: dipped, 2.0: recovered}).curves[0]

        self.assertEqual(curve.tolerated_level, 0.5)
        self.assertFalse(curve.tolerance_is_lower_bound)

    def test_a_failing_smallest_magnitude_tolerates_nothing(self) -> None:
        """Test that the tolerated level is 0 when the smallest magnitude already fails.

        Input: only the run at 2 deg, where mAP drops 0.5.
        Expected: tolerated level 0.0, not a lower bound.
        Check: tolerated_level and tolerance_is_lower_bound of the mAP curve.
        """
        curve = _sensitivity({2.0: AT_2}).curves[0]

        self.assertEqual(curve.tolerated_level, 0.0)
        self.assertFalse(curve.tolerance_is_lower_bound)

    def test_a_curve_that_never_fails_is_a_lower_bound(self) -> None:
        """Test that passing every magnitude reports the largest one as a lower bound.

        Input: the runs at 0.5 and 1 deg with an allowed drop of 0.25.
        Expected: tolerated level 1 deg, marked as a lower bound, and rendered as "1 or more"
        in the row and in the summary line, since every curve is a lower bound.
        Check: tolerated_level, tolerance_is_lower_bound and the Markdown.
        """
        result = _sensitivity({0.5: AT_0_5, 1.0: AT_1}, max_drop=0.25)

        curve = result.curves[0]
        self.assertEqual(curve.tolerated_level, 1.0)
        self.assertTrue(curve.tolerance_is_lower_bound)
        markdown = result.to_markdown()
        self.assertIn("| test/det3d/mAP | 0.7500 | +0.0000 | +0.1250 | 1 or more |", markdown)
        self.assertIn("Tolerated by every compared metric: 1 deg or more.", markdown)

    def test_a_lower_is_better_metric_drops_when_it_grows(self) -> None:
        """Test that a growing calibration error counts as a positive drop.

        Input: ece 0.125 clean and 0.375 at 2 deg, ``ece`` listed as lower is better.
        Expected: drop +0.25 at 2 deg, over the allowed 0.125; with ``ece`` not listed the
        same change is a drop of -0.25, within the tolerance.
        Check: the ece curve's last point in both results.
        """
        perturbed = {0.5: AT_0_5, 2.0: AT_2}

        listed = _sensitivity(perturbed, names=["test/det3d/ece"]).curves[0].points[-1]
        unlisted = _sensitivity(perturbed, names=["test/det3d/ece"], lower_is_better=[])
        unlisted_point = unlisted.curves[0].points[-1]

        self.assertEqual(listed.drop, 0.25)
        self.assertFalse(listed.within_tolerance)
        self.assertEqual(unlisted_point.drop, -0.25)
        self.assertTrue(unlisted_point.within_tolerance)

    def test_the_result_tolerates_the_smallest_level_over_the_metrics(self) -> None:
        """Test that the envelope over all metrics is the smallest tolerated level of any metric.

        Input: the runs at 0.5, 1 and 2 deg; mAP tolerates 1 deg, ece tolerates 1 deg; then the
        allowed drop 0.0, where mAP tolerates 0.5 deg.
        Expected: 1.0 for the first result and 0.5 for the second.
        Check: the result's tolerated_level and its Markdown summary line.
        """
        perturbed = {0.5: AT_0_5, 1.0: AT_1, 2.0: AT_2}

        result = _sensitivity(perturbed)
        strict = _sensitivity(perturbed, max_drop=0.0)

        self.assertEqual(result.tolerated_level, 1.0)
        self.assertEqual(strict.tolerated_level, 0.5)
        self.assertIn("Tolerated by every compared metric: 0.5 deg.", strict.to_markdown())

    def test_a_metric_some_run_lacks_is_listed_not_compared(self) -> None:
        """Test that a metric a run lacks or reports as NaN is left out with the reason.

        Input: ``test/det3d/nds`` only in the clean run and the run at 0.5 deg, and an ece of NaN
        at 1 deg.
        Expected: only mAP compared; nds not reported by the run at 1 deg, ece not finite there.
        Check: the compared names and not_compared, and the Markdown list.
        """
        clean = {**CLEAN, "test/det3d/nds": 0.5}
        at_0_5 = {**AT_0_5, "test/det3d/nds": 0.5}
        at_1 = {**AT_1, "test/det3d/ece": math.nan}

        result = perturbation_sensitivity(
            clean,
            {0.5: at_0_5, 1.0: at_1},
            perturbation="camera extrinsics rotation",
            unit="deg",
            names=["*"],
            lower_is_better=["test/det3d/ece"],
            max_drop=0.125,
        )

        self.assertEqual([curve.name for curve in result.curves], ["test/det3d/mAP"])
        self.assertEqual(
            result.not_compared,
            (
                NotCompared(name="test/det3d/ece", reason="not finite in the run at 1 deg"),
                NotCompared(name="test/det3d/nds", reason="not reported by the run at 1 deg"),
            ),
        )
        self.assertIn("- test/det3d/nds: not reported by the run at 1 deg", result.to_markdown())

    def test_a_metric_the_clean_run_lacks_is_listed_not_compared(self) -> None:
        """Test that a metric the clean run lacks or reports as NaN is left out with the reason.

        Input: ``test/det3d/nds`` reported only by the perturbed run, and an ece of NaN in the
        clean run.
        Expected: only mAP compared; nds not reported by the clean run, ece not finite there.
        Check: the compared names and not_compared.
        """
        result = perturbation_sensitivity(
            {**CLEAN, "test/det3d/ece": math.nan},
            {1.0: {**AT_1, "test/det3d/nds": 0.5}},
            perturbation="camera extrinsics rotation",
            unit="deg",
            names=["*"],
            lower_is_better=["test/det3d/ece"],
            max_drop=0.125,
        )

        self.assertEqual([curve.name for curve in result.curves], ["test/det3d/mAP"])
        self.assertEqual(
            result.not_compared,
            (
                NotCompared(name="test/det3d/ece", reason="not finite in the clean run"),
                NotCompared(name="test/det3d/nds", reason="not reported by the clean run"),
            ),
        )

    def test_the_markdown_holds_every_part_of_the_result(self) -> None:
        """Test the whole Markdown rendering of a result.

        Input: the runs at 0.5, 1 and 2 deg, and ``test/det3d/nds`` reported only by the clean
        run.
        Expected: one row per metric with the drop at every magnitude, "(over)" on the drops
        past the allowed one, an unchanged lower-is-better metric as +0.0000, then the
        perturbation and the allowed drop, the tolerated level and the metric left out.
        Check: the rendering against the expected text.
        """
        result = perturbation_sensitivity(
            {**CLEAN, "test/det3d/nds": 0.5},
            {0.5: AT_0_5, 1.0: AT_1, 2.0: AT_2},
            perturbation="camera extrinsics rotation",
            unit="deg",
            names=["*"],
            lower_is_better=["test/det3d/ece"],
            max_drop=0.125,
        )

        self.assertEqual(
            result.to_markdown(),
            "\n".join(
                [
                    "| Metric | Clean | Drop at 0.5 deg | Drop at 1 deg | Drop at 2 deg "
                    "| Tolerated level (deg) |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                    "| test/det3d/mAP | 0.7500 | +0.0000 | +0.1250 | +0.5000 (over) | 1 |",
                    "| test/det3d/ece | 0.1250 | +0.0000 | +0.0000 | +0.2500 (over) | 1 |",
                    "",
                    "Perturbation: camera extrinsics rotation. Allowed drop: 0.1250.",
                    "Tolerated by every compared metric: 1 deg.",
                    "",
                    "Not compared:",
                    "",
                    "- test/det3d/nds: not reported by the run at 0.5 deg",
                ]
            ),
        )

    def test_the_tolerated_level_is_kept_in_a_dumped_result(self) -> None:
        """Test that a dumped result keeps the tolerated level over the metrics.

        Input: the runs at 0.5, 1 and 2 deg.
        Expected: ``tolerated_level`` 1.0 in ``model_dump()``.
        Check: the dumped value.
        """
        dumped = _sensitivity({0.5: AT_0_5, 1.0: AT_1, 2.0: AT_2}).model_dump()

        self.assertEqual(dumped["tolerated_level"], 1.0)

    def test_numpy_arguments_give_the_same_result(self) -> None:
        """Test that an allowed drop and magnitudes given as NumPy values work as Python floats.

        Input: the runs at 0.5, 1 and 2 deg keyed by ``np.float64``, and an allowed drop of
        ``np.float64(0.125)``, as ``np.std`` or an MLflow table gives it.
        Expected: the same result as with Python floats.
        Check: equality of the two results.
        """
        perturbed = {0.5: AT_0_5, 1.0: AT_1, 2.0: AT_2}
        numpy_perturbed = {np.float64(level): scores for level, scores in perturbed.items()}

        result = _sensitivity(numpy_perturbed, max_drop=np.float64(0.125))

        self.assertEqual(result, _sensitivity(perturbed))

    def test_magnitudes_that_print_the_same_raise(self) -> None:
        """Test that two magnitudes whose run names would collide are refused.

        Input: 0.1 and 0.1000001 deg, and 1e6 and 1000001 deg, which print alike with 6
        significant digits.
        Expected: a ValueError naming the shared printed magnitude.
        Check: assertRaises with the message.
        """
        for perturbed in ({0.1: AT_1, 0.1000001: AT_1}, {1e6: AT_1, 1000001.0: AT_1}):
            with (
                self.subTest(levels=list(perturbed)),
                self.assertRaisesRegex(ValueError, "Two magnitudes both print as"),
            ):
                _sensitivity(perturbed)

    def test_no_compared_metric_has_no_tolerated_level(self) -> None:
        """Test that a result without any compared metric reports no tolerated level.

        Input: one run at 1 deg whose only selected metric is NaN.
        Expected: no curve, tolerated_level None, and no summary line in the Markdown.
        Check: curves, tolerated_level and the Markdown.
        """
        result = perturbation_sensitivity(
            {"test/det3d/mAP": 0.75},
            {1.0: {"test/det3d/mAP": math.nan}},
            perturbation="camera image delay",
            unit="ms",
            names=["*"],
            lower_is_better=[],
            max_drop=0.0,
        )

        self.assertEqual(result.curves, ())
        self.assertIsNone(result.tolerated_level)
        self.assertNotIn("Tolerated by every compared metric", result.to_markdown())

    def test_invalid_arguments_raise(self) -> None:
        """Test that a missing run, a bad magnitude, a bad allowed drop and a stray pattern raise.

        Input: no perturbed run; magnitudes 0, -1, NaN and infinity; allowed drops -0.1, NaN and
        infinity; a lower-is-better pattern that matches no selected name.
        Expected: a ValueError for each.
        Check: assertRaises with the message.
        """
        with self.assertRaisesRegex(ValueError, "at least one perturbed run"):
            _sensitivity({})
        for level in (0.0, -1.0, math.nan, math.inf):
            with (
                self.subTest(level=level),
                self.assertRaisesRegex(ValueError, "finite and positive"),
            ):
                _sensitivity({level: AT_1})
        for max_drop in (-0.1, math.nan, math.inf):
            with (
                self.subTest(max_drop=max_drop),
                self.assertRaisesRegex(ValueError, "max_drop must be finite"),
            ):
                _sensitivity({1.0: AT_1}, max_drop=max_drop)
        with self.assertRaisesRegex(ValueError, "lower_is_better pattern"):
            _sensitivity({1.0: AT_1}, names=["test/det3d/mAP"])


if __name__ == "__main__":
    unittest.main()
