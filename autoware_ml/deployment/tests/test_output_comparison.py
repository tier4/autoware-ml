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

"""Unit tests for the comparison of the model outputs of two runs."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.deployment.verification.output_comparison import (
    OutputActivation,
    OutputRule,
    compare_output,
    compare_outputs,
)


class TestCompareOutput(unittest.TestCase):
    """The gate of one output: the tolerance of floats, the mismatch share of the others."""

    def test_a_float_output_within_the_tolerance_passes(self) -> None:
        """Test that a float output passes when every element is within the tolerance.

        Input: a reference of zeros and a tested output of ``[0, 0.05, 0, 0.1]``,
            tolerance 0.1.
        Expected: no failure, with the largest and the mean difference of the four elements.
        Check: ``failure``, ``max_diff``, ``mean_diff`` and ``shape``.
        """
        reference = torch.zeros(4, dtype=torch.float64)
        test = torch.tensor([0.0, 0.05, 0.0, 0.1], dtype=torch.float64)
        difference = compare_output(
            "heatmap", reference, test, tolerance=0.1, mismatch_tolerance=0.0
        )
        self.assertIsNone(difference.failure)
        self.assertEqual(difference.max_diff, 0.1)
        self.assertAlmostEqual(difference.mean_diff, 0.0375)
        self.assertEqual(difference.shape, (4,))

    def test_a_float_output_beyond_the_tolerance_fails_and_is_named(self) -> None:
        """Test that one element beyond the tolerance fails the output.

        Input: a reference of zeros and a tested output with one element at 1, tolerance 0.1.
        Expected: a failure that names the output and the largest difference.
        Check: the failure message and ``max_diff``.
        """
        test = torch.tensor([0.0, 1.0, 0.0])
        difference = compare_output(
            "heatmap", torch.zeros(3), test, tolerance=0.1, mismatch_tolerance=0.0
        )
        self.assertEqual(
            difference.failure, "heatmap: max_diff=1.000000 exceeds the tolerance 0.100000"
        )
        self.assertEqual(difference.max_diff, 1.0)

    def test_half_precision_is_compared_with_single_precision(self) -> None:
        """Test that the two runs may give an output in different float precisions.

        Input: a float32 reference and the same values in float16.
        Expected: no failure and no difference, since the values are exact in both.
        Check: ``failure`` and ``max_diff``.
        """
        reference = torch.tensor([0.5, 1.0, 2.0])
        difference = compare_output(
            "center", reference, reference.half(), tolerance=1e-6, mismatch_tolerance=0.0
        )
        self.assertIsNone(difference.failure)
        self.assertEqual(difference.max_diff, 0.0)

    def test_equal_infinities_are_no_difference(self) -> None:
        """Test that an element infinite in both runs counts as equal.

        Input: a reference and a tested output that both hold ``-inf`` at the same element.
        Expected: no failure and no difference.
        Check: ``failure`` and ``max_diff``.
        """
        reference = torch.tensor([0.0, float("-inf")])
        difference = compare_output(
            "score", reference, reference.clone(), tolerance=1e-6, mismatch_tolerance=0.0
        )
        self.assertIsNone(difference.failure)
        self.assertEqual(difference.max_diff, 0.0)

    def test_a_nan_fails(self) -> None:
        """Test that a NaN in the tested output fails the output.

        Input: a reference of zeros and a tested output with one NaN, tolerance 1.
        Expected: a failure, although a NaN is not greater than the tolerance.
        Check: ``failure`` is set.
        """
        test = torch.tensor([0.0, float("nan")])
        difference = compare_output(
            "score", torch.zeros(2), test, tolerance=1.0, mismatch_tolerance=0.0
        )
        self.assertIsNotNone(difference.failure)

    def test_a_single_flipped_label_fails_without_a_mismatch_tolerance(self) -> None:
        """Test that an integer output has to match exactly when no mismatch is allowed.

        Input: 40 labels of which one differs, mismatch tolerance 0.
        Expected: a failure that names the output and the share 1/40.
        Check: the failure message and ``max_diff``.
        """
        reference = torch.zeros(40, dtype=torch.int64)
        test = reference.clone()
        test[0] = 15
        difference = compare_output(
            "pred_labels", reference, test, tolerance=1e-6, mismatch_tolerance=0.0
        )
        self.assertEqual(
            difference.failure,
            "pred_labels: 2.50% of the elements differ, more than the mismatch tolerance 0.00%",
        )
        self.assertEqual(difference.max_diff, 1 / 40)

    def test_flipped_labels_within_the_mismatch_tolerance_pass_with_their_share(self) -> None:
        """Test that an integer output passes while no more than the allowed share differs.

        Input: 40 labels of which one differs, the tested ones as int32 against int64,
            mismatch tolerance 0.05.
        Expected: no failure, and both differences are the share 1/40.
        Check: ``failure``, ``max_diff`` and ``mean_diff``.
        """
        reference = torch.zeros(40, dtype=torch.int64)
        test = reference.to(torch.int32)
        test[0] = 15
        difference = compare_output(
            "pred_labels", reference, test, tolerance=1e-6, mismatch_tolerance=0.05
        )
        self.assertIsNone(difference.failure)
        self.assertEqual(difference.max_diff, 1 / 40)
        self.assertEqual(difference.mean_diff, 1 / 40)

    def test_mostly_flipped_labels_fail(self) -> None:
        """Test that an integer output fails when more than the allowed share differs.

        Input: 20 labels, each shifted by one class in the tested output, mismatch
            tolerance 0.05.
        Expected: a failure that names the output and the share that differs.
        Check: the failure message.
        """
        reference = torch.arange(20)
        difference = compare_output(
            "pred_labels", reference, (reference + 1) % 20, tolerance=1e-6, mismatch_tolerance=0.05
        )
        self.assertEqual(
            difference.failure,
            "pred_labels: 100.00% of the elements differ, more than the mismatch tolerance 5.00%",
        )

    def test_an_output_of_another_dtype_kind_fails(self) -> None:
        """Test that the two runs may differ in the width of a dtype but not in its kind.

        Input: equal values as float32 against int64, int64 against float32 and bool
            against uint8, with every tolerance at its loosest.
        Expected: each fails with a message naming both dtypes and infinite differences.
        Check: the failure message and ``max_diff`` of each pair.
        """
        pairs = (
            (torch.tensor([1.0, 2.0]), torch.tensor([1, 2])),
            (torch.tensor([1, 2]), torch.tensor([1.0, 2.0])),
            (torch.tensor([True, False]), torch.tensor([1, 0], dtype=torch.uint8)),
        )
        for reference, test in pairs:
            with self.subTest(reference=reference.dtype, test=test.dtype):
                difference = compare_output(
                    "label", reference, test, tolerance=1e6, mismatch_tolerance=1.0
                )
                self.assertRegex(
                    difference.failure, rf"^label: dtype {test.dtype} is not of the \w+ kind"
                )
                self.assertEqual(difference.max_diff, float("inf"))

    def test_a_shape_mismatch_fails(self) -> None:
        """Test that an output of another shape fails without being compared.

        Input: a ``(2, 3)`` reference and a ``(2, 4)`` tested output.
        Expected: a failure that names both shapes, with infinite differences.
        Check: the failure message, ``max_diff`` and ``shape``.
        """
        difference = compare_output(
            "center", torch.zeros(2, 3), torch.zeros(2, 4), tolerance=1.0, mismatch_tolerance=0.0
        )
        self.assertEqual(
            difference.failure, "center: shape (2, 4) differs from the reference (2, 3)"
        )
        self.assertEqual(difference.max_diff, float("inf"))
        self.assertEqual(difference.shape, (2, 3))

    def test_an_empty_output_passes(self) -> None:
        """Test that an output without elements passes.

        Input: a ``(0, 4)`` reference and tested output.
        Expected: no failure and no difference.
        Check: ``failure`` and ``max_diff``.
        """
        difference = compare_output(
            "boxes", torch.zeros(0, 4), torch.zeros(0, 4), tolerance=1e-6, mismatch_tolerance=0.0
        )
        self.assertIsNone(difference.failure)
        self.assertEqual(difference.max_diff, 0.0)


class TestCompareOutputs(unittest.TestCase):
    """The comparison of every output of two runs, by name."""

    def test_outputs_are_matched_by_name_in_the_reference_order(self) -> None:
        """Test that each output is compared with the one of the same name.

        Input: a reference with ``score`` then ``labels``, a tested run that holds them in
            the other order, with ``score`` off by 1.
        Expected: one difference per output in the reference order; only ``score`` fails.
        Check: the names and which differences carry a failure.
        """
        reference = {"score": torch.zeros(3), "labels": torch.zeros(3, dtype=torch.int64)}
        test = {"labels": torch.zeros(3, dtype=torch.int64), "score": torch.ones(3)}
        differences = compare_outputs(
            reference, test, tolerance=0.1, mismatch_tolerance=0.0, rules={}
        )
        self.assertEqual([difference.name for difference in differences], ["score", "labels"])
        self.assertIsNotNone(differences[0].failure)
        self.assertIsNone(differences[1].failure)

    def test_runs_with_other_output_names_are_refused(self) -> None:
        """Test that the two runs have to return the same output names.

        Input: a reference with ``score`` and ``labels``, a tested run with ``score`` and
            ``boxes``.
        Expected: ValueError naming ``labels`` as missing and ``boxes`` as unknown.
        Check: the error message.
        """
        reference = {"score": torch.zeros(3), "labels": torch.zeros(3, dtype=torch.int64)}
        test = {"score": torch.zeros(3), "boxes": torch.zeros(3)}
        with self.assertRaisesRegex(ValueError, r"missing \['labels'\], unknown \['boxes'\]"):
            compare_outputs(reference, test, tolerance=0.1, mismatch_tolerance=0.0, rules={})

    def test_a_skipped_output_is_left_out(self) -> None:
        """Test that a skipped output is not compared, its name still has to match.

        Input: ``score`` equal in both runs, ``labels`` all different, ``labels`` skipped.
        Expected: one difference, ``score``, without a failure.
        Check: the names and the failure of the differences.
        """
        reference = {"score": torch.zeros(3), "labels": torch.zeros(3, dtype=torch.int64)}
        test = {"score": torch.zeros(3), "labels": torch.ones(3, dtype=torch.int64)}
        differences = compare_outputs(
            reference,
            test,
            tolerance=0.1,
            mismatch_tolerance=0.0,
            rules={"labels": OutputRule(skip=True)},
        )
        self.assertEqual([difference.name for difference in differences], ["score"])
        self.assertIsNone(differences[0].failure)

    def test_the_tolerances_of_a_rule_replace_the_shared_ones_for_its_output(self) -> None:
        """Test that a rule's tolerances apply to its output only.

        Input: ``score`` and ``center`` off by 0.5, ``labels`` with one of two elements
            flipped; shared tolerances 0.1 and 0; rules ``score`` 1.0, ``labels`` 0.5.
        Expected: ``score`` and ``labels`` pass on their rules, ``center`` fails on 0.1.
        Check: which differences carry a failure.
        """
        reference = {
            "score": torch.zeros(2),
            "center": torch.zeros(2),
            "labels": torch.zeros(2, dtype=torch.int64),
        }
        test = {
            "score": torch.full((2,), 0.5),
            "center": torch.full((2,), 0.5),
            "labels": torch.tensor([1, 0]),
        }
        rules = {"score": OutputRule(tolerance=1.0), "labels": OutputRule(mismatch_tolerance=0.5)}
        differences = compare_outputs(
            reference, test, tolerance=0.1, mismatch_tolerance=0.0, rules=rules
        )
        failed = {difference.name: difference.failure is not None for difference in differences}
        self.assertEqual(failed, {"score": False, "center": True, "labels": False})


class TestCompareOutputActivation(unittest.TestCase):
    """An activation compares a float output in the space the model uses it in."""

    def test_the_sigmoid_compares_logits_as_scores(self) -> None:
        """Test that logits far apart where their scores agree pass after the sigmoid.

        Input: reference logits ``[-20, 0, 3]``, tested ``[-14, 0.01, 3]``, tolerance 0.01.
        Expected: a failure on the logits; no failure after the sigmoid, whose largest
            difference is the one at 0, ``sigmoid(0.01) - 0.5``.
        Check: ``failure`` and ``max_diff`` of both comparisons.
        """
        reference = torch.tensor([-20.0, 0.0, 3.0])
        test = torch.tensor([-14.0, 0.01, 3.0])
        on_logits = compare_output("dense_heatmap", reference, test, 0.01, 0.0)
        on_scores = compare_output(
            "dense_heatmap", reference, test, 0.01, 0.0, OutputActivation.SIGMOID
        )
        self.assertEqual(on_logits.max_diff, 6.0)
        self.assertIsNotNone(on_logits.failure)
        self.assertIsNone(on_scores.failure)
        expected = torch.tensor(0.01, dtype=torch.float64).sigmoid().item() - 0.5
        self.assertAlmostEqual(on_scores.max_diff, expected, places=6)

    def test_an_activation_on_an_integer_output_is_refused(self) -> None:
        """Test that an activation cannot be set for labels.

        Input: an int64 output with the sigmoid.
        Expected: ValueError naming the output, the activation and the integer kind.
        Check: the error message.
        """
        labels = torch.zeros(3, dtype=torch.int64)
        with self.assertRaisesRegex(
            ValueError, "query_labels: the activation sigmoid applies to float outputs, not integer"
        ):
            compare_output("query_labels", labels, labels, 0.01, 0.0, OutputActivation.SIGMOID)


if __name__ == "__main__":
    unittest.main()
