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

"""Unit tests for the pairing of the proposals of two runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import unittest

import torch

from autoware_ml.deployment.graphs import GraphTensor
from autoware_ml.deployment.verification.output_comparison import OutputDifference
from autoware_ml.deployment.verification.proposal_pairing import ProposalPairing


def _outputs(
    labels: Sequence[int], scores: Sequence[float], boxes: Sequence[Sequence[float]]
) -> dict[str, GraphTensor]:
    """Build the outputs of one run in the layout of BEVFusion lidar.

    Args:
        labels: The class of each proposal.
        scores: The score of each proposal.
        boxes: For each proposal, its centre (x, y) and two more box values.

    Returns:
        ``label_pred`` and ``score`` of shape ``(num_proposals,)``, and ``bbox_pred`` of shape
        ``(4, num_proposals)``.
    """
    return {
        "label_pred": torch.tensor(labels, dtype=torch.int64),
        "score": torch.tensor(scores, dtype=torch.float32),
        "bbox_pred": torch.tensor(boxes, dtype=torch.float32).T.contiguous(),
    }


def _reordered(
    outputs: Mapping[str, GraphTensor], order: Sequence[int], noise: float
) -> dict[str, GraphTensor]:
    """Put the proposals of a run in another order, as another backend would.

    Args:
        outputs: The outputs of the run.
        order: The proposal of ``outputs`` at each position of the result.
        noise: Added to every float output.

    Returns:
        The reordered outputs.
    """
    index = torch.tensor(order)
    return {
        name: output[..., index] + noise if output.is_floating_point() else output[..., index]
        for name, output in outputs.items()
    }


class TestProposalPairing(unittest.TestCase):
    """Proposals are paired by label and centre, and only those that score are checked."""

    def setUp(self) -> None:
        """Declare the pairing of BEVFusion lidar's outputs and a reference of five proposals.

        Proposals 0 to 2 score at least ``min_score``; 3 and 4 do not.
        """
        self.pairing = ProposalPairing(
            labels="label_pred",
            scores="score",
            centers="bbox_pred",
            center_rows=(0, 1),
            max_center_distance=0.01,
            min_score=0.1,
        )
        self.reference = _outputs(
            [0, 1, 0, 2, 1],
            [0.9, 0.5, 0.3, 0.05, 0.02],
            [[10, 5, 1, 2], [20, 6, 3, 4], [30, 7, 5, 6], [40, 8, 7, 8], [50, 9, 9, 10]],
        )

    def test_proposals_in_another_order_are_paired(self) -> None:
        """Test that the outputs are put in the order of the pairs.

        Input: the reference, and the tested run in the order ``[3, 0, 4, 2, 1]`` with every
            float off by 1e-4.
        Expected: a pairing without a failure over the three proposals that score, whose
            outputs then agree element-wise.
        Check: the difference of the pairing and the paired outputs.
        """
        test = _reordered(self.reference, [3, 0, 4, 2, 1], noise=1e-4)
        difference, reference, test = self.pairing.pair(self.reference, test)
        self.assertEqual(difference, OutputDifference("proposals", (3,), 0.0, 0.0, None))
        torch.testing.assert_close(reference["label_pred"], torch.tensor([0, 1, 0]))
        torch.testing.assert_close(test["label_pred"], reference["label_pred"])
        self.assertEqual(test["bbox_pred"].shape, (4, 3))
        for name in ("score", "bbox_pred"):
            torch.testing.assert_close(test[name], reference[name] + 1e-4)

    def test_a_proposal_that_scores_without_a_partner_fails(self) -> None:
        """Test that a proposal that scores has to find a partner within the distance.

        Input: the tested run with the centre of proposal 0 moved by 0.02 in x.
        Expected: proposal 0 of each run has no partner: 2 of the 4 proposals checked.
        Check: the failure message, the share and the paired outputs left.
        """
        test = {name: output.clone() for name, output in self.reference.items()}
        test["bbox_pred"][0, 0] += 0.02
        difference, reference, test = self.pairing.pair(self.reference, test)
        self.assertEqual(
            difference.failure,
            "proposals: 1 of the reference and 1 of the tested run score at least 0.1 and have "
            "no partner of the same label within 0.01 of their centre",
        )
        self.assertEqual((difference.shape, difference.max_diff), ((4,), 0.5))
        torch.testing.assert_close(test["score"], torch.tensor([0.5, 0.3]))

    def test_proposals_that_score_below_the_minimum_need_not_pair(self) -> None:
        """Test that a low-scoring proposal swapped for another is neither checked nor compared.

        Input: the tested run with proposal 4 (score 0.02) replaced by one elsewhere scoring
            0.08, as at the border of a top-k.
        Expected: no failure, and only the three proposals that score are compared.
        Check: the difference of the pairing and the paired scores.
        """
        test = {name: output.clone() for name, output in self.reference.items()}
        test["score"][4] = 0.08
        test["bbox_pred"][:2, 4] = torch.tensor([60.0, 1.0])
        difference, reference, test = self.pairing.pair(self.reference, test)
        self.assertEqual(difference, OutputDifference("proposals", (3,), 0.0, 0.0, None))
        torch.testing.assert_close(test["score"], torch.tensor([0.9, 0.5, 0.3]))

    def test_a_partner_has_the_same_label(self) -> None:
        """Test that two proposals at the same centre pair with the one of their own label.

        Input: two proposals of labels 0 and 1 at the same centre, with other box values,
            given in the reverse order by the tested run.
        Expected: each pairs with the proposal of its label.
        Check: the paired labels and box values.
        """
        reference = _outputs([0, 1], [0.9, 0.8], [[10, 5, 1, 2], [10, 5, 3, 4]])
        difference, reference, test = self.pairing.pair(
            reference, _reordered(reference, [1, 0], noise=0.0)
        )
        self.assertIsNone(difference.failure)
        torch.testing.assert_close(test["label_pred"], reference["label_pred"])
        torch.testing.assert_close(test["bbox_pred"], reference["bbox_pred"])

    def test_the_samples_of_a_batch_pair_apart(self) -> None:
        """Test that proposals pair within their sample when the outputs have a batch axis.

        Input: two samples of three proposals with the same labels, scores and centres but
            other sizes, proposal 2 scoring 0.05, and a tested run reordered sample by sample.
        Expected: proposals 0 and 1 of each sample pair within their sample; proposal 2
            is not compared.
        Check: the difference of the pairing and the paired sizes.
        """
        pairing = ProposalPairing(
            labels="query_labels",
            scores="score",
            centers="center",
            outputs=("dim",),
            max_center_distance=0.01,
            min_score=0.1,
        )
        reference = {
            "query_labels": torch.tensor([[0, 1, 1], [0, 1, 1]]),
            "score": torch.tensor([[0.8, 0.7, 0.05], [0.8, 0.7, 0.05]]),
            "center": torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]).expand(2, 2, 3),
            "dim": torch.arange(18, dtype=torch.float32).reshape(2, 3, 3),
        }
        test = {
            name: torch.stack([output[0][..., [2, 1, 0]], output[1][..., [1, 2, 0]]])
            for name, output in reference.items()
        }
        difference, reference, test = pairing.pair(reference, test)
        self.assertEqual(difference, OutputDifference("proposals", (4,), 0.0, 0.0, None))
        self.assertEqual(test["dim"].shape, (3, 4))
        torch.testing.assert_close(test["dim"], reference["dim"])

    def test_a_nan_score_is_compared(self) -> None:
        """Test that a proposal whose score is NaN is compared, whatever the other run scores.

        Input: the tested run with the score of proposal 4 (0.02 in the reference) NaN.
        Expected: four proposals compared, the last pair holding the NaN.
        Check: the difference of the pairing and the paired scores of the tested run.
        """
        test = {name: output.clone() for name, output in self.reference.items()}
        test["score"][4] = float("nan")
        difference, reference, test = self.pairing.pair(self.reference, test)
        self.assertEqual(difference.shape, (4,))
        self.assertTrue(test["score"][3].isnan())

    def test_the_paired_outputs_are_the_named_ones_then_the_others_once(self) -> None:
        """Test that an output named twice is put in the order of the pairs once.

        Input: a pairing whose centres are its scores and whose other outputs repeat them.
        Expected: labels, then scores, then the one other output.
        Check: ``paired_outputs``.
        """
        pairing = ProposalPairing(
            labels="labels",
            scores="z",
            centers="z",
            outputs=("z", "dim"),
            max_center_distance=0.01,
            min_score=0.1,
        )
        self.assertEqual(pairing.paired_outputs, ("labels", "z", "dim"))


if __name__ == "__main__":
    unittest.main()
