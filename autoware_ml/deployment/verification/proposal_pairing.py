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

"""Pairing of the proposals that two runs of a graph return in different orders.

A graph that selects proposals with ``torch.topk(..., sorted=False)`` returns them in an order
each backend chooses. :class:`ProposalPairing` pairs the proposals of two runs by label and
centre and puts its proposal outputs in the order of the pairs, so that they can be compared
element-wise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

from jaxtyping import Float64, Int64, Shaped
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import linear_sum_assignment
import torch

from autoware_ml.deployment.graphs import GraphTensor
from autoware_ml.deployment.verification.output_comparison import OutputDifference


class ProposalPairing(BaseModel):
    """How the proposals of one graph are paired between two runs.

    A proposal output holds one proposal per element of its last axis, after the leading
    axes of ``labels``. Two proposals pair when they have the same label and their centres
    are at most ``max_center_distance`` apart; of the pairings with the most pairs, the one
    whose centres are closest in total is taken. A proposal that scores less than
    ``min_score`` in its run need not pair, and a pair of two such proposals is not compared.

    Attributes:
        labels: The output of the class of each proposal.
        scores: The output of the score of each proposal.
        centers: The output of the centre of each proposal.
        center_rows: The rows of ``centers``, the axes between its leading axes and its
            proposal axis flattened, that hold the centre. Every row when unset.
        outputs: The graph's other proposal outputs.
        max_center_distance: Largest distance between the centres of two paired proposals,
            in the units of ``centers``.
        min_score: Smallest score of a proposal that has to pair.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    labels: str
    scores: str
    centers: str
    center_rows: tuple[int, ...] | None = None
    outputs: tuple[str, ...] = ()
    max_center_distance: float = Field(gt=0, allow_inf_nan=False)
    min_score: float = Field(ge=0, allow_inf_nan=False)

    @property
    def paired_outputs(self) -> tuple[str, ...]:
        """The outputs put in the order of the pairs: the three named ones, then ``outputs``."""
        return tuple(dict.fromkeys((self.labels, self.scores, self.centers, *self.outputs)))

    def pair(
        self, reference: Mapping[str, GraphTensor], test: Mapping[str, GraphTensor]
    ) -> tuple[OutputDifference, dict[str, GraphTensor], dict[str, GraphTensor]]:
        """Pair the proposals of two runs and put the proposal outputs in the order of the pairs.

        Args:
            reference: The outputs of the reference run, by name.
            test: The outputs of the tested run, under the same names, on any device.

        Returns:
            The difference of the pairing, named ``proposals``. Its elements are the
            proposals that have to pair or are compared, and its ``max_diff`` and
            ``mean_diff`` the share of them that has no partner. Then the outputs of both
            runs, each proposal output holding along its last axis the pairs that are
            compared, on the device of the reference.
        """
        device = reference[self.labels].device
        test = {name: tensor.to(device) for name, tensor in test.items()}
        batch_ndim = reference[self.labels].dim() - 1
        num_rows = math.prod(reference[self.labels].shape[:-1])
        reference_labels, reference_scores, reference_centers = self._keys(reference, num_rows)
        test_labels, test_scores, test_centers = self._keys(test, num_rows)

        reference_indices, test_indices = [], []
        num_compared = num_reference_unpaired = num_test_unpaired = 0
        for row in range(num_rows):
            rows, cols = self._match(
                reference_labels[row], reference_centers[row], test_labels[row], test_centers[row]
            )
            # A NaN score has to pair, so that it fails.
            reference_unpaired = ~(reference_scores[row] < self.min_score)
            test_unpaired = ~(test_scores[row] < self.min_score)
            compared = reference_unpaired[rows] | test_unpaired[cols]
            reference_indices.append(rows[compared])
            test_indices.append(cols[compared])
            reference_unpaired[rows] = False
            test_unpaired[cols] = False
            num_compared += int(compared.sum())
            num_reference_unpaired += int(reference_unpaired.sum())
            num_test_unpaired += int(test_unpaired.sum())

        paired_reference, paired_test = dict(reference), dict(test)
        for name in self.paired_outputs:
            paired_reference[name] = self._gather(reference[name], batch_ndim, reference_indices)
            paired_test[name] = self._gather(test[name], batch_ndim, test_indices)

        num_unpaired = num_reference_unpaired + num_test_unpaired
        num_proposals = num_compared + num_unpaired
        share = num_unpaired / num_proposals if num_proposals else 0.0
        failure = None
        if num_unpaired:
            failure = (
                f"proposals: {num_reference_unpaired} of the reference and {num_test_unpaired} "
                f"of the tested run score at least {self.min_score} and have no partner of the "
                f"same label within {self.max_center_distance} of their centre"
            )
        difference = OutputDifference("proposals", (num_proposals,), share, share, failure)
        return difference, paired_reference, paired_test

    def _keys(
        self, outputs: Mapping[str, GraphTensor], num_rows: int
    ) -> tuple[
        Shaped[torch.Tensor, "num_rows num_proposals"],
        Float64[torch.Tensor, "num_rows num_proposals"],
        Float64[torch.Tensor, "num_rows num_proposals num_center_rows"],
    ]:
        """Read the labels, the scores and the centres of the proposals of one run.

        Args:
            outputs: The outputs of the run, by name.
            num_rows: The number of elements of the leading axes of ``labels``.

        Returns:
            The labels, the scores and the centres, one row per element of the leading axes.
        """
        labels = outputs[self.labels]
        scores = outputs[self.scores].double()
        centers = outputs[self.centers].double().reshape(num_rows, -1, labels.shape[-1])
        if self.center_rows is not None:
            centers = centers[:, list(self.center_rows)]
        return (
            labels.reshape(num_rows, -1),
            scores.reshape(num_rows, -1),
            centers.transpose(1, 2),
        )

    def _match(
        self,
        reference_labels: Shaped[torch.Tensor, " num_reference"],
        reference_centers: Float64[torch.Tensor, "num_reference num_center_rows"],
        test_labels: Shaped[torch.Tensor, " num_test"],
        test_centers: Float64[torch.Tensor, "num_test num_center_rows"],
    ) -> tuple[Int64[torch.Tensor, " num_pairs"], Int64[torch.Tensor, " num_pairs"]]:
        """Pair the proposals of one row of two runs.

        Args:
            reference_labels: The labels of the reference run.
            reference_centers: The centres of the reference run.
            test_labels: The labels of the tested run.
            test_centers: The centres of the tested run.

        Returns:
            The index of each pair's proposal in the reference run and in the tested run.
        """
        distance = torch.cdist(
            reference_centers, test_centers, compute_mode="donot_use_mm_for_euclid_dist"
        )
        valid = (reference_labels[:, None] == test_labels[None, :]) & (
            distance <= self.max_center_distance
        )
        # More than every valid pair together, so the assignment pairs as many as it can.
        invalid_cost = (min(distance.shape) + 1) * self.max_center_distance
        cost = torch.where(valid, distance, invalid_cost)
        rows, cols = linear_sum_assignment(cost.cpu().numpy())
        rows = torch.as_tensor(rows, device=distance.device)
        cols = torch.as_tensor(cols, device=distance.device)
        paired = valid[rows, cols]
        return rows[paired], cols[paired]

    @staticmethod
    def _gather(
        output: GraphTensor,
        batch_ndim: int,
        indices: Sequence[Int64[torch.Tensor, " num_pairs"]],
    ) -> GraphTensor:
        """Take the paired proposals of one output of one run.

        Args:
            output: The output, its proposals along the last axis.
            batch_ndim: The number of leading axes of the labels.
            indices: The proposals to take, one tensor per element of the leading axes.

        Returns:
            The output without its leading axes, the proposals of every row one after the
            other along its last axis.
        """
        rows = output.reshape(len(indices), -1, output.shape[-1])
        pairs = torch.cat([rows[row][:, index] for row, index in enumerate(indices)], dim=-1)
        return pairs.reshape(*output.shape[batch_ndim:-1], -1)
