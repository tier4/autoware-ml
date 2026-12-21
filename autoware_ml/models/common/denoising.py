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

"""Layout of the denoising queries that the query-based detectors build from the ground truth."""

from __future__ import annotations

from dataclasses import dataclass

from jaxtyping import Bool, Int64
import torch


@dataclass(frozen=True)
class DenoisingLayout:
    """Where the denoising queries of a batch sit and which ground truth box each one copies.

    The queries of a sample are split into ``num_groups`` groups. A group holds one positive
    per box slot and, with negatives, one negative per box slot after the positives. Every
    sample has the same number of queries; the ones of an empty box slot are not valid.

    The layout says where a query sits, not what it is trained on: the noise and the targets
    are the model's.

    Attributes:
        valid_masks: Box slots that hold a ground truth box.
        num_groups: Number of groups.
        with_negatives: Whether every positive has a negative twin.
    """

    valid_masks: Bool[torch.Tensor, "batch_size num_boxes"]
    num_groups: int
    with_negatives: bool

    @property
    def num_boxes(self) -> int:
        """Number of box slots of every sample."""
        return self.valid_masks.shape[1]

    @property
    def group_size(self) -> int:
        """Number of queries of every group."""
        return self.num_boxes * (2 if self.with_negatives else 1)

    @property
    def num_queries(self) -> int:
        """Number of denoising queries of every sample."""
        return self.num_groups * self.group_size

    @property
    def box_indices(self) -> Int64[torch.Tensor, " num_queries"]:
        """Box slot that every query copies."""
        queries = torch.arange(self.num_queries, device=self.valid_masks.device)
        return queries % self.num_boxes

    @property
    def negative_masks(self) -> Bool[torch.Tensor, " num_queries"]:
        """Queries that are negatives."""
        queries = torch.arange(self.num_queries, device=self.valid_masks.device)
        return queries % self.group_size >= self.num_boxes

    @property
    def query_valid_masks(self) -> Bool[torch.Tensor, "batch_size num_queries"]:
        """Queries that copy a ground truth box, positives and negatives."""
        return self.valid_masks[:, self.box_indices]

    @property
    def positive_masks(self) -> Bool[torch.Tensor, "batch_size num_queries"]:
        """Queries in the positive slot of a ground truth box.

        A model can still train such a query as background once it is noised, as StreamPETR
        does with the ones it moves far from their box.
        """
        return self.query_valid_masks & ~self.negative_masks
