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

"""Unit tests for the layout of the denoising queries."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.common.denoising import DenoisingLayout


class TestDenoisingLayout(unittest.TestCase):
    """Check which box slot every denoising query copies and which queries are valid."""

    def setUp(self) -> None:
        """Build the valid box slots of a sample with two boxes and a sample with one."""
        self.valid_masks = torch.tensor([[True, True, False], [True, False, False]])

    def test_positives_only_layout_repeats_the_box_slots_per_group(self) -> None:
        """Test that every group holds one positive per box slot.

        Input: three box slots, two groups, no negatives.
        Expected: six queries that copy the slots 0, 1, 2 twice, all positives where the slot
            holds a box.
        Check: the sizes, the box indices and the three masks.
        """
        layout = DenoisingLayout(self.valid_masks, num_groups=2, with_negatives=False)

        self.assertEqual((layout.group_size, layout.num_queries), (3, 6))
        self.assertEqual(layout.box_indices.tolist(), [0, 1, 2, 0, 1, 2])
        self.assertFalse(layout.negative_masks.any())
        expected = self.valid_masks.repeat(1, 2)
        self.assertTrue(torch.equal(layout.query_valid_masks, expected))
        self.assertTrue(torch.equal(layout.positive_masks, expected))

    def test_layout_with_negatives_puts_them_after_the_positives_of_their_group(self) -> None:
        """Test that a group holds its positives and then one negative per box slot.

        Input: three box slots, two groups, with negatives.
        Expected: twelve queries; in every group the first three are positives and the last
            three negatives of the slots 0, 1, 2.
        Check: the sizes, the box indices and the three masks.
        """
        layout = DenoisingLayout(self.valid_masks, num_groups=2, with_negatives=True)

        self.assertEqual((layout.group_size, layout.num_queries), (6, 12))
        self.assertEqual(layout.box_indices.tolist(), [0, 1, 2] * 4)
        self.assertEqual(layout.negative_masks.tolist(), ([False] * 3 + [True] * 3) * 2)
        self.assertTrue(torch.equal(layout.query_valid_masks, self.valid_masks.repeat(1, 4)))
        self.assertEqual(
            layout.positive_masks.tolist(),
            [
                [True, True, False, False, False, False] * 2,
                [True, False, False, False, False, False] * 2,
            ],
        )

    def test_layout_without_box_slots_has_no_query(self) -> None:
        """Test that a batch without box slots gets an empty layout.

        Input: two samples and zero box slots, three groups, with negatives.
        Expected: no query, and masks with zero queries per sample.
        Check: the query count and the shapes of the indices and the masks.
        """
        layout = DenoisingLayout(
            torch.zeros(2, 0, dtype=torch.bool), num_groups=3, with_negatives=True
        )

        self.assertEqual(layout.num_queries, 0)
        self.assertEqual(layout.box_indices.shape, (0,))
        self.assertEqual(layout.query_valid_masks.shape, (2, 0))
        self.assertEqual(layout.positive_masks.shape, (2, 0))
