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

"""Unit tests for the query selection of the RT-DETRv2 head."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.detection2d.heads.rtdetrv2.query_selector import RTDETRv2QuerySelector

NUM_CLASSES = 4
HIDDEN_DIM = 32
NUM_QUERIES = 12
STRIDES = (8, 16, 32)
# A non-square input: 8 x 12, 4 x 6 and 2 x 3 tokens.
HEIGHT, WIDTH = 64, 96


class TestRTDETRv2QuerySelector(unittest.TestCase):
    """The anchors and the anchor cache of the RT-DETRv2 query selection."""

    @staticmethod
    def _query_selector(
        eval_spatial_size: tuple[int, int] | None = (HEIGHT, WIDTH),
    ) -> RTDETRv2QuerySelector:
        """Build a small seeded query selection over three levels.

        Args:
            eval_spatial_size: Input size whose anchors are cached, or None for no cache.

        Returns:
            The query selection, built after seeding the global generator with 0.
        """
        torch.manual_seed(0)
        return RTDETRv2QuerySelector(
            num_classes=NUM_CLASSES,
            hidden_dim=HIDDEN_DIM,
            num_queries=NUM_QUERIES,
            feat_strides=STRIDES,
            eval_spatial_size=eval_spatial_size,
        )

    def test_cached_anchors_are_used_for_level_sizes_of_any_sequence_type(self) -> None:
        """Test that the cache is used whether the level sizes come as lists or tuples.

        Input: a query selection cached for 64 x 96 whose cached anchors are replaced by a
        marker, run at inference on the same memory with the level sizes as a list of lists
        and as a tuple of tuples.
        Expected: both use the marker, so they select the same boxes.
        Check: the query selection boxes of both calls.
        """
        query_selector = self._query_selector().eval()
        spatial_shapes = [[HEIGHT // s, WIDTH // s] for s in STRIDES]
        num_tokens = sum(height * width for height, width in spatial_shapes)
        memory = torch.randn(2, num_tokens, HIDDEN_DIM, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            query_selector.anchors.fill_(0.0)

            as_lists = query_selector(memory, spatial_shapes)
            as_tuples = query_selector(memory, tuple(tuple(shape) for shape in spatial_shapes))

        torch.testing.assert_close(
            as_tuples.encoder_bbox_preds, as_lists.encoder_bbox_preds, rtol=0, atol=0
        )
        torch.testing.assert_close(
            as_lists.encoder_bbox_preds, torch.full_like(as_lists.encoder_bbox_preds, 0.5)
        )

    def test_rejects_an_eval_spatial_size_not_a_multiple_of_every_stride(self) -> None:
        """Test that an eval_spatial_size some stride does not divide is refused.

        Input: strides 8, 16 and 32, with ``eval_spatial_size`` 1000 x 1000 and 640 x 650,
            which 16 and 32 do not divide; the encoder gives 63 x 63 and 32 x 32 levels at
            1000, while the cache would hold 62 x 62 and 31 x 31.
        Expected: each refused at construction, naming the strides, instead of a cache that
            never matches.
        Check: the ValueError and its message.
        """
        for size in ((1000, 1000), (640, 650)):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, r"multiple of every stride \[8, 16, 32\]"),
            ):
                self._query_selector(eval_spatial_size=size)

    def test_anchors_sit_on_the_token_centers(self) -> None:
        """Test that the anchors sit on the token centers.

        Input: the anchors of a single 2 x 3 level.
        Expected: token k, at row k // 3 and column k % 3, is centered on
        ((column + 0.5) / 3, (row + 0.5) / 2) with size 0.05. None is within 0.01 of the
        border, so all are valid and finite.
        Check: the sigmoid of the anchors and the mask.
        """
        anchors, valid_mask = RTDETRv2QuerySelector._generate_anchors([[2, 3]], border_margin=0.01)

        expected = torch.tensor(
            [[(col + 0.5) / 3, (row + 0.5) / 2, 0.05, 0.05] for row in range(2) for col in range(3)]
        )
        torch.testing.assert_close(torch.sigmoid(anchors[0]), expected)
        self.assertTrue(valid_mask.all())

    def test_anchors_near_the_border_are_masked_out(self) -> None:
        """Test that the anchors near the border are masked out.

        Input: the anchors of a 1 x 60 level, whose first token is centered at x = 0.5 / 60.
        Expected: that token is within 0.01 of the border, so it is masked and its anchor is
        +inf; its neighbor is valid.
        Check: the mask and the anchors of the first two tokens.
        """
        anchors, valid_mask = RTDETRv2QuerySelector._generate_anchors([[1, 60]], border_margin=0.01)

        self.assertEqual(valid_mask[0, :2, 0].tolist(), [False, True])
        self.assertTrue(torch.isinf(anchors[0, 0]).all())
        self.assertTrue(torch.isfinite(anchors[0, 1]).all())


if __name__ == "__main__":
    unittest.main()
