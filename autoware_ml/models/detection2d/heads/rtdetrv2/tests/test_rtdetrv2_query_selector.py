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

from jaxtyping import Float
import torch
from torch import Tensor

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
        num_queries: int = NUM_QUERIES,
    ) -> RTDETRv2QuerySelector:
        """Build a small seeded query selection over three levels.

        Args:
            eval_spatial_size: Input size whose anchors are cached, or None for no cache.
            num_queries: Number of queries selected from the memory tokens.

        Returns:
            The query selection, built after seeding the global generator with 0.
        """
        torch.manual_seed(0)
        return RTDETRv2QuerySelector(
            num_classes=NUM_CLASSES,
            hidden_dim=HIDDEN_DIM,
            num_queries=num_queries,
            feat_strides=STRIDES,
            eval_spatial_size=eval_spatial_size,
            anchor_border_margin=0.01,
        )

    @staticmethod
    def _memory(
        height: int = HEIGHT, width: int = WIDTH
    ) -> tuple[Float[Tensor, "batch_size num_tokens hidden_dim"], list[list[int]]]:
        """Build the random memory of two images of an input of the given size.

        Args:
            height: Input height.
            width: Input width.

        Returns:
            The seeded memory tokens of every level of ``STRIDES``, and the level sizes.
        """
        spatial_shapes = [[height // s, width // s] for s in STRIDES]
        num_tokens = sum(level_height * level_width for level_height, level_width in spatial_shapes)
        generator = torch.Generator().manual_seed(1)
        return torch.randn(2, num_tokens, HIDDEN_DIM, generator=generator), spatial_shapes

    def test_cached_anchors_are_used_for_level_sizes_of_any_sequence_type(self) -> None:
        """Test that the cache is used whether the level sizes come as lists or tuples.

        Input: a query selection cached for 64 x 96 whose cached anchors are replaced by a
        marker, run at inference on the same memory with the level sizes as a list of lists
        and as a tuple of tuples.
        Expected: both use the marker, so they select the same boxes.
        Check: the query selection boxes of both calls.
        """
        query_selector = self._query_selector().eval()
        memory, spatial_shapes = self._memory()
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

    def test_cached_anchors_are_used_at_their_size_only(self) -> None:
        """Test that the cached anchors are used at their size only.

        Input: a query selection cached for 64 x 96 whose cached anchors are replaced by a
        marker, next to one without cache, both run at inference on the memory of a 64 x 96
        and of a 96 x 64 input.
        Expected: at 64 x 96 the marker changes the boxes; at 96 x 64 the anchors are
        generated, so both query selections agree.
        Check: the query selection boxes of both at both sizes.
        """
        cached = self._query_selector().eval()
        uncached = self._query_selector(eval_spatial_size=None).eval()
        uncached.load_state_dict(cached.state_dict())
        with torch.no_grad():
            cached.anchors.fill_(0.0)
            for height, width, expect_equal in ((HEIGHT, WIDTH, False), (WIDTH, HEIGHT, True)):
                with self.subTest(size=(height, width)):
                    memory, spatial_shapes = self._memory(height, width)

                    cached_boxes = cached(memory, spatial_shapes).encoder_bbox_preds
                    uncached_boxes = uncached(memory, spatial_shapes).encoder_bbox_preds

                    self.assertEqual(torch.allclose(cached_boxes, uncached_boxes), expect_equal)

    def test_border_tokens_are_zeroed_and_can_still_be_selected(self) -> None:
        """Test that the border tokens are zeroed for the query selection and can be selected.

        Input: the memory of a 32 x 512 input, whose finest level of 4 x 64 tokens has 8
            tokens centered within the anchor margin of the left and right border, and 336
            tokens in all; 320 queries, so the border tokens are selected. The same memory with
            those tokens changed.
        Expected: the change does not reach the query selection, since the border tokens are
            zeroed; and 8 selected boxes per image are the all-ones box of a masked anchor,
            since the border tokens are not excluded from the top-k, as in the official code.
        Check: the query selection outputs of both memories, and the count of all-ones boxes.
        """
        query_selector = self._query_selector(eval_spatial_size=None, num_queries=320).train()
        memory, spatial_shapes = self._memory(32, 512)
        finest_width = spatial_shapes[0][1]
        border_tokens = [
            row * finest_width + column
            for row in range(spatial_shapes[0][0])
            for column in (0, finest_width - 1)
        ]
        changed = memory.clone()
        changed[:, border_tokens] += 1.0

        with torch.no_grad():
            selection = query_selector(memory, spatial_shapes)
            selection_changed = query_selector(changed, spatial_shapes)

        torch.testing.assert_close(
            selection_changed.encoder_cls_scores, selection.encoder_cls_scores, rtol=0, atol=0
        )
        torch.testing.assert_close(
            selection_changed.encoder_bbox_preds, selection.encoder_bbox_preds, rtol=0, atol=0
        )
        border_boxes = (selection.encoder_bbox_preds == 1.0).all(-1).sum(-1)
        self.assertEqual(border_boxes.tolist(), [8, 8])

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
