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

"""Unit tests for the 2D detection head output dataclasses."""

from __future__ import annotations

import unittest

from pydantic import ValidationError
import torch

from autoware_ml.dataclasses.models.detection2d.head_outputs import (
    FocalHead2DOutputs,
    RTDETRv2DenoisingOutputs,
    RTDETRv2HeadOutputs,
)


class TestFocalHead2DOutputs(unittest.TestCase):
    """Unit tests for the dense outputs of the auxiliary 2D head."""

    def setUp(self) -> None:
        """Build the outputs of 4 images of 6 tokens on a 2 x 3 grid and 3 classes."""
        self.outputs = self.build()

    def build(
        self,
        num_tokens_of_boxes: int = 6,
        feature_height: int = 2,
        feature_width: int = 3,
        heatmap_channels: int = 3,
    ) -> FocalHead2DOutputs:
        """The outputs of 4 images of 6 tokens, with one field changed from the valid ones."""
        return FocalHead2DOutputs(
            cls_scores=torch.zeros(4, 6, 3),
            bbox_preds=torch.zeros(4, num_tokens_of_boxes, 4),
            centers_2d=torch.zeros(4, 6, 2),
            heatmap=torch.zeros(4, 6, heatmap_channels),
            feature_height=feature_height,
            feature_width=feature_width,
            image_height=96,
            image_width=160,
        )

    def test_the_heatmap_must_have_one_channel_per_class(self) -> None:
        """Test that a heatmap with other channels than the classes is refused.

        Input: 2D head outputs of 3 classes with a one-channel heatmap.
        Expected: the heatmap channels are weighted by the annotated class mask of the sample,
        one per class, so a heatmap of other channels is rejected when the outputs are built.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            self.build(heatmap_channels=1)

    def test_the_token_grid_must_hold_the_tokens(self) -> None:
        """Test that outputs whose token grid does not hold the tokens are refused.

        Input: 2D head outputs of 6 tokens per image with a 2 x 2 token grid.
        Expected: the heatmap targets are drawn on the grid, one cell per token, so a grid of
        another size is rejected when the outputs are built.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            self.build(feature_width=2)

    def test_every_prediction_covers_the_same_tokens(self) -> None:
        """Test that outputs whose predictions cover other tokens are refused.

        Input: 2D head outputs whose boxes cover 5 tokens of every image while the logits,
        centers and heatmap cover 6.
        Expected: the predictions of a token are read at the same index of every tensor, so
        outputs covering other tokens are rejected when they are built.
        Check: a ValidationError is raised.
        """
        with self.assertRaises(ValidationError):
            self.build(num_tokens_of_boxes=5)


class TestRTDETRv2HeadOutputs(unittest.TestCase):
    """Unit tests for the outputs of the RT-DETRv2 decoder."""

    def build(
        self,
        box_shape: tuple[int, ...] = (2, 4, 5, 4),
        encoder_cls_shape: tuple[int, ...] | None = (4, 5, 3),
        encoder_bbox_shape: tuple[int, ...] = (4, 5, 4),
        denoising_cls_shape: tuple[int, ...] = (2, 4, 6, 3),
        denoising_bbox_shape: tuple[int, ...] = (2, 4, 6, 4),
        num_positive_images: int = 4,
    ) -> RTDETRv2HeadOutputs:
        """Build the outputs of 2 layers, 4 images, 5 queries, 3 classes and 6 denoising queries.

        The logits of every layer are ``(2, 4, 5, 3)``; the other tensors take the given shapes.

        Args:
            box_shape: Shape of the boxes of every layer.
            encoder_cls_shape: Shape of the query selection logits, None to leave them out.
            encoder_bbox_shape: Shape of the query selection boxes.
            denoising_cls_shape: Shape of the denoising logits.
            denoising_bbox_shape: Shape of the denoising boxes.
            num_positive_images: Image count of the denoising positive indices.

        Returns:
            The outputs; the defaults give valid ones.
        """
        denoising = RTDETRv2DenoisingOutputs(
            cls_scores=torch.zeros(denoising_cls_shape),
            bbox_preds=torch.zeros(denoising_bbox_shape),
            positive_indices=tuple(torch.tensor([0, 3]) for _ in range(num_positive_images)),
            num_groups=1,
        )
        return RTDETRv2HeadOutputs(
            all_cls_scores=torch.zeros(2, 4, 5, 3),
            all_bbox_preds=torch.zeros(box_shape),
            encoder_cls_scores=(
                torch.zeros(encoder_cls_shape) if encoder_cls_shape is not None else None
            ),
            encoder_bbox_preds=torch.zeros(encoder_bbox_shape),
            denoising=denoising,
        )

    def test_valid_outputs_are_accepted(self) -> None:
        """Test that consistent RT-DETRv2 outputs are accepted.

        Input: outputs whose predictions describe the same layers, images, queries and
        classes.
        Expected: built without error.
        Check: the stored denoising group count.
        """
        self.assertEqual(self.build().denoising.num_groups, 1)

    def test_inconsistent_predictions_are_refused(self) -> None:
        """Test that inconsistent RT-DETRv2 predictions are refused.

        Input: outputs of 2 layers, 4 images, 5 queries and 3 classes, each with one field
            that does not fit, as the case names say: of the matching predictions, the query
            selection and the denoising predictions.
        Expected: the predictions of a query are read at the same index of every tensor, so
            each is rejected when the outputs are built.
        Check: a ValidationError is raised for each.
        """
        cases = (
            ("boxes of 4 queries", lambda: self.build(box_shape=(2, 4, 4, 4))),
            ("query selection boxes without logits", lambda: self.build(encoder_cls_shape=None)),
            (
                "query selection logits of 2 classes",
                lambda: self.build(encoder_cls_shape=(4, 5, 2)),
            ),
            (
                "query selection boxes of 4 queries",
                lambda: self.build(encoder_bbox_shape=(4, 4, 4)),
            ),
            ("denoising boxes of 7 queries", lambda: self.build(denoising_bbox_shape=(2, 4, 7, 4))),
            (
                "denoising of 1 layer",
                lambda: self.build(
                    denoising_cls_shape=(1, 4, 6, 3), denoising_bbox_shape=(1, 4, 6, 4)
                ),
            ),
            (
                "denoising of 3 images",
                lambda: self.build(
                    denoising_cls_shape=(2, 3, 6, 3),
                    denoising_bbox_shape=(2, 3, 6, 4),
                    num_positive_images=3,
                ),
            ),
            ("denoising logits of 2 classes", lambda: self.build(denoising_cls_shape=(2, 4, 6, 2))),
            ("positives of 3 images", lambda: self.build(num_positive_images=3)),
        )
        for name, build in cases:
            with self.subTest(case=name), self.assertRaises(ValidationError):
                build()
