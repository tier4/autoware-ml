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

"""Unit tests for the RT-DETRv2 transformer decoder."""

from __future__ import annotations

from collections import Counter
import unittest

from jaxtyping import Float, Int32
import torch
from torch import Tensor

from autoware_ml.dataclasses.models.detection2d.head_outputs import (
    RTDETRv2DenoisingOutputs,
    RTDETRv2HeadOutputs,
)
from autoware_ml.models.detection2d.heads.rtdetrv2_decoder import RTDETRv2Decoder

NUM_CLASSES = 4
HIDDEN_DIM = 32
NUM_QUERIES = 12
STRIDES = (8, 16, 32)
# A non-square input: 8 x 12, 4 x 6 and 2 x 3 tokens.
HEIGHT, WIDTH = 64, 96


class TestRTDETRv2Decoder(unittest.TestCase):
    """The query selection, decoder layers and outputs of the RT-DETRv2 decoder."""

    @staticmethod
    def _decoder(
        feat_strides: tuple[int, ...] = STRIDES,
        num_denoising: int = 12,
        eval_spatial_size: tuple[int, int] | None = (HEIGHT, WIDTH),
        eval_idx: int = -1,
    ) -> RTDETRv2Decoder:
        """Build a small seeded decoder of 3 layers over three 32-channel levels.

        Args:
            feat_strides: Stride of each encoder output level.
            num_denoising: Target number of positive denoising queries; 0 disables them.
            eval_spatial_size: Input size whose anchors are cached, or None for no cache.
            eval_idx: Decoder layer whose prediction inference returns.

        Returns:
            The decoder, built after seeding the global generator with 0.
        """
        torch.manual_seed(0)
        return RTDETRv2Decoder(
            num_classes=NUM_CLASSES,
            hidden_dim=HIDDEN_DIM,
            num_queries=NUM_QUERIES,
            feat_channels=(HIDDEN_DIM,) * 3,
            feat_strides=feat_strides,
            num_heads=4,
            num_layers=3,
            dim_feedforward=64,
            num_denoising=num_denoising,
            eval_spatial_size=eval_spatial_size,
            eval_idx=eval_idx,
        )

    @staticmethod
    def _perturbed_decoder() -> RTDETRv2Decoder:
        """Build the test decoder with every parameter shifted by seeded noise.

        The noise keeps the box heads away from their zero initialization, so the outputs and
        losses do not reduce to the anchors.

        Returns:
            The decoder, with the noise of a generator seeded with 4.
        """
        decoder = TestRTDETRv2Decoder._decoder()
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for _, parameter in sorted(decoder.named_parameters()):
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
        return decoder

    @staticmethod
    def _feats(
        height: int = HEIGHT, width: int = WIDTH, batch_size: int = 2
    ) -> list[Float[Tensor, "batch_size channels level_height level_width"]]:
        """Build random encoder outputs of an input of the given size.

        Args:
            height: Input height.
            width: Input width.
            batch_size: Number of images.

        Returns:
            One seeded feature map per level of ``STRIDES``.
        """
        generator = torch.Generator().manual_seed(1)
        return [
            torch.randn(batch_size, HIDDEN_DIM, height // s, width // s, generator=generator)
            for s in STRIDES
        ]

    @staticmethod
    def _ground_truth(
        box_counts: tuple[int, ...] = (3, 1),
    ) -> tuple[
        Int32[Tensor, "batch_size max_num_boxes"],
        Float[Tensor, "batch_size max_num_boxes 4"],
        Int32[Tensor, " batch_size"],
    ]:
        """Build labels and normalized (cx, cy, w, h) boxes of images with the given box counts.

        Padded as the ground truth is collated: two rows past the largest count, labels -1 and
        zero boxes past the valid count of each image.

        Args:
            box_counts: Number of boxes of every image.

        Returns:
            The padded labels and boxes, and the valid box count of every image.
        """
        generator = torch.Generator().manual_seed(2)
        width = max(box_counts) + 2
        labels = torch.full((len(box_counts), width), -1, dtype=torch.int32)
        boxes = torch.zeros(len(box_counts), width, 4)
        for image, count in enumerate(box_counts):
            labels[image, :count] = torch.randint(0, NUM_CLASSES, (count,), generator=generator)
            boxes[image, :count] = torch.rand(count, 4, generator=generator) * torch.tensor(
                [0.5, 0.5, 0.2, 0.2]
            ) + torch.tensor([0.25, 0.25, 0.05, 0.05])
        return labels, boxes, torch.tensor(box_counts, dtype=torch.int32)

    def test_training_returns_every_layer_the_query_selection_and_the_denoising(self) -> None:
        """Test that training returns every layer, the query selection and the denoising outputs.

        Input: a 3-layer decoder in training, ``num_denoising=12``, two images with 3 and 1 boxes.
        Expected: the logits and boxes of all 3 layers for the 12 matching queries, the query
        selection outputs for the same queries, and 12 // 3 = 4 groups of 6 denoising
        queries; every box is within [0, 1].
        Check: the output shapes, the group count and the box range.
        """
        decoder = self._decoder().train()

        out = decoder(self._feats(), *self._ground_truth())

        self.assertEqual(tuple(out.all_cls_scores.shape), (3, 2, NUM_QUERIES, NUM_CLASSES))
        self.assertEqual(tuple(out.all_bbox_preds.shape), (3, 2, NUM_QUERIES, 4))
        self.assertEqual(tuple(out.encoder_cls_scores.shape), (2, NUM_QUERIES, NUM_CLASSES))
        self.assertEqual(tuple(out.encoder_bbox_preds.shape), (2, NUM_QUERIES, 4))
        self.assertEqual(out.denoising.num_groups, 4)
        self.assertEqual(tuple(out.denoising.cls_scores.shape), (3, 2, 24, NUM_CLASSES))
        self.assertTrue(((out.all_bbox_preds >= 0) & (out.all_bbox_preds <= 1)).all())

    def test_inference_returns_the_eval_idx_layer_of_training(self) -> None:
        """Test that inference returns the eval_idx layer of training.

        Input: a 3-layer decoder with ``eval_idx=1``, and one with ``eval_idx=-2``, which
            counts from the end to the same layer; each run in training with denoising and at
            inference. Its input projection batch norms stay in eval mode in both.
        Expected: inference returns only the second layer, equal to the second layer of
            training. This holds because the denoising queries do not reach the matching
            queries, and the cached anchors equal the generated ones.
        Check: the inference shapes, the absent training outputs, and the predictions
            against the training ones.
        """
        feats = self._feats()
        for eval_idx in (1, -2):
            with self.subTest(eval_idx=eval_idx):
                decoder = self._decoder(eval_idx=eval_idx)
                decoder.train()
                decoder.input_proj.eval()
                with torch.no_grad():
                    trained = decoder(feats, *self._ground_truth())

                    inferred = decoder.eval()(feats)

                self.assertEqual(
                    tuple(inferred.all_cls_scores.shape), (1, 2, NUM_QUERIES, NUM_CLASSES)
                )
                self.assertIsNone(inferred.encoder_cls_scores)
                self.assertIsNone(inferred.denoising)
                torch.testing.assert_close(inferred.all_cls_scores[0], trained.all_cls_scores[1])
                torch.testing.assert_close(inferred.all_bbox_preds[0], trained.all_bbox_preds[1])

    def test_layers_are_called_as_a_module_and_take_a_mask_in_training_only(self) -> None:
        """Test that the decoder layers are called as a module, with a mask in training only.

        Input: a forward hook on the refinement decoder, a run in training with denoising and
            one at inference; then the refinement decoder at inference given a mask.
        Expected: the hook fires on both runs, so the calls go through ``nn.Module.__call__``;
            the mask is refused, since only the denoising queries of training need one.
        Check: the hook count, and the ValueError.
        """
        decoder = self._decoder()
        calls = []
        decoder.decoder.register_forward_hook(lambda *_: calls.append(1))
        feats = self._feats()
        with torch.no_grad():
            decoder.train()(feats, *self._ground_truth())
            decoder.eval()(feats)

        self.assertEqual(len(calls), 2)
        queries = torch.zeros(2, NUM_QUERIES, HIDDEN_DIM)
        boxes = torch.zeros(2, NUM_QUERIES, 4)
        memory, spatial_shapes = decoder._get_encoder_input(feats)
        mask = torch.zeros(NUM_QUERIES, NUM_QUERIES, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "attn_mask"):
            decoder.decoder(queries, boxes, memory, spatial_shapes, attn_mask=mask)

    def test_seeded_outputs_match_the_official_code(self) -> None:
        """Test that a seeded decoder reproduces the outputs of the official code.

        Input: the test decoder with every parameter shifted by seeded noise (so the box heads
            are not zero), the test features and ground truth, and seed 3 for the denoising
            noise, in training and at inference.
        Expected: the logits and boxes of the first two queries of image 0 that
            ``RTDETRTransformerv2`` of lyuwenyu/RT-DETR@df2a96c gives with the same weights:
            the last layer and the query selection in training, the last layer of the
            denoising queries, and the last layer at inference.
        Check: the values against the official ones, to 1e-6.
        """
        decoder = self._perturbed_decoder()
        feats = self._feats()
        with torch.no_grad():
            torch.manual_seed(3)
            trained = decoder.train()(feats, *self._ground_truth())
            inferred = decoder.eval()(feats)

        cases = (
            (
                "training logits",
                trained.all_cls_scores[-1, 0, :2],
                [
                    [-4.7996016, -4.6549006, -4.9368324, -4.4797134],
                    [-5.1255569, -4.4570694, -4.9836483, -3.9506669],
                ],
            ),
            (
                "training boxes",
                trained.all_bbox_preds[-1, 0, :2],
                [
                    [0.5792974, 0.3516926, 0.0331899, 0.0450277],
                    [0.6670545, 0.3481083, 0.0475249, 0.0369810],
                ],
            ),
            (
                "query selection boxes",
                trained.encoder_bbox_preds[0, :2],
                [
                    [0.6225362, 0.3139094, 0.0325410, 0.0504762],
                    [0.6675881, 0.3289750, 0.0388493, 0.0492244],
                ],
            ),
            (
                "denoising boxes",
                trained.denoising.bbox_preds[-1, 0, :2],
                [
                    [0.4627006, 0.6380308, 0.1489206, 0.1730534],
                    [0.2479440, 0.6632856, 0.0355898, 0.2366120],
                ],
            ),
            (
                "inference logits",
                inferred.all_cls_scores[-1, 0, :2],
                [
                    [-5.1895890, -4.7682791, -4.9537826, -3.9880309],
                    [-4.9087868, -4.7967601, -4.8710899, -4.4838457],
                ],
            ),
            (
                "inference boxes",
                inferred.all_bbox_preds[-1, 0, :2],
                [
                    [0.6428399, 0.3600739, 0.0444906, 0.0410250],
                    [0.5581587, 0.3495131, 0.0330064, 0.0462931],
                ],
            ),
        )
        for name, actual, expected in cases:
            with self.subTest(name=name):
                torch.testing.assert_close(actual, torch.tensor(expected), rtol=0, atol=1e-6)

    def test_losses_match_the_official_criterion(self) -> None:
        """Test that the losses reproduce those of the official criterion and matcher.

        Input: the decoder of the official-output test in training on three images with 3, 0
        and 1 boxes, seed 3 for the denoising noise.
        Expected: the 21 weighted losses that ``RTDETRCriterionv2`` with ``HungarianMatcher`` of
        lyuwenyu/RT-DETR@df2a96c gives for the same outputs, with the official config:
        matching costs 2, 5 and 2 with alpha 0.25, varifocal alpha 0.75, loss weights 1, 5
        and 2; the last layer, the two earlier layers, the query selection and the
        denoising queries of the three layers, the image without boxes included.
        Check: the loss names and values, to 1e-6.
        """
        decoder = self._perturbed_decoder().train()
        labels, boxes, counts = self._ground_truth((3, 0, 1))
        torch.manual_seed(3)
        outputs = decoder(self._feats(batch_size=3), labels, boxes, counts)
        official = {
            "loss_bbox": 2.4233813285827637,
            "loss_bbox_aux_0": 2.4118196964263916,
            "loss_bbox_aux_1": 2.485832452774048,
            "loss_bbox_dn_0": 1.0660386085510254,
            "loss_bbox_dn_1": 1.1015515327453613,
            "loss_bbox_dn_2": 0.9288874864578247,
            "loss_bbox_enc_0": 2.366482973098755,
            "loss_giou": 2.808661937713623,
            "loss_giou_aux_0": 2.761441469192505,
            "loss_giou_aux_1": 2.8902928829193115,
            "loss_giou_dn_0": 1.9963700771331787,
            "loss_giou_dn_1": 2.0626866817474365,
            "loss_giou_dn_2": 1.7260380983352661,
            "loss_giou_enc_0": 2.814312696456909,
            "loss_vfl": 0.0005679155583493412,
            "loss_vfl_aux_0": 0.0013266144087538123,
            "loss_vfl_aux_1": 5.8112644182983786e-05,
            "loss_vfl_dn_0": 0.30160215497016907,
            "loss_vfl_dn_1": 0.2684706449508667,
            "loss_vfl_dn_2": 0.467282772064209,
            "loss_vfl_enc_0": 0.003055974142625928,
        }

        losses = decoder.loss(outputs, labels, boxes, counts)

        self.assertEqual(sorted(losses), sorted(official))
        for name, value in official.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(losses[name].item(), value, delta=1e-6)

    def test_loss_rejects_counts_other_than_those_of_forward(self) -> None:
        """Test that the loss refuses box counts the outputs were not built from.

        Input: a decoder in training run with 3 and 1 boxes, scored with the counts 1 and 1,
        and with the counts 3 and 6 on ground truth 5 columns wide.
        Expected: a ValueError naming the image and both counts for the first, and one
        naming the counts and the width for the second, instead of losses that push the
        denoising queries of a dropped box to background while still regressing them to it.
        Check: the raised errors and their messages.
        """
        decoder = self._decoder().train()
        labels, boxes, counts = self._ground_truth((3, 1))
        outputs = decoder(self._feats(), labels, boxes, counts)

        with self.assertRaisesRegex(ValueError, "Image 0 has 12 .* 4 groups, but 1 valid"):
            decoder.loss(outputs, labels, boxes, torch.tensor([1, 1], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, r"\[3, 6\] exceeds the 5 columns"):
            decoder.loss(outputs, labels, boxes, torch.tensor([3, 6], dtype=torch.int32))

    def test_loss_ignores_the_values_of_the_padded_boxes(self) -> None:
        """Test that the padded boxes take no part in the losses, whatever their values.

        Input: the outputs of a decoder in training on three images with 3, 0 and 1 boxes,
        scored once with zero padding and once with NaN padding.
        Expected: the same finite losses, as the background queries of the image without
        boxes gather a padded box.
        Check: every loss of the NaN padding against that of the zero padding, exactly.
        """
        decoder = self._decoder().train()
        labels, boxes, counts = self._ground_truth((3, 0, 1))
        outputs = decoder(self._feats(batch_size=3), labels, boxes, counts)
        nan_boxes = boxes.clone()
        nan_boxes[torch.arange(boxes.shape[1]) >= counts.unsqueeze(1)] = torch.nan

        zero_padded = decoder.loss(outputs, labels, boxes, counts)
        nan_padded = decoder.loss(outputs, labels, nan_boxes, counts)

        for name, value in zero_padded.items():
            with self.subTest(name=name):
                self.assertTrue(torch.isfinite(nan_padded[name]))
                torch.testing.assert_close(nan_padded[name], value, rtol=0, atol=0)

    def test_loss_without_boxes_trains_the_background_only(self) -> None:
        """Test that a batch without boxes gives finite losses that reach every parameter.

        Input: a decoder in training on two images without boxes, once with the padded
        ground truth two columns wide and once with no column at all.
        Expected: the box losses are 0 and the varifocal losses positive, as every score is
        pushed toward 0, and the backward pass gives every parameter a gradient, so ranks with
        and without boxes take part in the same gradient reduction.
        Check: the loss values and the presence of every gradient.
        """
        for width in (2, 0):
            with self.subTest(width=width):
                decoder = self._decoder().train()
                labels = torch.full((2, width), -1, dtype=torch.int32)
                boxes = torch.zeros(2, width, 4)
                counts = torch.zeros(2, dtype=torch.int32)

                losses = decoder.loss(
                    decoder(self._feats(), labels, boxes, counts), labels, boxes, counts
                )
                sum(losses.values()).backward()

                for name, value in losses.items():
                    if name.startswith("loss_vfl"):
                        self.assertGreater(value.item(), 0.0, name)
                    else:
                        self.assertEqual(value.item(), 0.0, name)
                for name, parameter in decoder.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)

    def test_inference_loss_covers_the_returned_layer_only(self) -> None:
        """Test that the loss of inference outputs covers the one layer they hold.

        Input: a decoder at inference, which returns the eval_idx layer only, and the ground
        truth.
        Expected: the three losses of that layer, without suffix, and no others.
        Check: the loss names.
        """
        decoder = self._decoder().eval()
        labels, boxes, counts = self._ground_truth()

        with torch.no_grad():
            losses = decoder.loss(decoder(self._feats()), labels, boxes, counts)

        self.assertEqual(sorted(losses), ["loss_bbox", "loss_giou", "loss_vfl"])

    def test_loss_under_autocast_is_the_float32_loss_of_the_same_outputs(self) -> None:
        """Test that the losses of half-precision outputs are computed in float32.

        Input: the decoder in training under bfloat16 autocast, as training runs it, and the
        same outputs cast to float32.
        Expected: float32 losses equal to those of the float32 copies of the outputs, since the
        matching and the losses cast the outputs before any arithmetic.
        Check: the dtype of every loss and its value against the float32 copies, to 1e-6.
        """
        decoder = self._decoder().train()
        labels, boxes, counts = self._ground_truth()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = decoder(self._feats(), labels, boxes, counts)
            losses = decoder.loss(outputs, labels, boxes, counts)
        denoising = outputs.denoising
        copies = RTDETRv2HeadOutputs(
            all_cls_scores=outputs.all_cls_scores.float(),
            all_bbox_preds=outputs.all_bbox_preds.float(),
            encoder_cls_scores=outputs.encoder_cls_scores.float(),
            encoder_bbox_preds=outputs.encoder_bbox_preds.float(),
            denoising=RTDETRv2DenoisingOutputs(
                cls_scores=denoising.cls_scores.float(),
                bbox_preds=denoising.bbox_preds.float(),
                positive_indices=denoising.positive_indices,
                num_groups=denoising.num_groups,
            ),
        )

        expected = decoder.loss(copies, labels, boxes, counts)

        self.assertEqual(outputs.all_cls_scores.dtype, torch.bfloat16)
        for name, value in losses.items():
            with self.subTest(name=name):
                self.assertEqual(value.dtype, torch.float32)
                self.assertAlmostEqual(value.item(), expected[name].item(), delta=1e-6)

    def test_cached_anchors_are_used_at_their_size_only(self) -> None:
        """Test that the cached anchors are used at their size only.

        Input: a decoder cached for 64 x 96 whose cached anchors are replaced by a marker,
        next to a decoder without cache, both run at 64 x 96 and at 96 x 64.
        Expected: at 64 x 96 the marker changes the prediction; at 96 x 64 the anchors are
        generated, so both decoders agree.
        Check: the predictions of both decoders at both sizes.
        """
        cached = self._decoder().eval()
        plain = self._decoder(eval_spatial_size=None).eval()
        plain.load_state_dict(cached.state_dict())
        with torch.no_grad():
            cached.anchors.fill_(0.0)
            for height, width, same in ((HEIGHT, WIDTH, False), (WIDTH, HEIGHT, True)):
                with self.subTest(size=(height, width)):
                    feats = self._feats(height, width)

                    a = cached(feats).all_bbox_preds
                    b = plain(feats).all_bbox_preds

                    self.assertEqual(torch.allclose(a, b), same)

    def test_cached_anchors_are_used_for_level_sizes_of_any_sequence_type(self) -> None:
        """Test that the cache is used whether the level sizes come as lists or tuples.

        Input: a decoder cached for 64 x 96 whose cached anchors are replaced by a marker, and
        its query selection run at inference on the same memory with the level sizes as a
        list of lists and as a tuple of tuples.
        Expected: both use the marker, so they select the same boxes.
        Check: the query selection boxes of both calls.
        """
        decoder = self._decoder().eval()
        with torch.no_grad():
            decoder.anchors.fill_(0.0)
            memory, spatial_shapes = decoder._get_encoder_input(self._feats())

            as_lists = decoder._select_queries(memory, spatial_shapes)
            as_tuples = decoder._select_queries(
                memory, tuple(tuple(shape) for shape in spatial_shapes)
            )

        torch.testing.assert_close(
            as_tuples.enc_topk_bboxes, as_lists.enc_topk_bboxes, rtol=0, atol=0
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
                self._decoder(eval_spatial_size=size)

    def test_runs_in_bfloat16_with_and_without_the_cached_anchors(self) -> None:
        """Test that a bfloat16 decoder runs wherever its anchors come from.

        Input: a decoder cast to bfloat16 and cached for 64 x 96, run in training with
            denoising at 64 x 96 (generated anchors; the ground truth stays float32, as it is
            collated), and at inference at 64 x 96 (cached anchors) and at 96 x 64 (generated
            anchors).
        Expected: every run returns bfloat16 predictions instead of failing on float32 anchors
            meeting bfloat16 weights.
        Check: the dtype of the predictions.
        """
        decoder = self._decoder().to(torch.bfloat16)
        labels, boxes, counts = self._ground_truth()
        for training, height, width in (
            (True, HEIGHT, WIDTH),
            (False, HEIGHT, WIDTH),
            (False, WIDTH, HEIGHT),
        ):
            with self.subTest(training=training, size=(height, width)):
                decoder.train(training)
                feats = [feat.to(torch.bfloat16) for feat in self._feats(height, width)]

                with torch.no_grad():
                    if training:
                        outputs = decoder(feats, labels, boxes, counts)
                    else:
                        outputs = decoder(feats)

                self.assertEqual(outputs.all_cls_scores.dtype, torch.bfloat16)
                self.assertEqual(outputs.all_bbox_preds.dtype, torch.bfloat16)

    def test_anchors_sit_on_the_token_centers(self) -> None:
        """Test that the anchors sit on the token centers.

        Input: the anchors of a single 2 x 3 level.
        Expected: token k, at row k // 3 and column k % 3, is centered on
        ((column + 0.5) / 3, (row + 0.5) / 2) with size 0.05. None is within 0.01 of the
        border, so all are valid and finite.
        Check: the sigmoid of the anchors and the mask.
        """
        anchors, valid_mask = RTDETRv2Decoder._generate_anchors([[2, 3]], border_margin=0.01)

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
        anchors, valid_mask = RTDETRv2Decoder._generate_anchors([[1, 60]], border_margin=0.01)

        self.assertEqual(valid_mask[0, :2, 0].tolist(), [False, True])
        self.assertTrue(torch.isinf(anchors[0, 0]).all())
        self.assertTrue(torch.isfinite(anchors[0, 1]).all())

    def test_losses_of_a_layer_train_only_its_own_and_the_previous_box_head(self) -> None:
        """Test that the losses of a layer train only its own and the previous box head.

        Input: a decoder in training without denoising, and a loss on the boxes and logits of
        its last layer only.
        Expected: the loss reaches the box heads of the last two layers (look forward twice)
        but not of the first, and the input projection through the memory. The initial
        queries and boxes are detached, so it does not reach the query selection.
        Check: the modules with a nonzero gradient.
        """
        decoder = self._decoder(num_denoising=0).train()

        out = decoder(self._feats())
        (out.all_bbox_preds[-1].sum() + out.all_cls_scores[-1].sum()).backward()

        reached = [
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            for module in (
                *decoder.decoder.dec_bbox_head,
                decoder.input_proj,
                decoder.enc_output,
                decoder.enc_bbox_head,
            )
        ]
        self.assertEqual(reached, [False, True, True, True, False, False])

    def test_gradients_reach_every_parameter_even_without_boxes(self) -> None:
        """Test that gradients reach every parameter, even without boxes.

        Input: a decoder in training with denoising, once for images with boxes and once for
        a batch without any box.
        Expected: a loss on every output reaches every parameter in both cases, so
        distributed ranks with and without boxes update the same parameters.
        Check: every gradient is present.
        """
        for box_counts in ((3, 1), (0, 0)):
            with self.subTest(box_counts=box_counts):
                decoder = self._decoder().train()

                out = decoder(self._feats(), *self._ground_truth(box_counts))
                tensors = [
                    out.all_cls_scores,
                    out.all_bbox_preds,
                    out.encoder_cls_scores,
                    out.encoder_bbox_preds,
                    out.denoising.cls_scores,
                    out.denoising.bbox_preds,
                ]
                sum((t * torch.randn_like(t)).sum() for t in tensors).backward()

                for name, param in decoder.named_parameters():
                    self.assertIsNotNone(param.grad, name)

    def test_ground_truth_is_required_only_with_denoising(self) -> None:
        """Test that the ground truth is required only with denoising.

        Input: a decoder with denoising and one without, both trained without ground truth.
        Expected: the first raises a ValueError; the second runs and returns no denoising
        outputs.
        Check: the ValueError and the absent denoising outputs.
        """
        with self.assertRaises(ValueError):
            self._decoder().train()(self._feats())

        out = self._decoder(num_denoising=0).train()(self._feats())

        self.assertIsNone(out.denoising)
        self.assertIsNotNone(out.encoder_cls_scores)

    def test_rejects_mismatched_levels_a_negative_denoising_count_and_a_bad_eval_idx(
        self,
    ) -> None:
        """Test that mismatched levels, a negative denoising count and a bad eval_idx are refused.

        Input: three channel counts with two strides; ``num_denoising=-1``, which would
            otherwise train without denoising; and ``eval_idx=3`` and ``eval_idx=-4`` with 3
            layers.
        Expected: each is refused at construction, naming the argument.
        Check: the ValueError and its message.
        """
        for feat_strides, num_denoising, eval_idx, message in (
            ((8, 16), 12, -1, "feat_channels and feat_strides"),
            (STRIDES, -1, -1, "num_denoising must be 0 or positive, got -1"),
            (STRIDES, 12, 3, "eval_idx"),
            (STRIDES, 12, -4, "eval_idx"),
        ):
            with (
                self.subTest(
                    feat_strides=feat_strides, num_denoising=num_denoising, eval_idx=eval_idx
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._decoder(
                    feat_strides=feat_strides, num_denoising=num_denoising, eval_idx=eval_idx
                )

    def test_rejects_more_or_fewer_feature_maps_than_levels(self) -> None:
        """Test that a feature map count other than the level count is refused.

        Input: a 3-level decoder given the 3 test maps plus a fourth, and the first 2 maps,
            in training and at inference.
        Expected: each refused naming both counts, instead of the fourth map dropped and the
            decoder running on 3 levels.
        Check: the ValueError and its message.
        """
        feats = self._feats()
        extra = torch.zeros(2, HIDDEN_DIM, 1, 2)
        for name, maps in (("4 maps", [*feats, extra]), ("2 maps", feats[:2])):
            for training in (True, False):
                decoder = self._decoder(num_denoising=0).train(training)
                with (
                    self.subTest(case=name, training=training),
                    self.assertRaisesRegex(ValueError, f"per level \\(3\\), got {len(maps)}"),
                ):
                    decoder(maps)

    def test_initial_scores_are_1_percent_and_boxes_start_at_their_reference(self) -> None:
        """Test that the initial scores are 1% and the boxes start at their reference.

        Input: a fresh decoder.
        Expected: every score head starts at a 1% probability and every box head at a zero
        offset, so the initial boxes are the anchors of the selected tokens.
        Check: the score biases and the last box layer of every head.
        """
        decoder = self._decoder()

        for head in [decoder.enc_score_head, *decoder.decoder.dec_score_head]:
            torch.testing.assert_close(torch.sigmoid(head.bias), torch.full((NUM_CLASSES,), 0.01))
        for head in [decoder.enc_bbox_head, *decoder.decoder.dec_bbox_head]:
            self.assertEqual(head.layers[-1].weight.abs().sum().item(), 0.0)
            self.assertEqual(head.layers[-1].bias.abs().sum().item(), 0.0)

    def test_state_dict_follows_rt_detr_v2_checkpoints(self) -> None:
        """Test that the state dict follows the decoder layout of RT-DETRv2 checkpoints.

        Input: the decoders of RT-DETRv2-S (3 layers) and -M (6 layers) as trained on T4
        data: 8 classes, 256 channels, 300 queries, 3 levels of 4 points, cached anchors.
        Expected: the entries and shapes of the decoder in RT-DETRv2 checkpoints of the
        official code, with the query position, score and box heads of the decoder layers under
        ``decoder.``, and without the anchors, which are generated rather than saved.
        Check: the state dict entry counts and the shapes of the listed entries.
        """
        shapes = {
            "input_proj.2.conv.weight": (256, 256, 1, 1),
            "decoder.layers.0.self_attn.in_proj_weight": (768, 256),
            "decoder.layers.0.cross_attn.sampling_offsets.weight": (192, 256),
            "decoder.layers.0.cross_attn.attention_weights.weight": (96, 256),
            "decoder.layers.0.cross_attn.num_points_scale": (12,),
            "decoder.layers.0.linear1.weight": (1024, 256),
            "denoising_class_embed.weight": (9, 256),
            "decoder.query_pos_head.layers.0.weight": (512, 4),
            "enc_bbox_head.layers.2.weight": (4, 256),
            "decoder.dec_score_head.0.weight": (8, 256),
            "decoder.dec_bbox_head.0.layers.2.weight": (4, 256),
        }
        for num_layers in (3, 6):
            with self.subTest(num_layers=num_layers):
                decoder = RTDETRv2Decoder(
                    num_classes=8,
                    feat_channels=(256, 256, 256),
                    num_layers=num_layers,
                    eval_spatial_size=(960, 960),
                )
                state = decoder.state_dict()

                self.assertEqual(
                    dict(Counter(key.split(".")[0] for key in state)),
                    {
                        "input_proj": 18,
                        # 23 per layer, its score head 2 and box head 6, the query position
                        # head 4.
                        "decoder": 31 * num_layers + 4,
                        "denoising_class_embed": 1,
                        "enc_output": 4,
                        "enc_score_head": 2,
                        "enc_bbox_head": 6,
                    },
                )
                self.assertEqual({key: tuple(state[key].shape) for key in shapes}, shapes)
                self.assertEqual(
                    decoder.anchors.shape, (1, sum((960 // s) ** 2 for s in STRIDES), 4)
                )
