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

"""Unit tests for the RT-DETRv2 head."""

from __future__ import annotations

from collections import Counter
import unittest

from jaxtyping import Float, Int32
import torch
from torch import Tensor

from autoware_ml.models.detection2d.heads.rtdetrv2.head import RTDETRv2Head

NUM_CLASSES = 4
HIDDEN_DIM = 32
NUM_QUERIES = 12
STRIDES = (8, 16, 32)
# A non-square input: 8 x 12, 4 x 6 and 2 x 3 tokens.
HEIGHT, WIDTH = 64, 96


class TestRTDETRv2Head(unittest.TestCase):
    """The query selection, decoder layers and outputs of the RT-DETRv2 head."""

    @staticmethod
    def _head(
        feat_strides: tuple[int, ...] = STRIDES,
        num_denoising: int = 12,
        eval_spatial_size: tuple[int, int] | None = (HEIGHT, WIDTH),
        eval_idx: int = -1,
        num_queries: int = NUM_QUERIES,
        dropout: float = 0.0,
    ) -> RTDETRv2Head:
        """Build a small seeded head of 3 decoder layers over three 32-channel levels.

        Args:
            feat_strides: Stride of each encoder output level.
            num_denoising: Target number of positive denoising queries; 0 disables them.
            eval_spatial_size: Input size whose anchors are cached, or None for no cache.
            eval_idx: Decoder layer whose prediction inference returns.
            num_queries: Number of queries selected from the encoder tokens.
            dropout: Dropout of the decoder layers.

        Returns:
            The head, built after seeding the global generator with 0.
        """
        torch.manual_seed(0)
        return RTDETRv2Head(
            num_classes=NUM_CLASSES,
            hidden_dim=HIDDEN_DIM,
            num_queries=num_queries,
            feat_channels=(HIDDEN_DIM,) * 3,
            feat_strides=feat_strides,
            num_heads=4,
            num_layers=3,
            dim_feedforward=64,
            num_denoising=num_denoising,
            eval_spatial_size=eval_spatial_size,
            eval_idx=eval_idx,
            dropout=dropout,
        )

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

        Input: a head of 3 decoder layers in training, ``num_denoising=12``, two images with 3
        and 1 boxes.
        Expected: the logits and boxes of all 3 layers for the 12 matching queries, the query
        selection outputs for the same queries, and 12 // 3 = 4 groups of 6 denoising queries.
        Check: the output shapes and the group count.
        """
        head = self._head().train()

        out = head(self._feats(), *self._ground_truth())

        self.assertEqual(tuple(out.all_cls_scores.shape), (3, 2, NUM_QUERIES, NUM_CLASSES))
        self.assertEqual(tuple(out.all_bbox_preds.shape), (3, 2, NUM_QUERIES, 4))
        self.assertEqual(tuple(out.encoder_cls_scores.shape), (2, NUM_QUERIES, NUM_CLASSES))
        self.assertEqual(tuple(out.encoder_bbox_preds.shape), (2, NUM_QUERIES, 4))
        self.assertEqual(out.denoising.num_groups, 4)
        self.assertEqual(tuple(out.denoising.cls_scores.shape), (3, 2, 24, NUM_CLASSES))

    def test_inference_returns_the_eval_idx_layer_of_training(self) -> None:
        """Test that inference returns the eval_idx layer of training.

        Input: a head of 3 decoder layers with ``eval_idx=1``, and one with ``eval_idx=-2``, which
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
                head = self._head(eval_idx=eval_idx)
                head.train()
                head.input_proj.eval()
                with torch.no_grad():
                    trained = head(feats, *self._ground_truth())

                    inferred = head.eval()(feats)

                self.assertEqual(
                    tuple(inferred.all_cls_scores.shape), (1, 2, NUM_QUERIES, NUM_CLASSES)
                )
                self.assertIsNone(inferred.encoder_cls_scores)
                self.assertIsNone(inferred.denoising)
                torch.testing.assert_close(inferred.all_cls_scores[0], trained.all_cls_scores[1])
                torch.testing.assert_close(inferred.all_bbox_preds[0], trained.all_bbox_preds[1])

    def test_decoder_layers_apply_every_dropout_in_training_only(self) -> None:
        """Test that the decoder layers apply each of their dropouts, in training only.

        Input: a head with ``dropout=0.5`` and no denoising, run twice in training with its
            input projection batch norms in eval mode, and at inference next to a head with the
            same weights and ``dropout=0``.
        Expected: every dropout of every decoder layer runs in training, so the two training
            runs differ; at inference the dropouts do nothing.
        Check: the dropout calls, the two training runs, and the inference predictions.
        """
        head = self._head(num_denoising=0, dropout=0.5)
        plain = self._head(num_denoising=0)
        plain.load_state_dict(head.state_dict())
        called = set()
        for name, module in head.decoder.layers.named_modules():
            if isinstance(module, torch.nn.Dropout):
                module.register_forward_hook(lambda *_, name=name: called.add(name))
        feats = self._feats()

        head.train()
        head.input_proj.eval()
        with torch.no_grad():
            # The logits: the box heads start at zero, so the boxes ignore the dropouts.
            first = head(feats).all_cls_scores
            second = head(feats).all_cls_scores
            inferred = head.eval()(feats)
            inferred_plain = plain.eval()(feats)

        self.assertEqual(
            called, {f"{layer}.dropout{index}" for layer in range(3) for index in range(1, 5)}
        )
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(
            inferred.all_cls_scores, inferred_plain.all_cls_scores, rtol=0, atol=0
        )

    def test_refinement_decoder_is_called_as_a_module_with_a_mask_in_training_only(self) -> None:
        """Test that the refinement decoder is called as a module, with a mask in training only.

        Input: a forward hook on the refinement decoder, a run in training with denoising and
            one at inference; then the refinement decoder at inference given a mask.
        Expected: the hook fires on both runs, so the calls go through ``nn.Module.__call__``;
            the mask is refused, since only the denoising queries of training need one.
        Check: the hook count, and the ValueError.
        """
        head = self._head()
        calls = []
        head.decoder.register_forward_hook(lambda *_: calls.append(1))
        feats = self._feats()
        with torch.no_grad():
            head.train()(feats, *self._ground_truth())
            head.eval()(feats)

        self.assertEqual(len(calls), 2)
        queries = torch.zeros(2, NUM_QUERIES, HIDDEN_DIM)
        boxes = torch.zeros(2, NUM_QUERIES, 4)
        memory, spatial_shapes = head._build_memory(feats)
        mask = torch.zeros(NUM_QUERIES, NUM_QUERIES, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "attn_mask"):
            head.decoder(queries, boxes, memory, spatial_shapes, attn_mask=mask)

    def test_seeded_outputs_match_the_official_code(self) -> None:
        """Test that a seeded head reproduces the outputs of the official code.

        Input: the test head with every parameter shifted by seeded noise (so the box heads
            are not zero), the test features and ground truth, and seed 3 for the denoising
            noise, in training and at inference.
        Expected: the logits and boxes of the first two queries of image 0 that
            ``RTDETRTransformerv2`` of lyuwenyu/RT-DETR@df2a96c gives with the same weights:
            the last layer and the query selection in training, the last layer of the
            denoising queries, and the last layer at inference; and its ``dn_positive_idx``,
            the query index of every positive: 3 boxes in 4 groups of 6 queries for image 0,
            1 box for image 1.
        Check: the values against the official ones, to 1e-6, and the positive indices.
        """
        head = self._head()
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            for _, parameter in sorted(head.named_parameters()):
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
        feats = self._feats()
        with torch.no_grad():
            torch.manual_seed(3)
            trained = head.train()(feats, *self._ground_truth())
            inferred = head.eval()(feats)

        cases = (
            (
                "training logits",
                trained.all_cls_scores[-1, 0, :2],
                [
                    [-3.4277883, -5.3516369, -3.7102003, -4.5233011],
                    [-3.7670374, -5.2834606, -3.3734269, -3.6156800],
                ],
            ),
            (
                "training boxes",
                trained.all_bbox_preds[-1, 0, :2],
                [
                    [0.5193863, 0.6476800, 0.0977496, 0.0725614],
                    [0.7685838, 0.8593552, 0.0843058, 0.0750356],
                ],
            ),
            (
                "query selection logits",
                trained.encoder_cls_scores[0, :2],
                [
                    [-2.2234414, -5.4817104, -4.1982555, -2.5919809],
                    [-2.6343718, -4.6639700, -3.8744593, -4.8340158],
                ],
            ),
            (
                "query selection boxes",
                trained.encoder_bbox_preds[0, :2],
                [
                    [0.5624181, 0.6443663, 0.0780016, 0.0998043],
                    [0.7328767, 0.8747572, 0.0858313, 0.0972817],
                ],
            ),
            (
                "denoising logits",
                trained.denoising.cls_scores[-1, 0, :2],
                [
                    [-3.5991545, -5.4858928, -4.4267654, -4.9734173],
                    [-4.8503785, -5.1446900, -4.5740519, -4.6276999],
                ],
            ),
            (
                "denoising boxes",
                trained.denoising.bbox_preds[-1, 0, :2],
                [
                    [0.4402768, 0.6909683, 0.1493861, 0.1881741],
                    [0.2310787, 0.6664644, 0.0325009, 0.2305623],
                ],
            ),
            (
                "inference logits",
                inferred.all_cls_scores[-1, 0, :2],
                [
                    [-3.0699239, -5.3955021, -3.8408425, -4.5424805],
                    [-5.3271475, -4.1739640, -3.6490245, -4.3910213],
                ],
            ),
            (
                "inference boxes",
                inferred.all_bbox_preds[-1, 0, :2],
                [
                    [0.5141158, 0.6041736, 0.0903054, 0.0633502],
                    [0.7750112, 0.0485271, 0.0446625, 0.0363078],
                ],
            ),
        )
        for name, actual, expected in cases:
            with self.subTest(name=name):
                torch.testing.assert_close(actual, torch.tensor(expected), rtol=0, atol=1e-6)
        self.assertEqual(
            [indices.tolist() for indices in trained.denoising.positive_indices],
            [[0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20], [0, 6, 12, 18]],
        )

    def test_cached_anchors_are_used_at_their_size_only(self) -> None:
        """Test that the cached anchors are used at their size only.

        Input: a head cached for 64 x 96 whose cached anchors are replaced by a marker,
        next to a head without cache, both run at 64 x 96 and at 96 x 64.
        Expected: at 64 x 96 the marker changes the prediction; at 96 x 64 the anchors are
        generated, so both heads agree.
        Check: the predictions of both heads at both sizes.
        """
        cached = self._head().eval()
        plain = self._head(eval_spatial_size=None).eval()
        plain.load_state_dict(cached.state_dict())
        with torch.no_grad():
            cached.query_selector.anchors.fill_(0.0)
            for height, width, same in ((HEIGHT, WIDTH, False), (WIDTH, HEIGHT, True)):
                with self.subTest(size=(height, width)):
                    feats = self._feats(height, width)

                    a = cached(feats).all_bbox_preds
                    b = plain(feats).all_bbox_preds

                    self.assertEqual(torch.allclose(a, b), same)

    def test_border_tokens_are_zeroed_and_can_still_be_selected(self) -> None:
        """Test that the border tokens are zeroed for the query selection and can be selected.

        Input: a 32 x 512 input, whose finest level of 4 x 64 tokens has 8 tokens centered
            within the anchor margin of the left and right border, and 336 tokens in all; 320
            queries, so the border tokens, which rank about 297 to 304, are selected. The same
            input with the features under those tokens changed.
        Expected: the change does not reach the query selection, since the border tokens are
            zeroed; and 8 selected boxes per image are the all-ones box of a masked anchor,
            since the border tokens are not excluded from the top-k, as in the official code.
        Check: the query selection outputs of both inputs, and the count of all-ones boxes.
        """
        head = self._head(num_denoising=0, eval_spatial_size=None, num_queries=320).train()
        head.input_proj.eval()
        feats = self._feats(32, 512)
        changed = [feat.clone() for feat in feats]
        changed[0][:, :, :, [0, -1]] += 1.0

        with torch.no_grad():
            out = head(feats)
            out_changed = head(changed)

        torch.testing.assert_close(
            out_changed.encoder_cls_scores, out.encoder_cls_scores, rtol=0, atol=0
        )
        torch.testing.assert_close(
            out_changed.encoder_bbox_preds, out.encoder_bbox_preds, rtol=0, atol=0
        )
        border_boxes = (out.encoder_bbox_preds == 1.0).all(-1).sum(-1)
        self.assertEqual(border_boxes.tolist(), [8, 8])

    def test_runs_in_bfloat16_with_and_without_the_cached_anchors(self) -> None:
        """Test that a bfloat16 head runs wherever its anchors come from.

        Input: a head cast to bfloat16 and cached for 64 x 96, run in training with
            denoising at 64 x 96 (generated anchors; the ground truth stays float32, as it is
            collated), and at inference at 64 x 96 (cached anchors) and at 96 x 64 (generated
            anchors).
        Expected: every run returns bfloat16 predictions instead of failing on float32 anchors
            meeting bfloat16 weights.
        Check: the dtype of the predictions.
        """
        head = self._head().to(torch.bfloat16)
        labels, boxes, counts = self._ground_truth()
        for training, height, width in (
            (True, HEIGHT, WIDTH),
            (False, HEIGHT, WIDTH),
            (False, WIDTH, HEIGHT),
        ):
            with self.subTest(training=training, size=(height, width)):
                head.train(training)
                feats = [feat.to(torch.bfloat16) for feat in self._feats(height, width)]

                with torch.no_grad():
                    if training:
                        outputs = head(feats, labels, boxes, counts)
                    else:
                        outputs = head(feats)

                self.assertEqual(outputs.all_cls_scores.dtype, torch.bfloat16)
                self.assertEqual(outputs.all_bbox_preds.dtype, torch.bfloat16)

    def test_losses_of_a_layer_train_only_its_own_and_the_previous_box_head(self) -> None:
        """Test that the losses of a layer train only its own and the previous box head.

        Input: a head in training without denoising, and a loss on the boxes and logits of
        its last layer only.
        Expected: the loss reaches the box heads of the last two layers (look forward twice)
        but not of the first, and the input projection through the memory. The initial
        queries and boxes are detached, so it does not reach the query selection.
        Check: the modules with a nonzero gradient.
        """
        head = self._head(num_denoising=0).train()

        out = head(self._feats())
        (out.all_bbox_preds[-1].sum() + out.all_cls_scores[-1].sum()).backward()

        reached = [
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            for module in (
                *head.decoder.dec_bbox_head,
                head.input_proj,
                head.query_selector.enc_output,
                head.query_selector.enc_bbox_head,
            )
        ]
        self.assertEqual(reached, [False, True, True, True, False, False])

    def test_gradients_reach_every_parameter_even_without_boxes(self) -> None:
        """Test that gradients reach every parameter, even without boxes.

        Input: a head in training with denoising, once for images with boxes and once for
        a batch without any box.
        Expected: a loss on every output reaches every parameter in both cases, so
        distributed ranks with and without boxes update the same parameters.
        Check: every gradient is present.
        """
        for box_counts in ((3, 1), (0, 0)):
            with self.subTest(box_counts=box_counts):
                head = self._head().train()

                out = head(self._feats(), *self._ground_truth(box_counts))
                tensors = [
                    out.all_cls_scores,
                    out.all_bbox_preds,
                    out.encoder_cls_scores,
                    out.encoder_bbox_preds,
                    out.denoising.cls_scores,
                    out.denoising.bbox_preds,
                ]
                sum((t * torch.randn_like(t)).sum() for t in tensors).backward()

                for name, param in head.named_parameters():
                    self.assertIsNotNone(param.grad, name)

    def test_ground_truth_is_required_only_with_denoising(self) -> None:
        """Test that the ground truth is required only with denoising.

        Input: a head with denoising and one without, both trained without ground truth.
        Expected: the first raises a ValueError; the second runs and returns no denoising
        outputs.
        Check: the ValueError and the absent denoising outputs.
        """
        with self.assertRaisesRegex(ValueError, "Training with denoising needs"):
            self._head().train()(self._feats())

        out = self._head(num_denoising=0).train()(self._feats())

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
                self._head(
                    feat_strides=feat_strides, num_denoising=num_denoising, eval_idx=eval_idx
                )

    def test_rejects_more_or_fewer_feature_maps_than_levels(self) -> None:
        """Test that a feature map count other than the level count is refused.

        Input: a 3-level head given the 3 test maps plus a fourth, and the first 2 maps,
            in training and at inference.
        Expected: each refused naming both counts, instead of the fourth map dropped and the
            head running on 3 levels.
        Check: the ValueError and its message.
        """
        feats = self._feats()
        extra = torch.zeros(2, HIDDEN_DIM, 1, 2)
        for name, maps in (("4 maps", [*feats, extra]), ("2 maps", feats[:2])):
            for training in (True, False):
                head = self._head(num_denoising=0).train(training)
                with (
                    self.subTest(case=name, training=training),
                    self.assertRaisesRegex(ValueError, f"per level \\(3\\), got {len(maps)}"),
                ):
                    head(maps)

    def test_score_biases_start_at_1_percent_and_box_heads_at_zero(self) -> None:
        """Test that the score biases start at a 1% score and the box heads at zero.

        Input: a fresh head.
        Expected: every score head starts at a 1% probability and every box head at a zero
        offset, so the initial boxes are the anchors of the selected tokens.
        Check: the score biases and the last box layer of every head.
        """
        head = self._head()

        for score_head in [head.query_selector.enc_score_head, *head.decoder.dec_score_head]:
            torch.testing.assert_close(
                torch.sigmoid(score_head.bias), torch.full((NUM_CLASSES,), 0.01)
            )
        for bbox_head in [head.query_selector.enc_bbox_head, *head.decoder.dec_bbox_head]:
            self.assertEqual(bbox_head.layers[-1].weight.abs().sum().item(), 0.0)
            self.assertEqual(bbox_head.layers[-1].bias.abs().sum().item(), 0.0)

    def test_state_dict_follows_rt_detr_v2_checkpoints(self) -> None:
        """Test that the state dict follows the decoder layout of RT-DETRv2 checkpoints.

        Input: the heads of RT-DETRv2-S (3 layers) and -M (6 layers) as trained on T4 data:
        8 classes, 256 channels, 300 queries, 3 levels of 4 points, cached anchors.
        Expected: the entries and shapes of the decoder in RT-DETRv2 checkpoints of the
        official code, with the query position, score and box heads of the decoder layers under
        ``decoder.``, the query selection under ``query_selector.``, and without the anchors,
        which are generated rather than saved.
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
            "query_selector.enc_bbox_head.layers.2.weight": (4, 256),
            "decoder.dec_score_head.0.weight": (8, 256),
            "decoder.dec_bbox_head.0.layers.2.weight": (4, 256),
        }
        for num_layers in (3, 6):
            with self.subTest(num_layers=num_layers):
                head = RTDETRv2Head(
                    num_classes=8,
                    feat_channels=(256, 256, 256),
                    num_layers=num_layers,
                    eval_spatial_size=(960, 960),
                )
                state = head.state_dict()

                self.assertEqual(
                    dict(Counter(key.split(".")[0] for key in state)),
                    {
                        "input_proj": 18,
                        # 23 per layer, its score head 2 and box head 6, the query position
                        # head 4.
                        "decoder": 31 * num_layers + 4,
                        "denoising_class_embed": 1,
                        # The enc_output 4, the enc_score_head 2 and the enc_bbox_head 6.
                        "query_selector": 12,
                    },
                )
                self.assertEqual({key: tuple(state[key].shape) for key in shapes}, shapes)
                self.assertEqual(
                    head.query_selector.anchors.shape, (1, sum((960 // s) ** 2 for s in STRIDES), 4)
                )
