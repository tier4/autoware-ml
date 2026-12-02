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

"""Unit tests for set-valued segmentation targets in the PTv3 decoder head loss."""

import unittest
from unittest import mock

import hydra
from omegaconf import OmegaConf
import torch

from autoware_ml.builders.model_builder import check_segmentation_taxonomy
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_seg3d_head
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.segmentation3d.frnet import FRNet
from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead, voxel_supervision
from autoware_ml.utils.config.tests.config_roots import compose_task

_CLASSES = ["car", "pole", "sign", "light"]
_SETS = {
    "legacy_vertical_thin_set": ["pole", "sign", "light"],
    "any": ["car", "pole", "sign", "light"],
}
# A segmentation task whose taxonomy the config tests extend with a label set.
_SEGMENTATION_TASK = "tasks/segmentation3d/ptv3/t4dataset/voxel012_b16_50e_t4dataset_122m"
_SET_OVERRIDE = "+taxonomy.segmentation3d.class_sets={legacy_set: [manmade, vertical_thin]}"
_FRNET_TASK = "tasks/segmentation3d/frnet/nuscenes/hdl32e_b16_150k_nuscenes"


def _head_with_sets(ignore_index: int = -1) -> PTv3Seg3DDecoderHead:
    """Small segmentation head over the test classes, built with the test label sets."""
    return build_seg3d_head(
        num_classes=4, ignore_index=ignore_index, class_names=_CLASSES, class_sets=_SETS
    )


class TestSetMembership(unittest.TestCase):
    """Unit tests for PTv3Seg3DDecoderHead.build_set_membership."""

    def test_membership_table_marks_the_classes_of_every_set(self) -> None:
        """
        Test that row k of the membership table marks the classes of set k.

        Input: four classes and two label sets, one over three classes and one over all four.
        Expected: a 2 x 4 boolean table with the member classes of each set marked.
        Check: the table equals the expected rows.
        """
        membership = PTv3Seg3DDecoderHead.build_set_membership(4, _CLASSES, _SETS, -1)

        self.assertIsNotNone(membership)
        self.assertEqual(membership.tolist(), [[False, True, True, True], [True, True, True, True]])

    def test_no_sets_build_no_table(self) -> None:
        """
        Test that a level without label sets has no membership table.

        Input: class_sets None and an empty mapping.
        Expected: no table, so the head keeps the plain cross entropy path.
        Check: build_set_membership returns None for both.
        """
        for class_sets in (None, {}):
            with self.subTest(class_sets=class_sets):
                self.assertIsNone(
                    PTv3Seg3DDecoderHead.build_set_membership(4, _CLASSES, class_sets, -1)
                )

    def test_invalid_sets_are_rejected_like_by_the_taxonomy(self) -> None:
        """
        Test that the head rejects every set the taxonomy rejects, with the same error.

        Input: sets without class names, an empty set, a singleton set, a repeated class, an
            unknown class, a set named like a class, and ignore indices 4 and 5 that collide
            with the two set indices.
        Expected: a ValueError from build_set_membership for each case, and the taxonomy's
            validator raises the same error for the same sets and ignore index.
        Check: the error message of both entry points.
        """
        with self.assertRaisesRegex(ValueError, "class_names"):
            PTv3Seg3DDecoderHead.build_set_membership(4, None, _SETS, -1)
        cases = {
            "empty": ({"empty": []}, -1, "at least two distinct classes"),
            "singleton": ({"single": ["car"]}, -1, "at least two distinct classes"),
            "repeated": ({"twice": ["car", "car"]}, -1, "at least two distinct classes"),
            "unknown": ({"bad": ["car", "flag"]}, -1, "which are not trained"),
            "named_like_a_class": ({"car": ["car", "pole"]}, -1, "collides with a trained class"),
            "ignore_on_first_set": (_SETS, 4, "class and label set indices 0..5"),
            "ignore_on_last_set": (_SETS, 5, "class and label set indices 0..5"),
        }
        for name, (class_sets, ignore_index, message) in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, message):
                    PTv3Seg3DDecoderHead.build_set_membership(4, _CLASSES, class_sets, ignore_index)
                with self.assertRaisesRegex(ValueError, message):
                    LabelTaxonomy.validate_class_sets(_CLASSES, class_sets, ignore_index)

    def test_head_built_with_sets_holds_the_table(self) -> None:
        """
        Test that class_names and class_sets passed to the head constructor fill its buffer.

        Input: a head built with the test classes and sets through __init__.
        Expected: a non-persistent membership buffer with one row per set.
        Check: num_sets, the buffer content, and that the buffer is not in the state dict.
        """
        head = _head_with_sets()

        self.assertEqual(head.num_sets, 2)
        self.assertEqual(
            head.set_membership.tolist(), [[False, True, True, True], [True, True, True, True]]
        )
        self.assertNotIn("set_membership", head.state_dict())

    def test_head_constructor_rejects_an_ignore_index_on_a_set(self) -> None:
        """
        Test that the head constructor applies the shared set validation.

        Input: a head built with the test sets and ignore index 4, the index of the first set.
        Expected: the constructor raises before any loss is computed.
        Check: a ValueError naming the class and label set indices.
        """
        with self.assertRaisesRegex(ValueError, "class and label set indices"):
            _head_with_sets(ignore_index=4)


class TestSetTargetLoss(unittest.TestCase):
    """Unit tests for the loss of PTv3Seg3DDecoderHead on class and label set targets."""

    def test_set_targets_train_the_summed_probability_of_the_set(self) -> None:
        """
        Test that a set target scores the logsumexp of its classes' log probabilities.

        Input: six rows, three class targets, one target per set and one ignored row.
        Expected: the cross entropy is the mean of the class NLLs and the negative log of the
            summed probability of each set; the Lovasz term sees the class rows only.
        Check: loss_ce and loss_lovasz match the hand computed values, the gradient is finite
            and zero on the row whose set covers every class.
        """
        torch.manual_seed(0)
        head = _head_with_sets()
        logits = torch.randn(6, 4, requires_grad=True)
        targets = torch.tensor([0, 2, 4, 5, -1, 1])
        # voxel_supervision gives the ignored rows weight zero
        losses = head.loss(logits, targets, torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0]))

        log_probs = torch.log_softmax(logits.detach(), dim=1)
        ce_single = -(log_probs[0, 0] + log_probs[1, 2] + log_probs[5, 1])
        set0 = -torch.logsumexp(log_probs[2, [1, 2, 3]], dim=0)
        set1 = -torch.logsumexp(log_probs[3, [0, 1, 2, 3]], dim=0)  # log(1) == 0
        expected_ce = (ce_single + set0 + set1) / 5
        torch.testing.assert_close(losses["loss_ce"], expected_ce)
        self.assertTrue(torch.isclose(set1, torch.tensor(0.0), atol=1e-6))

        class_only = torch.tensor([0, 2, -1, -1, -1, 1])
        torch.testing.assert_close(losses["loss_lovasz"], head.lovasz(logits, class_only))
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.allclose(logits.grad[3], torch.zeros(4), atol=1e-6))

    def test_head_without_sets_takes_the_plain_path(self) -> None:
        """
        Test that a head built without sets never computes the set path.

        Input: a head without class_sets, a batch of class targets, then a target equal to
            num_classes.
        Expected: the set row losses are never computed, and the target past the classes
            fails in the cross entropy like in a head that predates label sets.
        Check: a spy on the set row losses records no call, and an IndexError on the target.
        """
        head = build_seg3d_head(num_classes=4)
        logits = torch.randn(2, 4)

        with mock.patch.object(head, "_set_row_losses") as set_row_losses:
            head.loss(logits, torch.tensor([0, 3]), torch.ones(2))
        set_row_losses.assert_not_called()
        with self.assertRaisesRegex(IndexError, "out of bounds"):
            head.loss(logits, torch.tensor([0, 4]), torch.ones(2))

    def test_positive_ignore_index_is_not_a_set(self) -> None:
        """
        Test that an ignore index past the classes, such as 255, is not taken for a set.

        Input: heads with ignore index 255, without and with label sets, and a batch whose
            rows are all ignored, then a batch mixing class rows and ignored rows.
        Expected: no error; the ignored only batch has zero cross entropy, the mixed batch the
            mean NLL of its class rows.
        Check: loss_ce of both batches on both heads.
        """
        torch.manual_seed(2)
        heads = {
            "plain": build_seg3d_head(num_classes=4, ignore_index=255),
            "with_sets": _head_with_sets(ignore_index=255),
        }
        logits = torch.randn(3, 4)
        for name, head in heads.items():
            with self.subTest(head=name):
                ignored = head.loss(logits, torch.full((3,), 255), torch.zeros(3))
                torch.testing.assert_close(ignored["loss_ce"], torch.tensor(0.0))

                mixed = head.loss(logits, torch.tensor([1, 255, 3]), torch.tensor([1.0, 0.0, 1.0]))
                log_probs = torch.log_softmax(logits, dim=1)
                expected = -(log_probs[0, 1] + log_probs[2, 3]) / 2
                torch.testing.assert_close(mixed["loss_ce"], expected)

    def test_plain_targets_are_unchanged_by_the_set_machinery(self) -> None:
        """
        Test that class targets score the same with and without label sets.

        Input: four class rows and one ignored row, scored by a head with sets and one without.
        Expected: both heads give the plain cross entropy and the plain Lovasz term.
        Check: loss_ce and loss_lovasz against the head's own criteria.
        """
        torch.manual_seed(1)
        logits = torch.randn(5, 4)
        targets = torch.tensor([0, 1, 2, 3, -1])
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
        for name, head in (("with_sets", _head_with_sets()), ("plain", build_seg3d_head(4))):
            with self.subTest(head=name):
                losses = head.loss(logits, targets, weights)
                expected = head.cross_entropy(logits, targets).sum() / 4
                torch.testing.assert_close(losses["loss_ce"], expected)
                torch.testing.assert_close(losses["loss_lovasz"], head.lovasz(logits, targets))

    def test_batch_without_set_rows_skips_the_set_term(self) -> None:
        """
        Test that a batch with no set target does not compute set log probabilities.

        Input: a head with sets and a batch of class and ignored rows only.
        Expected: logsumexp, which only the set term calls, is never called.
        Check: a spy on torch.logsumexp records no call.
        """
        head = _head_with_sets()
        logits = torch.randn(3, 4)

        with mock.patch.object(torch, "logsumexp", wraps=torch.logsumexp) as logsumexp:
            head.loss(logits, torch.tensor([0, 1, -1]), torch.tensor([1.0, 1.0, 0.0]))

        logsumexp.assert_not_called()

    def test_voxel_reduction_keeps_set_labels_and_weights_rows(self) -> None:
        """
        Test that voxel supervision keeps set labels and the loss scores them.

        Input: a voxel with two set-0 points and one class point, a voxel of class points
            and a voxel of ignored points.
        Expected: labels [set 0, class 2, ignored] with weights [1, 1, 0], and the loss of the
            set voxel is the negative log of the summed probability of the set.
        Check: the reduced labels and weights and loss_ce.
        """
        point_voxel_indices = torch.tensor([0, 0, 0, 1, 1, 2])
        segment = torch.tensor([4, 4, 1, 2, 2, -1])
        labels, weights = voxel_supervision(
            point_voxel_indices,
            segment,
            num_voxels=3,
            num_classes=4 + len(_SETS),
            ignore_index=-1,
            sample=False,
            mixed_weight=0.0,
        )
        self.assertEqual(labels.tolist(), [4, 2, -1])
        self.assertEqual(weights.tolist(), [1.0, 1.0, 0.0])

        head = _head_with_sets()
        logits = torch.randn(3, 4)
        losses = head.loss(logits, labels, weights)
        log_probs = torch.log_softmax(logits, dim=1)
        expected = -(torch.logsumexp(log_probs[0, [1, 2, 3]], dim=0) + log_probs[1, 2]) / 2
        torch.testing.assert_close(losses["loss_ce"], expected)


class TestSeg3DHeadConfig(unittest.TestCase):
    """Unit tests for the label sets seg3d_head.yaml passes from the taxonomy to the head."""

    def test_composed_head_takes_the_sets_of_the_taxonomy(self) -> None:
        """
        Test that a composed segmentation task builds its head with the taxonomy's sets.

        Input: a bundled PTv3 segmentation task whose taxonomy gains a label set over two of
            its classes through an override.
        Expected: the taxonomy and the head instantiated from the composed config agree: one
            set, and the head marks the classes the taxonomy lists for it.
        Check: the taxonomy's sets, num_sets and the classes marked in the head's table.
        """
        cfg = compose_task(
            _SEGMENTATION_TASK,
            overrides=[
                "+taxonomy.segmentation3d.class_sets={legacy_set: [manmade, vertical_thin]}"
            ],
        )

        taxonomy = hydra.utils.instantiate(cfg.taxonomy.segmentation3d)
        head = hydra.utils.instantiate(cfg.model.seg3d_head)

        self.assertEqual(dict(taxonomy.class_sets), {"legacy_set": ("manmade", "vertical_thin")})
        self.assertEqual(head.num_sets, 1)
        marked = [
            name
            for name, member in zip(taxonomy.class_names, head.set_membership[0].tolist())
            if member
        ]
        self.assertEqual(marked, ["manmade", "vertical_thin"])

    def test_composed_head_without_sets_has_no_table(self) -> None:
        """
        Test that a composed task whose taxonomy has no sets builds a head without a table.

        Input: the same bundled segmentation task without overrides.
        Expected: class_sets resolves to null and the head has no label sets.
        Check: num_sets is zero and set_membership is None.
        """
        cfg = compose_task(_SEGMENTATION_TASK)

        head = hydra.utils.instantiate(cfg.model.seg3d_head)

        self.assertEqual(head.num_sets, 0)
        self.assertIsNone(head.set_membership)


class TestHeadTaxonomyCheck(unittest.TestCase):
    """Unit tests for the one-time check of the segmentation heads against the taxonomy."""

    def test_head_with_the_sets_of_the_taxonomy_passes(self) -> None:
        """
        Test that a head built from the composed config passes the taxonomy check.

        Input: the bundled segmentation task with and without a label set in its taxonomy.
        Expected: the head takes the taxonomy's sets through the config, the check passes.
        Check: check_segmentation_taxonomy does not raise.
        """
        for overrides in ([], [_SET_OVERRIDE]):
            with self.subTest(overrides=overrides):
                cfg = compose_task(_SEGMENTATION_TASK, overrides=overrides)

                check_segmentation_taxonomy(cfg, hydra.utils.instantiate(cfg.model.seg3d_head))

    def test_head_without_the_sets_of_the_taxonomy_is_rejected(self) -> None:
        """
        Test that a head built without the label sets of its taxonomy fails the check.

        Input: the bundled segmentation task with a label set in its taxonomy and the head's
            class_sets overridden to null, and the reverse: a head with a set the taxonomy
            does not have.
        Expected: a ValueError naming the label sets, instead of an index error in the loss.
        Check: the error message.
        """
        cases = {
            "head_without_sets": [_SET_OVERRIDE, "model.seg3d_head.class_sets=null"],
            "taxonomy_without_sets": [
                "model.seg3d_head.class_sets={legacy_set: [manmade, vertical_thin]}"
            ],
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                cfg = compose_task(_SEGMENTATION_TASK, overrides=overrides)
                head = hydra.utils.instantiate(cfg.model.seg3d_head)

                with self.assertRaisesRegex(ValueError, "differ from the label sets"):
                    check_segmentation_taxonomy(cfg, head)

    def test_head_with_other_classes_is_rejected(self) -> None:
        """
        Test that a head predicting another number of classes than the taxonomy fails.

        Input: the bundled segmentation task with the head's num_classes overridden to 3.
        Expected: a ValueError naming both class counts.
        Check: the error message.
        """
        cfg = compose_task(_SEGMENTATION_TASK, overrides=["model.seg3d_head.num_classes=3"])
        head = hydra.utils.instantiate(cfg.model.seg3d_head)

        with self.assertRaisesRegex(ValueError, "predicts 3 classes, the taxonomy has"):
            check_segmentation_taxonomy(cfg, head)


class TestFRNetRejectsLabelSets(unittest.TestCase):
    """Unit tests for FRNet, which cannot train on label sets, refusing a taxonomy with them."""

    def test_frnet_with_label_sets_is_rejected(self) -> None:
        """
        Test that FRNet raises when it is built with label sets.

        Input: FRNet built with one label set.
        Expected: a ValueError naming FRNet and the label set, before anything is built.
        Check: the error message.
        """
        modules = {
            name: torch.nn.Identity() for name in ("voxel_encoder", "backbone", "decode_head")
        }

        with self.assertRaisesRegex(ValueError, r"FRNet cannot train on the label sets \['any'\]"):
            FRNet(
                **modules,
                log_dict_configs=LogDictConfigs(prog_bar=False),
                class_sets={"any": ["car", "pole"]},
            )

    def test_frnet_config_passes_the_taxonomy_sets(self) -> None:
        """
        Test that the FRNet task config passes the label sets of its taxonomy to the model.

        Input: the bundled FRNet task, without and with a label set added to its taxonomy.
        Expected: the model's class_sets resolve to null, then to the taxonomy's set.
        Check: the resolved model.class_sets.
        """
        cfg = compose_task(_FRNET_TASK)
        self.assertIsNone(cfg.model.class_sets)

        members = list(cfg.taxonomy.segmentation3d.class_names)[:2]
        OmegaConf.update(
            cfg, "taxonomy.segmentation3d.class_sets", {"any": members}, force_add=True
        )

        self.assertEqual(OmegaConf.to_container(cfg.model.class_sets), {"any": members})
