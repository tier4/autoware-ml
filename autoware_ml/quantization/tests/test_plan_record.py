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

"""Tests for the placement record and for preparing a quantized tree."""

from __future__ import annotations

import unittest
from collections.abc import Sequence

from torch import nn

from autoware_ml.quantization.config import QuantizationConfig
from autoware_ml.quantization.plan import (
    PlacementDecision,
    PlacementRecord,
    prepare_quantized_tree,
)
from autoware_ml.quantization.rules import QuantRules


class _ModelWithoutRules(nn.Module):
    """A model that declares no quantization rules."""

    def build_quantization_rules(self) -> QuantRules | None:
        """Declare nothing.

        Returns:
            ``None``.
        """
        return None


class _Body(nn.Module):
    """A convolution and a linear layer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3)
        self.linear = nn.Linear(4, 4)


class _AttentionBody(nn.Module):
    """A multi-head attention and a linear layer."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.linear = nn.Linear(8, 8)


class TestVerifyMatches(unittest.TestCase):
    """A rebuilt record matches the saved one by module and transform only."""

    def record(self, entries: Sequence[tuple[str, str]]) -> PlacementRecord:
        """Build a record from ``(module, transform)`` pairs.

        Args:
            entries: The module name and the transform of each decision.

        Returns:
            The record, every decision with the reason ``"r"`` and the detail ``"d"``.
        """
        return PlacementRecord(
            [PlacementDecision(module, transform, "r", "d") for module, transform in entries]
        )

    def test_json_dict_round_trip(self) -> None:
        """Test that a record survives its JSON form.

        Input: a record with a replacement and a skip decision, the second without detail.
        Expected: an equal list of decisions after ``to_json_dict`` and ``from_json_dict``.
        Check: equality of the decisions.
        """
        record = PlacementRecord()
        record.add(
            "pts_backbone.conv1",
            "replace_module",
            "submodule rule: pts_backbone",
            "Conv2d -> QuantConv2d",
        )
        record.add("pts_neck.deblocks.0", "skip_quantize", "skip_quantize pattern 'pts_neck.*'")
        loaded = PlacementRecord.from_json_dict(record.to_json_dict())
        self.assertEqual(loaded.decisions, record.decisions)

    def test_identical_records_match(self) -> None:
        """Test that a record matches an equal one.

        Input: two records with the same single decision.
        Expected: no error.
        Check: ``verify_matches`` returns.
        """
        entry = ("a.conv", "replace_module")
        self.record([entry]).verify_matches(self.record([entry]), source="test")

    def test_order_is_irrelevant(self) -> None:
        """Test that the order of the decisions does not matter.

        Input: two records with the same two decisions in opposite order.
        Expected: no error.
        Check: ``verify_matches`` returns.
        """
        one = ("a.conv", "replace_module")
        two = ("b.conv", "replace_module")
        self.record([one, two]).verify_matches(self.record([two, one]), source="test")

    def test_drift_is_reported_on_both_sides(self) -> None:
        """Test that a difference names what each side has alone.

        Input: a rebuilt record with an extra module and a saved one with another module.
        Expected: ``RuntimeError`` listing both.
        Check: the error message names ``extra.conv`` as rebuilt only and ``other.conv`` as
            saved only.
        """
        base = ("a.conv", "replace_module")
        rebuilt = self.record([base, ("extra.conv", "replace_module")])
        saved = self.record([base, ("other.conv", "fuse_bn")])
        with self.assertRaisesRegex(
            RuntimeError, r"(?s)rebuilt only: extra.conv.*saved only: other.conv"
        ):
            rebuilt.verify_matches(saved, source="test")

    def test_reworded_reason_and_detail_still_match(self) -> None:
        """Test that the reason and the detail take no part in the comparison.

        Input: two records of the same module and transform with different reason and detail.
        Expected: no error.
        Check: ``verify_matches`` returns.
        """
        saved = PlacementRecord(
            [PlacementDecision("a.conv", "replace_module", "submodule rule", "Conv2d -> A")]
        )
        rebuilt = PlacementRecord(
            [PlacementDecision("a.conv", "replace_module", "another wording", "Conv2d -> B")]
        )
        rebuilt.verify_matches(saved, source="test")

    def test_a_different_module_or_transform_raises(self) -> None:
        """Test that another module, or another transform of the same module, is a difference.

        Input: a saved replacement of ``a.conv`` against a replacement of ``b.conv`` and
            against a BN fold of ``a.conv``.
        Expected: ``RuntimeError`` for both.
        Check: the error message of both.
        """
        saved = self.record([("a.conv", "replace_module")])
        with self.assertRaisesRegex(RuntimeError, "tree drift"):
            self.record([("b.conv", "replace_module")]).verify_matches(saved, source="test")
        with self.assertRaisesRegex(RuntimeError, "tree drift"):
            self.record([("a.conv", "fuse_bn")]).verify_matches(saved, source="test")

    def test_a_duplicated_decision_is_a_difference(self) -> None:
        """Test that a decision made twice does not match the same decision made once.

        Input: a rebuilt record with the saved decision twice.
        Expected: ``RuntimeError``.
        Check: the error message.
        """
        entry = ("a.conv", "replace_module")
        with self.assertRaisesRegex(RuntimeError, "tree drift"):
            self.record([entry, entry]).verify_matches(self.record([entry]), source="test")


class TestPrepareQuantizedTree(unittest.TestCase):
    """Preparing a tree folds BN, skips, converts and records each of these decisions."""

    def setUp(self) -> None:
        """Build a model with one Conv+BN+ReLU tower and a PTQ config."""
        self.model = nn.Module()
        self.model.some_tower = nn.Sequential(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3), nn.ReLU())
        self.config = QuantizationConfig.from_dict(
            {"enabled": True, "mode": "ptq", "ptq": {"calibrate_samples": 4}}
        )

    def test_a_declared_submodule_the_model_lacks_is_an_error(self) -> None:
        """Test that rules naming a missing submodule are refused.

        Input: rules for ``absent_submodule``.
        Expected: ``ValueError`` naming the submodule.
        Check: the error message.
        """
        rules = QuantRules(quantize_submodules={"absent_submodule": ("conv",)})
        with self.assertRaisesRegex(ValueError, "absent_submodule"):
            prepare_quantized_tree(self.model, self.config, rules=rules)

    def test_a_model_without_rules_cannot_be_quantized(self) -> None:
        """Test that a model declaring no rules is refused.

        Input: a model whose ``build_quantization_rules`` returns ``None``.
        Expected: ``NotImplementedError`` saying the model declares no rules.
        Check: the error message.
        """
        with self.assertRaisesRegex(NotImplementedError, "declares no quantization rules"):
            prepare_quantized_tree(_ModelWithoutRules(), self.config)

    def test_fuse_and_replace_decisions_are_recorded(self) -> None:
        """Test that the BN fold and the conversion are done and recorded.

        Input: the tower declared for the ``conv`` kind.
        Expected: the BN folded into the convolution, the convolution converted, and one
            decision for each; nothing skipped.
        Check: the modules of the tower, the decisions and the empty ``skip_names``.
        """
        rules = QuantRules(quantize_submodules={"some_tower": ("conv",)})
        prepared = prepare_quantized_tree(self.model, self.config, rules=rules)
        self.assertIsInstance(self.model.some_tower[1], nn.Identity)
        self.assertTrue(hasattr(self.model.some_tower[0], "weight_quantizer"))
        decisions = [(d.module, d.transform) for d in prepared.placement_record.decisions]
        self.assertEqual(
            decisions, [("some_tower.0", "fuse_bn"), ("some_tower.0", "replace_module")]
        )
        self.assertIn("some_tower.1", prepared.placement_record.decisions[0].detail)
        self.assertEqual(prepared.skip_names, frozenset())

    def test_a_skipped_subtree_is_folded_but_not_converted(self) -> None:
        """Test that ``skip_quantize`` keeps a declared submodule un-quantized.

        Input: the tower declared for the ``conv`` kind and skipped by the config.
        Expected: the BN is folded, no module is converted, and the record holds the fold
            and the skip.
        Check: the decisions, the skip decision's reason and the skipped names.
        """
        config = QuantizationConfig.from_dict(
            {
                "enabled": True,
                "mode": "ptq",
                "skip_quantize": ["some_tower"],
                "ptq": {"calibrate_samples": 4},
            }
        )
        rules = QuantRules(quantize_submodules={"some_tower": ("conv",)})
        prepared = prepare_quantized_tree(self.model, config, rules=rules)
        decisions = prepared.placement_record.decisions
        self.assertEqual(
            [(d.module, d.transform) for d in decisions],
            [("some_tower.0", "fuse_bn"), ("some_tower", "skip_quantize")],
        )
        self.assertIsInstance(self.model.some_tower[1], nn.Identity)
        self.assertFalse(hasattr(self.model.some_tower[0], "weight_quantizer"))
        self.assertIn("skip_quantize pattern", decisions[1].reason)
        self.assertEqual(
            prepared.skip_names, {"some_tower", "some_tower.0", "some_tower.1", "some_tower.2"}
        )

    def test_each_kind_is_quantized_at_its_precision(self) -> None:
        """Test that a per-kind precision reaches the quantizers and the record.

        Input: a body declared with ``conv`` at INT8 and ``linear`` at FP8, default INT8.
        Expected: an 8-bit convolution and an E4M3 linear layer; only the linear decision
            names its precision.
        Check: the weight quantizers' bits and the details of the two decisions.
        """
        model = nn.Module()
        model.body = _Body()
        rules = QuantRules(quantize_submodules={"body": {"conv": "int8", "linear": "fp8"}})
        prepared = prepare_quantized_tree(model, self.config, rules=rules)
        self.assertEqual(model.body.conv.weight_quantizer.num_bits, 8)
        self.assertEqual(model.body.linear.weight_quantizer.num_bits, (4, 3))
        details = {d.module: d.detail for d in prepared.placement_record.decisions}
        self.assertIn("@fp8", details["body.linear"])
        self.assertNotIn("@", details["body.conv"])

    def test_default_precision_is_not_spelled_in_the_record(self) -> None:
        """Test that decisions at the default precision carry only the class swap.

        Input: a body declared with ``("conv", "linear")``.
        Expected: the details name the original and the quantized class, nothing more.
        Check: the details of the replacement decisions.
        """
        model = nn.Module()
        model.body = _Body()
        rules = QuantRules(quantize_submodules={"body": ("conv", "linear")})
        prepared = prepare_quantized_tree(model, self.config, rules=rules)
        details = [
            d.detail for d in prepared.placement_record.decisions if d.transform == "replace_module"
        ]
        self.assertEqual(details, ["Conv2d -> QuantConv2d", "Linear -> QuantLinear"])

    def test_attention_out_proj_is_never_replaced(self) -> None:
        """Test that the output projection of ``nn.MultiheadAttention`` is left alone.

        Input: a body with a multi-head attention and a linear layer, ``linear`` at FP8.
        Expected: only the plain linear layer is converted; the attention's ``state_dict``
            gets no quantizer key.
        Check: the class of ``out_proj``, the attention's keys and the recorded modules.
        """
        model = nn.Module()
        model.body = _AttentionBody()
        rules = QuantRules(quantize_submodules={"body": {"linear": "fp8"}})
        prepared = prepare_quantized_tree(model, self.config, rules=rules)
        out_proj = model.body.attn.out_proj
        self.assertEqual(type(out_proj).__name__, "NonDynamicallyQuantizableLinear")
        self.assertFalse(hasattr(out_proj, "weight_quantizer"))
        self.assertNotIn("weight_quantizer", "".join(model.body.attn.state_dict().keys()))
        self.assertEqual(model.body.linear.weight_quantizer.num_bits, (4, 3))
        replaced = [
            d.module for d in prepared.placement_record.decisions if d.transform == "replace_module"
        ]
        self.assertEqual(replaced, ["body.linear"])
