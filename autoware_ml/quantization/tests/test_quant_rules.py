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

"""Tests for a model's quantization declaration."""

from __future__ import annotations

import unittest

from autoware_ml.quantization.config import Precision
from autoware_ml.quantization.rules import QuantRules


class TestQuantRules(unittest.TestCase):
    """Rules accept the known module kinds and precisions, and resolve a precision per kind."""

    def test_valid_rules_pass(self) -> None:
        """Test that rules with known kinds are accepted.

        Input: one submodule declaring ``conv`` and ``linear``.
        Expected: the rules keep the declaration.
        Check: the stored kinds of the submodule.
        """
        rules = QuantRules(quantize_submodules={"pts_backbone": ("conv", "linear")})
        self.assertEqual(rules.quantize_submodules["pts_backbone"], ("conv", "linear"))

    def test_unknown_kind_is_rejected(self) -> None:
        """Test that an unknown module kind is refused in both forms.

        Input: the kind ``conv3d`` in a tuple and the kind ``attention`` in a mapping.
        Expected: ``ValueError`` saying the kind is unknown.
        Check: the error message of both.
        """
        with self.assertRaisesRegex(ValueError, "unknown module kind"):
            QuantRules(quantize_submodules={"pts_backbone": ("conv3d",)})
        with self.assertRaisesRegex(ValueError, "unknown module kind"):
            QuantRules(quantize_submodules={"body": {"attention": "int8"}})

    def test_unknown_precision_is_rejected(self) -> None:
        """Test that an unknown precision is refused when the rules are built.

        Input: ``conv`` declared at ``fp42``.
        Expected: ``ValueError`` naming the precision.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "fp42"):
            QuantRules(quantize_submodules={"body": {"conv": "fp42"}})

    def test_tuple_rules_resolve_every_kind_to_the_default_precision(self) -> None:
        """Test that kinds given as a tuple take the default precision.

        Input: ``("conv", "linear")`` resolved with the INT8 default.
        Expected: both kinds at INT8.
        Check: the resolved mapping.
        """
        rules = QuantRules(quantize_submodules={"body": ("conv", "linear")})
        resolved = rules.resolved_kinds("body", Precision.INT8)
        self.assertEqual(resolved, {"conv": Precision.INT8, "linear": Precision.INT8})

    def test_mapping_rules_carry_per_kind_precision(self) -> None:
        """Test that kinds given as a mapping keep their own precision.

        Input: ``{conv: int8, linear: fp8}`` with the INT8 default, and ``{conv: None}``
            with the FP8 default.
        Expected: the declared precision per kind; ``None`` takes the default.
        Check: the two resolved mappings.
        """
        rules = QuantRules(quantize_submodules={"body": {"conv": "int8", "linear": "fp8"}})
        resolved = rules.resolved_kinds("body", Precision.INT8)
        self.assertEqual(resolved, {"conv": Precision.INT8, "linear": Precision.FP8})
        rules = QuantRules(quantize_submodules={"body": {"conv": None}})
        self.assertEqual(rules.resolved_kinds("body", Precision.FP8), {"conv": Precision.FP8})
