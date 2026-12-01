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

"""Tests for the ``skip_quantize`` glob expansion."""

from __future__ import annotations

import unittest

from torch import nn

from autoware_ml.quantization.core.replace import expand_skip_quantize


class TestExpandSkipQuantize(unittest.TestCase):
    """Each ``skip_quantize`` pattern expands to the module names it covers."""

    def setUp(self) -> None:
        """Build a model with a backbone of two branches and a one-layer voxel encoder."""
        tower = nn.Module()
        tower.conv1 = nn.Conv2d(3, 3, 1)
        tower.block = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
        self.model = nn.Module()
        self.model.pts_backbone = tower
        self.model.pts_voxel_encoder = nn.Sequential(nn.Linear(4, 4))

    def test_bare_name_expands_to_subtree(self) -> None:
        """Test that a module name covers the module and everything below it.

        Input: the pattern ``pts_voxel_encoder``.
        Expected: the encoder and its layer.
        Check: both names are in the result.
        """
        skip = expand_skip_quantize(self.model, ["pts_voxel_encoder"], log=False)
        self.assertIn("pts_voxel_encoder", skip)
        self.assertIn("pts_voxel_encoder.0", skip)

    def test_glob_pattern_matches(self) -> None:
        """Test that a glob covers the modules it matches and nothing else.

        Input: the pattern ``pts_backbone.block*``.
        Expected: the block and its layers, not the sibling convolution.
        Check: membership of the three names.
        """
        skip = expand_skip_quantize(self.model, ["pts_backbone.block*"], log=False)
        self.assertIn("pts_backbone.block", skip)
        self.assertIn("pts_backbone.block.0", skip)
        self.assertNotIn("pts_backbone.conv1", skip)

    def test_a_pattern_without_a_match_is_an_error(self) -> None:
        """Test that a pattern matching no module is refused.

        Input: the pattern ``does_not_exist*``.
        Expected: ``ValueError`` naming the pattern.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "does_not_exist"):
            expand_skip_quantize(self.model, ["does_not_exist*"], log=True)

    def test_empty_patterns_yield_empty_set(self) -> None:
        """Test that no pattern skips nothing.

        Input: an empty pattern list.
        Expected: an empty set.
        Check: the result equals ``set()``.
        """
        self.assertEqual(expand_skip_quantize(self.model, [], log=False), set())
