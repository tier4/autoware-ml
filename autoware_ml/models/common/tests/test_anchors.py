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

"""Tests for the anchors a head starts from."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from autoware_ml.models.common.anchors import Anchors, empty_anchors
from autoware_ml.utils.checkpoints import load_matching_weights


class TestAnchors(unittest.TestCase):
    """The anchors are state of the head, trained or not, loaded with their ready flag."""

    def test_trainable_anchors_are_a_parameter_and_the_others_a_buffer(self) -> None:
        """
        Input: trainable and fixed anchors.
        Expected: both are in the state dict with their flag, only the first are a parameter.
        """
        trained = Anchors((2, 3), trainable=True)
        fixed = Anchors((2, 3), trainable=False)

        self.assertEqual([name for name, _ in trained.named_parameters()], ["anchors"])
        self.assertEqual(list(fixed.named_parameters()), [])
        for anchors in (trained, fixed):
            self.assertEqual(set(anchors.state_dict()), {"anchors", "ready"})

    def test_filled_anchors_hold_the_values_and_are_ready(self) -> None:
        """
        Input: empty anchors filled with float32 values.
        Expected: the anchors hold the values and are marked ready.
        """
        anchors = Anchors((2, 3), trainable=True)

        anchors.fill(np.full((2, 3), 4.0, dtype=np.float32))

        torch.testing.assert_close(anchors.anchors.detach(), torch.full((2, 3), 4.0))
        self.assertTrue(bool(anchors.ready))

    def test_anchors_of_another_shape_are_refused(self) -> None:
        """
        Input: four values for anchors of two rows of three.
        Expected: ValueError naming both shapes, the anchors stay empty.
        """
        anchors = Anchors((2, 3), trainable=True)

        with self.assertRaisesRegex(ValueError, r"shape \(4,\), the head expects \(2, 3\)"):
            anchors.fill(np.zeros(4, dtype=np.float32))
        self.assertFalse(bool(anchors.ready))

    def test_the_anchors_and_their_ready_flag_load_together(self) -> None:
        """
        Input: the state of filled anchors without the anchors, or without their flag.
        Expected: the flag would vouch for anchors that did not load, or loaded anchors would be
          rebuilt from the data, so the load is refused with the missing key.
        """
        filled = Anchors((2, 3), trainable=True)
        filled.ready.fill_(True)
        for left_out in ("anchors", "ready"):
            with self.subTest(left_out=left_out):
                partial = {
                    key: value for key, value in filled.state_dict().items() if key != left_out
                }
                with self.assertRaisesRegex(ValueError, left_out):
                    Anchors((2, 3), trainable=True).load_state_dict(partial, strict=False)

    def test_anchors_skipped_for_their_shape_refuse_the_load(self) -> None:
        """
        Input: weights whose ready anchors have another shape, loaded skipping mismatched shapes.
        Expected: the skip drops the anchors but keeps their ready flag, so the load is refused.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.ckpt"
            state = {"anchors": torch.zeros(4), "ready": torch.tensor(True)}
            torch.save({"state_dict": state}, path)

            with self.assertRaisesRegex(ValueError, "anchors"):
                load_matching_weights(
                    Anchors((2, 3), trainable=True), path, skip_mismatched_shapes=True
                )

    def test_empty_anchors_lists_the_empty_modules_in_module_order(self) -> None:
        """
        Input: a model with two anchor modules, the first filled and the second empty, and a
          third empty one inside a child module.
        Expected: the names of the two empty modules, in module order.
        """
        model = torch.nn.Module()
        model.first = Anchors((2, 3), trainable=True)
        model.first.fill(np.zeros((2, 3), dtype=np.float32))
        model.second = Anchors((2, 3), trainable=False)
        model.child = torch.nn.Module()
        model.child.third = Anchors((2, 3), trainable=True)

        self.assertEqual(empty_anchors(model), ["second", "child.third"])
