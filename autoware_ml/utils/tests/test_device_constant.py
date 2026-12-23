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

"""Tests for the device constant cache."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.utils.device_constant import device_constant


class TestDeviceConstant(unittest.TestCase):
    def test_a_constant_is_built_once(self) -> None:
        """
        Input: the same values, dtype and device twice, then another dtype.
        Expected: the first two calls return one tensor with the values, the third a new one.
        """
        device = torch.device("cpu")
        first = device_constant((1.0, 2.0), torch.float32, device)
        second = device_constant((1.0, 2.0), torch.float32, device)
        other = device_constant((1.0, 2.0), torch.float64, device)

        self.assertIs(first, second)
        self.assertTrue(torch.equal(first, torch.tensor([1.0, 2.0])))
        self.assertIsNot(first, other)
        self.assertEqual(other.dtype, torch.float64)

    def test_tracing_gets_a_fresh_constant(self) -> None:
        """
        Input: a traced function that adds a constant, traced after the constant was cached.
        Expected: the trace runs and matches eager, it holds no tensor of the cache.
        """
        device = torch.device("cpu")
        cached = device_constant((3.0,), torch.float32, device)

        made = []

        def add(x: torch.Tensor) -> torch.Tensor:
            made.append(device_constant((3.0,), torch.float32, device))
            return x + made[-1]

        traced = torch.jit.trace(add, torch.zeros(2))

        self.assertIsNot(made[0], cached)
        self.assertTrue(torch.equal(traced(torch.ones(2)), torch.ones(2) + cached))

    def test_signed_zero_and_nan_are_their_own_constants(self) -> None:
        """
        Input: 0.0 and -0.0 requested after each other, then NaN twice.
        Expected: -0.0 keeps its sign, so 1 / x gives -inf, and NaN is cached as a value.
        Before the fix the -0.0 request returned the cached +0.0 tensor.
        """
        device = torch.device("cpu")
        positive = device_constant((0.0,), torch.float32, device)
        negative = device_constant((-0.0,), torch.float32, device)
        nan = float("nan")

        self.assertTrue(torch.signbit(negative).item())
        self.assertEqual((1.0 / negative).item(), float("-inf"))
        self.assertIsNot(positive, negative)
        self.assertIs(
            device_constant((nan,), torch.float32, device),
            device_constant((nan,), torch.float32, device),
        )

    def test_a_constant_cached_in_inference_mode_trains(self) -> None:
        """
        Input: a constant first requested under inference mode, as a validation pass before
        training requests it, then divided into a tensor that requires grad.
        Expected: the cached constant is a normal tensor and the division backpropagates.
        """
        device = torch.device("cpu")
        with torch.inference_mode():
            device_constant((4.0, 5.0), torch.float32, device)
        constant = device_constant((4.0, 5.0), torch.float32, device)
        x = torch.ones(2, requires_grad=True)

        (x / constant).sum().backward()

        self.assertFalse(constant.is_inference())
        self.assertTrue(torch.allclose(x.grad, torch.tensor([0.25, 0.2])))
