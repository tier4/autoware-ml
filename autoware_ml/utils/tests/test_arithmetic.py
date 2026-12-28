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

"""Tests of the arithmetic helpers."""

import math
import unittest

from autoware_ml.utils.arithmetic import safe_division


class TestSafeDivision(unittest.TestCase):
    def test_divides_by_a_non_zero_denominator(self) -> None:
        """
        Input: 3 divided by 4.
        Expected: 0.75.
        """
        self.assertEqual(safe_division(3, 4), 0.75)

    def test_zero_denominator_gives_nan(self) -> None:
        """
        Input: 3 divided by 0.
        Expected: NaN instead of a ZeroDivisionError.
        """
        self.assertTrue(math.isnan(safe_division(3, 0)))
