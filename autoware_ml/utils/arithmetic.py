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

"""Arithmetic helpers."""

import math


def safe_division(numerator: float, denominator: float) -> float:
    """
    Quotient of two numbers, NaN for a zero denominator.

    Args:
      numerator: Number to divide.
      denominator: Number to divide by.

    Returns:
      The quotient, NaN when ``denominator`` is zero.
    """
    return numerator / denominator if denominator else math.nan
