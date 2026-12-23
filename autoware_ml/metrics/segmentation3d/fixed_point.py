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

# cspell:ignore rint
"""Sums of per-point values that do not depend on the order of the points.

A floating-point sum rounds after every addition, so adding the frames of a split rank by rank
gives another last digit than adding them one after another. Integers add exactly. Each value is
rounded once to a multiple of ``2**-32``, and the integers are summed.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int64

FIXED_POINT_ONE = 2**32


def to_fixed_point(values: Float[np.ndarray, " num_points"]) -> Int64[np.ndarray, " num_points"]:
    """Round values in ``[0, 1]`` to integer multiples of ``1 / FIXED_POINT_ONE``.

    An ``int64`` sum of them holds two billion points, enough for a frame. Sum the frames of a
    split as Python integers, which have no limit.

    Args:
        values: Values in ``[0, 1]``, such as a confidence or a normalized entropy.

    Returns:
        The multiples. Divide their sum by ``FIXED_POINT_ONE`` to get the sum of the values.
    """
    return np.rint(values.astype(np.float64) * FIXED_POINT_ONE).astype(np.int64)
