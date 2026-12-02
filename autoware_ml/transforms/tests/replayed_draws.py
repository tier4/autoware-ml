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

"""One sequence of uniform draws served to NumPy and to torch alike.

The transforms ported from torchvision draw from NumPy, torchvision draws from torch. Serving
both the same uniform values in the order they ask for them makes a port that draws in the
official order and maps the draws the official way sample exactly the official parameters.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import itertools
import math
from unittest import mock

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torchvision.transforms import v2


class ReplayedDraws:
    """Serve a fixed sequence of uniform values in [0, 1) to NumPy or torch random calls.

    Integers, ranges and permutations are mapped from one value each, the same way on both
    sides. Pick values exact in float32, such as multiples of 1/1024, so torch computes with
    them as NumPy does.
    """

    def __init__(self, values: Sequence[float]) -> None:
        """Initialize the replay.

        Args:
            values: Uniform values in [0, 1), served in order.
        """
        self._values = list(values)
        self.position = 0

    def _next(self, count: int) -> list[float]:
        """Take the next values.

        Args:
            count: Number of values to take.

        Returns:
            The values, in order.
        """
        values = self._values[self.position : self.position + count]
        self.position += count
        return values

    def _permutation(self, size: int) -> list[int]:
        """Map the next value onto a permutation.

        Args:
            size: Number of permuted items.

        Returns:
            The permutation of ``range(size)`` the value selects.
        """
        index = int(self._next(1)[0] * math.factorial(size))
        return list(next(itertools.islice(itertools.permutations(range(size)), index, None)))

    def numpy_rand(self, *shape: int) -> float | npt.NDArray[np.float64]:
        """Stand in for ``np.random.rand``.

        Args:
            shape: Shape of the draw, none for a scalar.

        Returns:
            The next value, or the next values in that shape.
        """
        if not shape:
            return self._next(1)[0]
        return np.array(self._next(math.prod(shape))).reshape(shape)

    def numpy_randint(self, high: int) -> int:
        """Stand in for ``np.random.randint(high)``.

        Args:
            high: Exclusive upper bound.

        Returns:
            The integer the next value selects.
        """
        return int(self._next(1)[0] * high)

    def numpy_uniform(self, low: float, high: float) -> float:
        """Stand in for ``np.random.uniform(low, high)``.

        Args:
            low: Lower bound.
            high: Upper bound.

        Returns:
            The next value mapped onto the range.
        """
        return low + self._next(1)[0] * (high - low)

    def numpy_permutation(self, size: int) -> npt.NDArray[np.int64]:
        """Stand in for ``np.random.permutation(size)``.

        Args:
            size: Number of permuted items.

        Returns:
            The permutation the next value selects.
        """
        return np.array(self._permutation(size))

    def torch_rand(self, *size: int | Sequence[int], **_: object) -> Tensor:
        """Stand in for ``torch.rand``.

        Args:
            size: Shape of the draw, as integers or one sequence; ``()`` for a scalar.
            _: Keyword arguments of ``torch.rand``, ignored.

        Returns:
            The next values in that shape, float32.
        """
        shape = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else size
        values = self._next(math.prod(shape))
        return torch.tensor(values, dtype=torch.float32).reshape(shape)

    def torch_randint(self, low: int, high: int, size: Sequence[int]) -> Tensor:
        """Stand in for ``torch.randint(low=low, high=high, size=size)``.

        Args:
            low: Inclusive lower bound.
            high: Exclusive upper bound.
            size: Shape of the draw.

        Returns:
            The integers the next values select.
        """
        values = self._next(math.prod(size))
        return torch.tensor([low + int(value * (high - low)) for value in values]).reshape(size)

    def torch_randperm(self, size: int, **_: object) -> Tensor:
        """Stand in for ``torch.randperm(size)``.

        Args:
            size: Number of permuted items.
            _: Keyword arguments of ``torch.randperm``, ignored.

        Returns:
            The permutation the next value selects.
        """
        return torch.tensor(self._permutation(size))

    @contextlib.contextmanager
    def serve_numpy(self) -> Iterator[None]:
        """Serve the values to the random functions of NumPy within the context.

        Yields:
            Nothing; the functions are restored on exit.
        """
        with mock.patch.multiple(
            np.random,
            rand=self.numpy_rand,
            randint=self.numpy_randint,
            uniform=self.numpy_uniform,
            permutation=self.numpy_permutation,
        ):
            yield

    @contextlib.contextmanager
    def serve_torch(self) -> Iterator[None]:
        """Serve the values to torch and to the factor draw of torchvision within the context.

        Yields:
            Nothing; the functions are restored on exit.
        """
        with (
            mock.patch.multiple(
                torch,
                rand=self.torch_rand,
                randint=self.torch_randint,
                randperm=self.torch_randperm,
            ),
            mock.patch.object(v2.ColorJitter, "_generate_value", self.numpy_uniform),
        ):
            yield
