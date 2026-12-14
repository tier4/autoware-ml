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

"""Unit tests for the device helpers of the deployment."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from autoware_ml.deployment.devices import pinned_cuda_device


class TestPinnedCudaDevice(unittest.TestCase):
    """A CUDA device with its index fixed."""

    def test_pinned_cuda_device_fixes_the_index_of_a_bare_cuda(self) -> None:
        """Test that a CUDA device without an index becomes the current device.

        Input: ``"cuda"`` and ``torch.device("cuda")``, with ``torch.cuda.current_device``
            patched to answer 3.
        Expected: ``cuda:3`` for both.
        Check: the returned devices.
        """
        with patch.object(torch.cuda, "current_device", lambda: 3):
            self.assertEqual(pinned_cuda_device("cuda"), torch.device("cuda", 3))
            self.assertEqual(pinned_cuda_device(torch.device("cuda")), torch.device("cuda", 3))

    def test_pinned_cuda_device_keeps_a_given_index(self) -> None:
        """Test that a CUDA device with an index is returned as it is, whatever is current.

        Input: ``"cuda:1"``.
        Expected: ``torch.device("cuda", 1)``.
        Check: the returned device.
        """
        self.assertEqual(pinned_cuda_device("cuda:1"), torch.device("cuda", 1))

    def test_pinned_cuda_device_refuses_another_device(self) -> None:
        """Test that a device that is not a CUDA device is refused.

        Input: ``"cpu"``.
        Expected: ValueError naming the device.
        Check: the error message.
        """
        with self.assertRaisesRegex(ValueError, "Expected a CUDA device, got cpu"):
            pinned_cuda_device("cpu")


if __name__ == "__main__":
    unittest.main()
