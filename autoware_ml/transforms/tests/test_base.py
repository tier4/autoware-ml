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

"""Unit tests for the checks BaseTransform shares with the transforms."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.transforms.base import BaseTransform


class IdentityTransform(BaseTransform):
    """Transform that returns its sample as it is."""

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        return model_gt_sample


class TestValidateFillValues(unittest.TestCase):
    """Fill values against the type of the images."""

    def test_accepts_the_values_the_images_can_hold(self) -> None:
        """Test that a value which is written unchanged passes.

        Input: a value in unit range for float32 images, and both ends of [0, 255] for uint8 ones,
        as one value and as one per channel.
        Expected: no error.
        """
        transform = IdentityTransform()
        transform._validate_fill_values(0.485, torch.float32)
        transform._validate_fill_values(torch.tensor([0.485, 0.456, 0.406]), torch.float32)
        transform._validate_fill_values(255.0, torch.uint8)
        transform._validate_fill_values(torch.tensor([0.0, 116.0, 255.0]), torch.uint8)

    def test_rejects_images_that_are_neither_float32_nor_uint8(self) -> None:
        """Test that an image type no transform serves is not passed unchecked.

        Input: a fill value of 0, which every type holds, for int64, float64 and float16 images.
        Expected: ValueError naming the transform and the type.
        """
        for dtype in (torch.int64, torch.float64, torch.float16):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, f"IdentityTransform.*got {dtype}"):
                    IdentityTransform()._validate_fill_values(0.0, dtype)


if __name__ == "__main__":
    unittest.main()
