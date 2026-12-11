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

"""Tests for resuming a streaming datamodule in another layout."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from autoware_ml.datamodule.streaming_data_module import StreamingDataModule
from autoware_ml.resume.data_loader import LoaderPosition

TOTAL_FRAMES = 100


def _loader(num_replicas: int, batch_size: int) -> mock.MagicMock:
    loader = mock.MagicMock()
    loader.resumable_sampler = SimpleNamespace(num_replicas=num_replicas, total_frames=TOTAL_FRAMES)
    loader.samples_per_batch = batch_size
    return loader


def _datamodule(position: LoaderPosition) -> StreamingDataModule:
    datamodule = object.__new__(StreamingDataModule)
    datamodule._train_loader_state = position
    datamodule._train_loader = None
    return datamodule


class TestStreamingResumeLayout(unittest.TestCase):
    def test_an_epoch_end_position_is_dropped_in_another_layout(self) -> None:
        """
        Input: a position at the end of epoch 3 saved on 8 ranks x 2 lanes (7 rounds of 100
            frames), resumed on 16 ranks x 2 lanes.
        Expected: no position is handed to the loader, the next epoch lays out its lanes afresh.
        """
        datamodule = _datamodule(
            LoaderPosition(epoch=3, batches_yielded=7, batch_size=2, num_replicas=8)
        )
        loader = _loader(num_replicas=16, batch_size=2)
        datamodule._attach_train_loader(loader)
        loader.resume_from.assert_not_called()
        self.assertIs(datamodule._train_loader, loader)

    def test_a_mid_epoch_position_in_another_layout_is_refused(self) -> None:
        datamodule = _datamodule(
            LoaderPosition(epoch=3, batches_yielded=4, batch_size=2, num_replicas=8)
        )
        with self.assertRaisesRegex(ValueError, "inside an epoch"):
            datamodule._attach_train_loader(_loader(num_replicas=16, batch_size=2))

    def test_the_same_layout_resumes_the_position(self) -> None:
        position = LoaderPosition(epoch=3, batches_yielded=4, batch_size=2, num_replicas=8)
        datamodule = _datamodule(position)
        loader = _loader(num_replicas=8, batch_size=2)
        datamodule._attach_train_loader(loader)
        loader.resume_from.assert_called_once_with(position)


if __name__ == "__main__":
    unittest.main()
