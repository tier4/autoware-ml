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


"""Tests for the anchors a head derives from the data."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import torch
from jaxtyping import Float

from autoware_ml.datamodule.anchors.anchor_base import AnchorBase
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.tasks import TaskType
from autoware_ml.utils.checkpoints import load_matching_weights


class _CountingAnchor(AnchorBase):
    """Anchors of two rows of three values, the seed everywhere, that count their builds."""

    name = "counting"
    task_types = (TaskType.DETECTION3D,)

    def __init__(
        self,
        cache_path: str,
        seed: int = 0,
        split: SplitType = SplitType.TRAIN,
        trainable: bool = True,
    ) -> None:
        super().__init__(cache_path, (2, 3), trainable, split)
        self.seed = seed
        self.builds = 0

    def hash_repr(self) -> str:
        return f"_CountingAnchor(seed={self.seed})"

    def build(self, datasets: Sequence[tuple]) -> Float[np.ndarray, "2 3"]:
        self.builds += 1
        return np.full((2, 3), self.seed, dtype=np.float64)


class _Task:
    """A dataset task stand-in with fixed settings."""

    def __init__(self, settings: str) -> None:
        self.settings = settings

    def hash_repr(self) -> str:
        return f"_Task({self.settings})"


def _source(database_hash: str, tasks: dict[TaskType, str]) -> tuple:
    """Database and bound dataset of one source building the given tasks."""
    dataset = SimpleNamespace(
        dataset_tasks=MappingProxyType({task: _Task(value) for task, value in tasks.items()})
    )
    return SimpleNamespace(database_hash=database_hash), dataset


class _DataModule:
    """Datamodule stand-in serving fixed sources per split."""

    def __init__(self, splits: dict[SplitType, list[tuple]], splitter: str = "splitter") -> None:
        self.splits = splits
        self.splitter = splitter

    def split_datasets(self, split: SplitType) -> list[tuple]:
        return self.splits.get(split, [])


def _datamodule(*database_hashes: str, splitter: str = "splitter") -> _DataModule:
    """Datamodule whose training split holds one detection source per database."""
    sources = [_source(name, {TaskType.DETECTION3D: "a"}) for name in database_hashes]
    return _DataModule({SplitType.TRAIN: sources}, splitter)


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)


class TestAnchorCache(_TempDirTestCase):
    """The anchors are built into the cache once per key and filled from there."""

    def test_the_anchors_are_built_once_and_filled_from_the_cache(self) -> None:
        """
        Input: anchors prepared twice on the same split, then filled.
        Expected: one build, a cache file alone under the cache path with the permissions of a
        plainly written file, float32 anchors of the built values, marked ready.
        """
        anchors = _CountingAnchor(str(self.tmp_path), seed=4)
        split = _datamodule("db-a")

        anchors.prepare(split)
        anchors.prepare(split)
        anchors.fill(split)

        self.assertEqual(anchors.builds, 1)
        self.assertEqual(list(self.tmp_path.iterdir()), [anchors.cache_file(split)])
        reference = self.tmp_path / "reference"
        reference.write_bytes(b"")
        self.assertEqual(anchors.cache_file(split).stat().st_mode, reference.stat().st_mode)
        self.assertEqual(anchors.load(split).dtype, np.float32)
        torch.testing.assert_close(anchors.anchors.detach(), torch.full((2, 3), 4.0))
        self.assertTrue(bool(anchors.ready))

    def test_the_cache_key_follows_the_settings_and_the_data(self) -> None:
        """
        Input: one anchor setting on two databases and another seed.
        Expected: three different cache files.
        """
        files = {
            _CountingAnchor(str(self.tmp_path)).cache_file(_datamodule("db-a")),
            _CountingAnchor(str(self.tmp_path)).cache_file(_datamodule("db-b")),
            _CountingAnchor(str(self.tmp_path), seed=1).cache_file(_datamodule("db-a")),
        }
        self.assertEqual(len(files), 3)

    def test_the_cache_key_follows_the_splitter(self) -> None:
        """
        Input: one database split by two splitters.
        Expected: two cache files, the splitters select other training records.
        """
        anchors = _CountingAnchor(str(self.tmp_path))

        self.assertNotEqual(
            anchors.cache_file(_datamodule("db-a", splitter="FirstSplitter()")),
            anchors.cache_file(_datamodule("db-a", splitter="SecondSplitter()")),
        )

    def test_the_cache_key_follows_the_split(self) -> None:
        """
        Input: anchors of the training split and of the test split, both of one database.
        Expected: two cache files, each split reads other records.
        """
        datamodule = _DataModule(
            {
                SplitType.TRAIN: [_source("db-a", {TaskType.DETECTION3D: "a"})],
                SplitType.TEST: [_source("db-a", {TaskType.DETECTION3D: "a"})],
            }
        )
        train = _CountingAnchor(str(self.tmp_path)).cache_file(datamodule)
        test = _CountingAnchor(str(self.tmp_path), split=SplitType.TEST).cache_file(datamodule)

        self.assertNotEqual(train, test)

    def test_the_cache_key_follows_the_task_settings(self) -> None:
        """
        Input: one database whose detection task changes a setting.
        Expected: two cache files, the task reads the records differently.
        """
        anchors = _CountingAnchor(str(self.tmp_path))

        def cache_file(setting: str) -> Path:
            sources = [_source("db-a", {TaskType.DETECTION3D: setting})]
            return anchors.cache_file(_DataModule({SplitType.TRAIN: sources}))

        self.assertNotEqual(cache_file("a"), cache_file("b"))

    def test_filling_anchors_that_were_not_built_raises(self) -> None:
        """
        Input: anchors filled before any preparation.
        Expected: a FileNotFoundError pointing at prepare_data.
        """
        with self.assertRaisesRegex(FileNotFoundError, "prepare_data"):
            _CountingAnchor(str(self.tmp_path)).fill(_datamodule("db-a"))

    def test_cached_anchors_of_another_shape_are_refused(self) -> None:
        """
        Input: a cache file of four values for anchors of two rows of three.
        Expected: ValueError naming both shapes, the anchors stay empty.
        """
        anchors = _CountingAnchor(str(self.tmp_path))
        split = _datamodule("db-a")
        np.save(anchors.cache_file(split), np.zeros(4, dtype=np.float32))

        with self.assertRaisesRegex(ValueError, r"shape \(4,\), the head expects \(2, 3\)"):
            anchors.fill(split)
        self.assertFalse(bool(anchors.ready))

    def test_the_anchors_read_the_sources_building_their_tasks(self) -> None:
        """
        Input: a split with a detection source and a segmentation source.
        Expected: the detection anchors read the first only.
        """
        detection = _source("det", {TaskType.DETECTION3D: "a"})
        segmentation = _source("seg", {TaskType.SEGMENTATION3D: "s"})
        datamodule = _DataModule({SplitType.TRAIN: [detection, segmentation]})

        self.assertEqual(_CountingAnchor(str(self.tmp_path)).datasets(datamodule), [detection])

    def test_tasks_no_source_builds_are_refused(self) -> None:
        """
        Input: a split whose only source builds the segmentation task.
        Expected: the detection anchors find no data and say so.
        """
        datamodule = _DataModule(
            {SplitType.TRAIN: [_source("seg", {TaskType.SEGMENTATION3D: "s"})]}
        )

        with self.assertRaisesRegex(ValueError, "No train dataset builds"):
            _CountingAnchor(str(self.tmp_path)).prepare(datamodule)

    def test_anchors_without_a_build_raise(self) -> None:
        """
        Input: an anchor subclass that implements neither hook.
        Expected: NotImplementedError naming the subclass.
        """

        class _Empty(AnchorBase):
            name = "empty"
            task_types = (TaskType.DETECTION3D,)

        with self.assertRaisesRegex(NotImplementedError, "_Empty must implement hash_repr"):
            _Empty(str(self.tmp_path), (1,), trainable=False).prepare(_datamodule("db-a"))


class TestAnchorState(_TempDirTestCase):
    """The anchors are state of the head, trained or not, loaded with their ready flag."""

    def test_trainable_anchors_are_a_parameter_and_the_others_a_buffer(self) -> None:
        """
        Input: trainable and fixed anchors.
        Expected: both are in the state dict with their flag, only the first are a parameter.
        """
        trained = _CountingAnchor(str(self.tmp_path), trainable=True)
        fixed = _CountingAnchor(str(self.tmp_path), trainable=False)

        self.assertEqual([name for name, _ in trained.named_parameters()], ["anchors"])
        self.assertEqual(list(fixed.named_parameters()), [])
        for anchors in (trained, fixed):
            self.assertEqual(set(anchors.state_dict()), {"anchors", "ready"})

    def test_the_anchors_and_their_ready_flag_load_together(self) -> None:
        """
        Input: the state of filled anchors without the anchors, or without their flag.
        Expected: the flag would vouch for anchors that did not load, or loaded anchors would be
          rebuilt from the cache, so the load is refused with the missing key.
        """
        filled = _CountingAnchor(str(self.tmp_path))
        filled.ready.fill_(True)
        for left_out in ("anchors", "ready"):
            with self.subTest(left_out=left_out):
                partial = {
                    key: value for key, value in filled.state_dict().items() if key != left_out
                }
                with self.assertRaisesRegex(ValueError, left_out):
                    _CountingAnchor(str(self.tmp_path)).load_state_dict(partial, strict=False)

    def test_anchors_skipped_for_their_shape_refuse_the_load(self) -> None:
        """
        Input: weights whose ready anchors have another shape, loaded skipping mismatched shapes.
        Expected: the skip drops the anchors but keeps their ready flag, so the load is refused.
        """
        path = self.tmp_path / "weights.ckpt"
        torch.save({"state_dict": {"anchors": torch.zeros(4), "ready": torch.tensor(True)}}, path)

        with self.assertRaisesRegex(ValueError, "anchors"):
            load_matching_weights(
                _CountingAnchor(str(self.tmp_path)), path, skip_mismatched_shapes=True
            )
