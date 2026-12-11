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


"""Tests for the anchor cache of the recipes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from collections.abc import Sequence
from types import MappingProxyType, SimpleNamespace

import numpy as np
from jaxtyping import Float

from autoware_ml.datamodule.anchors.base import AnchorRecipe
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.tasks import TaskType


class _CountingRecipe(AnchorRecipe):
    """Recipe that counts its builds."""

    name = "counting"
    task_types = (TaskType.DETECTION3D,)

    def __init__(self, cache_path: str, seed: int = 0, split: SplitType = SplitType.TRAIN) -> None:
        super().__init__(cache_path, split)
        self.seed = seed
        self.builds = 0

    def hash_repr(self) -> str:
        return f"_CountingRecipe(seed={self.seed})"

    def build(self, datasets: Sequence[tuple]) -> dict[str, Float[np.ndarray, "..."]]:
        self.builds += 1
        return {"anchors": np.full((2, 3), self.seed, dtype=np.float64)}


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


class TestAnchorCache(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    def test_the_anchors_are_built_once_and_read_back(self) -> None:
        """
        Input: a recipe prepared twice on the same split, then loaded.
        Expected: one build, a float32 cache file alone under the cache path with the permissions of a
        plainly written file, the arrays read back.
        """
        recipe = _CountingRecipe(str(self.tmp_path))
        split = _datamodule("db-a")

        recipe.prepare(split)
        recipe.prepare(split)
        arrays = recipe.load(split)

        self.assertEqual(recipe.builds, 1)
        self.assertEqual(list(self.tmp_path.iterdir()), [recipe.cache_file(split)])
        reference = self.tmp_path / "reference"
        reference.write_bytes(b"")
        self.assertEqual(recipe.cache_file(split).stat().st_mode, reference.stat().st_mode)
        self.assertEqual(arrays["anchors"].dtype, np.float32)
        np.testing.assert_array_equal(arrays["anchors"], np.zeros((2, 3)))

    def test_the_cache_key_follows_the_recipe_and_the_data(self) -> None:
        """
        Input: one recipe on two databases and a recipe with another seed.
        Expected: three different cache files.
        """
        files = {
            _CountingRecipe(str(self.tmp_path)).cache_file(_datamodule("db-a")),
            _CountingRecipe(str(self.tmp_path)).cache_file(_datamodule("db-b")),
            _CountingRecipe(str(self.tmp_path), seed=1).cache_file(_datamodule("db-a")),
        }
        self.assertEqual(len(files), 3)

    def test_the_cache_key_follows_the_splitter(self) -> None:
        """
        Input: one recipe on one database split by two splitters.
        Expected: two cache files, the splitters select other training records.
        """
        recipe = _CountingRecipe(str(self.tmp_path))

        self.assertNotEqual(
            recipe.cache_file(_datamodule("db-a", splitter="FirstSplitter()")),
            recipe.cache_file(_datamodule("db-a", splitter="SecondSplitter()")),
        )

    def test_loading_anchors_that_were_not_built_raises(self) -> None:
        """
        Input: a recipe loaded before any preparation.
        Expected: a FileNotFoundError.
        """
        with self.assertRaisesRegex(FileNotFoundError, "prepare_data"):
            _CountingRecipe(str(self.tmp_path)).load(_datamodule("db-a"))

    def test_the_cache_key_follows_the_split(self) -> None:
        """
        Input: one recipe on the training split and one on the test split, both of one database.
        Expected: two cache files, each split reads other records.
        """
        datamodule = _DataModule(
            {
                SplitType.TRAIN: [_source("db-a", {TaskType.DETECTION3D: "a"})],
                SplitType.TEST: [_source("db-a", {TaskType.DETECTION3D: "a"})],
            }
        )
        train = _CountingRecipe(str(self.tmp_path)).cache_file(datamodule)
        test = _CountingRecipe(str(self.tmp_path), split=SplitType.TEST).cache_file(datamodule)

        self.assertNotEqual(train, test)

    def test_the_cache_key_follows_the_task_settings(self) -> None:
        """
        Input: one recipe on one database whose detection task changes a setting.
        Expected: two cache files, the task reads the records differently.
        """
        recipe = _CountingRecipe(str(self.tmp_path))

        def cache_file(setting: str):
            sources = [_source("db-a", {TaskType.DETECTION3D: setting})]
            return recipe.cache_file(_DataModule({SplitType.TRAIN: sources}))

        self.assertNotEqual(cache_file("a"), cache_file("b"))

    def test_a_recipe_reads_the_sources_building_its_tasks(self) -> None:
        """
        Input: a split with a detection source and a segmentation source.
        Expected: the detection recipe reads the first only.
        """
        detection = _source("det", {TaskType.DETECTION3D: "a"})
        segmentation = _source("seg", {TaskType.SEGMENTATION3D: "s"})
        datamodule = _DataModule({SplitType.TRAIN: [detection, segmentation]})

        self.assertEqual(_CountingRecipe(str(self.tmp_path)).datasets(datamodule), [detection])

    def test_tasks_no_source_builds_are_refused(self) -> None:
        """
        Input: a split whose only source builds the segmentation task.
        Expected: the detection recipe finds no data and says so.
        """
        datamodule = _DataModule(
            {SplitType.TRAIN: [_source("seg", {TaskType.SEGMENTATION3D: "s"})]}
        )

        with self.assertRaisesRegex(ValueError, "No train dataset builds"):
            _CountingRecipe(str(self.tmp_path)).prepare(datamodule)

    def test_a_recipe_without_a_build_raises(self) -> None:
        """
        Input: a recipe subclass that implements neither hook.
        Expected: NotImplementedError naming the subclass.
        """

        class _Empty(AnchorRecipe):
            name = "empty"
            task_types = (TaskType.DETECTION3D,)

        with self.assertRaisesRegex(NotImplementedError, "_Empty must implement hash_repr"):
            _Empty(str(self.tmp_path)).prepare(_datamodule("db-a"))
