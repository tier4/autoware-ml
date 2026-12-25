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

"""Tests for the callback filling the anchors of a model from the data."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import torch
from jaxtyping import Float
from lightning.pytorch.callbacks import Callback, WeightAveraging

from autoware_ml.anchors.anchor_builder import AnchorBuilder
from autoware_ml.callbacks.anchor_filling import AnchorFilling
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.models.common.anchors import Anchors
from autoware_ml.types.dataset import SplitType
from autoware_ml.types.tasks import TaskType


class _CountingBuilder(AnchorBuilder):
    """Anchors of two rows of three values, the seed everywhere, that count their builds."""

    name = "counting"
    task_types = (TaskType.DETECTION3D,)

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.builds = 0
        self.datasets: Sequence = ()

    def hash_repr(self) -> str:
        return f"_CountingBuilder(seed={self.seed})"

    def build(self, datasets: Sequence) -> Float[np.ndarray, "2 3"]:
        self.builds += 1
        self.datasets = datasets
        return np.full((2, 3), self.seed, dtype=np.float64)


class _Task:
    """A dataset task stand-in with fixed settings."""

    def __init__(self, settings: str) -> None:
        self.settings = settings

    def hash_repr(self) -> str:
        return f"_Task({self.settings})"


def _source(database_hash: str, tasks: dict[TaskType, str]) -> tuple:
    """Database and bound dataset of one source with the given dataset tasks."""
    dataset = SimpleNamespace(
        dataset_tasks=MappingProxyType({task: _Task(value) for task, value in tasks.items()})
    )
    return SimpleNamespace(database_hash=database_hash), dataset


def _datamodule(splits: dict[SplitType, list[tuple]], splitter: str = "splitter") -> DataModule:
    """DataModule serving fixed sources per split."""
    datamodule = DataModule.__new__(DataModule)
    datamodule.splitter = splitter
    datamodule.split_datasets = lambda split: splits.get(split, [])
    return datamodule


def _detection(*database_hashes: str, splitter: str = "splitter") -> DataModule:
    """DataModule whose training split holds one detection source per database."""
    sources = [_source(name, {TaskType.DETECTION3D: "a"}) for name in database_hashes]
    return _datamodule({SplitType.TRAIN: sources}, splitter)


def _trainer(
    datamodule: object, local_rank: int = 0, callbacks: Sequence[Callback] = ()
) -> SimpleNamespace:
    """Trainer stand-in of one rank, counting its barriers, with the callbacks before the tested
    one."""
    trainer = SimpleNamespace(
        datamodule=datamodule, local_rank=local_rank, barriers=0, callbacks=[*callbacks]
    )

    def barrier() -> None:
        trainer.barriers += 1

    trainer.strategy = SimpleNamespace(barrier=barrier)
    return trainer


def _model() -> torch.nn.Module:
    """A model whose head holds empty anchors of two rows of three."""
    model = torch.nn.Module()
    model.head = torch.nn.Module()
    model.head.anchor = Anchors((2, 3), trainable=True)
    return model


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    def callback(self, builder: AnchorBuilder, **kwargs) -> AnchorFilling:
        return AnchorFilling(str(self.tmp_path), {"head.anchor": builder}, **kwargs)


class TestAnchorFilling(_TempDirTestCase):
    """The callback builds the anchors once into the cache and fills every rank from there."""

    def test_the_anchors_are_built_once_and_filled_from_the_cache(self) -> None:
        """
        Input: two models trained from scratch on one split, set up like two runs.
        Expected: one build, a cache file alone under the cache path with the permissions of a
        plainly written file, float32 anchors of the built values in both models, marked ready.
        """
        builder = _CountingBuilder(seed=4)
        callback = self.callback(builder)
        trainer = _trainer(_detection("db-a"))
        models = [_model(), _model()]

        for model in models:
            callback.setup(trainer, model, "fit")

        self.assertEqual(builder.builds, 1)
        cache_files = list(self.tmp_path.iterdir())
        self.assertEqual(len(cache_files), 1)
        reference = self.tmp_path / "reference"
        reference.write_bytes(b"")
        self.assertEqual(cache_files[0].stat().st_mode, reference.stat().st_mode)
        self.assertEqual(np.load(cache_files[0]).dtype, np.float32)
        for model in models:
            torch.testing.assert_close(model.head.anchor.anchors.detach(), torch.full((2, 3), 4.0))
            self.assertTrue(bool(model.head.anchor.ready))

    def test_only_the_first_rank_of_a_node_builds_and_every_rank_waits(self) -> None:
        """
        Input: the first rank and another rank of one node set up together.
        Expected: the first rank builds, both pass the barrier before reading the cache.
        """
        builder = _CountingBuilder()
        callback = self.callback(builder)
        first, other = _trainer(_detection("db-a")), _trainer(_detection("db-a"), local_rank=1)

        callback.setup(first, _model(), "fit")
        callback.setup(other, _model(), "fit")

        self.assertEqual(builder.builds, 1)
        self.assertEqual((first.barriers, other.barriers), (1, 1))

    def test_anchors_filled_by_weights_read_no_data(self) -> None:
        """
        Input: a model whose anchors the weights filled.
        Expected: the anchors stay as loaded, no build, no cache and no barrier.
        """
        builder = _CountingBuilder()
        model = _model()
        model.head.anchor.fill(np.full((2, 3), 7.0, dtype=np.float32))
        trainer = _trainer(None)

        self.callback(builder).setup(trainer, model, "fit")

        self.assertEqual(builder.builds, 0)
        self.assertEqual(list(self.tmp_path.iterdir()), [])
        self.assertEqual(trainer.barriers, 0)
        torch.testing.assert_close(model.head.anchor.anchors.detach(), torch.full((2, 3), 7.0))

    def test_a_resumed_run_and_other_stages_read_no_data(self) -> None:
        """
        Input: a resumed run set up for fitting, and a new run set up for validation and testing.
        Expected: the checkpoint or the weights hold the anchors, so the anchors stay empty and
        the callback needs no datamodule.
        """
        builder = _CountingBuilder()
        cases = [
            (self.callback(builder, resume_checkpoint="last.ckpt"), "fit"),
            (self.callback(builder), "validate"),
            (self.callback(builder), "test"),
        ]
        for callback, stage in cases:
            with self.subTest(stage=stage, resume=callback.resume_checkpoint):
                model = _model()
                callback.setup(_trainer(None), model, stage)
                self.assertFalse(bool(model.head.anchor.ready))
        self.assertEqual(builder.builds, 0)

    def test_the_builder_reads_the_datasets_with_its_tasks(self) -> None:
        """
        Input: a split with a detection source and a segmentation source.
        Expected: the detection builder reads the dataset of the first only.
        """
        detection = _source("det", {TaskType.DETECTION3D: "a"})
        segmentation = _source("seg", {TaskType.SEGMENTATION3D: "s"})
        builder = _CountingBuilder()

        self.callback(builder).setup(
            _trainer(_datamodule({SplitType.TRAIN: [detection, segmentation]})), _model(), "fit"
        )

        self.assertEqual(list(builder.datasets), [detection[1]])

    def test_a_split_without_the_builder_tasks_is_refused(self) -> None:
        """
        Input: a split whose only source has the segmentation task.
        Expected: the detection builder finds no data and says so.
        """
        datamodule = _datamodule(
            {SplitType.TRAIN: [_source("seg", {TaskType.SEGMENTATION3D: "s"})]}
        )

        with self.assertRaisesRegex(ValueError, "No train dataset has"):
            self.callback(_CountingBuilder()).setup(_trainer(datamodule), _model(), "fit")

    def test_a_trainer_without_a_datamodule_is_refused(self) -> None:
        """
        Input: empty anchors set up by a trainer without a DataModule.
        Expected: ValueError naming the missing DataModule.
        """
        with self.assertRaisesRegex(ValueError, "the trainer needs a DataModule, got NoneType"):
            self.callback(_CountingBuilder()).setup(_trainer(None), _model(), "fit")

    def test_a_weight_averaging_callback_listed_first_is_refused(self) -> None:
        """
        Input: a trainer whose weight averaging callback comes before the anchor filling.
        Expected: the averaged copy would keep the empty anchors, so the setup is refused and
        names the callback.
        """
        trainer = _trainer(_detection("db-a"), callbacks=[WeightAveraging()])

        with self.assertRaisesRegex(ValueError, r"\['WeightAveraging'\] copy the model"):
            self.callback(_CountingBuilder()).setup(trainer, _model(), "fit")

    def test_a_path_to_another_module_is_refused(self) -> None:
        """
        Input: a builder given the path of the head rather than of its anchors.
        Expected: TypeError naming the path and the module type.
        """
        callback = AnchorFilling(str(self.tmp_path), {"head": _CountingBuilder()})

        with self.assertRaisesRegex(TypeError, "head is a Module, not an Anchors module"):
            callback.setup(_trainer(_detection("db-a")), _model(), "fit")


class TestAnchorFillingLogs(_TempDirTestCase):
    """Every rank logs where the anchors of a run come from."""

    logger_name = "autoware_ml.callbacks.anchor_filling"

    def test_a_build_and_a_cached_run_log_their_steps(self) -> None:
        """
        Input: two runs from scratch on one split, the second finding the cache of the first.
        Expected: the first logs the start of the build, the saved anchors and the load, the
        second logs the reused cache and the load, each naming the cache file.
        """
        callback = self.callback(_CountingBuilder())
        trainer = _trainer(_detection("db-a"))

        with self.assertLogs(self.logger_name, level="INFO") as first:
            callback.setup(trainer, _model(), "fit")
        with self.assertLogs(self.logger_name, level="INFO") as second:
            callback.setup(trainer, _model(), "fit")

        (cache_file,) = self.tmp_path.iterdir()
        self.assertEqual(
            [record.getMessage() for record in first.records],
            [
                f"Building the counting anchors into {cache_file}",
                f"Saved anchors (2, 3) to {cache_file}",
                f"Loading the head.anchor anchors from {cache_file}",
            ],
        )
        self.assertEqual(
            [record.getMessage() for record in second.records],
            [
                f"Anchors {cache_file} already exist, skip building them",
                f"Loading the head.anchor anchors from {cache_file}",
            ],
        )

    def test_filled_anchors_log_the_skip(self) -> None:
        """
        Input: a model whose anchors are filled before the setup.
        Expected: one message naming the module path of the skipped anchors.
        """
        model = _model()
        model.head.anchor.fill(np.full((2, 3), 7.0, dtype=np.float32))

        with self.assertLogs(self.logger_name, level="INFO") as logs:
            self.callback(_CountingBuilder()).setup(_trainer(None), model, "fit")

        self.assertEqual(
            [record.getMessage() for record in logs.records],
            ["The head.anchor anchors are already filled, skip building them"],
        )

    def test_a_resumed_run_logs_the_skip(self) -> None:
        """
        Input: a run resumed from a checkpoint.
        Expected: one message naming the anchor modules and the checkpoint carrying them.
        """
        callback = self.callback(_CountingBuilder(), resume_checkpoint="last.ckpt")

        with self.assertLogs(self.logger_name, level="INFO") as logs:
            callback.setup(_trainer(None), _model(), "fit")

        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "The anchors of ['head.anchor'] come from the resumed checkpoint last.ckpt, "
                "skip building them"
            ],
        )

    def test_a_filled_and_an_empty_anchor_log_in_the_order_of_the_builders(self) -> None:
        """
        Input: a model with two anchor modules, the first filled and the second empty, each with
        its builder.
        Expected: the skip of the first, then the build, the saved anchors and the load of the
        second, each naming its module path or the cache file.
        """
        model = _model()
        model.head.anchor.fill(np.full((2, 3), 7.0, dtype=np.float32))
        model.neck = torch.nn.Module()
        model.neck.anchor = Anchors((2, 3), trainable=True)
        builders = {"head.anchor": _CountingBuilder(), "neck.anchor": _CountingBuilder(seed=1)}
        callback = AnchorFilling(str(self.tmp_path), builders)

        with self.assertLogs(self.logger_name, level="INFO") as logs:
            callback.setup(_trainer(_detection("db-a")), model, "fit")

        (cache_file,) = self.tmp_path.iterdir()
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "The head.anchor anchors are already filled, skip building them",
                f"Building the counting anchors into {cache_file}",
                f"Saved anchors (2, 3) to {cache_file}",
                f"Loading the neck.anchor anchors from {cache_file}",
            ],
        )

    def test_a_rank_that_does_not_build_logs_the_load(self) -> None:
        """
        Input: a rank other than the first of its node, after the first built the anchors.
        Expected: the load alone, so the log file of the rank says where its anchors come from.
        """
        builder = _CountingBuilder()
        datamodule = _detection("db-a")
        self.callback(builder).setup(_trainer(datamodule), _model(), "fit")
        (cache_file,) = self.tmp_path.iterdir()

        with self.assertLogs(self.logger_name, level="INFO") as logs:
            self.callback(builder).setup(_trainer(datamodule, local_rank=1), _model(), "fit")

        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [f"Loading the head.anchor anchors from {cache_file}"],
        )

    def test_a_resumed_run_without_builders_logs_nothing(self) -> None:
        """
        Input: a callback without builders in a run resumed from a checkpoint.
        Expected: no message, there are no anchors to report.
        """
        callback = AnchorFilling(str(self.tmp_path), {}, resume_checkpoint="last.ckpt")

        with self.assertNoLogs(self.logger_name, level="INFO"):
            callback.setup(_trainer(None), _model(), "fit")


class TestAnchorCacheKey(_TempDirTestCase):
    """The cache key changes with everything the anchors are derived from."""

    def cache_file(
        self, builder: AnchorBuilder, datamodule: DataModule, split: SplitType = SplitType.TRAIN
    ) -> Path:
        callback = self.callback(builder, split=split)
        return callback.cache_file(datamodule, builder, callback.sources(datamodule, builder))

    def test_the_cache_key_follows_the_settings_and_the_data(self) -> None:
        """
        Input: one builder setting on two databases and another seed.
        Expected: three different cache files.
        """
        files = {
            self.cache_file(_CountingBuilder(), _detection("db-a")),
            self.cache_file(_CountingBuilder(), _detection("db-b")),
            self.cache_file(_CountingBuilder(seed=1), _detection("db-a")),
        }
        self.assertEqual(len(files), 3)

    def test_the_cache_key_follows_the_splitter(self) -> None:
        """
        Input: one database split by two splitters.
        Expected: two cache files, the splitters select other training records.
        """
        self.assertNotEqual(
            self.cache_file(_CountingBuilder(), _detection("db-a", splitter="FirstSplitter()")),
            self.cache_file(_CountingBuilder(), _detection("db-a", splitter="SecondSplitter()")),
        )

    def test_the_cache_key_follows_the_split(self) -> None:
        """
        Input: anchors of the training split and of the test split, both of one database.
        Expected: two cache files, each split reads other records.
        """
        datamodule = _datamodule(
            {
                SplitType.TRAIN: [_source("db-a", {TaskType.DETECTION3D: "a"})],
                SplitType.TEST: [_source("db-a", {TaskType.DETECTION3D: "a"})],
            }
        )

        self.assertNotEqual(
            self.cache_file(_CountingBuilder(), datamodule),
            self.cache_file(_CountingBuilder(), datamodule, split=SplitType.TEST),
        )

    def test_the_cache_key_follows_the_task_settings(self) -> None:
        """
        Input: one database whose detection task changes a setting.
        Expected: two cache files, the task reads the records differently.
        """

        def cache_file(setting: str) -> Path:
            sources = [_source("db-a", {TaskType.DETECTION3D: setting})]
            return self.cache_file(_CountingBuilder(), _datamodule({SplitType.TRAIN: sources}))

        self.assertNotEqual(cache_file("a"), cache_file("b"))
