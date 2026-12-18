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

"""Tests for the Argoverse 2 dataset, from a synthetic corpus to a collated batch."""

from __future__ import annotations

from functools import partial
import tempfile
import unittest
from pathlib import Path

import polars as pl

from autoware_ml.databases.argoverse2.av2_motion_database import AV2MotionDatabase
from autoware_ml.databases.argoverse2.av2_motion_scenarios import AV2MotionScenarios
from autoware_ml.databases.argoverse2.tests.av2_fixtures import (
    FOCAL_TRACK_ID,
    av2_motion_taxonomy,
    av2_vocabulary,
    write_scenario,
)
from autoware_ml.databases.scenarios import DatasetParams
from autoware_ml.databases.schemas.dataset_schemas import (
    DatasetRecord,
    DatasetTableSchema,
)
from autoware_ml.databases.schemas.motion import MotionDataModel
from autoware_ml.datamodule.argoverse2.agent_tracks import Argoverse2AgentTracks
from autoware_ml.datamodule.argoverse2.dataset import Argoverse2Dataset
from autoware_ml.datamodule.common.motion import MotionTask
from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.datamodule.sources import DatasetSource
from autoware_ml.datamodule.splitters.dataset_record_splitter import ScenarioSplitter
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.transforms.motion.loading import LoadVectorMap
from autoware_ml.types.dataset import DatasetFormat
from autoware_ml.types.tasks import TaskType

TRAIN_IDS = ("a0", "a1")
VAL_IDS = ("b0",)
TEST_IDS = ("c0", "c1", "c2")


def _write_database(tmp_path: Path) -> AV2MotionDatabase:
    """A database over a synthetic corpus with its record table written."""
    root = tmp_path / "av2"
    for scenario_id in TRAIN_IDS:
        write_scenario(root / "train", scenario_id)
    for scenario_id in VAL_IDS:
        write_scenario(root / "val", scenario_id)
    for scenario_id in TEST_IDS:
        write_scenario(root / "test", scenario_id, num_state_steps=50)
    database = AV2MotionDatabase(
        version="AV2MotionForecasting-test-v1.0.0",
        root_path=str(root),
        scenarios={
            "av2": AV2MotionScenarios(
                scenario_root_path=root,
                dataset_params=[
                    DatasetParams(dataset_name=split, sample_steps=1)
                    for split in ("train", "val", "test")
                ],
            )
        },
        cache_path=str(tmp_path / "cache"),
        cache_file_prefix_name="database",
        num_workers=1,
        vocabulary=av2_vocabulary(),
    )
    database.process_scenario_records()
    return database


def _motion_task(
    past_steps: int = 49, future_steps: int = 60, step_seconds: float = 0.1
) -> partial[MotionTask]:
    """Motion task over the Argoverse 2 tracks, the whole 11 s window by default."""
    return partial(
        MotionTask,
        taxonomy=av2_motion_taxonomy(),
        past_steps=past_steps,
        future_steps=future_steps,
        step_seconds=step_seconds,
        source=Argoverse2AgentTracks,
    )


def _dataset(
    database: AV2MotionDatabase, with_map: bool = True, motion_task: partial | None = None
) -> Argoverse2Dataset:
    """An unbound dataset over the database root serving the tracks and, by default, the map."""
    pipeline = [LoadVectorMap(num_points_per_polyline=5)] if with_map else []
    return Argoverse2Dataset(
        database_root_path=str(database.root_path),
        dataset_tasks={"motion": motion_task or _motion_task()},
        transforms=TransformsCompose(pipeline),
    )


class Argoverse2DatasetTestCase(unittest.TestCase):
    """Base case that writes the synthetic corpus and its record table per test."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.database = _write_database(Path(self._tmp_dir.name))


class TestArgoverse2Dataset(Argoverse2DatasetTestCase):
    """The dataset serves one sample per motion record of the bound table."""

    def test_a_declared_dataset_serves_nothing_until_bound(self) -> None:
        """
        Input: a dataset declared over the database root without a record table.
        Expected: the dataset is unbound, supervises neither perception task, and has no
        length yet.
        Check: is_bound, the two supervision flags and ValueError from len.
        """
        dataset = _dataset(self.database)

        self.assertFalse(dataset.is_bound)
        self.assertFalse(dataset.det3d_supervised)
        self.assertFalse(dataset.seg3d_supervised)
        with self.assertRaisesRegex(ValueError, "not bound"):
            len(dataset)

    def test_bound_dataset_serves_one_sample_per_scenario(self) -> None:
        """
        Input: the dataset bound to the record table of the six scenarios.
        Expected: one sample per record, each scenario its own scene group, and a table
        narrowed to the scenario id, the timestamp and the motion struct.
        Check: is_bound, the length, samples_per_record, the scene index groups and the
        column names.
        """
        records = self.database.load_polars_scenario_dataframe()

        dataset = _dataset(self.database).bind(records)

        self.assertTrue(dataset.is_bound)
        self.assertEqual(len(dataset), len(TRAIN_IDS) + len(VAL_IDS) + len(TEST_IDS))
        self.assertEqual(dataset.samples_per_record, 1)
        self.assertEqual(dataset.scene_index_groups(), [[index] for index in range(len(dataset))])
        self.assertEqual(
            list(dataset.dataset_records_dataframe.columns),
            [
                DatasetTableSchema.SCENARIO_ID.name,
                DatasetTableSchema.TIMESTAMP_SECONDS.name,
                DatasetTableSchema.MOTION.name,
            ],
        )

    def test_data_sample_names_the_files_under_the_dataset_root(self) -> None:
        """
        Input: the first data sample of the bound dataset, the train scenario "a0".
        Expected: the source sample resolves the relative paths of the record under the
        database root and copies the window, the frame meta names the scenario with an
        identity ego pose and no lanelet map, the motion task serves the tracks of the whole
        window, and every other sample field is None before the pipeline runs.
        Check: every source field, the frame meta fields, the tracks, the absent map and the
        None perception fields.
        """
        dataset = _dataset(self.database).bind(self.database.load_polars_scenario_dataframe())

        sample = dataset.get_data_sample(0)

        source = sample.motion_source_sample
        self.assertIsNotNone(source)
        self.assertEqual(
            source.tracks_path, str(self.database.root_path / "train/a0/scenario_a0.parquet")
        )
        self.assertEqual(
            source.map_path, str(self.database.root_path / "train/a0/log_map_archive_a0.json")
        )
        self.assertIs(source.dataset_format, DatasetFormat.AV2)
        self.assertIsNone(source.scenario_key)
        self.assertEqual(source.focal_track_id, FOCAL_TRACK_ID)
        self.assertEqual(source.first_step_index, 0)
        self.assertEqual(
            (source.current_step_index, source.num_steps, source.num_tracks), (49, 110, 3)
        )
        self.assertAlmostEqual(source.step_seconds, 0.1)
        self.assertEqual(sample.frame_meta.scene_token, "a0")
        self.assertAlmostEqual(sample.frame_meta.timestamp, 1.0 + 4.9)
        self.assertTrue(sample.frame_meta.key_frame)
        self.assertEqual(sample.frame_meta.ego2global.diag().tolist(), [1.0, 1.0, 1.0, 1.0])
        self.assertIsNone(sample.frame_meta.lanelet_map_path)
        self.assertEqual(sample.motion_gt_sample.agents.positions.shape, (3, 110, 3))
        self.assertEqual(sample.motion_gt_sample.agents.track_ids[0], FOCAL_TRACK_ID)
        self.assertIsNone(sample.motion_gt_sample.map_polylines)
        for field in (
            "lidar_point_cloud_samples",
            "image_samples",
            "point_cloud_data",
            "camera_image_data",
            "detection3d_gt_bboxes_3d",
            "segmentation3d_gt_sample",
        ):
            self.assertIsNone(getattr(sample, field), field)

    def test_getitem_runs_the_loading_pipeline_and_the_batch_collates(self) -> None:
        """
        Input: the first two samples of the bound dataset, read through getitem and collated.
        Expected: getitem serves the tracks, runs the map loader and times the IO, and the collated
        batch carries the motion GT batch only, with the two train scenarios in order.
        Check: the GT sample shapes and timing, the None perception batches, the scene
        tokens, the batch size and the motion batch shapes, mask and current step.
        """
        dataset = _dataset(self.database).bind(self.database.load_polars_scenario_dataframe())

        first, second = dataset[0], dataset[1]

        self.assertEqual(first.motion_gt_sample.agents.positions.shape, (3, 110, 3))
        self.assertEqual(first.motion_gt_sample.map_polylines.points.shape, (6, 5, 3))
        self.assertGreater(first.io_processing_time, 0.0)
        self.assertFalse(first.is_padding)

        batch = dataset.collate_fn([first, second])

        self.assertIsNone(batch.point_cloud_gt_batch)
        self.assertIsNone(batch.detection3d_gt_batch)
        self.assertIsNone(batch.segmentation3d_gt_batch)
        self.assertIsNone(batch.image_gt_batch)
        self.assertEqual(batch.frame_meta_batch.scene_tokens, ["a0", "a1"])
        self.assertEqual(batch.batch_size, 2)
        motion = batch.motion_gt_batch
        self.assertEqual(motion.agents.positions.shape, (2, 3, 110, 3))
        self.assertTrue(motion.agents.mask.all().item())
        self.assertEqual(motion.map_polylines.points.shape, (2, 6, 5, 3))
        self.assertEqual(motion.agents.current_step_index, 49)

    def test_a_pipeline_without_the_map_loader_serves_tracks_only(self) -> None:
        """
        Input: a dataset whose pipeline has no map loader, collated from one sample.
        Expected: the motion batch has no map and the agent tensors of one sample.
        Check: map_polylines and the agent positions shape.
        """
        dataset = _dataset(self.database, with_map=False).bind(
            self.database.load_polars_scenario_dataframe()
        )

        batch = dataset.collate_fn([dataset[0]])

        self.assertIsNone(batch.motion_gt_batch.map_polylines)
        self.assertEqual(batch.motion_gt_batch.agents.positions.shape, (1, 3, 110, 3))

    def test_records_without_a_scenario_are_rejected(self) -> None:
        """
        Input: the record table with its motion column nulled, bound on its own and
        concatenated with the real records.
        Expected: the dataset serves Argoverse 2 records only, so a table with a record
        without a scenario is refused, both through bind and the constructor.
        Check: ValueError saying the records carry no Argoverse 2 scenario.
        """
        records = self.database.load_polars_scenario_dataframe()
        perception = records.with_columns(
            pl.lit(None).cast(DatasetTableSchema.MOTION.dtype).alias(DatasetTableSchema.MOTION.name)
        )

        with self.assertRaisesRegex(ValueError, "carry no Argoverse 2 scenario"):
            _dataset(self.database).bind(perception)
        with self.assertRaisesRegex(ValueError, "carry no Argoverse 2 scenario"):
            Argoverse2Dataset(
                database_root_path=str(self.database.root_path),
                dataset_tasks={"motion": _motion_task()},
                transforms=None,
                dataset_records_dataframe=pl.concat([records, perception]),
            )

    def test_records_of_another_format_are_refused(self) -> None:
        """
        Input: a record table holding one T4Dataset motion record, whose tracks and map
        paths are null by the schema, bound to a dataset.
        Expected: the dataset reads Argoverse 2 scenarios only, so a record of another
        format is refused.
        Check: ValueError saying the records carry no Argoverse 2 scenario.
        """
        motion = MotionDataModel(
            dataset_format=DatasetFormat.T4,
            tracks_relative_path=None,
            map_relative_path=None,
            scenario_key=None,
            focal_track_id=None,
            first_step_index=12,
            current_step_index=4,
            num_steps=17,
            step_seconds=0.5,
            num_tracks=8,
        )
        record = DatasetRecord(
            scenario_id="scene",
            sample_id="scene",
            sample_index=0,
            timestamp_seconds=2.0,
            location=None,
            vehicle_type=None,
            scenario_name="scene",
            lidar_frames=[],
            lidar_sources=None,
            image_frames=None,
            category_mapping=None,
            boxes_3d=None,
            motion=motion,
        )
        records = pl.DataFrame(
            [record.to_dictionary()], schema=DatasetTableSchema.to_polars_schema()
        )

        with self.assertRaisesRegex(ValueError, "carry no Argoverse 2 scenario"):
            _dataset(self.database).bind(records)

    def test_a_task_other_than_motion_is_refused(self) -> None:
        """
        Input: a dataset declared with a detection task next to the motion task.
        Expected: the scenarios carry no boxes, so only the motion task is served.
        Check: ValueError naming the refused task.
        """
        with self.assertRaisesRegex(ValueError, "motion task only.*detection3d"):
            Argoverse2Dataset(
                database_root_path=str(self.database.root_path),
                dataset_tasks={"motion": _motion_task(), "detection3d": _motion_task()},
                transforms=None,
            )

    def test_a_dataset_without_the_motion_task_is_refused(self) -> None:
        """
        Input: a dataset declared without any task.
        Expected: the tracks are the only annotation of a scenario, so a dataset that would
        serve samples without them is refused.
        Check: ValueError naming the empty task list.
        """
        with self.assertRaisesRegex(ValueError, r"motion task only, got \[\]"):
            Argoverse2Dataset(
                database_root_path=str(self.database.root_path),
                dataset_tasks={},
                transforms=None,
            )

    def test_the_motion_task_takes_every_nth_step_around_the_current_one(self) -> None:
        """
        Input: a motion task of 2 past and 13 future steps of 0.5 s over the 0.1 s scenario
        "a0", whose focal track moves 1 m along x per source step and whose current step is
        49 of 110.
        Expected: the window takes every fifth source step around the current one, so the
        focal track moves 5 m per step, and the last future step, past the end of the
        scenario, is invalid with zeros. The track seen at the first scenario step only is
        observed at no window step and is left out.
        Check: the window shape, the track ids, the current step, the period, the focal x
        offsets and the validity of the focal track.
        """
        dataset = _dataset(self.database, motion_task=_motion_task(2, 13, 0.5)).bind(
            self.database.load_polars_scenario_dataframe()
        )

        agents = dataset.get_data_sample(0).motion_gt_sample.agents

        self.assertEqual(agents.positions.shape, (2, 16, 3))
        self.assertEqual(list(agents.track_ids), [FOCAL_TRACK_ID, "walker"])
        self.assertEqual(agents.current_step_index, 2)
        self.assertAlmostEqual(agents.step_seconds, 0.5)
        focal_x = agents.positions[0, :15, 0] - agents.positions[0, 2, 0]
        self.assertEqual(focal_x.tolist(), [5.0 * step for step in range(-2, 13)])
        self.assertEqual(agents.valid[0].tolist(), [True] * 15 + [False])
        self.assertEqual(agents.positions[0, 15].tolist(), [0.0, 0.0, 0.0])

    def test_the_motion_task_keeps_only_the_column_its_source_reads(self) -> None:
        """
        Input: the bound dataset of the Argoverse 2 scenarios with its motion task.
        Expected: the motion task keeps the motion column of the records, the one column the
        Argoverse 2 tracks read, and no scenario or timestamp column.
        Check: the column names of the records of the motion task.
        """
        dataset = _dataset(self.database).bind(self.database.load_polars_scenario_dataframe())

        columns = dataset.dataset_tasks[TaskType.MOTION].dataset_records_dataframe.columns

        self.assertEqual(columns, [DatasetTableSchema.MOTION.name])

    def test_a_period_off_the_source_steps_is_refused(self) -> None:
        """
        Input: a motion task of 0.15 s steps over the 0.1 s scenarios.
        Expected: the window takes whole source steps only, so the period is refused when the
        tracks are read.
        Check: ValueError naming the period.
        """
        dataset = _dataset(self.database, motion_task=_motion_task(0, 4, 0.15)).bind(
            self.database.load_polars_scenario_dataframe()
        )

        with self.assertRaisesRegex(ValueError, "step_seconds=0.15 is not a whole number"):
            dataset.get_data_sample(0)

    def test_a_window_finer_than_the_source_steps_is_refused(self) -> None:
        """
        Input: a motion task of 0.05 s steps over the 0.1 s scenarios.
        Expected: the window cannot take a step between two source steps, so the period is
        refused when the tracks are read.
        Check: ValueError naming the period.
        """
        dataset = _dataset(self.database, motion_task=_motion_task(0, 4, 0.05)).bind(
            self.database.load_polars_scenario_dataframe()
        )

        with self.assertRaisesRegex(ValueError, "step_seconds=0.05 is not a whole number"):
            dataset.get_data_sample(0)

    def test_the_window_step_at_the_scenario_end_is_invalid(self) -> None:
        """
        Input: a motion task of no past and 61 future steps of 0.1 s over the scenario "a0",
        whose current step is 49 of 110, so the last window step is the first one past the
        scenario.
        Expected: every window step up to the last scenario step follows the focal track, and
        the last one is invalid with zeros.
        Check: the window shape and the validity and the last position of the focal track.
        """
        dataset = _dataset(self.database, motion_task=_motion_task(0, 61, 0.1)).bind(
            self.database.load_polars_scenario_dataframe()
        )

        agents = dataset.get_data_sample(0).motion_gt_sample.agents

        self.assertEqual(agents.num_steps, 62)
        self.assertEqual(agents.valid[0].tolist(), [True] * 61 + [False])
        self.assertEqual(agents.positions[0, 61].tolist(), [0.0, 0.0, 0.0])

    def test_the_window_steps_before_the_first_scenario_step_are_invalid(self) -> None:
        """
        Input: a motion task of 50 past and 60 future steps of 0.1 s over the scenario "a0",
        whose current step is 49, so the window starts one step before the scenario.
        Expected: the first window step lies before the scenario and is invalid with zeros,
        the other steps follow the focal track at 1 m per step from its current step.
        Check: the window shape, the current step, the validity and the focal x offsets.
        """
        dataset = _dataset(self.database, motion_task=_motion_task(50, 60, 0.1)).bind(
            self.database.load_polars_scenario_dataframe()
        )

        agents = dataset.get_data_sample(0).motion_gt_sample.agents

        self.assertEqual(agents.positions.shape, (3, 111, 3))
        self.assertEqual(agents.current_step_index, 50)
        self.assertEqual(agents.valid[0].tolist(), [False] + [True] * 110)
        self.assertEqual(agents.positions[0, 0].tolist(), [0.0, 0.0, 0.0])
        focal_x = agents.positions[0, 1:, 0] - agents.positions[0, 50, 0]
        self.assertEqual(focal_x.tolist(), [float(step) for step in range(-49, 61)])


class TestArgoverse2DataModule(Argoverse2DatasetTestCase):
    """The data module splits the database by scenario and serves every split."""

    def test_datamodule_serves_the_splits_end_to_end(self) -> None:
        """
        Input: a data module over the database with the scenario splitter and loaders of
        batch size 2 without workers.
        Expected: the fit stage serves the two train scenarios in one batch and the val
        scenario alone, and the test stage serves the three test scenarios, 110 steps with the
        future withheld, as batches of 2 and 1 with the current step at 49.
        Check: the batch sizes, the motion batch shapes, the scene tokens, the padding
        mask, the current step and the withheld future of the test batch.
        """
        loader = DataLoaderConfig(batch_size=2, num_workers=0)
        datamodule = DataModule(
            splitter=ScenarioSplitter(),
            sources={
                "av2": DatasetSource(
                    database=self.database,
                    train_dataset=_dataset(self.database),
                    validation_dataset=_dataset(self.database),
                    test_dataset=_dataset(self.database),
                )
            },
            train_dataloader=loader,
            validation_dataloader=loader,
            test_dataloader=loader,
            predict_dataloader=None,
            train_frame_sampling=None,
        )

        datamodule.prepare_data()
        datamodule.setup("fit")
        train_batch = next(iter(datamodule.train_dataloader()))
        self.assertEqual(train_batch.batch_size, 2)
        self.assertEqual(train_batch.motion_gt_batch.agents.positions.shape, (2, 3, 110, 3))
        self.assertEqual(train_batch.motion_gt_batch.map_polylines.points.shape, (2, 6, 5, 3))
        self.assertEqual(sorted(train_batch.frame_meta_batch.scene_tokens), list(TRAIN_IDS))
        self.assertFalse(train_batch.padding_mask.any().item())
        val_batch = next(iter(datamodule.val_dataloader()))
        self.assertEqual(val_batch.frame_meta_batch.scene_tokens, list(VAL_IDS))

        datamodule.setup("test")
        test_batches = list(datamodule.test_dataloader())
        self.assertEqual([batch.batch_size for batch in test_batches], [2, 1])
        self.assertEqual(test_batches[0].motion_gt_batch.agents.positions.shape, (2, 3, 110, 3))
        self.assertEqual(test_batches[0].motion_gt_batch.agents.current_step_index, 49)
        self.assertFalse(test_batches[0].motion_gt_batch.agents.valid[:, :, 50:].any().item())
