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

"""Unit tests for the frame the nuScenes database keeps its records in."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest import mock

from autoware_ml.databases.nuscenes import nuscenes_dataset
from autoware_ml.databases.nuscenes.nuscenes_dataset import NuScenesDataset
from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.taxonomy import LabelVocabulary
from autoware_ml.types.spatial import CoordinateSystem


def build_database(cache_root: Path, box3d_coordinate: CoordinateSystem) -> NuScenesDataset:
    """
    nuScenes database without scenarios, which need the devkit tables.

    Args:
      cache_root: Directory of the cache.
      box3d_coordinate: Frame of the parquet.

    Returns:
      NuScenesDataset: The database.
    """
    return NuScenesDataset(
        version="v1.0-mini",
        root_path="/data/nuscenes",
        scenarios={},
        cache_path=str(cache_root / "cache"),
        cache_file_prefix_name="database",
        num_workers=1,
        lidar_pointcloud_num_features=5,
        vocabulary=LabelVocabulary({"car": "car"}),
        box3d_pipelines=[],
        lidar_intensity_scale=255.0,
        box3d_coordinate=box3d_coordinate,
    )


class _RecordingGenerator:
    """Records generator stub keeping the frame each generator was built with."""

    box3d_coordinates: list[CoordinateSystem] = []

    def __init__(
        self,
        database_root_path: str,
        scenario_data: ScenarioData,
        lidar_pointcloud_num_features: int,
        box3d_pipelines: list,
        box3d_coordinate: CoordinateSystem,
    ) -> None:
        self.box3d_coordinates.append(box3d_coordinate)

    def generate_dataset_records(self) -> list:
        """A scene without records."""
        return []


class TestNuScenesDatasetFrame(unittest.TestCase):
    """The database takes the frames its records can be kept in and hands its frame on."""

    def test_a_frame_the_records_cannot_be_kept_in_is_rejected_by_the_database(self) -> None:
        """
        Input: a database asked to keep its records in the sensor frame of the lidar files, with
            y forward, and one asked for the global frame.
        Expected: both raise when the database is built, before a cache is named after the frame
            and before a worker reads a scene.
        """
        for box3d_coordinate in (CoordinateSystem.LIDAR_COMMON, CoordinateSystem.GLOBAL):
            with self.subTest(box3d_coordinate=box3d_coordinate):
                with tempfile.TemporaryDirectory() as cache_root:
                    with self.assertRaisesRegex(ValueError, "kept in one of"):
                        build_database(Path(cache_root), box3d_coordinate)

    def test_the_records_generator_of_a_scene_gets_the_frame_of_the_database(self) -> None:
        """
        Input: a database keeping its records in the forward frame of the lidar or in the ego
            frame, generating the records of one scene.
        Expected: the records generator of the scene is built with the frame of the database, so
            the records under the hash of a frame are in that frame.
        """
        scenario = ScenarioData(
            dataset_params=DatasetParams(dataset_name="nuscenes", sample_steps=1),
            scenario_id="scene-0061",
            scenario_version="v1.0-mini",
        )
        for box3d_coordinate in (CoordinateSystem.LIDAR_FORWARD, CoordinateSystem.EGO):
            with (
                self.subTest(box3d_coordinate=box3d_coordinate),
                tempfile.TemporaryDirectory() as cache_root,
                mock.patch.object(_RecordingGenerator, "box3d_coordinates", []),
                mock.patch.object(
                    nuscenes_dataset, "NuScenesRecordsGenerator", _RecordingGenerator
                ),
            ):
                database = build_database(Path(cache_root), box3d_coordinate)

                records = database._run_nuscenes_records_generator(
                    MappingProxyType({"scene-0061": scenario})
                )

                self.assertEqual(records, [])
                self.assertEqual(_RecordingGenerator.box3d_coordinates, [box3d_coordinate])


if __name__ == "__main__":
    unittest.main()
