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

"""Tests for the loading transforms of the motion task."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from autoware_ml.dataclasses.batch.motion import MotionGTSample, MotionSourceSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.transformation import LiDARTransformationSample
from autoware_ml.databases.argoverse2.av2_motion_reader import AV2MotionReader
from autoware_ml.databases.argoverse2.tests.av2_fixtures import (
    FOCAL_TRACK_ID,
    av2_motion_taxonomy,
    write_scenario,
)
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.transforms.motion.loading import LoadVectorMap
from autoware_ml.types.dataset import DatasetFormat
from autoware_ml.types.motion import PolylineType


def _source(scenario_path: Path, with_map: bool = True) -> MotionSourceSample:
    """Source sample of the scenario directory, with or without its map file."""
    scenario_id = scenario_path.name
    return MotionSourceSample(
        dataset_format=DatasetFormat.AV2,
        tracks_path=str(scenario_path / f"scenario_{scenario_id}.parquet"),
        map_path=str(scenario_path / f"log_map_archive_{scenario_id}.json") if with_map else None,
        scenario_key=None,
        focal_track_id=FOCAL_TRACK_ID,
        first_step_index=0,
        current_step_index=49,
        num_steps=110,
        step_seconds=0.1,
        num_tracks=3,
    )


def _sample(source: MotionSourceSample | None) -> ModelGTSample:
    """GT sample that carries the source sample and nothing else."""
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
        motion_source_sample=source,
    )


def _with_tracks(sample: ModelGTSample) -> ModelGTSample:
    """The sample with the tracks of its scenario, as the motion task serves them."""
    source = sample.motion_source_sample
    agents = AV2MotionReader(Path(source.tracks_path)).read_agent_tracks(
        av2_motion_taxonomy(), source.current_step_index
    )
    return sample._replace(motion_gt_sample=MotionGTSample(agents=agents))


class TestMotionLoadingArguments(unittest.TestCase):
    """The transforms check their arguments and inputs before any file is read."""

    def test_load_vector_map_rejects_too_few_points_and_unknown_types(self) -> None:
        """
        Input: the map transform built with one point per polyline, and with a polyline type
        name that does not exist.
        Expected: both settings are checked at construction.
        Check: ValueError naming the minimum and the unknown type.
        """
        with self.assertRaisesRegex(ValueError, "at least 2"):
            LoadVectorMap(num_points_per_polyline=1)
        with self.assertRaisesRegex(ValueError, "Unknown polyline type 'river'"):
            LoadVectorMap(polyline_types=["river"])


class TestMotionLoading(unittest.TestCase):
    """The map transform loads the map of a synthetic Argoverse 2 scenario."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.scenario_path = write_scenario(Path(self._tmp_dir.name) / "train", "abc")

    def test_load_vector_map_refuses_to_run_after_a_lidar_augmentation(self) -> None:
        """
        Input: a sample with its tracks, already moved by a lidar augmentation.
        Expected: the map loader refuses, the augmentation would not move a map loaded after it.
        Check: ValueError naming the lidar augmentations.
        """
        augmentation = LiDARTransformationSample(
            transformation_matrix=torch.eye(4), transformation_order=[]
        )
        loaded = _with_tracks(_sample(_source(self.scenario_path)))

        with self.assertRaisesRegex(ValueError, "before the lidar augmentations"):
            LoadVectorMap()(loaded._replace(lidar_transformation_sample=augmentation))

    def test_load_vector_map_requires_the_tracks_first(self) -> None:
        """
        Input: the map transform applied to a sample whose tracks are not loaded yet.
        Expected: the map joins the GT sample of the motion task, so it is refused without it.
        Check: KeyError naming motion_gt_sample.
        """
        with self.assertRaisesRegex(KeyError, "motion_gt_sample"):
            LoadVectorMap()(_sample(_source(self.scenario_path)))

    def test_load_vector_map_rejects_a_scenario_without_a_map(self) -> None:
        """
        Input: the tracks loaded from a source without a map path.
        Expected: the map transform cannot serve a scenario that names no map.
        Check: ValueError saying the scenario has no map.
        """
        loaded = _with_tracks(_sample(_source(self.scenario_path, with_map=False)))

        with self.assertRaisesRegex(ValueError, "has no map"):
            LoadVectorMap()(loaded)

    def test_the_pipeline_loads_the_map_next_to_the_tracks(self) -> None:
        """
        Input: the map transform in a pipeline, resampling to 5 points and keeping the
        centerline by name and the crosswalk edge by value, on a sample with its tracks.
        Expected: the GT sample holds the three agents and the three kept polylines in file
        order, and the pipeline names the kept types in its repr.
        Check: the agent count, the map presence and shape, the type list and the repr.
        """
        pipeline = TransformsCompose(
            [LoadVectorMap(num_points_per_polyline=5, polyline_types=["lane_centerline", 3])]
        )

        loaded = pipeline(_with_tracks(_sample(_source(self.scenario_path))))

        gt_sample = loaded.motion_gt_sample
        self.assertEqual(gt_sample.agents.num_agents, 3)
        self.assertIsNotNone(gt_sample.map_polylines)
        self.assertEqual(gt_sample.map_polylines.points.shape, (3, 5, 3))
        self.assertEqual(
            gt_sample.map_polylines.polyline_types.tolist(),
            [
                PolylineType.LANE_CENTERLINE,
                PolylineType.CROSSWALK_EDGE,
                PolylineType.CROSSWALK_EDGE,
            ],
        )
        self.assertIn("LANE_CENTERLINE", repr(pipeline))
