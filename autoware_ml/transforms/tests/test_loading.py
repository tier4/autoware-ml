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

"""Unit tests for the point cloud loading transforms and their sweep windows."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTSample
from autoware_ml.dataclasses.geometry.point_clouds import (
    LiDARPointCloudSample,
    LidarSourceIndex,
    LidarSourceView,
)
from autoware_ml.types.geometry import PointFieldIndex
from autoware_ml.transforms.point_cloud.loading import (
    LoadMultiSweepPointsFromFile,
    LoadPointsFromFile,
    SweepWindow,
)

NUM_POINTS = 8


class SweepLoadingTestCase(unittest.TestCase):
    """Shared fixtures writing a record of dated lidar frames to disk."""

    # Capture offsets of the stored frames, the sample first, then two past and two future
    # sweeps, so a window has something to choose from on either side
    TIME_OFFSETS = (0.0, 0.05, 0.10, -0.05, -0.10)
    SAMPLE_TIMESTAMP = 1000.0

    def setUp(self) -> None:
        """Write one point file per stored frame and build the sample holding them."""
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.lidar_point_cloud_samples = [
            self.write_frame(index, offset) for index, offset in enumerate(self.TIME_OFFSETS)
        ]
        self.addCleanup(self._directory.cleanup)

    def write_frame(
        self, index: int, time_offset: float, num_features: int = 5
    ) -> LiDARPointCloudSample:
        """Write the point file of one stored frame and return its record row.

        Args:
            index: Position of the frame in the record.
            time_offset: Seconds the frame was captured before the sample.
            num_features: Number of float32 features stored per point.

        Returns:
            LiDARPointCloudSample: Record row of the written frame.
        """
        path = self.root / f"frame_{index}.bin"
        # Every point of a frame carries its own index, so a test can tell the frames apart
        points = np.full((NUM_POINTS, num_features), float(index), dtype=np.float32)
        points.tofile(path)
        return LiDARPointCloudSample(
            point_cloud_path=str(path),
            timestamp=self.SAMPLE_TIMESTAMP - time_offset,
            num_features=num_features,
            intensity_scale=255.0,
            sensor_to_ego_pose_matrix=torch.eye(4, dtype=torch.float32),
            lidar_to_ego_pose_to_global_matrix=torch.eye(4, dtype=torch.float32),
            lidar_sensor_to_lidar_sweep_matrix=torch.eye(4, dtype=torch.float32),
        )

    def build_sample(
        self,
        lidar_point_cloud_samples: list[LiDARPointCloudSample] | None = None,
        with_labels: bool = False,
    ) -> ModelGTSample:
        """Build a sample whose current frame has been loaded already.

        Args:
            lidar_point_cloud_samples: Stored frames of the record, the fixture ones by default.
            with_labels: Whether the current frame carries a semantic label per point.

        Returns:
            ModelGTSample: Sample ready for the multi sweep loader.
        """
        lidar_point_cloud_samples = (
            self.lidar_point_cloud_samples
            if lidar_point_cloud_samples is None
            else lidar_point_cloud_samples
        )
        segmentation3d_gt_sample = (
            Segmentation3DGTSample(
                gt_semantic_mask=torch.zeros(NUM_POINTS, dtype=torch.int64), ignore_index=-1
            )
            if with_labels
            else None
        )
        sample = ModelGTSample(
            lidar_point_cloud_samples=lidar_point_cloud_samples,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=segmentation3d_gt_sample,
        )
        return LoadPointsFromFile(use_dim=(0, 1, 2, 3))(sample)

    @staticmethod
    def window(num: int, selection: str = "nearest", time_lag_range=(0.01, 1.0)) -> SweepWindow:
        """Build a sweep window from the given bounds."""
        return SweepWindow(num=num, time_lag_range=time_lag_range, selection=selection)

    @staticmethod
    def time_lags(sample: ModelGTSample) -> list[float]:
        """Distinct time lags carried by the points of a sample, in order of appearance.

        The lags are stored as float32, so they are rounded back to the millisecond the
        fixture dated the frames with.
        """
        assert sample.point_cloud_data is not None
        lags = sample.point_cloud_data.points[:, 4]
        return [round(lag, 3) for lag in torch.unique_consecutive(lags).tolist()]


class TestSweepWindow(SweepLoadingTestCase):
    """The declared bounds of one side of the sweep window."""

    def test_rejects_a_zero_minimum_lag(self) -> None:
        """
        Input: a window whose smallest eligible distance is zero.
        Expected: lag zero marks the current frame, so a sweep may not use it.
        Check: a ValueError naming the bounds is raised.
        """
        with self.assertRaisesRegex(ValueError, "min time lag"):
            self.window(num=1, time_lag_range=(0.0, 1.0))

    def test_rejects_an_inverted_range(self) -> None:
        """
        Input: a window whose smallest distance exceeds its largest.
        Expected: the range admits nothing, so it is rejected at construction.
        Check: a ValueError naming the bounds is raised.
        """
        with self.assertRaisesRegex(ValueError, "min time lag"):
            self.window(num=1, time_lag_range=(1.0, 0.5))

    def test_rejects_an_empty_window(self) -> None:
        """
        Input: a window appending no sweeps.
        Expected: an unused side is declared by omitting it, not by asking for zero sweeps.
        Check: constructing the window raises.
        """
        with self.assertRaises(ValueError):
            self.window(num=0)


class TestLoadMultiSweepPointsFromFile(SweepLoadingTestCase):
    """Appending the stored sweeps of a record to the current frame."""

    def test_requires_a_window(self) -> None:
        """
        Input: a loader with neither a past nor a future window.
        Expected: appending nothing is the job of the single frame loader, so the
        configuration is rejected.
        Check: a ValueError pointing at LoadPointsFromFile is raised.
        """
        with self.assertRaisesRegex(ValueError, "LoadPointsFromFile"):
            LoadMultiSweepPointsFromFile()

    def test_rejects_a_window_hydra_did_not_build(self) -> None:
        """
        Input: a mapping in place of a SweepWindow, as a config missing its target yields.
        Expected: the loader reads the bounds off the window, so a mapping is rejected at
        construction instead of failing later on a missing attribute.
        Check: a TypeError naming the argument is raised.
        """
        with self.assertRaisesRegex(TypeError, "past must be a SweepWindow"):
            LoadMultiSweepPointsFromFile(past={"num": 1})

    def test_past_window_appends_the_frames_before_the_sample(self) -> None:
        """
        Input: a past window of two sweeps over a record holding two on either side.
        Expected: only the frames captured before the sample are appended, nearest first, so
        every appended point carries a positive lag.
        Check: read the distinct lags in order of appearance.
        """
        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=2))(self.build_sample())

        self.assertEqual(self.time_lags(loaded), [0.0, 0.05, 0.1])

    def test_future_window_appends_the_frames_after_the_sample(self) -> None:
        """
        Input: a future window of two sweeps over the same record.
        Expected: only the frames captured after the sample are appended, nearest first, and
        their lag is negative so a consumer reads the direction off the sign.
        Check: read the distinct lags in order of appearance.
        """
        loaded = LoadMultiSweepPointsFromFile(future=self.window(num=2))(self.build_sample())

        self.assertEqual(self.time_lags(loaded), [0.0, -0.05, -0.1])

    def test_both_windows_put_the_past_before_the_future(self) -> None:
        """
        Input: a past and a future window of one sweep each.
        Expected: the current frame leads the output, then the past sweeps and then the future
        ones, so the leading block stays the labeled frame.
        Check: read the distinct lags in order of appearance.
        """
        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=1), future=self.window(num=1))(
            self.build_sample()
        )

        self.assertEqual(self.time_lags(loaded), [0.0, 0.05, -0.05])

    def test_asking_for_more_sweeps_than_the_record_holds_appends_what_there_is(self) -> None:
        """
        Input: a past window of five sweeps over a record holding two.
        Expected: a scene that ends before the window is filled yields fewer sweeps, nothing
        is duplicated to pad it out.
        Check: only the two stored past frames are appended.
        """
        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=5))(self.build_sample())

        self.assertEqual(self.time_lags(loaded), [0.0, 0.05, 0.1])

    def test_a_frame_outside_the_range_is_unavailable(self) -> None:
        """
        Input: a past window whose largest distance excludes the farther stored frame.
        Expected: a frame outside the range is as unavailable as one the scene does not have,
        so it contributes no points.
        Check: only the nearer past frame is appended.
        """
        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=2, time_lag_range=(0.01, 0.07)))(
            self.build_sample()
        )

        self.assertEqual(self.time_lags(loaded), [0.0, 0.05])

    def test_random_selection_stays_inside_its_own_side(self) -> None:
        """
        Input: a past window of one sweep picked at random, drawn repeatedly.
        Expected: the random baseline varies over the eligible past frames and never reaches
        the future ones.
        Check: every draw appends one of the two stored past lags.
        """
        loader = LoadMultiSweepPointsFromFile(past=self.window(num=1, selection="random"))

        drawn = {self.time_lags(loader(self.build_sample()))[1] for _ in range(20)}

        self.assertTrue(drawn.issubset({0.05, 0.1}))

    def test_rejects_a_stored_sweep_dated_at_the_sample(self) -> None:
        """
        Input: a record whose stored sweep shares the timestamp of the sample.
        Expected: lag zero marks the current frame, so a sweep with that timestamp is rejected.
        Check: a ValueError naming the timestamp clash is raised.
        """
        frames = [self.lidar_point_cloud_samples[0], self.write_frame(1, time_offset=0.0)]

        with self.assertRaisesRegex(ValueError, "timestamp of its current frame"):
            LoadMultiSweepPointsFromFile(past=self.window(num=1))(self.build_sample(frames))

    def test_sweeps_are_moved_into_the_current_lidar_frame(self) -> None:
        """
        Input: a past and a future sweep, each with its own rotation around z and translation
        from the current lidar frame to the sweep frame.
        Expected: every sweep point is moved back by the inverse of its own matrix.
        Check: the coordinates of the past and of the future sweep block.
        """
        past_to_sweep = torch.eye(4, dtype=torch.float32)
        past_to_sweep[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        past_to_sweep[:3, 3] = torch.tensor([0.0, 3.0, 0.0])
        future_to_sweep = torch.eye(4, dtype=torch.float32)
        future_to_sweep[:3, :3] = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
        future_to_sweep[:3, 3] = torch.tensor([1.0, 0.0, 0.5])
        # Every point of frame 1 sits at (1, 1, 1) and every point of frame 2 at (2, 2, 2)
        frames = [
            self.lidar_point_cloud_samples[0],
            self.write_frame(1, time_offset=0.05)._replace(
                lidar_sensor_to_lidar_sweep_matrix=past_to_sweep
            ),
            self.write_frame(2, time_offset=-0.05)._replace(
                lidar_sensor_to_lidar_sweep_matrix=future_to_sweep
            ),
        ]

        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=1), future=self.window(num=1))(
            self.build_sample(frames)
        )

        assert loaded.point_cloud_data is not None
        coordinates = loaded.point_cloud_data.points[:, :3]
        past_block = coordinates[NUM_POINTS : 2 * NUM_POINTS]
        future_block = coordinates[2 * NUM_POINTS :]
        torch.testing.assert_close(
            past_block, torch.tensor([-2.0, -1.0, 1.0]).expand(NUM_POINTS, 3)
        )
        torch.testing.assert_close(
            future_block, torch.tensor([-1.0, -2.0, 1.5]).expand(NUM_POINTS, 3)
        )

    def test_the_sweeps_take_the_ignore_label(self) -> None:
        """
        Input: a labeled sample with a past and a future window of one sweep each.
        Expected: the sweeps only shape the geometry, so their points carry the ignore index
        while the labels of the current frame stay in place.
        Check: compare the label block of the current frame and of the sweeps.
        """
        loaded = LoadMultiSweepPointsFromFile(past=self.window(num=1), future=self.window(num=1))(
            self.build_sample(with_labels=True)
        )

        assert loaded.segmentation3d_gt_sample is not None
        labels = loaded.segmentation3d_gt_sample.gt_semantic_mask
        self.assertEqual(labels.shape[0], 3 * NUM_POINTS)
        self.assertTrue(bool((labels[:NUM_POINTS] == 0).all()))
        self.assertTrue(bool((labels[NUM_POINTS:] == -1).all()))


class TestLoadPointsFromFile(SweepLoadingTestCase):
    """Reading the stored feature layout of a frame off its record row."""

    def test_reads_the_feature_count_the_record_declares(self) -> None:
        """
        Input: a record row declaring seven features per point, as a sensing corpus stores.
        Expected: the loader reshapes the file by the declared count instead of a configured
        one, so a wider corpus needs no pipeline change.
        Check: the loaded cloud holds the written number of points.
        """
        frames = [self.write_frame(0, time_offset=0.0, num_features=7)]

        loaded = self.build_sample(frames)

        assert loaded.point_cloud_data is not None
        self.assertEqual(len(loaded.point_cloud_data), NUM_POINTS)

    def test_rejects_a_column_the_frame_does_not_store(self) -> None:
        """
        Input: a frame storing four features read with a pipeline asking for five.
        Expected: reading past the stored layout would shift the features, so the mismatch
        is reported.
        Check: a ValueError naming the stored count is raised.
        """
        frames = [self.write_frame(0, time_offset=0.0, num_features=4)]
        sample = ModelGTSample(
            lidar_point_cloud_samples=frames,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

        with self.assertRaisesRegex(ValueError, "features stored per"):
            LoadPointsFromFile(use_dim=(0, 1, 2, 3, 4))(sample)

    def test_normalizes_the_intensity_to_the_unit_range(self) -> None:
        """
        Input: a frame whose every stored feature holds the full scale the database declares.
        Expected: the network consumes intensity in [0, 1] while the geometry keeps its
        meters, so only the intensity column is divided by the declared scale.
        Check: intensity reads 1.0 and a coordinate is untouched.
        """
        frames = [self.write_frame(255, time_offset=0.0)]

        loaded = self.build_sample(frames)

        assert loaded.point_cloud_data is not None
        points = loaded.point_cloud_data.points
        self.assertAlmostEqual(float(points[0, PointFieldIndex.INTENSITY]), 1.0, places=6)
        self.assertAlmostEqual(float(points[0, PointFieldIndex.X]), 255.0, places=4)

    def test_scaling_is_on_by_default(self) -> None:
        """The loader scales the intensity unless told otherwise."""
        self.assertTrue(LoadPointsFromFile().scale_intensity)
        self.assertTrue(LoadMultiSweepPointsFromFile(past=self.window(num=1)).scale_intensity)

    def test_keeps_the_raw_intensity_when_scaling_is_off(self) -> None:
        """
        Input: a frame whose every stored feature holds the full scale the database declares,
            read with ``scale_intensity=False`` as the Autoware runtime feeds it.
        Expected: the intensity column keeps its stored value.
        Check: intensity reads 255.0, like the untouched coordinate.
        """
        frames = [self.write_frame(255, time_offset=0.0)]
        sample = ModelGTSample(
            lidar_point_cloud_samples=frames,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

        loaded = LoadPointsFromFile(use_dim=(0, 1, 2, 3), scale_intensity=False)(sample)

        assert loaded.point_cloud_data is not None
        points = loaded.point_cloud_data.points
        self.assertAlmostEqual(float(points[0, PointFieldIndex.INTENSITY]), 255.0, places=4)
        self.assertAlmostEqual(float(points[0, PointFieldIndex.X]), 255.0, places=4)

    def test_multi_sweep_loader_keeps_the_raw_sweep_intensity_when_scaling_is_off(self) -> None:
        """
        Input: a current frame and one past sweep both storing the full scale intensity, loaded
            with scaling off on both loaders.
        Expected: the appended sweep points keep the raw intensity like the current frame.
        Check: every intensity reads 255.0.
        """
        frames = [self.write_frame(255, time_offset=0.0), self.write_frame(255, time_offset=0.1)]
        sample = ModelGTSample(
            lidar_point_cloud_samples=frames,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )
        current = LoadPointsFromFile(use_dim=(0, 1, 2, 3), scale_intensity=False)(sample)

        loaded = LoadMultiSweepPointsFromFile(
            past=self.window(num=1), use_dim=(0, 1, 2, 3), scale_intensity=False
        )(current)

        assert loaded.point_cloud_data is not None
        intensities = loaded.point_cloud_data.points[:, PointFieldIndex.INTENSITY]
        self.assertEqual(len(intensities), 2 * NUM_POINTS)
        self.assertTrue(torch.allclose(intensities, torch.full_like(intensities, 255.0)))

    def test_the_labels_leave_with_the_points_removed_around_the_origin(self) -> None:
        """
        Input: a labeled frame with one point inside the removal radius and two outside it.
        Expected: the removed point takes its label along, so every kept point keeps its own.
        Check: the kept points and their labels.
        """
        path = self.root / "close.bin"
        points = np.zeros((3, 5), dtype=np.float32)
        points[0, :2] = 0.5
        points[1, 0] = 5.0
        points[2, 1] = 5.0
        points.tofile(path)
        frame = LiDARPointCloudSample(
            point_cloud_path=str(path),
            timestamp=self.SAMPLE_TIMESTAMP,
            num_features=5,
            intensity_scale=255.0,
            sensor_to_ego_pose_matrix=torch.eye(4, dtype=torch.float32),
            lidar_to_ego_pose_to_global_matrix=torch.eye(4, dtype=torch.float32),
            lidar_sensor_to_lidar_sweep_matrix=torch.eye(4, dtype=torch.float32),
        )
        sample = ModelGTSample(
            lidar_point_cloud_samples=[frame],
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=Segmentation3DGTSample(
                gt_semantic_mask=torch.tensor([1, 2, 3]), ignore_index=-1
            ),
        )

        loaded = LoadPointsFromFile(use_dim=(0, 1, 2, 3), bev_remove_radius=1.0)(sample)

        assert loaded.point_cloud_data is not None
        assert loaded.segmentation3d_gt_sample is not None
        kept = loaded.point_cloud_data.points
        self.assertEqual(kept[:, PointFieldIndex.X].tolist(), [5.0, 0.0])
        self.assertEqual(kept[:, PointFieldIndex.Y].tolist(), [0.0, 5.0])
        self.assertEqual(loaded.segmentation3d_gt_sample.gt_semantic_mask.tolist(), [2, 3])

    def test_serves_one_lidar_source_in_its_own_sensor_frame(self) -> None:
        """
        Input: a merged frame whose points carry their own index, and a source view naming
        points 2 to 5 of a sensor mounted 1 m ahead of the merged frame and turned by 90 deg.
        Expected: only the points of the source are served, moved into the sensor frame.
        Check: the point count and the transformed coordinates of the first served point.
        """
        path = self.root / "merged.bin"
        points = np.zeros((8, 5), dtype=np.float32)
        points[:, 0] = np.arange(8, dtype=np.float32)
        points.tofile(path)
        sensor_to_frame = torch.eye(4, dtype=torch.float32)
        sensor_to_frame[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        sensor_to_frame[0, 3] = 1.0
        sample = LiDARPointCloudSample(
            point_cloud_path=str(path),
            timestamp=self.SAMPLE_TIMESTAMP,
            num_features=5,
            intensity_scale=255.0,
            sensor_to_ego_pose_matrix=torch.eye(4, dtype=torch.float32),
            lidar_to_ego_pose_to_global_matrix=torch.eye(4, dtype=torch.float32),
            lidar_sensor_to_lidar_sweep_matrix=torch.eye(4, dtype=torch.float32),
            source_view=LidarSourceView(
                point_index_begin=2, num_points=3, sensor_to_frame_matrix=sensor_to_frame
            ),
        )

        loaded = LoadPointsFromFile(use_dim=(0, 1, 2, 3))(self.build_sample([sample]))

        assert loaded.point_cloud_data is not None
        served = loaded.point_cloud_data.points
        self.assertEqual(served.shape[0], 3)
        # Point 2 of the merged frame sits 1 m ahead of the sensor, which faces the frame y axis
        self.assertAlmostEqual(float(served[0, PointFieldIndex.X]), 0.0, places=5)
        self.assertAlmostEqual(float(served[0, PointFieldIndex.Y]), -1.0, places=5)


class TestLoadLidarSources(SweepLoadingTestCase):
    """The lidar source the loaders record for every point."""

    CHANNEL_NAMES = {"token-left": "LIDAR_LEFT", "token-right": "LIDAR_RIGHT"}

    def merged_frame(self, entries: list[dict], index: int = 0, time_offset: float = 0.0):
        """Write a merged frame of eight points, each holding its row in x, and its index file.

        Args:
            entries: Entries of the index file, a sensor token with its first point and length.
            index: Position of the frame in the record, to name its files.
            time_offset: Seconds the frame was captured before the sample.

        Returns:
            LiDARPointCloudSample of the LIDAR_CONCAT frame with its source index.
        """
        frame = self.write_frame(index, time_offset)
        points = np.zeros((NUM_POINTS, 5), dtype=np.float32)
        points[:, 0] = np.arange(NUM_POINTS, dtype=np.float32)
        points.tofile(frame.point_cloud_path)
        index_path = self.root / f"frame_{index}.json"
        index_path.write_text(json.dumps({"sources": entries}))
        return frame._replace(
            channel_name="LIDAR_CONCAT",
            source_index=LidarSourceIndex(
                index_path=str(index_path), channel_names=self.CHANNEL_NAMES
            ),
        )

    @staticmethod
    def entries(left_length: int = 3, right_begin: int = 3) -> list[dict]:
        """Index file entries: LIDAR_LEFT from point 0, LIDAR_RIGHT up to the last point.

        Args:
            left_length: Number of points of LIDAR_LEFT.
            right_begin: First point of LIDAR_RIGHT.

        Returns:
            The two entries.
        """
        return [
            {"sensor_token": "token-left", "idx_begin": 0, "length": left_length},
            {
                "sensor_token": "token-right",
                "idx_begin": right_begin,
                "length": NUM_POINTS - right_begin,
            },
        ]

    def load(self, frames: list[LiDARPointCloudSample], **kwargs) -> ModelGTSample:
        """Load the current frame of a record with the given loader arguments.

        Args:
            frames: Stored frames of the record, the current one first.
            **kwargs: Arguments of the loader besides ``use_dim``.

        Returns:
            ModelGTSample with the loaded points.
        """
        sample = ModelGTSample(
            lidar_point_cloud_samples=frames,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )
        return LoadPointsFromFile(use_dim=(0, 1, 2, 3), **kwargs)(sample)

    @staticmethod
    def sources_by_row(sample: ModelGTSample) -> dict[int, str]:
        """Name the source of every loaded point by the row its x coordinate holds.

        Args:
            sample: Sample with loaded points carrying sources.

        Returns:
            The source name by file row.
        """
        points = sample.point_cloud_data
        return {
            int(row): points.source_names[index]
            for row, index in zip(points.points[:, 0].tolist(), points.source_indices.tolist())
        }

    def test_sources_are_not_loaded_by_default(self) -> None:
        """Test that the loader records no source unless it is asked to.

        Input: a merged frame with an index file, loaded with the default arguments.
        Expected: the points carry no source and the index file is not needed.
        Check: the source indices.
        """
        loaded = self.load([self.merged_frame(self.entries())])

        self.assertIsNone(loaded.point_cloud_data.source_indices)

    def test_a_merged_frame_takes_the_sources_of_its_index_file(self) -> None:
        """Test that every point of a merged cloud gets the source its index file names.

        Input: eight points, rows 0 to 2 from LIDAR_LEFT and 3 to 7 from LIDAR_RIGHT, with
        the points of rows 0 and 1 inside the removal radius of 1.5 m.
        Expected: rows 2 to 7 remain, row 2 from LIDAR_LEFT and the others from LIDAR_RIGHT.
        Check: the source of every remaining point by its row.
        """
        loaded = self.load(
            [self.merged_frame(self.entries())], load_lidar_sources=True, bev_remove_radius=1.5
        )

        self.assertEqual(
            self.sources_by_row(loaded),
            {
                2: "LIDAR_LEFT",
                3: "LIDAR_RIGHT",
                4: "LIDAR_RIGHT",
                5: "LIDAR_RIGHT",
                6: "LIDAR_RIGHT",
                7: "LIDAR_RIGHT",
            },
        )

    def test_a_single_lidar_gives_every_point_its_channel(self) -> None:
        """Test that a cloud without an index file is one source, its channel.

        Input: a LIDAR_TOP frame without an index file, and a frame that names no channel.
        Expected: every point from LIDAR_TOP, and a ValueError for the frame without channel.
        Check: the source names and indices, and the exception.
        """
        frame = self.lidar_point_cloud_samples[0]

        loaded = self.load([frame._replace(channel_name="LIDAR_TOP")], load_lidar_sources=True)

        self.assertEqual(loaded.point_cloud_data.source_names, ("LIDAR_TOP",))
        self.assertEqual(loaded.point_cloud_data.source_indices.tolist(), [0] * NUM_POINTS)
        with self.assertRaisesRegex(ValueError, "names no lidar channel"):
            self.load([frame], load_lidar_sources=True)

    def test_an_index_file_that_does_not_cover_every_point_once_is_refused(self) -> None:
        """Test that a broken index file fails instead of giving points a wrong source.

        Input: index files that leave rows 3 and 4 to no source, that give row 2 to both
        sources, and that name a sensor the record does not list.
        Expected: a ValueError for each.
        Check: the exceptions and their messages.
        """
        unknown = [{"sensor_token": "token-rear", "idx_begin": 0, "length": NUM_POINTS}]
        cases = (
            (self.entries(left_length=3, right_begin=5), "to no lidar source"),
            (self.entries(left_length=3, right_begin=2), "overlap another source"),
            (unknown, "token-rear"),
        )
        for index, (entries, message) in enumerate(cases):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.load([self.merged_frame(entries, index=index)], load_lidar_sources=True)

    def test_sweeps_keep_the_sources_of_their_own_index_files(self) -> None:
        """Test that the sweep points carry the sources of their own frame.

        Input: a current frame split 3 / 5 between LIDAR_LEFT and LIDAR_RIGHT, and one past
        sweep split 6 / 2, both loaded with sources.
        Expected: 16 points, 3 + 6 from LIDAR_LEFT and 5 + 2 from LIDAR_RIGHT.
        Check: the number of points of each source.
        """
        current = self.merged_frame(self.entries(3, 3))
        sweep = self.merged_frame(self.entries(6, 6), index=1, time_offset=0.05)
        loaded = self.load([current, sweep], load_lidar_sources=True)

        output = LoadMultiSweepPointsFromFile(
            past=self.window(1),
            use_dim=(0, 1, 2, 3),
            bev_remove_radius=0.0,
            load_lidar_sources=True,
        )(loaded)

        points = output.point_cloud_data
        self.assertEqual(len(points), 16)
        self.assertEqual(int(points.source_mask(["LIDAR_LEFT"]).sum()), 9)
        self.assertEqual(int(points.source_mask(["LIDAR_RIGHT"]).sum()), 7)


if __name__ == "__main__":
    unittest.main()
