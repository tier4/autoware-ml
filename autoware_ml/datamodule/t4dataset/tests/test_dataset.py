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

"""Tests for the image and lidar samples the T4 multi task dataset serves."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytest
import polars as pl

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDatasetSchema
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.datamodule.t4dataset import dataset as dataset_module
from autoware_ml.datamodule.t4dataset.dataset import T4Dataset
from autoware_ml.metrics.geometry.lanelet import LaneletMapProvider, T4LaneletMapResolver

_ROOT = "/data/t4dataset"
_SCENE = "db_test_v1/0a1b2c3d-0000-4000-8000-000000000000/0"


def camera_frame(channel: str, step: int = 0) -> dict:
    """
    Record table row of one camera frame, with the calibration a projection needs.

    Args:
      channel: Camera channel name.
      step: Number of frames before the sample time, 0 for the frame at the sample time.

    Returns:
      dict: Image frame as the record table stores it, taken ``step`` tenths of a second
        before the sample time.
    """
    return ImageFrameDataModel(
        image_frame_id=f"{channel}-token-{step}",
        image_keyframe=step == 0,
        image_sensor_id=f"{channel}-sensor",
        image_sensor_channel_name=channel,
        image_timestamp_seconds=-0.1 * step,
        image_relative_path=f"{_SCENE}/data/{channel}/{step:05d}.jpg",
        image_height=1080,
        image_width=1920,
        cam2img=np.eye(3),
        image_distortion_coefficients=[0.0, 0.0, 0.0, 0.0, 0.0],
        image_distortion_model="plumb_bob",
        image_sensor_to_ego_pose_matrix=np.eye(4),
        image_frame_ego_pose_to_global_matrix=np.eye(4),
        lidar2cam=np.eye(4),
        lidar2img=np.eye(4),
    ).to_dictionary()


def build_dataset(
    image_frames: list[list[list[dict]]],
    camera_names: list[str] | None = None,
    camera_sources: list[str] | None = None,
    map_provider: object | None = None,
    camera_history_frames: int = 0,
) -> T4Dataset:
    """
    Dataset over records that carry the given camera frames.

    Args:
      image_frames: Camera frames of every record, as the record table stores them. The
        frames of every camera at the sample time come first, then one list per sweep.
      camera_names: Cameras the dataset serves, None for every camera of a record.
      camera_sources: Cameras the dataset serves one by one.
      map_provider: Map provider of the database, None when it ships no maps.
      camera_history_frames: Earlier frames of every served camera each sample carries.

    Returns:
      T4Dataset: Dataset serving those records, with no task datasets attached.
    """
    records = pl.DataFrame(
        {DatasetTableSchema.IMAGE_FRAMES.name: image_frames},
        schema={DatasetTableSchema.IMAGE_FRAMES.name: DatasetTableSchema.IMAGE_FRAMES.dtype},
    )
    return T4Dataset(
        lidar_intensity_scale=255.0,
        database_root_path=_ROOT,
        max_num_3d_gt_bboxes=0,
        dataset_records_dataframe=records,
        transforms=None,
        dataset_tasks=MappingProxyType({}),
        det3d_supervised=True,
        seg3d_supervised=True,
        camera_names=camera_names,
        camera_sources=camera_sources,
        map_provider=map_provider,
        camera_history_frames=camera_history_frames,
    )


def test_every_camera_at_the_sample_time_is_served_and_the_sweeps_are_not() -> None:
    dataset = build_dataset(
        [[[camera_frame("CAM_FRONT"), camera_frame("CAM_BACK")], [camera_frame("CAM_FRONT")]]]
    )

    samples = dataset.get_image_data_samples(0, 0)

    assert samples is not None
    assert [sample.camera_name for sample in samples] == ["CAM_FRONT", "CAM_BACK"]


def test_the_declared_cameras_are_served_in_their_order() -> None:
    cameras = ["CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT"]
    dataset = build_dataset(
        [[[camera_frame(camera) for camera in cameras]]], camera_names=["CAM_BACK", "CAM_FRONT"]
    )

    samples = dataset.get_image_data_samples(0, 0)

    assert samples is not None
    assert [sample.camera_name for sample in samples] == ["CAM_BACK", "CAM_FRONT"]


def test_records_missing_a_declared_camera_are_left_out() -> None:
    # On a corpus where every lidar frame is a record, a camera can have no frame at the
    # lidar timestamp, so the record cannot serve the model and is dropped.
    dataset = build_dataset(
        [
            [[camera_frame("CAM_FRONT")]],
            [[camera_frame("CAM_FRONT"), camera_frame("CAM_BACK")]],
            [[]],
            [],
        ],
        camera_names=["CAM_FRONT", "CAM_BACK"],
    )

    assert len(dataset) == 1
    samples = dataset.get_image_data_samples(0, 0)
    assert samples is not None
    assert [sample.camera_name for sample in samples] == ["CAM_FRONT", "CAM_BACK"]


def test_rejects_cameras_no_record_holds() -> None:
    with pytest.raises(ValueError, match="CAM_BACK"):
        build_dataset([[[camera_frame("CAM_FRONT")]]], camera_names=["CAM_BACK"])


def test_rejects_repeated_camera_names() -> None:
    with pytest.raises(ValueError, match="distinct"):
        build_dataset([[[camera_frame("CAM_FRONT")]]], camera_names=["CAM_FRONT", "CAM_FRONT"])


def test_camera_sources_serve_each_camera_as_its_own_sample() -> None:
    cameras = ["CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT"]
    records = [[[camera_frame(camera) for camera in cameras]] for _ in range(2)]
    dataset = build_dataset(records, camera_sources=["CAM_BACK", "CAM_FRONT"])

    assert len(dataset) == 4
    served = [dataset.get_image_data_samples(0, source_index) for source_index in range(2)]
    assert [[sample.camera_name for sample in samples] for samples in served] == [
        ["CAM_BACK"],
        ["CAM_FRONT"],
    ]


def test_camera_sources_leave_out_records_missing_one_of_them() -> None:
    dataset = build_dataset(
        [[[camera_frame("CAM_FRONT")]], [[camera_frame("CAM_FRONT"), camera_frame("CAM_BACK")]]],
        camera_sources=["CAM_FRONT", "CAM_BACK"],
    )

    assert len(dataset) == 2


@pytest.mark.parametrize(
    "selection",
    [
        {"camera_names": ["CAM_FRONT"], "camera_sources": ["CAM_FRONT"]},
        {"camera_sources": ["CAM_FRONT"], "lidar_sources": ["LIDAR_TOP"]},
    ],
)
def test_camera_sources_reject_other_selections(selection: dict) -> None:
    records = pl.DataFrame(
        {DatasetTableSchema.IMAGE_FRAMES.name: [[[camera_frame("CAM_FRONT")]]]},
        schema={DatasetTableSchema.IMAGE_FRAMES.name: DatasetTableSchema.IMAGE_FRAMES.dtype},
    )

    with pytest.raises(ValueError):
        T4Dataset(
            lidar_intensity_scale=255.0,
            database_root_path=_ROOT,
            max_num_3d_gt_bboxes=0,
            dataset_records_dataframe=records,
            transforms=None,
            dataset_tasks=MappingProxyType({}),
            det3d_supervised=True,
            seg3d_supervised=True,
            **selection,
        )


def test_a_record_without_a_camera_at_the_sample_time_carries_no_image() -> None:
    dataset = build_dataset([[[], [camera_frame("CAM_FRONT")]], []])

    assert dataset.get_image_data_samples(0, 0) is None
    assert dataset.get_image_data_samples(1, 0) is None


def history_record(cameras: dict[str, int]) -> list[list[dict]]:
    """
    Camera frames of one record built with earlier camera frames.

    Args:
      cameras: Number of earlier frames of every camera, in the order of the record.

    Returns:
      list[list[dict]]: The frames at the sample time, then one list per step back holding
        the cameras that have a frame that many steps back.
    """
    return [
        [
            camera_frame(channel, step)
            for channel, num_frames in cameras.items()
            if step <= num_frames
        ]
        for step in range(max(cameras.values()) + 1)
    ]


class TestCameraHistory(unittest.TestCase):
    def test_that_every_served_camera_gets_its_earlier_frames_nearest_first(self) -> None:
        """
        Test that the history of a sample holds the asked number of frames of every camera.

        Input: a record with 3 earlier frames of CAM_FRONT and CAM_BACK, served with 2 earlier
          frames for CAM_BACK then CAM_FRONT.
        Expected: both cameras, by name, with the frames 1 and 2 steps back.
        Check: the camera names, image paths and timestamps.
        """
        dataset = build_dataset(
            [history_record({"CAM_FRONT": 3, "CAM_BACK": 3})], camera_history_frames=2
        )

        history = dataset.get_image_history_samples(0, ["CAM_BACK", "CAM_FRONT"])

        self.assertEqual(list(history), ["CAM_BACK", "CAM_FRONT"])
        self.assertEqual(
            [Path(sample.image_path).name for sample in history["CAM_FRONT"]],
            ["00001.jpg", "00002.jpg"],
        )
        self.assertEqual([sample.timestamp for sample in history["CAM_BACK"]], [-0.1, -0.2])

    def test_that_records_short_of_history_are_left_out(self) -> None:
        """
        Test that a record whose served camera has fewer earlier frames than asked is dropped.

        Input: records with (CAM_FRONT, CAM_BACK) earlier frames (2, 2), (2, 1), (1, 2), a
          record without any and a record without camera frames, as a frame between key frames
          stores, served with 2 earlier frames of every camera, then of CAM_FRONT only.
        Expected: every camera: the first record only; CAM_FRONT only: the first two.
        Check: the number of served records.
        """
        records = [
            history_record({"CAM_FRONT": 2, "CAM_BACK": 2}),
            history_record({"CAM_FRONT": 2, "CAM_BACK": 1}),
            history_record({"CAM_FRONT": 1, "CAM_BACK": 2}),
            history_record({"CAM_FRONT": 0, "CAM_BACK": 0}),
            [],
        ]

        self.assertEqual(len(build_dataset(records, camera_history_frames=2)), 1)
        self.assertEqual(
            len(build_dataset(records, camera_names=["CAM_FRONT"], camera_history_frames=2)), 2
        )

    def test_that_a_dataset_serving_earlier_frames_serves_cameras(self) -> None:
        """
        Test that asking for earlier camera frames counts as serving cameras.

        Input: a dataset over every camera of its records, without image-loading transforms,
          with 1 earlier frame and with none.
        Expected: it serves cameras with the earlier frame only, so the datamodule refuses it
          on a database of frames between key frames, which hold no camera frames.
        Check: serves_cameras of both datasets.
        """
        record = history_record({"CAM_FRONT": 1})

        self.assertTrue(build_dataset([record], camera_history_frames=1).serves_cameras)
        self.assertFalse(build_dataset([record]).serves_cameras)

    def test_that_a_corpus_without_enough_history_is_refused(self) -> None:
        """
        Test that serving more earlier frames than any record holds fails.

        Input: a record with 1 earlier frame of CAM_FRONT, served with 2.
        Expected: a ValueError naming the number of frames.
        """
        with self.assertRaisesRegex(ValueError, "2 earlier frames"):
            build_dataset([history_record({"CAM_FRONT": 1})], camera_history_frames=2)

    def test_that_invalid_settings_are_refused(self) -> None:
        """
        Test that a negative count and a history for single lidar sources are refused.

        Input: -1 earlier frames; 1 earlier frame with a lidar source served.
        Expected: a ValueError each.
        """
        for settings in (
            {"camera_history_frames": -1},
            {"camera_history_frames": 1, "lidar_sources": ["LIDAR_TOP"]},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                T4Dataset(
                    lidar_intensity_scale=255.0,
                    database_root_path=_ROOT,
                    transforms=None,
                    dataset_tasks=MappingProxyType({}),
                    **settings,
                )

    def test_that_a_sample_carries_the_history_of_its_served_cameras(self) -> None:
        """
        Test that the sample carries the history of the cameras it serves, and none by default.

        Input: a record with 2 earlier frames of CAM_FRONT and CAM_BACK, served one camera per
          sample with 1 earlier frame, and served without history.
        Expected: the CAM_BACK sample carries the CAM_BACK frame 1 step back only; without
          history the sample carries none.
        Check: the history of the samples.
        """
        record = history_record({"CAM_FRONT": 2, "CAM_BACK": 2})
        for camera_history_frames, expected in ((1, {"CAM_BACK": ["00001.jpg"]}), (0, None)):
            dataset = build_dataset(
                [record],
                camera_sources=["CAM_FRONT", "CAM_BACK"],
                camera_history_frames=camera_history_frames,
            )
            with (
                patch.object(
                    dataset,
                    "get_frame_meta_sample",
                    lambda record_index, source_view: SimpleNamespace(key_frame=True),
                ),
                patch.object(
                    dataset,
                    "get_lidar_pointcloud_data_samples",
                    lambda record_index, source_view: [],
                ),
            ):
                history = dataset.get_data_sample(1).image_history_samples

            with self.subTest(camera_history_frames=camera_history_frames):
                served = (
                    None
                    if history is None
                    else {
                        name: [Path(sample.image_path).name for sample in samples]
                        for name, samples in history.items()
                    }
                )
                self.assertEqual(served, expected)


def lidar_history_records(steps_per_record: list[list[int]]) -> pl.DataFrame:
    """
    Records holding lidar frames at the given steps, as the record table stores them.

    Args:
      steps_per_record: For every record, the steps of its lidar frames: 0 for the current
        frame, which comes first, a positive step for a sweep taken that many tenths of a
        second earlier and a negative one for a later sweep.

    Returns:
      pl.DataFrame: The records, with the lidar timestamps only.
    """
    timestamp_name = LidarFrameDatasetSchema.lidar_timestamp_seconds.name
    return pl.DataFrame(
        {
            DatasetTableSchema.LIDAR_FRAMES.name: [
                [{timestamp_name: 100.0 - 0.1 * step} for step in steps]
                for steps in steps_per_record
            ]
        },
        schema={
            DatasetTableSchema.LIDAR_FRAMES.name: pl.List(pl.Struct({timestamp_name: pl.Float64}))
        },
    )


class TestLidarHistory(unittest.TestCase):
    def test_that_records_short_of_earlier_sweeps_are_left_out(self) -> None:
        """
        Test that the records storing fewer earlier sweeps than asked are dropped.

        Input: records storing 3 earlier and 1 later sweep, 2 earlier and 3 later sweeps (in
          shuffled order), and only later sweeps; 2 earlier sweeps asked.
        Expected: the first two records kept, counting only the sweeps taken before the
          current frame.
        Check: the kept records.
        """
        records = lidar_history_records([[0, 1, 2, 3, -1], [0, -1, 2, -2, 1, -3], [0, -1, -2]])

        selected = dataset_module.select_records_with_lidar_history(records, 2)

        self.assertEqual(selected.height, 2)
        self.assertTrue(selected.equals(records.head(2)))

    def test_that_the_dataset_filters_and_refuses_impossible_settings(self) -> None:
        """
        Test that the dataset keeps the records with the asked sweeps and refuses bad settings.

        Input: the dataset with 3 earlier sweeps over records storing 3 and 2; with 4 earlier
          sweeps; with -1; with 1 and a lidar source served.
        Expected: one record kept; a ValueError naming 4 sweeps; a ValueError each for the
          other two.
        """
        records = lidar_history_records([[0, 1, 2, 3], [0, 1, 2]])

        def build(**settings: object) -> T4Dataset:
            return T4Dataset(
                lidar_intensity_scale=255.0,
                database_root_path=_ROOT,
                dataset_records_dataframe=records,
                transforms=None,
                dataset_tasks=MappingProxyType({}),
                **settings,
            )

        self.assertEqual(len(build(lidar_history_frames=3)), 1)
        self.assertEqual(len(build()), 2)
        with self.assertRaisesRegex(ValueError, "4 earlier lidar sweeps"):
            build(lidar_history_frames=4)
        for settings in (
            {"lidar_history_frames": -1},
            {"lidar_history_frames": 1, "lidar_sources": ["LIDAR_TOP"]},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                build(**settings)


def test_lidar_sources_multiply_the_samples_of_every_record() -> None:
    records = pl.DataFrame({DatasetTableSchema.LIDAR_SOURCES.name: [None, None]})
    dataset = T4Dataset(
        lidar_intensity_scale=255.0,
        database_root_path=_ROOT,
        max_num_3d_gt_bboxes=0,
        dataset_records_dataframe=records,
        transforms=None,
        dataset_tasks=MappingProxyType({}),
        det3d_supervised=True,
        seg3d_supervised=True,
        lidar_sources=["LIDAR_FRONT_LOWER", "LIDAR_REAR_LOWER"],
    )

    assert len(dataset) == 4


def test_a_record_without_lidar_sources_cannot_serve_one() -> None:
    records = pl.DataFrame({DatasetTableSchema.LIDAR_SOURCES.name: [None]})
    dataset = T4Dataset(
        lidar_intensity_scale=255.0,
        database_root_path=_ROOT,
        max_num_3d_gt_bboxes=0,
        dataset_records_dataframe=records,
        transforms=None,
        dataset_tasks=MappingProxyType({}),
        det3d_supervised=True,
        seg3d_supervised=True,
        lidar_sources=["LIDAR_FRONT_LOWER"],
    )

    with pytest.raises(ValueError, match="lists no lidar sources"):
        dataset.get_lidar_source_view(0, "LIDAR_FRONT_LOWER")


def test_lidar_sources_reject_detection3d() -> None:
    with pytest.raises(ValueError, match="cannot run on single lidar sources"):
        T4Dataset(
            lidar_intensity_scale=255.0,
            database_root_path=_ROOT,
            max_num_3d_gt_bboxes=0,
            dataset_records_dataframe=pl.DataFrame(),
            transforms=None,
            dataset_tasks=MappingProxyType({"detection3d": lambda **kwargs: None}),
            det3d_supervised=True,
            seg3d_supervised=True,
            lidar_sources=["LIDAR_FRONT_LOWER"],
        )


class _Provider:
    """Stand-in map provider, the dataset only keeps it for the evaluation filters."""


def test_the_dataset_keeps_the_map_provider_of_its_database_through_binding() -> None:
    provider = _Provider()
    dataset = build_dataset([[[camera_frame("CAM_FRONT")]]], map_provider=provider)

    bound = dataset.bind(dataset.dataset_records_dataframe)

    assert dataset.map_provider is provider
    assert bound.map_provider is provider


def test_a_database_without_maps_leaves_the_dataset_without_a_provider() -> None:
    dataset = build_dataset([[[camera_frame("CAM_FRONT")]]])

    assert dataset.map_provider is None


def _lidar_frame(scene: str) -> dict:
    """The record table entry of a keyframe lidar frame stored under the scene directory."""
    return {
        "lidar_frame_id": "frame-0",
        "lidar_keyframe": True,
        "lidar_sensor_id": "lidar",
        "lidar_sensor_channel_name": "LIDAR_TOP",
        "lidar_timestamp_seconds": 0.0,
        "lidar_pointcloud_relative_path": f"{scene}/data/LIDAR_TOP/0.pcd.bin",
        "lidar_pointcloud_source_relative_path": None,
        "lidar_pointcloud_num_features": 5,
        "lidar_sensor_to_ego_pose_matrix": np.eye(4).tolist(),
        "lidar_frame_ego_pose_to_global_matrix": np.eye(4).tolist(),
        "lidar_sensor_to_lidar_sweep_matrix": np.eye(4).tolist(),
        "lidar_pointcloud_semantic_mask_relative_path": None,
    }


def _dataset_over(root: Path, records: pl.DataFrame, map_provider: object | None) -> T4Dataset:
    return T4Dataset(
        lidar_intensity_scale=255.0,
        database_root_path=str(root),
        max_num_3d_gt_bboxes=0,
        dataset_records_dataframe=records,
        transforms=None,
        dataset_tasks=MappingProxyType({}),
        det3d_supervised=True,
        seg3d_supervised=True,
        map_provider=map_provider,
    )


def test_frame_meta_carries_the_map_resolved_against_the_datasets_own_root(tmp_path: Path) -> None:
    """
    Input: a source over a corpus under the dataset root ``other_data/t4dataset`` whose record
    carries a map and a sample time, with its maps resolved against its own root, against the main
    corpus root ``data/t4dataset`` and without a map provider.
    Expected: a source over another corpus resolves the maps of its frames against its own root;
    looked up against the main corpus root, as the metrics used to do for every source, the same
    frames have no map and drop out of the map-backed slices silently. The frame meta also
    carries the sample time of the record.
    Check: the frame meta of the own-root lookup holds the time, the scene token and the map
    path, and the other two lookups have no map.
    """
    main_root = tmp_path / "data" / "t4dataset"
    other_root = tmp_path / "other_data" / "t4dataset"
    scene = "db_default/0a1b2c3d-0000-4000-8000-000000000000/0"
    map_path = other_root / scene / "map" / "lanelet2_map.osm"
    map_path.parent.mkdir(parents=True)
    map_path.write_text("<osm></osm>")
    # The frame meta also reads the sample time of the record, so the table carries it.
    records = pl.DataFrame(
        {
            DatasetTableSchema.LIDAR_FRAMES.name: [[_lidar_frame(scene)]],
            DatasetTableSchema.TIMESTAMP_SECONDS.name: [12.5],
        },
        schema={
            DatasetTableSchema.LIDAR_FRAMES.name: DatasetTableSchema.LIDAR_FRAMES.dtype,
            DatasetTableSchema.TIMESTAMP_SECONDS.name: DatasetTableSchema.TIMESTAMP_SECONDS.dtype,
        },
    )

    own_corpus = _dataset_over(
        other_root, records, LaneletMapProvider(T4LaneletMapResolver(str(other_root)))
    )
    sample = own_corpus.get_frame_meta_sample(0, None)
    assert sample.timestamp == 12.5

    assert sample.scene_token == scene
    assert sample.lanelet_map_path == str(map_path)

    main_corpus_lookup = _dataset_over(
        other_root, records, LaneletMapProvider(T4LaneletMapResolver(str(main_root)))
    )
    assert main_corpus_lookup.get_frame_meta_sample(0, None).lanelet_map_path is None
    assert (
        _dataset_over(other_root, records, None).get_frame_meta_sample(0, None).lanelet_map_path
        is None
    )


class _LoggingTask(BaseDatasetTask):
    """A task recording every call to log_dataset_info."""

    calls: list[int] = []

    def hash_repr(self) -> str:
        return "_LoggingTask()"

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        return dataset_records_dataframe

    def get_data_sample(self, idx: int) -> ModelGTSample:
        raise AssertionError("not read in this test")

    def log_dataset_info(self) -> None:
        _LoggingTask.calls.append(len(self.dataset_records_dataframe))


@pytest.mark.parametrize("rank,expected_calls", [(0, [1]), (1, [])])
def test_binding_summarises_the_tasks_on_rank_zero_only(
    rank: int, expected_calls: list[int]
) -> None:
    """
    Input: a dataset bound to one record on rank 0 and on rank 1.
    Expected: every rank binds the records of every stage, so only rank zero pays for and
        prints the task summaries.
    Check: the summary calls the task recorded.
    """
    _LoggingTask.calls = []
    records = pl.DataFrame(
        {DatasetTableSchema.IMAGE_FRAMES.name: [[]]},
        schema={DatasetTableSchema.IMAGE_FRAMES.name: DatasetTableSchema.IMAGE_FRAMES.dtype},
    )

    with patch.object(dataset_module.rank_zero_only, "rank", rank):
        T4Dataset(
            lidar_intensity_scale=255.0,
            database_root_path=_ROOT,
            max_num_3d_gt_bboxes=0,
            dataset_records_dataframe=records,
            transforms=None,
            dataset_tasks=MappingProxyType({"detection3d": _LoggingTask}),
            det3d_supervised=True,
            seg3d_supervised=True,
        )

    assert _LoggingTask.calls == expected_calls
