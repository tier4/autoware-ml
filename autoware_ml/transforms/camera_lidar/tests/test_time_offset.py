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

"""Tests for the cameras served late by SensorTimeOffset."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torchvision.io import write_png

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.batch.segmentation3d import Segmentation3DGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample, LidarSourceView
from autoware_ml.transforms.camera.loading import LoadImagesFromFile
from autoware_ml.transforms.camera_lidar.time_offset import SensorTimeOffset
from autoware_ml.transforms.point_cloud.loading import (
    LoadMultiSweepPointsFromFile,
    LoadPointsFromFile,
    SweepWindow,
)

_SAMPLE_TIME_S = 100.0


def image_sample(
    camera: str, step: int, period_ms: float = 100.0, root: str = "/data"
) -> ImageSample:
    """
    Image record of one camera frame.

    Args:
      camera: Channel name.
      step: Number of frames before the sample time, 0 for the frame at the sample time.
      period_ms: Frame period of the camera.
      root: Directory of the image files.

    Returns:
      ImageSample: The frame ``step`` periods before the sample time, with a calibration that
        tells the frames apart: a shift of ``step`` metres along x.
    """
    lidar2cam = torch.eye(4)
    lidar2cam[0, 3] = float(step)
    return ImageSample(
        image_path=f"{root}/{camera}_{step}.png",
        camera_name=camera,
        timestamp=_SAMPLE_TIME_S - step * period_ms / 1000.0,
        camera_intrinsic=torch.eye(3),
        lidar2cam=lidar2cam,
        lidar2image=lidar2cam.clone(),
        distortion_model="",
        distortion_coefficients=torch.zeros(0),
    )


def sample(
    cameras: tuple[str, ...] = ("CAM_FRONT", "CAM_BACK"),
    num_earlier: int = 3,
    period_ms: float = 100.0,
    root: str = "/data",
    with_history: bool = True,
) -> ModelGTSample:
    """
    Sample holding the image records of the cameras and their earlier frames.

    Args:
      cameras: Channel names, in the order of the image records.
      num_earlier: Number of earlier frames of every camera.
      period_ms: Frame period of the cameras.
      root: Directory of the image files.
      with_history: Whether the sample carries the earlier frames.

    Returns:
      ModelGTSample: The sample before the images are loaded.
    """
    return ModelGTSample(
        lidar_point_cloud_samples=None,
        image_samples=[image_sample(camera, 0, period_ms, root) for camera in cameras],
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
        image_history_samples=(
            {
                camera: [
                    image_sample(camera, step, period_ms, root)
                    for step in range(1, num_earlier + 1)
                ]
                for camera in cameras
            }
            if with_history
            else None
        ),
    )


def with_earlier_steps(model_gt_sample: ModelGTSample, steps: list[int]) -> ModelGTSample:
    """
    Sample whose cameras keep only some of their earlier frames, as when frames were dropped.

    Args:
      model_gt_sample: Sample of 10 Hz cameras.
      steps: Steps back of the earlier frames every camera keeps, nearest first.

    Returns:
      ModelGTSample: The sample with those earlier frames only.
    """
    cameras = [record.camera_name for record in model_gt_sample.image_samples]
    return model_gt_sample._replace(
        image_history_samples={
            camera: [image_sample(camera, step) for step in steps] for camera in cameras
        }
    )


def served(model_gt_sample: ModelGTSample) -> list[str]:
    """
    File names of the served image records.

    Args:
      model_gt_sample: Sample after the transform.

    Returns:
      list[str]: The file name of every image record, in the order of the records.
    """
    return [Path(record.image_path).name for record in model_gt_sample.image_samples]


class TestSensorTimeOffset(unittest.TestCase):
    def test_that_the_defaults_change_nothing(self) -> None:
        """
        Test that the transform with its defaults leaves the sample as it is.

        Input: a sample with earlier frames, and one without.
        Expected: the same sample object back, and its records equal to a copy taken before.
        """
        for with_history in (True, False):
            model_gt_sample = sample(with_history=with_history)
            before = copy.deepcopy(model_gt_sample.image_samples)

            result = SensorTimeOffset()(model_gt_sample)

            with self.subTest(with_history=with_history):
                self.assertIs(result, model_gt_sample)
                self.assertEqual(served(result), [Path(r.image_path).name for r in before])

    def test_that_a_delay_picks_the_frame_that_many_periods_back(self) -> None:
        """
        Test that a delay that is a multiple of the frame period picks that frame.

        Input: 10 Hz cameras with 3 earlier frames, delays of 100, 200 and 300 ms.
        Expected: the frames 1, 2 and 3 steps back for both cameras.
        Check: the served file names.
        """
        for delay_ms, step in ((100.0, 1), (200.0, 2), (300.0, 3)):
            with self.subTest(delay_ms=delay_ms):
                result = SensorTimeOffset(camera_delay_ms=delay_ms)(sample())
                self.assertEqual(served(result), [f"CAM_FRONT_{step}.png", f"CAM_BACK_{step}.png"])

    def test_that_a_delay_between_frames_picks_the_nearest_frame(self) -> None:
        """
        Test that a delay that is no multiple of the frame period picks the nearest frame.

        Input: 12 Hz cameras (83.3 ms period), delays of 100, 200 and 30 ms.
        Expected: 100 ms serves the frame 83 ms back, 200 ms the one 167 ms back, and 30 ms,
          less than half a period, the frame at the sample time.
        Check: the served file names of CAM_FRONT.
        """
        period_ms = 1000.0 / 12.0
        for delay_ms, step in ((100.0, 1), (200.0, 2), (30.0, 0)):
            with self.subTest(delay_ms=delay_ms):
                result = SensorTimeOffset(camera_delay_ms=delay_ms)(sample(period_ms=period_ms))
                self.assertEqual(served(result)[0], f"CAM_FRONT_{step}.png")

    def test_that_a_delay_halfway_between_frames_serves_the_newer_one(self) -> None:
        """
        Test that a delay halfway between two frames serves the newer frame.

        Input: 10 Hz cameras with 3 earlier frames, delays of 50, 150 and 250 ms, each halfway
          between two frames.
        Expected: the frames 0, 1 and 2 steps back, whatever the rounding of the timestamps.
        Check: the served file names of CAM_FRONT.
        """
        for delay_ms, step in ((50.0, 0), (150.0, 1), (250.0, 2)):
            with self.subTest(delay_ms=delay_ms):
                result = SensorTimeOffset(camera_delay_ms=delay_ms)(sample())
                self.assertEqual(served(result)[0], f"CAM_FRONT_{step}.png")

    def test_that_an_unknown_delay_keeps_the_timestamp_and_calibration(self) -> None:
        """
        Test that a stack that does not know the delay takes the earlier image as current.

        Input: a 200 ms delay with stack_knows_delay false.
        Expected: the image of the frame 2 steps back, with the timestamp and calibration of
          the frame at the sample time.
        Check: the record of CAM_FRONT against the frame at the sample time.
        """
        model_gt_sample = sample()
        on_time = model_gt_sample.image_samples[0]

        record = SensorTimeOffset(camera_delay_ms=200.0)(model_gt_sample).image_samples[0]

        self.assertEqual(Path(record.image_path).name, "CAM_FRONT_2.png")
        self.assertEqual(record.timestamp, on_time.timestamp)
        torch.testing.assert_close(record.lidar2cam, on_time.lidar2cam)
        torch.testing.assert_close(record.lidar2image, on_time.lidar2image)

    def test_that_a_known_delay_serves_the_whole_earlier_frame(self) -> None:
        """
        Test that a stack that knows the delay gets the timestamp and calibration of the frame.

        Input: a 200 ms delay with stack_knows_delay true.
        Expected: the record of the frame 2 steps back: its image, timestamp 0.2 s earlier and
          its own calibration.
        Check: the record of CAM_FRONT against the earlier frame.
        """
        model_gt_sample = sample()
        earlier = model_gt_sample.image_history_samples["CAM_FRONT"][1]

        record = SensorTimeOffset(camera_delay_ms=200.0, stack_knows_delay=True)(
            model_gt_sample
        ).image_samples[0]

        self.assertIs(record, earlier)
        self.assertAlmostEqual(record.timestamp, _SAMPLE_TIME_S - 0.2)

    def test_that_only_the_listed_cameras_are_late(self) -> None:
        """
        Test that the listed cameras are delayed and the others keep their frame.

        Input: three cameras, CAM_BACK listed, a 100 ms delay.
        Expected: CAM_BACK serves the frame 1 step back, the other two their frame at the
          sample time, in the order of the records.
        Check: the served file names.
        """
        model_gt_sample = sample(cameras=("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT"))

        result = SensorTimeOffset(camera_delay_ms=100.0, cameras=["CAM_BACK"])(model_gt_sample)

        self.assertEqual(
            served(result), ["CAM_FRONT_0.png", "CAM_BACK_1.png", "CAM_FRONT_LEFT_0.png"]
        )

    def test_that_each_camera_takes_its_own_earlier_frames_in_any_order(self) -> None:
        """
        Test that the earlier frames follow the camera name, not the position of the record.

        Input: the image records in reversed order, as a dataset with camera_names or
          camera_sources orders them, a 100 ms delay.
        Expected: each camera serves its own frame 1 step back.
        Check: the served file names.
        """
        model_gt_sample = sample()
        model_gt_sample = model_gt_sample._replace(
            image_samples=list(reversed(model_gt_sample.image_samples))
        )

        result = SensorTimeOffset(camera_delay_ms=100.0)(model_gt_sample)

        self.assertEqual(served(result), ["CAM_BACK_1.png", "CAM_FRONT_1.png"])

    def test_that_the_input_records_are_left_unchanged(self) -> None:
        """
        Test that the transform builds new records instead of changing the given ones.

        Input: a 200 ms delay on a sample.
        Expected: the records of the input sample equal a copy taken before the call.
        """
        model_gt_sample = sample()
        before = copy.deepcopy(model_gt_sample.image_samples)

        SensorTimeOffset(camera_delay_ms=200.0)(model_gt_sample)

        self.assertEqual(
            [r.image_path for r in model_gt_sample.image_samples], [r.image_path for r in before]
        )

    def test_that_the_loader_reads_the_earlier_image(self) -> None:
        """
        Test that the images loaded after the transform are those of the earlier frames.

        Input: image files whose pixels hold their step back (0 to 3), a 300 ms delay, then
          LoadImagesFromFile.
        Expected: every loaded image holds 3, the timestamps stay those of the sample time.
        Check: the pixel values and timestamps of the loaded images.
        """
        with tempfile.TemporaryDirectory() as root:
            for camera in ("CAM_FRONT", "CAM_BACK"):
                for step in range(4):
                    write_png(
                        torch.full((3, 2, 2), step, dtype=torch.uint8),
                        f"{root}/{camera}_{step}.png",
                    )

            delayed = SensorTimeOffset(camera_delay_ms=300.0)(sample(root=root))
            images = LoadImagesFromFile(normalize_to_unit=False)(delayed).camera_image_data

        torch.testing.assert_close(images.images, torch.full_like(images.images, 3.0))
        torch.testing.assert_close(
            images.timestamps, torch.full((2,), _SAMPLE_TIME_S, dtype=torch.float64)
        )

    def test_that_a_delay_past_the_earlier_frames_is_refused(self) -> None:
        """
        Test that a delay the earlier frames do not reach fails.

        Input: 3 earlier frames at 10 Hz, delays of 340 ms (nearest is the oldest frame) and
          360 ms (past it by more than half a period).
        Expected: 340 ms serves the oldest frame, 360 ms raises a ValueError naming
          camera_history_frames.
        """
        result = SensorTimeOffset(camera_delay_ms=340.0)(sample())
        self.assertEqual(served(result)[0], "CAM_FRONT_3.png")

        with self.assertRaisesRegex(ValueError, "camera_history_frames"):
            SensorTimeOffset(camera_delay_ms=360.0)(sample())

    def test_that_one_earlier_frame_reaches_half_a_period_past_it(self) -> None:
        """
        Test the refusal margin when the history holds a single earlier frame.

        Input: 1 earlier frame at 10 Hz, delays of 149 and 151 ms.
        Expected: 149 ms serves the frame 1 step back, 151 ms raises a ValueError naming
          camera_history_frames.
        """
        result = SensorTimeOffset(camera_delay_ms=149.0)(sample(num_earlier=1))
        self.assertEqual(served(result)[0], "CAM_FRONT_1.png")

        with self.assertRaisesRegex(ValueError, "camera_history_frames"):
            SensorTimeOffset(camera_delay_ms=151.0)(sample(num_earlier=1))

    def test_that_a_missing_frame_in_the_history_is_refused(self) -> None:
        """
        Test that a delay landing in the gap of a dropped frame fails instead of mixing delays.

        Input: 10 Hz cameras whose earlier frames are 2 and 3 steps back (the frame 1 step back
          dropped), and 1, 2 and 4 steps back (the frame 3 steps back dropped); delays of 100 and
          200 ms on the first, 400 and 480 ms on the second.
        Expected: 100 ms and 480 ms, whose nearest frame is 100 ms and 80 ms off, raise a
          ValueError naming the missing frame; 200 ms and 400 ms serve the frames 2 and 4 steps
          back.
        Check: the served file names of CAM_FRONT and the errors.
        """
        gap_near = with_earlier_steps(sample(), [2, 3])
        gap_far = with_earlier_steps(sample(), [1, 2, 4])

        for delay_ms, model_gt_sample, step in ((200.0, gap_near, 2), (400.0, gap_far, 4)):
            with self.subTest(delay_ms=delay_ms):
                result = SensorTimeOffset(camera_delay_ms=delay_ms)(model_gt_sample)
                self.assertEqual(served(result)[0], f"CAM_FRONT_{step}.png")
        for delay_ms, model_gt_sample in ((100.0, gap_near), (480.0, gap_far)):
            with (
                self.subTest(delay_ms=delay_ms),
                self.assertRaisesRegex(ValueError, "missing frame"),
            ):
                SensorTimeOffset(camera_delay_ms=delay_ms)(model_gt_sample)

    def test_that_a_listed_camera_the_sample_does_not_serve_is_refused(self) -> None:
        """
        Test that a wrong camera name fails instead of turning the delay off.

        Input: a 100 ms delay for CAM_TOP on a sample of CAM_FRONT and CAM_BACK, and for
          CAM_BACK on a sample of CAM_FRONT only, as a dataset serving one camera per sample
          gives.
        Expected: the first raises a ValueError naming CAM_TOP; the second serves CAM_FRONT at
          the sample time.
        """
        with self.assertRaisesRegex(ValueError, "CAM_TOP"):
            SensorTimeOffset(camera_delay_ms=100.0, cameras=["CAM_TOP"])(sample())

        result = SensorTimeOffset(camera_delay_ms=100.0, cameras=["CAM_BACK"])(
            sample(cameras=("CAM_FRONT",))
        )
        self.assertEqual(served(result), ["CAM_FRONT_0.png"])

    def test_that_a_sample_without_earlier_frames_is_refused(self) -> None:
        """
        Test that a delay on a sample without earlier frames fails and names the setting.

        Input: a 100 ms delay on a sample without history, and on one whose cameras have none.
        Expected: a ValueError each, naming camera_history_frames.
        """
        with self.assertRaisesRegex(ValueError, "camera_history_frames"):
            SensorTimeOffset(camera_delay_ms=100.0)(sample(with_history=False))
        with self.assertRaisesRegex(ValueError, "no earlier frame.*camera_history_frames"):
            SensorTimeOffset(camera_delay_ms=100.0)(sample(num_earlier=0))

    def test_that_it_refuses_to_run_after_the_images_are_loaded(self) -> None:
        """
        Test that the transform placed after LoadImagesFromFile fails instead of doing nothing.

        Input: a sample whose images are already loaded, a 100 ms delay.
        Expected: a ValueError naming LoadImagesFromFile.
        """
        with tempfile.TemporaryDirectory() as root:
            for camera in ("CAM_FRONT", "CAM_BACK"):
                write_png(torch.zeros((3, 2, 2), dtype=torch.uint8), f"{root}/{camera}_0.png")
            loaded = LoadImagesFromFile()(sample(root=root))

        with self.assertRaisesRegex(ValueError, "LoadImagesFromFile"):
            SensorTimeOffset(camera_delay_ms=100.0)(loaded)

    def test_that_invalid_settings_are_refused(self) -> None:
        """
        Test that negative or non-finite delays and camera lists that are a string, empty or
        repeated are refused.

        Input: delays of -1 ms and infinity; a single camera name as a string, an empty list
          and a repeated camera.
        Expected: a ValueError each.
        """
        for settings in (
            {"camera_delay_ms": -1.0},
            {"camera_delay_ms": float("inf")},
            {"camera_delay_ms": 100.0, "cameras": "CAM_FRONT"},
            {"camera_delay_ms": 100.0, "cameras": []},
            {"camera_delay_ms": 100.0, "cameras": ["CAM_FRONT", "CAM_FRONT"]},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SensorTimeOffset(**settings)

    def test_that_a_delay_needs_the_image_records(self) -> None:
        """
        Test that a delay is declared to need the image records, so the dataset serves them.

        Input: the transform with and without a delay.
        Expected: only the delayed one requires image_samples.
        """
        self.assertEqual(list(SensorTimeOffset()._required_keys), [])
        self.assertEqual(
            list(SensorTimeOffset(camera_delay_ms=100.0)._required_keys), ["image_samples"]
        )


# A static point of the world, in the LiDAR frame at the sample time
_WORLD_POINT = np.array([10.0, 0.0, 0.0, 1.0])


def sweep_to_sample_frame(step: int) -> np.ndarray:
    """
    Pose of the LiDAR ``step`` sweeps before the sample time (negative after it) in the LiDAR
    frame at the sample time: the ego drives 1 m per sweep along x, drifts along y and turns,
    so the transforms do not commute.
    """
    yaw = 0.05 * step
    pose = np.eye(4)
    pose[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    pose[:3, 3] = [-1.0 * step, 0.3 * step, 0.0]
    return pose


def lidar_sample(step: int, root: str = "/data") -> LiDARPointCloudSample:
    """
    Record of the LiDAR sweep ``step`` sweeps before the sample time, at 10 Hz, as the dataset
    serves it: its transform maps the LiDAR frame at the sample time to the sweep.
    """
    return LiDARPointCloudSample(
        point_cloud_path=f"{root}/LIDAR_{step}.bin",
        timestamp=_SAMPLE_TIME_S - 0.1 * step,
        num_features=4,
        intensity_scale=1.0,
        sensor_to_ego_pose_matrix=torch.eye(4),
        lidar_to_ego_pose_to_global_matrix=torch.eye(4),
        lidar_sensor_to_lidar_sweep_matrix=torch.tensor(
            np.linalg.inv(sweep_to_sample_frame(step)), dtype=torch.float32
        ),
    )


# The stored window: the frame at the sample time, 3 past sweeps and 1 future sweep
_STEPS = (0, 1, 2, 3, -1)


def lidar_gt_sample(root: str = "/data") -> ModelGTSample:
    """Sample holding the stored LiDAR window, before the points are loaded."""
    return ModelGTSample(
        lidar_point_cloud_samples=[lidar_sample(step, root) for step in _STEPS],
        image_samples=None,
        point_cloud_data=None,
        camera_image_data=None,
        detection3d_gt_bboxes_3d=None,
        segmentation3d_gt_sample=None,
    )


def write_sweeps(root: str) -> None:
    """
    Write every sweep of the window: the static world point in the sweep's own frame, and a
    point 0.5 m ahead of its sensor.
    """
    for step in _STEPS:
        world_point = np.linalg.inv(sweep_to_sample_frame(step)) @ _WORLD_POINT
        points = np.array([[*world_point[:3], 1.0], [0.5, 0.0, 0.0, 1.0]], dtype=np.float32)
        points.tofile(f"{root}/LIDAR_{step}.bin")


class TestSensorTimeOffsetLidar(unittest.TestCase):
    def test_that_an_unknown_lidar_delay_takes_the_earlier_sweep_as_current(self) -> None:
        """
        Test that the window is re-anchored on the earlier sweep in its own frame.

        Input: a 200 ms LiDAR delay with stack_knows_delay false on a window of the frame at
          the sample time, 3 past sweeps and 1 future sweep at 10 Hz.
        Expected: the sweep 2 back first, then the others in their stored order; every
          timestamp moved by 0.2 s, so the anchor is stamped at the sample time;
          every transform maps the anchor to its sweep, M_j @ inv(M_2), the anchor's the exact
          identity.
        Check: the paths, timestamps and transforms of the window.
        """
        samples = lidar_gt_sample().lidar_point_cloud_samples
        anchor_to_frame = np.linalg.inv(samples[2].lidar_sensor_to_lidar_sweep_matrix.double())

        window = SensorTimeOffset(lidar_delay_ms=200.0)(lidar_gt_sample()).lidar_point_cloud_samples

        self.assertEqual(
            [Path(sample.point_cloud_path).name for sample in window],
            ["LIDAR_2.bin", "LIDAR_0.bin", "LIDAR_1.bin", "LIDAR_3.bin", "LIDAR_-1.bin"],
        )
        np.testing.assert_allclose(
            [sample.timestamp for sample in window],
            [
                _SAMPLE_TIME_S,
                _SAMPLE_TIME_S + 0.2,
                _SAMPLE_TIME_S + 0.1,
                _SAMPLE_TIME_S - 0.1,
                _SAMPLE_TIME_S + 0.3,
            ],
        )
        self.assertTrue(torch.equal(window[0].lidar_sensor_to_lidar_sweep_matrix, torch.eye(4)))
        by_path = {Path(sample.point_cloud_path).name: sample for sample in samples}
        for sample in window[1:]:
            stored = by_path[Path(sample.point_cloud_path).name]
            np.testing.assert_allclose(
                sample.lidar_sensor_to_lidar_sweep_matrix.numpy(),
                stored.lidar_sensor_to_lidar_sweep_matrix.double().numpy() @ anchor_to_frame,
                atol=1e-5,
            )

    def test_that_a_known_lidar_delay_keeps_timestamps_and_transforms(self) -> None:
        """
        Test that a compensated delay puts the earlier sweep first and keeps every record.

        Input: a 200 ms LiDAR delay with stack_knows_delay true.
        Expected: the sweep 2 back first, then the others in their stored order, each record as
          stored.
        Check: the records of the window against the stored ones.
        """
        samples = lidar_gt_sample().lidar_point_cloud_samples

        window = SensorTimeOffset(lidar_delay_ms=200.0, stack_knows_delay=True)(
            lidar_gt_sample()
        ).lidar_point_cloud_samples

        self.assertEqual(
            [Path(sample.point_cloud_path).name for sample in window],
            ["LIDAR_2.bin", "LIDAR_0.bin", "LIDAR_1.bin", "LIDAR_3.bin", "LIDAR_-1.bin"],
        )
        for sample, step in zip(window, (2, 0, 1, 3, -1)):
            stored = samples[_STEPS.index(step)]
            self.assertEqual(sample.timestamp, stored.timestamp)
            self.assertTrue(
                torch.equal(
                    sample.lidar_sensor_to_lidar_sweep_matrix,
                    stored.lidar_sensor_to_lidar_sweep_matrix,
                )
            )

    def test_that_the_loaded_points_follow_the_delay(self) -> None:
        """
        Test that the loaders put the earlier sweep where each kind of stack sees it.

        Input: sweep files holding one static world point each in their own frame and a point
          0.5 m ahead of their sensor; a 200 ms LiDAR delay, then LoadPointsFromFile dropping
          points within 1 m and LoadMultiSweepPointsFromFile appending the sweep 100 ms older.
        Expected: unknown delay: both static points where the sweep 2 back saw the world point,
          M_2 W, and the time lag of the appended sweep 0.1 s; known delay: both at W. The near
          points are dropped in their own sensor frame.
        Check: the loaded coordinates and time lags.
        """
        loader = LoadPointsFromFile(bev_remove_radius=1.0)
        sweeps = LoadMultiSweepPointsFromFile(
            past=SweepWindow(num=1, time_lag_range=(0.05, 0.15), selection="nearest"),
            bev_remove_radius=1.0,
        )
        seen_by_sweep_2 = (np.linalg.inv(sweep_to_sample_frame(2)) @ _WORLD_POINT)[:3]
        with tempfile.TemporaryDirectory() as root:
            write_sweeps(root)
            for stack_knows_delay, expected in ((False, seen_by_sweep_2), (True, _WORLD_POINT[:3])):
                delayed = SensorTimeOffset(
                    lidar_delay_ms=200.0, stack_knows_delay=stack_knows_delay
                )(lidar_gt_sample(root))
                points = sweeps(loader(delayed)).point_cloud_data

                with self.subTest(stack_knows_delay=stack_knows_delay):
                    np.testing.assert_allclose(
                        points.coords.numpy(), np.stack([expected, expected]), atol=1e-4
                    )
                    np.testing.assert_allclose(points.points[:, -1].numpy(), [0.0, 0.1], atol=1e-6)

    def test_that_a_delay_on_the_oldest_sweep_leaves_no_older_sweep(self) -> None:
        """
        Test that a delay served by the oldest stored sweep re-anchors on it.

        Input: a 300 ms LiDAR delay on 3 past sweeps at 10 Hz, both stack settings.
        Expected: the sweep 3 back first; every other stored sweep is newer, so the sweep loader
          finds no past sweep and the frame at the sample time is 300 ms in the future.
        Check: the anchor and the time lags of the other sweeps.
        """
        for stack_knows_delay in (False, True):
            window = SensorTimeOffset(lidar_delay_ms=300.0, stack_knows_delay=stack_knows_delay)(
                lidar_gt_sample()
            ).lidar_point_cloud_samples

            with self.subTest(stack_knows_delay=stack_knows_delay):
                self.assertEqual(Path(window[0].point_cloud_path).name, "LIDAR_3.bin")
                lags = [window[0].timestamp - sample.timestamp for sample in window[1:]]
                self.assertTrue(all(lag < 0.0 for lag in lags))
                self.assertAlmostEqual(min(lags), -0.4)

    def test_that_camera_and_lidar_delays_apply_together(self) -> None:
        """
        Test that a camera delay and a LiDAR delay set together both take effect.

        Input: a sample with 2 cameras, their earlier frames and the stored LiDAR window; a
          100 ms camera delay and a 200 ms LiDAR delay.
        Expected: both cameras serve the frame 1 step back, the window starts with the sweep 2
          back.
        Check: the served image names and the first sweep of the window.
        """
        model_gt_sample = sample()._replace(
            lidar_point_cloud_samples=lidar_gt_sample().lidar_point_cloud_samples
        )

        result = SensorTimeOffset(camera_delay_ms=100.0, lidar_delay_ms=200.0)(model_gt_sample)

        self.assertEqual(served(result), ["CAM_FRONT_1.png", "CAM_BACK_1.png"])
        self.assertEqual(
            Path(result.lidar_point_cloud_samples[0].point_cloud_path).name, "LIDAR_2.bin"
        )

    def test_that_a_stored_sweep_at_the_time_of_the_served_one_is_refused(self) -> None:
        """
        Test that two stored sweeps at the timestamp of the served sweep fail.

        Input: the stored window with a copy of the sweep 2 back, a 200 ms LiDAR delay.
        Expected: a ValueError naming the timestamp, as the sweep loader raises for the frame at
          the sample time.
        """
        model_gt_sample = lidar_gt_sample()
        samples = list(model_gt_sample.lidar_point_cloud_samples)
        duplicate = samples[2]._replace(point_cloud_path="/data/LIDAR_2_copy.bin")
        model_gt_sample = model_gt_sample._replace(lidar_point_cloud_samples=[*samples, duplicate])

        with self.assertRaisesRegex(ValueError, "two sweeps"):
            SensorTimeOffset(lidar_delay_ms=200.0)(model_gt_sample)

    def test_that_a_short_lidar_delay_keeps_the_frame_at_the_sample_time(self) -> None:
        """
        Test that a delay below half a sweep period leaves the window as it is.

        Input: a 40 ms LiDAR delay at 10 Hz.
        Expected: the same sample object back.
        """
        model_gt_sample = lidar_gt_sample()

        self.assertIs(SensorTimeOffset(lidar_delay_ms=40.0)(model_gt_sample), model_gt_sample)

    def test_that_impossible_lidar_delays_are_refused(self) -> None:
        """
        Test that a LiDAR delay the window or the sample cannot serve fails.

        Input: a 360 ms delay on 3 past sweeps; a 100 ms delay on a window without past sweeps;
          a delay on a sample whose points are loaded, on a sample with point labels and on a
          sample serving a single lidar source.
        Expected: a ValueError each, the first two naming lidar_history_frames.
        """
        with self.assertRaisesRegex(ValueError, "300.0 ms back.*lidar_history_frames"):
            SensorTimeOffset(lidar_delay_ms=360.0)(lidar_gt_sample())
        current_only = lidar_gt_sample()._replace(
            lidar_point_cloud_samples=[lidar_sample(0), lidar_sample(-1)]
        )
        with self.assertRaisesRegex(ValueError, "no earlier frame.*lidar_history_frames"):
            SensorTimeOffset(lidar_delay_ms=100.0)(current_only)
        with tempfile.TemporaryDirectory() as root:
            write_sweeps(root)
            loaded = LoadPointsFromFile()(lidar_gt_sample(root))
        with self.assertRaisesRegex(ValueError, "LoadPointsFromFile"):
            SensorTimeOffset(lidar_delay_ms=100.0)(loaded)
        labelled = lidar_gt_sample()._replace(
            segmentation3d_gt_sample=Segmentation3DGTSample(
                gt_semantic_mask=torch.zeros(2, dtype=torch.int64), ignore_index=-1
            )
        )
        with self.assertRaisesRegex(ValueError, "point labels"):
            SensorTimeOffset(lidar_delay_ms=100.0)(labelled)
        single_source = lidar_gt_sample()
        single_source = single_source._replace(
            lidar_point_cloud_samples=[
                single_source.lidar_point_cloud_samples[0]._replace(
                    source_view=LidarSourceView(
                        point_index_begin=0,
                        num_points=1,
                        sensor_to_frame_matrix=torch.eye(4),
                    )
                ),
                *single_source.lidar_point_cloud_samples[1:],
            ]
        )
        with self.assertRaisesRegex(ValueError, "single lidar source"):
            SensorTimeOffset(lidar_delay_ms=100.0)(single_source)

    def test_that_a_lidar_delay_needs_the_lidar_records(self) -> None:
        """
        Test that a LiDAR delay declares the LiDAR records as required and refuses bad values.

        Input: a 100 ms LiDAR delay; delays of -1 ms and NaN.
        Expected: lidar_point_cloud_samples required; a ValueError for each bad value.
        """
        self.assertEqual(
            list(SensorTimeOffset(lidar_delay_ms=100.0)._required_keys),
            ["lidar_point_cloud_samples"],
        )
        for value in (-1.0, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SensorTimeOffset(lidar_delay_ms=value)


if __name__ == "__main__":
    unittest.main()
