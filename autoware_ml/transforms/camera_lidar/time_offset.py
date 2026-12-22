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

"""Cameras or LiDAR served late by a fixed time, for sensitivity tests.

A camera-LiDAR model is tested for a time offset between its sensors by evaluating the same
weights with the frames of the delayed sensors, the images of the cameras or the LiDAR sweep,
taken a known time before their frames at the sample time. The earlier frames come from the
dataset: a ``T4Dataset`` with
``camera_history_frames`` serves the earlier frames of every camera in
``image_history_samples``, and every record stores the past LiDAR sweeps, so the transform only
picks one.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
import math
from typing import cast

import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.dataclasses.geometry.point_clouds import LiDARPointCloudSample
from autoware_ml.transforms.base import BaseTransform

_US_PER_S = 1_000_000
_US_PER_MS = 1000.0


def _nearest_frame(timestamps: Sequence[float], delay_ms: float, sensor: str, hint: str) -> int:
    """
    Position of the frame whose delay is nearest to the asked one, the newer one at a tie.

    The delays are counted in whole microseconds behind the first frame, so a delay halfway
    between two frames keeps the newer one whatever the rounding of the timestamps. The frame
    period is the shortest time between two of the frames.

    Args:
        timestamps: Capture time of every candidate frame in seconds, from the frame at the
            sample time to the oldest one.
        delay_ms: The asked delay.
        sensor: Name of the sensor, for the error message.
        hint: How to get older frames, for the error message.

    Returns:
        int: Position of the nearest frame in ``timestamps``.

    Raises:
        ValueError: If there is no earlier frame, or the nearest frame is off the asked delay
            by more than half the frame period: the delay reaches past the oldest frame, or a
            frame is missing between them.
    """
    if len(timestamps) < 2:
        raise ValueError(f"{sensor} has no earlier frame to serve.")
    delays_us = [round((timestamps[0] - timestamp) * _US_PER_S) for timestamp in timestamps]
    delay_us = delay_ms * _US_PER_MS
    nearest = min(range(len(delays_us)), key=lambda index: abs(delays_us[index] - delay_us))
    half_period_us = min(older - newer for newer, older in pairwise(delays_us)) / 2.0
    if abs(delays_us[nearest] - delay_us) > half_period_us:
        raise ValueError(
            f"{sensor} is asked {delay_ms:g} ms late, but its nearest frame is "
            f"{delays_us[nearest] / _US_PER_MS:.1f} ms back, more than half its frame period of "
            f"{2.0 * half_period_us / _US_PER_MS:.1f} ms off: its {len(delays_us) - 1} earlier "
            f"frames reach {delays_us[-1] / _US_PER_MS:.1f} ms back. {hint}, or check the "
            "history for a missing frame."
        )
    return nearest


class SensorTimeOffset(BaseTransform):
    """Serve the images of the cameras, or the LiDAR sweep, late by a fixed time.

    Every delayed sensor gets the frame, among its frame at the sample time and its earlier
    frames, whose capture time is nearest to the capture time of its frame at the sample time
    minus the delay, the newer one at a tie. A delay that is not a multiple of the sensor's
    frame period is therefore served by the nearest frame: at 12 Hz, 100 ms is served by the
    frame 83 ms back. A delay of less than half a frame period serves the frame at the sample
    time. The frame period is the shortest time between two of the sensor's frames, so a frame
    missing from the history, or a delay past its oldest frame, that leaves the nearest frame
    more than half a period off the delay is refused. The boxes stay those of the sample time.

    Cameras: the frame of a delayed camera is replaced by its earlier frame. What changes
    depends on whether the stack knows the delay:

    - ``stack_knows_delay=False``: only the image is the earlier one. Its timestamp and its
      calibration stay those of the frame at the sample time, as for a camera whose images
      arrive late while the stack takes them as current: the model sees the motion of the ego
      and of every object in the delay.
    - ``stack_knows_delay=True``: the whole earlier frame is served, its timestamp and its
      calibration against the LiDAR frame with the ego pose at its capture time, as for a stack
      that stamps the images correctly and compensates the motion of the ego: the model sees
      only the motion of the objects.

    LiDAR: the stored window of sweeps is re-anchored on the earlier sweep, which becomes the
    current frame; the sweeps older than it stay the past sweeps and the newer ones, the frame
    at the sample time among them, become future sweeps. The cameras keep their calibration
    against the LiDAR frame at the sample time. Point labels belong to the points of the sweep
    at the sample time, and the stored sweeps merge every lidar source, so a LiDAR delay refuses
    a sample that carries point labels or serves a single lidar source. A ``T4Dataset`` with
    ``lidar_history_frames`` leaves out the records near a scene start that store too few
    earlier sweeps.

    - ``stack_knows_delay=False``: the earlier sweep stays in its own sensor frame and every
      timestamp moves by the delay, so the stack takes the sweep as current: the points are off
      the boxes and the cameras by the motion of the ego and of every object in the delay. The
      time lags between the sweeps stay true.
    - ``stack_knows_delay=True``: the earlier sweep is moved to the LiDAR frame at the sample
      time with its stored transform and keeps its timestamp, as for a stack that compensates
      the motion of the ego: only the motion of the objects remains.

    The transform runs on the records, before ``LoadImagesFromFile`` and ``LoadPointsFromFile``
    read the files, so every later transform follows the earlier frames. It draws nothing, so a
    sweep over delays changes only the delay.

    Required keys:
        - image_samples, when a camera delay is set.
        - image_history_samples, when a camera delay is set: served by a ``T4Dataset`` with
          ``camera_history_frames``, checked by the transform to name that setting.
        - lidar_point_cloud_samples, when a LiDAR delay is set.

    Generated keys:
        - image_samples: the delayed cameras replaced by their earlier frame.
        - lidar_point_cloud_samples: the window of sweeps re-anchored on the earlier sweep.
    """

    def __init__(
        self,
        *,
        camera_delay_ms: float = 0.0,
        cameras: Sequence[str] | None = None,
        lidar_delay_ms: float = 0.0,
        stack_knows_delay: bool = False,
    ) -> None:
        """Initialize the SensorTimeOffset transform.

        Args:
            camera_delay_ms: How late the images are served, in milliseconds.
            cameras: Channel names of the delayed cameras, None for every camera. A sample that
                serves one camera at a time is delayed only when its camera is listed; a sample
                that serves several must serve every listed camera.
            lidar_delay_ms: How late the LiDAR sweep is served, in milliseconds.
            stack_knows_delay: Whether the stack knows the capture time of the delayed frames,
                so they keep their own timestamp and calibration.

        Raises:
            ValueError: If a delay is negative or not finite, or the camera names are a string,
                empty or repeated.
        """
        # No probability: a draw from it would come from the global random state, so which
        # frames are late would change between the runs of a sweep.
        super().__init__(probability=None)
        for name, value in (
            ("camera_delay_ms", camera_delay_ms),
            ("lidar_delay_ms", lidar_delay_ms),
        ):
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative, got {value}.")
        if isinstance(cameras, str):
            raise ValueError(f"cameras must be a list of camera names, got {cameras!r}.")
        if cameras is not None and (len(cameras) == 0 or len(set(cameras)) != len(cameras)):
            raise ValueError(f"cameras must name distinct cameras, got {list(cameras)}.")
        self.camera_delay_ms = float(camera_delay_ms)
        self.cameras = None if cameras is None else frozenset(cameras)
        self.lidar_delay_ms = float(lidar_delay_ms)
        self.stack_knows_delay = stack_knows_delay
        required_keys = []
        if self.camera_delay_ms > 0.0:
            required_keys.append("image_samples")
        if self.lidar_delay_ms > 0.0:
            required_keys.append("lidar_point_cloud_samples")
        self._required_keys = required_keys

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Serve every delayed sensor its earlier frame.

        Args:
            model_gt_sample: ModelGTSample instance holding the records of the sensors and the
                earlier frames of its cameras.

        Returns:
            Updated ModelGTSample instance with the delayed records.
        """
        if self.camera_delay_ms > 0.0:
            model_gt_sample = self._delay_cameras(model_gt_sample)
        if self.lidar_delay_ms > 0.0:
            model_gt_sample = self._delay_lidar(model_gt_sample)
        return model_gt_sample

    def _delay_cameras(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Replace the frame of every delayed camera by its earlier frame.

        Args:
            model_gt_sample: ModelGTSample instance holding the image records and the earlier
                frames of its cameras.

        Returns:
            Updated ModelGTSample instance with the delayed image records.

        Raises:
            ValueError: If the images are already loaded, the sample carries no earlier frames,
                a sample of several cameras misses a listed camera, or no frame of a camera
                lies within half a frame period of the delay.
        """
        if model_gt_sample.camera_image_data is not None:
            raise ValueError(
                f"{self.__class__.__name__} picks the image records, so it runs before "
                "LoadImagesFromFile reads them."
            )
        history = model_gt_sample.image_history_samples
        if history is None:
            raise ValueError(
                f"{self.__class__.__name__} serves the earlier frames of the cameras, but the "
                "sample carries none: set camera_history_frames of the T4Dataset and build its "
                "records with DatasetParams.camera_history_frames."
            )
        # This is checked in the _validate_required_keys()
        image_samples = cast(Sequence[ImageSample], model_gt_sample.image_samples)
        # A sample of one camera, served by camera source, may leave the listed cameras out
        if self.cameras is not None and len(image_samples) > 1:
            missing = self.cameras - {image_sample.camera_name for image_sample in image_samples}
            if missing:
                raise ValueError(
                    f"cameras lists {sorted(missing)}, which the sample does not serve: it "
                    f"serves {[image_sample.camera_name for image_sample in image_samples]}."
                )
        return model_gt_sample._replace(
            image_samples=[
                self._delayed(image_sample, history[image_sample.camera_name])
                if self.cameras is None or image_sample.camera_name in self.cameras
                else image_sample
                for image_sample in image_samples
            ]
        )

    def _delayed(
        self, image_sample: ImageSample, earlier_samples: Sequence[ImageSample]
    ) -> ImageSample:
        """The frame of one camera served at the delay.

        Args:
            image_sample: Frame of the camera at the sample time.
            earlier_samples: Earlier frames of the camera, nearest first.

        Returns:
            ImageSample: The frame nearest to the delay, or only its image when the stack does
              not know the delay.

        Raises:
            ValueError: If the camera has no earlier frame, or the nearest frame is off the
                delay by more than half the frame period: the delay reaches past the oldest
                earlier frame, or a frame is missing from the history.
        """
        candidates = [image_sample, *earlier_samples]
        chosen = candidates[
            _nearest_frame(
                [candidate.timestamp for candidate in candidates],
                self.camera_delay_ms,
                image_sample.camera_name,
                "Serve more with camera_history_frames",
            )
        ]
        if self.stack_knows_delay:
            return chosen
        return image_sample._replace(image_path=chosen.image_path)

    def _delay_lidar(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
        """Re-anchor the window of LiDAR sweeps on the sweep served at the delay.

        Every stored transform maps the LiDAR frame at the sample time to a sweep, ``M_j``. On
        the new anchor ``k`` the sweep that stays in its own frame gets ``M_j @ inv(M_k)``, the
        transform from the anchor to sweep ``j``; the compensated one keeps ``M_j``, so the
        anchor itself is moved to the frame at the sample time by ``LoadPointsFromFile``.

        Args:
            model_gt_sample: ModelGTSample instance holding the stored LiDAR window: the frame
                at the sample time first, then the stored sweeps.

        Returns:
            Updated ModelGTSample instance with the re-anchored window.

        Raises:
            ValueError: If the points are already loaded, the sample carries point labels or
                serves a single lidar source, the window holds no past sweep, or the delay
                reaches past its oldest sweep.
        """
        if model_gt_sample.point_cloud_data is not None:
            raise ValueError(
                f"{self.__class__.__name__} picks the LiDAR records, so it runs before "
                "LoadPointsFromFile reads them."
            )
        if model_gt_sample.segmentation3d_gt_sample is not None:
            raise ValueError(
                "The point labels of the sample belong to the sweep at the sample time, so no "
                "earlier sweep can be served in its place."
            )
        # This is checked in the _validate_required_keys()
        samples = cast(Sequence[LiDARPointCloudSample], model_gt_sample.lidar_point_cloud_samples)
        if samples[0].source_view is not None:
            raise ValueError(
                "The sample serves a single lidar source, and the stored sweeps merge every "
                "source, so no earlier sweep of it can be served."
            )
        sample_time = samples[0].timestamp
        past = sorted(
            (sample for sample in samples[1:] if sample.timestamp < sample_time),
            key=lambda sample: sample_time - sample.timestamp,
        )
        candidates = [samples[0], *past]
        anchor = candidates[
            _nearest_frame(
                [sample.timestamp for sample in candidates],
                self.lidar_delay_ms,
                "The lidar",
                "Leave out the records with fewer earlier sweeps with lidar_history_frames of "
                "the T4Dataset",
            )
        ]
        if anchor is samples[0]:
            return model_gt_sample

        older = sorted(
            (sample for sample in samples if sample.timestamp < anchor.timestamp),
            key=lambda sample: anchor.timestamp - sample.timestamp,
        )
        newer = sorted(
            (sample for sample in samples if sample.timestamp > anchor.timestamp),
            key=lambda sample: sample.timestamp - anchor.timestamp,
        )
        window = [anchor, *older, *newer]
        if not self.stack_knows_delay:
            anchor_to_frame = torch.linalg.inv(
                anchor.lidar_sensor_to_lidar_sweep_matrix.to(torch.float64)
            )
            shift_s = sample_time - anchor.timestamp
            # The anchor gets the exact identity, which LoadPointsFromFile leaves alone
            window = [
                sample._replace(
                    timestamp=sample.timestamp + shift_s,
                    lidar_sensor_to_lidar_sweep_matrix=(
                        torch.eye(4, dtype=sample.lidar_sensor_to_lidar_sweep_matrix.dtype)
                        if sample is anchor
                        else (
                            sample.lidar_sensor_to_lidar_sweep_matrix.to(torch.float64)
                            @ anchor_to_frame
                        ).to(sample.lidar_sensor_to_lidar_sweep_matrix.dtype)
                    ),
                )
                for sample in window
            ]
        return model_gt_sample._replace(lidar_point_cloud_samples=window)
