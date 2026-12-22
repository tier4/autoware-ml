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

"""Cameras served late by a fixed time, for sensitivity tests.

A camera-LiDAR model is tested for a time offset between its sensors by evaluating the same
weights with the images of every delayed camera taken a known time before its frame at the
sample time. The earlier images come from the dataset: a ``T4Dataset`` with
``camera_history_frames`` serves the earlier frames of every camera in
``image_history_samples``, so the transform only picks one.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
import math
from typing import cast

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.dataclasses.geometry.images import ImageSample
from autoware_ml.transforms.base import BaseTransform

_US_PER_S = 1_000_000
_US_PER_MS = 1000.0


class SensorTimeOffset(BaseTransform):
    """Serve the images of the cameras late by a fixed time.

    Every delayed camera gets the frame, among its frame at the sample time and its earlier
    frames, whose capture time is nearest to the capture time of its frame at the sample time
    minus the delay, the newer one at a tie. A delay that is not a multiple of the camera's frame
    period is therefore served by the nearest frame: at 12 Hz, 100 ms is served by the frame
    83 ms back. A delay of less than half a frame period serves the frame at the sample time.
    The frame period is the shortest time between two of the camera's frames, so a frame
    missing from the history, or a delay past its oldest frame, that leaves the nearest frame
    more than half a period off the delay is refused.

    What changes depends on whether the stack knows the delay:

    - ``stack_knows_delay=False``: only the image is the earlier one. Its timestamp and its
      calibration stay those of the frame at the sample time, as for a camera whose images
      arrive late while the stack takes them as current: the model sees the motion of the ego
      and of every object in the delay.
    - ``stack_knows_delay=True``: the whole earlier frame is served, its timestamp and its
      calibration against the LiDAR frame with the ego pose at its capture time, as for a stack
      that stamps the images correctly and compensates the motion of the ego: the model sees
      only the motion of the objects.

    The transform runs on the image records, before ``LoadImagesFromFile`` reads the images, so
    every later transform and the depth maps follow the earlier frame. It draws nothing, so a
    sweep over delays changes only the delay.

    Required keys:
        - image_samples, when a delay is set.
        - image_history_samples, when a delay is set: served by a ``T4Dataset`` with
          ``camera_history_frames``, checked by the transform to name that setting.

    Generated keys:
        - image_samples: the delayed cameras replaced by their earlier frame.
    """

    def __init__(
        self,
        *,
        camera_delay_ms: float = 0.0,
        cameras: Sequence[str] | None = None,
        stack_knows_delay: bool = False,
    ) -> None:
        """Initialize the SensorTimeOffset transform.

        Args:
            camera_delay_ms: How late the images are served, in milliseconds.
            cameras: Channel names of the delayed cameras, None for every camera. A sample that
                serves one camera at a time is delayed only when its camera is listed; a sample
                that serves several must serve every listed camera.
            stack_knows_delay: Whether the stack knows the capture time of the images, so the
                earlier frame keeps its own timestamp and calibration.

        Raises:
            ValueError: If the delay is negative or not finite, or the camera names are a string,
                empty or repeated.
        """
        # No probability: a draw from it would come from the global random state, so which
        # frames are late would change between the runs of a sweep.
        super().__init__(probability=None)
        if not (math.isfinite(camera_delay_ms) and camera_delay_ms >= 0.0):
            raise ValueError(
                f"camera_delay_ms must be finite and not negative, got {camera_delay_ms}."
            )
        if isinstance(cameras, str):
            raise ValueError(f"cameras must be a list of camera names, got {cameras!r}.")
        if cameras is not None and (len(cameras) == 0 or len(set(cameras)) != len(cameras)):
            raise ValueError(f"cameras must name distinct cameras, got {list(cameras)}.")
        self.camera_delay_ms = float(camera_delay_ms)
        self.cameras = None if cameras is None else frozenset(cameras)
        self.stack_knows_delay = stack_knows_delay
        self._required_keys = ["image_samples"] if self.camera_delay_ms > 0.0 else []

    def transform(self, model_gt_sample: ModelGTSample) -> ModelGTSample:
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
        if self.camera_delay_ms == 0.0:
            return model_gt_sample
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
        if not earlier_samples:
            raise ValueError(f"{image_sample.camera_name} has no earlier frame to serve.")
        candidates = [image_sample, *earlier_samples]
        # Whole microseconds, so a delay halfway between two frames keeps the newer one whatever
        # the rounding of the timestamps
        delays_us = [
            round((image_sample.timestamp - candidate.timestamp) * _US_PER_S)
            for candidate in candidates
        ]
        delay_us = self.camera_delay_ms * _US_PER_MS
        nearest = min(range(len(candidates)), key=lambda index: abs(delays_us[index] - delay_us))
        half_period_us = min(older - newer for newer, older in pairwise(delays_us)) / 2.0
        if abs(delays_us[nearest] - delay_us) > half_period_us:
            raise ValueError(
                f"{image_sample.camera_name} is asked {self.camera_delay_ms:g} ms late, but its "
                f"nearest frame is {delays_us[nearest] / _US_PER_MS:.1f} ms back, more than half "
                f"its frame period of {2.0 * half_period_us / _US_PER_MS:.1f} ms off: its "
                f"{len(earlier_samples)} earlier frames reach "
                f"{delays_us[-1] / _US_PER_MS:.1f} ms back. Serve more with "
                "camera_history_frames, or check the history for a missing frame."
            )
        chosen = candidates[nearest]
        if self.stack_knows_delay:
            return chosen
        return image_sample._replace(image_path=chosen.image_path)
