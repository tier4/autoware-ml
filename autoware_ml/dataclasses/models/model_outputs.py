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

"""
Modules to save raw outputs from multi-task models.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from autoware_ml.dataclasses.models.calibration_status.head_outputs import (
    CalibrationStatusHeadOutputs,
)
from autoware_ml.dataclasses.models.detection3d.head_outputs import Detection3DHeadOutputs
from autoware_ml.dataclasses.models.online_map.head_outputs import OnlineMapHeadOutputs
from autoware_ml.dataclasses.models.motion.head_outputs import MotionHeadOutputs
from autoware_ml.dataclasses.models.segmentation3d.head_outputs import Segmentation3DHeadOutputs


class ModelOutputs(BaseModel):
    """
    Dataclass to save raw outputs from multi-task models.

    A model fills the outputs of the tasks it predicts and leaves the others unset.

    Attributes:
        detection3d_head_outputs: Raw outputs from a 3D detection head.
        segmentation3d_head_outputs: Raw outputs from a 3D segmentation head.
        calibration_status_head_outputs: Raw outputs from a calibration status head.
        motion_head_outputs: Raw outputs from a motion head.
        online_map_head_outputs: Raw outputs from a polyline map head.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    detection3d_head_outputs: Detection3DHeadOutputs | None = None
    segmentation3d_head_outputs: Segmentation3DHeadOutputs | None = None
    calibration_status_head_outputs: CalibrationStatusHeadOutputs | None = None
    motion_head_outputs: MotionHeadOutputs | None = None
    online_map_head_outputs: OnlineMapHeadOutputs | None = None

    def detection3d(self) -> Detection3DHeadOutputs:
        """
        Read the 3D detection outputs.

        Raises:
            ValueError: If the model predicts no 3D detection.
        """
        if self.detection3d_head_outputs is None:
            raise ValueError("The model outputs carry no 3D detection head outputs.")
        return self.detection3d_head_outputs

    def segmentation3d(self) -> Segmentation3DHeadOutputs:
        """
        Read the 3D segmentation outputs.

        Raises:
            ValueError: If the model predicts no 3D segmentation.
        """
        if self.segmentation3d_head_outputs is None:
            raise ValueError("The model outputs carry no 3D segmentation head outputs.")
        return self.segmentation3d_head_outputs

    def calibration_status(self) -> CalibrationStatusHeadOutputs:
        """
        Read the calibration status outputs.

        Raises:
            ValueError: If the model predicts no calibration status.
        """
        if self.calibration_status_head_outputs is None:
            raise ValueError("The model outputs carry no calibration status head outputs.")
        return self.calibration_status_head_outputs

    def motion(self) -> MotionHeadOutputs:
        """
        Read the motion head outputs.

        Raises:
            ValueError: If the model predicts no motion.
        """
        if self.motion_head_outputs is None:
            raise ValueError("The model outputs carry no motion head outputs.")
        return self.motion_head_outputs

    def online_map(self) -> OnlineMapHeadOutputs:
        """
        Read the map head outputs.

        Raises:
            ValueError: If the model predicts no map.
        """
        if self.online_map_head_outputs is None:
            raise ValueError("The model outputs carry no map head outputs.")
        return self.online_map_head_outputs
