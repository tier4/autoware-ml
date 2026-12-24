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

"""Unit tests for the frame the bundled nuScenes configs give their records and ego box in."""

from __future__ import annotations

import unittest

import hydra
import numpy as np
from omegaconf import OmegaConf

from autoware_ml.databases.nuscenes.nuscenes_records_generator import RECORD_COORDINATE_SYSTEMS
from autoware_ml.types.spatial import CoordinateSystem
from autoware_ml.utils.config.settings import CONFIGS_ROOT
from autoware_ml.utils.config.tests.config_roots import compose_task

_CALIBRATION_STATUS = (
    "tasks/calibration_status/calibration_status_classifier/nuscenes/resnet18_b8_30e_nuscenes"
)
# Mounting of LIDAR_TOP on the Renault Zoe of nuScenes: ahead of and above the ego origin
_LIDAR_TOP_TRANSLATION = [0.94, 0.0, 1.84]


class TestNuScenesFrameConfigs(unittest.TestCase):
    """The bundled nuScenes configs give their ego box in the frame of their records."""

    def test_the_ego_box_of_the_nuscenes_experiment_is_in_the_frame_of_its_database(self) -> None:
        """
        Input: the nuScenes calibration status experiment, which crops the points inside its ego
            box and drops the points the box occludes.
        Expected: its database keeps the records in the forward frame of the lidar, a frame the
            records generator takes, and its ego box is a car along the x axis of that frame:
            longer in x than in y, even about the x axis, with the lidar on its roof.
        """
        cfg = compose_task(_CALIBRATION_STATUS)

        box3d_coordinate = hydra.utils.instantiate(cfg.database.box3d_coordinate)
        x_min, y_min, z_min, x_max, y_max, z_max = cfg.ego.box

        self.assertIs(box3d_coordinate, CoordinateSystem.LIDAR_FORWARD)
        self.assertIn(box3d_coordinate, RECORD_COORDINATE_SYSTEMS)
        self.assertGreater((x_max - x_min) / (y_max - y_min), 2.0)
        self.assertEqual(y_min, -y_max)
        self.assertLess(z_min, z_max)
        self.assertLess(z_max, 0.0)

    def test_the_ego_box_of_the_ego_frame_is_the_forward_box_shifted_by_the_mounting(self) -> None:
        """
        Input: the Renault Zoe boxes of the forward frame of the lidar and of the ego frame.
        Expected: both describe one body, so the box of the ego frame is the box of the forward
            frame shifted by the translation of the mounting of the lidar, to the centimeter.
            The tilt of the mounting is left out of the box.
        """
        forward_box = OmegaConf.load(CONFIGS_ROOT / "ego" / "renault_zoe.yaml").box
        ego_box = OmegaConf.load(CONFIGS_ROOT / "ego" / "renault_zoe_ego.yaml").box

        np.testing.assert_allclose(
            ego_box, np.asarray(forward_box) + np.tile(_LIDAR_TOP_TRANSLATION, 2), atol=0.01
        )


if __name__ == "__main__":
    unittest.main()
