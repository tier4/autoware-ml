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

"""Tests for the lidar sources the T4 records generator reads of a T4dataset 0.x scene."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from pyquaternion import Quaternion

from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.types.sensor import Modality


def _calibrated_sensor(token: str, sensor_token: str, x: float) -> SimpleNamespace:
    """0.x calibrated sensor record ``x`` metres ahead of the ego origin."""
    return SimpleNamespace(
        token=token,
        sensor_token=sensor_token,
        translation=np.array([x, 0.0, 0.0]),
        rotation=Quaternion(),
    )


class _Devkit:
    """Devkit stub over the 0.x sensor and calibrated sensor tables of one scene."""

    def __init__(self, calibrated_sensor: list[SimpleNamespace]) -> None:
        self.calibrated_sensor = calibrated_sensor
        self._sensors = {
            "sensor-top": SimpleNamespace(
                token="sensor-top",
                channel="LIDAR_TOP",
                modality=SimpleNamespace(value=Modality.LIDAR),
            ),
            "sensor-rear": SimpleNamespace(
                token="sensor-rear",
                channel="LIDAR_REAR",
                modality=SimpleNamespace(value=Modality.LIDAR),
            ),
            "sensor-cam": SimpleNamespace(
                token="sensor-cam",
                channel="CAM_FRONT",
                modality=SimpleNamespace(value=Modality.CAMERA),
            ),
        }

    def get(self, schema: str, token: str) -> SimpleNamespace:
        """Sensor record of a token, failing like the devkit for a token the table lacks."""
        if token not in self._sensors:
            raise ValueError(f"{schema} has no record {token}")
        return self._sensors[token]


def _generator(calibrated_sensor: list[SimpleNamespace]) -> T4RecordsGenerator:
    """Generator over a devkit stub, without loading a scene."""
    generator = T4RecordsGenerator.__new__(T4RecordsGenerator)
    generator.t4_devkit_dataset = _Devkit(calibrated_sensor)
    return generator


class TestT4LidarSources(unittest.TestCase):
    def test_one_source_is_built_of_every_lidar_channel(self) -> None:
        """
        Input: a 0.x scene with the calibrations of a top lidar, of a sensor its sensor table
          lacks, of a camera, of the top lidar a second time and of a rear lidar.
        Expected: one source per lidar channel in the order of the table, of the first
          calibration of the channel, with the sensor token and the pose of that calibration.
        Check: the channel, the sensor token and the translation of every source, the rotation
          of the first.
        """
        generator = _generator(
            [
                _calibrated_sensor("calibrated-top", "sensor-top", 1.0),
                _calibrated_sensor("calibrated-gone", "sensor-gone", 2.0),
                _calibrated_sensor("calibrated-cam", "sensor-cam", 3.0),
                _calibrated_sensor("calibrated-top-again", "sensor-top", 4.0),
                _calibrated_sensor("calibrated-rear", "sensor-rear", 5.0),
            ]
        )

        sources = generator._extract_lidar_sources()

        self.assertEqual(
            [
                (source.channel_name, source.sensor_token, source.translation[0])
                for source in sources
            ],
            [("LIDAR_TOP", "sensor-top", 1.0), ("LIDAR_REAR", "sensor-rear", 5.0)],
        )
        np.testing.assert_array_equal(sources[0].rotation, np.eye(3))

    def test_a_scene_without_calibrated_sensors_has_no_lidar_source(self) -> None:
        """
        Input: a 0.x scene with an empty calibrated sensor table.
        Expected: no lidar source.
        """
        self.assertEqual(list(_generator([])._extract_lidar_sources()), [])
