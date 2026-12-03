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


"""Generator of the dataset records of a T4 scenario through a t4-devkit that reads T4dataset 1.0.

Such a devkit loads every scene as 1.0 records, a 0.x scene converted on loading, so this
generator serves both formats and replaces T4RecordsGenerator wherever that devkit is
installed. What differs from the 0.x records:

- sensor and calibrated_sensor are one sensor table, whose token is the 0.x calibrated
  sensor token.
- sample lists every frame of the recording. The samples the dataset annotates are the ones
  whose lidar frame is a key frame, which are the samples of a 0.x scene.
- A migrated scene keeps the frames of a channel in one file (Parquet for lidar, AV1 video
  for a camera) and addresses a frame by its index. The point labels are columns of the
  lidar file, null on the frames without labels, and there is no lidarseg table.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from jaxtyping import Float32

from autoware_ml.databases.schemas.lidar_frames import LidarFrameDataModel
from autoware_ml.databases.schemas.lidar_sources import LidarSourceDataModel
from autoware_ml.databases.t4channel.channel_files import (
    SEMANTIC_LABEL_COLUMN,
    channel_frame_has_column,
    is_channel_file,
    read_channel_frame,
)
from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame
from autoware_ml.types.sensor import Modality

MANIFEST_FILENAME = "manifest.json"
SUPPORTED_SCHEMA_MAJOR_VERSION = "1"


def devkit_reads_t4dataset_v1() -> bool:
    """
    Tell whether the installed t4-devkit loads scenes as T4dataset 1.0 records.

    Returns:
      bool: True when the devkit ships the 1.0 schema.
    """

    return importlib.util.find_spec("t4_devkit.schema.v1") is not None


class T4V1RecordsGenerator(T4RecordsGenerator):
    """RecordsGenerator for T4Dataset read as T4dataset 1.0 records."""

    @cached_property
    def manifest(self) -> Mapping[str, Any] | None:
        """
        Manifest of the scene.

        Returns:
          Mapping[str, Any] | None: The manifest of a 1.0 scene, None for a 0.x scene, which
            has none.

        Raises:
          ValueError: If the scene follows another major version of the schema.
        """

        manifest_path = self.scene_root_path / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text())
        schema_version = str(manifest.get("schema_version", ""))
        if schema_version.split(".")[0] != SUPPORTED_SCHEMA_MAJOR_VERSION:
            raise ValueError(
                f"Scenario {self.scenario_data.scenario_id} follows the unsupported T4dataset "
                f"schema version {schema_version!r}."
            )
        return manifest

    def _load_box_table(self, table_path: Path) -> Sequence[Mapping[str, Any]]:
        """
        Read one of the tables the box names come from.

        Args:
          table_path: Path of the table.

        Returns:
          Sequence[Mapping[str, Any]]: Records of the table, none when a 1.0 scene has no such
            table: T4dataset 1.0 writes an optional table only when it has records, so a scene
            without boxes has no instance table.
        """

        if self.manifest is not None and not table_path.is_file():
            return []
        return super()._load_box_table(table_path)

    @cached_property
    def _annotated(self) -> Sequence[Any]:
        """Samples whose lidar frame is a key frame, in the order of the sample table."""
        annotated = []
        for sample in self.t4_devkit_dataset.sample:
            sample_data_token = sample.data.get(self.lidar_channel)
            if (
                sample_data_token is not None
                and self.t4_devkit_dataset.get("sample_data", sample_data_token).is_key_frame
            ):
                annotated.append(sample)
        return annotated

    @cached_property
    def _annotated_index(self) -> Mapping[str, int]:
        """Position of every annotated sample among the annotated samples, by its token."""
        return {sample.token: index for index, sample in enumerate(self._annotated)}

    def _annotated_samples(self) -> Sequence[Any]:
        """
        Samples the dataset annotates, in the order of the sample table.

        Returns:
          Sequence[Any]: The samples whose lidar frame is a key frame. A 1.0 scene lists a
            sample for every frame of the recording.
        """

        return self._annotated

    def _previous_annotated_sample(self, sample: Any) -> Any | None:
        """
        Annotated sample before an annotated sample.

        Args:
          sample: Annotated T4 Sample.

        Returns:
          Any | None: The previous annotated sample, None at the start of the scene. The
            previous sample of the table is the previous frame, annotated or not.
        """

        index = self._annotated_index[sample.token]
        return self._annotated[index - 1] if index > 0 else None

    def _index_lidarseg(self) -> Mapping[str, str]:
        """
        File holding the point labels of every labelled lidar frame, keyed by the sample data
        token of the frame.

        Returns:
          Mapping[str, str]: The file relative to the scene: the Parquet file of the lidar
            channel for a 1.0 scene, the mask file of the frame for a 0.x scene.
        """

        filenames: dict[str, str] = {}
        lidarseg_path = self.scene_root_path / "annotation" / "lidarseg.json"
        if self.manifest is None:
            # The devkit reads the point labels of a 0.x scene only while it migrates it
            records = json.loads(lidarseg_path.read_text()) if lidarseg_path.is_file() else []
            for record in records:
                sample_data_token = record["sample_data_token"]
                if sample_data_token in filenames:
                    raise ValueError(
                        f"Scenario {self.scenario_data.scenario_id} holds several lidarseg "
                        f"records for sample data {sample_data_token}."
                    )
                filenames[sample_data_token] = record["filename"]
            return filenames
        for sample_data_record in self.t4_devkit_dataset.sample_data:
            if sample_data_record.frame_index is None or not is_channel_file(
                sample_data_record.filename
            ):
                continue
            if channel_frame_has_column(
                str(self.scene_root_path / sample_data_record.filename),
                sample_data_record.frame_index,
                SEMANTIC_LABEL_COLUMN,
            ):
                filenames[sample_data_record.token] = sample_data_record.filename
        return filenames

    def _calibration_record(self, sample_data_record: Any) -> Any:
        """
        Record carrying the sensor token and the sensor to ego pose of a sample data record.

        Args:
          sample_data_record: Sample data record of a sensor frame.

        Returns:
          Any: Sensor record of the frame, which is its own calibration in T4dataset 1.0.
        """

        return self.t4_devkit_dataset.get("sensor", sample_data_record.sensor_token)

    def _sensor_record(self, calibration_record: Any) -> Any:
        """
        Record carrying the channel and the modality of a calibrated sensor.

        Args:
          calibration_record: Sensor record of a sensor frame.

        Returns:
          Any: The same sensor record.
        """

        return calibration_record

    def _frame_index(self, sample_data_record: Any) -> int | None:
        """
        Index of a frame inside the file of its channel.

        Args:
          sample_data_record: Sample data record of a sensor frame.

        Returns:
          int | None: The index, None for a frame stored as a file of its own.
        """

        return sample_data_record.frame_index

    @cached_property
    def _info_filenames(self) -> Mapping[str, str | None]:
        """Info file of every 0.x frame, which the 1.0 sample data record does not carry."""
        sample_data_path = self.scene_root_path / "annotation" / "sample_data.json"
        if self.manifest is not None or not sample_data_path.is_file():
            return {}
        return {
            record["token"]: record.get("info_filename") or None
            for record in json.loads(sample_data_path.read_text())
        }

    def _lidar_source_filename(self, sample_data_record: Any) -> str | None:
        """
        File naming the points each lidar source contributes to a lidar frame.

        Args:
          sample_data_record: Sample data record of the lidar frame.

        Returns:
          str | None: The info file of a 0.x frame relative to the scene, None when it has
            none. A 1.0 channel file stores the source of every point in its own columns,
            which nothing reads yet, so its frames name no file.
        """

        return self._info_filenames.get(sample_data_record.token)

    def _camera_parameters(
        self, sample_data_record: Any, calibration_record: Any
    ) -> tuple[Sequence[Sequence[float]], Sequence[float], int | None, int | None]:
        """
        Intrinsic matrix, distortion coefficients and image size of a camera frame.

        Args:
          sample_data_record: Sample data record of the camera frame.
          calibration_record: Sensor record of the camera frame.

        Returns:
          tuple: Intrinsic matrix (3, 3), distortion coefficients, image width and image
            height in pixels.
        """

        camera = calibration_record.camera
        return camera.intrinsic, camera.distortion, int(camera.width), int(camera.height)

    def _read_points(
        self, lidar_frame_data_model: LidarFrameDataModel
    ) -> Float32[np.ndarray, "num_points num_features"]:
        """
        Read the points of a lidar frame, from the file of its channel when it has a frame index.

        Args:
          lidar_frame_data_model: Lidar frame, whose path the record stores relative to the
            database root.

        Returns:
          Float32[np.ndarray, "num_points num_features"]: The points with every stored feature.
        """

        if lidar_frame_data_model.lidar_pointcloud_frame_index is None:
            return super()._read_points(lidar_frame_data_model)
        return read_channel_frame(
            str(self.database_root_path / lidar_frame_data_model.lidar_pointcloud_relative_path),
            lidar_frame_data_model.lidar_pointcloud_frame_index,
            self.lidar_pointcloud_num_features,
        )

    def _find_t4pack_frame(self, lidar_pointcloud_path: str) -> T4PackFrame | None:
        """
        Look a lidar frame up in the t4pack file of its channel.

        Args:
          lidar_pointcloud_path: Path of the frame's ``.pcd.bin`` file, which need not exist,
            or of the Parquet file of its channel.

        Returns:
          T4PackFrame | None: Location of the frame in the pack, None when the scene has no
            pack for the channel or keeps the channel in a Parquet file, which replaces a pack.
        """

        if is_channel_file(lidar_pointcloud_path):
            return None
        return super()._find_t4pack_frame(lidar_pointcloud_path)

    @cached_property
    def _v0_sensor_tokens(self) -> Mapping[str, str]:
        """0.x sensor token of every 0.x calibrated sensor token, empty for a 1.0 scene."""
        calibrated_sensor_path = self.scene_root_path / "annotation" / "calibrated_sensor.json"
        if self.manifest is not None or not calibrated_sensor_path.is_file():
            return {}
        return {
            record["token"]: record["sensor_token"]
            for record in json.loads(calibrated_sensor_path.read_text())
        }

    def _extract_lidar_sources(self) -> Sequence[LidarSourceDataModel]:
        """
        Extract lidar sources metadata from the sensor table.

        Returns:
          Sequence[LidarSourceDataModel]: One lidar source per lidar channel, in the order of
            the sensor table. A sensor record is its own calibration, so a channel has one.
            The source of a 0.x scene keeps its 0.x sensor token, which the per-point source
            index files of the scene are keyed by; the 1.0 sensor record carries the 0.x
            calibrated sensor token instead.
        """

        lidar_source_channel_names = []
        lidar_source_data_models = []
        for sensor_record in self.t4_devkit_dataset.sensor:
            if sensor_record.modality.value != Modality.LIDAR:
                continue
            if sensor_record.channel in lidar_source_channel_names:
                continue
            lidar_source_channel_names.append(sensor_record.channel)
            lidar_source_data_models.append(
                LidarSourceDataModel(
                    channel_name=sensor_record.channel,
                    sensor_token=self._v0_sensor_tokens.get(
                        sensor_record.token, sensor_record.token
                    ),
                    translation=sensor_record.translation,
                    rotation=sensor_record.rotation.rotation_matrix,
                )
            )
        return lidar_source_data_models
