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

"""Generator of the dataset records of a T4 scenario."""

from collections.abc import Mapping, Sequence
from functools import cached_property
import json
import logging
import os

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from jaxtyping import Float32
from t4_devkit import T4Devkit
from t4_devkit.dataclass.box import Box3D
from t4_devkit.schema.v1 import (
    Attribute,
    EgoPose,
    Sample,
    SampleAnnotation,
    SampleData,
    Scene,
    Sensor,
    SchemaName,
)
from t4_devkit.common.timestamp import microseconds2seconds
import torch

from autoware_ml.databases.box3d_pipelines.box3d_pipeline import Box3DPipeline
from autoware_ml.databases.t4channel.channel_files import is_channel_file, read_lidar_points
from autoware_ml.databases.schemas.frame_basic_metadata import FrameBasicMetadata
from autoware_ml.databases.schemas.dataset_schemas import DatasetRecord
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDataModel
from autoware_ml.databases.schemas.lidar_sources import LidarSourceDataModel
from autoware_ml.databases.schemas.utils import relative_to_database_root
from autoware_ml.databases.schemas.image_frames import (
    distortion_model_from_coefficients,
    ImageFrameDataModel,
)
from autoware_ml.databases.schemas.category_mapping import CategoryMappingDataModel
from autoware_ml.databases.schemas.box3d_schemas import Box3DDataModel, Box3DDatasetSchema
from autoware_ml.databases.t4pack.t4pack_frame import T4PackFrame
from autoware_ml.databases.scenarios import ScenarioData
from autoware_ml.databases.t4pack.t4pack import T4Pack
from autoware_ml.databases.t4dataset.t4sample_records import (
    T4SampleRecord,
)
from autoware_ml.geometry.bbox_3d.base_bbox3d import BaseBBoxes3D
from autoware_ml.geometry.bbox_3d.lidar_bbox3d import LidarBBoxes3D
from autoware_ml.types.dataset import SweepDirection
from autoware_ml.types.geometry import Box3DCenterCoordinateType
from autoware_ml.types.sensor import LidarChannel, Modality
from autoware_ml.types.spatial import CoordinateSystem
from autoware_ml.utils.dataset import convert_quaternion_to_matrix


logger = logging.getLogger(__name__)

# Max number of lidar sweeps recorded on either side of the current lidar frame, and of past
# camera keyframes. The T4Dataset lidar runs at 10Hz, so 9 past sweeps + 1 current sweep cover
# all the lidar scans in one second.
# TODO(KSeangTan): This window sets the size of every record: 9 past and 9 future lidar sweeps
# plus 9 past camera keyframes, while the T4 training pipelines read one past sweep. The record
# table is built three times over in memory before it is written (the records, their
# dictionaries and the dataframe), about 440 KB per record against 190 KB on main, so
# 80,000 records peaks near 36 GB and ran out of memory on a 24 GB machine.
MAX_SWEEPS = 9


class T4RecordsGenerator:
    """RecordsGenerator for T4Dataset."""

    __MODALITY_STRING = "modality"
    __VALUE_STRING = "value"

    def __init__(
        self,
        database_root_path: str,
        scenario_data: ScenarioData,
        lidar_channel: LidarChannel,
        lidar_pointcloud_num_features: int,
        box_annotation_dir: str,
        box3d_pipelines: Sequence[Box3DPipeline],
        recompute_boxes3d_lidar_points_num: bool = False,
    ) -> None:
        """
        Initialize T4RecordsGenerator.

        Args:
          database_root_path: Root path of the T4 database.
          scenario_data: Scenario data with the dataset parameters, which set the sampling step.
          lidar_channel: Lidar channel each sample is keyed on.
          lidar_pointcloud_num_features: Number of features of the lidar pointcloud.
          box_annotation_dir: Directory of each scene with the category and instance tables to
            read box names from.
          box3d_pipelines: List of box3d pipelines to process the box3d annotations.
          recompute_boxes3d_lidar_points_num: Whether to recompute the number of lidar points in
            each box3d annotation. Note that this slows down a lot, so it's not recommended
            to use it unless necessary.
        """

        self.database_root_path = Path(database_root_path)
        self.scenario_data = scenario_data
        self.lidar_channel = lidar_channel
        self.sample_steps = scenario_data.dataset_params.sample_steps
        self.lidar_pointcloud_num_features = lidar_pointcloud_num_features
        self.scene_root_path = self._scene_root_path()
        # A 1.0 scene has a manifest. t4-devkit loads a 0.x scene as 1.0 records as well, and
        # what the 1.0 records do not carry is read from the 0.x tables.
        self.is_v1_scene = (self.scene_root_path / "manifest.json").is_file()
        # Boxes whose annotation has no lidar point count, which were counted here
        self.num_counted_boxes = 0
        self.t4_devkit_dataset = T4Devkit(data_root=self.scene_root_path, verbose=False)
        self.lidarseg_by_sample_data = self._index_lidarseg()
        self.box_annotation_dir = box_annotation_dir
        self.box_category_tokens, self.box_category_names = self._index_box_categories()
        self.box3d_pipelines = box3d_pipelines
        self.recompute_boxes3d_lidar_points_num = recompute_boxes3d_lidar_points_num

        # Frame index of every t4pack file of the scene, read once
        self._t4pack_indices: dict[str, Mapping[str, T4PackFrame]] = {}

    def _scene_root_path(self) -> Path:
        """
        Root directory of the scene this generator reads.

        Returns:
          Path: Scene root directory.
        """

        scene_root_dir_path = (
            self.database_root_path
            / self.scenario_data.dataset_params.dataset_name
            / self.scenario_data.scenario_id
            / self.scenario_data.scenario_version
        )
        if not scene_root_dir_path.exists():
            raise ValueError(f"Scene root directory {scene_root_dir_path} does not exist.")
        return scene_root_dir_path

    def relative_to_database_root(self, path: str | Path) -> str:
        """
        Store a file path relative to the database root, so the records stay valid when the
        database is mounted under another root and the dataset re-roots them on read.

        Args:
          path: Absolute path the t4-devkit resolved under the scene root.

        Returns:
          str: The path relative to the database root, which keeps the scene directory
            ``{dataset_name}/{scenario_id}/{scenario_version}`` the frame metadata is keyed by.

        Raises:
          ValueError: If the path does not lie under the database root.
        """

        return relative_to_database_root(path, self.database_root_path)

    def _index_box_categories(self) -> tuple[Mapping[str, str], Mapping[str, str]]:
        """
        Category tables the box names are read from.

        A pseudo labelled scene keeps the original tables beside the rewritten ones, so the
        database names the directory to read.

        Returns:
          tuple[Mapping[str, str], Mapping[str, str]]: Category token of every instance token
            and category name of every category token.

        Raises:
          ValueError: If the scene has no such directory, or a record of a table lacks its
            token, its category token or its name.
        """

        tables_dir = self.scene_root_path / self.box_annotation_dir
        if not tables_dir.is_dir():
            raise ValueError(
                f"Scenario {self.scenario_data.scenario_id} has no box annotation directory "
                f"{tables_dir}."
            )
        categories = self._load_box_table(tables_dir / "category.json")
        instances = self._load_box_table(tables_dir / "instance.json")
        return (
            self._index_box_table(tables_dir / "instance.json", instances, "category_token"),
            self._index_box_table(tables_dir / "category.json", categories, "name"),
        )

    def _index_box_table(
        self, table_path: Path, records: Sequence[Mapping[str, Any]], value_key: str
    ) -> Mapping[str, str]:
        """
        Index one of the tables the box names come from by the token of its records.

        Args:
          table_path: Path of the table, for the error message.
          records: Records of the table.
          value_key: Key of the value every record is indexed to.

        Returns:
          Mapping[str, str]: Value of every record by its token.

        Raises:
          ValueError: If a record lacks its token or the value.
        """

        try:
            return {record["token"]: record[value_key] for record in records}
        except KeyError as error:
            raise ValueError(
                f"A record of {table_path} in scenario {self.scenario_data.scenario_id} has no "
                f"{error.args[0]!r}."
            ) from error

    def _load_box_table(self, table_path: Path) -> Sequence[Mapping[str, Any]]:
        """
        Read one of the tables the box names come from.

        The table is read as plain JSON: only the tokens and the names are needed, which
        T4dataset 0.x and 1.0 store alike.

        Args:
          table_path: Path of the table.

        Returns:
          Sequence[Mapping[str, Any]]: Records of the table, none when a 1.0 scene has no such
            table: T4dataset 1.0 writes an optional table only when it has records, so a scene
            without boxes has no instance table.
        """

        if self.is_v1_scene and not table_path.is_file():
            return []
        return json.loads(table_path.read_text())

    def _box_category_name(self, instance_token: str) -> str:
        """
        Category name of a box, read through its instance from the box annotation tables.

        Args:
          instance_token: Instance token of the box annotation.

        Returns:
          str: Category name of the instance.
        """

        if instance_token not in self.box_category_tokens:
            raise ValueError(
                f"The instance table of {self.box_annotation_dir} in scenario "
                f"{self.scenario_data.scenario_id} does not list the instance {instance_token}."
            )
        category_token = self.box_category_tokens[instance_token]
        if category_token not in self.box_category_names:
            raise ValueError(
                f"The category table of {self.box_annotation_dir} in scenario "
                f"{self.scenario_data.scenario_id} does not list the category "
                f"{category_token} of the instance {instance_token}."
            )
        return self.box_category_names[category_token]

    def generate_dataset_records(self) -> Sequence[DatasetRecord]:
        """
        Generate dataset records.

        Returns:
          Sequence[DatasetRecord]: Sequence of dataset records.
        """

        records = self._generate_dataset_records()
        if self.num_counted_boxes:
            logger.info(
                f"Scenario {self.scenario_data.scenario_id}: counted the lidar points of "
                f"{self.num_counted_boxes} boxes whose annotation has no count."
            )
        return records

    def _generate_dataset_records(self) -> Sequence[DatasetRecord]:
        """
        Generate the dataset records of the samples, or of every lidar frame with
        ``non_key_frames``.

        Returns:
          Sequence[DatasetRecord]: Sequence of dataset records.
        """

        records = []
        logger.info(
            f"Generating dataset records for scenario: {self.scenario_data.scenario_id} with "
            f"sample steps: {self.sample_steps} and max sweeps: {MAX_SWEEPS}"
        )

        if self.scenario_data.dataset_params.non_key_frames:
            tokens = self._lidar_frame_tokens()
            # A scene without samples has no records. A scene with samples and no annotated
            # one would drop its lidar frames without a word.
            if not tokens and self.t4_devkit_dataset.sample:
                raise ValueError(self._no_records_message())
            key_frames = [
                token
                for token in tokens
                if self.t4_devkit_dataset.get(SchemaName.SAMPLE_DATA, token).is_key_frame
            ]
            # Every sample_steps-th key frame in time order keeps its annotations
            scored = set(key_frames[:: self.sample_steps])
            return [
                self.extract_t4_frame_record(
                    token, frame_index, token in scored
                ).to_dataset_record()
                for frame_index, token in enumerate(tokens)
            ]

        samples = self._annotated_samples()
        for sample_index in self._sample_indices():
            sample = samples[sample_index]
            t4_sample_record = self.extract_t4_sample_record(sample, sample_index)
            records.append(t4_sample_record.to_dataset_record())

        if not records:
            raise ValueError(self._no_records_message())
        return records

    def _no_records_message(self) -> str:
        """
        Error message for a scenario that contributes no records, naming why.

        The stride keeps the first of the selected samples, so a scenario is empty only when no
        sample is selected: the scene has no samples, or with ``require_semantic_mask`` none of
        its lidar frames has a semantic mask.

        Returns:
          str: Message naming the dataset, the scenario and the cause.
        """

        dataset_params = self.scenario_data.dataset_params
        scenario = (
            f"Scenario {self.scenario_data.scenario_id} of dataset {dataset_params.dataset_name}"
        )
        samples = self._annotated_samples()
        if not samples:
            cause = self._no_samples_cause()
        else:
            cause = (
                f"none of its {len(samples)} samples has a semantic mask "
                f"on {self.lidar_channel.value}, and require_semantic_mask is set"
            )
        return (
            f"{scenario} contributes no records: {cause}. A scenario listed in a split must "
            "contribute to it; remove it from the scenario list."
        )

    def _no_samples_cause(self) -> str:
        """
        Why the scene has no sample a record is built from.

        Returns:
          str: The cause, worded to follow "contributes no records: ".
        """

        if not self.t4_devkit_dataset.sample:
            return "its scene has no samples"
        return f"none of the {self.lidar_channel.value} frames of its scene is a key frame"

    def _sample_indices(self) -> Sequence[int]:
        """
        Indices of the samples of the scene a record is built from.

        Every ``sample_steps``-th sample is kept. A dataset with ``require_semantic_mask``,
        labelled at a lower rate than it was recorded, first keeps its labelled samples and then
        strides over those, so a stride never misses the labelled frames: of a scene labelled
        every 10th frame from frame 3, sample steps 2 keep the frames 3, 23, 43 and so on.

        Returns:
          Sequence[int]: Indices into the annotated samples of the scene, in order.

        Raises:
          ValueError: If ``require_semantic_mask`` is set and a sample has no frame of the
            lidar channel of the database.
        """

        samples = self._annotated_samples()
        sample_indices = range(len(samples))
        if self.scenario_data.dataset_params.require_semantic_mask:
            sample_indices = [
                sample_index
                for sample_index in sample_indices
                if self._has_semantic_mask(samples[sample_index])
            ]
        return sample_indices[:: self.sample_steps]

    @cached_property
    def _annotated(self) -> Sequence[Sample]:
        """
        Samples whose lidar frame is a key frame, in the order of the sample table.

        A sample without a frame of the lidar channel is no lidar frame of the recording and
        is skipped. A scene where no sample has one does not record the channel, which is a
        wrong lidar channel of the database and fails.
        """
        samples = self.t4_devkit_dataset.sample
        annotated = []
        has_lidar_frame = False
        for sample in samples:
            sample_data_token = sample.data.get(self.lidar_channel)
            if sample_data_token is None:
                continue
            has_lidar_frame = True
            if self.t4_devkit_dataset.get(SchemaName.SAMPLE_DATA, sample_data_token).is_key_frame:
                annotated.append(sample)
        if samples and not has_lidar_frame:
            raise ValueError(
                f"Scenario {self.scenario_data.scenario_id} holds {len(samples)} samples, none "
                f"with a {self.lidar_channel.value} frame."
            )
        return annotated

    @cached_property
    def _annotated_index(self) -> Mapping[str, int]:
        """Position of every annotated sample among the annotated samples, by its token."""
        return {sample.token: index for index, sample in enumerate(self._annotated)}

    def _annotated_samples(self) -> Sequence[Sample]:
        """
        Samples the dataset annotates, in the order of the sample table.

        Returns:
          Sequence[Sample]: The samples whose lidar frame is a key frame. The sample table
            lists a sample for every frame of the recording.

        Raises:
          ValueError: If the scene has samples and none has a frame of the lidar channel.
        """

        return self._annotated

    def _previous_annotated_sample(self, sample: Sample) -> Sample | None:
        """
        Annotated sample before an annotated sample.

        Args:
          sample: Annotated T4 Sample.

        Returns:
          Sample | None: The previous annotated sample, None at the start of the scene. The
            previous sample of the table is the previous frame, annotated or not.
        """

        index = self._annotated_index[sample.token]
        return self._annotated[index - 1] if index > 0 else None

    def _index_lidarseg(self) -> Mapping[str, str]:
        """
        Semantic mask file of the scene keyed by the sample data token it annotates.

        Returns:
          Mapping[str, str]: Mask file of every annotated lidar frame, relative to the scene.
        """

        filenames: dict[str, str] = {}
        for record in self.t4_devkit_dataset.lidarseg:
            if record.sample_data_token in filenames:
                raise ValueError(
                    f"Scenario {self.scenario_data.scenario_id} holds several lidarseg records "
                    f"for sample data {record.sample_data_token}."
                )
            filenames[record.sample_data_token] = record.filename
        return filenames

    def _sensor_record(self, sample_data_record: SampleData) -> Sensor:
        """
        Sensor of a frame, which carries the channel, the modality and the sensor to ego pose.

        Args:
          sample_data_record: Sample data record of a sensor frame.

        Returns:
          Sensor: Sensor record of the frame.
        """

        return self.t4_devkit_dataset.get(SchemaName.SENSOR, sample_data_record.sensor_token)

    def _load_v0_table(self, name: str) -> Sequence[Mapping[str, Any]]:
        """
        Read a table of a 0.x scene as plain JSON, for what its 1.0 records do not carry.

        Args:
          name: Name of the table.

        Returns:
          Sequence[Mapping[str, Any]]: Records of the table, none for a 1.0 scene.
        """

        table_path = self.scene_root_path / "annotation" / f"{name}.json"
        if self.is_v1_scene or not table_path.is_file():
            return []
        return json.loads(table_path.read_text())

    @cached_property
    def _info_filenames(self) -> Mapping[str, str | None]:
        """Info file of every 0.x frame, which the 1.0 sample data record does not carry."""
        return {
            record["token"]: record.get("info_filename") or None
            for record in self._load_v0_table("sample_data")
        }

    @cached_property
    def _v0_sensor_tokens(self) -> Mapping[str, str]:
        """0.x sensor token of every 0.x calibrated sensor token, empty for a 1.0 scene."""
        return {
            record["token"]: record["sensor_token"]
            for record in self._load_v0_table("calibrated_sensor")
        }

    def _has_semantic_mask(self, sample: Sample) -> bool:
        """
        Whether the lidar frame of a sample has a semantic mask.

        The frame is looked up like the mask path of the record, by its sample data token. A
        sample without a frame of the lidar channel is malformed input, not an unlabelled frame.

        Args:
          sample: Sample to check.

        Returns:
          bool: True when the lidar frame of the sample has a semantic mask.

        Raises:
          ValueError: If the sample has no frame of the lidar channel.
        """

        self._check_lidar_channel(sample)
        return sample.data[self.lidar_channel] in self.lidarseg_by_sample_data

    def _extract_sample_basic_metadata(
        self, sample: Sample, sample_index: int
    ) -> FrameBasicMetadata:
        """
        Extract basic metadata from a T4 sample.

        Args:
          sample: T4 Sample.
          sample_index: Sample index.

        Returns:
          FrameBasicMetadata: Frame basic metadata of the T4 sample.
        """

        return self._extract_frame_basic_metadata(
            frame_id=sample.token,
            frame_index=sample_index,
            timestamp=sample.timestamp,
            scene_token=sample.scene_token,
        )

    def _extract_frame_basic_metadata(
        self, frame_id: str, frame_index: int, timestamp: int, scene_token: str
    ) -> FrameBasicMetadata:
        """
        Basic metadata of one frame of the scene.

        Args:
          frame_id: Token of the sample, or of the lidar frame of a non-key frame.
          frame_index: Index of the frame in the records of the scene.
          timestamp: Time of the frame in microseconds.
          scene_token: Token of the scene.

        Returns:
          FrameBasicMetadata: Frame basic metadata.
        """

        scene_record: Scene = self.t4_devkit_dataset.get(SchemaName.SCENE, scene_token)
        return FrameBasicMetadata(
            scenario_id=self.scenario_data.scenario_id,
            sample_id=frame_id,
            sample_index=frame_index,
            location=self.scenario_data.location,
            vehicle_type=self.scenario_data.vehicle_type,
            timestamp_seconds=microseconds2seconds(timestamp),
            scenario_name=scene_record.name,
            traffic_cone_barrier_bbox_status=self.scenario_data.traffic_cone_barrier_bbox_status,
        )

    def _extract_boxes_3d_annotations(
        self, sample: Sample, boxes_3d: Sequence[Box3D], lidar_frame_data_model: LidarFrameDataModel
    ) -> Sequence[Box3DDataModel]:
        """
        Extract boxes 3D annotations from a T4 sample and process them with the pipeline.

        Args:
          sample: T4 Sample.
          boxes_3d: Sequence of Boxes 3D from the T4 sample. Note that these might be in sensor
          coordinates based on the way it retrieves in _extract_lidar_metadata.
          lidar_frame_data_model: LidarFrameDataModel for the current frame.

        Returns:
          Sequence[Box3DDataModel]: Sequence of Box3DDataModel, which is the data model for the
            3D bounding boxes.
        """
        if not len(boxes_3d):
            return []

        boxes_3d_data_model = []
        # Boxes whose annotation has no lidar point count: T4dataset 1.0 leaves a count that
        # was never made null
        uncounted_box_indices = []
        sample_annotation_tokens = sample.ann_3ds
        for box_index, box3d in enumerate(boxes_3d):
            # Convert the box3d to the Box3DFieldIndex format,
            # where the length and width are swapped since in T4Dataset, the shape is
            # (width, length, height)
            box3d_params = np.asarray(
                [
                    box3d.position[0],
                    box3d.position[1],
                    box3d.position[2],
                    box3d.size[1],
                    box3d.size[0],
                    box3d.size[2],
                    box3d.rotation.yaw_pitch_roll[0],
                    box3d.velocity[0],
                    box3d.velocity[1],
                    box3d.velocity[2],
                ],
                dtype=np.float64,
            )
            sample_annotation_record: SampleAnnotation = self.t4_devkit_dataset.get(
                SchemaName.SAMPLE_ANNOTATION, sample_annotation_tokens[box_index]
            )
            num_lidar_points = sample_annotation_record.num_lidar_pts
            if num_lidar_points is None:
                uncounted_box_indices.append(box_index)
                num_lidar_points = 0

            # Get attributes from the sample annotation record
            box_3d_attributes = set()
            for attribute_token in sample_annotation_record.attribute_tokens:
                attribute_record: Attribute = self.t4_devkit_dataset.get(
                    SchemaName.ATTRIBUTE, attribute_token
                )
                box_3d_attributes.add(attribute_record.name)

            box3d_category_name = self._box_category_name(sample_annotation_record.instance_token)
            boxes_3d_data_model.append(
                Box3DDataModel(
                    box3d_params=box3d_params,
                    box3d_instance_id=box3d.uuid,
                    box3d_dataset_label_name=box3d_category_name,
                    box3d_label_name=box3d_category_name,
                    box3d_num_lidar_points=num_lidar_points,
                    # No radar points are loaded to count an uncounted box with, and nothing
                    # reads this count
                    box3d_num_radar_points=sample_annotation_record.num_radar_pts or 0,
                    box3d_valid=num_lidar_points > 0,
                    box3d_attributes=box_3d_attributes,
                    box3d_coordinate=CoordinateSystem.LIDAR_COMMON.name,
                )
            )

        if uncounted_box_indices:
            # An uncounted box is not an empty one: count its points, so that it is valid
            # and passes a point count filter as a box counted by the annotation does
            counted_boxes = self._compute_boxes3d_lidar_points_num(
                boxes_3d_data_model=boxes_3d_data_model,
                lidar_frame_data_model=lidar_frame_data_model,
            )
            for box_index in uncounted_box_indices:
                num_lidar_points = counted_boxes[box_index].box3d_num_lidar_points
                boxes_3d_data_model[box_index] = boxes_3d_data_model[box_index].model_copy(
                    update={
                        Box3DDatasetSchema.BOX3D_NUM_LIDAR_POINTS.name: num_lidar_points,
                        Box3DDatasetSchema.BOX3D_VALID.name: num_lidar_points > 0,
                    }
                )
            self.num_counted_boxes += len(uncounted_box_indices)

        if self.recompute_boxes3d_lidar_points_num:
            # Recompute the number of lidar points in each box3d to consider gravity_center (middle_z)
            # This need to be done after the box3d pipelines are applied since
            # some pipelines might merge to change their number of lidar points in the
            # box3d annotations
            boxes_3d_data_model = self._compute_boxes3d_lidar_points_num(
                boxes_3d_data_model=boxes_3d_data_model,
                lidar_frame_data_model=lidar_frame_data_model,
            )

        # Process 3D boxes with the pipeline
        for box3d_pipeline in self.box3d_pipelines:
            boxes_3d_data_model = box3d_pipeline(boxes_3d_data_model)

        return boxes_3d_data_model

    def _extract_lidar_pointcloud_semantic_mask_path(
        self, calibrated_lidar_sample_data_token: str
    ) -> str | None:
        """
        Extract lidarseg metadata from a T4 Sample.

        Only some frames have a mask, so look it up by the sample data token of the frame.

        Args:
          calibrated_lidar_sample_data_token: Calibrated lidar sample data token.

        Returns:
          str | None: Mask path relative to the database root, None when the frame has no mask.
        """
        lidarseg_filename = self.lidarseg_by_sample_data.get(calibrated_lidar_sample_data_token)
        if lidarseg_filename is None:
            return None

        # The lidarseg table gives the mask path relative to the scene. Prepend the scene
        # directory, so the stored path starts at the database root as the pointcloud path does.
        return self.relative_to_database_root(self.scene_root_path / lidarseg_filename)

    def _find_t4pack_frame(self, lidar_pointcloud_path: str) -> T4PackFrame | None:
        """
        Look a lidar frame up in the t4pack file of its channel.

        Args:
          lidar_pointcloud_path: Path of the frame's ``.pcd.bin`` file, which need not exist,
            or of the Parquet file of its channel.

        Returns:
          T4PackFrame | None: Location of the frame in the pack, None when the scene has no
            pack for the channel or keeps the channel in a Parquet file, which replaces a pack.

        Raises:
          ValueError: Raised when the pack exists but does not hold the frame.
        """

        if is_channel_file(lidar_pointcloud_path):
            return None
        pack = T4Pack.from_point_cloud_path(lidar_pointcloud_path)
        if pack.pack_path not in self._t4pack_indices and not os.path.isfile(pack.pack_path):
            return None
        if pack.pack_path not in self._t4pack_indices:
            self._t4pack_indices[pack.pack_path] = pack.read_index()
        frame_name = os.path.basename(lidar_pointcloud_path)
        t4pack_frame = self._t4pack_indices[pack.pack_path].get(frame_name)
        if t4pack_frame is None:
            raise ValueError(f"{pack.pack_path} has no frame {frame_name}.")
        return t4pack_frame

    def _extract_lidar_frame(self, sample: Sample) -> tuple[LidarFrameDataModel, Sequence[Box3D]]:
        """
        Extract lidar frame records from a T4 sample.

        Args:
          sample: T4 Sample.

        Returns:
          Tuple of:
            LidarDatasetRecord: Lidar records of the T4 sample.
            Sequence[Box3D]: Sequence of Box3D annotations in the lidar frame, in the sensor coordinate.
        """

        calibrated_lidar_sample_data_token = sample.data[self.lidar_channel]
        lidar_path, box3d, _ = self.t4_devkit_dataset.get_sample_data(
            sample_data_token=calibrated_lidar_sample_data_token,
            as_3d=True,
            as_sensor_coord=True,
        )
        lidar_frame_data_model = self._lidar_frame_data_model(
            calibrated_lidar_sample_data_token, lidar_path
        )
        return lidar_frame_data_model, box3d

    def _lidar_frame_data_model(
        self, calibrated_lidar_sample_data_token: str, lidar_path: str
    ) -> LidarFrameDataModel:
        """
        Lidar frame metadata of one lidar frame of the scene.

        Args:
          calibrated_lidar_sample_data_token: Token of the lidar frame.
          lidar_path: Path of the point cloud of the frame.

        Returns:
          LidarFrameDataModel: Lidar frame metadata.
        """

        sd_record: SampleData = self.t4_devkit_dataset.get(
            SchemaName.SAMPLE_DATA, calibrated_lidar_sample_data_token
        )
        cs_record = self._sensor_record(sd_record)
        lidar_sensor_to_ego_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=cs_record.rotation,
            translation=cs_record.translation,
            convert_to_float32=False,
        )

        # Extract ego pose to global matrix in the lidar frame from the T4Dataset
        ego_pose_record: EgoPose = self.t4_devkit_dataset.get(
            SchemaName.EGO_POSE, sd_record.ego_pose_token
        )
        lidar_frame_ego_pose_to_global_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=ego_pose_record.rotation,
            translation=ego_pose_record.translation,
            convert_to_float32=False,
        )

        # Extract lidar pointcloud semantic mask path
        lidar_pointcloud_semantic_mask_path = self._extract_lidar_pointcloud_semantic_mask_path(
            calibrated_lidar_sample_data_token=calibrated_lidar_sample_data_token
        )

        # The metainfo path is relative to the scene as well, so it gets the scene directory.
        # A 1.0 channel file stores the source of every point in its own columns, which
        # nothing reads yet, so only a 0.x frame names a source index file.
        lidar_source_filename = self._info_filenames.get(sd_record.token)
        lidar_pointcloud_source_relative_path = (
            None
            if lidar_source_filename is None
            else self.relative_to_database_root(self.scene_root_path / lidar_source_filename)
        )

        lidar_frame_data_model = LidarFrameDataModel(
            lidar_frame_id=calibrated_lidar_sample_data_token,
            lidar_keyframe=sd_record.is_key_frame,
            lidar_sensor_id=cs_record.token,
            lidar_sensor_channel_name=self.lidar_channel.value,
            lidar_timestamp_seconds=microseconds2seconds(sd_record.timestamp),
            lidar_pointcloud_relative_path=self.relative_to_database_root(lidar_path),
            lidar_pointcloud_source_relative_path=lidar_pointcloud_source_relative_path,
            lidar_pointcloud_num_features=self.lidar_pointcloud_num_features,
            box3d_coordinate_to_ego_pose_matrix=lidar_sensor_to_ego_matrix,
            lidar_frame_ego_pose_to_global_matrix=lidar_frame_ego_pose_to_global_matrix,
            lidar_sensor_to_lidar_sweep_matrix=np.eye(
                4
            ),  # Always the identity matrix for the main lidar sensor
            # The merged cloud is stored in the frame of the parquet
            box3d_coordinate_to_lidar_sensor_matrix=np.eye(4),
            lidar_pointcloud_semantic_mask_relative_path=lidar_pointcloud_semantic_mask_path,
            lidar_pointcloud_t4pack_frame=self._find_t4pack_frame(lidar_path),
            lidar_pointcloud_frame_index=sd_record.frame_index,
        )
        return lidar_frame_data_model

    def _compute_sensor_transformation_matrices(
        self,
        sensor_sample_data_record: SampleData,
        selected_sensor_to_ego_pose_matrix: npt.NDArray[np.float64],
        selected_sensor_frame_ego_pose_to_global_matrix: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Compute transformation matrices for a sensor.

        Args:
            sensor_sample_data_record: Sample data record of the sensor.
            selected_sensor_to_ego_pose_matrix: Transformation matrix from the selected
              sensor to its' the ego pose.
            selected_sensor_frame_ego_pose_to_global_matrix: Transformation matrix from the selected
              sensor frame ego pose to the global frame.

        Returns:
            Tuple of transformation matrices:
              1. Sensor frame ego pose to global matrix (4x4)
              2. Selected sensor to sensor transformation matrix (4x4)
        """
        sensor_calibrated_sensor_record = self._sensor_record(sensor_sample_data_record)
        sensor_ego_pose_record: EgoPose = self.t4_devkit_dataset.get(
            SchemaName.EGO_POSE, sensor_sample_data_record.ego_pose_token
        )

        sensor_to_ego_pose_translation = sensor_calibrated_sensor_record.translation
        sensor_to_ego_pose_rotation = sensor_calibrated_sensor_record.rotation

        sensor_frame_ego_pose_to_global_translation = sensor_ego_pose_record.translation
        sensor_frame_ego_pose_to_global_rotation = sensor_ego_pose_record.rotation

        sensor_frame_ego_pose_to_global_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=sensor_frame_ego_pose_to_global_rotation,
            translation=sensor_frame_ego_pose_to_global_translation,
            convert_to_float32=False,
        )

        sensor_to_ego_pose_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=sensor_to_ego_pose_rotation,
            translation=sensor_to_ego_pose_translation,
            convert_to_float32=False,
        )

        # Compute the transformation matrix of sensor to the selected sensor coordinate
        # Sensor -> sensor frame ego pose -> global -> selected sensor frame ego pose -> selected sensor
        # For example, if the sensor is a lidar sweep, and the selected sensor is the top lidar sweep:
        # Sweep -> sweep frame ego pose -> global -> top lidar frame ego pose -> top lidar
        # Right-to-left multiplication:
        sensor_to_selected_sensor_matrix = (
            np.linalg.inv(selected_sensor_to_ego_pose_matrix)
            @ np.linalg.inv(selected_sensor_frame_ego_pose_to_global_matrix)
            @ sensor_frame_ego_pose_to_global_matrix
            @ sensor_to_ego_pose_matrix
        )
        return sensor_frame_ego_pose_to_global_matrix, sensor_to_selected_sensor_matrix

    def _extract_lidar_sweeps(
        self, lidar_frame_data_model: LidarFrameDataModel, direction: SweepDirection
    ) -> Sequence[LidarFrameDataModel]:
        """
        Extract the lidar frames on one side of a sample, nearest first, at most the number the
        dataset declares for that side. Fewer sweeps are returned at a scene boundary.

        Args:
            lidar_frame_data_model: Lidar frame metadata of the sample itself.
            direction: Side of the sample the frames are collected from.

        Returns:
            Sequence[LidarFrameDataModel]: Lidar sweep metadata, nearest frame first.
        """

        current_lidar_sample_data_token = lidar_frame_data_model.lidar_frame_id

        lidar_frame_data_models = []
        current_sample_data_record: SampleData = self.t4_devkit_dataset.get(
            SchemaName.SAMPLE_DATA, current_lidar_sample_data_token
        )

        for _ in range(MAX_SWEEPS):
            # Stop processing when the chain of lidar frames ends on this side
            neighbour_token = getattr(current_sample_data_record, direction.link)
            if not neighbour_token:
                break

            current_sample_data_record: SampleData = self.t4_devkit_dataset.get(
                SchemaName.SAMPLE_DATA, neighbour_token
            )
            current_cs_record = self._sensor_record(current_sample_data_record)
            current_lidar_sensor_to_ego_matrix = convert_quaternion_to_matrix(
                rotation_quaternion=current_cs_record.rotation,
                translation=current_cs_record.translation,
                convert_to_float32=False,
            )

            # Get the current lidar sweep frame ego pose
            lidar_sweep_transformations = self._compute_sensor_transformation_matrices(
                sensor_sample_data_record=current_sample_data_record,
                selected_sensor_to_ego_pose_matrix=lidar_frame_data_model.box3d_coordinate_to_ego_pose_matrix,
                selected_sensor_frame_ego_pose_to_global_matrix=lidar_frame_data_model.lidar_frame_ego_pose_to_global_matrix,
            )
            lidar_sweep_frame_ego_pose_to_global_matrix, lidar_sweep_to_lidar_sensor_matrix = (
                lidar_sweep_transformations
            )

            # Inverse it to obtain the transformation matrix
            # from the lidar sensor to the lidar sweeps
            lidar_sensor_to_lidar_sweep_matrix = np.linalg.inv(lidar_sweep_to_lidar_sensor_matrix)

            lidar_sweep_pointcloud_path = self.t4_devkit_dataset.get_sample_data_path(
                sample_data_token=current_sample_data_record.token
            )

            lidar_frame_data_models.append(
                LidarFrameDataModel(
                    lidar_frame_id=current_sample_data_record.token,
                    lidar_keyframe=current_sample_data_record.is_key_frame,
                    lidar_sensor_id=current_cs_record.token,
                    lidar_sensor_channel_name=lidar_frame_data_model.lidar_sensor_channel_name,
                    lidar_timestamp_seconds=microseconds2seconds(
                        current_sample_data_record.timestamp
                    ),
                    lidar_pointcloud_relative_path=self.relative_to_database_root(
                        lidar_sweep_pointcloud_path
                    ),
                    lidar_pointcloud_source_relative_path=None,  # Always None for lidar sweeps
                    lidar_pointcloud_num_features=self.lidar_pointcloud_num_features,
                    box3d_coordinate_to_ego_pose_matrix=current_lidar_sensor_to_ego_matrix,
                    lidar_frame_ego_pose_to_global_matrix=lidar_sweep_frame_ego_pose_to_global_matrix,
                    lidar_sensor_to_lidar_sweep_matrix=lidar_sensor_to_lidar_sweep_matrix,
                    box3d_coordinate_to_lidar_sensor_matrix=np.eye(4),
                    lidar_pointcloud_semantic_mask_relative_path=None,  # Always None for lidar sweeps
                    lidar_pointcloud_t4pack_frame=self._find_t4pack_frame(
                        lidar_sweep_pointcloud_path
                    ),
                    lidar_pointcloud_frame_index=current_sample_data_record.frame_index,
                )
            )
        return lidar_frame_data_models

    def _extract_lidar_window(
        self, lidar_frame_data_model: LidarFrameDataModel
    ) -> Sequence[LidarFrameDataModel]:
        """
        Lidar frames recorded with a sample. The sample frame comes first, then the past sweeps
        and the future sweeps, each side ordered nearest first.

        Args:
            lidar_frame_data_model: Lidar frame metadata of the sample itself.

        Returns:
            Sequence[LidarFrameDataModel]: Lidar frames of the record.
        """

        past_sweep_data_models = self._extract_lidar_sweeps(
            lidar_frame_data_model=lidar_frame_data_model, direction=SweepDirection.PAST
        )
        future_sweep_data_models = self._extract_lidar_sweeps(
            lidar_frame_data_model=lidar_frame_data_model, direction=SweepDirection.FUTURE
        )
        return [lidar_frame_data_model] + past_sweep_data_models + future_sweep_data_models

    def _check_lidar_channel(self, sample: Sample) -> None:
        """
        Check that a sample has a frame of the lidar channel of the database.

        Args:
          sample: T4 Sample.

        Raises:
          ValueError: If the sample has no frame of the lidar channel.
        """

        if self.lidar_channel not in sample.data:
            raise ValueError(
                f"Scenario {self.scenario_data.scenario_id} holds sample {sample.token} without "
                f"a {self.lidar_channel.value} frame."
            )

    def _extract_lidar_sources(self) -> Sequence[LidarSourceDataModel]:
        """
        Extract lidar sources metadata from the sensors of the scene.

        Returns:
          Sequence[LidarSourceDataModel]: One lidar source per lidar channel, the first
            sensor of a channel. The source of a 0.x scene keeps its 0.x sensor token, which
            the per-point source index files of the scene are keyed by; its 1.0 sensor record
            carries the 0.x calibrated sensor token instead.
        """

        lidar_source_channel_names = []
        lidar_source_data_models = []
        for sensor_record in self.t4_devkit_dataset.sensor:
            modality = getattr(sensor_record, self.__MODALITY_STRING, None)
            modality_value = getattr(modality, self.__VALUE_STRING, None)
            if modality_value != Modality.LIDAR:
                continue

            if sensor_record.channel not in lidar_source_channel_names:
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

    def _extract_camera_channel_names(self, sample: Sample) -> Sequence[str]:
        """
        Extract camera channel names present in a T4 sample.

        Args:
          sample: T4 Sample.

        Returns:
          Sequence[str]: Sequence of camera channel names in the sample.
        """

        camera_channel_names = []
        for channel_name, sample_data_token in sample.data.items():
            sd_record: SampleData = self.t4_devkit_dataset.get(
                SchemaName.SAMPLE_DATA, sample_data_token
            )
            sensor_record = self._sensor_record(sd_record)
            modality = getattr(sensor_record, self.__MODALITY_STRING, None)
            modality_value = getattr(modality, self.__VALUE_STRING, None)
            if modality_value == Modality.CAMERA:
                camera_channel_names.append(channel_name)

        return camera_channel_names

    def _extract_image_frame(
        self,
        sample: Sample,
        camera_channel_name: str,
        box3d_coordinate_to_ego_pose_matrix: npt.NDArray[np.float64],
        lidar_frame_ego_pose_to_global_matrix: npt.NDArray[np.float64],
    ) -> ImageFrameDataModel:
        """
        Extract image frame from a T4 sample.

        Args:
          sample: T4 Sample.
          camera_channel_name: Camera channel name.
          box3d_coordinate_to_ego_pose_matrix: Transformation matrix from the frame of the parquet
            to the ego pose of its lidar frame.
          lidar_frame_ego_pose_to_global_matrix: Transformation matrix from LiDAR ego pose to
            global.

        Returns:
          ImageFrameDataModel: Image frame data model of the T4 sample.
        """

        calibrated_camera_sample_data_token = sample.data[camera_channel_name]
        sd_record: SampleData = self.t4_devkit_dataset.get(
            SchemaName.SAMPLE_DATA, calibrated_camera_sample_data_token
        )
        cs_record = self._sensor_record(sd_record)
        image_sensor_to_ego_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=cs_record.rotation,
            translation=cs_record.translation,
            convert_to_float32=False,
        )

        ego_pose_record: EgoPose = self.t4_devkit_dataset.get(
            SchemaName.EGO_POSE, sd_record.ego_pose_token
        )
        image_frame_ego_pose_to_global_matrix = convert_quaternion_to_matrix(
            rotation_quaternion=ego_pose_record.rotation,
            translation=ego_pose_record.translation,
            convert_to_float32=False,
        )

        image_path = self.t4_devkit_dataset.get_sample_data_path(
            sample_data_token=calibrated_camera_sample_data_token
        )

        camera = cs_record.camera
        image_width, image_height = int(camera.width), int(camera.height)

        cam2img = np.asarray(camera.intrinsic, dtype=np.float64)
        # A camera without distortion coefficients stores undistorted images and has no model
        # name
        distortion_coefficients = np.asarray(camera.distortion, dtype=np.float64).tolist()

        cam2global = image_frame_ego_pose_to_global_matrix @ image_sensor_to_ego_matrix
        global2cam = np.linalg.inv(cam2global)
        lidar2global = lidar_frame_ego_pose_to_global_matrix @ box3d_coordinate_to_ego_pose_matrix
        lidar2cam = global2cam @ lidar2global

        cam2img_4x4 = np.eye(4, dtype=np.float64)
        cam2img_4x4[:3, :3] = cam2img
        lidar2img = cam2img_4x4 @ lidar2cam

        return ImageFrameDataModel(
            image_frame_id=calibrated_camera_sample_data_token,
            image_keyframe=sd_record.is_key_frame,
            image_sensor_id=cs_record.token,
            image_sensor_channel_name=camera_channel_name,
            image_timestamp_seconds=microseconds2seconds(sd_record.timestamp),
            image_relative_path=self.relative_to_database_root(image_path),
            image_height=image_height,
            image_width=image_width,
            cam2img=cam2img,
            image_distortion_coefficients=distortion_coefficients,
            image_distortion_model=distortion_model_from_coefficients(distortion_coefficients),
            image_sensor_to_ego_pose_matrix=image_sensor_to_ego_matrix,
            image_frame_ego_pose_to_global_matrix=image_frame_ego_pose_to_global_matrix,
            lidar2cam=lidar2cam,
            lidar2img=lidar2img,
            image_frame_index=sd_record.frame_index,
        )

    def _extract_image_channel_frames(
        self, sample: Sample, lidar_frame_data_model: LidarFrameDataModel
    ) -> Sequence[ImageFrameDataModel]:
        """
        Extract the current-frame image metadata for all camera channels of a T4 Sample.

        Args:
          sample: T4 Sample.
          lidar_frame_data_model: Lidar frame data model of the current T4 sample, used to
            compute lidar2cam / lidar2img projections for each camera channel.

        Returns:
          Sequence[ImageFrameDataModel]: Image frame data models of all camera channels present
            in the current T4 sample.
        """

        camera_channel_names = self._extract_camera_channel_names(sample=sample)

        return [
            self._extract_image_frame(
                sample=sample,
                camera_channel_name=camera_channel_name,
                box3d_coordinate_to_ego_pose_matrix=lidar_frame_data_model.box3d_coordinate_to_ego_pose_matrix,
                lidar_frame_ego_pose_to_global_matrix=lidar_frame_data_model.lidar_frame_ego_pose_to_global_matrix,
            )
            for camera_channel_name in camera_channel_names
        ]

    def _extract_image_channel_sweeps(
        self, sample: Sample
    ) -> Sequence[Sequence[ImageFrameDataModel]]:
        """
        Extract multi-sweep image metadata (past camera keyframes, all channels) from a T4
        Sample, for sequence-based models. It walks the annotated samples backwards (keyframe-to-keyframe).

        Args:
          sample: T4 Sample to walk backwards from.

        Returns:
          Sequence[Sequence[ImageFrameDataModel]]: Image sweep data models, ordered from most
            recent to oldest. Each item is the list of image frame data models across all camera
            channels present at that sweep offset.
        """

        image_channel_sweep_data_models = []
        current_sample = sample

        # Camera sweeps are taken from the past only. The future window is lidar only.
        for _ in range(MAX_SWEEPS):
            current_sample = self._previous_annotated_sample(current_sample)
            if current_sample is None:
                break
            self._check_lidar_channel(current_sample)

            current_lidar_sd_record: SampleData = self.t4_devkit_dataset.get(
                SchemaName.SAMPLE_DATA, current_sample.data[self.lidar_channel]
            )
            current_lidar_cs_record = self._sensor_record(current_lidar_sd_record)
            current_box3d_coordinate_to_ego_pose_matrix = convert_quaternion_to_matrix(
                rotation_quaternion=current_lidar_cs_record.rotation,
                translation=current_lidar_cs_record.translation,
                convert_to_float32=False,
            )
            current_lidar_ego_pose_record: EgoPose = self.t4_devkit_dataset.get(
                SchemaName.EGO_POSE, current_lidar_sd_record.ego_pose_token
            )
            current_lidar_frame_ego_pose_to_global_matrix = convert_quaternion_to_matrix(
                rotation_quaternion=current_lidar_ego_pose_record.rotation,
                translation=current_lidar_ego_pose_record.translation,
                convert_to_float32=False,
            )

            camera_channel_names = self._extract_camera_channel_names(sample=current_sample)

            image_channel_sweep_data_models.append(
                [
                    self._extract_image_frame(
                        sample=current_sample,
                        camera_channel_name=camera_channel_name,
                        box3d_coordinate_to_ego_pose_matrix=current_box3d_coordinate_to_ego_pose_matrix,
                        lidar_frame_ego_pose_to_global_matrix=current_lidar_frame_ego_pose_to_global_matrix,
                    )
                    for camera_channel_name in camera_channel_names
                ]
            )
        return image_channel_sweep_data_models

    def _extract_category_mapping(self) -> CategoryMappingDataModel:
        """
        Extract category metadata from a T4 Sample.

        Args:
          sample_index: Sample index.

        Returns:
          CategoryMetaData: Category metadata of the T4 sample.
        """

        category_records = self.t4_devkit_dataset.get_table(SchemaName.CATEGORY)
        if not len(category_records):
            return CategoryMappingDataModel(
                category_names=[],
                category_indices=[],
            )

        # The aliases of the dataset resolve a name that means something else in this corpus
        # under the name the vocabulary reserves for that meaning
        aliases = self.scenario_data.dataset_params.category_aliases
        category_names = []
        category_indices = []
        for category_record in category_records:
            category_names.append(aliases.get(category_record.name, category_record.name))
            category_indices.append(category_record.index)

        return CategoryMappingDataModel(
            category_names=category_names,
            category_indices=category_indices,
        )

    def mask_category_names(self) -> frozenset[str]:
        """
        Raw names of the categories the semantic masks of the scene index, before any alias.

        The database checks the category aliases of a dataset against these names of all its
        scenes, so an alias key that names no category fails instead of renaming nothing.

        Returns:
          frozenset[str]: Raw category names of the category table of the scene.
        """

        category_records = self.t4_devkit_dataset.get_table(SchemaName.CATEGORY)
        return frozenset(category_record.name for category_record in category_records)

    def _compute_boxes3d_lidar_points_num(
        self,
        boxes_3d_data_model: Sequence[Box3DDataModel],
        lidar_frame_data_model: LidarFrameDataModel,
    ) -> Sequence[Box3DDataModel]:
        """
        Regenerate the number of lidar points in each box3d annotation by taking into account the
        gravity center of the box3d.

        Args:
          boxes_3d_data_model: Sequence of Box3DDataModel, which is the data model for the
            3D bounding boxes.
          lidar_frame_data_model: LidarFrameDataModel, which is the data model for the
            lidar frame.

        Returns:
          Sequence[Box3DDataModel]: Sequence of Box3DDataModel with updated number of lidar points.
        """
        if not len(boxes_3d_data_model):
            return []

        # The records carry no class index, the boxes are built for their geometry only
        lidar_bboxes_3d = LidarBBoxes3D.from_numpy(
            bbox_params=np.asarray(
                [box.box3d_params for box in boxes_3d_data_model], dtype=np.float32
            ),
            bbox_labels=np.full(len(boxes_3d_data_model), -1, dtype=np.int32),
            bbox_label_names=[box.box3d_label_name for box in boxes_3d_data_model],
            bbox_num_lidar_points=np.asarray(
                [box.box3d_num_lidar_points for box in boxes_3d_data_model], dtype=np.int32
            ),
            bbox_instance_ids=BaseBBoxes3D.hash_instance_ids(
                [box.box3d_instance_id for box in boxes_3d_data_model]
            ),
            bbox_center_coordinate_type=Box3DCenterCoordinateType.GRAVITY_CENTER,
        )

        points = self._read_points(lidar_frame_data_model)
        lidar_points = torch.tensor(points[:, :3], dtype=torch.float32)  # Only take the x, y, z
        points_in_bboxes_num = lidar_bboxes_3d.count_points_in_bboxes(lidar_points).numpy()

        # Update the number of lidar points in each box3d annotation
        updated_boxes_3d_data_models = []
        for i, boxes_3d in enumerate(boxes_3d_data_model):
            updated_boxes_3d_data_models.append(
                boxes_3d.model_copy(
                    update={
                        Box3DDatasetSchema.BOX3D_NUM_LIDAR_POINTS.name: int(points_in_bboxes_num[i])
                    }
                )
            )
        return updated_boxes_3d_data_models

    def _read_points(
        self, lidar_frame_data_model: LidarFrameDataModel
    ) -> Float32[np.ndarray, "num_points num_features"]:
        """
        Read the points of a lidar frame: from the file of its channel when it has a frame
        index, from the pack when the scene keeps only the pack.

        Args:
          lidar_frame_data_model: Lidar frame, whose path the record stores relative to the
            database root.

        Returns:
          Float32[np.ndarray, "num_points num_features"]: The points with every stored feature.
        """

        lidar_pointcloud_path = str(
            self.database_root_path / lidar_frame_data_model.lidar_pointcloud_relative_path
        )
        t4pack_frame = lidar_frame_data_model.lidar_pointcloud_t4pack_frame
        return read_lidar_points(
            lidar_pointcloud_path,
            self.lidar_pointcloud_num_features,
            lidar_frame_data_model.lidar_pointcloud_frame_index,
            None if os.path.isfile(lidar_pointcloud_path) else t4pack_frame,
        )

    def _sample_data_chain(self, sample_data_token: str) -> Sequence[SampleData]:
        """
        Every frame of the sensor of one frame, in time order.

        Args:
          sample_data_token: Token of any frame of the sensor.

        Returns:
          Sequence[SampleData]: The frames of the sensor from the first to the last.
        """

        record: SampleData = self.t4_devkit_dataset.get(SchemaName.SAMPLE_DATA, sample_data_token)
        while record.prev:
            record = self.t4_devkit_dataset.get(SchemaName.SAMPLE_DATA, record.prev)
        chain = [record]
        while chain[-1].next:
            chain.append(self.t4_devkit_dataset.get(SchemaName.SAMPLE_DATA, chain[-1].next))
        return chain

    def _lidar_frame_tokens(self) -> Sequence[str]:
        """
        Tokens of every lidar frame of the scene in time order, key frames and the frames between.

        Returns:
          Sequence[str]: Lidar frame tokens, none for a scene without samples.
        """

        samples = self._annotated_samples()
        if not samples:
            return []
        first_sample = samples[0]
        self._check_lidar_channel(first_sample)
        return [
            record.token
            for record in self._sample_data_chain(first_sample.data[self.lidar_channel])
        ]

    def extract_t4_frame_record(
        self, lidar_frame_token: str, frame_index: int, scored: bool
    ) -> T4SampleRecord:
        """
        Record of one lidar frame of a scene that serves its non-key frames.

        Args:
          lidar_frame_token: Token of the lidar frame.
          frame_index: Index of the frame in the records of the scene.
          scored: Whether a key frame keeps its annotations. A key frame off the sampling steps
            is served like the frames between key frames.

        Returns:
          T4SampleRecord: The sample record of a scored key frame, else the non-key frame record.
            Every record is stamped with the time of its lidar frame, so the stream runs on one
            clock.
        """

        sd_record: SampleData = self.t4_devkit_dataset.get(
            SchemaName.SAMPLE_DATA, lidar_frame_token
        )
        if not (sd_record.is_key_frame and scored):
            return self.extract_t4_non_key_frame_record(sd_record, frame_index)
        sample: Sample = self.t4_devkit_dataset.get(SchemaName.SAMPLE, sd_record.sample_token)
        record = self.extract_t4_sample_record(sample, frame_index)
        return record.model_copy(
            update={
                "frame_basic_metadata": record.frame_basic_metadata.model_copy(
                    update={"timestamp_seconds": microseconds2seconds(sd_record.timestamp)}
                )
            }
        )

    def extract_t4_non_key_frame_record(
        self, sd_record: SampleData, frame_index: int
    ) -> T4SampleRecord:
        """
        Record of a lidar frame between key frames, or of a key frame off the sampling steps,
        without boxes, camera frames and semantic mask.

        Args:
          sd_record: Lidar frame.
          frame_index: Index of the frame in the records of the scene.

        Returns:
          T4SampleRecord: Record of the frame.
        """

        frame_basic_metadata = self._extract_frame_basic_metadata(
            frame_id=sd_record.token,
            frame_index=frame_index,
            timestamp=sd_record.timestamp,
            scene_token=self.t4_devkit_dataset.sample[0].scene_token,
        )
        lidar_frame_data_model = self._lidar_frame_data_model(
            sd_record.token,
            self.t4_devkit_dataset.get_sample_data_path(sample_data_token=sd_record.token),
        ).model_copy(
            update={"lidar_keyframe": False, "lidar_pointcloud_semantic_mask_relative_path": None}
        )
        return T4SampleRecord(
            frame_basic_metadata=frame_basic_metadata,
            lidar_frame_data_models=self._extract_lidar_window(lidar_frame_data_model),
            lidar_source_data_models=self._extract_lidar_sources(),
            image_frame_data_models=[],
            category_mapping_data_model=self._extract_category_mapping(),
            boxes_3d_data_model=[],
        )

    def extract_t4_sample_record(self, sample: Sample, sample_index: int) -> T4SampleRecord:
        """
        Extract T4 sample record from a T4Dataset.

        Args:
          sample: Sample.
          sample_index: Sample index.
        Returns:
          T4SampleRecord: T4 sample record.
        """

        self._check_lidar_channel(sample)

        # 1) Extract basic information from the T4Dataset
        frame_basic_metadata = self._extract_sample_basic_metadata(
            sample=sample, sample_index=sample_index
        )

        # 2) Extract lidar information from the T4Dataset
        lidar_frame_data_model, box3d = self._extract_lidar_frame(sample=sample)

        # 3) Extract boxes 3D annotations and process them with the pipeline
        boxes_3d_data_model = self._extract_boxes_3d_annotations(
            sample=sample, boxes_3d=box3d, lidar_frame_data_model=lidar_frame_data_model
        )

        # 4) Extract the lidar sweeps recorded on either side of the sample
        lidar_frame_data_models = self._extract_lidar_window(lidar_frame_data_model)

        # 4) Extract lidar sources information from the T4Dataset
        lidar_source_data_models = self._extract_lidar_sources()

        # 5) Extract image frames information from the T4Dataset
        image_channel_frame_data_models = self._extract_image_channel_frames(
            sample=sample, lidar_frame_data_model=lidar_frame_data_model
        )
        image_channel_sweep_data_models = self._extract_image_channel_sweeps(sample=sample)

        # Concat image channel frame data models and image channel sweep data models
        image_frame_data_models = [
            image_channel_frame_data_models
        ] + image_channel_sweep_data_models

        # 6) Extract category information from the T4Dataset
        category_mapping_data_model = self._extract_category_mapping()

        return T4SampleRecord(
            frame_basic_metadata=frame_basic_metadata,
            lidar_frame_data_models=lidar_frame_data_models,
            lidar_source_data_models=lidar_source_data_models,
            image_frame_data_models=image_frame_data_models,
            category_mapping_data_model=category_mapping_data_model,
            boxes_3d_data_model=boxes_3d_data_model,
        )
