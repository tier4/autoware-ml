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

"""Dataset of the Argoverse 2 motion forecasting scenarios."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from types import MappingProxyType

import polars as pl
import torch

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.motion import (
    MotionDataModel,
    MotionDatasetSchema,
)
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.batch.motion import MotionSourceSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.datamodule.base_dataset import BaseDataset
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.types.dataset import DatasetFormat
from autoware_ml.types.tasks import TaskType

logger = logging.getLogger(__name__)


class Argoverse2Dataset(BaseDataset):
    """
    Dataset serving the scenarios of an Argoverse 2 motion database, one sample per record.

    A record names the files of its scenario relative to the database root. The motion task
    reads the agent tracks of a scenario with the Argoverse 2 track source, and the dataset
    joins the files onto its own root into a MotionSourceSample, from which the loading
    transforms of the pipeline read the vector map. The samples carry no sensor data and no
    box or mask annotations.
    """

    _SERVED_COLUMNS = (
        DatasetTableSchema.SCENARIO_ID.name,
        DatasetTableSchema.TIMESTAMP_SECONDS.name,
        DatasetTableSchema.MOTION.name,
    )

    def __init__(
        self,
        database_root_path: str,
        *,
        dataset_tasks: Mapping[TaskType | str, Callable[..., BaseDatasetTask]],
        transforms: TransformsCompose | None,
        dataset_records_dataframe: pl.DataFrame | None = None,
    ) -> None:
        """
        Initialize the dataset.

        The records are given here only when the dataset serves one corpus directly, without a
        datamodule. The datamodule binds the declared dataset to the records of its source.

        Args:
          database_root_path: Root directory of the database the dataset reads.
          dataset_tasks: Factory of every task dataset, mapped by task type name. The scenarios
            serve the motion task only.
          transforms: Transforms applied to every sample, such as the map loading transform.
          dataset_records_dataframe: Records of the corpus. None until bound to records.

        Raises:
          ValueError: If a task other than the motion task is configured.
        """

        task_builders = {TaskType(key): build_task for key, build_task in dataset_tasks.items()}
        unserved = sorted(str(task) for task in task_builders if task is not TaskType.MOTION)
        if unserved:
            raise ValueError(f"Argoverse 2 scenarios serve the motion task only, got {unserved}.")
        super().__init__(
            database_root_path=database_root_path,
            dataset_records_dataframe=None,
            transforms=transforms,
            det3d_supervised=False,
            seg3d_supervised=False,
        )
        self.task_builders: MappingProxyType[TaskType, Callable[..., BaseDatasetTask]] = (
            MappingProxyType(task_builders)
        )
        if dataset_records_dataframe is not None:
            self._serve_records(dataset_records_dataframe)
        logger.info(
            f"Initialized {self.__class__.__name__} with task datasets "
            f"{list(self.task_builders.keys())} and transforms: {self.transforms}"
        )

    def _serve_records(self, dataset_records_dataframe: pl.DataFrame) -> None:
        """
        Keep the columns of the records the samples are built from and build the task datasets.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Raises:
          ValueError: If a record carries no Argoverse 2 scenario, so the table was not built
            by an Argoverse 2 motion database.
        """

        records = dataset_records_dataframe.select(self._SERVED_COLUMNS)
        dataset_format = pl.col(DatasetTableSchema.MOTION.name).struct.field(
            MotionDatasetSchema.dataset_format.name
        )
        # A null struct may be read back as a struct of null fields, so a null format also
        # marks a record without a scenario
        num_other = records.select(
            (dataset_format.is_null() | (dataset_format != DatasetFormat.AV2.value)).sum()
        ).item()
        if num_other:
            raise ValueError(
                f"{num_other} of {len(records)} records carry no Argoverse 2 scenario, the "
                "record table was not built by an Argoverse 2 motion database."
            )
        self.dataset_records_dataframe = records
        self.dataset_tasks = MappingProxyType(
            {
                task_type: build_task(
                    database_root_path=str(self.database_root_path),
                    dataset_records_dataframe=records,
                )
                for task_type, build_task in self.task_builders.items()
            }
        )

    def get_data_sample(self, index: int) -> ModelGTSample:
        """
        Build the sample of one scenario before the transform pipeline.

        Args:
          index: Index of the record.

        Returns:
          ModelGTSample: The sample naming the source of its scenario, with the agent tracks of
            the motion task when it is configured, every sensor and box field absent.
        """

        row = self.dataset_records_dataframe.row(index, named=True)
        scenario_id = row[DatasetTableSchema.SCENARIO_ID.name]
        timestamp_seconds = row[DatasetTableSchema.TIMESTAMP_SECONDS.name]
        motion = MotionDataModel.load_from_dictionary(row[DatasetTableSchema.MOTION.name])
        # The record validator sets both paths for an Argoverse 2 scenario, the only format served
        source = MotionSourceSample(
            dataset_format=motion.dataset_format,
            tracks_path=str(self.database_root_path / motion.tracks_relative_path),
            map_path=str(self.database_root_path / motion.map_relative_path),
            scenario_key=motion.scenario_key,
            focal_track_id=motion.focal_track_id,
            first_step_index=motion.first_step_index,
            current_step_index=motion.current_step_index,
            num_steps=motion.num_steps,
            step_seconds=motion.step_seconds,
            num_tracks=motion.num_tracks,
        )
        motion_task = self.dataset_tasks.get(TaskType.MOTION)
        # The tracks are served in the frame of their source, so the frame of the sample is
        # the global frame itself. Every scenario is annotated, a key frame.
        frame_meta = FrameMetaSample(
            ego2global=torch.eye(4, dtype=torch.float32),
            key_frame=True,
            scene_token=scenario_id,
            timestamp=timestamp_seconds,
            lanelet_map_path=None,
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            frame_meta=frame_meta,
            motion_source_sample=source,
            motion_gt_sample=(
                motion_task.get_data_sample(index).motion_gt_sample
                if motion_task is not None
                else None
            ),
        )
