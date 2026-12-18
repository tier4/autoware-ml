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

"""Dataset task serving the agent tracks of every record over a window of steps."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, NamedTuple

import polars as pl

from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.dataclasses.batch.motion import AgentTracksSample, MotionGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask


class TrackWindow(NamedTuple):
    """Steps of the agent tracks around the current one, at a fixed period."""

    # Number of observed steps before the current one
    past_steps: int
    # Number of steps after the current one
    future_steps: int
    # Period between two steps in seconds
    step_seconds: float

    @property
    def num_steps(self) -> int:
        """Number of steps of the window, the current one included."""
        return self.past_steps + 1 + self.future_steps

    @property
    def current_step_index(self) -> int:
        """Index of the current step inside the window."""
        return self.past_steps


class AgentTracksSource:
    """
    Agent tracks of the records of one dataset, read the way the dataset stores them.

    A dataset that serves the motion task provides a source, and the motion task builds it on
    the records it reads. The source resolves the agent types with the taxonomy of the task and
    returns the tracks over the window of the task. A source overrides read.
    """

    # Columns of the records the source reads
    COLUMNS: ClassVar[tuple[str, ...]]

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        taxonomy: LabelTaxonomy,
        window: TrackWindow,
    ) -> None:
        """
        Initialize the source on the records.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          taxonomy: Taxonomy the agent types are resolved with.
          window: Steps of the tracks around the current one.

        Raises:
          ValueError: If a column the source reads is missing.
        """
        missing = [
            column for column in self.COLUMNS if column not in dataset_records_dataframe.columns
        ]
        if missing:
            raise ValueError(
                f"{type(self).__name__} needs the columns {list(self.COLUMNS)}, missing {missing}."
            )
        self.database_root_path = database_root_path
        self.taxonomy = taxonomy
        self.window = window

    def hash_repr(self) -> str:
        """
        Canonical text of the source settings.

        Returns:
          str: The source name, a source with settings adds them.
        """
        return f"{type(self).__name__}()"

    def read(self, idx: int) -> AgentTracksSample:
        """
        Read the agent tracks of one record over the window.

        Args:
          idx: Index of the record.

        Returns:
          AgentTracksSample: The tracks, ``window.num_steps`` steps whose current one lies at
            ``window.current_step_index``, ``window.step_seconds`` apart.
        """
        raise NotImplementedError(f"{type(self).__name__} does not read agent tracks.")


class MotionTask(BaseDatasetTask):
    """
    Read the agent tracks of every record over a window of steps, from any dataset.

    The task names what a motion model learns from: the tracks of the agents of a record, a
    number of past and future steps around the current one at a fixed period, typed by a
    taxonomy. The dataset provides the source reading the tracks the way it stores them.
    """

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        *,
        taxonomy: LabelTaxonomy,
        past_steps: int,
        future_steps: int,
        step_seconds: float,
        source: Callable[..., AgentTracksSource],
    ) -> None:
        """
        Initialize the task and the source of its tracks.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          taxonomy: Taxonomy the agent types are resolved with.
          past_steps: Number of observed steps before the current one.
          future_steps: Number of steps after the current one.
          step_seconds: Period between two steps in seconds.
          source: Builds the source of the tracks from the database root, the records, the
            taxonomy and the window, given by the dataset.

        Raises:
          ValueError: If a step count or the period is out of range.
        """
        if past_steps < 0 or future_steps < 1 or step_seconds <= 0:
            raise ValueError(
                f"The tracks need no negative past, a future and a positive period, got "
                f"past_steps={past_steps}, future_steps={future_steps}, "
                f"step_seconds={step_seconds}."
            )
        self.taxonomy: LabelTaxonomy = taxonomy
        self.window: TrackWindow = TrackWindow(past_steps, future_steps, step_seconds)
        self.source: AgentTracksSource = source(
            database_root_path=database_root_path,
            dataset_records_dataframe=dataset_records_dataframe,
            taxonomy=taxonomy,
            window=self.window,
        )
        super().__init__(database_root_path, dataset_records_dataframe)

    def hash_repr(self) -> str:
        """
        Canonical text of the task settings.

        Returns:
          str: The taxonomy, the window and the source settings.
        """
        return (
            f"{type(self).__name__}(taxonomy={self.taxonomy}, "
            f"past_steps={self.window.past_steps}, future_steps={self.window.future_steps}, "
            f"step_seconds={self.window.step_seconds}, source={self.source.hash_repr()})"
        )

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the columns the source reads.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with the columns of the source.
        """
        return dataset_records_dataframe.select(list(self.source.COLUMNS))

    def get_data_sample(self, idx: int) -> ModelGTSample:
        """
        Read the agent tracks of one record.

        Args:
          idx: Index of the record.

        Returns:
          ModelGTSample: Sample holding the agent tracks of the record.

        Raises:
          ValueError: If the source returns tracks over another window.
        """
        agents = self.source.read(idx)
        served = (agents.num_steps, agents.current_step_index, agents.step_seconds)
        expected = (
            self.window.num_steps,
            self.window.current_step_index,
            self.window.step_seconds,
        )
        if served != expected:
            raise ValueError(
                f"{self.source.hash_repr()} served (steps, current step, period) {served} for "
                f"record {idx}, the task window is {expected}."
            )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            motion_gt_sample=MotionGTSample(agents=agents),
        )
