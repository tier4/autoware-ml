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

"""Agent tracks of the Argoverse 2 records, read from the tracks file of every scenario."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import torch

from autoware_ml.databases.argoverse2.av2_motion_reader import AV2MotionReader
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.motion import MotionDataModel
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.dataclasses.batch.motion import AgentTracksSample
from autoware_ml.datamodule.common.motion import AgentTracksSource, TrackWindow

# Largest deviation of the task period from a whole number of source periods, relative
STRIDE_TOLERANCE = 1e-6


class Argoverse2AgentTracks(AgentTracksSource):
    """
    Read the agent tracks of a scenario from its tracks file, every step the window needs.

    The file records every agent at the source period around the current step of the record.
    The window takes every n-th of those steps, n the task period over the source period, so
    the task period has to be a whole number of source periods. A window step outside the
    scenario is invalid. The tracks stay in the city frame, the focal agent first.
    """

    COLUMNS = (
        DatasetTableSchema.SCENARIO_ID.name,
        DatasetTableSchema.TIMESTAMP_SECONDS.name,
        DatasetTableSchema.MOTION.name,
    )

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        window: TrackWindow,
    ) -> None:
        """
        Keep the motion column of the records.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          window: Steps of the tracks around the current one.
        """
        super().__init__(database_root_path, dataset_records_dataframe, window)
        self._motion: pl.Series = dataset_records_dataframe[DatasetTableSchema.MOTION.name]

    def read(self, idx: int, taxonomy: LabelTaxonomy) -> AgentTracksSample:
        """
        Read the tracks of the scenario of one record over the window.

        Args:
          idx: Index of the record.
          taxonomy: Taxonomy the object types of the scenario are resolved with.

        Returns:
          AgentTracksSample: The tracks over the window.

        Raises:
          ValueError: If the task period is not a whole number of source periods.
        """
        motion = MotionDataModel.load_from_dictionary(self._motion[idx])
        tracks_path = Path(self.database_root_path) / motion.tracks_relative_path
        source = AV2MotionReader(tracks_path).read_agent_tracks(taxonomy, motion.current_step_index)
        stride = round(self.window.step_seconds / source.step_seconds)
        if stride < 1 or abs(stride * source.step_seconds - self.window.step_seconds) > (
            STRIDE_TOLERANCE * self.window.step_seconds
        ):
            raise ValueError(
                f"step_seconds={self.window.step_seconds} is not a whole number of the "
                f"{source.step_seconds} s steps of {tracks_path}."
            )
        steps = source.current_step_index + stride * torch.arange(
            -self.window.past_steps, self.window.future_steps + 1
        )
        inside = (steps >= 0) & (steps < source.num_steps)
        picked = steps.clamp(0, source.num_steps - 1)
        valid = source.valid[:, picked] & inside
        return source._replace(
            positions=torch.where(valid[..., None], source.positions[:, picked], 0.0),
            headings=torch.where(valid, source.headings[:, picked], 0.0),
            velocities=torch.where(valid[..., None], source.velocities[:, picked], 0.0),
            valid=valid,
            current_step_index=self.window.current_step_index,
            step_seconds=self.window.step_seconds,
        )
