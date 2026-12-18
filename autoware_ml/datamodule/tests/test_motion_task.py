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

"""Tests for the motion task serving the agent tracks of any dataset."""

from __future__ import annotations

from functools import partial
import unittest

import polars as pl
import torch

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.dataclasses.batch.motion import AgentTracksSample
from autoware_ml.datamodule.common.motion import AgentTracksSource, MotionTask, TrackWindow
from autoware_ml.types.motion import AgentRole

TAXONOMY = LabelTaxonomy(LabelVocabulary({"car": "car"}), ["car"], {"car": "car"}, -1)
RECORDS = pl.DataFrame({DatasetTableSchema.SCENARIO_ID.name: ["a", "b"], "other": [1, 2]})


class _StaticTracks(AgentTracksSource):
    """One car standing at the record index along x, over the window or a fixed one."""

    COLUMNS = (DatasetTableSchema.SCENARIO_ID.name,)

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        taxonomy: LabelTaxonomy,
        window: TrackWindow,
        served: TrackWindow | None = None,
    ) -> None:
        super().__init__(database_root_path, dataset_records_dataframe, taxonomy, window)
        self.served = served or self.window

    def hash_repr(self) -> str:
        return f"{type(self).__name__}(served={self.served})"

    def read(self, idx: int) -> AgentTracksSample:
        num_steps = self.served.num_steps
        positions = torch.zeros((1, num_steps, 3))
        positions[..., 0] = float(idx)
        return AgentTracksSample(
            positions=positions,
            headings=torch.zeros((1, num_steps)),
            velocities=torch.zeros((1, num_steps, 2)),
            valid=torch.ones((1, num_steps), dtype=torch.bool),
            agent_types=torch.tensor([self.taxonomy.class_index("car")]),
            agent_roles=torch.tensor([AgentRole.SCORED]),
            track_ids=["car"],
            current_step_index=self.served.current_step_index,
            step_seconds=self.served.step_seconds,
            ignore_index=self.taxonomy.ignore_index,
        )


def _task(
    source=_StaticTracks, past_steps: int = 1, future_steps: int = 2, step_seconds: float = 0.5
) -> MotionTask:
    """Motion task over the records with a window of 0.5 s steps by default."""
    return MotionTask(
        "/unused",
        RECORDS,
        taxonomy=TAXONOMY,
        past_steps=past_steps,
        future_steps=future_steps,
        step_seconds=step_seconds,
        source=source,
    )


class TestMotionTask(unittest.TestCase):
    def test_the_task_serves_the_tracks_of_its_source(self) -> None:
        """
        Input: a task of 1 past and 2 future steps over a source of one car per record.
        Expected: the sample of a record holds the tracks of the source over the window, the
          records keep the columns the source reads, and the settings name the source.
        """
        task = _task()
        agents = task.get_data_sample(1).motion_gt_sample.agents
        self.assertEqual(task.window, TrackWindow(1, 2, 0.5))
        self.assertEqual((agents.num_steps, agents.current_step_index), (4, 1))
        self.assertEqual(agents.positions[0, :, 0].tolist(), [1.0] * 4)
        self.assertEqual(task.dataset_records_dataframe.columns, list(_StaticTracks.COLUMNS))
        self.assertIn("_StaticTracks(served=", task.hash_repr())

    def test_a_window_out_of_range_is_rejected(self) -> None:
        """
        Input: windows with negative past steps, without future steps, and with a zero period.
        Expected: ValueError, a track needs a current step, a future and a positive period.
        """
        with self.assertRaisesRegex(ValueError, "no negative past, a future"):
            _task(past_steps=-1)
        with self.assertRaisesRegex(ValueError, "no negative past, a future"):
            _task(future_steps=0)
        with self.assertRaisesRegex(ValueError, "no negative past, a future"):
            _task(step_seconds=0.0)

    def test_tracks_over_another_window_are_rejected(self) -> None:
        """
        Input: a source serving 3 future steps to a task of 2.
        Expected: ValueError naming both windows, a source must serve the window of its task.
        """
        task = _task(partial(_StaticTracks, served=TrackWindow(1, 3, 0.5)))
        with self.assertRaisesRegex(ValueError, r"\(5, 1, 0.5\).*\(4, 1, 0.5\)"):
            task.get_data_sample(0)

    def test_a_source_without_its_columns_is_rejected(self) -> None:
        """
        Input: records without the scenario column the source reads.
        Expected: ValueError naming the missing column.
        """
        with self.assertRaisesRegex(ValueError, "missing \\['scenario_id'\\]"):
            MotionTask(
                "/unused",
                RECORDS.drop(DatasetTableSchema.SCENARIO_ID.name),
                taxonomy=TAXONOMY,
                past_steps=0,
                future_steps=1,
                step_seconds=0.5,
                source=_StaticTracks,
            )


if __name__ == "__main__":
    unittest.main()
