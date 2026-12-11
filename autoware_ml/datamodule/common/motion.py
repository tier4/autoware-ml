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

"""Dataset task reading the agent tracks of a record from the boxes of the later records."""

import logging
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from jaxtyping import Bool, Float, Float64, Int64
import polars as pl
import torch
from torch import Tensor

from autoware_ml.databases.schemas.box3d_schemas import Box3DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.dataclasses.batch.motion import AgentStates, AgentTracksSample, MotionGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.datamodule.common.detection3d import box_instance_ids, flatten_box_fields
from autoware_ml.geometry.bbox_3d.physical import zero_unannotated_velocity
from autoware_ml.types.geometry import Box3DFieldIndex
from autoware_ml.types.motion import AgentRole

logger = logging.getLogger(__name__)


class SceneTimeline:
    """
    Time line of the records of every scenario: the frame of every record and the key frame
    serving every future step of it.

    The record at a future step is the key frame of the same scenario closest to the step time,
    within the tolerance. Only key frames carry boxes, so a lidar frame between them never serves
    a step.
    """

    def __init__(
        self,
        records: pl.DataFrame,
        *,
        agent_steps: int,
        step_seconds: float,
        time_tolerance_seconds: float,
        sparse_key_frames: bool,
    ) -> None:
        """
        Index the poses and the future key frames of the records.

        Args:
          records: Records with their scenario, timestamp and lidar frames.
          agent_steps: Number of future steps.
          step_seconds: Time between two steps.
          time_tolerance_seconds: Largest gap between a step time and the record serving it.
          sparse_key_frames: Accept scenarios whose key frames come less often than the steps.

        Raises:
          ValueError: If a setting is out of range, no scenario holds two key frames, or the key
            frames of a scenario come less often than the steps and ``sparse_key_frames`` is off.
        """
        if agent_steps < 1 or step_seconds <= 0:
            raise ValueError(
                f"Futures need positive horizons and steps, got agent_steps={agent_steps}, "
                f"step_seconds={step_seconds}."
            )
        if not 0 < time_tolerance_seconds < step_seconds / 2:
            raise ValueError(
                f"time_tolerance_seconds={time_tolerance_seconds} must be positive and below "
                "half a step, so one record never serves two steps."
            )
        intervals = self._key_frame_intervals(records)
        if len(records) and not intervals:
            raise ValueError("No scenario of the records holds two key frames to build futures.")
        sparse = {
            scenario: interval
            for scenario, interval in intervals.items()
            if interval > step_seconds + time_tolerance_seconds
        }
        if sparse and not sparse_key_frames:
            raise ValueError(
                f"The key frames of scenarios {sorted(sparse)[:5]} come every up to "
                f"{max(sparse.values()):.2f} s, the futures need one every {step_seconds} s."
            )
        self.poses: Float64[np.ndarray, "num_records 4 4"] = DatasetTableSchema.record_poses(
            records
        )
        future_records = self._records_at_offsets(
            records,
            [step * step_seconds for step in range(1, agent_steps + 1)],
            time_tolerance_seconds,
        )
        key_frames = DatasetTableSchema.key_frame_flags(records).to_numpy()
        self._future_records: Int64[np.ndarray, "num_records agent_steps"] = np.where(
            (future_records >= 0) & key_frames[np.maximum(future_records, 0)], future_records, -1
        )

    def future_record(self, idx: int, step: int) -> int | None:
        """
        Key frame serving a future step of a record.

        Args:
          idx: Index of the record.
          step: Future step, from 1 to the number of steps.

        Returns:
          int | None: Index of the key frame, None when no key frame lies within the tolerance.
        """
        record = int(self._future_records[idx, step - 1])
        return record if record >= 0 else None

    def transform_to(self, idx: int, other: int) -> Float64[np.ndarray, "4 4"]:
        """
        Transform from the point cloud frame of another record to the one of a record.

        Args:
          idx: Index of the record whose frame the result maps into.
          other: Index of the record whose frame the result maps from.

        Returns:
          The transform, composed in float64 so the global poses keep their millimeters.
        """
        return np.linalg.inv(self.poses[idx]) @ self.poses[other]

    @staticmethod
    def _key_frame_intervals(records: pl.DataFrame) -> dict[str, float]:
        """
        Median time between consecutive key frames of every scenario.

        Args:
          records: Records with their scenario, timestamp and lidar frames.

        Returns:
          The median gap in seconds of every scenario holding two key frames.
        """
        scenario = DatasetTableSchema.SCENARIO_ID.name
        time = DatasetTableSchema.TIMESTAMP_SECONDS.name
        gaps = (
            records.select(scenario, time)
            .filter(DatasetTableSchema.key_frame_flags(records))
            .sort(scenario, time)
            .with_columns(pl.col(time).diff().over(scenario).alias("gap"))
            .drop_nulls("gap")
            .group_by(scenario)
            .agg(pl.col("gap").median())
        )
        return dict(zip(gaps[scenario].to_list(), gaps["gap"].to_list(), strict=True))

    @staticmethod
    def _records_at_offsets(
        records: pl.DataFrame, offsets: Sequence[float], tolerance: float
    ) -> Int64[np.ndarray, "num_records num_offsets"]:
        """
        Index of the record of the same scenario closest to every record's time plus each offset.

        Args:
          records: Records with their scenario and timestamp.
          offsets: Time offsets in seconds.
          tolerance: Largest gap between the offset time and the matched record.

        Returns:
          One record index per record and offset, -1 where no record lies within the tolerance.
        """
        scenario = DatasetTableSchema.SCENARIO_ID.name
        time = DatasetTableSchema.TIMESTAMP_SECONDS.name
        table = records.select(scenario, time).with_row_index("record")
        candidates = table.rename({"record": "found"}).sort(time)
        columns = []
        for offset in offsets:
            queries = table.with_columns(pl.col(time) + offset).sort(time)
            found = queries.join_asof(
                candidates,
                on=time,
                by=scenario,
                strategy="nearest",
                tolerance=tolerance,
                # Both sides are sorted by time above
                check_sortedness=False,
            )
            columns.append(found.sort("record")["found"].fill_null(-1).to_numpy().astype(np.int64))
        return np.stack(columns, axis=1)


class RecordBoxes(NamedTuple):
    """The boxes of one record, as the agent tracks read them."""

    # (N, ), hashed instance token of every box
    instance_ids: Int64[np.ndarray, " num_boxes"]
    # Instance token of every box
    track_ids: list[str]
    # Fine label name of every box
    label_names: list[str]
    # (N, ...), center, heading and planar velocity of every box, an unannotated velocity zero
    states: AgentStates
    # (N, 3), length, width and height of every box in meters
    sizes: Float[Tensor, "num_boxes 3"]


class BoxStateTable:
    """Identity, label, state and size of every box, flattened over the records."""

    def __init__(self, records: pl.DataFrame) -> None:
        """
        Flatten the boxes of the records.

        Args:
          records: Records with their boxes.
        """
        instance_id = Box3DDatasetSchema.BOX3D_INSTANCE_ID.name
        label_name = Box3DDatasetSchema.BOX3D_LABEL_NAME.name
        params = Box3DDatasetSchema.BOX3D_PARAMS.name
        offsets, fields = flatten_box_fields(records, [instance_id, label_name, params])
        box_params = torch.from_numpy(
            np.array(fields[params].to_numpy(), dtype=np.float32).reshape(-1, len(Box3DFieldIndex))
        )
        zero_unannotated_velocity(box_params)
        self._offsets: Int64[np.ndarray, " num_offsets"] = offsets
        self._instance_ids: Int64[np.ndarray, " num_boxes"] = box_instance_ids(fields[instance_id])
        self._track_ids: pl.Series = fields[instance_id]
        self._label_names: pl.Series = fields[label_name]
        self._states: AgentStates = AgentStates(
            positions=box_params[:, Box3DFieldIndex.X : Box3DFieldIndex.Z + 1].contiguous(),
            headings=box_params[:, Box3DFieldIndex.YAW].contiguous(),
            velocities=box_params[
                :, Box3DFieldIndex.VELOCITY_X : Box3DFieldIndex.VELOCITY_Y + 1
            ].contiguous(),
        )
        self._sizes: Float[Tensor, "num_boxes 3"] = box_params[
            :, Box3DFieldIndex.LENGTH : Box3DFieldIndex.HEIGHT + 1
        ].contiguous()

    def boxes_of(self, idx: int) -> RecordBoxes:
        """
        The boxes of one record, in the order of the record.

        Args:
          idx: Index of the record.

        Returns:
          RecordBoxes: The identity, the label, the state and the size of every box.
        """
        begin, end = int(self._offsets[idx]), int(self._offsets[idx + 1])
        return RecordBoxes(
            instance_ids=self._instance_ids[begin:end],
            track_ids=self._track_ids.slice(begin, end - begin).to_list(),
            label_names=self._label_names.slice(begin, end - begin).to_list(),
            states=self._states_at(slice(begin, end)),
            sizes=self._sizes[begin:end],
        )

    def matched_states(
        self, idx: int, instance_ids: Int64[np.ndarray, " num_agents"]
    ) -> tuple[Bool[np.ndarray, " num_agents"], AgentStates]:
        """
        States of the boxes of a record that carry the given identities.

        Args:
          idx: Index of the record.
          instance_ids: Hashed instance tokens to look up.

        Returns:
          tuple: Whether every identity has a box in the record, and the state of the box of
            every found identity, in the order of the identities.
        """
        begin, end = int(self._offsets[idx]), int(self._offsets[idx + 1])
        found, rows = self._match(instance_ids, self._instance_ids[begin:end])
        return found, self._states_at(torch.from_numpy(begin + rows))

    def _states_at(self, rows: slice | Int64[Tensor, " num_rows"]) -> AgentStates:
        """States of some flat boxes."""
        return AgentStates(*(field[rows] for field in self._states))

    @staticmethod
    def _match(
        queries: Int64[np.ndarray, " num_queries"],
        candidates: Int64[np.ndarray, " num_candidates"],
    ) -> tuple[Bool[np.ndarray, " num_queries"], Int64[np.ndarray, " num_found"]]:
        """
        Find every query identity among the candidates.

        Args:
          queries: Identities to look up.
          candidates: Identities to search.

        Returns:
          tuple: Whether every query was found, and the candidate row of every found query.
        """
        if len(candidates) == 0:
            return np.zeros(len(queries), dtype=bool), np.zeros(0, dtype=np.int64)
        order = np.argsort(candidates)
        positions = np.clip(np.searchsorted(candidates[order], queries), 0, len(candidates) - 1)
        found = candidates[order][positions] == queries
        return found, order[positions[found]]


class MotionTask(BaseDatasetTask):
    """Read the tracks of the annotated agents of a record from the later records.

    Every box of the record is an agent. Its track starts at the record (step 0, the current
    step) and follows it over the future steps, read from the key frames the SceneTimeline
    picks. A step without such a key frame, or an agent missing from it, is invalid. The tracks
    are expressed in the frame of the current record's point cloud. A T4Dataset scene has no
    focal agent, so every agent is scored.

    The agents come in the order of the boxes of the record, so a reader of the records can
    index them by box. The box filters of a pipeline drop boxes but keep the tracks, so after
    the pipeline the agents and the boxes match by identity: a track id is the instance token
    of its box, whose hash is the instance id of the box.
    """

    COLUMNS = (
        DatasetTableSchema.SCENARIO_ID.name,
        DatasetTableSchema.TIMESTAMP_SECONDS.name,
        DatasetTableSchema.BOXES_3D.name,
        DatasetTableSchema.LIDAR_FRAMES.name,
    )

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        *,
        taxonomy: LabelTaxonomy,
        agent_steps: int,
        step_seconds: float,
        time_tolerance_seconds: float,
        max_speed: float,
        sparse_key_frames: bool,
    ) -> None:
        """
        Initialize the task and index the future records of every record.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          taxonomy: Taxonomy that maps the fine label name of a box to the agent type.
          agent_steps: Number of future steps of the agent tracks.
          step_seconds: Time between two steps.
          time_tolerance_seconds: Largest gap between a step time and the record serving it.
          max_speed: Largest plausible agent speed in m/s. A future position farther from the
            previous known one ends the track there: the instance id then names another
            object, a pseudo label id switch.
          sparse_key_frames: Accept scenarios whose key frames come less often than the steps,
            such as human labelled 1 Hz scenes read with 0.5 s steps for an evaluation. A step
            without a key frame stays invalid. Without it such scenarios are refused, so a
            training never meets futures with regular holes.

        Raises:
          ValueError: If a setting is out of range, or the key frames come less often than the
            steps and ``sparse_key_frames`` is off.
        """
        if max_speed <= 0:
            raise ValueError(f"max_speed must be positive, got {max_speed}.")
        super().__init__(database_root_path, dataset_records_dataframe)
        self.taxonomy: LabelTaxonomy = taxonomy
        self.agent_steps: int = agent_steps
        self.step_seconds: float = step_seconds
        self.time_tolerance_seconds: float = time_tolerance_seconds
        self.max_speed: float = max_speed
        self.sparse_key_frames: bool = sparse_key_frames
        self.timeline: SceneTimeline = SceneTimeline(
            self.dataset_records_dataframe,
            agent_steps=agent_steps,
            step_seconds=step_seconds,
            time_tolerance_seconds=time_tolerance_seconds,
            sparse_key_frames=sparse_key_frames,
        )
        self.boxes: BoxStateTable = BoxStateTable(self.dataset_records_dataframe)

    def hash_repr(self) -> str:
        """
        Canonical text of the task settings.

        Returns:
          str: The taxonomy, the horizon, the step, the tolerance, the speed bound and the
            sparse key frame policy.
        """
        return (
            f"{type(self).__name__}(taxonomy={self.taxonomy}, agent_steps={self.agent_steps}, "
            f"step_seconds={self.step_seconds}, "
            f"time_tolerance_seconds={self.time_tolerance_seconds}, max_speed={self.max_speed}, "
            f"sparse_key_frames={self.sparse_key_frames})"
        )

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the scenario, the time, the boxes and the lidar frames of the records.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with the columns the tracks are built from.

        Raises:
          ValueError: If a column is missing.
        """
        missing = [
            column for column in self.COLUMNS if column not in dataset_records_dataframe.columns
        ]
        if missing:
            raise ValueError(f"{self} needs the columns {list(self.COLUMNS)}, missing {missing}.")
        return dataset_records_dataframe.select(list(self.COLUMNS))

    def get_data_sample(self, idx: int) -> ModelGTSample:
        """
        Build the agent tracks of one record.

        Args:
          idx: Index of the record.

        Returns:
          ModelGTSample: Sample holding the agent tracks of the record.
        """
        current = self.boxes.boxes_of(idx)
        num_agents = len(current.track_ids)
        num_steps = self.agent_steps + 1
        positions = torch.zeros((num_agents, num_steps, 3))
        headings = torch.zeros((num_agents, num_steps))
        velocities = torch.zeros((num_agents, num_steps, 2))
        valid = torch.zeros((num_agents, num_steps), dtype=torch.bool)
        positions[:, 0], headings[:, 0], velocities[:, 0] = current.states
        valid[:, 0] = True
        for step in range(1, num_steps):
            future = self.timeline.future_record(idx, step)
            if future is None:
                continue
            found, states = self.boxes.matched_states(future, current.instance_ids)
            states = states.transform(torch.from_numpy(self.timeline.transform_to(idx, future)))
            found = torch.from_numpy(found)
            positions[found, step], headings[found, step], velocities[found, step] = states
            valid[found, step] = True
        valid[:, 1:] &= self._plausible_steps(
            positions[:, 0], positions[:, 1:], valid[:, 1:], self.max_speed * self.step_seconds
        )
        # An unobserved step carries zeros
        positions[~valid], headings[~valid], velocities[~valid] = 0.0, 0.0, 0.0

        agents = AgentTracksSample(
            positions=positions,
            headings=headings,
            velocities=velocities,
            valid=valid,
            agent_types=torch.tensor(
                [self.taxonomy.class_index(name) for name in current.label_names],
                dtype=torch.int64,
            ),
            agent_roles=torch.full((num_agents,), AgentRole.SCORED, dtype=torch.int64),
            track_ids=current.track_ids,
            current_step_index=0,
            step_seconds=self.step_seconds,
            ignore_index=self.taxonomy.ignore_index,
            sizes=current.sizes.clone(),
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

    @staticmethod
    def _plausible_steps(
        current: Float[Tensor, "num_agents 3"],
        positions: Float[Tensor, "num_agents num_steps 3"],
        valid: Bool[Tensor, "num_agents num_steps"],
        max_step_distance: float,
    ) -> Bool[Tensor, "num_agents num_steps"]:
        """
        Cut every trajectory at its first jump beyond the distance an agent can cover.

        Args:
          current: Current position of every agent ``(A, 3)``.
          positions: Future positions ``(A, T, 3)``.
          valid: Whether a future position is known ``(A, T)``.
          max_step_distance: Largest BEV distance covered in one step.

        Returns:
          The steps before the first implausible jump of every agent ``(A, T)``.
        """
        plausible = torch.ones_like(valid)
        last = current[:, :2].clone()
        last_step = torch.full((len(current),), -1)
        for step in range(valid.shape[1]):
            distance = torch.linalg.norm(positions[:, step, :2] - last, dim=1)
            jump = valid[:, step] & (distance > max_step_distance * (step - last_step))
            plausible[:, step:] &= ~jump[:, None]
            known = valid[:, step] & plausible[:, step]
            last[known] = positions[known, step, :2]
            last_step[known] = step
        return plausible
