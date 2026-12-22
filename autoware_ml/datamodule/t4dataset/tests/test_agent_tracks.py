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

"""Tests for the agent tracks the T4Dataset source reads from the later records of a scene."""

from __future__ import annotations

from functools import partial
import unittest
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from jaxtyping import Float64

from autoware_ml.databases.schemas.box3d_schemas import Box3DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDatasetSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.dataclasses.batch.motion import AgentTracksSample
from autoware_ml.datamodule.common.motion import MotionTask
from autoware_ml.datamodule.t4dataset.agent_tracks import (
    BoxStateTable,
    SceneTimeline,
    T4AgentTracks,
)
from autoware_ml.types.geometry import Box3DFieldIndex
from autoware_ml.types.motion import AgentRole

FRAMES = 21
# Unix time of the first frame, so the step times carry the rounding of real timestamps
EPOCH_SECONDS = 1.7e9
# The scene lies this far along the map x axis, where a float32 pose would lose millimeters
MAP_X = 65000.0
# The walker is a trained class, the parked car a label the taxonomy drops
TAXONOMY = LabelTaxonomy(
    LabelVocabulary({"pedestrian": "pedestrian", "car": "car"}),
    ["pedestrian"],
    {"pedestrian": "pedestrian", "car": None},
    -1,
)


def pose(x: float, yaw: float = 0.0) -> Float64[np.ndarray, "4 4"]:
    """Ego pose at x along the global x axis, heading yaw."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    matrix[0, 3] = x
    return matrix


# Length, width and height of the boxes of every label
SIZES = {"pedestrian": (0.5, 0.6, 1.7), "car": (4.5, 1.8, 1.5)}


class GlobalBox(NamedTuple):
    """An annotated agent at one frame, in the global frame."""

    instance: str
    label: str
    center: tuple[float, float, float]
    yaw: float
    # NaN for a velocity the record does not annotate
    velocity: tuple[float, float]


def scene_agents(frame: int, jump_frame: int | None, walker_id: str) -> list[GlobalBox]:
    """The walker and the parked car at a frame of the scene.

    The walker moves 2 m/s along global y from (MAP_X + 20, 0), heading along global y. With
    ``jump_frame`` its id names an object 100 m farther along x from that frame on. The parked
    car stays at (MAP_X + 30, 5) heading along global x, with no annotated velocity.
    """
    walker_x = MAP_X + 20.0 + (100.0 if jump_frame is not None and frame >= jump_frame else 0.0)
    return [
        GlobalBox(walker_id, "pedestrian", (walker_x, 0.2 * frame, 0.0), np.pi / 2, (0.0, 2.0)),
        GlobalBox("car", "car", (MAP_X + 30.0, 5.0, 0.0), 0.0, (np.nan, np.nan)),
    ]


def box(agent: GlobalBox, sensor: Float64[np.ndarray, "4 4"]) -> dict[str, object]:
    """Box record of an agent in the frame of the lidar whose global pose is given."""
    to_frame = np.linalg.inv(sensor)
    params = np.zeros(len(Box3DFieldIndex), dtype=np.float32)
    params[Box3DFieldIndex.X : Box3DFieldIndex.Z + 1] = (to_frame @ np.append(agent.center, 1.0))[
        :3
    ]
    params[Box3DFieldIndex.LENGTH : Box3DFieldIndex.HEIGHT + 1] = SIZES[agent.label]
    params[Box3DFieldIndex.YAW] = agent.yaw - np.arctan2(sensor[1, 0], sensor[0, 0])
    params[Box3DFieldIndex.VELOCITY_X : Box3DFieldIndex.VELOCITY_Y + 1] = to_frame[:2, :2] @ (
        agent.velocity
    )
    return {
        Box3DDatasetSchema.BOX3D_PARAMS.name: params,
        Box3DDatasetSchema.BOX3D_INSTANCE_ID.name: agent.instance,
        Box3DDatasetSchema.BOX3D_LABEL_NAME.name: agent.label,
    }


def record(
    frame: int,
    ego: Float64[np.ndarray, "4 4"],
    mounting: Float64[np.ndarray, "4 4"],
    boxes: list[dict[str, object]],
    key_frame: bool,
) -> dict[str, object]:
    """Record of a 10 Hz frame of the scene, its lidar mounted at the given pose of the ego."""
    return {
        DatasetTableSchema.SCENARIO_ID.name: "scene",
        DatasetTableSchema.TIMESTAMP_SECONDS.name: EPOCH_SECONDS + 0.1 * frame,
        DatasetTableSchema.BOXES_3D.name: boxes,
        DatasetTableSchema.LIDAR_FRAMES.name: [
            {
                LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix.name: ego.astype(
                    np.float32
                ),
                LidarFrameDatasetSchema.lidar_sensor_to_ego_pose_matrix.name: mounting.astype(
                    np.float32
                ),
                LidarFrameDatasetSchema.lidar_keyframe.name: key_frame,
            }
        ],
    }


def assemble(rows: list[dict[str, object]]) -> pl.DataFrame:
    """Records with the column types of the database."""
    ego_pose = LidarFrameDatasetSchema.lidar_frame_ego_pose_to_global_matrix
    mounting = LidarFrameDatasetSchema.lidar_sensor_to_ego_pose_matrix
    lidar_frame = {
        ego_pose.name: ego_pose.dtype,
        mounting.name: mounting.dtype,
        LidarFrameDatasetSchema.lidar_keyframe.name: pl.Boolean,
    }
    box_fields = {
        Box3DDatasetSchema.BOX3D_PARAMS.name: pl.Array(pl.Float32, shape=(len(Box3DFieldIndex),)),
        Box3DDatasetSchema.BOX3D_INSTANCE_ID.name: pl.String,
        Box3DDatasetSchema.BOX3D_LABEL_NAME.name: pl.String,
    }
    return pl.DataFrame(rows).with_columns(
        pl.col(DatasetTableSchema.LIDAR_FRAMES.name).cast(pl.List(pl.Struct(lidar_frame))),
        pl.col(DatasetTableSchema.BOXES_3D.name).cast(pl.List(pl.Struct(box_fields))),
    )


def records(
    jump_frame: int | None = None,
    walker_id: str = "walker",
    key_every: int = 1,
    ego_yaw_rate: float = 0.0,
    mounting: Float64[np.ndarray, "4 4"] | None = None,
) -> pl.DataFrame:
    """A 2 s scene at 10 Hz, the ego driving 10 m/s along x from MAP_X, see scene_agents.

    Every ``key_every``-th frame is a key frame. The ego turns by ``ego_yaw_rate`` per frame.
    The lidar sits at ``mounting`` in the ego frame, the ego origin when None.
    """
    lidar_mounting = np.eye(4) if mounting is None else mounting
    rows = []
    for frame in range(FRAMES):
        ego = pose(MAP_X + 1.0 * frame, ego_yaw_rate * frame)
        sensor = ego @ lidar_mounting
        boxes = [box(agent, sensor) for agent in scene_agents(frame, jump_frame, walker_id)]
        rows.append(record(frame, ego, lidar_mounting, boxes, frame % key_every == 0))
    return assemble(rows)


def task(
    dataframe: pl.DataFrame,
    sparse_key_frames: bool = False,
    *,
    past_steps: int = 0,
    step_seconds: float = 0.5,
    time_tolerance_seconds: float = 0.03,
    max_speed: float = 50.0,
) -> MotionTask:
    """Motion task over the T4Dataset tracks, 2 future steps of 0.5 s by default."""
    return MotionTask(
        "/unused",
        dataframe,
        taxonomy=TAXONOMY,
        past_steps=past_steps,
        future_steps=2,
        step_seconds=step_seconds,
        source=partial(
            T4AgentTracks,
            time_tolerance_seconds=time_tolerance_seconds,
            max_speed=max_speed,
            sparse_key_frames=sparse_key_frames,
        ),
    )


def tracks(dataframe: pl.DataFrame, record: int) -> AgentTracksSample:
    """Agent tracks of one record."""
    return task(dataframe).get_data_sample(record).motion_gt_sample.agents


class TestSceneTimeline(unittest.TestCase):
    def test_a_step_between_sparse_key_frames_has_no_record(self) -> None:
        """
        Input: a 10 Hz scene with a key frame every 1 s, 0.5 s steps, sparse key frames accepted.
        Expected: the 0.5 s step of the first frame lands between key frames and has no record,
          the 1.0 s step is served by frame 10.
        """
        timeline = SceneTimeline(
            records(key_every=10),
            agent_steps=2,
            step_seconds=0.5,
            time_tolerance_seconds=0.03,
            sparse_key_frames=True,
        )
        self.assertIsNone(timeline.future_record(0, 1))
        self.assertEqual(timeline.future_record(0, 2), 10)

    def test_a_key_frame_serves_a_step_next_to_a_closer_frame_without_boxes(self) -> None:
        """
        Input: a key frame every 0.5 s, the key frame of the 0.5 s step 0.02 s late and a frame
          without boxes 0.005 s after the step time, a tolerance of 0.03 s.
        Expected: the late key frame serves the 0.5 s step, the closer frame without boxes never
          does.
        """
        time = DatasetTableSchema.TIMESTAMP_SECONDS.name
        frames = records(key_every=5).with_row_index("row")
        late_key_frame = frames.with_columns(
            pl.when(pl.col("row") == 5).then(pl.col(time) + 0.02).otherwise(pl.col(time))
        ).drop("row")
        sweep = record(4, pose(MAP_X), np.eye(4), [], key_frame=False)
        sweep[time] = 100.505
        timeline = SceneTimeline(
            pl.concat([late_key_frame, assemble([sweep])]),
            agent_steps=2,
            step_seconds=0.5,
            time_tolerance_seconds=0.03,
            sparse_key_frames=False,
        )
        self.assertEqual(timeline.future_record(0, 1), 5)

    def test_the_transform_between_records_keeps_millimeters_far_from_the_map_origin(self) -> None:
        """
        Input: the ego 65 km from the map origin, frame 5 and the first frame of the scene.
        Expected: frame 5 lies exactly 5 m ahead of the first frame.
        """
        timeline = SceneTimeline(
            records(),
            agent_steps=2,
            step_seconds=0.5,
            time_tolerance_seconds=0.03,
            sparse_key_frames=False,
        )
        np.testing.assert_allclose(timeline.transform_to(0, 5)[:3, 3], [5.0, 0.0, 0.0], atol=1e-6)

    def test_the_record_poses_keep_a_millimeter_far_from_the_map_origin(self) -> None:
        """
        Input: a lidar mounted 1 mm ahead of the ego, the ego 65 km from the map origin.
        Expected: the lidar of the first record lies at 65000.001 m along x. A float32 product
          of the two poses would round the millimeter away.
        """
        mounting = np.eye(4)
        mounting[0, 3] = 0.001
        timeline = SceneTimeline(
            records(mounting=mounting),
            agent_steps=2,
            step_seconds=0.5,
            time_tolerance_seconds=0.03,
            sparse_key_frames=False,
        )
        self.assertAlmostEqual(timeline.poses[0][0, 3], MAP_X + 0.001, delta=1e-6)


class TestBoxStateTable(unittest.TestCase):
    def test_matched_states_follow_the_order_of_the_identities(self) -> None:
        """
        Input: the identities of the first record in reverse order, plus an unknown one, looked
          up in frame 5.
        Expected: the car then the walker found, the unknown one not, the states in that order.
        """
        table = BoxStateTable(records())
        walker, car = table.boxes_of(0).instance_ids
        unknown = walker ^ car

        found, states = table.matched_states(5, np.array([car, walker, unknown]))

        self.assertEqual(found.tolist(), [True, True, False])
        np.testing.assert_allclose(states.positions[:, :2], [[25.0, 5.0], [15.0, 1.0]], atol=1e-4)


class TestT4AgentTracks(unittest.TestCase):
    def test_tracks_start_at_the_current_record_in_its_frame(self) -> None:
        """
        Input: the scene at its first record, the ego at x=0 moving 10 m/s.
        Expected: the window holds the current step and 2 futures, the walker moves from
          (20, 0) to y=1 and y=2, the parked car stays at (30, 5), every step known.
        """
        agents = tracks(records(), 0)
        self.assertEqual((agents.current_step_index, agents.num_steps), (0, 3))
        self.assertEqual(agents.step_seconds, 0.5)
        self.assertEqual(list(agents.track_ids), ["walker", "car"])
        np.testing.assert_allclose(
            agents.positions[0, :, :2], [[20, 0], [20, 1], [20, 2]], atol=1e-4
        )
        np.testing.assert_allclose(agents.positions[1, :, :2], [[30, 5]] * 3, atol=1e-4)
        self.assertTrue(bool(agents.valid.all()))

    def test_headings_and_velocities_follow_the_current_frame(self) -> None:
        """
        Input: the ego turning 0.05 rad per frame, the tracks of its first record.
        Expected: the walker keeps heading along y and moving 2 m/s along y in the frame of the
          first record at every step, the car keeps heading along x.
        """
        agents = tracks(records(ego_yaw_rate=0.05), 0)
        np.testing.assert_allclose(agents.headings[0], [np.pi / 2] * 3, atol=1e-5)
        np.testing.assert_allclose(agents.velocities[0], [[0.0, 2.0]] * 3, atol=1e-5)
        np.testing.assert_allclose(agents.headings[1], [0.0] * 3, atol=1e-5)

    def test_the_tracks_are_in_the_frame_of_a_lidar_mounted_off_the_ego(self) -> None:
        """
        Input: a lidar mounted 1.5 m ahead of and 2 m above the ego origin, the ego turning
          0.05 rad per frame, the tracks of the first record.
        Expected: every step is where the lidar of the first record sees the agent, the walker
          at the current step and the 0.5 s and 1.0 s steps, the car at every step, every step
          known. The rotation of the ego at the later records is what the mounting must follow.
        """
        mounting = np.eye(4)
        mounting[:3, 3] = (1.5, 0.0, 2.0)
        agents = tracks(records(mounting=mounting, ego_yaw_rate=0.05), 0)
        to_lidar = np.linalg.inv(pose(MAP_X) @ mounting)
        walker = [
            (to_lidar @ np.array([MAP_X + 20.0, 0.2 * frame, 0.0, 1.0]))[:3] for frame in (0, 5, 10)
        ]
        car = (to_lidar @ np.array([MAP_X + 30.0, 5.0, 0.0, 1.0]))[:3]
        np.testing.assert_allclose(agents.positions[0], walker, atol=1e-4)
        np.testing.assert_allclose(agents.positions[1], [car] * 3, atol=1e-4)
        self.assertTrue(bool(agents.valid.all()))

    def test_an_unannotated_velocity_is_zero(self) -> None:
        """
        Input: the parked car, whose boxes carry no velocity.
        Expected: zero velocity at every step instead of the non finite record value.
        """
        agents = tracks(records(), 0)
        np.testing.assert_array_equal(agents.velocities[1], np.zeros((3, 2)))

    def test_a_box_with_a_non_finite_center_or_heading_is_an_unknown_step(self) -> None:
        """
        Input: the walker box of frame 5 with a non-finite x, the car box of frame 0 with a
          non-finite heading, the tracks of frame 0.
        Expected: the walker loses its 0.5 s step only, the car its whole track. The unknown
          steps and the size of the car are zero, so no value is non-finite.
        """
        params = Box3DDatasetSchema.BOX3D_PARAMS.name
        rows = []
        for frame in range(FRAMES):
            ego = pose(MAP_X + 1.0 * frame)
            boxes = [box(agent, ego) for agent in scene_agents(frame, None, "walker")]
            if frame == 5:
                boxes[0][params][Box3DFieldIndex.X] = np.nan
            if frame == 0:
                boxes[1][params][Box3DFieldIndex.YAW] = np.nan
            rows.append(record(frame, ego, np.eye(4), boxes, True))

        agents = tracks(assemble(rows), 0)

        self.assertEqual(agents.valid.tolist(), [[True, False, True], [False, False, False]])
        for values in (agents.positions, agents.headings, agents.velocities, agents.sizes):
            self.assertTrue(bool(torch.isfinite(values).all()))
        self.assertTrue(bool((agents.positions[0, 1] == 0).all()))
        self.assertTrue(bool((agents.sizes[1] == 0).all()))

    def test_types_roles_and_sizes_follow_the_boxes(self) -> None:
        """
        Input: a trained walker and a car the taxonomy drops.
        Expected: the walker typed 0, the car the ignore index, both scored, the box sizes.
        """
        agents = tracks(records(), 0)
        self.assertEqual(agents.agent_types.tolist(), [0, -1])
        self.assertEqual(agents.ignore_index, -1)
        self.assertEqual(agents.agent_roles.tolist(), [AgentRole.SCORED] * 2)
        np.testing.assert_allclose(agents.sizes, [[0.5, 0.6, 1.7], [4.5, 1.8, 1.5]])

    def test_steps_past_the_scene_end_are_invalid_and_zero(self) -> None:
        """
        Input: the record 0.7 s before the end of the scene.
        Expected: the 1.0 s step lies past the last record for every agent and carries zeros.
        """
        agents = tracks(records(), FRAMES - 8)
        self.assertTrue(agents.valid[:, 2].logical_not().all())
        self.assertTrue(bool((agents.positions[:, 2] == 0).all()))

    def test_an_id_switch_cuts_the_track(self) -> None:
        """
        Input: the walker id names an object 100 m away from frame 10 on, the tracks of frame 0.
        Expected: the walker keeps its 0.5 s step and loses the 1.0 s one, the car keeps both.
        """
        agents = tracks(records(jump_frame=10), 0)
        self.assertEqual(agents.valid.tolist(), [[True, True, False], [True, True, True]])

    def test_the_speed_bound_spans_the_steps_a_track_misses(self) -> None:
        """
        Input: agents 1 m per step at most, unseen at the first step, then 1.5 m and 2.5 m from
          the current position at the second, and an agent exactly 1 m away at the first step.
        Expected: 1.5 m over two steps is plausible, 2.5 m ends the track, the move on the bound
          is plausible.
        """
        plausible = T4AgentTracks._plausible_steps(
            torch.zeros(3, 3),
            torch.tensor([[[0.0] * 3, [1.5, 0, 0]], [[0.0] * 3, [2.5, 0, 0]], [[1.0, 0, 0]] * 2]),
            torch.tensor([[False, True], [False, True], [True, False]]),
            1.0,
        )
        self.assertEqual(plausible.tolist(), [[True, True], [True, False], [True, True]])

    def test_a_record_without_boxes_has_no_agents(self) -> None:
        """
        Input: a scene whose third record holds no boxes.
        Expected: empty tracks of the full window for that record.
        """
        boxes = DatasetTableSchema.BOXES_3D.name
        dataframe = records().with_row_index("row")
        dataframe = dataframe.with_columns(
            pl.when(pl.col("row") == 2).then(pl.col(boxes).list.head(0)).otherwise(pl.col(boxes))
        ).drop("row")
        agents = tracks(dataframe, 2)
        self.assertEqual(tuple(agents.positions.shape), (0, 3, 3))
        self.assertEqual(tuple(agents.sizes.shape), (0, 3))
        self.assertEqual(list(agents.track_ids), [])

    def test_a_key_frame_of_another_scenario_never_serves_a_step(self) -> None:
        """
        Input: scenario a without its key frame at 0.5 s, and scenario b at the same times with
          a walker of its own identity, the tracks of the first record of a.
        Expected: the 0.5 s step of a is invalid for both agents, the key frame of b at that time
          serves no step of a. The 1.0 s step of a is known.
        """
        scenario = DatasetTableSchema.SCENARIO_ID.name
        frames = records().with_row_index("row")
        scene_a = (
            frames.filter(pl.col("row") != 5).drop("row").with_columns(pl.lit("a").alias(scenario))
        )
        scene_b = records(walker_id="other").with_columns(pl.lit("b").alias(scenario))

        agents = tracks(pl.concat([scene_a, scene_b]), 0)

        self.assertEqual(agents.valid.tolist(), [[True, False, True], [True, False, True]])

    def test_key_frames_sparser_than_the_steps_are_rejected(self) -> None:
        """
        Input: a 10 Hz scene with a key frame every 1 s, read with 0.5 s steps.
        Expected: ValueError, every second step would land on a frame without boxes.
        """
        with self.assertRaisesRegex(ValueError, r"scenarios \['scene'\] come every up to 1.00 s"):
            task(records(key_every=10))

    def test_sparse_key_frames_leave_the_steps_between_them_invalid(self) -> None:
        """
        Input: a 10 Hz scene with a key frame every 1 s, read with 0.5 s steps and sparse key
          frames accepted, the tracks of its first frame.
        Expected: the 0.5 s step lands between key frames and is invalid for every agent, although
          its record holds boxes, the current and the 1.0 s steps are known with the walker at y=2.
        """
        agents = task(records(key_every=10), sparse_key_frames=True).get_data_sample(0)
        agents = agents.motion_gt_sample.agents
        self.assertEqual(agents.valid.tolist(), [[True, False, True], [True, False, True]])
        np.testing.assert_allclose(agents.positions[0, 2, :2], [20, 2], atol=1e-4)

    def test_a_scenario_sparser_than_the_steps_is_rejected_among_dense_ones(self) -> None:
        """
        Input: two dense 10 Hz scenes and one with a key frame every 1 s, read with 0.5 s steps.
        Expected: ValueError naming the sparse scene, a median over all scenes would let it pass.
        """
        scene = DatasetTableSchema.SCENARIO_ID.name
        mixed = pl.concat(
            [
                records().with_columns(pl.lit("dense_a").alias(scene)),
                records().with_columns(pl.lit("dense_b").alias(scene)),
                records(key_every=10).with_columns(pl.lit("sparse").alias(scene)),
            ]
        )

        with self.assertRaisesRegex(ValueError, r"scenarios \['sparse'\]"):
            task(mixed)

    def test_records_without_two_key_frames_in_a_scenario_are_rejected(self) -> None:
        """
        Input: a scene whose only key frame is its first frame.
        Expected: ValueError, no future step can ever be supervised.
        """
        with self.assertRaisesRegex(ValueError, "holds two key frames"):
            task(records(key_every=100))

    def test_a_non_positive_max_speed_is_rejected(self) -> None:
        """
        Input: a largest agent speed of zero.
        Expected: ValueError, every future step would end its track.
        """
        with self.assertRaisesRegex(ValueError, "max_speed must be positive"):
            task(records(), max_speed=0.0)

    def test_past_steps_are_rejected(self) -> None:
        """
        Input: a window of one past step.
        Expected: ValueError, the records of a scene serve the future of the agents only.
        """
        with self.assertRaisesRegex(ValueError, "serve no past steps"):
            task(records(), past_steps=1)

    def test_records_without_the_track_columns_are_rejected(self) -> None:
        """
        Input: records without their lidar frames.
        Expected: ValueError naming the missing column, the poses of the records come from it.
        """
        with self.assertRaisesRegex(ValueError, DatasetTableSchema.LIDAR_FRAMES.name):
            task(records().drop(DatasetTableSchema.LIDAR_FRAMES.name))

    def test_a_tolerance_of_half_a_step_is_rejected(self) -> None:
        """
        Input: a tolerance as large as half the step.
        Expected: ValueError, one record could serve two steps.
        """
        with self.assertRaisesRegex(ValueError, "half a step"):
            task(records(), step_seconds=0.1, time_tolerance_seconds=0.05)

    def test_a_tolerance_of_half_a_key_frame_interval_is_rejected(self) -> None:
        """
        Input: 0.5 s steps over key frames 0.1 s apart, with a tolerance of 0.06 s, below half
            a step but above half the key frame interval.
        Expected: ValueError, a step missing its key frame would take the one 0.1 s off.
        """
        with self.assertRaisesRegex(ValueError, "half the 0.100 s between two key frames"):
            task(records(), time_tolerance_seconds=0.06)
