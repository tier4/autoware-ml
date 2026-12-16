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

"""Tests for the history the motion head reads per query."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.sparsedrive.instance_queue import (
    QueueState,
    advance_queue,
    push_queue,
    queue_history,
)

QUERIES, DIMS = 4, 3
IDENTITY = torch.eye(4)[None]


def frame_feature(value: float) -> torch.Tensor:
    """Features of every query of a frame, the query index plus a frame value."""
    return (torch.arange(QUERIES, dtype=torch.float32)[:, None] + value).expand(-1, DIMS)[None]


def step(
    state: QueueState,
    value: float,
    carried: torch.Tensor,
    stride: int,
    continues: bool = True,
    prev2current: torch.Tensor = IDENTITY,
    anchor: torch.Tensor | None = None,
) -> QueueState:
    """Advance one frame of one lane and push its features."""
    state = advance_queue(state, torch.tensor([continues]), carried, prev2current, stride)
    anchor = torch.zeros(1, QUERIES, 10) if anchor is None else anchor
    return push_queue(state, frame_feature(value), anchor, stride)


class TestInstanceQueue(unittest.TestCase):
    def test_a_query_reads_the_entry_of_the_slot_it_was_carried_from(self) -> None:
        """
        Input: frame 0 pushed, frame 1 carries slot 0 from query 2 and slot 1 from query 0.
        Expected: query 0 reads query 2 of frame 0, query 1 reads query 0, fresh queries read
          nothing.
        """
        state = step(
            QueueState.empty(1, 2, QUERIES, DIMS, 1, torch.device("cpu")),
            100.0,
            torch.zeros(1, 0, dtype=torch.long),
            1,
        )
        state = advance_queue(state, torch.tensor([True]), torch.tensor([[2, 0]]), IDENTITY, 1)
        feature, _, valid = queue_history(state)
        self.assertEqual(feature[0, 0, 0, 0].item(), 102.0)
        self.assertEqual(feature[0, 1, 0, 0].item(), 100.0)
        self.assertEqual(valid[0, :, 0].tolist(), [True, True, False, False])

    def test_entries_are_pushed_every_stride_frames_and_cleared_on_restart(self) -> None:
        """
        Input: stride 2, three frames carrying every query to itself, then a lane restart.
        Expected: frames 0 and 2 are kept, newest first, the restart clears the history.
        """
        identity = torch.arange(2)[None]
        state = QueueState.empty(1, 3, QUERIES, DIMS, 2, torch.device("cpu"))
        for value in (0.0, 10.0, 20.0):
            state = step(state, value, identity, 2)
        state = advance_queue(state, torch.tensor([True]), identity, IDENTITY, 2)
        feature, _, valid = queue_history(state)
        self.assertEqual(feature[0, 0, :2, 0].tolist(), [20.0, 0.0])
        self.assertEqual(valid[0, 0].tolist(), [True, True, False])
        state = advance_queue(state, torch.tensor([False]), identity, IDENTITY, 2)
        self.assertFalse(queue_history(state)[2].any())

    def test_entry_anchors_follow_the_ego_motion(self) -> None:
        """
        Input: an entry pushed with a query at x=10, then a frame 2 m further along x.
        Expected: the entry anchor reads x=8 in the new frame.
        """
        anchor = torch.zeros(1, QUERIES, 10)
        anchor[0, 0, 0], anchor[0, :, 7] = 10.0, 1.0
        state = step(
            QueueState.empty(1, 1, QUERIES, DIMS, 1, torch.device("cpu")),
            0.0,
            torch.zeros(1, 0, dtype=torch.long),
            1,
            anchor=anchor,
        )
        forward = IDENTITY.clone()
        forward[0, 0, 3] = -2.0
        state = advance_queue(state, torch.tensor([True]), torch.arange(2)[None], forward, 1)
        self.assertEqual(queue_history(state)[1][0, 0, 0, 0].item(), 8.0)

    def test_a_restart_drops_a_non_finite_history(self) -> None:
        """
        Input: an entry pushed with non-finite features and anchors, then a lane restart.
        Expected: the history read after the restart is finite.
        """
        state = advance_queue(
            QueueState.empty(1, 2, QUERIES, DIMS, 1, torch.device("cpu")),
            torch.tensor([True]),
            torch.zeros(1, 0, dtype=torch.long),
            IDENTITY,
            1,
        )
        nan = float("nan")
        state = push_queue(
            state, torch.full((1, QUERIES, DIMS), nan), torch.full((1, QUERIES, 10), nan), 1
        )
        state = advance_queue(state, torch.tensor([False]), torch.arange(2)[None], IDENTITY, 1)
        feature, anchor, _ = queue_history(state)
        self.assertTrue(feature.isfinite().all())
        self.assertTrue(anchor.isfinite().all())

    def test_a_full_lane_drops_its_oldest_entry_and_lanes_advance_alone(self) -> None:
        """
        Input: two lanes of two entries, three frames pushed, then only the second lane restarts.
        Expected: the first lane keeps frames 2 and 1, newest first, the second lane reads nothing.
        """
        carried = torch.arange(2).expand(2, -1)
        both = torch.tensor([True, True])
        state = QueueState.empty(2, 2, QUERIES, DIMS, 1, torch.device("cpu"))
        for value in (0.0, 10.0, 20.0):
            state = advance_queue(state, both, carried, IDENTITY.expand(2, -1, -1), 1)
            state = push_queue(
                state, frame_feature(value).expand(2, -1, -1), torch.zeros(2, QUERIES, 10), 1
            )
        state = advance_queue(
            state, torch.tensor([True, False]), carried, IDENTITY.expand(2, -1, -1), 1
        )
        feature, _, valid = queue_history(state)
        self.assertEqual(feature[0, 0, :, 0].tolist(), [20.0, 10.0])
        self.assertEqual(valid[0, :2].tolist(), [[True, True], [True, True]])
        self.assertFalse(valid[1].any())

    def test_a_state_built_in_inference_mode_steps_outside_it(self) -> None:
        """
        Input: a frame stepped under torch.inference_mode, then a frame stepped outside it.
        Expected: the second step runs and reads the entry of the first frame.
        """
        with torch.inference_mode():
            state = step(
                QueueState.empty(1, 2, QUERIES, DIMS, 1, torch.device("cpu")),
                0.0,
                torch.zeros(1, 0, dtype=torch.long),
                1,
            )
        state = step(state, 10.0, torch.arange(2)[None], 1)
        self.assertEqual(queue_history(state).feature[0, 0, :, 0].tolist(), [10.0, 0.0])
