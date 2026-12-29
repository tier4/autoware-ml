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

"""Unit tests for the temporal-query helpers shared by streaming detectors."""

from __future__ import annotations

import math
import unittest

import torch

from autoware_ml.models.detection3d.task_modules.streaming import (
    StreamContinuity,
    compose_poses,
    memory_refresh,
    pos2posemb1d,
    pos2posemb2d,
    pos2posemb3d,
    topk_gather,
    transform_reference_points,
)


class TestPositionalEmbeddings(unittest.TestCase):
    """Check the sinusoidal position embeddings used for streaming queries."""

    def test_pos2posemb3d_concatenates_y_x_z_in_reference_order(self) -> None:
        """Test that the 3D embedding concatenates the 1D embeddings of y, x and z in that order.

        Input: one point ``(0.1, 0.7, 0.4)`` embedded with four features per axis.
        Expected: the y, x and z embeddings in that order, the order the pretrained StreamPETR
        weights expect; a swapped order silently degrades a loaded checkpoint.
        Check: the shape ``(1, 1, 12)`` and each four-feature slice against the 1D embedding of
        its axis.
        """
        positions = torch.tensor([[[0.1, 0.7, 0.4]]])

        embedding = pos2posemb3d(positions, num_pos_feats=4)

        self.assertEqual(embedding.shape, (1, 1, 12))
        expected_y = pos2posemb1d(positions[..., 1:2], num_pos_feats=4)
        expected_x = pos2posemb1d(positions[..., 0:1], num_pos_feats=4)
        expected_z = pos2posemb1d(positions[..., 2:3], num_pos_feats=4)
        torch.testing.assert_close(embedding[..., 0:4], expected_y)
        torch.testing.assert_close(embedding[..., 4:8], expected_x)
        torch.testing.assert_close(embedding[..., 8:12], expected_z)

    def test_pos2posemb2d_concatenates_y_x_in_reference_order(self) -> None:
        """Test that the 2D embedding concatenates the 1D embeddings of y and x in that order.

        Input: one point ``(0.1, 0.7)`` embedded with four features per axis.
        Expected: the y and x embeddings in that order, the order of the SparseDrive heads.
        Check: the shape ``(1, 8)`` and each four-feature slice against the 1D embedding of its
        axis.
        """
        positions = torch.tensor([[0.1, 0.7]])

        embedding = pos2posemb2d(positions, num_pos_feats=4)

        self.assertEqual(embedding.shape, (1, 8))
        torch.testing.assert_close(
            embedding[..., 0:4], pos2posemb1d(positions[..., 1:2], num_pos_feats=4)
        )
        torch.testing.assert_close(
            embedding[..., 4:8], pos2posemb1d(positions[..., 0:1], num_pos_feats=4)
        )

    def test_pos2posemb1d_is_scaled_by_two_pi_and_interleaves_sin_cos(self) -> None:
        """Test that the 1D embedding scales the position by two pi and interleaves sin and cos.

        Input: the position 0.25 embedded with two features.
        Expected: the sine and the cosine of ``0.25 * 2 * pi``, in that order.
        Check: the two features against ``math.sin`` and ``math.cos`` of that angle.
        """
        embedding = pos2posemb1d(torch.tensor([[[0.25]]]), num_pos_feats=2)

        angle = 0.25 * 2.0 * math.pi
        torch.testing.assert_close(embedding[0, 0, 0], torch.tensor(math.sin(angle)))
        torch.testing.assert_close(embedding[0, 0, 1], torch.tensor(math.cos(angle)))


class TestTemporalMemoryHelpers(unittest.TestCase):
    """Check the memory-bank helpers that carry queries between frames."""

    def test_memory_refresh_zeroes_entries_of_discontinued_streams(self) -> None:
        """Test that the memory of a sample without a previous frame is cleared.

        Input: a memory of ones for two samples, the first continuing its stream and the second
        starting a new one.
        Expected: the first sample keeps its memory and the second gets zeros.
        Check: every entry of the first sample is 1 and every entry of the second is 0.
        """
        memory = torch.ones(2, 3, 4)
        prev_exists = torch.tensor([1.0, 0.0])

        refreshed = memory_refresh(memory, prev_exists)

        self.assertTrue(refreshed[0].eq(1.0).all())
        self.assertTrue(refreshed[1].eq(0.0).all())

    def test_topk_gather_selects_the_same_entries_across_feature_dims(self) -> None:
        """Test that gathering by index picks whole feature rows of every sample.

        Input: a ``(2, 4, 3)`` feature tensor and the indices ``[3, 0]`` and ``[1, 2]``.
        Expected: every sample keeps the rows at its own indices, in the order of the indices.
        Check: the shape ``(2, 2, 3)`` and each sample's rows against plain indexing.
        """
        features = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
        indices = torch.tensor([[3, 0], [1, 2]])

        gathered = topk_gather(features, indices)

        self.assertEqual(gathered.shape, (2, 2, 3))
        torch.testing.assert_close(gathered[0], features[0][[3, 0]])
        torch.testing.assert_close(gathered[1], features[1][[1, 2]])

    def test_topk_gather_passes_features_through_without_indices(self) -> None:
        """Test that gathering without indices returns the features unchanged.

        Input: a ``(2, 4, 3)`` feature tensor and no indices.
        Expected: the same tensor object, not a copy.
        Check: identity of the result and the input.
        """
        features = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)

        self.assertIs(topk_gather(features, None), features)

    def test_transform_reference_points_applies_the_pose_per_sample(self) -> None:
        """Test that a reference point moves by the pose of its sample.

        Input: the point ``(1, 2, 3)`` and a pose translating by ``(10, -5, 0.5)``.
        Expected: the translated point ``(11, -3, 3.5)``.
        Check: the moved point against that value.
        """
        points = torch.tensor([[[1.0, 2.0, 3.0]]])
        pose = torch.eye(4).unsqueeze(0)
        pose[0, :3, 3] = torch.tensor([10.0, -5.0, 0.5])

        moved = transform_reference_points(points, pose)

        torch.testing.assert_close(moved, torch.tensor([[[11.0, -3.0, 3.5]]]))

    def test_compose_poses_is_the_matrix_product_broadcast_over_the_bank(self) -> None:
        """Test that composing poses is the matrix product broadcast over the bank.

        Input: one random pose per sample of two samples, and a bank of five random poses per
        sample.
        Expected: the elementwise composition is the matrix product ``lhs @ rhs`` broadcast over
        the bank, so it can replace the matmul that the float32 matmul precision setting would
        round.
        Check: compare the shape and the values with the float64 matrix product.
        """
        generator = torch.Generator().manual_seed(0)
        lhs = torch.randn(2, 1, 4, 4, generator=generator)
        rhs = torch.randn(2, 5, 4, 4, generator=generator)

        composed = compose_poses(lhs, rhs)

        self.assertEqual(composed.shape, (2, 5, 4, 4))
        torch.testing.assert_close(composed, (lhs.double() @ rhs.double()).float())


class TestStreamContinuity(unittest.TestCase):
    """Check which batch lanes continue the stream of their previous frame."""

    def test_follows_the_scene_and_the_time_of_every_lane(self) -> None:
        """Test that only a lane staying in its scene and moving forward in time continues.

        Input: three lanes without a previous frame; then lane 0 later in its scene, lane 1 in
        another scene and lane 2 back at an earlier time; then a batch of one lane.
        Expected: only a lane that stays in its scene and moves forward in time continues; a batch
        of another size cannot be matched lane by lane and starts anew.
        Check: the ``prev_exists`` flags of the three calls.
        """
        continuity = StreamContinuity()

        first = continuity(["a", "b", "c"], torch.tensor([0.0, 0.0, 5.0], dtype=torch.float64))
        second = continuity(["a", "d", "c"], torch.tensor([0.5, 0.5, 1.0], dtype=torch.float64))
        third = continuity(["a"], torch.tensor([1.0], dtype=torch.float64))

        self.assertEqual(first.prev_exists.tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(second.prev_exists.tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(third.prev_exists.tolist(), [0.0])

    def test_a_repeated_frame_starts_a_new_stream(self) -> None:
        """Test that a frame at the same time as the lane's previous one starts a new stream.

        Input: one lane given the same scene and the same timestamp twice, as the padding slot
        that repeats the last frame of a shorter lane.
        Expected: a gap of zero is not later in time, so the lane starts a new stream.
        Check: the ``prev_exists`` flag of the second call is 0.
        """
        continuity = StreamContinuity()
        timestamp = torch.tensor([4.0], dtype=torch.float64)
        continuity(["a"], timestamp)

        self.assertEqual(continuity(["a"], timestamp).prev_exists.tolist(), [0.0])

    def test_breaks_over_a_long_gap(self) -> None:
        """Test that a lane whose gap exceeds ``max_stream_gap`` starts a new stream.

        Input: two lanes whose next frames come 0.5 s and 1.5 s after their previous ones, with a
        longest stream gap of 1 s.
        Expected: the lane whose gap exceeds the limit starts a new stream, and the other one
        continues.
        Check: the ``prev_exists`` flags of the second call.
        """
        continuity = StreamContinuity(max_stream_gap=1.0)
        continuity(["a", "b"], torch.tensor([0.0, 0.0], dtype=torch.float64))

        prev_exists = continuity(
            ["a", "b"], torch.tensor([0.5, 1.5], dtype=torch.float64)
        ).prev_exists

        self.assertEqual(prev_exists.tolist(), [1.0, 0.0])

    def test_keeps_a_gap_at_the_longest_bound_within_the_tolerance(self) -> None:
        """Test that the longest stream gap has a slack of ``STREAM_GAP_TOLERANCE``.

        Input: two lanes with a longest stream gap of 1 s whose next frames come 0.0005 s and
        0.002 s after the bound.
        Expected: the lane within the slack keeps its stream, the other starts a new one.
        Check: the ``prev_exists`` flags of the second call.
        """
        continuity = StreamContinuity(max_stream_gap=1.0)
        continuity(["a", "b"], torch.zeros(2, dtype=torch.float64))

        prev_exists = continuity(
            ["a", "b"], torch.tensor([1.0005, 1.002], dtype=torch.float64)
        ).prev_exists

        self.assertEqual(prev_exists.tolist(), [1.0, 0.0])

    def test_keeps_the_shortest_gap_and_every_gap(self) -> None:
        """Test that ``min_stream_gap`` bounds a stream from below and every gap is reported.

        Input: three lanes whose next frames come 0.05 s, 0.01 s and 2 s after their previous
        ones, with a shortest stream gap of 0.05 s and a longest of 2 s.
        Expected: the gaps on both bounds continue, the shorter one starts a new stream, the gaps
        of the lanes are kept, and a shortest gap not below the longest is rejected.
        Check: the ``prev_exists`` flags and the gaps of both calls.
        """
        continuity = StreamContinuity(max_stream_gap=2.0, min_stream_gap=0.05)
        start = torch.zeros(3, dtype=torch.float64)
        self.assertEqual(continuity(["a", "b", "c"], start).gap.tolist(), [0.0, 0.0, 0.0])

        gap = torch.tensor([0.05, 0.01, 2.0], dtype=torch.float64)
        step = continuity(["a", "b", "c"], start + gap)

        self.assertEqual(step.prev_exists.tolist(), [1.0, 0.0, 1.0])
        torch.testing.assert_close(step.gap, gap)
        with self.assertRaisesRegex(ValueError, "below max_stream_gap"):
            StreamContinuity(max_stream_gap=1.0, min_stream_gap=1.0)

    def test_keeps_a_20_hz_stream_of_epoch_timestamps(self) -> None:
        """Test that float64 epoch timestamps on the gap bounds keep a stream.

        Input: one lane of 20 frames at epoch timestamps ``1700000000 + 0.05 i`` in float64,
        whose differences land just below and above 0.05 s, with a shortest stream gap of 0.05 s
        and a longest of 2 s, then a frame 0.04 s later.
        Expected: every frame after the first continues the stream, the 0.04 s gap starts a new
        one.
        Check: the ``prev_exists`` flags of every call.
        """
        continuity = StreamContinuity(max_stream_gap=2.0, min_stream_gap=0.05)
        timestamps = 1700000000.0 + 0.05 * torch.arange(20, dtype=torch.float64)
        flags = [continuity(["a"], timestamp[None]).prev_exists.item() for timestamp in timestamps]

        self.assertEqual(flags, [0.0] + [1.0] * 19)
        self.assertEqual(continuity(["a"], timestamps[-1:] + 0.04).prev_exists.tolist(), [0.0])

    def test_a_tiny_shortest_gap_still_rejects_repeated_and_earlier_frames(self) -> None:
        """Test that a frame not later than the previous one starts a new stream.

        Input: two lanes with a shortest stream gap of 1e-4 s, below ``STREAM_GAP_TOLERANCE``,
        whose next frames repeat their previous timestamp and then come 2e-4 s before it.
        Expected: both lanes start a new stream on both calls.
        Check: the ``prev_exists`` flags of both calls.
        """
        continuity = StreamContinuity(max_stream_gap=2.0, min_stream_gap=1e-4)
        continuity(["a", "b"], torch.tensor([1.0, 1.0], dtype=torch.float64))

        repeated = continuity(["a", "b"], torch.tensor([1.0, 1.0], dtype=torch.float64))
        earlier = continuity(["a", "b"], torch.tensor([0.9998, 0.9998], dtype=torch.float64))

        self.assertEqual(repeated.prev_exists.tolist(), [0.0, 0.0])
        self.assertEqual(earlier.prev_exists.tolist(), [0.0, 0.0])


class TestStreamContinuityCompare(unittest.TestCase):
    """Check the comparison of frames with given previous frames."""

    def setUp(self) -> None:
        """Build a continuity check that remembers one frame of two lanes."""
        self.continuity = StreamContinuity(max_stream_gap=1.0)
        self.continuity(["a", "b"], torch.tensor([10.0, 10.0], dtype=torch.float64))

    def test_compare_gives_the_continuity_and_remembers_neither_frame(self) -> None:
        """Test that ``compare`` judges the given frames and leaves the remembered ones alone.

        Input: previous frames of scenes ``a`` and ``b`` at 20 s, frames of ``a`` and ``c``
            0.5 s later, on a check that remembers ``a`` and ``b`` at 10 s.
        Expected: lane 0 continues and lane 1 starts a stream; the remembered frames stay.
        Check: ``prev_exists`` and the remembered scene tokens and timestamps.
        """
        prev_exists = self.continuity.compare(
            ["a", "b"],
            torch.tensor([20.0, 20.0], dtype=torch.float64),
            ["a", "c"],
            torch.tensor([20.5, 20.5], dtype=torch.float64),
        ).prev_exists

        torch.testing.assert_close(prev_exists, torch.tensor([1.0, 0.0]))
        self.assertEqual(self.continuity.scene_tokens, ["a", "b"])
        torch.testing.assert_close(
            self.continuity.timestamps, torch.tensor([10.0, 10.0], dtype=torch.float64)
        )

    def test_compare_without_a_previous_frame_starts_every_lane(self) -> None:
        """Test that ``compare`` starts every lane when no previous frame is given.

        Input: no previous scene tokens or no previous timestamps, and frames of two lanes.
        Expected: both lanes start a stream.
        Check: ``prev_exists`` is zero for both inputs.
        """
        timestamp = torch.tensor([20.5, 20.5], dtype=torch.float64)
        for previous_tokens, previous_timestamp in (
            (None, None),
            (["a", "b"], None),
        ):
            with self.subTest(previous_tokens=previous_tokens):
                prev_exists = self.continuity.compare(
                    previous_tokens, previous_timestamp, ["a", "b"], timestamp
                ).prev_exists
                torch.testing.assert_close(prev_exists, torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
