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

"""Tests for the Sparse4D instance bank."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from autoware_ml.models.detection3d.task_modules.bbox_coders import NORMALIZED_BOX3D_DIM
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.sparse4d.tests.anchor_fixtures import FixedAnchor, fill_anchors


NUM_TEMP = 4
BANK_ANCHORS = 8


def _make_bank(num_temp_instances: int = NUM_TEMP) -> InstanceBank:
    """Build a small temporal instance bank with synthetic anchors."""
    anchors = np.zeros((BANK_ANCHORS, NORMALIZED_BOX3D_DIM), dtype=np.float32)
    anchors[:, 7] = 1.0
    bank = InstanceBank(
        num_anchor=BANK_ANCHORS,
        embed_dims=8,
        anchor=FixedAnchor(anchors),
        num_temp_instances=num_temp_instances,
    )
    return fill_anchors(bank)


def _pose(yaw: float, translation: tuple[float, float, float]) -> torch.Tensor:
    """Build a rigid (1, 4, 4) lidar-to-global pose."""
    pose = torch.eye(4, dtype=torch.float64)
    pose[0, 0] = np.cos(yaw)
    pose[0, 1] = -np.sin(yaw)
    pose[1, 0] = np.sin(yaw)
    pose[1, 1] = np.cos(yaw)
    pose[:3, 3] = torch.tensor(translation, dtype=torch.float64)
    return pose[None]


def _roll(angle: float) -> torch.Tensor:
    """Build a (4, 4) rotation about the x axis."""
    rotation = torch.eye(4, dtype=torch.float64)
    rotation[1:3, 1:3] = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=torch.float64,
    )
    return rotation


def _pitch(angle: float) -> torch.Tensor:
    """Build a (4, 4) rotation about the y axis."""
    rotation = torch.eye(4, dtype=torch.float64)
    rotation[0, 0] = rotation[2, 2] = math.cos(angle)
    rotation[0, 2] = math.sin(angle)
    rotation[2, 0] = -math.sin(angle)
    return rotation


def _cache_frame(
    bank: InstanceBank,
    anchor: torch.Tensor,
    timestamp: torch.Tensor,
    pose: torch.Tensor,
    scene: str,
) -> None:
    """Run one get + cache cycle so the bank holds the given anchors."""
    bank.get(1, timestamp, pose, [scene])
    feature = torch.full((1, BANK_ANCHORS, 8), 7.0)
    logits = torch.full((1, BANK_ANCHORS, 3), 4.0)
    bank.cache(feature, anchor, logits, pose)


class TestSparse4DInstanceBank(unittest.TestCase):
    def test_instance_bank_warps_static_object_across_frames(self) -> None:
        """
        Input: a static object cached in one frame, read 0.1 s later in a frame with another pose.
        Expected: the warped anchor lands on the object in the second frame, and the gap is 0.1 s.
        """
        bank = _make_bank()
        global_point = torch.tensor([10.0, 4.0, 1.0, 1.0], dtype=torch.float64)
        pose1 = _pose(yaw=0.3, translation=(5.0, 2.0, 0.0))
        pose2 = _pose(yaw=-0.2, translation=(6.0, 2.5, 0.0))
        timestamp1 = torch.tensor([100.0], dtype=torch.float64)
        timestamp2 = torch.tensor([100.1], dtype=torch.float64)

        anchor1 = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        anchor1[0, :, :3] = (pose1[0].inverse() @ global_point)[:3].float()
        anchor1[0, :, 7] = 1.0
        _cache_frame(bank, anchor1, timestamp1, pose1, "scene")

        state = bank.get(1, timestamp2, pose2, ["scene"])
        expected = (pose2[0].inverse() @ global_point)[:3].float()
        self.assertTrue(torch.allclose(state.time_interval, torch.tensor([0.1]), atol=1e-5))
        self.assertTrue(torch.allclose(state.temp_anchor[0, 0, :3], expected, atol=1e-4))

    @unittest.skipUnless(torch.cuda.is_available(), "TF32 matmuls run on CUDA only")
    def test_the_anchor_warp_ignores_the_tf32_matmul_precision(self) -> None:
        """
        Input: anchors 100 m away, warped by a rotated transform under the medium matmul precision.
        Expected: the float32 warp matches the float64 one to a tenth of a millimeter.
        """
        anchor = torch.zeros((1, 4, NORMALIZED_BOX3D_DIM), dtype=torch.float64)
        anchor[0, :, 0] = torch.tensor([100.0, -100.0, 70.0, 0.5])
        anchor[0, :, 1] = torch.tensor([3.0, 40.0, -90.0, 99.0])
        anchor[0, :, 7] = 1.0
        anchor[0, :, 8] = 2.0
        transform = _pose(yaw=0.37, translation=(1.3, -0.4, 0.1))
        interval = torch.tensor([0.1], dtype=torch.float64)
        reference = InstanceBank.project_anchor(anchor, interval, transform)
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("medium")
        warped = InstanceBank.project_anchor(
            anchor.float().cuda(), interval.float().cuda(), transform.float().cuda()
        )

        torch.testing.assert_close(warped.double().cpu(), reference, atol=1e-4, rtol=0.0)

    def test_instance_bank_warp_advances_by_instance_velocity(self) -> None:
        """
        Input: a cached instance at x = 2 m moving at 3 m/s, read 0.5 s later at the same pose.
        Expected: the warped anchor sits at x = 2 + 3 * 0.5 m.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp1 = torch.tensor([10.0], dtype=torch.float64)
        timestamp2 = torch.tensor([10.5], dtype=torch.float64)

        anchor1 = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        anchor1[0, :, 0] = 2.0
        anchor1[0, :, 7] = 1.0
        anchor1[0, :, 8] = 3.0  # vx
        _cache_frame(bank, anchor1, timestamp1, pose, "scene")

        temp_anchor = bank.get(1, timestamp2, pose, ["scene"]).temp_anchor
        self.assertTrue(
            torch.allclose(temp_anchor[0, 0, 0], torch.tensor(2.0 + 3.0 * 0.5), atol=1e-5)
        )

    def test_instance_bank_warps_a_turned_moving_object_into_a_tilted_scaled_frame(self) -> None:
        """
        Input: an object at height 0.8 m, turned by 0.6 rad and moving at (3, -1) m/s, cached in
          a frame whose pose turns, lifts and rolls, and read 0.1 s later in a frame whose pose
          turns the other way, rolls and pitches and folds in a 1.1 scale augmentation.
        Expected: every channel of the warped anchor is the state of the object in the second
          frame: the center moved by the velocity and mapped by the frame to frame transform, the
          heading and the velocity rotated by it, and the sizes grown by the scale.
        """
        bank = _make_bank()
        rigid1 = _pose(yaw=0.3, translation=(5.0, 2.0, 0.4))[0] @ _roll(0.05)
        rigid2 = _pose(yaw=-0.2, translation=(6.0, 2.5, 0.1))[0] @ _roll(-0.04) @ _pitch(0.03)
        scale = 1.1
        pose1 = rigid1[None]
        pose2 = (rigid2 @ torch.diag(torch.tensor([1 / scale] * 3 + [1.0], dtype=torch.float64)))[
            None
        ]
        center = torch.tensor([12.0, -4.0, 0.8], dtype=torch.float64)
        yaw = 0.6
        velocity = torch.tensor([3.0, -1.0], dtype=torch.float64)
        log_sizes = torch.tensor([4.5, 1.9, 1.7], dtype=torch.float64).log()
        anchor1 = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        anchor1[0, :] = torch.cat(
            [center, log_sizes, torch.tensor([math.sin(yaw), math.cos(yaw)]), velocity]
        ).float()
        _cache_frame(bank, anchor1, torch.tensor([100.0], dtype=torch.float64), pose1, "scene")

        state = bank.get(1, torch.tensor([100.1], dtype=torch.float64), pose2, ["scene"])

        transform = pose2[0].inverse() @ pose1[0]
        linear = transform[:3, :3]
        moved = torch.cat([center[:2] + 0.1 * velocity, center[2:]])
        expected_center = linear @ moved + transform[:3, 3]
        heading = linear @ torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], dtype=torch.float64)
        heading = heading[:2] / heading[:2].norm()
        expected_velocity = (linear @ torch.cat([velocity, velocity.new_zeros(1)]))[:2]
        expected = torch.cat(
            [
                expected_center,
                log_sizes + math.log(scale),
                heading.flip(0),
                expected_velocity,
            ]
        ).float()
        torch.testing.assert_close(state.temp_anchor[0, 0], expected, atol=1e-4, rtol=0.0)

    def test_instance_bank_rejects_scene_tokens_that_do_not_match_the_lanes(self) -> None:
        """
        Input: a bank of two lanes given one scene token.
        Expected: a ValueError, instead of the continuity of one lane broadcast to both lanes.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0)).repeat(2, 1, 1)
        timestamp = torch.tensor([10.0, 10.0], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "one scene per lane"):
            bank.get(2, timestamp, pose, ["scene"])

    def test_instance_bank_resets_on_scene_change_and_time_gap(self) -> None:
        """
        Input: a cached frame, then a frame of another scene, then a frame after a gap above
          the maximum and one after a gap below the minimum.
        Expected: each of the three frames restarts the stream, with zero cached features and
          the default time interval.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp = torch.tensor([10.0], dtype=torch.float64)
        anchor = torch.ones((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        _cache_frame(bank, anchor, timestamp, pose, "scene")
        default = torch.tensor([bank.default_time_interval])

        # Scene change resets the slot.
        state = bank.get(1, timestamp + 0.1, pose, ["other"])
        self.assertTrue(torch.all(state.temp_feature == 0))
        self.assertTrue(torch.allclose(state.time_interval, default))

        # Excessive time gap resets the slot.
        _cache_frame(bank, anchor, timestamp, pose, "scene")
        state = bank.get(1, timestamp + bank.max_time_interval + 1.0, pose, ["scene"])
        self.assertTrue(torch.all(state.temp_feature == 0))
        self.assertTrue(torch.allclose(state.time_interval, default))

        # A gap shorter than a frame period resets the slot.
        _cache_frame(bank, anchor, timestamp, pose, "scene")
        state = bank.get(1, timestamp + 1e-4, pose, ["scene"])
        self.assertTrue(torch.all(state.temp_feature == 0))
        self.assertTrue(torch.allclose(state.time_interval, default))

    def test_a_scene_change_clears_a_non_finite_cache(self) -> None:
        """
        Input: a bank that cached NaN features and anchors, then a frame of another scene.
        Expected: the restarted lane drops the cache and the merge keeps the fresh queries.
        Check: the propagated state is zero and the merged queries are finite.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp = torch.tensor([10.0], dtype=torch.float64)
        bank.get(1, timestamp, pose, ["scene"])
        bank.cache(
            torch.full((1, BANK_ANCHORS, 8), float("nan")),
            torch.full((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM), float("nan")),
            torch.full((1, BANK_ANCHORS, 3), 4.0),
            pose,
        )

        state = bank.get(1, timestamp + 0.1, pose, ["other"])
        merged = InstanceBank.merge_temporal(
            torch.ones((1, BANK_ANCHORS, 8)),
            torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM)),
            torch.zeros((1, BANK_ANCHORS, 3)),
            state.temp_feature,
            state.temp_anchor,
            state.temp_valid,
            NUM_TEMP,
        )

        self.assertTrue(torch.all(state.temp_feature == 0) and torch.all(state.temp_anchor == 0))
        self.assertTrue(
            torch.isfinite(merged.instance_feature).all() and torch.isfinite(merged.anchor).all()
        )

    def test_instance_bank_drops_the_query_index_of_another_batch_size(self) -> None:
        """
        Input: a cached frame of one lane, then a frame of two lanes of the same scene.
        Expected: no query index is kept and no lane continues its stream.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp = torch.tensor([10.0], dtype=torch.float64)
        _cache_frame(
            bank, torch.ones((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM)), timestamp, pose, "scene"
        )
        self.assertIsNotNone(bank._cached_query_index)

        # Two lanes index no query of the one lane batch, so the carried index goes with it
        bank.get(2, (timestamp + 0.1).repeat(2), pose.repeat(2, 1, 1), ["scene", "scene"])

        self.assertIsNone(bank._cached_query_index)
        self.assertIsNone(bank.carried_query_index)
        self.assertEqual(bank.lane_continues.tolist(), [False, False])

    def test_instance_bank_hands_out_the_query_index_its_slots_carry(self) -> None:
        """
        Input: a cached frame, then the next frame of its scene, cached in turn.
        Expected: the bank keeps the query index of the first frame as the one the slots of the
          second frame carry, after the second frame is cached as well.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp = torch.tensor([10.0], dtype=torch.float64)
        _cache_frame(
            bank, torch.ones((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM)), timestamp, pose, "scene"
        )
        first = bank._cached_query_index

        _cache_frame(
            bank,
            torch.ones((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM)),
            timestamp + 0.1,
            pose,
            "scene",
        )

        self.assertIs(bank.carried_query_index, first)

    def test_instance_bank_rejects_settings_that_do_not_go_together(self) -> None:
        """
        Input: time gates that are empty or inverted, and temporal sizes outside the anchors.
        Expected: a ValueError for every case, naming the setting that does not fit.
        """
        anchors = np.zeros((BANK_ANCHORS, NORMALIZED_BOX3D_DIM), dtype=np.float32)
        cases = [
            (NUM_TEMP, 0.0, 2.0, "time gate"),
            (NUM_TEMP, 2.0, 2.0, "time gate"),
            (0, 0.05, 2.0, "num_temp_instances must be in"),
            (BANK_ANCHORS, 0.05, 2.0, "num_temp_instances must be in"),
        ]
        for num_temp_instances, min_interval, max_interval, match in cases:
            with self.subTest(num_temp_instances=num_temp_instances, min_interval=min_interval):
                with self.assertRaisesRegex(ValueError, match):
                    InstanceBank(
                        num_anchor=BANK_ANCHORS,
                        embed_dims=8,
                        anchor=FixedAnchor(anchors),
                        num_temp_instances=num_temp_instances,
                        min_time_interval=min_interval,
                        max_time_interval=max_interval,
                    )

    def test_instance_bank_rejects_a_confidence_decay_outside_the_unit_interval(self) -> None:
        """
        Input: a negative, a zero and a growing confidence decay.
        Expected: a ValueError each, instead of NaN, dropped or growing cached confidences.
        """
        anchors = np.zeros((BANK_ANCHORS, NORMALIZED_BOX3D_DIM), dtype=np.float32)
        for confidence_decay in (-0.5, 0.0, 1.5):
            with self.subTest(confidence_decay=confidence_decay):
                with self.assertRaisesRegex(ValueError, "confidence_decay must be in"):
                    InstanceBank(
                        num_anchor=BANK_ANCHORS,
                        embed_dims=8,
                        anchor=FixedAnchor(anchors),
                        num_temp_instances=NUM_TEMP,
                        confidence_decay=confidence_decay,
                    )

    def test_instance_bank_rejects_anchors_of_another_shape(self) -> None:
        """
        Input: anchors of 8 instances given to a bank of 9 instances.
        Expected: a ValueError stating the shape the bank needs.
        """
        anchors = np.zeros((BANK_ANCHORS, NORMALIZED_BOX3D_DIM), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "the bank needs"):
            InstanceBank(
                num_anchor=BANK_ANCHORS + 1,
                embed_dims=8,
                anchor=FixedAnchor(anchors),
                num_temp_instances=NUM_TEMP,
            )

    def test_instance_bank_lane_continuity_is_unknown_before_the_first_get(self) -> None:
        """
        Input: a fresh bank whose lane continuity is read before its first frame.
        Expected: a RuntimeError, since no frame has been compared yet.
        """
        bank = _make_bank()
        with self.assertRaisesRegex(RuntimeError, "after get"):
            _ = bank.lane_continues

    def test_instance_bank_merge_mixes_cached_and_top_fresh(self) -> None:
        """
        Input: a lane continuing its stream and a restarted one, fresh queries whose feature is
          their index and whose confidence falls with it.
        Expected: the continuing lane leads with the cached features, the restarted one with its
          least confident fresh queries, and both end with the most confident fresh queries in
          the order of their confidence.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp1 = torch.tensor([10.0], dtype=torch.float64)
        anchor = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        anchor[0, :, 7] = 1.0
        _cache_frame(bank, anchor, timestamp1, pose, "scene")
        state = bank.get(1, timestamp1 + 0.1, pose, ["scene"])

        fresh_feature = torch.full((1, BANK_ANCHORS, 8), 1.0)
        fresh_anchor = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        logits = torch.arange(BANK_ANCHORS, dtype=torch.float32).flip(0)[None, :, None]
        logits = logits.expand(-1, -1, 3).contiguous()

        merged = InstanceBank.merge_temporal(
            fresh_feature,
            fresh_anchor,
            logits,
            state.temp_feature,
            state.temp_anchor,
            state.temp_valid,
            NUM_TEMP,
        )
        # Leading block holds the propagated (cached) features, tail the top fresh.
        self.assertTrue(torch.all(merged.instance_feature[0, :NUM_TEMP] == 7.0))
        self.assertTrue(torch.all(merged.instance_feature[0, NUM_TEMP:] == 1.0))

        fresh_feature = torch.arange(BANK_ANCHORS, dtype=torch.float32)[None, :, None]
        fresh_feature = fresh_feature.expand(2, -1, 8).contiguous()
        merged = InstanceBank.merge_temporal(
            fresh_feature,
            torch.zeros((2, BANK_ANCHORS, NORMALIZED_BOX3D_DIM)),
            logits.expand(2, -1, -1),
            state.temp_feature.expand(2, -1, -1),
            state.temp_anchor.expand(2, -1, -1),
            torch.tensor([1.0, 0.0]),
            NUM_TEMP,
        )
        num_fresh = BANK_ANCHORS - NUM_TEMP
        top = list(range(num_fresh))
        self.assertEqual(merged.instance_feature[0, :, 0].tolist(), [7.0] * NUM_TEMP + top)
        self.assertEqual(
            merged.instance_feature[1, :, 0].tolist(), list(range(num_fresh, BANK_ANCHORS)) + top
        )

    def test_instance_bank_cache_applies_confidence_decay(self) -> None:
        """
        Input: a frame caching queries of falling confidence, then a frame 0.1 s later whose
          queries are all unconfident but query 6, whose feature is its index.
        Expected: the temporal slots keep their confidence decayed by ``confidence_decay ** 0.1``
          and compete with the fresh confidence, so the state holds query 6, then the three
          leading slots, in the order of their confidence.
        """
        bank = _make_bank()
        pose = _pose(yaw=0.0, translation=(0.0, 0.0, 0.0))
        timestamp1 = torch.tensor([10.0], dtype=torch.float64)
        anchor = torch.zeros((1, BANK_ANCHORS, NORMALIZED_BOX3D_DIM))
        anchor[0, :, 7] = 1.0
        _cache_frame(bank, anchor, timestamp1, pose, "scene")  # sigmoid(4) ~ 0.982
        previous_confidence = torch.sigmoid(torch.tensor(4.0))

        bank.get(1, timestamp1 + 0.1, pose, ["scene"])
        low_logits = torch.full((1, BANK_ANCHORS, 3), -10.0)
        bank.cache(torch.zeros((1, BANK_ANCHORS, 8)), anchor, low_logits, pose)
        # Decay is per second: 0.1 s frame gap applies confidence_decay ** 0.1.
        expected = previous_confidence * bank.confidence_decay**0.1
        self.assertTrue(torch.allclose(bank._cached_confidence[0, 0], expected, atol=1e-5))

        bank.reset()
        bank.get(1, timestamp1, pose, ["scene"])
        falling = torch.arange(BANK_ANCHORS, 0, -1, dtype=torch.float32) - 4.0
        bank.cache(
            torch.zeros((1, BANK_ANCHORS, 8)),
            anchor,
            falling[None, :, None].expand(-1, -1, 3),
            pose,
        )
        previous = falling[:NUM_TEMP].sigmoid()
        bank.get(1, timestamp1 + 0.1, pose, ["scene"])
        logits = torch.full((1, BANK_ANCHORS, 3), -10.0)
        logits[0, 6] = 5.0
        feature = torch.arange(BANK_ANCHORS, dtype=torch.float32)[None, :, None].expand(-1, -1, 8)
        bank.cache(feature, anchor, logits, pose)

        decayed = previous * bank.confidence_decay**0.1
        self.assertEqual(bank._cached_query_index.tolist(), [[6, 0, 1, 2]])
        self.assertEqual(bank._cached_feature[0, :, 0].tolist(), [6.0, 0.0, 1.0, 2.0])
        torch.testing.assert_close(
            bank._cached_confidence[0],
            torch.cat([torch.tensor([5.0]).sigmoid(), decayed[:3]]),
        )
