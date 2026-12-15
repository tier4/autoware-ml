# Copyright (c) Horizon Robotics. All rights reserved.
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

"""Track ids of the Sparse4D instances across frames."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Bool, Float, Int64, Integer


class InstanceTracker:
    """Identity state of the temporal slots of every batch lane.

    Per lane it keeps the ground truth instances observed in the current stream, the instance
    every cached slot follows and the track id every cached slot carries. The state rolls with
    the slots the instance bank caches and resets with the lanes the bank resets.
    """

    def __init__(
        self, num_temp_instances: int, min_observed_points: int, track_birth_score: float
    ) -> None:
        """Initialize the tracker.

        Args:
            num_temp_instances: Number of slots the instance bank propagates.
            min_observed_points: Points an instance needs in one frame of the stream to
                become a target for the rest of the stream.
            track_birth_score: Score from which a query without a track starts a new one.

        Raises:
            ValueError: If the point threshold is negative.
        """
        if min_observed_points < 0:
            raise ValueError(
                f"min_observed_points must be non-negative, got {min_observed_points}."
            )
        self.num_temp_instances = num_temp_instances
        self.min_observed_points = min_observed_points
        self.track_birth_score = track_birth_score
        self.reset()

    def reset(self) -> None:
        """Forget every stream."""
        self._observed: list[set[int]] = []
        self._slot_owner: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self._slot_track_id: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self._query_owner: Int64[torch.Tensor, "batch_size num_queries"] | None = None
        self._query_track_id: Int64[torch.Tensor, "batch_size num_queries"] | None = None
        self._frame_observed: list[Bool[torch.Tensor, " _num_gt_boxes"]] | None = None
        self._next_track_id = 0

    def begin_frame(
        self,
        lane_continues: Bool[torch.Tensor, " batch_size"],
        query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None,
        num_query: int,
    ) -> None:
        """Carry the state into the cached slots and reset the lanes that start a stream.

        Every query starts without an instance except the leading temporal slots, which keep the
        instance of their slot until an assignment of their lane replaces it.

        Args:
            lane_continues: Whether every lane continues its stream ``(B,)``.
            query_index: Query index of every slot the bank cached at the previous frame
                ``(B, K)``, None at the first frame.
            num_query: Number of queries of the frame.
        """
        batch_size = lane_continues.shape[0]
        device = lane_continues.device
        if self._query_owner is None or self._query_owner.shape[0] != batch_size:
            self._observed = [set() for _ in range(batch_size)]
            self._slot_owner = torch.full(
                (batch_size, self.num_temp_instances), -1, dtype=torch.long, device=device
            )
            self._slot_track_id = self._slot_owner.clone()
        else:
            self._slot_owner = self._query_owner.gather(1, query_index)
            self._slot_track_id = self._query_track_id.gather(1, query_index)
        restart = ~lane_continues
        self._slot_owner[restart] = -1
        self._slot_track_id[restart] = -1
        for lane in restart.nonzero().flatten().tolist():
            self._observed[lane] = set()
        # The temporal slots lead the queries, see InstanceBank.merge_temporal
        self._query_owner = torch.full((batch_size, num_query), -1, dtype=torch.long, device=device)
        self._query_owner[:, : self.num_temp_instances] = self._slot_owner
        self._frame_observed = None

    def observe(
        self,
        instance_ids: Sequence[Int64[torch.Tensor, " _num_gt_boxes"]],
        num_points: Sequence[Integer[torch.Tensor, " _num_gt_boxes"]],
    ) -> list[Bool[torch.Tensor, " _num_gt_boxes"]]:
        """Add the instances seen in this frame and tell which boxes are targets.

        Args:
            instance_ids: Instance id of every ground truth box of every lane.
            num_points: Point count of every ground truth box of every lane.

        Returns:
            Per lane mask of the boxes whose instance was observed in the stream so far.
        """
        masks = []
        for lane, (ids, points) in enumerate(zip(instance_ids, num_points, strict=True)):
            seen = self._observed[lane]
            seen.update(ids[points >= self.min_observed_points].tolist())
            masks.append(
                torch.tensor(
                    [value in seen for value in ids.tolist()], dtype=torch.bool, device=ids.device
                )
            )
        self._frame_observed = masks
        return masks

    def observed_masks(self) -> list[Bool[torch.Tensor, " _num_gt_boxes"]]:
        """Per lane mask of the boxes of this frame whose instance was observed so far.

        Raises:
            ValueError: If forward() got no detection ground truth.
        """
        if self._frame_observed is None:
            raise ValueError(
                "The Sparse4D head needs forward() to receive the detection ground truth with the "
                "instance ids and the point counts of the boxes."
            )
        return self._frame_observed

    def slot_owners(
        self, lanes: Sequence[int]
    ) -> Int64[torch.Tensor, "num_lanes num_temp_instances"]:
        """Instance every slot of the given lanes follows ``(len(lanes), K)``, -1 when free."""
        return self._slot_owner[list(lanes)]

    def set_query_owners(
        self,
        lanes: Sequence[int],
        owners: Int64[torch.Tensor, "num_lanes num_queries"],
        scores: Float[torch.Tensor, "num_lanes num_queries"],
    ) -> None:
        """Record the instance every confident query of the given lanes was assigned to.

        Only a query scoring at least ``track_birth_score`` takes or keeps its instance, so the
        unconfident matches of early training never lock an instance to a slot. The other lanes
        keep the instances their slots carried in.

        Args:
            lanes: Lanes the owners belong to.
            owners: Assigned instance id of every query ``(len(lanes), N)``, -1 for background.
            scores: Detection score of every query ``(len(lanes), N)``.
        """
        self._query_owner[list(lanes)] = torch.where(
            scores >= self.track_birth_score, owners, torch.full_like(owners, -1)
        )

    def assign_track_ids(
        self, scores: Float[torch.Tensor, "batch_size num_queries"]
    ) -> Int64[torch.Tensor, "batch_size num_queries"]:
        """Give every query the track of its slot or a new track when it is confident enough.

        The temporal slots lead the queries, see :meth:`InstanceBank.merge_temporal`.

        Args:
            scores: Detection score of every query ``(B, N)``.

        Returns:
            Track id of every query ``(B, N)``, -1 for queries without a track.
        """
        track_ids = torch.full(scores.shape, -1, dtype=torch.long, device=scores.device)
        track_ids[:, : self.num_temp_instances] = self._slot_track_id
        births = (scores >= self.track_birth_score) & (track_ids < 0)
        num_births = int(births.sum())
        track_ids[births] = torch.arange(
            self._next_track_id, self._next_track_id + num_births, device=scores.device
        )
        self._next_track_id += num_births
        self._query_track_id = track_ids
        return track_ids
