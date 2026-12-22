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

"""Identities of the Sparse4D instances across frames, for training and for inference."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Bool, Float, Int64, Integer


class SlotLayout:
    """Where the temporal slots sit among the queries of a frame.

    The instance bank caches ``num_temp_instances`` slots and merges them in front of the fresh
    queries, see :meth:`InstanceBank.merge_temporal`. A value every query carries rolls into the
    slots the bank cached and leads the queries of the next frame.
    """

    def __init__(self, num_temp_instances: int) -> None:
        """Initialize the layout.

        Args:
            num_temp_instances: Number of slots the instance bank propagates.
        """
        self.num_temp_instances = num_temp_instances

    def carry(
        self,
        query_values: Int64[torch.Tensor, "batch_size num_queries"] | None,
        query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None,
        lane_continues: Bool[torch.Tensor, " batch_size"],
    ) -> Int64[torch.Tensor, "batch_size num_temp_instances"]:
        """Carry the value of every cached query into its slot, -1 for the lanes that restart.

        Args:
            query_values: Value of every query of the previous frame, None at the first frame or
                when the batch size changed.
            query_index: Query index of every slot the bank cached at the previous frame.
            lane_continues: Whether every lane continues its stream ``(B,)``.

        Returns:
            The value of every slot ``(B, K)``.
        """
        batch_size = lane_continues.shape[0]
        if query_values is None or query_values.shape[0] != batch_size:
            slots = torch.full(
                (batch_size, self.num_temp_instances),
                -1,
                dtype=torch.long,
                device=lane_continues.device,
            )
        else:
            slots = query_values.gather(1, query_index)
        slots[~lane_continues] = -1
        return slots

    def lead(
        self, slot_values: Int64[torch.Tensor, "batch_size num_temp_instances"], num_query: int
    ) -> Int64[torch.Tensor, "batch_size num_queries"]:
        """Spread the slot values over the queries of a frame, -1 for the fresh queries.

        Args:
            slot_values: Value of every slot ``(B, K)``.
            num_query: Number of queries of the frame.

        Returns:
            The value of every query ``(B, N)``.
        """
        query_values = slot_values.new_full((slot_values.shape[0], num_query), -1)
        query_values[:, : self.num_temp_instances] = slot_values
        return query_values


class TargetFollower:
    """Training targets the temporal slots of every batch lane follow across frames.

    Per lane it keeps the ground truth instances observed in the current stream and the instance
    every cached slot follows. A slot keeps its instance as the target while it is visible, so the
    temporal queries learn to track instead of being matched anew every frame.
    """

    def __init__(
        self, layout: SlotLayout, min_observed_points: int, track_birth_score: float
    ) -> None:
        """Initialize the follower.

        Args:
            layout: Place of the temporal slots among the queries.
            min_observed_points: Points an instance needs in one frame of the stream to
                become a target for the rest of the stream.
            track_birth_score: Score from which a query takes the instance it was assigned to.

        Raises:
            ValueError: If the point threshold is negative.
        """
        if min_observed_points < 0:
            raise ValueError(
                f"min_observed_points must be non-negative, got {min_observed_points}."
            )
        self.layout = layout
        self.min_observed_points = min_observed_points
        self.track_birth_score = track_birth_score
        self.reset()

    def reset(self) -> None:
        """Forget every stream."""
        self._observed: list[set[int]] = []
        self._slot_owner: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self._query_owner: Int64[torch.Tensor, "batch_size num_queries"] | None = None

    def begin_frame(
        self,
        lane_continues: Bool[torch.Tensor, " batch_size"],
        query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None,
        num_query: int,
    ) -> None:
        """Carry the followed instances into the cached slots and restart the lanes that ask.

        Every query starts without an instance except the leading temporal slots, which keep the
        instance of their slot until an assignment of their lane replaces it.

        Args:
            lane_continues: Whether every lane continues its stream ``(B,)``.
            query_index: Query index of every slot the bank cached at the previous frame
                ``(B, K)``, None at the first frame.
            num_query: Number of queries of the frame.
        """
        batch_size = lane_continues.shape[0]
        if len(self._observed) != batch_size:
            self._observed = [set() for _ in range(batch_size)]
        for lane in (~lane_continues).nonzero().flatten().tolist():
            self._observed[lane] = set()
        self._slot_owner = self.layout.carry(self._query_owner, query_index, lane_continues)
        self._query_owner = self.layout.lead(self._slot_owner, num_query)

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
        return masks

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


class TrackIdAssigner:
    """Track ids of the detections of every batch lane across frames.

    A query in a temporal slot keeps the track of its slot, any other query starts a new track
    when it scores at least ``track_birth_score``.
    """

    def __init__(self, layout: SlotLayout, track_birth_score: float) -> None:
        """Initialize the assigner.

        Args:
            layout: Place of the temporal slots among the queries.
            track_birth_score: Score from which a query without a track starts a new one.
        """
        self.layout = layout
        self.track_birth_score = track_birth_score
        self.reset()

    def reset(self) -> None:
        """Forget every track."""
        self._slot_track_id: Int64[torch.Tensor, "batch_size num_temp_instances"] | None = None
        self._query_track_id: Int64[torch.Tensor, "batch_size num_queries"] | None = None
        self._next_track_id = 0

    def begin_frame(
        self,
        lane_continues: Bool[torch.Tensor, " batch_size"],
        query_index: Int64[torch.Tensor, "batch_size num_temp_instances"] | None,
    ) -> None:
        """Carry the track ids into the cached slots and end the tracks of the lanes that restart.

        Args:
            lane_continues: Whether every lane continues its stream ``(B,)``.
            query_index: Query index of every slot the bank cached at the previous frame
                ``(B, K)``, None at the first frame.
        """
        self._slot_track_id = self.layout.carry(self._query_track_id, query_index, lane_continues)

    def __call__(
        self, scores: Float[torch.Tensor, "batch_size num_queries"]
    ) -> Int64[torch.Tensor, "batch_size num_queries"]:
        """Give every query the track of its slot or a new track when it is confident enough.

        Args:
            scores: Detection score of every query ``(B, N)``.

        Returns:
            Track id of every query ``(B, N)``, -1 for queries without a track.
        """
        track_ids = self.layout.lead(self._slot_track_id, scores.shape[1])
        births = (scores >= self.track_birth_score) & (track_ids < 0)
        num_births = int(births.sum())
        track_ids[births] = torch.arange(
            self._next_track_id, self._next_track_id + num_births, device=scores.device
        )
        self._next_track_id += num_births
        self._query_track_id = track_ids
        return track_ids
