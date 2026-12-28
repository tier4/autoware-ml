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

"""State of the Sparse4D instance bank carried between frames."""

from __future__ import annotations

from typing import NamedTuple

import torch
from jaxtyping import Float, Int64


class BankState(NamedTuple):
    """Instances of one frame and the cached instances warped into it.

    Attributes:
        instance_feature: Fresh instance features.
        anchor: Fresh anchors.
        time_interval: Frame gap of every lane in seconds, the default gap for a lane that starts
            a stream.
        temp_feature: Cached instance features, zero for a lane that starts a stream.
        temp_anchor: Cached anchors warped into the frame, zero for such a lane.
        temp_valid: Continuity gate of every lane in ``{0, 1}``.
    """

    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    time_interval: Float[torch.Tensor, " batch_size"]
    temp_feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    temp_anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    temp_valid: Float[torch.Tensor, " batch_size"]


class GatedTemporalState(NamedTuple):
    """Cached state warped into the current frame, zero for the lanes that start a stream.

    Attributes:
        feature: Cached instance features.
        anchor: Cached anchors in the current frame.
        confidence: Cached instance confidences.
    """

    feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    confidence: Float[torch.Tensor, "batch_size num_temp_instances"]


class InstanceQueries(NamedTuple):
    """Instance features and anchors of a set of queries.

    Attributes:
        instance_feature: Instance feature of every query.
        anchor: Anchor of every query.
    """

    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_queries anchor_dim"]


class TemporalSelection(NamedTuple):
    """Most confident instances of a frame, the state of the next frame.

    Attributes:
        feature: Instance features of the state slots.
        anchor: Anchors of the state slots.
        confidence: Decayed confidences of the state slots.
        query_index: Query every state slot was selected from.
    """

    feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    confidence: Float[torch.Tensor, "batch_size num_temp_instances"]
    query_index: Int64[torch.Tensor, "batch_size num_temp_instances"]
