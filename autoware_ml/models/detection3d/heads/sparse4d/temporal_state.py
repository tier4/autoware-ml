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

"""Temporal state of the Sparse4D head at the boundary of the export graph."""

from __future__ import annotations

from typing import NamedTuple

import torch
from jaxtyping import Float, Int64


class TemporalStateInputs(NamedTuple):
    """Instance bank state of the last frame at the temporal export graph boundary.

    A reset feeds zeros and ``temp_valid = 0``.

    Attributes:
        temp_instance_feature: Cached instance features.
        temp_anchor: Cached anchors in the previous frame.
        temp_confidence: Cached instance confidences.
        temp_valid: Continuity gate of every lane in ``{0, 1}``.
        time_interval: Frame gap of every lane in seconds.
        prev2current: Transform from the previous into the current frame of every lane.
    """

    temp_instance_feature: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    temp_anchor: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    temp_confidence: Float[torch.Tensor, "batch_size num_temp_instances"]
    temp_valid: Float[torch.Tensor, " batch_size"]
    time_interval: Float[torch.Tensor, " batch_size"]
    prev2current: Float[torch.Tensor, "batch_size 4 4"]


class Sparse4DFrameOutputs(NamedTuple):
    """Last layer outputs of one frame of the temporal export graph and the next bank state.

    The field names are the graph output names.

    Attributes:
        classification: Class logits of every query.
        prediction: Anchor state of every query.
        quality: Centerness and yawness logits of every query.
        instance_feature: Instance feature of every query.
        temp_instance_feature_out: Instance features of the state slots of the next frame.
        temp_anchor_out: Anchors of the state slots.
        temp_confidence_out: Confidences of the state slots.
        temp_query_index_out: Query every state slot was selected from, the runtime carries its
            track ids into the slots.
    """

    classification: Float[torch.Tensor, "batch_size num_queries num_classes"]
    prediction: Float[torch.Tensor, "batch_size num_queries anchor_dim"]
    quality: Float[torch.Tensor, "batch_size num_queries 2"]
    instance_feature: Float[torch.Tensor, "batch_size num_queries embed_dims"]
    temp_instance_feature_out: Float[torch.Tensor, "batch_size num_temp_instances embed_dims"]
    temp_anchor_out: Float[torch.Tensor, "batch_size num_temp_instances anchor_dim"]
    temp_confidence_out: Float[torch.Tensor, "batch_size num_temp_instances"]
    temp_query_index_out: Int64[torch.Tensor, "batch_size num_temp_instances"]


# Instance bank state at the temporal export graph boundary
TEMPORAL_STATE_INPUT_NAMES = TemporalStateInputs._fields


TEMPORAL_STATE_OUTPUT_NAMES = (
    "temp_instance_feature_out",
    "temp_anchor_out",
    "temp_confidence_out",
)


# Query every state slot was selected from, the runtime carries its track ids into the slots
TEMPORAL_QUERY_INDEX_OUTPUT_NAME = "temp_query_index_out"
