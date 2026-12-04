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

"""Enumeration of the motion models of collision participants."""

from enum import StrEnum, auto


class MotionModel(StrEnum):
    """
    Reachable-set shape of a collision participant.

    Attributes:
      WHEELED: Agent bound to a road surface, reaching along kinematically feasible arcs.
      OMNIDIRECTIONAL: Agent free to move any direction, reaching an isotropic disc.
      STATIC: Agent that never moves and keeps its own footprint.
    """

    WHEELED = auto()
    OMNIDIRECTIONAL = auto()
    STATIC = auto()


class MatchCost(StrEnum):
    """
    Cost the detection matching pairs a prediction with a ground truth box by.

    Attributes:
      CENTER: BEV center distance in meters, the nuScenes matching.
      CORNER: Mean BEV corner distance in meters, which also charges size and yaw errors.
    """

    CENTER = auto()
    CORNER = auto()


class VOCAveragingMode(StrEnum):
    """
    How the Pascal VOC AP integrates the precision-recall curve of a class.

    Attributes:
      ELEVEN_POINTS: Mean of the highest precision at a recall of at least 0, 0.1, ..., 1, the
        ``11points`` of VOC 2007 and of the ``VOCMetric`` of mmdet, which AWML reports.
      AREA: Exact area under the monotone precision envelope, the ``area`` of VOC 2010.
    """

    ELEVEN_POINTS = auto()
    AREA = auto()
