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

"""Metric settings of the classes of a dataset family.

A class catalog holds one row per class name with the settings the metrics read for that class.
A model trains some of the classes of the catalog. A class table selects the rows of the classes
a model trains and lays their settings out in label order, one entry per class, so a trained
class the catalog does not list stops the run instead of being evaluated with made up settings.
The suites and the collision provider read the table by label. A group follows the order the
catalog first names it in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Self, TypeVar

import numpy as np
import torch
from jaxtyping import Float32, Int64
from pydantic import BaseModel, ConfigDict, model_validator

from autoware_ml.types.metrics import MotionModel


class Detection3DClassProfile(BaseModel):
    """
    Metric settings of one detection class, as a catalog row spells them.

    Attributes:
      group: Behaviour group the grouped metrics fold the class into.
      max_distance: Distance in meters up to which the class is evaluated.
      motion_model: Motion model of the class in the collision metrics.
      max_speed: Max speed in meters per second, set for exactly the omnidirectional classes.
      partial_detection: Whether the partial detection score checks the boxes of the class
        against the semantic masks.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str
    max_distance: float
    motion_model: MotionModel
    max_speed: float | None = None
    partial_detection: bool = False

    @model_validator(mode="after")
    def _check_settings(self) -> Self:
        """Check the distance and that the max speed comes with the omnidirectional model."""
        if self.max_distance <= 0.0:
            raise ValueError(f"max_distance must be positive, got {self.max_distance}.")
        if (self.motion_model == MotionModel.OMNIDIRECTIONAL) != (self.max_speed is not None):
            raise ValueError(
                f"max_speed is set for exactly the {MotionModel.OMNIDIRECTIONAL.value} classes, got "
                f"{self.max_speed} for a {self.motion_model.value} class."
            )
        return self


class Segmentation3DClassProfile(BaseModel):
    """
    Metric settings of one segmentation class, as a catalog row spells them.

    Attributes:
      group: Behaviour group the grouped metrics fold the class into.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str


ClassProfile = TypeVar("ClassProfile", Detection3DClassProfile, Segmentation3DClassProfile)


def _profiles(
    catalog: Mapping[str, Mapping[str, Any]],
    class_names: Sequence[str],
    profile_type: type[ClassProfile],
) -> list[ClassProfile]:
    """
    Read the catalog rows of the trained classes.

    Args:
      catalog: Class name to its settings.
      class_names: Classes the model trains, in label order.
      profile_type: Profile the rows of the catalog are read into.

    Returns:
      list[ClassProfile]: The settings of every trained class, in label order.
    """
    missing = [name for name in class_names if name not in catalog]
    if missing:
        raise ValueError(f"The class catalog has no row for the trained classes {missing}.")
    return [profile_type.model_validate(dict(catalog[name])) for name in class_names]


def _group_columns(
    catalog: Mapping[str, Mapping[str, Any]], class_names: Sequence[str], groups: Sequence[str]
) -> tuple[tuple[str, ...], Int64[np.ndarray, " num_classes"]]:
    """
    Lay the behaviour groups of the trained classes out by label.

    Args:
      catalog: Class name to its settings, its order is the order of the groups.
      class_names: Classes the model trains, in label order.
      groups: Group of every trained class, in label order.

    Returns:
      tuple[tuple[str, ...], Int64[np.ndarray, " num_classes"]]: The group names in the order
      the catalog first names them among the trained classes, and the index of the group of
      every class.
    """
    group_of = dict(zip(class_names, groups, strict=True))
    group_names = tuple(dict.fromkeys(group_of[name] for name in catalog if name in group_of))
    group_index = np.array([group_names.index(group) for group in groups], dtype=np.int64)
    return group_names, group_index


class ClassTable(BaseModel):
    """
    The classes a model trains and their behaviour groups, in label order.

    The groups are a full taxonomy: every class belongs to exactly one group and a group of one
    class is allowed, so the grouped metrics remap the whole label space and confusion inside a
    group counts as correct.

    Attributes:
      class_names: Classes the model trains, the position of a name is its label.
      group_names: Behaviour groups of the classes, the position of a name is the grouped label.
      group_index: Grouped label of every class, the lookup the labels are folded through.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    class_names: tuple[str, ...]
    group_names: tuple[str, ...]
    group_index: Int64[np.ndarray, " num_classes"]

    @model_validator(mode="after")
    def _check_groups(self) -> Self:
        """Check that the groups partition the classes and share no name with them."""
        if self.group_index.shape[0] != len(self.class_names):
            raise ValueError(
                f"group_index describes {self.group_index.shape[0]} classes, class_names "
                f"{len(self.class_names)}."
            )
        if sorted(set(self.group_index.tolist())) != list(range(len(self.group_names))):
            raise ValueError(
                f"group_index must point every class at one of the {len(self.group_names)} "
                f"groups and leave no group empty, got {self.group_index.tolist()}."
            )
        collisions = sorted(set(self.group_names) & set(self.class_names))
        if collisions:
            raise ValueError(f"The group names {collisions} collide with trained classes.")
        return self


class Detection3DClassTable(ClassTable):
    """
    The detection classes a model trains with their metric settings, in label order.

    Attributes:
      max_distances: Distance in meters up to which every class is evaluated.
      motion_models: Motion model of every class in the collision metrics.
      max_speeds: Max speed of every class in meters per second, ``None`` for the classes that
        are not omnidirectional.
    """

    max_distances: Float32[torch.Tensor, " num_classes"]
    motion_models: tuple[MotionModel, ...]
    max_speeds: tuple[float | None, ...]

    @model_validator(mode="after")
    def _check_rows(self) -> Self:
        """Check that every setting has one entry per class."""
        for name, count in (
            ("max_distances", self.max_distances.shape[0]),
            ("motion_models", len(self.motion_models)),
            ("max_speeds", len(self.max_speeds)),
        ):
            if count != len(self.class_names):
                raise ValueError(
                    f"{name} describes {count} classes, class_names {len(self.class_names)}."
                )
        return self

    @classmethod
    def from_catalog(
        cls, catalog: Mapping[str, Mapping[str, Any]], class_names: Sequence[str]
    ) -> Self:
        """
        Build the table of the detection classes a model trains.

        Args:
          catalog: Detection class name to its settings.
          class_names: Detection classes the model trains, in label order.

        Returns:
          Self: The table.
        """
        profiles = _profiles(catalog, class_names, Detection3DClassProfile)
        group_names, group_index = _group_columns(
            catalog, class_names, [profile.group for profile in profiles]
        )
        return cls(
            class_names=tuple(class_names),
            group_names=group_names,
            group_index=group_index,
            max_distances=torch.tensor(
                [profile.max_distance for profile in profiles], dtype=torch.float32
            ),
            motion_models=tuple(profile.motion_model for profile in profiles),
            max_speeds=tuple(profile.max_speed for profile in profiles),
        )


class Segmentation3DClassTable(ClassTable):
    """The segmentation classes a model trains with their behaviour groups, in label order."""

    @classmethod
    def from_catalog(
        cls, catalog: Mapping[str, Mapping[str, Any]], class_names: Sequence[str]
    ) -> Self:
        """
        Build the table of the segmentation classes a model trains.

        Args:
          catalog: Segmentation class name to its settings.
          class_names: Segmentation classes the model trains, in label order.

        Returns:
          Self: The table.
        """
        profiles = _profiles(catalog, class_names, Segmentation3DClassProfile)
        group_names, group_index = _group_columns(
            catalog, class_names, [profile.group for profile in profiles]
        )
        return cls(class_names=tuple(class_names), group_names=group_names, group_index=group_index)


def partial_detection_classes(
    catalog: Mapping[str, Mapping[str, Any]], class_names: Sequence[str]
) -> list[str]:
    """
    Trained detection classes the partial detection score checks.

    Args:
      catalog: Detection class name to its settings.
      class_names: Detection classes the model trains.

    Returns:
      list[str]: The checked classes in class order.
    """
    profiles = _profiles(catalog, class_names, Detection3DClassProfile)
    return [
        name
        for name, profile in zip(class_names, profiles, strict=True)
        if profile.partial_detection
    ]
