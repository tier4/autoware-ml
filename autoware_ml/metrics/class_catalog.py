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

A class catalog holds one row per class name with the settings the metrics read for that class,
and reads every row into a class profile. A model trains some of the classes of the catalog. A
class table selects the rows of the classes a model trains and lays their settings out in label
order, one entry per class, so a trained class the catalog does not list stops the run instead of
being evaluated with made up settings. The suites and the collision provider read the table by
label. A group follows the order the catalog first names it in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
import torch
from jaxtyping import Float64, Int64
from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, model_validator

from autoware_ml.types.metrics import MotionModel

# A class catalog as a config spells it: class name to its settings, a setting being a group or
# motion model name, a distance or speed, or a flag.
CatalogRows = Mapping[str, Mapping[str, str | float | bool]]


class ClassProfile(BaseModel):
    """
    Metric settings of one class, as a catalog row spells them.

    Attributes:
      group: Behaviour group the grouped metrics fold the class into.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str


class Detection3DClassProfile(ClassProfile):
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

    # The numbers and the flag are strict, so a quoted value such as "50" raises instead of
    # being converted. The model as a whole is not: a row names its motion model as a string.
    max_distance: StrictFloat
    motion_model: MotionModel
    max_speed: StrictFloat | None = None
    partial_detection: StrictBool = False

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


class Segmentation3DClassProfile(ClassProfile):
    """Metric settings of one segmentation class, as a catalog row spells them."""


# The catalogs are frozen in the class definition, not in model_config: the type checkers read
# only the keyword, and they let a task catalog narrow ``rows`` to its own profile only when the
# field is read-only.
class ClassCatalog(BaseModel, frozen=True):
    """
    The class catalog of one task of a dataset family, every row read into its profile.

    Attributes:
      rows: Class name to its metric settings, in the order the catalog lists the classes.
    """

    model_config = ConfigDict(extra="forbid")

    rows: Mapping[str, ClassProfile]

    def check_listed(self, class_names: Sequence[str]) -> None:
        """
        Check that the catalog lists every trained class.

        Args:
          class_names: Classes the model trains.
        """
        missing = [name for name in class_names if name not in self.rows]
        if missing:
            raise ValueError(f"The class catalog has no row for the trained classes {missing}.")

    def profiles(self, class_names: Sequence[str]) -> tuple[ClassProfile, ...]:
        """
        Select the rows of the trained classes.

        Args:
          class_names: Classes the model trains, in label order.

        Returns:
          tuple[ClassProfile, ...]: The settings of every trained class, in label order.
        """
        self.check_listed(class_names)
        return tuple(self.rows[name] for name in class_names)

    def group_columns(
        self, class_names: Sequence[str]
    ) -> tuple[tuple[str, ...], Int64[np.ndarray, " num_classes"]]:
        """
        Lay the behaviour groups of the trained classes out by label.

        Args:
          class_names: Classes the model trains, in label order.

        Returns:
          tuple[tuple[str, ...], Int64[np.ndarray, " num_classes"]]: The group names in the
          order the catalog first names them among the trained classes, and the index of the
          group of every class.
        """
        groups = [profile.group for profile in self.profiles(class_names)]
        trained = set(class_names)
        group_names = tuple(
            dict.fromkeys(profile.group for name, profile in self.rows.items() if name in trained)
        )
        group_index = np.array([group_names.index(group) for group in groups], dtype=np.int64)
        return group_names, group_index


# The type checkers reject a non-frozen class that inherits from a frozen one, so the keyword is
# repeated although pydantic inherits it.
class Detection3DClassCatalog(ClassCatalog, frozen=True):
    """
    The detection class catalog of a dataset family.

    Attributes:
      rows: Detection class name to its metric settings, in catalog order.
    """

    rows: Mapping[str, Detection3DClassProfile]

    def profiles(self, class_names: Sequence[str]) -> tuple[Detection3DClassProfile, ...]:
        """
        Select the rows of the trained classes.

        Args:
          class_names: Detection classes the model trains, in label order.

        Returns:
          tuple[Detection3DClassProfile, ...]: The settings of every trained class, in label
          order.
        """
        self.check_listed(class_names)
        return tuple(self.rows[name] for name in class_names)


# Frozen for the type checkers, as Detection3DClassCatalog.
class Segmentation3DClassCatalog(ClassCatalog, frozen=True):
    """
    The segmentation class catalog of a dataset family.

    Attributes:
      rows: Segmentation class name to its metric settings, in catalog order.
    """

    rows: Mapping[str, Segmentation3DClassProfile]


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
        """Check that no class or group is listed twice and that the groups partition the classes.

        A group must not carry the name of a class either, their metric keys would collide.
        """
        for field, names in (("class_names", self.class_names), ("group_names", self.group_names)):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(f"{field} lists {duplicates} more than once.")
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

    def check_class_names(self, class_names: tuple[str, ...] | None) -> None:
        """
        Check that the table describes the classes of a suite, in the same label order.

        Args:
          class_names: Class names of the suite that reads the table.
        """
        if self.class_names != class_names:
            raise ValueError(
                f"class_table describes the classes {self.class_names}, class_names is "
                f"{class_names}."
            )


class Detection3DClassTable(ClassTable):
    """
    The detection classes a model trains with their metric settings, in label order.

    Attributes:
      max_distances: Distance in meters up to which every class is evaluated.
      motion_models: Motion model of every class in the collision metrics.
      max_speeds: Max speed of every class in meters per second, ``None`` for the classes that
        are not omnidirectional.
    """

    max_distances: Float64[torch.Tensor, " num_classes"]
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
    def from_catalog(cls, catalog: CatalogRows, class_names: Sequence[str]) -> Self:
        """
        Build the table of the detection classes a model trains.

        Args:
          catalog: Detection class name to its settings.
          class_names: Detection classes the model trains, in label order.

        Returns:
          Self: The table.
        """
        class_catalog = Detection3DClassCatalog.model_validate({"rows": catalog})
        profiles = class_catalog.profiles(class_names)
        group_names, group_index = class_catalog.group_columns(class_names)
        return cls(
            class_names=tuple(class_names),
            group_names=group_names,
            group_index=group_index,
            max_distances=torch.tensor(
                [profile.max_distance for profile in profiles], dtype=torch.float64
            ),
            motion_models=tuple(profile.motion_model for profile in profiles),
            max_speeds=tuple(profile.max_speed for profile in profiles),
        )


class Segmentation3DClassTable(ClassTable):
    """The segmentation classes a model trains with their behaviour groups, in label order."""

    @classmethod
    def from_catalog(cls, catalog: CatalogRows, class_names: Sequence[str]) -> Self:
        """
        Build the table of the segmentation classes a model trains.

        Args:
          catalog: Segmentation class name to its settings.
          class_names: Segmentation classes the model trains, in label order.

        Returns:
          Self: The table.
        """
        class_catalog = Segmentation3DClassCatalog.model_validate({"rows": catalog})
        group_names, group_index = class_catalog.group_columns(class_names)
        return cls(class_names=tuple(class_names), group_names=group_names, group_index=group_index)


def partial_detection_classes(catalog: CatalogRows, class_names: Sequence[str]) -> list[str]:
    """
    Trained detection classes the partial detection score checks.

    Args:
      catalog: Detection class name to its settings.
      class_names: Detection classes the model trains.

    Returns:
      list[str]: The checked classes in class order.
    """
    profiles = Detection3DClassCatalog.model_validate({"rows": catalog}).profiles(class_names)
    return [
        name
        for name, profile in zip(class_names, profiles, strict=True)
        if profile.partial_detection
    ]
