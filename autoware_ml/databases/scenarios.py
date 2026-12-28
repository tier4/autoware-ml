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

"""Dataset parameters, scenario data and the scenario splits of a dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any
from collections.abc import Iterator, Sequence, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    BeforeValidator,
    Field,
    GetCoreSchemaHandler,
    model_validator,
)
from pydantic_core import core_schema

from autoware_ml.types.dataset import SplitType


def path_adapter(path: str | Path) -> Path:
    """
    Adapter for pathlib. If the path is a string, convert it
    to a Path object.

    Args:
      path: Path to be adapted, can be a string or a Path object.

    Returns:
      Path: Adapted path.
    """

    if isinstance(path, str):
        return Path(path)
    return path


PathAdapter = Annotated[Path, BeforeValidator(path_adapter)]


class CategoryAliases(Mapping[str, str]):
    """
    Immutable mapping of raw category names to the names to resolve instead.

    Built from a copy of the given mapping, so changing that mapping afterwards changes neither
    the aliases nor the hash of the dataset parameters holding them. It has no mutating methods,
    pickles for the record generation workers and hashes by its entries.
    """

    def __init__(self, aliases: Mapping[str, str] | None = None) -> None:
        """
        Initialize the aliases from a copy of a mapping.

        Args:
          aliases: Raw category name to the name to resolve instead, none when omitted.
        """

        self._aliases = dict(aliases or {})

    def __getitem__(self, raw_name: str) -> str:
        """Name to resolve instead of a raw category name."""
        return self._aliases[raw_name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the aliased raw category names."""
        return iter(self._aliases)

    def __len__(self) -> int:
        """Number of aliased raw category names."""
        return len(self._aliases)

    def __hash__(self) -> int:
        """Hash the aliases by their sorted entries."""
        return hash(tuple(sorted(self._aliases.items())))

    def __repr__(self) -> str:
        """Representation listing the entries."""
        return f"{self.__class__.__name__}({self._aliases!r})"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """
        Validate a ``dict[str, str]`` and copy it into the aliases; serialize back to a dict.

        Args:
          source_type: The annotated type, this class.
          handler: Handler building the schema of the plain mapping.

        Returns:
          core_schema.CoreSchema: Schema accepting the aliases or a ``dict[str, str]``.
        """

        from_dict = core_schema.no_info_after_validator_function(cls, handler(dict[str, str]))
        return core_schema.union_schema(
            [core_schema.is_instance_schema(cls), from_dict],
            serialization=core_schema.plain_serializer_function_ser_schema(dict),
        )


class DatasetParams(BaseModel):
    """
    Parameters for a dataset, for example, sampling steps
    when preprocessing it.

    The last four fields are dataset options: settings that change which records are built
    from the dataset and what they hold. Only an option that differs from its default enters
    the cache hash (see :meth:`_options_hash_repr`), so a dataset that keeps the defaults keeps
    its record table.

    Attributes:
      dataset_name: Name of the dataset.
      sample_steps: Number of steps to sample.
      require_semantic_mask: Keep only the samples whose lidar frame has a semantic
        segmentation mask. For a dataset that is labelled at a lower rate than it was
        recorded, such as one labelled frame in ten, so the records hold the labelled samples
        only. ``sample_steps`` then strides over the labelled samples. Read by the T4Dataset
        records generator only; the other databases reject it.
      category_aliases: Rename raw mask categories before the vocabulary resolves them, raw
        name to the name to resolve instead. For a dataset whose category names mean
        something else than the same names elsewhere, for example an older annotation
        specification whose ``sidewalk`` still contains the curbs. The records carry the
        renamed categories. Stored as an immutable copy. Read by the T4Dataset records
        generator only; the other databases reject it.
      non_key_frames: Also serve the lidar frames between the key frames, without annotations,
        so a temporal model can run on the full stream of a key frame annotated scene. Every
        ``sample_steps``-th key frame keeps its annotations, the other key frames are served
        like the frames between them. Served by T4Dataset only, the other databases refuse it.
      camera_history_frames: Number of earlier frames of every camera stored with a record, in
        place of the past key frames. The earlier frames of a camera are all its frames before
        the one at the sample time, key frames or not, so a test can serve a camera late by
        any multiple of its frame period. Their calibration is composed against the lidar
        frame of the record. 0 stores the past key frames. Read by the T4Dataset records
        generator only; the other databases reject it.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    dataset_name: str
    sample_steps: int = Field(ge=1)
    require_semantic_mask: bool = False
    category_aliases: CategoryAliases = Field(default_factory=CategoryAliases)
    non_key_frames: bool = False
    camera_history_frames: int = Field(default=0, ge=0)

    def __str__(self) -> str:
        """String representation of the database version."""
        return (
            f"DatasetParams(dataset_name={self.dataset_name}, sample_steps={self.sample_steps}, "
            f"non_key_frames={self.non_key_frames}, "
            f"camera_history_frames={self.camera_history_frames})"
        )

    @property
    def hash_repr(self) -> str:
        """
        Representation of every field that changes the records built from the dataset, used by
        the database cache hash. Kept apart from ``__str__``, which is free to change for logging.

        Returns:
          str: Content representation of the parameters.
        """

        return (
            f"DatasetParams(dataset_name={self.dataset_name!r}, sample_steps={self.sample_steps}"
            f"{self._options_hash_repr()})"
        )

    def __eq__(self, other: DatasetParams) -> bool:
        """Compare two database versions by their version and settings."""
        return (
            self.dataset_name == other.dataset_name
            and self.sample_steps == other.sample_steps
            and self._options_hash_repr() == other._options_hash_repr()
        )

    def __hash__(self) -> int:
        """Hash the database version by its version and settings."""
        return hash(str(self))

    def reject_dataset_options(self, database_name: str) -> None:
        """
        Reject the dataset options for a database whose records generator does not read them.

        Only the T4 records generator reads the dataset options. Another database would accept
        them silently while they change the cache hash and nothing else.

        Args:
          database_name: Name of the database, for the error message.

        Raises:
          ValueError: Raised when an option differs from its default.
        """

        options = {
            "require_semantic_mask": self.require_semantic_mask,
            "category_aliases": self.category_aliases,
            "non_key_frames": self.non_key_frames,
            "camera_history_frames": self.camera_history_frames,
        }
        set_options = [name for name, value in options.items() if value]
        if set_options:
            raise ValueError(
                f"{database_name} does not read the dataset options {set_options} set for "
                f"dataset {self.dataset_name!r}; only the T4Dataset records generator does."
            )

    def _options_hash_repr(self) -> str:
        """
        Part of :attr:`hash_repr` for the dataset options that differ from their defaults.

        An option at its default is left out, so adding an option does not change the hash of
        the datasets that do not use it.

        Returns:
          str: The options as ``, name=value`` items, empty when all are at their default.
        """

        options = []
        if self.require_semantic_mask:
            options.append(f", require_semantic_mask={self.require_semantic_mask}")
        if self.category_aliases:
            options.append(f", category_aliases={sorted(self.category_aliases.items())}")
        if self.non_key_frames:
            options.append(f", non_key_frames={self.non_key_frames}")
        if self.camera_history_frames:
            options.append(f", camera_history_frames={self.camera_history_frames}")
        return "".join(options)


class ScenarioData(BaseModel):
    """
    Class to store the scenario data for a single scenario.
    Note that one ScenarioData object can have multiple samples/frames
    in the scenario.

    Attributes:
      dataset_params: Parameters of the dataset the scenario belongs to.
      scenario_id: ID of the scenario.
      scenario_version: Version of the scenario.
      vehicle_type: Type of the vehicle.
      location: Location of the scenario.
      traffic_cone_barrier_bbox_status: Whether traffic cones and barriers are annotated in the
          scenario.
    """

    # Set model config to frozen and strict
    model_config = ConfigDict(frozen=True, strict=True)

    dataset_params: DatasetParams
    scenario_id: str
    scenario_version: str
    vehicle_type: str | None = None
    location: str | None = None
    # This is a temporary fix for T4Dataset
    traffic_cone_barrier_bbox_status: bool | None = None

    def __str__(self) -> str:
        """
        String representation of the scenario data.

        Returns:
          str: String representation of the scenario data.
        """

        return (
            f"ScenarioData(dataset_params={self.dataset_params}, "
            f"scenario_id={self.scenario_id}, "
            f"scenario_version={self.scenario_version}, "
            f"vehicle_type={self.vehicle_type}, "
            f"location={self.location}, "
            f"traffic_cone_barrier_bbox_status={self.traffic_cone_barrier_bbox_status})"
        )

    @property
    def hash_repr(self) -> str:
        """
        Representation of every field that changes the records built from the scenario, used by
        the database cache hash. Every field is listed explicitly, including the traffic cone /
        barrier annotation flag the records carry per frame.

        Returns:
          str: Content representation of the scenario.
        """

        return (
            f"ScenarioData(dataset_params={self.dataset_params.hash_repr}, "
            f"scenario_id={self.scenario_id!r}, "
            f"scenario_version={self.scenario_version!r}, "
            f"vehicle_type={self.vehicle_type!r}, "
            f"location={self.location!r}, "
            f"traffic_cone_barrier_bbox_status={self.traffic_cone_barrier_bbox_status!r})"
        )

    def __eq__(self, other: ScenarioData) -> bool:
        """
        Compare two scenario data by their version and scenario IDs.

        Returns:
          bool: True if the scenario data are equal, False otherwise.
        """

        return (
            self.dataset_params == other.dataset_params
            and self.scenario_id == other.scenario_id
            and self.scenario_version == other.scenario_version
            and self.vehicle_type == other.vehicle_type
            and self.location == other.location
            and self.traffic_cone_barrier_bbox_status == other.traffic_cone_barrier_bbox_status
        )

    def __hash__(self) -> int:
        """
        Hash the scenario data by its version and scenario IDs.

        Returns:
          int: Hash of the scenario data.
        """

        return hash(str(self))


class Scenarios(BaseModel):
    """
    Scenario datasets class. This class is used to store the scenario data for a dataset.

    Attributes:
      scenario_root_path: Root path where the scenario yaml files are stored.
      dataset_params: Parameters for the dataset.
      scenario_data: Dictionary of split type to a list of ScenarioData.
    """

    # Set model config to frozen and strict
    model_config = ConfigDict(frozen=True, strict=True)

    scenario_root_path: PathAdapter  # Root path where the scenario yaml files are stored
    dataset_params: Sequence[DatasetParams]
    scenario_data: Mapping[SplitType, Sequence[ScenarioData]] | None = None

    def __str__(self) -> str:
        """
        String representation of the scenarios.

        Returns:
          str: String representation of the scenarios.
        """

        string = f"Scenarios(scenario_root_path={str(self.scenario_root_path)}"
        string += "dataset_params=("
        for dataset_param in self.dataset_params:
            string += f"{dataset_param}, "
        string += "), "
        string += "scenario_data=("
        for split, scenario_data in self.scenario_data.items():
            string += f"{split}: {scenario_data}, "
        string += "))"
        return string

    @property
    def hash_repr(self) -> str:
        """
        Get the representation of the scenarios that identifies their content.

        ``scenario_root_path`` is deliberately left out to align different nodes with the same
        scenarios at different paths, and they must agree on this representation.

        Returns:
          str: Content representation of the scenarios.
        """

        dataset_params = ", ".join(dataset_param.hash_repr for dataset_param in self.dataset_params)
        scenario_data = ", ".join(
            f"{split}: [{', '.join(data.hash_repr for data in split_data)}]"
            for split, split_data in self.scenario_data.items()
        )
        return f"Scenarios(dataset_params=({dataset_params}), scenario_data=({scenario_data}))"

    def __eq__(self, other: Scenarios) -> bool:
        """
        Compare two scenarios by their version and scenario IDs.

        Returns:
          bool: True if the scenarios are equal, False otherwise.
        """

        return (
            self.scenario_root_path == other.scenario_root_path
            and self.dataset_params == other.dataset_params
            and self.scenario_data == other.scenario_data
        )

    def __hash__(self) -> int:
        """
        Hash the scenarios by their version and scenario IDs.

        Returns:
          int: Hash of the scenarios.
        """

        return hash(str(self))

    @model_validator(mode="after")
    def build_scenarios(self) -> Scenarios:
        """
        Definition of the logic to build Scenarios for a dataset.

        Returns:
          Scenarios: Scenarios class instance.
        """

        raise NotImplementedError("Subclasses must implement build_scenarios()!")

    def get_all_scenario_data(self) -> Sequence[ScenarioData]:
        """
        Get all scenario data from all splits.

        Returns:
          Sequence[ScenarioData]: Sequence of scenario data.
        """

        return [scenario_data for split in self.scenario_data.values() for scenario_data in split]
