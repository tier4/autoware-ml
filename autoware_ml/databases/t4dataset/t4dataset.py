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

"""T4 database and the parallel generation of its records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import time
from types import MappingProxyType

import polars as pl
from tqdm import tqdm

from autoware_ml.databases.base_database import BaseDatabase
from autoware_ml.databases.database_interface import DatabaseInterface
from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.dataset_schemas import DatasetRecord
from autoware_ml.databases.t4dataset.t4records_generator import MAX_SWEEPS, T4RecordsGenerator
from autoware_ml.databases.t4dataset.t4scenarios import T4Scenarios
from autoware_ml.databases.box2d_pipelines.box2d_pipeline import Box2DPipeline
from autoware_ml.databases.box3d_pipelines.box3d_pipeline import Box3DPipeline
from autoware_ml.databases.taxonomy import LabelVocabulary
from autoware_ml.types.sensor import LidarChannel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class T4RecordsGeneratorWorkerParams:
    """
    Parameters for each scenario in T4Dataset to be
    processed by T4RecordsGenerator.

    Attributes:
      database_root_path: Root path of the T4 database.
      scenario_data: Scenario data.
      lidar_channel: Lidar channel each sample is keyed on.
      lidar_pointcloud_num_features: Number of features in the lidar pointcloud.
      box_annotation_dir: Directory of each scene with the category and instance tables to read
        the 3D box names from. The 2D boxes take their names from the annotation/ tables, which
        the object_ann category tokens point into.
      box3d_pipelines: List of box 3D pipelines to process the box 3D annotations.
      box2d_pipelines: List of box 2D pipelines to process the 2D box annotations of the
        camera images, None for a database without 2D boxes.
    """

    database_root_path: str
    scenario_data: ScenarioData
    lidar_channel: LidarChannel
    lidar_pointcloud_num_features: int
    box_annotation_dir: str
    box3d_pipelines: Sequence[Box3DPipeline]
    box2d_pipelines: Sequence[Box2DPipeline] | None


@dataclass(frozen=True)
class T4ScenarioRecords:
    """
    Records of one scenario and the raw mask category names of its scene.

    Attributes:
      dataset_params: Parameters of the dataset the scenario belongs to.
      records: Dataset records of the scenario.
      mask_category_names: Raw names of the categories the semantic masks of the scene index,
        before the category aliases of the dataset rename them.
    """

    dataset_params: DatasetParams
    records: Sequence[DatasetRecord]
    mask_category_names: frozenset[str]


def _apply_t4_records_generator(
    t4_records_generator_worker_params: T4RecordsGeneratorWorkerParams,
) -> T4ScenarioRecords:
    """
    Submit T4 records generator to the worker pool for a worker to process.

    Args:
      t4_records_generator_worker_params: T4 records generator worker parameters.
    Returns:
      T4ScenarioRecords: Records of the scenario and the raw mask category names of its scene.
    """

    # Construct T4 records generator
    t4_records_generator = T4RecordsGenerator(
        database_root_path=t4_records_generator_worker_params.database_root_path,
        scenario_data=t4_records_generator_worker_params.scenario_data,
        lidar_channel=t4_records_generator_worker_params.lidar_channel,
        lidar_pointcloud_num_features=(
            t4_records_generator_worker_params.lidar_pointcloud_num_features
        ),
        box_annotation_dir=t4_records_generator_worker_params.box_annotation_dir,
        box3d_pipelines=t4_records_generator_worker_params.box3d_pipelines,
        box2d_pipelines=t4_records_generator_worker_params.box2d_pipelines,
    )
    # Generate DatasetRecords
    return T4ScenarioRecords(
        dataset_params=t4_records_generator_worker_params.scenario_data.dataset_params,
        records=t4_records_generator.generate_dataset_records(),
        mask_category_names=t4_records_generator.mask_category_names(),
    )


class T4Dataset(BaseDatabase):
    """T4Dataset class."""

    def __init__(
        self,
        version: str,
        root_path: str,
        scenarios: MappingProxyType[str, T4Scenarios],
        cache_path: str,
        cache_file_prefix_name: str,
        num_workers: int,
        lidar_channel: str,
        lidar_pointcloud_num_features: int,
        vocabulary: LabelVocabulary,
        box3d_pipelines: Sequence[Box3DPipeline],
        box2d_pipelines: Sequence[Box2DPipeline] | None,
        lidar_intensity_scale: float,
        box_annotation_dir: str,
    ) -> None:
        """
        Initialize T4 dataset. Please refer to the BaseDatabase class for more details.

        Args:
          version: Version of the dataset.
          root_path: Root path where the actual annotation files are stored.
          scenarios: Scenario configurations for each scenario in {'scenario_group_name': scenario_config}.
          cache_path: Path to cache the dataset records.
          cache_file_prefix_name: Prefix name of the cache file, it will be <cache_file_prefix_name>_<dataset_hash>.parquet
          num_workers: Number of workers to use for processing the dataset.
          lidar_channel: Lidar channel each sample is keyed on.
          lidar_pointcloud_num_features: Number of features in the lidar pointcloud.
          vocabulary: Vocabulary of the raw box labels of the recordings.
          box3d_pipelines: List of box 3D pipelines to process the box 3D annotations.
          box2d_pipelines: List of box 2D pipelines to process the 2D box annotations of the
            camera images. None for a database without 2D boxes, the default of the T4
            databases: a scene's object_ann table may cover only some cameras or classes, so
            only a 2D detection database, whose scenes are annotated on every camera, reads it.
          lidar_intensity_scale: Intensity value of the strongest return in the stored point
            clouds.
          box_annotation_dir: Directory of each scene with the category and instance tables to read
            the 3D box names from. The 2D boxes take their names from the annotation/ tables, which
            the object_ann category tokens point into.
        """

        logger.info("Initializing T4 dataset...")
        super().__init__(
            version=version,
            root_path=root_path,
            cache_path=cache_path,
            cache_file_prefix_name=cache_file_prefix_name,
            num_workers=num_workers,
            vocabulary=vocabulary,
            box3d_pipelines=box3d_pipelines,
            lidar_intensity_scale=lidar_intensity_scale,
            lidar_pointcloud_num_features=lidar_pointcloud_num_features,
        )
        self._scenarios = scenarios
        self._lidar_channel = LidarChannel(lidar_channel)
        self._box_annotation_dir = box_annotation_dir
        self._box2d_pipelines = box2d_pipelines

    def __str__(self) -> str:
        """
        String representation of the database.

        Returns:
          str: String representation of the database.
        """

        string = (
            f"T4Dataset(version={self._version}, "
            f"root_path={str(self._root_path)}, "
            f"cache path={str(self._cache_path)}, "
            f"cache file prefix name={self._cache_file_prefix_name}, "
            f"lidar_channel={self._lidar_channel.value}, "
            f"lidar_pointcloud_num_features={self._lidar_pointcloud_num_features}, "
            f"box_annotation_dir={self._box_annotation_dir}, "
            f"box3d_pipelines=[{', '.join([str(pipeline) for pipeline in self._box3d_pipelines])}], "
            f"box2d_pipelines={self._box2d_pipelines_repr()}, "
            f"{self.scenarios_string_repr}"
            f")"
        )
        return string

    @property
    def hash_fields(self) -> Mapping[str, str]:
        """
        Get the explicit content fields that identify the cached records of the database.

        Extends the base fields with the lidar channel and annotation directory the records
        are built from, the 2D box pipelines, and the sweep window the records generator stores
        per sample. The root path stays out: the records store paths relative to it and are
        re-rooted when read.

        Returns:
          Mapping[str, str]: Field name to its content representation, in a fixed order.
        """

        return {
            **super().hash_fields,
            "lidar_channel": self._lidar_channel.value,
            "box_annotation_dir": self._box_annotation_dir,
            "box2d_pipelines": self._box2d_pipelines_repr(),
            "max_sweeps": str(MAX_SWEEPS),
        }

    def _box2d_pipelines_repr(self) -> str:
        """
        Render the box 2D pipelines for the string representation and the hash fields.

        Returns:
          str: ``None`` for a database without 2D boxes, else the pipelines in brackets.
        """

        if self._box2d_pipelines is None:
            return "None"
        return "[" + ", ".join(map(str, self._box2d_pipelines)) + "]"

    def __eq__(self, other: DatabaseInterface) -> bool:
        """
        Compare two databases by their version and scenario IDs.

        Returns:
          bool: True if the databases are equal, False otherwise.
        """

        if not isinstance(other, T4Dataset):
            return False
        return str(self) == str(other)

    def process_scenario_records(self) -> None:
        """
        Process scenario records from the database.

        Returns:
          Sequence[DatasetRecord]: Sequence of dataset records.
        """

        # Start the timer
        start_time = time.perf_counter()

        # 1) Get the polar schema and check if the caches exist
        polars_schema = self.get_polars_schema()
        logger.info(f"Parquet schema: {polars_schema}")

        df_hash = self.database_hash
        df_cache_path = self.cache_file_path
        if df_cache_path.exists():
            logger.info(f"Cache file {df_cache_path} already exists, skip generating the caches")
            return

        # 1) Read all unique scenario data
        unique_scenario_data = self.get_unique_scenario_data()
        logger.info(
            f"Processing a total of {len(unique_scenario_data)} unique scenarios in T4Dataset"
        )

        # 2) Send the list to the multiprocessing or single processing the scenario
        # samples/frames
        scenario_sample_records = self._run_t4records_generator(unique_scenario_data)
        logger.info(f"Processed {len(scenario_sample_records)} scenario sample records")

        # 3) Save the scenario sample records to a polars .parquet file
        # Dump to a list of dictionaries to make it safer since it's using Pydantic.BaseModel
        scenario_dict_records = [record.to_dictionary() for record in scenario_sample_records]

        # 4) Get the polar schema
        polars_schema = self.get_polars_schema()
        logger.info(f"Parquet schema: {polars_schema}")

        # 5) Save the scenario sample records to a polars .parquet file
        df = pl.DataFrame(scenario_dict_records, schema=polars_schema)
        df.write_parquet(df_cache_path)
        logger.info(f"Saved the database cache to {df_cache_path} with the hash: {df_hash}")

        # End the timer
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        logger.info(
            f"Elapsed time to process scenario records: {elapsed:.4f} seconds for the database: {self.version}"
        )

    def _run_t4records_generator(
        self, scenario_data: MappingProxyType[str, ScenarioData]
    ) -> Sequence[DatasetRecord]:
        """
        Multi-process scenario records from the database.

        Args:
          scenario_data: Dict of Scenario ID to ScenarioData.

        Returns:
          Sequence[DatasetRecord]: Sequence of dataset records.
        """

        # Group params for each worker
        worker_params = [
            T4RecordsGeneratorWorkerParams(
                database_root_path=str(self._root_path),
                scenario_data=scenario,
                lidar_channel=self._lidar_channel,
                lidar_pointcloud_num_features=self._lidar_pointcloud_num_features,
                box_annotation_dir=self._box_annotation_dir,
                box3d_pipelines=self._box3d_pipelines,
                box2d_pipelines=self._box2d_pipelines,
            )
            for scenario in scenario_data.values()
        ]

        if self._num_workers > 1:
            # Run T4 records generator in multi processors
            with ProcessPoolExecutor(max_workers=self._num_workers) as executor:
                futures = executor.map(_apply_t4_records_generator, worker_params)
                scenario_records = list(tqdm(futures, total=len(worker_params)))
        else:
            # Run T4 records generator in a single processor
            scenario_records = [
                _apply_t4_records_generator(worker_param)
                for worker_param in tqdm(worker_params, total=len(worker_params))
            ]

        self._check_category_aliases(scenario_records)
        return [record for scenario in scenario_records for record in scenario.records]

    @staticmethod
    def _check_category_aliases(scenario_records: Sequence[T4ScenarioRecords]) -> None:
        """
        Check that every category alias of a dataset names a mask category of the dataset.

        An alias key may be absent from some scenes of a dataset, so the check runs over all
        scenes of the dataset together: a key that matches no mask category in any of them,
        such as a misspelt name, would otherwise rename nothing and silently keep the meaning
        the alias exists to replace.

        Args:
          scenario_records: Records and raw mask category names of every scenario.

        Raises:
          ValueError: If an alias key of a dataset names no mask category of its scenes.
        """

        names_by_dataset: dict[DatasetParams, set[str]] = {}
        for scenario in scenario_records:
            names_by_dataset.setdefault(scenario.dataset_params, set()).update(
                scenario.mask_category_names
            )
        for dataset_params, category_names in names_by_dataset.items():
            unmatched = sorted(set(dataset_params.category_aliases) - category_names)
            if unmatched:
                raise ValueError(
                    f"The category aliases {unmatched} of dataset "
                    f"{dataset_params.dataset_name!r} name no mask category of its scenes; "
                    f"the scenes have {sorted(category_names)}."
                )
