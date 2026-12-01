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

"""Dataset task reading the lanelet2 map elements around every record."""

import logging
import math
from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
from jaxtyping import Float64

from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.lidar_frames import LidarFrameDatasetSchema
from autoware_ml.dataclasses.batch.online_map import OnlineMapGTSample, VectorMapSpec
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.datamodule.common.motion import record_poses
from autoware_ml.datamodule.t4dataset.frame_meta import scene_dir_fragment
from autoware_ml.geometry.vector_map import MapClassSource, VectorMap
from autoware_ml.metrics.geometry.lanelet import T4LaneletMapResolver
from autoware_ml.types.dataset import MissingMaps

logger = logging.getLogger(__name__)


class OnlineMapTask(BaseDatasetTask):
    """Read the classed map elements around every record from the lanelet2 map of its scene.

    The elements are cut to a square around the frame that holds the mapped region under any
    augmentation within the margin, in the frame of the record's point cloud. A scene without a
    map raises, or with ``missing_maps: unsupervised`` gives its records no map supervision.
    """

    COLUMNS = (DatasetTableSchema.LIDAR_FRAMES.name,)

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        *,
        classes: Mapping[str, Mapping[str, Sequence[str]]],
        roi: Sequence[float],
        num_points: int,
        min_length: float,
        augmentation_margin: float,
        missing_maps: MissingMaps | str,
        map_root_path: str | None = None,
    ) -> None:
        """
        Initialize the task and resolve the map of every record.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          classes: Source of every class, ``line_types`` or ``regions``, in class index order.
          roi: Mapped region of the augmented frame ``(x_min, y_min, x_max, y_max)``.
          num_points: Points every element is resampled to.
          min_length: Shortest piece of an element the region cut keeps, in meters.
          augmentation_margin: Distance the augmentation may move the region corners by.
          missing_maps: Whether a scene without a map raises or trains without map supervision.
          map_root_path: Root holding the scene directories with the maps, when the maps live
            apart from the point clouds. None reads them from the database root.

        Raises:
          ValueError: If the region, the point count, the length, the margin or missing_maps is
            invalid.
          FileNotFoundError: If a scene ships no map and missing_maps is supervised.
        """
        x_min, y_min, x_max, y_max = (float(value) for value in roi)
        if not (x_min < x_max and y_min < y_max):
            raise ValueError(f"roi must be (x_min, y_min, x_max, y_max), got {roi}.")
        if num_points < 2 or min_length < 0 or augmentation_margin < 0:
            raise ValueError(
                f"Map elements need num_points >= 2, min_length >= 0 and augmentation_margin "
                f">= 0, got {num_points}, {min_length} and {augmentation_margin}."
            )
        self.class_sources: dict[str, MapClassSource] = {
            name: MapClassSource(**source) for name, source in classes.items()
        }
        self.spec: VectorMapSpec = VectorMapSpec(
            roi=(x_min, y_min, x_max, y_max),
            num_points=num_points,
            min_length=min_length,
            crop_half_size=math.hypot(max(-x_min, x_max), max(-y_min, y_max)) + augmentation_margin,
        )
        super().__init__(database_root_path, dataset_records_dataframe)
        self.missing_maps: MissingMaps = MissingMaps(missing_maps)
        self.map_root_path: str | None = map_root_path
        records = self.dataset_records_dataframe
        self.poses: Float64[np.ndarray, "num_records 4 4"] = record_poses(records)
        resolve = T4LaneletMapResolver(
            database_root_path if map_root_path is None else map_root_path
        )
        scenes = (
            records.select(
                pl.col(DatasetTableSchema.LIDAR_FRAMES.name)
                .list.first()
                .struct.field(LidarFrameDatasetSchema.lidar_pointcloud_relative_path.name)
            )
            .to_series()
            .map_elements(scene_dir_fragment, return_dtype=pl.String)
        )
        available = {scene: resolve.available(scene) for scene in scenes.unique()}
        missing = sorted(scene for scene, has_map in available.items() if not has_map)
        if missing and self.missing_maps is MissingMaps.SUPERVISED:
            raise FileNotFoundError(
                f"No lanelet map in {len(missing)} of {len(available)} scenes, such as "
                f"{missing[:3]}. missing_maps: unsupervised trains them without the map."
            )
        osm_paths = {
            scene: resolve(scene) if has_map else None for scene, has_map in available.items()
        }
        self.osm_paths: list[str | None] = [osm_paths[scene] for scene in scenes]
        self.num_scenes: int = len(available)
        self.num_missing_scenes: int = len(missing)

    def hash_repr(self) -> str:
        """
        Canonical text of the task settings.

        Returns:
          str: The classes, the region, the resampling, the crop, the missing map rule and the
          map root.
        """
        return (
            f"{type(self).__name__}(classes={self.class_sources}, roi={self.spec.roi}, "
            f"num_points={self.spec.num_points}, min_length={self.spec.min_length}, "
            f"crop_half_size={self.spec.crop_half_size}, missing_maps={self.missing_maps}, "
            f"map_root_path={self.map_root_path})"
        )

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the lidar frames of the records.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with the columns the map is cut from.

        Raises:
          ValueError: If a column is missing.
        """
        missing = [
            column for column in self.COLUMNS if column not in dataset_records_dataframe.columns
        ]
        if missing:
            raise ValueError(f"{self} needs the columns {list(self.COLUMNS)}, missing {missing}.")
        return dataset_records_dataframe.select(list(self.COLUMNS))

    def get_gt_sample(self, idx: int) -> OnlineMapGTSample:
        """
        Cut the map elements around one record.

        Args:
          idx: Index of the record.

        Returns:
          OnlineMapGTSample: The map elements of the record, None for a scene without a map.
        """
        osm_path = self.osm_paths[idx]
        if osm_path is None:
            return OnlineMapGTSample(elements=None, spec=self.spec)
        vector_map = VectorMap.from_osm(osm_path, self.class_sources)
        elements = vector_map.crop(self.poses[idx], self.spec.crop_half_size)
        return OnlineMapGTSample(elements=elements, spec=self.spec)

    def log_dataset_info(self) -> None:
        """Log the records and the scenes without a map."""
        logger.info(
            f"{self}: {len(self.osm_paths)} records, {self.num_missing_scenes} of "
            f"{self.num_scenes} scenes without a lanelet2 map ({self.missing_maps})."
        )

    def get_data_sample(self, idx: int) -> ModelGTSample:
        """
        Read the map elements of one record.

        Args:
          idx: Index of the record.

        Returns:
          ModelGTSample: Sample holding the map elements of the record.
        """
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            online_map_gt_sample=self.get_gt_sample(idx),
        )
