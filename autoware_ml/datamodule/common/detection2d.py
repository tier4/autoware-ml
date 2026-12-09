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

"""Dataset task reading the 2D boxes of the camera images of a record."""

from collections.abc import Sequence
import logging

import numpy as np
import polars as pl
import torch

from autoware_ml.databases.schemas.box2d_schemas import Box2DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDatasetSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.types.dataset import Box2DSource
from autoware_ml.types.geometry import Box2DFieldIndex

logger = logging.getLogger(__name__)


class Detection2DTask(BaseDatasetTask):
    """
    Read the 2D boxes of the camera images of a record, per camera.

    The records store the fine label name of every box, the taxonomy resolves it to a class
    index when a sample is loaded, as for the 3D boxes. A record names the source of its boxes,
    and the task serves only the sources it is given: a record of another source, or without
    2D boxes, is refused when the task is bound to the records, since its images would
    otherwise train as images without objects.
    """

    COLUMNS = (
        DatasetTableSchema.BOXES_2D.name,
        DatasetTableSchema.BOXES_2D_SOURCE.name,
        DatasetTableSchema.IMAGE_FRAMES.name,
    )

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        taxonomy: LabelTaxonomy,
        box2d_sources: Sequence[Box2DSource | str],
    ) -> None:
        """
        Initialize the 2D detection task.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          taxonomy: Taxonomy that maps the fine label name of a box to its class index.
          box2d_sources: Sources of the 2D boxes the task serves.

        Raises:
          ValueError: If no source is given, or a record holds no 2D boxes or boxes of another
            source.
          KeyError: If a box of the records carries a fine name the taxonomy does not map.
        """
        super().__init__(
            database_root_path=database_root_path,
            dataset_records_dataframe=dataset_records_dataframe,
        )
        if not box2d_sources:
            raise ValueError(f"{self} needs at least one source of 2D boxes to serve.")
        self.taxonomy = taxonomy
        self.box2d_sources = frozenset(Box2DSource(source) for source in box2d_sources)
        self._check_sources()
        self.class_indices = {
            fine_name: taxonomy.class_index(fine_name) for fine_name in self._record_label_names()
        }

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the 2D box columns and the image frames of the records.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with their 2D boxes, their source and their image frames.

        Raises:
          ValueError: If a column is missing, as in a record table built before the 2D boxes.
        """
        missing = [
            column for column in self.COLUMNS if column not in dataset_records_dataframe.columns
        ]
        if missing:
            raise ValueError(
                f"{self} needs the columns {list(self.COLUMNS)} of the record table, missing "
                f"{missing}. Rebuild the database cache with this version."
            )
        return dataset_records_dataframe.select(list(self.COLUMNS))

    def _check_sources(self) -> None:
        """
        Refuse records without 2D boxes or with boxes of a source the task does not serve.

        Raises:
          ValueError: If such a record is bound, with the count of each source found.
        """
        sources = self.dataset_records_dataframe[DatasetTableSchema.BOXES_2D_SOURCE.name]
        # A record without 2D boxes has a null source, which is_in leaves null
        served = sources.is_in([source.value for source in self.box2d_sources]).fill_null(False)
        if not served.all():
            counts = sources.filter(~served).value_counts(sort=True).rows()
            raise ValueError(
                f"{self} serves the 2D boxes of {sorted(self.box2d_sources)}, but "
                f"{int((~served).sum())} of {len(sources)} records hold none of them "
                f"(source: record count {dict(counts)}). Leave their scenarios out."
            )

    def _record_label_names(self) -> list[str]:
        """
        Fine label names of every 2D box of the records.

        Returns:
          list[str]: Distinct fine label names of the boxes.
        """
        label = Box2DDatasetSchema.BOX2D_LABEL_NAME.name
        return (
            self.dataset_records_dataframe.select(
                pl.col(DatasetTableSchema.BOXES_2D.name)
                .list.eval(pl.element().struct.field(label))
                .alias(label)
            )
            .explode(label)
            .drop_nulls(label)
            .unique()[label]
            .to_list()
        )

    def __str__(self) -> str:
        """
        String representation of the task.

        Returns:
          str: String representation of the task.
        """
        return "Detection2DTask"

    def sample_camera_names(self, idx: int) -> tuple[str, ...]:
        """
        Cameras of the frames of the sample time of a record, in the order the record lists
        them.

        Args:
          idx: Index of the record.

        Returns:
          tuple[str, ...]: Channel names of the cameras.
        """
        return tuple(self._sample_frame_ids(idx))

    def _sample_frame_ids(self, idx: int) -> dict[str, str]:
        """
        Image frame of every camera at the sample time of a record.

        Args:
          idx: Index of the record.

        Returns:
          dict[str, str]: Frame id of every camera channel, in the order the record lists them.
        """
        image_frames = self.dataset_records_dataframe.item(
            idx, DatasetTableSchema.IMAGE_FRAMES.name
        )
        return {
            frame[ImageFrameDatasetSchema.image_sensor_channel_name.name]: frame[
                ImageFrameDatasetSchema.image_frame_id.name
            ]
            for frame in image_frames[0]
        }

    def get_camera_boxes(self, idx: int, camera_names: Sequence[str]) -> Detection2DGTSample:
        """
        Read the 2D boxes of a record on the given cameras, in their order.

        A box is laid out by Box2DFieldIndex. The records store no object center, so its
        center fields hold the middle of the box. A camera without boxes gets no row, an image
        without objects.

        Args:
          idx: Index of the record.
          camera_names: Channel names of the served cameras, the order of the images of the
            sample.

        Returns:
          Detection2DGTSample: Boxes and class indices of every given camera.

        Raises:
          ValueError: If the record has no frame of a given camera at its sample time.
        """
        frame_ids = self._sample_frame_ids(idx)
        missing = [name for name in camera_names if name not in frame_ids]
        if missing:
            raise ValueError(
                f"Record {idx} has no frame of the cameras {missing} at its sample time."
            )
        boxes = self.dataset_records_dataframe.item(idx, DatasetTableSchema.BOXES_2D.name)
        params_key = Box2DDatasetSchema.BOX2D_PARAMS.name
        frame_key = Box2DDatasetSchema.BOX2D_IMAGE_FRAME_ID.name
        label_key = Box2DDatasetSchema.BOX2D_LABEL_NAME.name

        gt_bboxes_2d, gt_labels_2d = [], []
        for camera_name in camera_names:
            camera_boxes = [box for box in boxes if box[frame_key] == frame_ids[camera_name]]
            extents = np.asarray(
                [box[params_key] for box in camera_boxes], dtype=np.float32
            ).reshape(-1, Box2DFieldIndex.Y_MAX + 1)
            centers = np.stack(
                [
                    (extents[:, Box2DFieldIndex.X_MIN] + extents[:, Box2DFieldIndex.X_MAX]) / 2,
                    (extents[:, Box2DFieldIndex.Y_MIN] + extents[:, Box2DFieldIndex.Y_MAX]) / 2,
                ],
                axis=1,
            )
            gt_bboxes_2d.append(torch.from_numpy(np.concatenate([extents, centers], axis=1)))
            gt_labels_2d.append(
                torch.tensor(
                    [self.class_indices[box[label_key]] for box in camera_boxes],
                    dtype=torch.int32,
                )
            )
        return Detection2DGTSample(gt_bboxes_2d=gt_bboxes_2d, gt_labels_2d=gt_labels_2d)

    def get_data_sample(self, idx: int) -> ModelGTSample:
        """
        Read the 2D boxes of one record on every camera of its sample time.

        A dataset serving a choice of cameras reads them with get_camera_boxes instead, so the
        boxes follow the order of its images.

        Args:
          idx: Index of the record.

        Returns:
          ModelGTSample: Sample holding the 2D boxes of the record.
        """
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=None,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
            detection2d_gt_sample=self.get_camera_boxes(idx, self.sample_camera_names(idx)),
        )

    def log_dataset_info(self) -> None:
        """
        Log the number of 2D boxes per fine label name.

        Only the label is pulled out of the box structs, so the count never materialises the
        full box table.
        """
        label = Box2DDatasetSchema.BOX2D_LABEL_NAME.name
        class_counts = (
            self.dataset_records_dataframe.select(
                pl.col(DatasetTableSchema.BOXES_2D.name)
                .list.eval(pl.element().struct.field(label))
                .alias(label)
            )
            .explode(label)
            .drop_nulls(label)
            .group_by(label)
            .agg(pl.len().alias("count"))
            .sort("count", descending=True)
        )
        logger.info(f"{self}: {len(self.dataset_records_dataframe)} records.")
        logger.info(
            "Number of 2D boxes per class in the dataset: "
            f"{dict(zip(class_counts[label].to_list(), class_counts['count'].to_list(), strict=True))}"
        )
