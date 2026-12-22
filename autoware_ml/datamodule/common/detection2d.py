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

from autoware_ml.databases.schemas.box2d_schemas import (
    NUM_BOX2D_EXTENT_FIELDS,
    Box2DDatasetSchema,
)
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.schemas.image_frames import ImageFrameDatasetSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy
from autoware_ml.datamodule.base_dataset_task import BaseDatasetTask
from autoware_ml.dataclasses.batch.detection2d import Detection2DGTSample
from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.types.geometry import Box2DFieldIndex

logger = logging.getLogger(__name__)


class Detection2DTask(BaseDatasetTask):
    """
    Read the 2D boxes of the camera images of a record, per camera.

    The records store the fine label name of every box, the taxonomy resolves it to a class
    index when a sample is loaded, as for the 3D boxes. Binding fails on a record whose box
    list is null, since its images would otherwise train as images without objects: its scene
    has no 2D annotations, or the database was built without box2d_pipelines and read no 2D
    box at all. A record with an empty box list is annotated and serves its images as images
    without objects.
    """

    COLUMNS = (
        DatasetTableSchema.BOXES_2D.name,
        DatasetTableSchema.IMAGE_FRAMES.name,
    )

    def __init__(
        self,
        database_root_path: str,
        dataset_records_dataframe: pl.DataFrame,
        taxonomy: LabelTaxonomy,
    ) -> None:
        """
        Initialize the 2D detection task.

        Args:
          database_root_path: Root directory of the database.
          dataset_records_dataframe: Records of the corpus.
          taxonomy: Taxonomy that maps the fine label name of a box to its class index.

        Raises:
          ValueError: If a record has a null box list: its scene has no 2D annotations, or
            the database sets no box2d_pipelines.
          KeyError: If a box of the records carries a fine name the taxonomy does not map.
        """
        super().__init__(
            database_root_path=database_root_path,
            dataset_records_dataframe=dataset_records_dataframe,
        )
        self.taxonomy = taxonomy
        self._check_annotated()
        self.class_indices = {
            fine_name: taxonomy.class_index(fine_name) for fine_name in self._record_label_names()
        }

    def select_columns(self, dataset_records_dataframe: pl.DataFrame) -> pl.DataFrame:
        """
        Keep the 2D box columns and the image frames of the records.

        Args:
          dataset_records_dataframe: Records of the corpus.

        Returns:
          pl.DataFrame: The records with their 2D boxes and their image frames.

        Raises:
          ValueError: If a column is missing, as in a record table built before the 2D boxes.
        """
        return self._select_required_columns(dataset_records_dataframe, self.COLUMNS)

    def _check_annotated(self) -> None:
        """
        Refuse records whose box list is null: their scene has no 2D annotations, or the
        database sets no box2d_pipelines, so no record has 2D boxes.

        An empty box list is an annotated record without objects and passes.

        Raises:
          ValueError: If such a record is bound, with their count.
        """
        missing = self.dataset_records_dataframe[DatasetTableSchema.BOXES_2D.name].null_count()
        if missing:
            raise ValueError(
                f"{self} needs 2D boxes, but boxes_2d is null in {missing} of "
                f"{len(self.dataset_records_dataframe)} records. Check that the database sets "
                "box2d_pipelines, and leave out the scenarios without 2D annotations."
            )

    def _record_label_names(self) -> list[str]:
        """
        Fine label names of every 2D box of the records.

        Returns:
          list[str]: Distinct fine label names of the boxes.
        """
        return (
            self._box_label_names(
                DatasetTableSchema.BOXES_2D.name, Box2DDatasetSchema.BOX2D_LABEL_NAME.name
            )
            .unique()
            .to_list()
        )

    def __str__(self) -> str:
        """
        String representation of the task.

        Returns:
          str: String representation of the task.
        """
        return "Detection2DTask"

    def get_camera_boxes(self, idx: int, frame_ids: Sequence[str]) -> Detection2DGTSample:
        """
        Read the 2D boxes of a record on the given image frames, in their order.

        A box is laid out by Box2DFieldIndex. The records store no object center, so its
        center fields hold the middle of the box. A box of a class the taxonomy does not train
        carries the ignore index, so a pipeline drops it with ``BBoxes2DIgnoreIndexFilter``. A
        frame without boxes gets no row, an image without objects. The frame ids are not
        checked against the record: the dataset reads them from the same record, and a frame id
        the record does not hold also gets no row.

        Args:
          idx: Index of the record.
          frame_ids: Image frame ids of the served cameras, in the order of the images of the
            sample.

        Returns:
          Detection2DGTSample: Boxes and class indices of every given frame.
        """
        boxes = self.dataset_records_dataframe.item(idx, DatasetTableSchema.BOXES_2D.name)
        params_key = Box2DDatasetSchema.BOX2D_PARAMS.name
        frame_key = Box2DDatasetSchema.BOX2D_IMAGE_FRAME_ID.name
        label_key = Box2DDatasetSchema.BOX2D_LABEL_NAME.name

        gt_bboxes_2d, gt_labels_2d = [], []
        for frame_id in frame_ids:
            camera_boxes = [box for box in boxes if box[frame_key] == frame_id]
            extents = np.asarray(
                [box[params_key] for box in camera_boxes], dtype=np.float32
            ).reshape(-1, NUM_BOX2D_EXTENT_FIELDS)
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
        Read the 2D boxes of one record on every camera of its sample time, in record order.

        A dataset serving a choice of cameras reads them with get_camera_boxes instead, passing
        the frames of its images, so the boxes follow the order of its images.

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
            detection2d_gt_sample=self.get_camera_boxes(
                idx,
                [
                    frame[ImageFrameDatasetSchema.image_frame_id.name]
                    for frame in self.dataset_records_dataframe.item(
                        idx, DatasetTableSchema.IMAGE_FRAMES.name
                    )[0]
                ],
            ),
        )

    def log_dataset_info(self) -> None:
        """Log the number of 2D boxes per fine label name, the most frequent first."""
        class_counts = self._box_label_names(
            DatasetTableSchema.BOXES_2D.name, Box2DDatasetSchema.BOX2D_LABEL_NAME.name
        ).value_counts(sort=True, name="count")
        label_names = class_counts[Box2DDatasetSchema.BOX2D_LABEL_NAME.name].to_list()
        logger.info(f"{self}: {len(self.dataset_records_dataframe)} records.")
        logger.info(
            "Number of 2D boxes per class in the dataset: "
            f"{dict(zip(label_names, class_counts['count'].to_list(), strict=True))}"
        )
