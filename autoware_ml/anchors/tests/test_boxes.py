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


"""Tests for the box anchors of the Sparse4D head."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import polars as pl

from autoware_ml.anchors.boxes import KMeansBoxAnchorBuilder
from autoware_ml.databases.schemas.box3d_schemas import Box3DDatasetSchema
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.databases.taxonomy import LabelTaxonomy, LabelVocabulary
from autoware_ml.types.tasks import TaskType

_CAR_TAXONOMY = LabelTaxonomy(LabelVocabulary({"car": "car"}), ["car"], {"car": "car"}, -1)
_RANGE = [-10.0, -10.0, -5.0, 10.0, 10.0, 5.0]


def _records(entries: list[tuple[str, bool, list[float]]]) -> pl.DataFrame:
    """
    One record holding a box per entry.

    Args:
      entries: Label name, valid flag and box parameters of every box, as the record table
        stores them.

    Returns:
      pl.DataFrame: The record.
    """
    return pl.DataFrame(
        {
            DatasetTableSchema.BOXES_3D.name: [
                [
                    {
                        Box3DDatasetSchema.BOX3D_PARAMS.name: params,
                        Box3DDatasetSchema.BOX3D_LABEL_NAME.name: label,
                        Box3DDatasetSchema.BOX3D_VALID.name: valid,
                        Box3DDatasetSchema.BOX3D_NUM_LIDAR_POINTS.name: 1,
                        Box3DDatasetSchema.BOX3D_INSTANCE_ID.name: f"box{index}",
                    }
                    for index, (label, valid, params) in enumerate(entries)
                ]
            ]
        },
        schema={
            DatasetTableSchema.BOXES_3D.name: pl.List(
                pl.Struct(
                    {
                        Box3DDatasetSchema.BOX3D_PARAMS.name: Box3DDatasetSchema.BOX3D_PARAMS.dtype,
                        Box3DDatasetSchema.BOX3D_LABEL_NAME.name: pl.String,
                        Box3DDatasetSchema.BOX3D_VALID.name: pl.Boolean,
                        Box3DDatasetSchema.BOX3D_NUM_LIDAR_POINTS.name: pl.Int32,
                        Box3DDatasetSchema.BOX3D_INSTANCE_ID.name: pl.String,
                    }
                )
            )
        },
    )


def _car_records(rows: list[list[float]]) -> pl.DataFrame:
    """
    One record holding a valid car box per row.

    Args:
      rows: Box parameters of every box, as the record table stores them.

    Returns:
      pl.DataFrame: The record.
    """
    return _records([("car", True, row) for row in rows])


def _builder(
    num_anchors: int,
    max_samples: int = 10,
    iterations: int = 5,
    taxonomy: LabelTaxonomy = _CAR_TAXONOMY,
) -> KMeansBoxAnchorBuilder:
    """
    Box anchor builder in the test range, over the car taxonomy by default.

    Args:
      num_anchors: Number of anchors.
      max_samples: Most boxes the clustering reads.
      iterations: Number of k-means iterations.
      taxonomy: Detection taxonomy of the trained classes.

    Returns:
      KMeansBoxAnchorBuilder: The builder.
    """
    return KMeansBoxAnchorBuilder(
        taxonomy=taxonomy,
        num_anchors=num_anchors,
        point_cloud_range=_RANGE,
        max_samples=max_samples,
        iterations=iterations,
        seed=0,
    )


def _split(*records: object, unsupervised: object | None = None) -> list[SimpleNamespace]:
    """Datasets whose box supervised ones serve the given records."""

    def source(dataset_records: object, supervised: bool) -> SimpleNamespace:
        # The builder reads the records through the detection task, the dataset holds none
        task = SimpleNamespace(dataset_records_dataframe=dataset_records)
        return SimpleNamespace(
            dataset_records_dataframe=None,
            dataset_tasks={TaskType.DETECTION3D: task},
            det3d_supervised=supervised,
        )

    datasets = [source(dataset_records, True) for dataset_records in records]
    if unsupervised is not None:
        datasets.append(source(unsupervised, False))
    return datasets


class TestBoxAnchors(unittest.TestCase):
    def test_box_anchors_sit_at_the_cluster_centers(self) -> None:
        """
        Input: boxes around two centers, small boxes at one and large at the other.
        Expected: one anchor per center with the mean log size of its boxes and an identity heading.
        """
        rng = np.random.default_rng(0)
        near = np.concatenate(
            [rng.normal(0.0, 0.1, (50, 3)), np.ones((50, 3)), np.zeros((50, 1))], 1
        )
        far = np.concatenate(
            [rng.normal(20.0, 0.1, (50, 3)), np.full((50, 3), 4.0), np.zeros((50, 1))], 1
        )

        anchors = _builder(2, iterations=10).cluster_boxes(
            np.concatenate([near, far]).astype(np.float32)
        )

        order = np.argsort(anchors[:, 0])
        np.testing.assert_allclose(anchors[order, :3], [[0.0] * 3, [20.0] * 3], atol=0.1)
        np.testing.assert_allclose(anchors[order, 3:6], [[0.0] * 3, [np.log(4.0)] * 3], atol=1e-5)
        np.testing.assert_array_equal(anchors[:, 6:8], [[0.0, 1.0], [0.0, 1.0]])

    def test_boxes_without_a_finite_positive_size_seed_no_anchor(self) -> None:
        """
        Input: a car box, one with a zero width and one with a NaN length.
        Expected: only the car box is loaded, the log size of the others would poison the anchors.
        """
        rows = [
            [1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0],
            [3.0, 2.0, 0.5, 4.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0],
            [5.0, 2.0, 0.5, float("nan"), 2.0, 1.5, 0.0, 0.0, 0.0, 0.0],
        ]

        boxes = _builder(1).load_gt_boxes(_car_records(rows))

        np.testing.assert_array_equal(boxes, np.asarray([rows[0][:7]], dtype=np.float32))

    def test_invalid_boxes_and_boxes_of_untrained_labels_are_not_loaded(self) -> None:
        """
        Input: a valid car box, an invalid car box and a valid pedestrian box, the pedestrian
          label mapped to no trained class.
        Expected: only the valid car box is loaded.
        """
        taxonomy = LabelTaxonomy(
            LabelVocabulary({"car": "car", "pedestrian": "pedestrian"}),
            ["car"],
            {"car": "car", "pedestrian": None},
            -1,
        )
        car = [1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0]
        records = _records([("car", True, car), ("car", False, car), ("pedestrian", True, car)])

        boxes = _builder(1, taxonomy=taxonomy).load_gt_boxes(records)

        np.testing.assert_array_equal(boxes, np.asarray([car[:7]], dtype=np.float32))

    def test_an_empty_cluster_takes_the_mean_log_size_of_every_box(self) -> None:
        """
        Input: two boxes at one center, of sizes 1 and 4, clustered into two anchors, so the
          second cluster stays empty.
        Expected: both anchors sit at the center with the mean log size of the boxes, log 2 per
          dimension, the empty one included.
        """
        boxes = np.asarray(
            [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0]],
            dtype=np.float32,
        )

        anchors = _builder(2, iterations=3).cluster_boxes(boxes)

        np.testing.assert_allclose(anchors[:, 3:6], np.full((2, 3), np.log(2.0)), rtol=1e-6)

    def test_the_builder_refuses_a_malformed_point_cloud_range(self) -> None:
        """
        Input: a point cloud range of five values.
        Expected: ValueError naming the six values the range needs.
        """
        with self.assertRaisesRegex(ValueError, "must have 6 values"):
            KMeansBoxAnchorBuilder(
                taxonomy=_CAR_TAXONOMY,
                num_anchors=1,
                point_cloud_range=_RANGE[:5],
                max_samples=10,
                iterations=1,
                seed=0,
            )

    def test_the_builder_settings_tell_the_cache_key_apart(self) -> None:
        """
        Input: two builders with equal settings and one with another seed.
        Expected: equal canonical text for the equal builders, other text for the other seed.
        """
        other_seed = KMeansBoxAnchorBuilder(
            taxonomy=_CAR_TAXONOMY,
            num_anchors=2,
            point_cloud_range=_RANGE,
            max_samples=10,
            iterations=5,
            seed=1,
        )

        self.assertEqual(_builder(2).hash_repr(), _builder(2).hash_repr())
        self.assertNotEqual(_builder(2).hash_repr(), other_seed.hash_repr())

    def test_the_anchors_cluster_the_boxes_in_range_of_every_source(self) -> None:
        """
        Input: two sources of one record each, one box in range in each and one out of range.
        Expected: one anchor at the center of each box in range, with its log size, the box out
          of range and the box of a dataset whose boxes the model does not learn from seed none.
        """
        first = [[1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0]]
        out_of_range = [50.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0]
        second = [[-5.0, -5.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], out_of_range]
        split = _split(
            _car_records(first),
            _car_records(second),
            unsupervised=_car_records([[9.0, 9.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]),
        )

        anchors = _builder(num_anchors=2).build(split)

        order = np.argsort(anchors[:, 0])
        np.testing.assert_allclose(anchors[order, :3], [[-5.0, -5.0, 0.0], [1.0, 2.0, 0.5]])
        np.testing.assert_allclose(
            anchors[order, 3:6], np.log([[1.0, 1.0, 1.0], [4.0, 2.0, 1.5]]), rtol=1e-6
        )

    def test_training_boxes_that_cannot_seed_the_anchors_are_refused(self) -> None:
        """
        Input: a split whose only box lies out of range, then two boxes in range for three
          anchors, then two boxes in range of which the draw keeps one for two anchors.
        Expected: ValueError naming the range, then the box count, every time.
        """
        in_range = [[1.0, 2.0, 0.5, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0]] * 2
        out_of_range = [[50.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0]]
        cases = (
            (out_of_range, 2, 10, "No box of the datasets lies inside"),
            (in_range, 3, 10, "2 boxes cannot seed 3 anchors"),
            (in_range, 2, 1, "1 boxes cannot seed 2 anchors"),
        )
        for rows, num_anchors, max_samples, message in cases:
            with self.subTest(message=message):
                split = _split(_car_records(rows))
                with self.assertRaisesRegex(ValueError, message):
                    _builder(num_anchors, max_samples).build(split)
