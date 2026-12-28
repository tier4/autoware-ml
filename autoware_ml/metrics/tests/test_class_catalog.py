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

"""Unit tests for the class tables the metrics read from a class catalog."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from pydantic import ValidationError

from autoware_ml.metrics import class_catalog
from autoware_ml.metrics.class_catalog import Detection3DClassTable, Segmentation3DClassTable
from autoware_ml.types.metrics import MotionModel

DETECTION3D_CATALOG = {
    "car": {"group": "grouped_vehicle", "max_distance": 121.0, "motion_model": "wheeled"},
    "bicycle": {
        "group": "grouped_two_wheeler",
        "max_distance": 121.0,
        "motion_model": "omnidirectional",
        "max_speed": 6.0,
        "partial_detection": True,
    },
    "barrier": {"group": "grouped_obstacle", "max_distance": 121.0, "motion_model": "static"},
    "truck": {"group": "grouped_vehicle", "max_distance": 90.0, "motion_model": "wheeled"},
}
SEGMENTATION3D_CATALOG = {
    "car": {"group": "grouped_vehicle"},
    "vegetation": {"group": "grouped_static_structure"},
    "truck": {"group": "grouped_vehicle"},
}


class TestClassTable(unittest.TestCase):
    """Unit tests for the checks every class table shares."""

    def test_rejects_a_group_named_like_a_trained_class(self) -> None:
        """
        Input: a class whose group carries the name of another trained class.
        Expected: ValueError naming the group, its metric keys would overwrite the class keys.
        """
        catalog = {"car": {"group": "truck"}, "truck": {"group": "grouped_vehicle"}}

        with self.assertRaisesRegex(ValueError, "\\['truck'\\] collide"):
            Segmentation3DClassTable.from_catalog(catalog, ["car", "truck"])

    def test_rejects_a_class_listed_twice(self) -> None:
        """
        Input: a catalog of two classes in two groups and a model that lists the first class
        twice.
        Expected: ValueError naming the class, one label per class is what the fold relies on.
        """
        catalog = {"car": {"group": "grouped_vehicle"}, "road": {"group": "grouped_flat"}}

        with self.assertRaisesRegex(ValueError, "\\['car'\\] more than once"):
            Segmentation3DClassTable.from_catalog(catalog, ["car", "car"])

    def test_rejects_a_group_listed_twice(self) -> None:
        """
        Input: a table of two classes, each pointing at its own group, both groups under one
        name.
        Expected: ValidationError naming the group, both would report under one metric key.
        """
        with self.assertRaisesRegex(ValidationError, "group_names lists \\['grouped_flat'\\]"):
            Segmentation3DClassTable(
                class_names=("road", "sidewalk"),
                group_names=("grouped_flat", "grouped_flat"),
                group_index=np.array([0, 1], dtype=np.int64),
            )

    def test_rejects_a_group_index_of_another_class_count(self) -> None:
        """
        Input: a table of two classes whose group index holds one entry, pointing at the only
        group.
        Expected: ValidationError naming group_index, the second class would have no group.
        """
        with self.assertRaisesRegex(ValidationError, "group_index describes 1 classes"):
            Segmentation3DClassTable(
                class_names=("car", "truck"),
                group_names=("grouped_vehicle",),
                group_index=np.array([0], dtype=np.int64),
            )

    def test_rejects_a_group_without_a_class(self) -> None:
        """
        Input: a table naming two groups whose classes all point at the first.
        Expected: ValidationError, the second group would report metrics of no class.
        """
        with self.assertRaisesRegex(ValidationError, "leave no group empty"):
            Segmentation3DClassTable(
                class_names=("car", "truck"),
                group_names=("grouped_vehicle", "grouped_flat"),
                group_index=np.array([0, 0], dtype=np.int64),
            )


class TestDetection3DClassTable(unittest.TestCase):
    """Unit tests for the detection class table."""

    def test_settings_follow_the_label_order(self) -> None:
        """
        Input: a catalog of four classes and a model training three of them in another order.
        Expected: every setting holds one entry per trained class, at the label of the class.
        """
        table = Detection3DClassTable.from_catalog(DETECTION3D_CATALOG, ["truck", "car", "bicycle"])

        self.assertEqual(table.class_names, ("truck", "car", "bicycle"))
        self.assertEqual(table.max_distances.dtype, torch.float64)
        self.assertEqual(table.max_distances.tolist(), [90.0, 121.0, 121.0])
        self.assertEqual(
            table.motion_models,
            (MotionModel.WHEELED, MotionModel.WHEELED, MotionModel.OMNIDIRECTIONAL),
        )
        self.assertEqual(table.max_speeds, (None, None, 6.0))

    def test_groups_follow_the_catalog_order(self) -> None:
        """
        Input: a model whose first class is of the group the catalog names second.
        Expected: the groups keep the order the catalog first names them in, the untrained
        group is left out and every class points at its group.
        """
        table = Detection3DClassTable.from_catalog(DETECTION3D_CATALOG, ["bicycle", "truck", "car"])

        self.assertEqual(table.group_names, ("grouped_vehicle", "grouped_two_wheeler"))
        self.assertEqual(table.group_index.dtype, np.int64)
        self.assertEqual(table.group_index.tolist(), [1, 0, 0])

    def test_no_trained_class_gives_an_empty_table(self) -> None:
        """
        Input: no trained class.
        Expected: a table of no class and no group.
        """
        table = Detection3DClassTable.from_catalog(DETECTION3D_CATALOG, [])

        self.assertEqual(table.class_names, ())
        self.assertEqual(table.group_names, ())
        self.assertEqual(table.max_distances.shape, (0,))

    def test_a_trained_class_the_catalog_does_not_list_raises(self) -> None:
        """
        Input: a trained class with no catalog row.
        Expected: ValueError naming the class.
        """
        with self.assertRaisesRegex(ValueError, "no row for the trained classes \\['bus'\\]"):
            Detection3DClassTable.from_catalog(DETECTION3D_CATALOG, ["car", "bus"])

    def test_rejects_inconsistent_rows(self) -> None:
        """
        Input: rows with a zero distance, an omnidirectional class without a max speed, a
        static class with one, an unknown motion model and an unknown setting.
        Expected: ValueError naming the setting at fault.
        """
        cases = (
            ({"group": "g", "max_distance": 0.0, "motion_model": "static"}, "max_distance"),
            ({"group": "g", "max_distance": 1.0, "motion_model": "omnidirectional"}, "max_speed"),
            (
                {"group": "g", "max_distance": 1.0, "motion_model": "static", "max_speed": 1.0},
                "max_speed",
            ),
            ({"group": "g", "max_distance": 1.0, "motion_model": "flying"}, "flying"),
            (
                {"group": "g", "max_distance": 1.0, "motion_model": "static", "colour": "red"},
                "colour",
            ),
        )
        for row, message in cases:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    Detection3DClassTable.from_catalog({"car": row}, ["car"])

    def test_rejects_a_setting_of_another_type(self) -> None:
        """
        Input: rows with a quoted max distance, a quoted max speed and a quoted flag, and a row
        with a whole number as the max distance.
        Expected: ValidationError naming the quoted setting, nothing is converted from a
        string. The whole number is read as a distance.
        """
        cases = (
            ({"group": "g", "max_distance": "50", "motion_model": "static"}, "max_distance"),
            (
                {
                    "group": "g",
                    "max_distance": 50.0,
                    "motion_model": "omnidirectional",
                    "max_speed": "3",
                },
                "max_speed",
            ),
            (
                {
                    "group": "g",
                    "max_distance": 50.0,
                    "motion_model": "static",
                    "partial_detection": "true",
                },
                "partial_detection",
            ),
        )
        for row, message in cases:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValidationError, message):
                    Detection3DClassTable.from_catalog({"car": row}, ["car"])

        table = Detection3DClassTable.from_catalog(
            {"car": {"group": "g", "max_distance": 50, "motion_model": "static"}}, ["car"]
        )
        self.assertEqual(table.max_distances.tolist(), [50.0])

    def test_rejects_an_inconsistent_row_of_an_untrained_class(self) -> None:
        """
        Input: a catalog whose row of a class the model does not train has a zero distance.
        Expected: ValueError naming max_distance, the catalog is read as a whole.
        """
        catalog = {
            "car": {"group": "g", "max_distance": 1.0, "motion_model": "static"},
            "bus": {"group": "g", "max_distance": 0.0, "motion_model": "static"},
        }

        with self.assertRaisesRegex(ValueError, "max_distance"):
            Detection3DClassTable.from_catalog(catalog, ["car"])

    def test_rejects_settings_of_another_class_count(self) -> None:
        """
        Input: tables of two classes whose max distances, motion models or max speeds describe
        one class, the other two settings describing both.
        Expected: ValidationError naming the setting that is short.
        """
        distances = torch.tensor([121.0, 121.0], dtype=torch.float64)
        models = (MotionModel.WHEELED, MotionModel.WHEELED)
        speeds = (None, None)
        cases = (
            ("max_distances", distances[:1], models, speeds),
            ("motion_models", distances, models[:1], speeds),
            ("max_speeds", distances, models, speeds[:1]),
        )
        for name, max_distances, motion_models, max_speeds in cases:
            with self.subTest(setting=name):
                with self.assertRaisesRegex(ValidationError, f"{name} describes 1 classes"):
                    Detection3DClassTable(
                        class_names=("car", "truck"),
                        group_names=("grouped_vehicle",),
                        group_index=np.array([0, 0], dtype=np.int64),
                        max_distances=max_distances,
                        motion_models=motion_models,
                        max_speeds=max_speeds,
                    )

    def test_partial_detection_classes_follow_the_class_order(self) -> None:
        """
        Input: a catalog marking three classes for the partial detection score, and a model
        training them with an unmarked class in an order that is neither alphabetical nor its
        reverse.
        Expected: the marked classes, in the order the model trains them.
        """
        static = {"group": "g", "max_distance": 121.0, "motion_model": "static"}
        marked = {
            "group": "g",
            "max_distance": 121.0,
            "motion_model": "static",
            "partial_detection": True,
        }
        catalog = {"barrier": static, "bicycle": marked, "pedestrian": marked, "cone": marked}

        self.assertEqual(
            class_catalog.partial_detection_classes(
                catalog, ["pedestrian", "barrier", "bicycle", "cone"]
            ),
            ["pedestrian", "bicycle", "cone"],
        )


class TestSegmentation3DClassTable(unittest.TestCase):
    """Unit tests for the segmentation class table."""

    def test_groups_follow_the_catalog_order(self) -> None:
        """
        Input: a model whose first class is of the group the catalog names second.
        Expected: the groups keep the catalog order and every class points at its group.
        """
        table = Segmentation3DClassTable.from_catalog(
            SEGMENTATION3D_CATALOG, ["vegetation", "truck", "car"]
        )

        self.assertEqual(table.class_names, ("vegetation", "truck", "car"))
        self.assertEqual(table.group_names, ("grouped_vehicle", "grouped_static_structure"))
        self.assertEqual(table.group_index.tolist(), [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
