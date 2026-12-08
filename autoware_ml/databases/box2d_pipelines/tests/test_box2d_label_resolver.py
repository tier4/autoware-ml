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

"""Tests for the pipeline that resolves the raw label names of the 2D boxes."""

from __future__ import annotations

import unittest

import numpy as np

from autoware_ml.databases.box2d_pipelines.box2d_label_resolver import Box2DLabelResolver
from autoware_ml.databases.schemas.box2d_schemas import Box2DDataModel
from autoware_ml.databases.taxonomy import LabelVocabulary

VOCABULARY = LabelVocabulary(
    {
        "vehicle.car": "car",
        "static_object.bollard": None,
    }
)


def _box(label_name: str) -> Box2DDataModel:
    """Build a 2D box of the given raw label name."""
    return Box2DDataModel(
        box2d_params=np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64),
        box2d_image_frame_id="frame",
        box2d_annotation_id=f"annotation_{label_name}",
        box2d_instance_id="instance",
        box2d_dataset_label_name=label_name,
        box2d_label_name=label_name,
        box2d_attributes=set(),
    )


class TestBox2DLabelResolver(unittest.TestCase):
    """Unit tests for Box2DLabelResolver."""

    def test_turns_raw_names_into_fine_names(self) -> None:
        """Test that the raw name of a box is replaced by its fine name.

        Input: a box of a listed raw name and one of a name the vocabulary maps to null.
        Expected: only the first kept, with the fine name as its label and the raw name kept as
        its dataset label, so a box still traces back to the dataset.
        Check: the label and dataset label names of the kept boxes.
        """
        boxes = Box2DLabelResolver(VOCABULARY)([_box("vehicle.car"), _box("static_object.bollard")])

        self.assertEqual([box.box2d_label_name for box in boxes], ["car"])
        self.assertEqual([box.box2d_dataset_label_name for box in boxes], ["vehicle.car"])

    def test_rejects_a_raw_name_the_vocabulary_does_not_list(self) -> None:
        """Test that a raw name outside the vocabulary raises instead of dropping the box.

        Input: a box of a raw name the vocabulary does not list.
        Expected: a KeyError, as for the 3D boxes, so a new dataset name is noticed.
        Check: the raised error.
        """
        with self.assertRaises(KeyError):
            Box2DLabelResolver(VOCABULARY)([_box("vehicle.bus")])


if __name__ == "__main__":
    unittest.main()
