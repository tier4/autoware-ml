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


def _box(label_name: str, index: int = 0) -> Box2DDataModel:
    """Build a 2D box of the given raw label name, its other fields set apart by ``index``."""
    return Box2DDataModel(
        box2d_params=np.asarray([index, index, index + 1.0, index + 2.0], dtype=np.float64),
        box2d_image_frame_id=f"frame_{index}",
        box2d_annotation_id=f"annotation_{index}",
        box2d_instance_id=f"instance_{index}",
        box2d_dataset_label_name=label_name,
        box2d_label_name=label_name,
        box2d_attributes={f"attribute_{index}", "occlusion_state.none"},
    )


class TestBox2DLabelResolver(unittest.TestCase):
    """Unit tests for Box2DLabelResolver."""

    def test_turns_raw_names_into_fine_names_and_keeps_the_rest(self) -> None:
        """Test that only the label name of a kept box changes, in the order of the input.

        Input: three boxes with distinct extents, frames, ids and attributes, the middle one of
        a name the vocabulary maps to null.
        Expected: the first and the last kept in that order, each equal to its input but for
        the fine name as its label, so the raw name, the extent and the frame survive.
        Check: every field of the kept boxes against their inputs.
        """
        inputs = [_box("vehicle.car", 0), _box("static_object.bollard", 1), _box("vehicle.car", 2)]

        boxes = Box2DLabelResolver(VOCABULARY)(inputs)

        self.assertEqual(len(boxes), 2)
        for box, expected in zip(boxes, (inputs[0], inputs[2]), strict=True):
            with self.subTest(box=expected.box2d_annotation_id):
                np.testing.assert_array_equal(box.box2d_params, expected.box2d_params)
                self.assertEqual(
                    box.model_dump(exclude={"box2d_params"}),
                    {
                        **expected.model_dump(exclude={"box2d_params"}),
                        "box2d_label_name": "car",
                    },
                )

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
