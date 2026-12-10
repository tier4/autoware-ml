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

"""Unit tests for the 2D boxes the T4 records generator reads from the object_ann table."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from t4_devkit.schema import SchemaName

from autoware_ml.databases.box2d_pipelines.box2d_label_resolver import Box2DLabelResolver
from autoware_ml.databases.box2d_pipelines.box2d_pipeline import Box2DPipeline
from autoware_ml.databases.scenarios import DatasetParams, ScenarioData
from autoware_ml.databases.schemas.category_mapping import CategoryMappingDataModel
from autoware_ml.databases.schemas.frame_basic_metadata import FrameBasicMetadata
from autoware_ml.databases.schemas.image_frames import ImageFrameDataModel
from autoware_ml.databases.t4dataset import t4records_generator
from autoware_ml.databases.t4dataset.t4records_generator import T4RecordsGenerator
from autoware_ml.databases.taxonomy import LabelVocabulary
from autoware_ml.types.sensor import LidarChannel

_DATASET_NAME = "db_test_v1"
_SCENARIO_ID = "scene_a"
_SCENARIO_VERSION = "0"


@dataclass(frozen=True)
class _Sample:
    """Sample record with the fields the 2D box extraction reads."""

    token: str
    ann_2ds: Sequence[str] = ()


@dataclass(frozen=True)
class _ObjectAnn:
    """object_ann record with the fields the 2D box extraction reads."""

    token: str
    sample_data_token: str
    category_token: str
    bbox: tuple[float, float, float, float]
    instance_token: str = "instance_missing_from_the_instance_table"
    attribute_tokens: Sequence[str] = ()
    automatic_annotation: bool = False


@dataclass(frozen=True)
class _Named:
    """Category or attribute record."""

    token: str
    name: str


@dataclass
class _BoxesDevkit:
    """Devkit stub holding the object_ann, category and attribute tables of one scene."""

    object_ann: list[_ObjectAnn] = field(default_factory=list)
    lidarseg: list = field(default_factory=list)

    def get(self, schema: SchemaName, token: str) -> _ObjectAnn | _Named:
        """Look a record up by its table and token, as the devkit does."""
        tables = {
            SchemaName.OBJECT_ANN: {ann.token: ann for ann in self.object_ann},
            SchemaName.CATEGORY: {
                "category_car": _Named("category_car", "vehicle.car"),
                "category_bollard": _Named("category_bollard", "static_object.bollard"),
            },
            SchemaName.ATTRIBUTE: {
                "attribute_none": _Named("attribute_none", "occlusion_state.none"),
                "attribute_parked": _Named("attribute_parked", "vehicle_state.parked"),
            },
        }
        return tables[schema][token]


def _frame(
    channel: str, width: int | None = 1440, height: int | None = 1080
) -> ImageFrameDataModel:
    """Build the frame of the sample time of one camera, its token named after the camera."""
    return ImageFrameDataModel(
        image_frame_id=f"frame_{channel}",
        image_keyframe=True,
        image_sensor_id=f"sensor_{channel}",
        image_sensor_channel_name=channel,
        image_timestamp_seconds=1.0,
        image_relative_path=f"data/{channel}/0.jpg",
        image_height=height,
        image_width=width,
        cam2img=np.eye(3, dtype=np.float64),
        image_distortion_coefficients=[],
        image_distortion_model="",
        image_sensor_to_ego_pose_matrix=np.eye(4, dtype=np.float64),
        image_frame_ego_pose_to_global_matrix=np.eye(4, dtype=np.float64),
        lidar2cam=None,
        lidar2img=None,
    )


_FRAMES = [_frame("CAM_FRONT"), _frame("CAM_BACK")]


class TestBoxes2DExtraction(unittest.TestCase):
    """Unit tests for T4RecordsGenerator._extract_boxes_2d_annotations."""

    def setUp(self) -> None:
        """Lay out the scene directory and replace the devkit with the stub."""
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.database_root_path = Path(self._tmp_dir.name)
        scene_dir = self.database_root_path / _DATASET_NAME / _SCENARIO_ID / _SCENARIO_VERSION
        (scene_dir / "annotation").mkdir(parents=True)
        self.devkit = _BoxesDevkit()
        for target, value in (
            ("T4Devkit", lambda data_root, verbose: self.devkit),
            ("load_table", lambda path, schema: []),
        ):
            patcher = patch.object(t4records_generator, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _generator(
        self, box2d_pipelines: Sequence[Box2DPipeline] | None = ()
    ) -> T4RecordsGenerator:
        """Build a generator over the stub scene.

        Args:
            box2d_pipelines: Pipelines the generator runs over the 2D boxes, None for a
                database without 2D boxes.

        Returns:
            The generator.
        """
        return T4RecordsGenerator(
            database_root_path=str(self.database_root_path),
            scenario_data=ScenarioData(
                dataset_params=DatasetParams(dataset_name=_DATASET_NAME, sample_steps=1),
                scenario_id=_SCENARIO_ID,
                scenario_version=_SCENARIO_VERSION,
            ),
            lidar_channel=LidarChannel.LIDAR_TOP,
            lidar_pointcloud_num_features=5,
            box_annotation_dir="annotation",
            box3d_pipelines=[],
            box2d_pipelines=None if box2d_pipelines is None else list(box2d_pipelines),
        )

    def _annotate(self, *annotations: _ObjectAnn) -> _Sample:
        """Put the annotations in the scene and return the sample that holds them."""
        self.devkit.object_ann.extend(annotations)
        return _Sample(token="sample0", ann_2ds=[annotation.token for annotation in annotations])

    def test_reads_the_boxes_of_every_camera_of_the_sample(self) -> None:
        """Test that each object_ann becomes a box on its frame, with its own category.

        Input: a box on CAM_FRONT with two attributes and one on CAM_BACK, both of an instance
        the instance table does not list.
        Expected: two boxes in annotation order, each on its frame, with the annotation token,
        the instance token as given, the category of the object_ann, the attributes and the
        extent as annotated.
        Check: every field of both boxes.
        """
        sample = self._annotate(
            _ObjectAnn(
                "ann_front",
                "frame_CAM_FRONT",
                "category_car",
                (10.0, 20.0, 110.5, 220.25),
                attribute_tokens=("attribute_none", "attribute_parked"),
            ),
            _ObjectAnn("ann_back", "frame_CAM_BACK", "category_car", (0.0, 0.0, 1440.0, 1080.0)),
        )

        boxes = self._generator()._extract_boxes_2d_annotations(sample, _FRAMES)

        self.assertEqual(
            [
                (
                    box.box2d_image_frame_id,
                    box.box2d_annotation_id,
                    box.box2d_instance_id,
                    box.box2d_dataset_label_name,
                    box.box2d_label_name,
                    box.box2d_attributes,
                    box.box2d_params.tolist(),
                )
                for box in boxes
            ],
            [
                (
                    "frame_CAM_FRONT",
                    "ann_front",
                    "instance_missing_from_the_instance_table",
                    "vehicle.car",
                    "vehicle.car",
                    {"occlusion_state.none", "vehicle_state.parked"},
                    [10.0, 20.0, 110.5, 220.25],
                ),
                (
                    "frame_CAM_BACK",
                    "ann_back",
                    "instance_missing_from_the_instance_table",
                    "vehicle.car",
                    "vehicle.car",
                    set(),
                    [0.0, 0.0, 1440.0, 1080.0],
                ),
            ],
        )

    def test_runs_the_box2d_pipelines(self) -> None:
        """Test that the boxes go through the 2D pipelines of the database.

        Input: a car box and a bollard box, with a label resolver that maps bollard to null.
        Expected: the car box kept with its fine name and its raw name as dataset label, the
        bollard box dropped.
        Check: the label names of the boxes.
        """
        sample = self._annotate(
            _ObjectAnn("ann_car", "frame_CAM_FRONT", "category_car", (0.0, 0.0, 1.0, 1.0)),
            _ObjectAnn("ann_bollard", "frame_CAM_FRONT", "category_bollard", (0.0, 0.0, 1.0, 1.0)),
        )
        resolver = Box2DLabelResolver(
            LabelVocabulary({"vehicle.car": "car", "static_object.bollard": None})
        )

        boxes = self._generator([resolver])._extract_boxes_2d_annotations(sample, _FRAMES)

        self.assertEqual(
            [(box.box2d_dataset_label_name, box.box2d_label_name) for box in boxes],
            [("vehicle.car", "car")],
        )

    def test_a_database_without_2d_boxes_does_not_read_object_ann(self) -> None:
        """Test that a database without 2D box pipelines leaves the 2D boxes of every sample None.

        Input: a sample with a box in object_ann, read with no 2D box pipelines, as the 3D and
        segmentation databases are.
        Expected: None, as the table may cover only some cameras or classes of the scene.
        Check: the boxes of the sample.
        """
        sample = self._annotate(
            _ObjectAnn("ann_front", "frame_CAM_FRONT", "category_car", (1.0, 2.0, 3.0, 4.0))
        )

        self.assertIsNone(self._generator(None)._extract_boxes_2d_annotations(sample, _FRAMES))

    def test_the_boxes_reach_the_stored_record(self) -> None:
        """Test that the 2D boxes of a sample reach the dataset record of the sample.

        Input: a sample with a box on CAM_FRONT, run through extract_t4_sample_record with its
        other extraction steps stubbed, then turned into a dataset record.
        Expected: the record holds the box, on its image frame, so the generator hands its
        boxes to the sample record and the sample record to the dataset record, which checks
        the frame.
        Check: the annotation ids and frames of the record's 2D boxes.
        """
        sample = self._annotate(
            _ObjectAnn("ann_front", "frame_CAM_FRONT", "category_car", (1.0, 2.0, 3.0, 4.0))
        )
        generator = self._generator()
        metadata = FrameBasicMetadata(
            scenario_id=_SCENARIO_ID,
            sample_id=sample.token,
            sample_index=0,
            timestamp_seconds=1.0,
            scenario_name=_SCENARIO_ID,
            location=None,
            vehicle_type=None,
            traffic_cone_barrier_bbox_status=None,
        )
        stubs = {
            "_check_lidar_channel": None,
            "_extract_sample_basic_metadata": metadata,
            "_extract_lidar_frame": (None, []),
            "_extract_boxes_3d_annotations": [],
            "_extract_lidar_window": [],
            "_extract_lidar_sources": [],
            "_extract_image_channel_frames": _FRAMES,
            "_extract_image_channel_sweeps": [],
            "_extract_category_mapping": CategoryMappingDataModel(
                category_names=["car"], category_indices=[0]
            ),
        }
        for name, value in stubs.items():
            patcher = patch.object(generator, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

        record = generator.extract_t4_sample_record(sample, 0).to_dataset_record()

        self.assertEqual(
            [(box.box2d_annotation_id, box.box2d_image_frame_id) for box in record.boxes_2d],
            [("ann_front", "frame_CAM_FRONT")],
        )

    def test_a_sample_without_camera_frames_has_no_2d_boxes(self) -> None:
        """Test that a sample of an annotated scene without camera frames gets None.

        Input: an annotated scene, and one of its samples with no camera frame at its time.
        Expected: None, as the sample has no image to hold boxes; an empty list would be refused
        by the dataset record, which needs the frames the boxes are on.
        Check: the boxes of the sample.
        """
        self.devkit.object_ann.append(
            _ObjectAnn("ann_other", "frame_other_sample", "category_car", (0.0, 0.0, 1.0, 1.0))
        )

        self.assertIsNone(self._generator()._extract_boxes_2d_annotations(_Sample("sample1"), []))

    def test_tells_an_unannotated_scene_from_a_sample_without_boxes(self) -> None:
        """Test that a scene without 2D annotations gives None and an annotated sample [].

        Input: a sample of a scene whose object_ann table is empty, then a sample without boxes
        of a scene with one annotation on another sample.
        Expected: None for the first; an empty list for the second, an image without objects.
        Check: the boxes of each.
        """
        self.assertEqual(
            self._generator()._extract_boxes_2d_annotations(_Sample("sample0"), _FRAMES), None
        )

        self.devkit.object_ann.append(
            _ObjectAnn("ann_other", "frame_other_sample", "category_car", (0.0, 0.0, 1.0, 1.0))
        )
        self.assertEqual(
            self._generator()._extract_boxes_2d_annotations(_Sample("sample1"), _FRAMES),
            [],
        )

    def test_reads_the_rows_a_model_wrote_as_the_annotated_ones(self) -> None:
        """Test that a row of an automatic annotation is read like a row annotators drew.

        Input: a sample with an annotated box and an automatic one on CAM_FRONT.
        Expected: both boxes, in annotation order, whatever wrote them.
        Check: the annotation ids of the boxes.
        """
        sample = self._annotate(
            _ObjectAnn("ann_drawn", "frame_CAM_FRONT", "category_car", (1.0, 2.0, 3.0, 4.0)),
            _ObjectAnn(
                "ann_automatic",
                "frame_CAM_FRONT",
                "category_car",
                (5.0, 6.0, 7.0, 8.0),
                automatic_annotation=True,
            ),
        )

        boxes = self._generator()._extract_boxes_2d_annotations(sample, _FRAMES)

        self.assertEqual([box.box2d_annotation_id for box in boxes], ["ann_drawn", "ann_automatic"])

    def test_keeps_a_box_on_the_image_border_and_of_zero_area(self) -> None:
        """Test that a box touching the image border or of zero width is kept as annotated.

        Input: a box spanning the whole image and one of zero width.
        Expected: both kept unchanged, as the bounds check allows the border and zero area.
        Check: the extents of the boxes.
        """
        sample = self._annotate(
            _ObjectAnn("ann_full", "frame_CAM_FRONT", "category_car", (0.0, 0.0, 1440.0, 1080.0)),
            _ObjectAnn("ann_thin", "frame_CAM_FRONT", "category_car", (5.0, 6.0, 5.0, 8.0)),
        )

        boxes = self._generator()._extract_boxes_2d_annotations(sample, _FRAMES)

        self.assertEqual(
            [box.box2d_params.tolist() for box in boxes],
            [[0.0, 0.0, 1440.0, 1080.0], [5.0, 6.0, 5.0, 8.0]],
        )

    def test_refuses_a_box_it_cannot_place_on_its_image(self) -> None:
        """Test that a box off its image or on a frame the sample lacks raises with its token.

        Input: boxes past each side of the image, a box on a frame that is not a camera frame
        of the sample time, and a box on a frame without image size.
        Expected: a ValueError naming the annotation, instead of a clipped box or a box served
        over another image.
        Check: the error and its message.
        """
        cases = (
            ("left", "frame_CAM_FRONT", (-0.5, 0.0, 10.0, 10.0), _FRAMES),
            ("top", "frame_CAM_FRONT", (0.0, -0.5, 10.0, 10.0), _FRAMES),
            ("right", "frame_CAM_FRONT", (0.0, 0.0, 1440.5, 10.0), _FRAMES),
            ("bottom", "frame_CAM_FRONT", (0.0, 0.0, 10.0, 1080.5), _FRAMES),
            ("sweep frame", "frame_sweep", (0.0, 0.0, 10.0, 10.0), _FRAMES),
            (
                "no image size",
                "frame_CAM_FRONT",
                (0.0, 0.0, 10.0, 10.0),
                [_frame("CAM_FRONT", width=None, height=None)],
            ),
        )
        for name, frame_token, bbox, frames in cases:
            with self.subTest(case=name):
                self.devkit.object_ann.clear()
                sample = self._annotate(_ObjectAnn("bad_ann", frame_token, "category_car", bbox))
                with self.assertRaisesRegex(ValueError, "bad_ann"):
                    self._generator()._extract_boxes_2d_annotations(sample, frames)


if __name__ == "__main__":
    unittest.main()
