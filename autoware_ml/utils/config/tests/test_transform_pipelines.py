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

"""Invariants every transform pipeline of an experiment config keeps."""

from __future__ import annotations

from typing import NamedTuple
import unittest

import yaml

from autoware_ml.utils.config.settings import CONFIGS_ROOT
from autoware_ml.utils.config.tests.config_roots import EXTERNAL_CONFIGS_ROOT

_EXPERIMENT_ROOTS = (CONFIGS_ROOT / "tasks", EXTERNAL_CONFIGS_ROOT / "tasks")
_LIDAR_AUGMENTATIONS = (
    "camera_lidar.geometry.GlobalRotScaleTrans",
    "camera_lidar.geometry.GlobalBEVRandomFlip",
    "camera_lidar.geometry.RandomRotateTargetAngle",
)
_GEOMETRIC_AUGMENTATIONS = _LIDAR_AUGMENTATIONS + (
    "camera.resize.ResizeCropFlipRotImage",
    "camera.resize.CoverResizeCropFlipRotImage",
)
_LOADING = "camera.loading.LoadImagesFromFile"
_CONVERSION = "camera.loading.ConvertImagesToFloat"
_ANNOTATIONS_2D = "camera.annotations2d.LoadAnnotations2DFromBoxes3D"
_IGNORE_INDEX_FILTER = "boxes3d.filters.BBoxesIgnoreIndexFilter"


class Pipeline(NamedTuple):
    """One transform pipeline an experiment config writes.

    Attributes:
        config: Path of the config relative to its tasks root, without the suffix.
        split: Dataset split of the pipeline, train or test.
        steps: Class paths of the transforms, in order.
    """

    config: str
    split: str
    steps: list[str]

    def indices(self, targets: str | tuple[str, ...]) -> list[int]:
        """Return the positions of the steps whose class path ends with one of the targets.

        Args:
            targets: One or several endings of a class path.

        Returns:
            The positions of the matching steps, in order.
        """
        return [i for i, step in enumerate(self.steps) if step.endswith(targets)]


class TestTransformPipelines(unittest.TestCase):
    """Invariants of the pipelines of every experiment config, bundled and external."""

    pipelines: list[Pipeline]

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipelines = []
        for root, path in sorted(
            (root, path) for root in _EXPERIMENT_ROOTS for path in root.rglob("*.yaml")
        ):
            config = str(path.relative_to(root).with_suffix(""))
            datasets = (yaml.safe_load(path.read_text()) or {}).get("datasets") or {}
            for split in ("train", "test"):
                transforms = (datasets.get(split) or {}).get("transforms")
                if transforms:
                    steps = [step["_target_"] for step in transforms["pipeline"]]
                    cls.pipelines.append(Pipeline(config=config, split=split, steps=steps))

    def test_every_concrete_lidar_model_writes_its_pipelines(self) -> None:
        """Test that the pipelines the other tests check are found.

        Input: every experiment config of both config roots.
        Expected: at least 30 pipelines, so the other tests do not pass on an empty list.
        """
        self.assertGreaterEqual(len(self.pipelines), 30)

    def test_cameras_load_before_the_lidar_augmentations_move_their_calibration(self) -> None:
        """Test that the images are loaded before the global 3D frame is augmented.

        Input: every pipeline that loads images and augments the global 3D frame.
        Expected: the loading comes before the first of these augmentations, which update the
        calibration the loading serves.
        """
        for pipeline in self.pipelines:
            with self.subTest(config=pipeline.config, split=pipeline.split):
                camera = pipeline.indices(_LOADING)
                lidar = pipeline.indices(_LIDAR_AUGMENTATIONS)
                if camera and lidar:
                    self.assertLess(camera[0], lidar[0])

    def test_2d_annotations_are_projected_after_every_geometric_augmentation(self) -> None:
        """Test that every geometric augmentation runs before the 2D projection.

        Input: every pipeline that projects 2D boxes.
        Expected: the 2D projection reads the augmented boxes and calibration, so every geometric
        augmentation, of the images and of the global 3D frame, runs before it; a later one would
        leave the 2D targets silently wrong. Where the range filter goes is a recipe choice (see
        test_streampetr_configs.py).
        """
        for pipeline in self.pipelines:
            with self.subTest(config=pipeline.config, split=pipeline.split):
                annotations = pipeline.indices(_ANNOTATIONS_2D)
                geometric = pipeline.indices(_GEOMETRIC_AUGMENTATIONS)
                if annotations and geometric:
                    self.assertLess(geometric[-1], annotations[0])

    def test_detection3d_evaluation_drops_the_boxes_of_ignored_classes(self) -> None:
        """Test that the 3D detectors are not evaluated on the boxes of ignored classes.

        Input: the test pipeline of every 3D detection and multi-task config.
        Expected: BBoxesIgnoreIndexFilter is one of its steps.
        """
        for pipeline in self.pipelines:
            if pipeline.split != "test" or not pipeline.config.startswith(
                ("detection3d/", "multi/")
            ):
                continue
            with self.subTest(config=pipeline.config):
                self.assertTrue(pipeline.indices(_IGNORE_INDEX_FILTER))

    def test_loaded_images_are_converted_to_float_once(self) -> None:
        """Test that every pipeline converts the uint8 images it loads.

        Input: every pipeline that loads images.
        Expected: one conversion after the loading, since the models read float32 images.
        """
        for pipeline in self.pipelines:
            loadings = pipeline.indices(_LOADING)
            if not loadings:
                continue
            with self.subTest(config=pipeline.config, split=pipeline.split):
                conversions = pipeline.indices(_CONVERSION)
                self.assertEqual(len(loadings), 1)
                self.assertEqual(len(conversions), 1)
                self.assertLess(loadings[0], conversions[0])

    def test_t4_images_are_converted_after_the_last_resize(self) -> None:
        """Test that the T4 pipelines resize uint8 images.

        Input: every T4 pipeline that resizes and converts images.
        Expected: the conversion comes after the last resize, so only the cropped pixels are
        converted, and there is at least one such pipeline.
        """
        checked = 0
        for pipeline in self.pipelines:
            resizes = [i for i, step in enumerate(pipeline.steps) if ".camera.resize." in step]
            conversions = pipeline.indices(_CONVERSION)
            if "/t4dataset/" not in pipeline.config or not resizes or not conversions:
                continue
            checked += 1
            with self.subTest(config=pipeline.config, split=pipeline.split):
                self.assertLess(resizes[-1], conversions[0])
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
