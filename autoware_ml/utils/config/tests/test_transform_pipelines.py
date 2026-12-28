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

import pytest
import yaml

from autoware_ml.utils.config.settings import CONFIGS_ROOT
from autoware_ml.utils.config.tests.config_roots import EXTERNAL_CONFIGS_ROOT

_EXPERIMENT_ROOTS = (CONFIGS_ROOT / "tasks", EXTERNAL_CONFIGS_ROOT / "tasks")
_LIDAR_AUGMENTATIONS = (
    "camera_lidar.geometry.GlobalRotScaleTrans",
    "camera_lidar.geometry.GlobalBEVRandomFlip",
    "camera_lidar.geometry.RandomRotateTargetAngle",
)


def pipelines() -> list[tuple[str, str, list[str]]]:
    """Transform class paths of every pipeline an experiment config writes, in order."""
    found = []
    for root, path in sorted(
        (root, path) for root in _EXPERIMENT_ROOTS for path in root.rglob("*.yaml")
    ):
        datasets = (yaml.safe_load(path.read_text()) or {}).get("datasets") or {}
        for split in ("train", "test"):
            transforms = (datasets.get(split) or {}).get("transforms")
            if transforms:
                steps = [step["_target_"] for step in transforms["pipeline"]]
                found.append((str(path.relative_to(root).with_suffix("")), split, steps))
    return found


_PIPELINES = pipelines()


def test_every_concrete_lidar_model_writes_its_pipelines() -> None:
    assert len(_PIPELINES) >= 30


@pytest.mark.parametrize(
    "config, split, steps", _PIPELINES, ids=[f"{c}:{s}" for c, s, _ in _PIPELINES]
)
def test_cameras_load_before_the_lidar_augmentations_move_their_calibration(
    config: str, split: str, steps: list[str]
) -> None:
    camera = [i for i, t in enumerate(steps) if t.endswith("camera.loading.LoadImagesFromFile")]
    lidar = [i for i, t in enumerate(steps) if t.endswith(_LIDAR_AUGMENTATIONS)]
    if camera and lidar:
        assert camera[0] < lidar[0]


_GEOMETRIC_AUGMENTATIONS = _LIDAR_AUGMENTATIONS + (
    "camera.resize.ResizeCropFlipRotImage",
    "camera.resize.CoverResizeCropFlipRotImage",
)
_ANNOTATIONS_2D = "camera.annotations2d.LoadAnnotations2DFromBoxes3D"


@pytest.mark.parametrize(
    "config, split, steps", _PIPELINES, ids=[f"{c}:{s}" for c, s, _ in _PIPELINES]
)
def test_2d_annotations_are_projected_after_every_geometric_augmentation(
    config: str, split: str, steps: list[str]
) -> None:
    """Test that every geometric augmentation runs before the 2D projection.

    Input: every pipeline an experiment config writes.
    Expected: the 2D projection reads the augmented boxes and calibration, so every geometric
    augmentation, of the images and of the global 3D frame, runs before it; a later one would
    leave the 2D targets silently wrong. Where the range filter goes is a recipe choice (see
    test_streampetr_configs.py).
    Check: in a pipeline that projects 2D boxes, every geometric augmentation comes before
    LoadAnnotations2DFromBoxes3D.
    """
    annotations = [i for i, t in enumerate(steps) if t.endswith(_ANNOTATIONS_2D)]
    geometric = [i for i, t in enumerate(steps) if t.endswith(_GEOMETRIC_AUGMENTATIONS)]
    if annotations:
        assert all(i < annotations[0] for i in geometric)


_DETECTION3D_TEST = [
    (c, s, steps)
    for c, s, steps in _PIPELINES
    if s == "test" and c.startswith(("detection3d/", "multi/"))
]


@pytest.mark.parametrize(
    "config, split, steps", _DETECTION3D_TEST, ids=[c for c, _, _ in _DETECTION3D_TEST]
)
def test_detection3d_evaluation_drops_the_boxes_of_ignored_classes(
    config: str, split: str, steps: list[str]
) -> None:
    assert any(t.endswith("boxes3d.filters.BBoxesIgnoreIndexFilter") for t in steps)


_LOADING = "camera.loading.LoadImagesFromFile"
_CONVERSION = "camera.loading.ConvertImagesToFloat"
_CAMERA_PIPELINES = [
    (config, split, steps)
    for config, split, steps in _PIPELINES
    if any(target.endswith(_LOADING) for target in steps)
]


@pytest.mark.parametrize(
    "config, split, steps", _CAMERA_PIPELINES, ids=[f"{c}:{s}" for c, s, _ in _CAMERA_PIPELINES]
)
def test_loaded_images_are_converted_to_float_once(
    config: str, split: str, steps: list[str]
) -> None:
    """Test that every pipeline converts the uint8 images it loads.

    Input: every pipeline an experiment config writes that loads images.
    Expected: one conversion after the loading, since the models read float32 images. The T4
    pipelines convert after the last resize, so only the cropped pixels are converted.
    """
    (loading,) = [i for i, target in enumerate(steps) if target.endswith(_LOADING)]
    (conversion,) = [i for i, target in enumerate(steps) if target.endswith(_CONVERSION)]
    assert loading < conversion
    if "/t4dataset/" in config:
        resizes = [i for i, target in enumerate(steps) if ".camera.resize." in target]
        assert all(resize < conversion for resize in resizes)
