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

"""Unit tests for the per-axis probe of calibration status checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import subprocess
import sys
import unittest

from omegaconf import DictConfig, OmegaConf
import polars as pl
import torch

from autoware_ml.dataclasses.batch.sample_batch import ModelGTSample
from autoware_ml.geometry.cameras.base_images import BaseImages
from autoware_ml.scripts.tools.calibration_status.probe_checkpoints import (
    PROBE_MAGNITUDES,
    PROBES,
    ProbeVariants,
    probe_misalignment,
    probe_sign,
    roc_auc,
    sample_origins,
    scene_frames,
    score_table,
    split_test_pipeline,
)
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.utils.calibration import CalibrationStatus


class TestProbeMisalignment(unittest.TestCase):
    """The fixed perturbation of one axis of one sample."""

    def test_perturbs_only_its_axis_by_its_magnitude(self) -> None:
        """
        Input: the probe of every axis and magnitude for the first five samples.
        Expected: a rotation probe turns about its axis alone by its magnitude, a translation
        probe moves along its axis alone by its magnitude.
        Check: the axis and angle of the rotation, read from its skew-symmetric part, which
        stays accurate for small angles, and the translation components.
        """
        for sample_index in range(5):
            for axis, magnitude in PROBES:
                noise = probe_misalignment(sample_index, axis, magnitude).noise_transform
                rotation, translation = noise[:3, :3].double(), noise[:3, 3].double()
                skew = (rotation - rotation.T) / 2.0
                rotation_vector = torch.stack([skew[2, 1], skew[0, 2], skew[1, 0]])
                angle = math.degrees(math.asin(float(rotation_vector.norm())))
                if axis in ("roll", "pitch", "yaw"):
                    self.assertAlmostEqual(angle, magnitude, places=5)
                    index = ("roll", "pitch", "yaw").index(axis)
                    self.assertEqual(int(rotation_vector.abs().argmax()), index)
                    torch.testing.assert_close(translation, torch.zeros(3, dtype=torch.float64))
                else:
                    self.assertAlmostEqual(angle, 0.0, places=5)
                    index = ("x", "y", "z").index(axis)
                    self.assertAlmostEqual(abs(float(translation[index])), magnitude, places=6)
                    self.assertEqual(int((translation != 0.0).sum()), 1)

    def test_sign_is_fixed_per_sample_and_axis(self) -> None:
        """
        Input: the x probe of the same sample built twice, and of the first 32 samples.
        Expected: a sample is perturbed the same way for every checkpoint and run, and the
        signs differ between samples.
        Check: equal noises for the same sample, and both signs among the 32 samples.
        """
        first = probe_misalignment(3, "x", 0.1).noise_transform
        second = probe_misalignment(3, "x", 0.1).noise_transform
        signs = {
            float(torch.sign(probe_misalignment(index, "x", 0.1).noise_transform[0, 3]))
            for index in range(32)
        }

        torch.testing.assert_close(first, second)
        self.assertEqual(signs, {-1.0, 1.0})

    def test_probes_cover_every_axis(self) -> None:
        """
        Input: the probe list.
        Expected: three magnitudes for each of the six axes.
        Check: 18 probes in the order of the magnitude table.
        """
        self.assertEqual(len(PROBES), 18)
        self.assertEqual([axis for axis, _ in PROBES[::3]], list(PROBE_MAGNITUDES))


class TestSplitTestPipeline(unittest.TestCase):
    """The test pipeline split around its calibration misalignment."""

    @staticmethod
    def build_config(targets: Sequence[str]) -> DictConfig:
        """Build a config whose test pipeline holds one step per target."""
        return OmegaConf.create(
            {"datasets": {"test": {"transforms": {"pipeline": [{"_target_": t} for t in targets]}}}}
        )

    def test_splits_around_either_misalignment(self) -> None:
        """
        Input: test pipelines with CalibrationMisalignment or TieredCalibrationMisalignment
        between a loading step and a fusion step.
        Expected: the steps before and after the misalignment are returned.
        Check: the targets of both halves.
        """
        for misalignment in ("CalibrationMisalignment", "TieredCalibrationMisalignment"):
            before, after = split_test_pipeline(
                self.build_config(["a.Load", f"b.{misalignment}", "c.Fusion"])
            )

            self.assertEqual([step._target_ for step in before], ["a.Load"])
            self.assertEqual([step._target_ for step in after], ["c.Fusion"])

    def test_rejects_a_pipeline_without_misalignment(self) -> None:
        """
        Input: a test pipeline without a calibration misalignment.
        Expected: there is no place to put the probes.
        Check: ValueError naming the count found.
        """
        with self.assertRaisesRegex(ValueError, "found 0"):
            split_test_pipeline(self.build_config(["a.Load", "c.Fusion"]))


class TestRocAuc(unittest.TestCase):
    """The area under the ROC curve of two score sets."""

    def test_separated_reversed_and_tied_scores(self) -> None:
        """
        Input: positives all above, all below and all equal to the negatives.
        Expected: the probability of a positive above a negative, a tie counting half.
        Check: AUC 1, 0 and 0.5.
        """
        negatives = torch.tensor([0.1, 0.2, 0.3])

        self.assertEqual(roc_auc(negatives, torch.tensor([0.5, 0.6])), 1.0)
        self.assertEqual(roc_auc(negatives, torch.tensor([0.0, 0.05])), 0.0)
        self.assertEqual(roc_auc(torch.full((3,), 0.4), torch.full((2,), 0.4)), 0.5)


class TestProbeVariants(unittest.TestCase):
    """The variants of every sample, calibrated and once per probe."""

    @staticmethod
    def build_sample() -> ModelGTSample:
        """Build a sample of one pinhole camera before its calibration misalignment."""
        intrinsics = torch.tensor([[10.0, 0.0, 6.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])[None]
        lidar2cams = torch.eye(4)[None]
        homogeneous = torch.eye(4)[None].clone()
        homogeneous[:, :3, :3] = intrinsics
        camera_image_data = BaseImages(
            images=torch.ones((1, 3, 8, 12)),
            timestamps=torch.zeros(1, dtype=torch.float64),
            camera_intrinsics=intrinsics,
            camera_names=["camera0"],
            lidar2images=homogeneous @ lidar2cams,
            lidar2cams=lidar2cams,
            distortion_models=["plumb_bob"],
            distortion_coefficients=[torch.zeros(5)],
            augmented_camera_intrinsics=intrinsics.clone(),
            image_augmentation_matrices=torch.eye(4)[None],
        )
        return ModelGTSample(
            lidar_point_cloud_samples=None,
            image_samples=None,
            point_cloud_data=None,
            camera_image_data=camera_image_data,
            detection3d_gt_bboxes_3d=None,
            segmentation3d_gt_sample=None,
        )

    def test_yields_the_calibrated_sample_then_every_probe(self) -> None:
        """
        Input: the first two of three samples and no transform after the misalignment.
        Expected: two items, each the calibrated sample first and then one variant per probe
        in order.
        Check: the length, the calibrated status and missing noise of the first variant, and
        the miscalibrated status and translation magnitude of the others.
        """
        variants = ProbeVariants([self.build_sample()] * 3, TransformsCompose([]), range(2))

        self.assertEqual(len(variants), 2)
        for index in range(len(variants)):
            calibrated, *probes = variants[index]
            camera_data = calibrated.camera_image_data
            self.assertEqual(len(probes), len(PROBES))
            self.assertEqual(
                int(camera_data.calibration_statuses[0]), CalibrationStatus.CALIBRATED.value
            )
            self.assertIsNone(camera_data.noises)
            for variant, (axis, magnitude) in zip(probes, PROBES):
                camera_data = variant.camera_image_data
                self.assertEqual(
                    int(camera_data.calibration_statuses[0]),
                    CalibrationStatus.MISCALIBRATED.value,
                )
                expected = magnitude if axis in ("x", "y", "z") else 0.0
                norm = float(camera_data.noises[0, :3, 3].norm())
                self.assertAlmostEqual(norm, expected, places=5)

    def test_keeps_only_the_calibrated_sample_without_probes(self) -> None:
        """
        Input: two samples and no probes.
        Expected: every item is the calibrated sample alone.
        Check: one calibrated variant per item.
        """
        variants = ProbeVariants([self.build_sample()] * 2, TransformsCompose([]), range(2), ())

        for index in range(len(variants)):
            (calibrated,) = variants[index]
            self.assertEqual(
                int(calibrated.camera_image_data.calibration_statuses[0]),
                CalibrationStatus.CALIBRATED.value,
            )

    def test_variants_follow_the_sample_index(self) -> None:
        """
        Input: the same sample at indices 0 to 7.
        Expected: each probe takes the sign of its sample index, as in a single process.
        Check: the noise of every probe equals the noise of ``probe_misalignment`` for the
        index.
        """
        variants = ProbeVariants([self.build_sample()] * 8, TransformsCompose([]), range(8))

        for index in range(len(variants)):
            for variant, (axis, magnitude) in zip(variants[index][1:], PROBES):
                torch.testing.assert_close(
                    variant.camera_image_data.noises[0],
                    probe_misalignment(index, axis, magnitude).noise_transform,
                )


class _Source:
    """Source of a split serving one sample per camera of every record."""

    def __init__(self, scenario_ids: Sequence[str], timestamps: Sequence[float]) -> None:
        """Build the source from the scenario and time of every record."""
        self.dataset_records_dataframe = pl.DataFrame(
            {"scenario_id": list(scenario_ids), "timestamp_seconds": list(timestamps)}
        )
        self.camera_sources = ("CAM_FRONT", "CAM_BACK")
        self.samples_per_record = len(self.camera_sources)

    def record_index(self, sample_index: int) -> int:
        """Return the record a sample is served from."""
        return sample_index // self.samples_per_record

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.dataset_records_dataframe) * self.samples_per_record


class _Split:
    """Split concatenating sources, each served once."""

    def __init__(self, sources: Sequence[_Source]) -> None:
        """Build the split from its sources."""
        self.datasets = tuple(sources)
        ends, end = [], 0
        for source in self.datasets:
            end += len(source)
            ends.append(end)
        self.ends = tuple(ends)

    def locate(self, index: int) -> tuple[int, int]:
        """Return the source and the sample index in that source behind a split index."""
        start = 0
        for source_index, end in enumerate(self.ends):
            if index < end:
                return source_index, index - start
            start = end
        raise IndexError(index)


class TestSceneSampling(unittest.TestCase):
    """The first frames of every scene and the origin of every sample."""

    def build_split(self) -> _Split:
        """Build two sources: scene a with three records out of time order and scene b with
        two, then scene c with two records."""
        return _Split(
            [
                _Source(["a", "a", "b", "a", "b"], [3.0, 1.0, 5.0, 2.0, 4.0]),
                _Source(["c", "c"], [7.0, 6.0]),
            ]
        )

    def test_keeps_the_first_frames_of_every_scene(self) -> None:
        """
        Input: the split above and one or two frames per scene.
        Expected: the earliest records of every scene, every camera of a kept record, the
        second source offset by the samples of the first.
        Check: the split indices.
        """
        split = self.build_split()

        self.assertEqual(scene_frames(split, 1), [2, 3, 8, 9, 12, 13])
        self.assertEqual(scene_frames(split, 2), [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])

    def test_names_the_scene_and_camera_of_every_sample(self) -> None:
        """
        Input: split indices of both sources, whose records have no location.
        Expected: the scenario, record time and camera behind every index, a null location.
        Check: the rows of the origin table.
        """
        origins = sample_origins(self.build_split(), [2, 9, 13])

        self.assertEqual(origins.get_column("index").to_list(), [2, 9, 13])
        self.assertEqual(origins.get_column("scenario_id").to_list(), ["a", "b", "c"])
        self.assertEqual(origins.get_column("timestamp_seconds").to_list(), [1.0, 4.0, 6.0])
        self.assertEqual(origins.get_column("location").to_list(), [None, None, None])
        self.assertEqual(
            origins.get_column("source").to_list(), ["CAM_FRONT", "CAM_BACK", "CAM_BACK"]
        )


class TestScoreTable(unittest.TestCase):
    """The scores of every sample and checkpoint with the origin of the sample."""

    def test_one_row_per_sample_and_checkpoint(self) -> None:
        """
        Input: two samples, two checkpoints and scores numbered by sample, checkpoint and
        variant.
        Expected: one row per sample and checkpoint with its origin, probe signs and scores.
        Check: the shape, the signs against probe_sign and the scores of every variant.
        """
        origins = pl.DataFrame({"index": [4, 7], "scenario_id": ["a", "b"], "source": ["F", "B"]})
        scores = torch.arange(2 * 2 * (1 + len(PROBES)), dtype=torch.float32).reshape(2, 2, -1)

        table = score_table([Path("one.ckpt"), Path("two.ckpt")], origins, scores)

        self.assertEqual(len(table), 4)
        self.assertEqual(
            table.get_column("checkpoint").to_list(), ["one.ckpt"] * 2 + ["two.ckpt"] * 2
        )
        self.assertEqual(
            table.get_column("sign_x").to_list()[:2], [probe_sign(4, "x"), probe_sign(7, "x")]
        )
        self.assertEqual(table.get_column("calibrated").to_list(), [0.0, 38.0, 19.0, 57.0])
        self.assertEqual(table.get_column("z_0.15").to_list(), [18.0, 56.0, 37.0, 75.0])

    def test_calibrated_scores_alone(self) -> None:
        """
        Input: two samples, one checkpoint and calibrated scores only, no probes.
        Expected: no probe sign or probe score columns.
        Check: the columns and the scores.
        """
        origins = pl.DataFrame({"index": [4, 7], "scenario_id": ["a", "b"], "source": ["F", "B"]})

        table = score_table([Path("one.ckpt")], origins, torch.tensor([[[0.25]], [[0.75]]]), ())

        self.assertEqual(
            table.columns, ["index", "scenario_id", "source", "checkpoint", "calibrated"]
        )
        self.assertEqual(table.get_column("calibrated").to_list(), [0.25, 0.75])


class TestEntrypoint(unittest.TestCase):
    """Unit tests for the module entrypoint."""

    def test_module_runs_hydra_main(self) -> None:
        """
        Input: ``python -m autoware_ml.scripts.tools.calibration_status.probe_checkpoints --help``.
        Expected: the module starts its Hydra main.
        Check: exit code 0 and Hydra's help text.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "autoware_ml.scripts.tools.calibration_status.probe_checkpoints",
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Powered by Hydra", result.stdout)


if __name__ == "__main__":
    unittest.main()
