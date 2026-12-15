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

"""Per-axis probe entrypoint for calibration status checkpoints.

This script scores checkpoints of a calibration status config on its first validation samples,
each once calibrated and once per axis and magnitude with only that axis perturbed by that
fixed magnitude, and writes the AUC of every axis and magnitude. It shows how well a checkpoint
tells a single small error from a calibrated camera, which the validation loss over random
perturbations does not. Preparing the variants of a sample takes far longer than scoring them,
so ``num_workers`` processes prepare the samples while the GPU scores them.

``+frames_per_scene`` keeps only the first frames of every scene, every source of a frame, so a
scene counts once however long it is. ``+output_scores`` also saves the score of every sample
and variant with the scene, time, location, source and probe signs of the sample, for
evaluations that pool the samples of a recording. ``+calibrated_only=true`` scores every sample
with its stored calibration alone, to audit the calibrations of a dataset; it needs
``+output_scores`` and writes no AUC.

Usage, with ``--config-dir`` naming the external config root of a config that lives there::

    python -m autoware_ml.scripts.tools.calibration_status.probe_checkpoints \\
        --config-dir <external config root> --config-name tasks/<task>/<model>/<config> \\
        '+checkpoints=[<checkpoint>,...]' +num_samples=<count> +output_csv=<file> \\
        num_workers=<count> [+frames_per_scene=<count>] [+output_scores=<file>] \\
        [+calibrated_only=true]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import logging
from pathlib import Path

import hydra
from jaxtyping import Float32
from omegaconf import DictConfig, OmegaConf
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from autoware_ml.builders.database_builder import build_datamodule
from autoware_ml.builders.model_builder import build_data_preprocessor, build_model
from autoware_ml.databases.schemas.dataset_schemas import DatasetTableSchema
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch, ModelGTSample
from autoware_ml.datamodule.base_dataset import ConcatDataset
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.transforms.base import TransformsCompose
from autoware_ml.transforms.camera_lidar.camera_lidar import CalibrationMisalignment
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.calibration import CalibrationStatus
from autoware_ml.utils.deploy import validate_cuda_available
from autoware_ml.utils.runtime import configure_torch_runtime, get_config_path, set_seed

logger = logging.getLogger(__name__)
_CONFIG_PATH = get_config_path()

# Magnitudes of the probe in degrees for the rotations and in meters for the translations
PROBE_MAGNITUDES: Mapping[str, tuple[float, ...]] = {
    "roll": (0.1, 0.2, 0.3),
    "pitch": (0.1, 0.2, 0.3),
    "yaw": (0.1, 0.2, 0.3),
    "x": (0.05, 0.10, 0.15),
    "y": (0.05, 0.10, 0.15),
    "z": (0.05, 0.10, 0.15),
}
PROBES: tuple[tuple[str, float], ...] = tuple(
    (axis, magnitude) for axis, magnitudes in PROBE_MAGNITUDES.items() for magnitude in magnitudes
)
_ROTATION_AXES = ("roll", "pitch", "yaw")
_TRANSLATION_AXES = ("x", "y", "z")


class FixedCalibrationMisalignment(CalibrationMisalignment):
    """Calibration misalignment applying one fixed noise to every camera of a sample."""

    def __init__(self, *, rotation_degrees: Sequence[float], translation: Sequence[float]) -> None:
        """Initialize the FixedCalibrationMisalignment transform.

        Args:
            rotation_degrees: Roll, pitch and yaw of the noise in degrees.
            translation: x, y and z translation of the noise in meters.
        """
        super().__init__(probability=1.0)
        self.noise_transform = self.compose_noise_transform(rotation_degrees, translation)

    def sample_noise_transform(self) -> Float32[torch.Tensor, "4 4"]:
        """Return the fixed noise.

        Returns:
            A copy of the homogeneous noise transform.
        """
        return self.noise_transform.clone()


def probe_sign(sample_index: int, axis: str) -> float:
    """Return the sign of the probes of one axis of one sample.

    The sign is the low bit of SHA-256 of ``"<sample_index>:<axis>"``, so a sample is perturbed
    the same way for every checkpoint and every run.

    Args:
        sample_index: Index of the sample in the validation split.
        axis: One of roll, pitch, yaw, x, y and z.

    Returns:
        1.0 or -1.0.
    """
    return 1.0 if hashlib.sha256(f"{sample_index}:{axis}".encode()).digest()[-1] & 1 else -1.0


def probe_misalignment(
    sample_index: int, axis: str, magnitude: float
) -> FixedCalibrationMisalignment:
    """Build the probe perturbing one axis of one sample by a fixed magnitude.

    Args:
        sample_index: Index of the sample in the validation split.
        axis: One of roll, pitch, yaw, x, y and z.
        magnitude: Magnitude of the perturbation, degrees or meters.

    Returns:
        The misalignment perturbing only ``axis``, with the sign of ``probe_sign``.
    """
    sign = probe_sign(sample_index, axis)
    rotation = [sign * magnitude if name == axis else 0.0 for name in _ROTATION_AXES]
    translation = [sign * magnitude if name == axis else 0.0 for name in _TRANSLATION_AXES]
    return FixedCalibrationMisalignment(rotation_degrees=rotation, translation=translation)


def split_test_pipeline(cfg: DictConfig) -> tuple[list[DictConfig], list[DictConfig]]:
    """Split the test pipeline of a config around its calibration misalignment.

    Args:
        cfg: Hydra configuration of a calibration status experiment.

    Returns:
        The steps before the misalignment and the steps after it.

    Raises:
        ValueError: If the test pipeline does not hold exactly one calibration misalignment.
    """
    pipeline = list(cfg.datasets.test.transforms.pipeline)
    indices = [
        index
        for index, step in enumerate(pipeline)
        if step._target_.endswith("CalibrationMisalignment")
    ]
    if len(indices) != 1:
        raise ValueError(
            f"The test pipeline must hold one calibration misalignment, found {len(indices)}."
        )
    return pipeline[: indices[0]], pipeline[indices[0] + 1 :]


def roc_auc(
    negatives: Float32[torch.Tensor, " num_negatives"],
    positives: Float32[torch.Tensor, " num_positives"],
) -> float:
    """Return the probability that a positive scores above a negative, a tie counting half.

    Args:
        negatives: Scores of the calibrated samples.
        positives: Scores of the perturbed samples.

    Returns:
        The area under the ROC curve.
    """
    above = (positives[:, None] > negatives[None, :]).double().mean()
    ties = (positives[:, None] == negatives[None, :]).double().mean()
    return float(above + 0.5 * ties)


def scene_frames(dataset: ConcatDataset, frames_per_scene: int) -> list[int]:
    """Return the split indices of the first frames of every scene.

    Every source of a kept frame is kept. A source the split repeats counts once.

    Args:
        dataset: Split whose scenes are sampled.
        frames_per_scene: Number of leading frames, in time order, kept per scene.

    Returns:
        Split indices in increasing order.
    """
    indices = []
    start = 0
    for source, end in zip(dataset.datasets, dataset.ends):
        kept = (
            source.dataset_records_dataframe.with_row_index("record")
            .sort(DatasetTableSchema.TIMESTAMP_SECONDS.name)
            .group_by(DatasetTableSchema.SCENARIO_ID.name, maintain_order=True)
            .head(frames_per_scene)
            .get_column("record")
            .sort()
        )
        per_record = source.samples_per_record
        indices.extend(
            start + record * per_record + offset for record in kept for offset in range(per_record)
        )
        start = end
    return indices


def sample_origins(dataset: ConcatDataset, indices: Sequence[int]) -> pl.DataFrame:
    """Return the scene, time, location and source of every sample.

    Args:
        dataset: Split the samples come from.
        indices: Split indices of the samples.

    Returns:
        One row per sample with its split index, scenario ID, record time, location, and lidar
        or camera source. The location is null when the records have none, the source empty
        for a dataset serving one sample per record.
    """
    names = (
        DatasetTableSchema.SCENARIO_ID.name,
        DatasetTableSchema.TIMESTAMP_SECONDS.name,
        DatasetTableSchema.LOCATION.name,
    )
    columns: dict[int, dict[str, list]] = {}
    rows, sources = [], []
    for index in indices:
        source_index, sample_index = dataset.locate(index)
        source = dataset.datasets[source_index]
        if source_index not in columns:
            records = source.dataset_records_dataframe
            columns[source_index] = {
                name: records.get_column(name).to_list() if name in records.columns else None
                for name in names
            }
        record = source.record_index(sample_index)
        rows.append(
            {
                name: None if values is None else values[record]
                for name, values in columns[source_index].items()
            }
        )
        cameras = getattr(source, "lidar_sources", None) or getattr(source, "camera_sources", None)
        sources.append(cameras[sample_index % source.samples_per_record] if cameras else "")
    return pl.concat(
        [
            pl.DataFrame({"index": list(indices)}),
            pl.DataFrame(rows, schema=list(names)),
            pl.DataFrame({"source": sources}),
        ],
        how="horizontal",
    )


class ProbeVariants(Dataset):
    """Validation samples, each calibrated and once per probe, through the test transforms.

    An item is the list of variants of one sample, so the workers of a ``DataLoader`` prepare
    whole samples in parallel. A variant depends only on its sample and probe, so the variants
    are the same for any number of workers.
    """

    def __init__(
        self,
        samples: Dataset,
        finish: TransformsCompose,
        indices: Sequence[int],
        probes: Sequence[tuple[str, float]] = PROBES,
    ) -> None:
        """Initialize the ProbeVariants dataset.

        Args:
            samples: Validation samples before their calibration misalignment.
            finish: Test transforms after the calibration misalignment.
            indices: Indices of the probed samples in ``samples``.
            probes: Axis and magnitude of every probe, none to keep the calibrated sample only.
        """
        self.samples = samples
        self.finish = finish
        self.indices = list(indices)
        self.probes = tuple(probes)
        self.calibrated = CalibrationMisalignment(probability=0.0)

    def __len__(self) -> int:
        """Return the number of probed samples.

        Returns:
            The number of probed samples.
        """
        return len(self.indices)

    def __getitem__(self, item: int) -> list[ModelGTSample]:
        """Return the variants of one probed sample.

        Args:
            item: Position of the sample among the probed samples.

        Returns:
            ``1 + len(probes)`` finished variants, the calibrated sample first and the probes
            in their order.
        """
        index = self.indices[item]
        sample = self.samples[index]
        variants = [self.calibrated(sample)] + [
            probe_misalignment(index, axis, magnitude)(sample) for axis, magnitude in self.probes
        ]
        return [self.finish(variant) for variant in variants]


def score_variants(
    models: Sequence[ModuleBaseModel], batch: ModelGTBatch
) -> Float32[torch.Tensor, "num_checkpoints num_variants"]:
    """Return the miscalibrated probability of every checkpoint on every variant.

    Args:
        models: Checkpoints of one config, in evaluation mode on the same device.
        batch: Collated variants of one sample.

    Returns:
        Probabilities of shape ``(len(models), num_variants)``.
    """
    batch = batch.to_device(models[0].device)
    with torch.no_grad():
        batch_inputs = models[0].on_after_batch_transfer(batch, dataloader_idx=0)
        probabilities = [
            model.decode_outputs(batch_inputs, model(batch_inputs))
            .calibration_status_predictions.probabilities[:, CalibrationStatus.MISCALIBRATED.value]
            .cpu()
            for model in models
        ]
    return torch.stack(probabilities)


def score_table(
    checkpoints: Sequence[Path],
    origins: pl.DataFrame,
    scores: Float32[torch.Tensor, "num_samples num_checkpoints num_variants"],
    probes: Sequence[tuple[str, float]] = PROBES,
) -> pl.DataFrame:
    """Return the score of every sample, checkpoint and variant with the origin of the sample.

    Args:
        checkpoints: Scored checkpoints, in the order of the scores.
        origins: Origin of every sample, see ``sample_origins``.
        scores: Miscalibrated probabilities, the calibrated sample first and the probes in their
            order.
        probes: Axis and magnitude of every probe of the scores.

    Returns:
        One row per sample and checkpoint: the origin, the probe sign of every probed axis
        (``sign_<axis>``), the checkpoint and one score column per variant (``calibrated`` and
        ``<axis>_<magnitude>``).
    """
    axes = dict.fromkeys(axis for axis, _ in probes)
    signs = pl.DataFrame(
        {
            f"sign_{axis}": [probe_sign(index, axis) for index in origins.get_column("index")]
            for axis in axes
        }
    )
    variants = ["calibrated"] + [f"{axis}_{magnitude:g}" for axis, magnitude in probes]
    return pl.concat(
        [
            pl.concat(
                [
                    origins,
                    signs,
                    pl.DataFrame({"checkpoint": [str(checkpoint)] * len(origins)}),
                    pl.DataFrame(
                        scores[:, checkpoint_index].numpy(), schema=variants, orient="row"
                    ),
                ],
                how="horizontal",
            )
            for checkpoint_index, checkpoint in enumerate(checkpoints)
        ]
    )


@hydra.main(version_base=None, config_path=_CONFIG_PATH)
def main(cfg: DictConfig) -> None:
    """Write the per-axis AUC of every checkpoint of ``+checkpoints`` to ``+output_csv``.

    With ``+calibrated_only=true``, every sample is scored with its stored calibration alone and
    only ``+output_scores`` is written.

    The first ``+num_samples`` validation samples, or of the first ``+frames_per_scene`` frames
    of every scene, go through the test transforms with the calibration misalignment replaced
    by the probes, prepared by ``num_workers`` processes. With ``+output_scores``, the score of
    every sample, checkpoint and variant is also written there as Parquet, see ``score_table``.

    Args:
        cfg: Hydra configuration.

    Raises:
        FileNotFoundError: If a checkpoint or the directory of an output file does not exist.
        ValueError: If no sample or frame is asked for, the calibrated-only mode has no score
            file, or the test pipeline does not hold exactly one calibration misalignment.
    """
    checkpoints = [Path(path) for path in cfg.checkpoints]
    calibrated_only = bool(cfg.get("calibrated_only", False))
    probes = () if calibrated_only else PROBES
    output_csv = None if calibrated_only else Path(cfg.output_csv)
    output_scores = Path(cfg.output_scores) if cfg.get("output_scores") else None
    if calibrated_only and output_scores is None:
        raise ValueError("calibrated_only writes no AUC, so it needs output_scores.")
    frames_per_scene = cfg.get("frames_per_scene")
    outputs = [path for path in (output_csv, output_scores) if path is not None]
    required = [*checkpoints, *(output.parent for output in outputs)]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints or output directory: {missing}")
    if cfg.num_samples < 1:
        raise ValueError(f"num_samples must be positive, got {cfg.num_samples}.")
    if frames_per_scene is not None and frames_per_scene < 1:
        raise ValueError(f"frames_per_scene must be positive, got {frames_per_scene}.")
    before, after = split_test_pipeline(cfg)

    validate_cuda_available()
    configure_torch_runtime()
    set_seed(cfg)
    finish = hydra.utils.instantiate(
        OmegaConf.merge(cfg.datasets.test.transforms, {"pipeline": after})
    )
    cfg.datasets.test.transforms.pipeline = before
    models = [
        build_model(
            cfg,
            data_preprocessor=build_data_preprocessor(cfg),
            device=torch.device("cuda"),
            weights_path=checkpoint,
            resume_checkpoint_path=None,
            set_eval=True,
            enforce_full_coverage=True,
        )
        for checkpoint in checkpoints
    ]
    datamodule = build_datamodule(cfg)
    datamodule.prepare_data()
    datamodule.setup_splits((SplitType.VAL,))
    dataset = datamodule.datasets[SplitType.VAL]
    if frames_per_scene is None:
        indices = list(range(len(dataset)))
    else:
        indices = scene_frames(dataset, frames_per_scene)
    indices = indices[: cfg.num_samples]
    num_samples = len(indices)
    loader = DataLoader(
        ProbeVariants(dataset, finish, indices, probes),
        batch_size=None,
        collate_fn=dataset.collate_fn,
        num_workers=cfg.num_workers,
    )
    sample_scores = []
    for batch in loader:
        sample_scores.append(score_variants(models, batch))
        if len(sample_scores) % 100 == 0:
            logger.info("Scored %d of %d samples", len(sample_scores), num_samples)
    scores = torch.stack(sample_scores)

    if output_csv is not None:
        with output_csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["checkpoint", "axis", "magnitude", "auc", "num_samples"])
            for checkpoint_index, checkpoint in enumerate(checkpoints):
                for probe_index, (axis, magnitude) in enumerate(probes, start=1):
                    auc = roc_auc(
                        scores[:, checkpoint_index, 0], scores[:, checkpoint_index, probe_index]
                    )
                    writer.writerow([checkpoint, axis, magnitude, f"{auc:.4f}", num_samples])
                    logger.info("%s %s %.2f: AUC %.4f", checkpoint.name, axis, magnitude, auc)
        logger.info("Wrote the AUC of %d checkpoints to %s", len(checkpoints), output_csv)
    if output_scores is not None:
        origins = sample_origins(dataset, indices)
        score_table(checkpoints, origins, scores, probes).write_parquet(output_scores)
        logger.info("Wrote the scores of %d samples to %s", num_samples, output_scores)


if __name__ == "__main__":
    main()
