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

"""Quantization entrypoint: floating-point checkpoint in, quantized checkpoint out.

``quantization.mode: ptq`` prepares the model's quantized tree, calibrates it on the
validation split and saves ``ptq.ckpt``. ``quantization.mode: qat`` fine-tunes the quantized
tree with :class:`~autoware_ml.quantization.qat_callback.QATCallback` in a short training run,
from which Lightning saves ``best.ckpt`` and ``last.ckpt``. Both kinds of checkpoint embed
their quantization description. ``quantization.dry_run: true`` only logs the placement table,
on CPU without weights or data.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import DataLoader

from autoware_ml.builders.database_builder import build_datamodule
from autoware_ml.builders.mlflow_builder import build_mlflow_run_context
from autoware_ml.builders.model_builder import (
    build_data_preprocessor,
    build_model,
    build_weight_checkpoint_paths,
)
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.quantization.checkpoint import QuantizationDescription, save_quantized_checkpoint
from autoware_ml.quantization.config import Mode, QuantizationConfig
from autoware_ml.quantization.core.calibration import Calibrator, default_calib_forward
from autoware_ml.quantization.core.quantizer_state import (
    disable_quantizers_in,
    log_quantizer_status,
    validate_quantizer_amax,
)
from autoware_ml.quantization.plan import prepare_quantized_tree
from autoware_ml.quantization.qat_callback import QATCallback
from autoware_ml.scripts.cli.train import fit_model
from autoware_ml.utils.deploy import validate_cuda_available
from autoware_ml.utils.mlflow_helpers import (
    MlflowRunContext,
    build_run_metadata,
    log_config_params,
    resolve_deploy_lineage,
    write_run_config_artifacts,
    write_run_metadata,
)
from autoware_ml.utils.runtime import (
    configure_torch_runtime,
    get_config_path,
    log_configuration,
    restrict_console_logging_to_rank_zero,
    set_seed,
)

logger = logging.getLogger(__name__)

_CONFIG_PATH = get_config_path()
CONFIG_NAME_PREFIX = "tasks/"
PTQ_CHECKPOINT_NAME = "ptq.ckpt"

_MAX_CALIBRATION_WORKERS = 4


def parse_quantization_config(cfg: DictConfig) -> QuantizationConfig:
    """Read the ``quantization`` section the quantize command runs from.

    Args:
        cfg: Hydra configuration.

    Returns:
        The validated section.

    Raises:
        ValueError: When the section is missing or disabled.
    """
    if cfg.get("quantization") is None:
        raise ValueError("Config must define a 'quantization' section for quantize.")
    quantization_config = QuantizationConfig.from_dict(
        OmegaConf.to_container(cfg.quantization, resolve=True)
    )
    if not quantization_config.enabled:
        raise ValueError("quantization.enabled must be true for quantize.")
    return quantization_config


def build_calibration_dataloader(
    datamodule: DataModule, batch_size: int, seed: int | None, shuffle: bool
) -> DataLoader:
    """Build the calibration batches from the validation split and its test-time pipeline.

    The test split stays out of everything that produces a model, and training augmentation
    would skew the calibration statistics.

    Args:
        datamodule: The experiment's data module.
        batch_size: Calibration batch size.
        seed: Seeds the global generators and the shuffling; ``None`` leaves them alone.
        shuffle: Whether to draw the samples in random order.

    Returns:
        A dataloader over the validation dataset.
    """
    datamodule.prepare_data()
    datamodule.setup("validate")
    val_loader = datamodule.val_dataloader()
    if seed is not None:
        L.seed_everything(seed)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed if seed is not None else 0)
    return DataLoader(
        dataset=val_loader.dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=min(int(val_loader.num_workers), _MAX_CALIBRATION_WORKERS),
        collate_fn=val_loader.collate_fn,
        generator=generator,
    )


def run_ptq(
    model: ModuleBaseModel,
    quantization_config: QuantizationConfig,
    datamodule: DataModule,
    checkpoints_dir: Path,
) -> Path:
    """Prepare the quantized tree, calibrate it and save the quantized checkpoint.

    Args:
        model: The model with its floating-point training weights, BN not folded.
        quantization_config: The ``quantization`` section.
        datamodule: The experiment's data module.
        checkpoints_dir: Directory the checkpoint is written to.

    Returns:
        Path of the written checkpoint.

    Raises:
        ValueError: When the section has no ``ptq`` block.
    """
    ptq = quantization_config.ptq
    if ptq is None:
        raise ValueError("quantization.mode='ptq' requires a quantization.ptq block.")

    prepared = prepare_quantized_tree(model, quantization_config)
    num_batches = math.ceil(ptq.calibrate_samples / ptq.batch_size)
    dataloader = build_calibration_dataloader(
        datamodule, batch_size=ptq.batch_size, seed=ptq.calib_seed, shuffle=ptq.calib_shuffle
    )
    logger.info(
        "PTQ calibration: %d samples in %d batches (batch_size=%d, seed=%s, shuffle=%s, %s)",
        ptq.calibrate_samples,
        num_batches,
        ptq.batch_size,
        ptq.calib_seed,
        ptq.calib_shuffle,
        quantization_config.calibration.describe(),
    )
    Calibrator(model).calibrate(
        dataloader,
        num_batches=num_batches,
        calibration=quantization_config.calibration,
        forward_fn=default_calib_forward,
    )
    # Disabled before validating: the skip_quantize quantizers were never calibrated.
    disable_quantizers_in(model, prepared.skip_names)
    validate_quantizer_amax(model)
    log_quantizer_status(model)
    return save_quantized_checkpoint(
        model,
        checkpoints_dir / PTQ_CHECKPOINT_NAME,
        QuantizationDescription(
            config=quantization_config, placement_record=prepared.placement_record
        ),
    )


def apply_qat_trainer_overrides(cfg: DictConfig, quantization_config: QuantizationConfig) -> None:
    """Turn the training config into the schedule of the QAT fine-tune, in place.

    ``quantization.qat`` sets the epochs, the learning rate, its schedule and
    ``val_check_interval``. One device and ``32-true`` precision are what
    :class:`QATCallback` requires. Sanity validation is off because it would run before the
    quantizers are calibrated, and validation runs every epoch, without the
    ``dynamic_validation`` callback, so that a few epochs still produce a best checkpoint.

    Call it before anything is instantiated from ``cfg``: the model binds its optimizer and
    scheduler when it is built.

    Args:
        cfg: Hydra configuration of the experiment.
        quantization_config: The parsed ``quantization`` section.

    Raises:
        ValueError: When the section has no ``qat`` block.
    """
    qat = quantization_config.qat
    if qat is None:
        raise ValueError("quantization.mode='qat' requires a quantization.qat block.")
    with open_dict(cfg):
        cfg.trainer.max_epochs = qat.epochs
        cfg.trainer.devices = 1
        cfg.trainer.precision = "32-true"
        cfg.trainer.num_sanity_val_steps = 0
        cfg.trainer.check_val_every_n_epoch = 1
        cfg.trainer.val_check_interval = qat.val_check_interval
        if "callbacks" in cfg and "dynamic_validation" in cfg.callbacks:
            cfg.callbacks.dynamic_validation = None
        # model.optimizer interpolates the top-level optimizer node; setting lr through the
        # interpolation would replace it with a bare {lr} and lose the target.
        optimizer = OmegaConf.to_container(cfg.model.optimizer, resolve=True)
        optimizer["lr"] = qat.lr
        cfg.model.optimizer = optimizer
        scheduler, scheduler_config = qat.schedule.build_lightning_scheduler(qat.lr)
        cfg.model.scheduler = scheduler
        cfg.model.scheduler_config = scheduler_config
    logger.info(
        "QAT config: epochs=%d, peak lr=%g (%s), freeze_unquantized=%s, validation every %.2f "
        "epoch, calibrate_samples=%d (single device, no sanity validation)",
        qat.epochs,
        qat.lr,
        qat.schedule.describe(),
        qat.freeze_unquantized,
        qat.val_check_interval,
        qat.calibrate_samples,
    )


def run_qat(
    cfg: DictConfig,
    model: ModuleBaseModel,
    quantization_config: QuantizationConfig,
    datamodule: DataModule,
    checkpoints_dir: Path,
    run_context: MlflowRunContext | None,
    config_name: str,
) -> Path:
    """Fine-tune the floating-point model with QAT and return the checkpoint to deploy.

    Args:
        cfg: Hydra configuration, already carrying the QAT schedule
            (:func:`apply_qat_trainer_overrides`).
        model: The model with its floating-point training weights, BN not folded.
        quantization_config: The ``quantization`` section.
        datamodule: The experiment's data module.
        checkpoints_dir: Directory the checkpoints are written to.
        run_context: The quantize run, or ``None`` without a tracker.
        config_name: User-facing config name, for the trainer logger.

    Returns:
        Path of the best checkpoint, or of ``last.ckpt`` when no validation scored one.

    Raises:
        FileNotFoundError: When training wrote neither checkpoint.
    """
    model.train()
    trainer = fit_model(
        cfg,
        model,
        datamodule,
        run_context,
        config_name,
        stage="quantize",
        checkpoint_dir=checkpoints_dir,
        extra_callbacks=[QATCallback(quantization_config)],
    )

    checkpoint_callback = trainer.checkpoint_callback
    best_model_path = checkpoint_callback.best_model_path if checkpoint_callback else ""
    if best_model_path and Path(best_model_path).exists():
        return Path(best_model_path)
    last_path = checkpoints_dir / "last.ckpt"
    if last_path.exists():
        logger.warning(
            "QAT produced no best checkpoint: validation never ran, or the checkpoint "
            "callback monitors no metric. Falling back to last.ckpt."
        )
        return last_path
    raise FileNotFoundError(
        f"QAT training produced no checkpoint under {checkpoints_dir} (expected best or last)."
    )


def record_quantize_run(
    cfg: DictConfig,
    run_context: MlflowRunContext,
    config_name: str,
    checkpoint_path: Path,
) -> None:
    """Persist what a quantize run was made from into its MLflow artifacts.

    Args:
        cfg: Hydra configuration.
        run_context: The quantize run.
        config_name: User-facing config name.
        checkpoint_path: Primary checkpoint the run quantizes.
    """
    write_run_config_artifacts(cfg, run_context.artifact_dir)
    write_run_metadata(
        run_context.artifact_dir,
        build_run_metadata(
            run_context,
            config_name,
            run_context.hydra_dir,
            "quantize",
            extra_metadata={"checkpoint_path": str(checkpoint_path)},
        ),
    )
    log_config_params(
        MlflowClient(tracking_uri=run_context.tracking_uri),
        run_context.run_id,
        OmegaConf.to_container(cfg, resolve=True),
    )


@hydra.main(version_base=None, config_path=_CONFIG_PATH)
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint of the quantize command.

    Args:
        cfg: Hydra configuration
    """
    run_quantize(cfg)


def run_quantize(cfg: DictConfig) -> None:
    """Quantize the configured model checkpoint under its MLflow quantize run.

    The MLflow run, when logging is enabled, is marked FAILED if anything after its creation
    raises and FINISHED otherwise, so a crashed quantize never stays RUNNING.

    Args:
        cfg: Hydra configuration
    """
    # First, so that every rank after rank zero stays silent from the config dump onwards.
    restrict_console_logging_to_rank_zero()
    quantization_config = parse_quantization_config(cfg)
    if quantization_config.mode is Mode.QAT:
        # Before the config is logged, recorded or instantiated.
        apply_qat_trainer_overrides(cfg, quantization_config)

    log_configuration(cfg)
    config_name = HydraConfig.get().job.config_name
    if config_name is None:
        raise ValueError("Hydra config name is not available.")
    config_name = config_name.removeprefix(CONFIG_NAME_PREFIX)

    if quantization_config.dry_run:
        model = build_model(
            cfg,
            data_preprocessor=build_data_preprocessor(cfg),
            weights_path=None,
            resume_checkpoint_path=None,
            device=torch.device("cpu"),
            set_eval=True,
        )
        prepare_quantized_tree(model, quantization_config).placement_record.log_table()
        logger.info("quantization.dry_run=true: stopping before calibration.")
        return

    weight_paths, checkpoint_path = build_weight_checkpoint_paths(cfg)

    # Nest the quantize run under the source training run, when there is exactly one
    parent_run_id, source_checkpoints = resolve_deploy_lineage(weight_paths)
    run_context = build_mlflow_run_context(
        cfg,
        stage="quantize",
        config_name=config_name,
        logger_enabled=cfg.get("logger") is not None,
        parent_run_id=parent_run_id,
        extra_tags=MappingProxyType(
            {
                "checkpoint_path": str(checkpoint_path),
                "quantization_mode": quantization_config.mode.value,
                "source_run_id": parent_run_id or "",
                "source_checkpoint_count": str(len(source_checkpoints)),
            }
        ),
    )

    if run_context is None:
        _quantize(cfg, quantization_config, weight_paths, config_name, run_context=None)
        return

    try:
        record_quantize_run(cfg, run_context, config_name, checkpoint_path=checkpoint_path)
        _quantize(cfg, quantization_config, weight_paths, config_name, run_context=run_context)
    except Exception:
        MlflowClient(tracking_uri=run_context.tracking_uri).set_terminated(
            run_context.run_id, status=RunStatus.to_string(RunStatus.FAILED)
        )
        raise
    MlflowClient(tracking_uri=run_context.tracking_uri).set_terminated(
        run_context.run_id, status=RunStatus.to_string(RunStatus.FINISHED)
    )


def _quantize(
    cfg: DictConfig,
    quantization_config: QuantizationConfig,
    weight_paths: Sequence[Path],
    config_name: str,
    run_context: MlflowRunContext | None,
) -> None:
    """Build the data module and the floating-point model, then quantize it by PTQ or QAT.

    Args:
        cfg: Hydra configuration.
        quantization_config: The parsed ``quantization`` section.
        weight_paths: Floating-point checkpoints the model is built from.
        config_name: User-facing config name, for the QAT trainer logger.
        run_context: The quantize run, whose ``checkpoints`` directory receives the
            checkpoint. Without one it lands in ``experiment_run_dir`` of the config.
    """
    validate_cuda_available()
    configure_torch_runtime()
    set_seed(cfg)

    if run_context is not None:
        checkpoints_dir = run_context.checkpoints_dir
    elif cfg.get("experiment_run_dir") is not None:
        checkpoints_dir = Path(cfg.experiment_run_dir)
    else:
        raise ValueError(
            "Output directory must be specified in the configuration or obtained from "
            "MLflow run context."
        )
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Checkpoint directory for the quantized model: %s", checkpoints_dir)

    datamodule = build_datamodule(cfg)
    model = build_model(
        cfg,
        data_preprocessor=build_data_preprocessor(cfg),
        weights_path=weight_paths,
        resume_checkpoint_path=None,
        device=torch.device("cuda"),
        set_eval=True,
        enforce_full_coverage=True,
        allow_quantized_weights=False,
    )
    if quantization_config.mode is Mode.PTQ:
        result_path = run_ptq(model, quantization_config, datamodule, checkpoints_dir)
    else:
        result_path = run_qat(
            cfg, model, quantization_config, datamodule, checkpoints_dir, run_context, config_name
        )
    logger.info("Quantization complete. Deploy with: autoware-ml deploy --weights %s", result_path)


if __name__ == "__main__":
    main()
