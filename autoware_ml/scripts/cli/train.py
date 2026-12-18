# Copyright 2025 TIER IV, Inc.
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

"""Training entrypoint for Autoware-ML models.

This script wires Hydra configuration, Lightning runtime setup, the experiment
logger and trainer execution for model training.
"""

import logging

import hydra
from hydra.core.hydra_config import HydraConfig
import lightning as L
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf
import torch

from autoware_ml.builders.database_builder import build_datamodule
from autoware_ml.builders.experiment_logger_builder import (
    build_experiment_logger,
    build_run_context,
)
from autoware_ml.builders.model_builder import (
    build_model,
    build_data_preprocessor,
    resolve_weights_paths,
)
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.loggers.run import RunContext, write_run_records
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.utils.runtime import (
    configure_torch_runtime,
    restrict_console_logging_to_rank_zero,
    get_config_path,
    instantiate_callbacks,
    instantiate_trainer,
    log_configuration,
    resolve_work_dir,
    set_checkpoint_dir,
    set_seed,
)
from autoware_ml.resume.checkpoint_locator import RunPointer

logger = logging.getLogger(__name__)
_CONFIG_PATH = get_config_path()
CONFIG_NAME_PREFIX = "tasks/"


def train(
    trainer: L.Trainer,
    cfg: DictConfig,
    model: ModuleBaseModel,
    datamodule: DataModule,
    checkpoint_dir: str,
    resume_checkpoint_path: str | None,
) -> float:
    """
    Start a training loop.

    Args:
        trainer: Lightning trainer
        cfg: Hydra configuration
        model: Multi-task base model
        datamodule: Multi-task data module
        checkpoint_dir: Directory the checkpoints are saved to
        resume_checkpoint_path: Path to resume checkpoint, if any
    """

    logger.info("Starting training...")
    logger.info(f"Max epochs: {cfg.trainer.max_epochs}")
    logger.info(f"Accelerator: {cfg.trainer.get('accelerator', 'auto')}")
    logger.info(f"Devices: {cfg.trainer.get('devices', 'auto')}")

    trainer.fit(model, datamodule=datamodule, ckpt_path=resume_checkpoint_path)
    logger.info("Training completed!")
    logger.info("Saving checkpoints and artifacts...")
    logger.info(f"Checkpoints saved to: {checkpoint_dir}")

    # Return optimized metric for hyperparameter tuning, if running
    optimized_metric = cfg.get("optimized_metric", "val/loss")
    score = trainer.callback_metrics.get(optimized_metric)
    if score is None:
        available_metrics = sorted(str(key) for key in trainer.callback_metrics)
        raise ValueError(
            f"Optimized metric '{optimized_metric}' was not logged. "
            f"Available callback metrics: {available_metrics}"
        )

    return float(score)


def run_training(cfg: DictConfig, run: RunContext | None, trainer_logger: Logger | None) -> float:
    """Build the data module, the model and the trainer, then train.

    Args:
        cfg: Hydra configuration
        run: The training run, or ``None`` without an experiment logger
        trainer_logger: Lightning logger of the run, or ``None`` without an experiment logger

    Returns:
        The optimized metric.
    """
    # Build datamodule
    datamodule = build_datamodule(cfg)

    # Build model
    data_preprocessor = build_data_preprocessor(cfg)
    # A fine-tune config leaves weights at ??? and must be given --weights, so resolve it
    # rather than cfg.get, which reads ??? as None and would train from scratch. A resumed
    # run takes its weights from the checkpoint instead.
    resume_checkpoint_path = cfg.get("resume_checkpoint", None)
    weights_path = resolve_weights_paths(cfg, resuming=resume_checkpoint_path is not None)
    model = build_model(
        cfg,
        data_preprocessor=data_preprocessor,
        weights_path=weights_path,
        resume_checkpoint_path=resume_checkpoint_path,
        device=torch.device("cpu"),
        set_eval=False,
        enforce_full_coverage=False,
        skip_mismatched_weights=bool(cfg.get("skip_mismatched_weights", False)),
    )

    logger.info("Instantiating callbacks...")
    callbacks = instantiate_callbacks(cfg, logger_enabled=trainer_logger is not None)

    logger.info("Instantiating trainer...")
    trainer_root_dir = run.artifact_dir if run is not None else cfg.experiment_run_dir
    trainer: L.Trainer = instantiate_trainer(
        cfg,
        callbacks,
        trainer_logger,
        trainer_root_dir,
    )

    # Start training
    # Without a run ModelCheckpoint keeps its configured ${hydra:runtime.output_dir}/checkpoints.
    checkpoint_dir = run.checkpoints_dir if run is not None else resolve_work_dir() / "checkpoints"

    return train(
        trainer=trainer,
        cfg=cfg,
        model=model,
        datamodule=datamodule,
        checkpoint_dir=str(checkpoint_dir),
        resume_checkpoint_path=resume_checkpoint_path,
    )


@hydra.main(version_base=None, config_path=_CONFIG_PATH)
def main(cfg: DictConfig):
    """Main training function.

    Args:
        cfg: Hydra configuration
    """
    # First, so that every rank after rank zero stays silent from the config dump onwards.
    restrict_console_logging_to_rank_zero()
    log_configuration(cfg)
    config_name = HydraConfig.get().job.config_name
    if config_name is None:
        raise ValueError("Hydra config name is not available.")
    config_name = config_name.removeprefix(CONFIG_NAME_PREFIX)

    experiment_logger = build_experiment_logger(cfg)
    configure_torch_runtime()
    set_seed(cfg)
    if experiment_logger is None:
        return run_training(cfg, run=None, trainer_logger=None)

    run = build_run_context(cfg, experiment_logger, stage="train", config_name=config_name)
    # Held from its creation, so a config that does not resolve also fails the run.
    with experiment_logger.hold(run):
        run_pointer = RunPointer.from_env()
        if run_pointer is not None:
            # A relaunch of a preempted job finds its own run through this pointer, see
            # `autoware-ml train --resume-latest`.
            run_pointer.write(run.checkpoints_dir)
        set_checkpoint_dir(cfg, run.checkpoints_dir)
        with experiment_logger.session(
            run, OmegaConf.to_container(cfg, resolve=True)
        ) as trainer_logger:
            write_run_records(cfg, run, config_name, stage="train")
            return run_training(cfg, run, trainer_logger)


if __name__ == "__main__":
    main()
