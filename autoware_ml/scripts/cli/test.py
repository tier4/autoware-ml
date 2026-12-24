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

"""Evaluation entrypoint for Autoware-ML models.

This script wires Hydra configuration, Lightning runtime setup, the experiment
logger and trainer execution for evaluating trained checkpoints.
"""

import logging
from pathlib import Path
from types import MappingProxyType
from typing import Any
from collections.abc import Sequence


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
    build_weight_checkpoint_paths,
)
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.deployment.evaluation.deployed_test_callback import DeployedTest
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.loggers.run import RunContext, resolve_parent_run_id, write_run_records
from autoware_ml.utils.runtime import (
    configure_torch_runtime,
    restrict_console_logging_to_rank_zero,
    get_config_path,
    instantiate_callbacks,
    instantiate_trainer,
    log_configuration,
    set_seed,
)

logger = logging.getLogger(__name__)
_CONFIG_PATH = get_config_path()
CONFIG_NAME_PREFIX = "tasks/"


def test(
    trainer: L.Trainer,
    cfg: DictConfig,
    model: ModuleBaseModel,
    datamodule: DataModule,
    weight_paths: Sequence[str | Path],
) -> list[dict[str, Any]]:
    """
    Start an evaluation loop.

    Args:
        trainer: Lightning trainer
        cfg: Hydra configuration
        model: Multi-task base model
        datamodule: Multi-task data module
        weight_paths: Checkpoint paths already loaded into the model

    Returns:
        Per-dataloader metric dictionaries reported by the trainer.
    """

    logger.info("Starting evaluation...")
    logger.info(f"Weights: {[str(path) for path in weight_paths]}")
    logger.info(f"Accelerator: {cfg.trainer.get('accelerator', 'auto')}")
    logger.info(f"Devices: {cfg.trainer.get('devices', 'auto')}")

    # Weights are applied by the model builder, so the trainer must not reload a checkpoint.
    metrics = trainer.test(model, datamodule=datamodule, ckpt_path=None)
    logger.info("Evaluation completed!")

    return metrics


def run_evaluation(
    cfg: DictConfig,
    weight_paths: Sequence[Path],
    run: RunContext | None,
    trainer_logger: Logger | None,
) -> list[dict[str, Any]]:
    """Build the data module, the model and the trainer, then evaluate.

    With a ``deployed_test`` section, the run scores the deployed function of the model on the
    backend the section names, see :class:`DeployedTest`.

    Args:
        cfg: Hydra configuration
        weight_paths: Checkpoint paths loaded into the model
        run: The test run, or ``None`` without an experiment logger
        trainer_logger: Lightning logger of the run, or ``None`` without an experiment logger

    Returns:
        Per-dataloader metric dictionaries reported by the trainer.
    """
    # First, so that a wrong section stops the run before anything is built.
    deployed_test = DeployedTest.from_cfg(cfg)

    # Build datamodule
    datamodule = build_datamodule(cfg)

    # Build model
    data_preprocessor = build_data_preprocessor(cfg)
    model = build_model(
        cfg,
        data_preprocessor=data_preprocessor,
        weights_path=weight_paths,
        resume_checkpoint_path=None,
        device=torch.device("cpu"),
        set_eval=True,
        enforce_full_coverage=True,
    )

    logger.info("Instantiating callbacks...")
    callbacks = instantiate_callbacks(cfg, logger_enabled=trainer_logger is not None)
    if deployed_test is not None:
        callbacks.append(deployed_test)

    logger.info("Instantiating trainer...")
    trainer_root_dir = run.artifact_dir if run is not None else cfg.experiment_run_dir
    trainer: L.Trainer = instantiate_trainer(
        cfg,
        callbacks,
        trainer_logger,
        trainer_root_dir,
    )

    # Start evaluation
    return test(
        trainer=trainer,
        cfg=cfg,
        model=model,
        datamodule=datamodule,
        weight_paths=weight_paths,
    )


@hydra.main(version_base=None, config_path=_CONFIG_PATH)
def main(cfg: DictConfig):
    """Main evaluation function.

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

    # Configure weights and checkpoint paths
    weight_paths, checkpoint_path = build_weight_checkpoint_paths(cfg)

    experiment_logger = build_experiment_logger(cfg)
    configure_torch_runtime()
    set_seed(cfg)
    if experiment_logger is None:
        return run_evaluation(cfg, weight_paths, run=None, trainer_logger=None)

    # Nest the evaluation under the run that produced the primary checkpoint, when known
    parent_run_id = resolve_parent_run_id(checkpoint_path)
    run = build_run_context(
        cfg,
        experiment_logger,
        stage="test",
        config_name=config_name,
        parent_run_id=parent_run_id,
        extra_tags=MappingProxyType(
            {
                "checkpoint_path": str(checkpoint_path),
                "source_run_id": parent_run_id or "",
            }
        ),
    )
    # Held from its creation, so a config that does not resolve also fails the run.
    with experiment_logger.hold(run):
        with experiment_logger.session(
            run, OmegaConf.to_container(cfg, resolve=True)
        ) as trainer_logger:
            write_run_records(
                cfg,
                run,
                config_name,
                stage="test",
                extra_metadata=MappingProxyType(
                    {
                        "source_run_id": parent_run_id,
                        "checkpoint_path": str(checkpoint_path),
                    }
                ),
            )
            return run_evaluation(cfg, weight_paths, run, trainer_logger)


if __name__ == "__main__":
    main()
