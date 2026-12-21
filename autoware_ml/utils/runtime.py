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

"""Shared runtime helpers for train/test entrypoints.

This module centralizes setup logic used by runtime entrypoints, including
seeding, callback creation, trainer construction, and logging helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf, open_dict
import polars as pl

from autoware_ml.utils.config.resolvers import register_config_resolvers
from autoware_ml.utils.config.settings import CONFIGS_ROOT, SETTINGS_FILE, Settings

logger = logging.getLogger(__name__)

register_config_resolvers(Settings.read(SETTINGS_FILE))


class RankZeroConsoleFilter(logging.Filter):
    """Drop console records on every rank but global rank zero.

    The rank is read when the record is emitted rather than when the filter is
    installed, so it stays correct after the Lightning strategy replaces the
    environment-derived rank with the true global rank.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Return whether the record may reach the console.

        Args:
            record: Record about to be emitted.

        Returns:
            ``True`` on global rank zero, ``False`` elsewhere.
        """
        return rank_zero_only.rank == 0


def restrict_console_logging_to_rank_zero() -> None:
    """Keep worker ranks out of the console without touching their log files.

    Hydra's default job logging attaches a stdout ``StreamHandler`` and a
    ``FileHandler`` to the root logger. Filtering only the stream handler leaves
    every rank writing its own complete log file, while the console carries a
    single unduplicated stream from rank zero.
    """
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler):
            continue
        if isinstance(handler, logging.StreamHandler):
            handler.addFilter(RankZeroConsoleFilter())


def get_config_path() -> str:
    """Return the bundled Hydra config root path.

    Returns:
        Absolute path to the bundled ``autoware_ml/configs`` directory.
    """
    return str(CONFIGS_ROOT)


def log_configuration(cfg: DictConfig) -> None:
    """Log the resolved Hydra configuration.

    Args:
        cfg: Fully composed Hydra configuration.
    """
    logger.info("=" * 80)
    logger.info("Configuration:")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80)
    # Log polars number of threads
    logger.info(f"POLARS_MAX_THREADS: {pl.thread_pool_size()}")


def resolve_work_dir() -> Path:
    """Return Hydra's runtime output directory.

    Returns:
        Output directory assigned to the current Hydra job.
    """
    return Path(HydraConfig.get().runtime.output_dir)


def configure_torch_runtime() -> None:
    """Apply shared PyTorch runtime settings for GPU execution.

    The helper enables TF32-friendly settings when CUDA is available and logs
    the active GPU device.
    """
    if not torch.cuda.is_available():
        return

    torch.set_float32_matmul_precision("medium")
    torch.backends.cudnn.fp32_precision = "tf32"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info("TF32 precision enabled for improved performance")


def set_seed(cfg: DictConfig) -> None:
    """Seed all supported random generators when configured.

    Args:
        cfg: Fully composed Hydra configuration.
    """
    if "seed" not in cfg:
        return
    L.seed_everything(cfg.seed, workers=True)
    logger.info(f"Random seed: {cfg.seed}")


def set_checkpoint_dir(cfg: DictConfig, checkpoint_dir: Path) -> None:
    """Point every checkpoint-writing callback of the config at a checkpoint directory.

    Training runs recorded by an experiment logger keep their checkpoints in the run directory.
    Every callback that writes checkpoints (``ModelCheckpoint``, ``PeriodicCheckpoint``, ...)
    declares a ``dirpath``. The config is changed before it is logged, so the logged
    ``dirpath`` is where the checkpoints land.

    Args:
        cfg: Fully composed Hydra configuration.
        checkpoint_dir: Checkpoint directory of the run.
    """
    if "callbacks" not in cfg:
        return
    for callback_cfg in cfg.callbacks.values():
        if callback_cfg is None:
            continue
        if "dirpath" in callback_cfg:
            with open_dict(callback_cfg):
                callback_cfg.dirpath = str(checkpoint_dir)


def instantiate_callbacks(cfg: DictConfig, logger_enabled: bool = True) -> list[L.Callback]:
    """Instantiate configured Lightning callbacks.

    Args:
        cfg: Fully composed Hydra configuration.
        logger_enabled: Whether the trainer will attach a logger.

    Returns:
        Instantiated callback list. Returns an empty list when callbacks are
        not configured.
    """
    if "callbacks" not in cfg:
        return []

    callbacks = []
    for callback_cfg in cfg.callbacks.values():
        if callback_cfg is None:
            continue
        target = callback_cfg.get("_target_", "")
        if not logger_enabled and target == "lightning.pytorch.callbacks.LearningRateMonitor":
            continue
        callbacks.append(hydra.utils.instantiate(callback_cfg))
    return callbacks


def instantiate_trainer(
    cfg: DictConfig,
    callbacks: list[L.Callback],
    trainer_logger: Logger | None,
    root_dir: Path,
) -> L.Trainer:
    """Instantiate the Lightning trainer for the current stage.

    Args:
        cfg: Fully composed Hydra configuration.
        callbacks: Callback instances attached to the trainer.
        trainer_logger: Optional logger instance passed to the trainer.
        root_dir: Runtime output directory used as the trainer root.

    Returns:
        Instantiated Lightning trainer.

    Raises:
        ValueError: If the trainer uses more than one device in a job of a Hydra multirun.
    """
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=trainer_logger if trainer_logger is not None else False,
        default_root_dir=str(root_dir),
    )
    # Lightning starts the processes of the other devices with the command line of this one,
    # which in a multirun holds the whole sweep, so each of them would run every job into a run
    # of its own. The check runs before fit, which is where those processes start.
    if (
        trainer.world_size > 1
        and HydraConfig.initialized()
        and HydraConfig.get().mode == RunMode.MULTIRUN
    ):
        raise ValueError(
            f"A Hydra multirun runs every job on one device, but this trainer uses "
            f"{trainer.world_size}. Set trainer.devices=1, or start the jobs as separate "
            "commands."
        )
    return trainer
