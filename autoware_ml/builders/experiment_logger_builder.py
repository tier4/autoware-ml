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

"""Builders of the experiment logger of a config and of the run of a stage."""

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from autoware_ml.loggers.experiment_logger import ExperimentLogger
from autoware_ml.loggers.run import (
    AUTOWARE_ML_RUN_ID_ENV,
    RunContext,
    RunSpec,
    generate_run_name,
    read_run_reopened_env,
    resolve_experiment_name,
)

logger = logging.getLogger(__name__)


def build_experiment_logger(cfg: DictConfig) -> ExperimentLogger | None:
    """Build the experiment logger of a config.

    Args:
        cfg: Composed task config.

    Returns:
        The experiment logger the ``logger`` node instantiates, or ``None`` when the config has
        no ``logger`` node, which ``~logger`` removes.
    """
    if cfg.get("logger") is None:
        logger.info("Experiment logging is disabled in the configuration.")
        return None
    return instantiate(cfg.logger)


def build_run_context(
    cfg: DictConfig,
    experiment_logger: ExperimentLogger,
    stage: str,
    config_name: str,
    parent_run_id: str | None = None,
    extra_tags: Mapping[str, str] = MappingProxyType({}),
) -> RunContext:
    """Create the run of a stage, or load the run the CLI created for it.

    The experiment and run names come from the config through the same functions the CLI
    uses, so a run prepared by ``aml train`` and one started by the entrypoint directly land
    in the same experiment under the same name.

    Args:
        cfg: Hydra configuration, carrying ``experiment_group_name``, ``experiment_name`` and
            ``experiment_uid``.
        experiment_logger: Experiment logger of the config.
        stage: Pipeline stage such as ``train``, ``test``, or ``deploy``.
        config_name: User-facing config name.
        parent_run_id: Run this one nests under, if any.
        extra_tags: Additional tags of the run.

    Returns:
        The run, whose Hydra directory is the output directory of the running Hydra job.

    Raises:
        RuntimeError: If the run the CLI created belongs to another Hydra directory.
    """
    work_dir = Path(HydraConfig.get().runtime.output_dir)
    experiment_name = resolve_experiment_name(cfg)
    pre_created_run_id = os.environ.get(AUTOWARE_ML_RUN_ID_ENV)
    if pre_created_run_id is None:
        return experiment_logger.create_run(
            RunSpec(
                experiment_name=experiment_name,
                run_name=generate_run_name(stage, experiment_name, str(cfg.experiment_uid)),
                config_name=config_name,
                stage=stage,
                parent_run_id=parent_run_id,
                extra_tags=extra_tags,
                hydra_dir=work_dir,
            )
        )

    run = experiment_logger.load_run(
        experiment_name, pre_created_run_id, reopened=read_run_reopened_env()
    )
    if run.hydra_dir != work_dir:
        raise RuntimeError(
            f"Hydra work directory '{work_dir}' does not match the directory "
            f"'{run.hydra_dir}' of the pre-created run '{run.run_id}'."
        )
    return run
