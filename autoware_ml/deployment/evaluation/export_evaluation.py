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

"""The evaluation step of a deploy: its config and the scoring of the exported engines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import logging
from pathlib import Path
from typing import Literal, Self

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, PositiveInt
import tensorrt as trt
import torch

from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.evaluator import (
    deployment_to_score,
    evaluate_tensorrt_deployment,
)
from autoware_ml.deployment.evaluation.report import EvaluationResult, write_results_json
from autoware_ml.metrics.base import EvalStage
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.types.dataset import SplitType
from autoware_ml.utils.deploy import should_export_stage

logger = logging.getLogger(__name__)

_SECTION = "deploy.evaluation"


class EvaluationConfig(BaseModel):
    """The ``deploy.evaluation`` section. Unknown keys are refused.

    Attributes:
        enabled: Whether the deploy scores the engines it built.
        split: The split to score on, ``test`` or ``val``.
        num_samples: How many samples to score, the first ones of the split; -1 for all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    split: EvalStage = EvalStage.TEST
    num_samples: PositiveInt | Literal[-1] = -1

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: DictConfig) -> Self:
        """Parse the section; a config without it leaves the evaluation disabled.

        Args:
            deploy_cfg: The ``deploy`` section of the Hydra configuration.

        Returns:
            The parsed section.

        Raises:
            pydantic.ValidationError: On an unknown key or a value out of range.
            ValueError: When the evaluation is enabled and the TensorRT export is not, so there
                would be no engine to run.
        """
        section = deploy_cfg.get("evaluation")
        cfg = cls.model_validate(
            {} if section is None else OmegaConf.to_container(section, resolve=True)
        )
        if cfg.enabled and not should_export_stage(deploy_cfg.get("tensorrt")):
            raise ValueError(
                f"{_SECTION}.enabled=true runs the TensorRT engines, but deploy.tensorrt is "
                f"disabled. Enable deploy.tensorrt or disable {_SECTION}."
            )
        return cfg

    def dataloader_config(self, datamodule: DataModule) -> DataLoaderConfig | None:
        """Give the dataloader settings the data module has for the split.

        Args:
            datamodule: The data module of the deploy.

        Returns:
            The settings, None when the data module configures no dataloader for the split.
        """
        if self.split is EvalStage.VAL:
            return datamodule.validation_dataloader_config
        return datamodule.test_dataloader_config


def check_export_can_be_evaluated(
    cfg: EvaluationConfig, model: ModuleBaseModel, datamodule: DataModule
) -> None:
    """Refuse an evaluation that could not score anything, before the export starts.

    Args:
        cfg: The ``deploy.evaluation`` section.
        model: The model to export.
        datamodule: The data module of the deploy, with its record tables prepared. The
            split is built.

    Raises:
        ValueError: When the model declares no deployment graphs, does not decode its
            deployed outputs, has no metric suite for the split, or the data module has no
            dataloader settings, no dataset source or no record for the split.
    """
    deployment_to_score(model, cfg.split, _SECTION)
    split = cfg.split.value
    if cfg.dataloader_config(datamodule) is None:
        raise ValueError(
            f"{_SECTION} scores the {split} split, but the data module has no dataloader "
            f"settings for it. Configure them, or set {_SECTION}.split."
        )
    if not datamodule.split_datasets(SplitType(split)):
        raise ValueError(
            f"{_SECTION} scores the {split} split, but no dataset source of the data module "
            f"serves it. Configure one, or set {_SECTION}.split."
        )


def evaluate_export(
    cfg: EvaluationConfig,
    model: ModuleBaseModel,
    datamodule: DataModule,
    artifacts_dir: Path,
    plugin_libraries: Sequence[str] = (),
) -> list[EvaluationResult]:
    """Score the deployed function of an export on a split, in PyTorch and on its engines.

    The split is loaded one sample per batch, as the deployed functions and the Autoware
    nodes run, and in order, so both backends score the same samples. The settings and
    every metric of both backends are written to ``evaluation.json`` in the artifacts
    directory.

    Args:
        cfg: The ``deploy.evaluation`` section, accepted by
            :func:`check_export_can_be_evaluated` for this model and data module.
        model: The exported model, in eval mode on a CUDA device.
        datamodule: Data module the split comes from, with its record tables prepared.
        artifacts_dir: Directory of the ``<graph name>.engine`` artifacts.
        plugin_libraries: The TensorRT plugin libraries the engines were built with
            (``deploy.tensorrt.plugin_libraries``).

    Returns:
        The result of the graphs in PyTorch, then the TensorRT result.

    Raises:
        ValueError: When the deployment of the model cannot be scored, no sample was scored or
            two metric keys render to one name.
        FileNotFoundError: When an engine or a plugin library does not exist.
    """
    deployment = deployment_to_score(model, cfg.split, _SECTION)
    runner = TensorRTDeploymentRunner(deployment, artifacts_dir, model.device, plugin_libraries)
    split = SplitType(cfg.split.value)
    datamodule.split_datasets(split)  # builds the split unless the check did
    dataloader = datamodule.build_dataloader(
        split, replace(cfg.dataloader_config(datamodule), batch_size=1, shuffle=False)
    )
    results = evaluate_tensorrt_deployment(model, runner, dataloader, cfg.split, cfg.num_samples)
    settings = {
        "batch_size": 1,
        "device": torch.cuda.get_device_name(model.device),
        "tensorrt_version": trt.__version__,
    }
    path = write_results_json(results, settings, artifacts_dir)
    logger.info("Wrote every metric of both backends to %s.", path)
    return results
