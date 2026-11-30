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

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
import logging
from pathlib import Path
from typing import Literal

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator
import tensorrt as trt
from threadpoolctl import threadpool_limits
import torch

from autoware_ml.datamodule.data_module import DataLoaderConfig, DataModule
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.deployment_export import declared_deployment
from autoware_ml.deployment.evaluation.evaluator import evaluate_tensorrt_deployment
from autoware_ml.deployment.evaluation.report import (
    RESULTS_FILE_NAME,
    EvaluationResult,
    write_results_json,
)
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
        num_samples: How many samples to score, -1 for the whole split.
        num_warmup: Runs of the first batch on each backend that are not scored or timed.
        cpu_threads: Cap of the PyTorch, BLAS and OpenMP thread pools during the evaluation,
            0 for no cap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    split: Literal["test", "val"] = "test"
    num_samples: int = Field(default=-1, ge=-1)
    num_warmup: int = Field(default=2, ge=0)
    cpu_threads: int = Field(default=1, ge=0)

    @field_validator("num_samples")
    @classmethod
    def _scores_some_samples(cls, num_samples: int) -> int:
        """Refuse a limit of zero samples, which would score nothing.

        Args:
            num_samples: The parsed limit.

        Returns:
            The limit.

        Raises:
            ValueError: When the limit is 0.
        """
        if num_samples == 0:
            raise ValueError("num_samples=0 scores nothing; give -1 for the whole split.")
        return num_samples

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: DictConfig) -> EvaluationConfig:
        """Parse ``deploy.evaluation``; a config without the section leaves it disabled.

        Args:
            deploy_cfg: The ``deploy`` section of the Hydra configuration.

        Returns:
            The parsed section.

        Raises:
            pydantic.ValidationError: On an unknown key or a value out of range.
            ValueError: When the evaluation is enabled and the TensorRT export is not, so
                there would be no engine to score.
        """
        section = deploy_cfg.get("evaluation")
        cfg = cls.model_validate(
            {} if section is None else OmegaConf.to_container(section, resolve=True)
        )
        if cfg.enabled and not should_export_stage(deploy_cfg.get("tensorrt")):
            raise ValueError(
                f"{_SECTION}.enabled=true scores the TensorRT engines, but deploy.tensorrt is "
                f"disabled. Enable deploy.tensorrt or disable {_SECTION}."
            )
        return cfg

    @property
    def stage(self) -> EvalStage:
        """The stage whose metric suites score the split."""
        return EvalStage(self.split)

    def dataloader_config(self, datamodule: DataModule) -> DataLoaderConfig | None:
        """Give the dataloader settings the data module has for the split.

        Args:
            datamodule: The data module of the deploy.

        Returns:
            The settings, None when the data module configures no dataloader for the split.
        """
        if self.split == "val":
            return datamodule.validation_dataloader_config
        return datamodule.test_dataloader_config


def check_export_can_be_evaluated(
    cfg: EvaluationConfig, model: ModuleBaseModel, datamodule: DataModule
) -> None:
    """Refuse an evaluation that could not score anything, before the export starts.

    Args:
        cfg: The ``deploy.evaluation`` section.
        model: The model to export.
        datamodule: The data module of the deploy.

    Raises:
        ValueError: When the model declares no deployment graphs, does not map its deployed
            outputs to the eval output, has no metric suite for the split, or the data module
            has no dataloader settings or no dataset source for the split.
    """
    declared_deployment(model, _SECTION)
    model_name = type(model).__name__
    if type(model).build_deployed_eval_output is ModuleBaseModel.build_deployed_eval_output:
        raise ValueError(
            f"{_SECTION} scores the deployed outputs of {model_name}, which does not "
            f"implement build_deployed_eval_output(). Implement it, or disable {_SECTION}."
        )
    if not model.clone_metrics(cfg.stage):
        raise ValueError(
            f"{_SECTION} scores the {cfg.split} split, but {model_name} has no metric suite "
            f"that reports at {cfg.split}. Configure one, or disable {_SECTION}."
        )
    if cfg.dataloader_config(datamodule) is None:
        raise ValueError(
            f"{_SECTION} scores the {cfg.split} split, but the data module has no dataloader "
            f"settings for it. Configure them, or set {_SECTION}.split."
        )
    if not datamodule.split_sources(SplitType(cfg.split)):
        raise ValueError(
            f"{_SECTION} scores the {cfg.split} split, but no dataset source of the data module "
            f"serves it. Configure one, or set {_SECTION}.split."
        )


@contextmanager
def limited_cpu_threads(num_threads: int) -> Iterator[None]:
    """Cap the PyTorch intra-op pool and the BLAS and OpenMP pools for the duration.

    An engine that synchronizes on the host (sparse plugins, for example) waits on its host
    thread, and idle BLAS workers that busy-wait on the same cores inflate its latency.

    Args:
        num_threads: The cap of every pool, 0 to leave them as they are.

    Yields:
        Nothing; the pools are restored on exit.
    """
    if num_threads == 0:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        with threadpool_limits(limits=num_threads):
            yield
    finally:
        torch.set_num_threads(previous)


def evaluate_export(
    cfg: EvaluationConfig,
    model: ModuleBaseModel,
    datamodule: DataModule,
    artifacts_dir: Path,
    plugin_libraries: Sequence[str] = (),
) -> list[EvaluationResult]:
    """Score the engines of an export and the model's deployed function on a split.

    The split is loaded one sample per batch, as the deployed functions and the Autoware
    nodes run. The settings, every metric and the latency of both backends are written to
    ``evaluation.json`` in the artifacts directory.

    Args:
        cfg: The ``deploy.evaluation`` section.
        model: The exported model, in eval mode on a CUDA device.
        datamodule: Data module the split comes from.
        artifacts_dir: Directory of the ``<graph name>.engine`` artifacts.
        plugin_libraries: The TensorRT plugin libraries the engines were built with
            (``deploy.tensorrt.plugin_libraries``).

    Returns:
        The PyTorch result, then the TensorRT result.

    Raises:
        ValueError: When the model declares no deployment graphs, no sample was scored or two
            metric keys render to one name.
        FileNotFoundError: When an engine or a plugin library does not exist.
    """
    runner = TensorRTDeploymentRunner(
        declared_deployment(model, _SECTION), artifacts_dir, model.device, plugin_libraries
    )
    datamodule.prepare_data()
    datamodule.setup("validate" if cfg.split == "val" else "test")
    dataloader = datamodule.build_dataloader(
        SplitType(cfg.split), replace(cfg.dataloader_config(datamodule), batch_size=1)
    )
    with limited_cpu_threads(cfg.cpu_threads):
        results = evaluate_tensorrt_deployment(
            model, runner, dataloader, cfg.stage, cfg.num_samples, cfg.num_warmup
        )
    settings = {
        "batch_size": 1,
        "num_warmup": cfg.num_warmup,
        "cpu_threads": cfg.cpu_threads,
        "device": torch.cuda.get_device_name(model.device),
        "tensorrt_version": trt.__version__,
    }
    path = write_results_json(results, settings, artifacts_dir / RESULTS_FILE_NAME)
    logger.info("Wrote every metric and the latency of both backends to %s.", path)
    return results
