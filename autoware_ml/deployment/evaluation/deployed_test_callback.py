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

"""A test run that scores the deployed function of a model in place of its ``forward()``.

A deploy scores the engines it has just built. A test run scores engines that already exist, or
the graphs in PyTorch alone, in the test loop of the trainer: the data, the metric names and the
experiment run are those of a test of the checkpoint, and it runs on several GPUs like one.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging

import lightning as L
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, DirectoryPath, model_validator

from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.evaluation.evaluator import deployment_to_score
from autoware_ml.deployment.evaluation.report import EvaluationBackend
from autoware_ml.deployment.graphs import torch_deployment_run
from autoware_ml.metrics.base import EvalStage
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.utils.tensorrt_plugins import resolve_tensorrt_plugin_libraries

logger = logging.getLogger(__name__)

_SECTION = "deployed_test"


class DeployedTestConfig(BaseModel):
    """The ``deployed_test`` section. Unknown keys are refused.

    Attributes:
        backend: What runs the graphs of the deployed function.
        artifacts_dir: Directory of the ``<graph name>.engine`` artifacts, for ``tensorrt`` only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: EvaluationBackend
    artifacts_dir: DirectoryPath | None = None

    @model_validator(mode="after")
    def _engines_go_with_tensorrt(self) -> DeployedTestConfig:
        """Refuse TensorRT without engines, and engines the backend does not run.

        Returns:
            The section.

        Raises:
            ValueError: When ``artifacts_dir`` is missing for ``tensorrt`` or given for another
                backend.
        """
        if (self.backend is EvaluationBackend.TENSORRT) != (self.artifacts_dir is not None):
            raise ValueError(
                "artifacts_dir names the engines of backend=tensorrt: give it for tensorrt, and "
                "for no other backend."
            )
        return self


class DeployedTest(L.Callback):
    """Make a test run score the deployed function of the model on one backend.

    The test step of the model runs the deployed function while the test runs, and ``forward()``
    again afterwards. No other stage is changed.
    """

    def __init__(self, cfg: DeployedTestConfig, plugin_libraries: Sequence[str] = ()) -> None:
        """Hold what the test run scores.

        Args:
            cfg: The ``deployed_test`` section.
            plugin_libraries: The TensorRT plugin libraries the engines were built with.
        """
        self._cfg = cfg
        self._plugin_libraries = plugin_libraries

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> DeployedTest | None:
        """Build the callback of a test run from its configuration.

        Args:
            cfg: The Hydra configuration.

        Returns:
            The callback, None without a ``deployed_test`` section.

        Raises:
            pydantic.ValidationError: On an unknown key or backend, an artifacts directory that
                does not exist, or one the backend does not go with.
            FileNotFoundError: When a plugin library of the engines does not exist.
        """
        section = cfg.get(_SECTION)
        if section is None:
            return None
        deployed_test_cfg = DeployedTestConfig.model_validate(
            OmegaConf.to_container(section, resolve=True)
        )
        if deployed_test_cfg.backend is not EvaluationBackend.TENSORRT:
            return cls(deployed_test_cfg)
        return cls(deployed_test_cfg, resolve_tensorrt_plugin_libraries(cfg.deploy.tensorrt))

    def on_test_start(self, trainer: L.Trainer, pl_module: ModuleBaseModel) -> None:
        """Start the deployed function on the device of the model, at the start of a sequence.

        Args:
            trainer: The trainer of the test run.
            pl_module: The model, which the trainer has moved to its device.

        Raises:
            ValueError: When the trainer runs in mixed precision, which would change the code
                around the graphs, a batch holds more than one sample, or the deployment of the
                model cannot be scored.
            FileNotFoundError: When an engine does not exist.
        """
        if trainer.precision != "32-true":
            raise ValueError(
                f"{_SECTION} scores the deployed function without the mixed precision of the "
                f"trainer, got trainer.precision={trainer.precision}. Set "
                "trainer.precision=32-true."
            )
        datamodule = trainer.datamodule
        if (
            not isinstance(datamodule, DataModule)
            or datamodule.test_dataloader_config.batch_size != 1
        ):
            raise ValueError(
                f"{_SECTION} scores one sample per batch, as the Autoware nodes run. Set "
                "datamodule.test_dataloader.batch_size=1."
            )
        # Declared here and not earlier: a graph may hold tensors made on the model's device.
        deployment = deployment_to_score(pl_module, EvalStage.TEST, _SECTION)
        if self._cfg.backend is EvaluationBackend.DEPLOYED_TORCH:
            pl_module.run_deployed = torch_deployment_run(deployment, pl_module.device)
        else:
            pl_module.run_deployed = TensorRTDeploymentRunner(
                deployment, self._cfg.artifacts_dir, pl_module.device, self._plugin_libraries
            ).run
        deployment.reset()
        logger.info(
            "The test run scores the deployed function of %s on backend '%s'.",
            type(pl_module).__name__,
            self._cfg.backend.value,
        )

    def on_test_end(self, trainer: L.Trainer, pl_module: ModuleBaseModel) -> None:
        """Let the test step run ``forward()`` again.

        Args:
            trainer: The trainer, unused.
            pl_module: The model.
        """
        pl_module.run_deployed = None

    def on_exception(
        self, trainer: L.Trainer, pl_module: ModuleBaseModel, exception: BaseException
    ) -> None:
        """Let the test step run ``forward()`` again after a run that raised.

        Args:
            trainer: The trainer, unused.
            pl_module: The model.
            exception: What was raised, unused.
        """
        pl_module.run_deployed = None
