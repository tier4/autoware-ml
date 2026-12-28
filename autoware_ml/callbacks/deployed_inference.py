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

"""Test the deployed function of a model, on its engines or in PyTorch, in place of ``forward()``."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
import logging

import lightning as L

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.graphs import run_deployment_in_torch
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.types.deployment import DeploymentBackend
from autoware_ml.utils.tensorrt_plugins import resolve_tensorrt_plugin_libraries

logger = logging.getLogger(__name__)


class DeployedInference(L.Callback):
    """Make the test step of a model run its deployed function.

    ``autoware-ml test --deployed`` adds this callback to a test, which keeps its data, its
    metrics and their names. The command also sets one sample per batch and turns the mixed
    precision of the trainer off, as the Autoware nodes run.
    """

    def __init__(
        self,
        backend: DeploymentBackend | str,
        artifacts_dir: str | None = None,
        plugin_libraries: Sequence[str] | None = None,
    ) -> None:
        """Hold what runs the graphs of the deployed function.

        Args:
            backend: The backend, a ``DeploymentBackend`` or its string value.
            artifacts_dir: Directory of the ``<graph name>.engine`` files, for ``tensorrt`` only.
            plugin_libraries: The TensorRT plugin libraries the engines were built with, if any.

        Raises:
            ValueError: When ``tensorrt`` comes without a directory, or ``plugin_libraries`` is not
                a list of paths.
            FileNotFoundError: When a plugin library does not exist.
        """
        super().__init__()
        self._backend = DeploymentBackend(backend)
        self._artifacts_dir = artifacts_dir
        self._plugin_libraries = resolve_tensorrt_plugin_libraries(plugin_libraries)
        if self._backend is DeploymentBackend.TENSORRT and artifacts_dir is None:
            raise ValueError("The 'tensorrt' backend needs artifacts_dir, where the engines are.")

    def on_test_start(self, trainer: L.Trainer, pl_module: ModuleBaseModel) -> None:
        """Give the model its deployed function and reset the state it keeps between frames.

        Args:
            trainer: The trainer, unused.
            pl_module: The model, which the trainer has moved to its device.

        Raises:
            ValueError: When the model declares no deployment graphs or cannot decode their
                outputs.
            FileNotFoundError: When an engine does not exist.
        """
        # Declared here and not earlier: a graph may hold copies made on the model's device.
        deployment = pl_module.deployment_declaration()
        if deployment is None:
            raise ValueError(
                f"{type(pl_module).__name__} declares no deployment graphs, so there is no "
                "deployed function to test."
            )
        if type(pl_module).decode_deployed_outputs is ModuleBaseModel.decode_deployed_outputs:
            raise ValueError(
                f"{type(pl_module).__name__} does not implement decode_deployed_outputs(), so the "
                "outputs of its deployed function cannot be scored."
            )
        if self._backend is DeploymentBackend.TENSORRT:
            pl_module.run_deployed = TensorRTDeploymentRunner(
                deployment, self._artifacts_dir, pl_module.device, self._plugin_libraries
            ).run
        else:
            for graph in deployment.graphs:
                graph.module.eval()
            pl_module.run_deployed = partial(
                run_deployment_in_torch, deployment, device=pl_module.device
            )
        deployment.reset()
        logger.info("The test runs the deployed function on backend '%s'.", self._backend)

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
        """Let the test step run ``forward()`` again after a test that failed.

        Args:
            trainer: The trainer, unused.
            pl_module: The model.
            exception: What ended the test, unused.
        """
        pl_module.run_deployed = None
