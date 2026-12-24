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

"""What the steps of a deploy that run the exported engines have in common."""

from __future__ import annotations

from typing import ClassVar, Self

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict

from autoware_ml.deployment.graphs import DeploymentDeclaration
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.utils.deploy import should_export_stage


class EngineStepConfig(BaseModel):
    """The ``deploy`` section of a step that runs the engines. Unknown keys are refused.

    Attributes:
        section: The key of the section under ``deploy``.
        enabled: Whether the deploy runs the step.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    section: ClassVar[str]
    enabled: bool = False

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: DictConfig) -> Self:
        """Parse the section; a config without it leaves the step disabled.

        Args:
            deploy_cfg: The ``deploy`` section of the Hydra configuration.

        Returns:
            The parsed section.

        Raises:
            pydantic.ValidationError: On an unknown key or a value out of range.
            ValueError: When the step is enabled and the TensorRT export is not, so there
                would be no engine to run.
        """
        section = deploy_cfg.get(cls.section)
        cfg = cls.model_validate(
            {} if section is None else OmegaConf.to_container(section, resolve=True)
        )
        if cfg.enabled and not should_export_stage(deploy_cfg.get("tensorrt")):
            raise ValueError(
                f"deploy.{cls.section}.enabled=true runs the TensorRT engines, but "
                f"deploy.tensorrt is disabled. Enable deploy.tensorrt or disable "
                f"deploy.{cls.section}."
            )
        return cfg


def declared_deployment(model: ModuleBaseModel, section: str) -> DeploymentDeclaration:
    """Give the deployment a model declares.

    Args:
        model: The model whose deployed function is run.
        section: The config section that asks for the run, which the error names.

    Returns:
        The model's graphs and deployed function.

    Raises:
        ValueError: When the model declares no deployment graphs.
    """
    deployment = model.deployment_declaration()
    if deployment is None:
        raise ValueError(
            f"{section} needs the deployment graphs of {type(model).__name__}, which declares "
            f"none. Implement deployment_graphs() and deployment_forward(), or disable {section}."
        )
    return deployment
