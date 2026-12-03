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

"""The verification step of a deploy: its config and the check of the exported engines."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path

import lightning as L
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field

from autoware_ml.deployment.backends.tensorrt_deployment_runner import (
    TensorRTDeploymentRunner,
)
from autoware_ml.deployment.deployment_export import declared_deployment
from autoware_ml.deployment.verification.output_comparison import OutputRule
from autoware_ml.deployment.verification.proposal_pairing import ProposalPairing
from autoware_ml.deployment.verification.tensorrt_verification import (
    verify_tensorrt_deployment,
)
from autoware_ml.models.module_base_model import ModuleBaseModel
from autoware_ml.utils.deploy import get_predict_batches, should_export_stage

logger = logging.getLogger(__name__)


class VerificationConfig(BaseModel):
    """The ``deploy.verification`` section. Unknown keys are refused.

    Attributes:
        enabled: Whether the deploy verifies the engines it built.
        tolerance: Largest absolute difference a float graph output may have between
            TensorRT and PyTorch.
        mismatch_tolerance: Largest share of the elements of an integer or boolean graph
            output that may differ between TensorRT and PyTorch, 0 for an exact match.
        num_batches: How many of the first prediction batches are compared.
        outputs: The rule of each graph output compared otherwise, by graph name and output
            name.
        proposals: How the proposals of a graph are paired before they are compared, by
            graph name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    tolerance: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    mismatch_tolerance: float = Field(default=0.0, ge=0, le=1)
    num_batches: int = Field(default=1, ge=1)
    outputs: dict[str, dict[str, OutputRule]] = Field(default_factory=dict)
    proposals: dict[str, ProposalPairing] = Field(default_factory=dict)

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: DictConfig) -> VerificationConfig:
        """Parse ``deploy.verification``; a config without the section leaves it disabled.

        Args:
            deploy_cfg: The ``deploy`` section of the Hydra configuration.

        Returns:
            The parsed section.

        Raises:
            pydantic.ValidationError: On an unknown key or a value out of range.
            ValueError: When the verification is enabled and the TensorRT stage is not, so
                there would be no engine to verify.
        """
        section = deploy_cfg.get("verification")
        cfg = cls.model_validate(
            {} if section is None else OmegaConf.to_container(section, resolve=True)
        )
        if cfg.enabled and not should_export_stage(deploy_cfg.get("tensorrt")):
            raise ValueError(
                "deploy.verification.enabled=true verifies the TensorRT engines, but "
                "deploy.tensorrt is disabled. Enable deploy.tensorrt or disable "
                "deploy.verification."
            )
        return cfg


def verify_export(
    cfg: VerificationConfig,
    model: ModuleBaseModel,
    datamodule: L.LightningDataModule,
    artifacts_dir: Path,
    plugin_libraries: Sequence[str] = (),
) -> None:
    """Check the engines of an export against the model on the first prediction batches.

    Args:
        cfg: The ``deploy.verification`` section.
        model: The exported model, in eval mode on a CUDA device.
        datamodule: Data module the prediction batches come from.
        artifacts_dir: Directory of the ``<graph name>.engine`` artifacts.
        plugin_libraries: The TensorRT plugin libraries the engines were built with
            (``deploy.tensorrt.plugin_libraries``).

    Raises:
        ValueError: When the model declares no deployment graphs, or as
            :func:`verify_tensorrt_deployment`.
        FileNotFoundError: When an engine or a plugin library does not exist.
        RuntimeError: When a graph output differs beyond its tolerance, or a proposal that
            has to pair does not.
    """
    deployment = declared_deployment(model, "deploy.verification")
    runner = TensorRTDeploymentRunner(deployment, artifacts_dir, model.device, plugin_libraries)
    batches = get_predict_batches(datamodule, model, model.device, cfg.num_batches)
    if not verify_tensorrt_deployment(
        runner, batches, cfg.tolerance, cfg.mismatch_tolerance, cfg.outputs, cfg.proposals
    ):
        raise RuntimeError(
            f"The TensorRT engines in {artifacts_dir} differ from the PyTorch model beyond "
            f"deploy.verification.tolerance={cfg.tolerance}, "
            f"deploy.verification.mismatch_tolerance={cfg.mismatch_tolerance} or the "
            "tolerances of deploy.verification.outputs, or have proposals that "
            "deploy.verification.proposals does not pair; see the failures logged above."
        )
    logger.info("Verified the TensorRT engines on %d prediction batch(es).", len(batches))
