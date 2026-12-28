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

"""The ``deploy.quantization`` section: which layers are exported in INT8."""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, PositiveInt


class QuantizationConfig(BaseModel):
    """The ``deploy.quantization`` section. Unknown keys are refused.

    Attributes:
        modules: Dotted names of the submodules whose 2D convolutions are quantized. A name
            stands for every layer below it. Empty exports the model as it was trained.
        calibration_samples: How many samples the activation ranges and the corrections of the
            biases are computed from, the first ones of the validation split. They come scene by
            scene, so 400 are 10 to 20 scenes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    modules: tuple[str, ...] = ()
    calibration_samples: PositiveInt = 400

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: DictConfig) -> QuantizationConfig:
        """Parse ``deploy.quantization``; a config without the section quantizes nothing.

        Args:
            deploy_cfg: The ``deploy`` section of the Hydra configuration.

        Returns:
            The parsed section.

        Raises:
            pydantic.ValidationError: On an unknown key or a value out of range.
        """
        section = deploy_cfg.get("quantization")
        return cls.model_validate(
            {} if section is None else OmegaConf.to_container(section, resolve=True)
        )
