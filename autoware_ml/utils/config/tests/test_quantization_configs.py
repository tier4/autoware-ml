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

"""Tests of the INT8 layers the bundled T4 configs choose."""

from __future__ import annotations

import unittest

import hydra

from autoware_ml.deployment.quantization.config import QuantizationConfig
from autoware_ml.deployment.quantization.quantize_model import select_convolutions
from autoware_ml.utils.config.tests.config_roots import compose_task

CENTERPOINT_INT8_CONFIG = (
    "tasks/detection3d/centerpoint/t4dataset/voxel024_second_secfpn_b16_30e_t4dataset_120m_int8"
)


class TestCenterPointQuantization(unittest.TestCase):
    """The ``deploy.quantization`` section of the T4 CenterPoint base."""

    def test_every_convolution_is_int8_but_the_documented_block(self) -> None:
        """Test that the listed submodules exist and leave out only what the config says.

        Input: the composed config and the model it builds.
        Expected: the convolutions of the backbone, the neck and the head, without those of the
            last neck block.
        Check: the selected names against the block that is left out.
        """
        cfg = compose_task(CENTERPOINT_INT8_CONFIG)
        data_preprocessor = hydra.utils.instantiate(cfg.data_preprocessor)
        model = hydra.utils.instantiate(cfg.model, data_preprocessor=data_preprocessor)

        selected = select_convolutions(
            model, QuantizationConfig.from_deploy_cfg(cfg.deploy).modules
        )

        every = select_convolutions(model, ["pts_backbone", "pts_neck", "bbox_head"])
        left_out = select_convolutions(model, ["pts_neck.blocks.2"])
        self.assertEqual(set(selected), set(every) - set(left_out))


if __name__ == "__main__":
    unittest.main()
