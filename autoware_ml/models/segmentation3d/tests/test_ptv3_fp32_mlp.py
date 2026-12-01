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

"""Unit tests for the opt-in fp32 feed-forward network of the PTv3 blocks."""

from __future__ import annotations

import unittest
from typing import Any

import hydra
import torch
from torch import nn

from autoware_ml.models.segmentation3d.encoders.ptv3 import (
    Block,
    LitePTEncoder,
    PointTransformerV3Encoder,
)
from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead
from autoware_ml.utils.config.tests.config_roots import compose_task

PTV3_EXPERIMENT = "tasks/segmentation3d/ptv3/nuscenes/voxel005_b16_50e_nuscenes_51m"
LITEPT_EXPERIMENT = "tasks/segmentation3d/litept/t4dataset/voxel012_b16_50e_t4dataset_122m"


def build_block(fp32_mlp: bool) -> Block:
    """
    Build an attention-only block with fixed weights.

    Args:
      fp32_mlp: Whether the block computes its feed-forward network in fp32 under autocast.

    Returns:
      Block: The block, in eval mode.
    """
    torch.manual_seed(0)
    return Block(
        channels=16,
        num_heads=2,
        patch_size=8,
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        order_index=0,
        cpe_indice_key="stage0",
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        enable_conv=False,
        fp32_mlp=fp32_mlp,
    ).eval()


def encoder_arguments() -> dict[str, Any]:
    """
    Arguments of a one-stage attention-only PTv3 encoder, without fp32_mlp.

    Returns:
      dict[str, Any]: Keyword arguments of PointTransformerV3Encoder.
    """
    return {
        "in_channels": 5,
        "order": ("z",),
        "stride": (),
        "enc_depths": (2,),
        "enc_channels": (16,),
        "enc_num_head": (2,),
        "enc_patch_size": (8,),
        "mlp_ratio": 2.0,
        "qkv_bias": True,
        "qk_scale": None,
        "attn_drop": 0.0,
        "proj_drop": 0.0,
        "drop_path": 0.0,
        "pre_norm": True,
        "shuffle_orders": False,
        "enable_rpe": False,
        "enable_flash": False,
        "upcast_attention": False,
        "upcast_softmax": False,
        "enc_conv": False,
    }


def encoder_inputs(device: str) -> dict[str, torch.Tensor]:
    """
    Build the input dictionary of a single cloud with unique voxels.

    Args:
      device: Device of the tensors.

    Returns:
      dict[str, torch.Tensor]: Features, coordinates, offsets and grid size of the cloud.
    """
    generator = torch.Generator().manual_seed(3)
    grid_coord = torch.unique(torch.randint(0, 16, (64, 3), generator=generator), dim=0)
    count = grid_coord.shape[0]
    inputs = {
        "feat": torch.randn(count, 5, generator=generator),
        "coord": grid_coord.float() * 0.1,
        "grid_coord": grid_coord,
        "offset": torch.tensor([count]),
        "grid_size": torch.tensor(0.1),
    }
    return {key: value.to(device) for key, value in inputs.items()}


def blocks_of(module: nn.Module) -> list[Block]:
    """
    Collect the PTv3 blocks of a module.

    Args:
      module: Encoder or decoder head.

    Returns:
      list[Block]: Every block inside ``module``.
    """
    return [child for child in module.modules() if isinstance(child, Block)]


class TestFp32MlpBranch(unittest.TestCase):
    """Unit tests for the selection and the numerics of the fp32 feed-forward branch."""

    def test_fp32_branch_is_taken_only_under_autocast_when_enabled(self) -> None:
        """
        Test that the fp32 branch is selected only with fp32_mlp under autocast.

        Input: blocks with fp32_mlp on and off, and CPU features with and without CPU autocast.
        Expected: only the enabled block under autocast computes the network in fp32.
        Check: mlp_runs_in_fp32 for the four combinations.
        """
        feat = torch.randn(4, 16)
        for fp32_mlp in (False, True):
            block = build_block(fp32_mlp)
            with self.subTest(fp32_mlp=fp32_mlp, autocast=False):
                self.assertFalse(block.mlp_runs_in_fp32(feat))
            with self.subTest(fp32_mlp=fp32_mlp, autocast=True):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    self.assertEqual(block.mlp_runs_in_fp32(feat), fp32_mlp)

    def test_feed_forward_computes_in_fp32_under_cpu_autocast(self) -> None:
        """
        Test that the enabled block computes its feed-forward network in fp32 under autocast.

        Input: bf16 features fed to the feed-forward network of blocks with fp32_mlp on and
        off, under CPU bf16 autocast.
        Expected: the default block keeps the autocast dtype; the enabled one disables
        autocast and computes the fp32 network on the fp32 features.
        Check: output dtypes, and the enabled output against the fp32 network outside autocast.
        """
        feat = torch.randn(32, 16).bfloat16()
        default_block = build_block(fp32_mlp=False)
        fp32_block = build_block(fp32_mlp=True)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            default_out = default_block.feed_forward(feat)
            fp32_out = fp32_block.feed_forward(feat)
        with torch.no_grad():
            expected = fp32_block.mlp(feat.float())
        self.assertEqual(default_out.dtype, torch.bfloat16)
        self.assertEqual(fp32_out.dtype, torch.float32)
        torch.testing.assert_close(fp32_out, expected)

    def test_default_off_and_no_autocast_keep_the_numerics(self) -> None:
        """
        Test that the option is off by default and changes nothing outside autocast.

        Input: an encoder built without fp32_mlp and one built with it, the same weights and
        the same fp32 inputs, run without autocast.
        Expected: the default is off, and outside autocast the option is a no-op.
        Check: the blocks of the default encoder have fp32_mlp unset, and both outputs are
        equal.
        """
        torch.manual_seed(0)
        default_encoder = PointTransformerV3Encoder(**encoder_arguments()).eval()
        fp32_encoder = PointTransformerV3Encoder(**encoder_arguments(), fp32_mlp=True).eval()
        fp32_encoder.load_state_dict(default_encoder.state_dict())
        self.assertTrue(blocks_of(default_encoder))
        self.assertFalse(any(block.fp32_mlp for block in blocks_of(default_encoder)))
        with torch.no_grad():
            default_out = default_encoder(encoder_inputs("cpu")).feat
            fp32_out = fp32_encoder(encoder_inputs("cpu")).feat
        torch.testing.assert_close(fp32_out, default_out, rtol=0.0, atol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA autocast")
    def test_feed_forward_runs_in_fp32_under_cuda_autocast(self) -> None:
        """
        Test that every feed-forward network of an enabled encoder computes in fp32 under
        CUDA autocast.

        Input: an encoder with fp32_mlp, run under CUDA bf16 autocast.
        Expected: each block disables autocast around its feed-forward network.
        Check: the dtype of every feed-forward output, recorded by forward hooks, is fp32 and
        the encoder output is finite.
        """
        encoder = PointTransformerV3Encoder(**encoder_arguments(), fp32_mlp=True).eval().cuda()
        mlp_dtypes: list[torch.dtype] = []
        for block in blocks_of(encoder):
            block.mlp.register_forward_hook(
                lambda _module, _inputs, output: mlp_dtypes.append(output.dtype)
            )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            point = encoder(encoder_inputs("cuda"))
        self.assertEqual(mlp_dtypes, [torch.float32] * len(blocks_of(encoder)))
        self.assertTrue(torch.isfinite(point.feat).all())


class TestFp32MlpConfig(unittest.TestCase):
    """Unit tests for the fp32_mlp key of the PTv3 and LitePT configs."""

    def test_configs_instantiate_with_fp32_mlp_from_the_command_line(self) -> None:
        """
        Test that a command-line fp32_mlp override reaches every encoder and decoder block.

        Input: the PTv3 and LitePT segmentation experiments composed with the override
        ``model.encoder.fp32_mlp=true``.
        Expected: Hydra passes the value as a bool, the decoder head follows the encoder key,
        and both instantiate.
        Check: the instantiated classes, and fp32_mlp set on every block of both modules.
        """
        experiments = {PTV3_EXPERIMENT: PointTransformerV3Encoder, LITEPT_EXPERIMENT: LitePTEncoder}
        for experiment, encoder_class in experiments.items():
            with self.subTest(experiment=experiment):
                cfg = compose_task(
                    experiment,
                    overrides=["model.encoder.fp32_mlp=true", "model.encoder.enable_flash=false"],
                )
                self.assertIs(cfg.model.seg3d_head.fp32_mlp, True)
                encoder = hydra.utils.instantiate(cfg.model.encoder)
                head = hydra.utils.instantiate(cfg.model.seg3d_head)
                self.assertIs(type(encoder), encoder_class)
                self.assertIsInstance(head, PTv3Seg3DDecoderHead)
                for module in (encoder, head):
                    blocks = blocks_of(module)
                    self.assertTrue(blocks)
                    self.assertTrue(all(block.fp32_mlp for block in blocks))


if __name__ == "__main__":
    unittest.main()
