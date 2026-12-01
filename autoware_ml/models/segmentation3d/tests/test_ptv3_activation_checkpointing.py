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

"""Activation checkpointing of the PTv3 blocks must not change the training function."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import torch
from jaxtyping import Float, Int

from autoware_ml.models.segmentation3d.encoders.ptv3 import Block, PointTransformerV3Encoder


def _encoder(checkpointing: bool) -> PointTransformerV3Encoder:
    torch.manual_seed(0)
    return PointTransformerV3Encoder(
        in_channels=5,
        order=("z", "hilbert"),
        stride=(2,),
        enc_depths=(2, 2),
        enc_channels=(8, 16),
        enc_num_head=(1, 2),
        enc_patch_size=(8, 8),
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        shuffle_orders=False,
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        # Attention-only blocks: the checkpoint wraps attention and MLP, and the sparse
        # convolutions have no CPU kernels in every environment.
        enc_conv=False,
        activation_checkpointing=checkpointing,
    )


@dataclass(frozen=True)
class EncoderInputs:
    """Point cloud of two batch items fed to the test encoder.

    Attributes:
        feat: Input features of every point.
        coord: Point coordinates in meters.
        grid_coord: Voxel grid coordinates of every point.
        offset: Cumulative point count at the end of each batch item.
        grid_size: Voxel size in meters.
    """

    feat: Float[torch.Tensor, "num_points 5"]
    coord: Float[torch.Tensor, "num_points 3"]
    grid_coord: Int[torch.Tensor, "num_points 3"]
    offset: Int[torch.Tensor, "2"]
    grid_size: Float[torch.Tensor, ""]

    @classmethod
    def random(cls) -> EncoderInputs:
        """Build a fixed random point cloud of two batch items.

        Returns:
            The same point cloud on every call.
        """
        generator = torch.Generator().manual_seed(3)
        grid_coord = torch.unique(torch.randint(0, 32, (400, 3), generator=generator), dim=0)
        count = grid_coord.shape[0]
        return cls(
            feat=torch.randn(count, 5, generator=generator),
            coord=grid_coord.float() * 0.1,
            grid_coord=grid_coord,
            offset=torch.tensor([count // 2, count]),
            grid_size=torch.tensor(0.1),
        )

    def as_point_dict(self) -> dict[str, torch.Tensor]:
        """Return the inputs in the dictionary form the encoder takes.

        Returns:
            Encoder input dictionary keyed by field name.
        """
        return {
            "feat": self.feat,
            "coord": self.coord,
            "grid_coord": self.grid_coord,
            "offset": self.offset,
            "grid_size": self.grid_size,
        }


@dataclass(frozen=True)
class TrainingStepResult:
    """Outputs and parameter gradients of one training step of the test encoder.

    Attributes:
        output: Encoder output features, read before the backward pass.
        grads: Gradient of every parameter that received one, in parameter order.
    """

    output: Float[torch.Tensor, "num_points channels"]
    grads: list[torch.Tensor]


def _run(checkpointing: bool) -> TrainingStepResult:
    encoder = _encoder(checkpointing).train()
    inputs = EncoderInputs.random()
    inputs.feat.requires_grad_(True)
    point = encoder(inputs.as_point_dict())
    # The recomputation in the backward pass rewrites the point's features, so read them first.
    output = point.feat.detach().clone()
    loss = point.feat.float().square().mean()
    loss.backward()
    grads = [p.grad.clone() for p in encoder.parameters() if p.grad is not None]
    return TrainingStepResult(output=output, grads=grads)


class TestActivationCheckpointing(unittest.TestCase):
    """Activation checkpointing keeps the outputs and gradients of the blocks."""

    def test_checkpointed_blocks_reproduce_outputs_and_gradients(self) -> None:
        """Test that checkpointed blocks give the outputs and gradients of plain ones.

        Input: the same encoder weights and point cloud, with and without checkpointing.
        Expected: identical output features and parameter gradients.
        Check: compare the outputs and every gradient of one training step.
        """
        plain = _run(False)
        checkpointed = _run(True)
        torch.testing.assert_close(checkpointed.output, plain.output)
        self.assertGreater(len(plain.grads), 0)
        self.assertEqual(len(checkpointed.grads), len(plain.grads))
        for index, (plain_grad, checkpointed_grad) in enumerate(
            zip(plain.grads, checkpointed.grads)
        ):
            with self.subTest(parameter=index):
                torch.testing.assert_close(checkpointed_grad, plain_grad)

    def test_checkpointing_is_inactive_in_eval_mode(self) -> None:
        """Test that a checkpointing encoder runs without gradients in eval mode.

        Input: an encoder built with checkpointing, in eval mode under ``torch.no_grad``.
        Expected: every block has checkpointing enabled and the forward pass gives finite features.
        Check: the blocks' flag and the finiteness of the output features.
        """
        encoder = _encoder(True).eval()
        blocks = [module for module in encoder.modules() if isinstance(module, Block)]
        self.assertGreater(len(blocks), 0)
        self.assertTrue(all(block.activation_checkpointing for block in blocks))
        with torch.no_grad():
            point = encoder(EncoderInputs.random().as_point_dict())
        self.assertTrue(torch.isfinite(point.feat).all())
