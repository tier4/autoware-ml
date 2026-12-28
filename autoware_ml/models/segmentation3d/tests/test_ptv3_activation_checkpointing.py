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
from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE

REQUIRES_CUDA_KERNELS = unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(),
    "flash attention and the sparse convolution of the positional encoding need CUDA",
)


@dataclass(frozen=True)
class NetworkSettings:
    """Settings of the test encoder and decoder head that vary between the cases.

    Attributes:
        dropout: Attention and projection dropout of every block.
        drop_path: Largest stochastic-depth probability of the encoder and the decoder.
        enable_flash: Whether the blocks use flash attention.
        enable_conv: Whether the blocks carry the sparse-convolution positional encoding.
        device: Device the network and the point cloud run on.
    """

    dropout: float = 0.0
    drop_path: float = 0.0
    enable_flash: bool = False
    enable_conv: bool = False
    device: str = "cpu"


class SegmentationNetwork(torch.nn.Module):
    """PTv3 encoder followed by its segmentation decoder head, both small."""

    def __init__(self, settings: NetworkSettings, checkpointing: bool) -> None:
        """Build the network with fixed initial weights.

        Args:
            settings: Settings of the case.
            checkpointing: Whether the encoder and decoder blocks checkpoint.
        """
        super().__init__()
        torch.manual_seed(0)
        self.encoder = PointTransformerV3Encoder(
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
            attn_drop=settings.dropout,
            proj_drop=settings.dropout,
            drop_path=settings.drop_path,
            pre_norm=True,
            shuffle_orders=False,
            enable_rpe=False,
            enable_flash=settings.enable_flash,
            upcast_attention=False,
            upcast_softmax=False,
            enc_conv=settings.enable_conv,
            activation_checkpointing=checkpointing,
        )
        self.head = PTv3Seg3DDecoderHead(
            num_classes=3,
            ignore_index=-1,
            order=("z", "hilbert"),
            enc_channels=(8, 16),
            dec_depths=(2,),
            dec_channels=(8,),
            dec_num_head=(1,),
            dec_patch_size=(8,),
            mlp_ratio=2.0,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=settings.dropout,
            proj_drop=settings.dropout,
            drop_path=settings.drop_path,
            pre_norm=True,
            enable_rpe=False,
            enable_flash=settings.enable_flash,
            upcast_attention=False,
            upcast_softmax=False,
            mixed_voxel_weight=0.0,
            dec_conv=settings.enable_conv,
            activation_checkpointing=checkpointing,
        )

    def forward(self, point: dict[str, torch.Tensor]) -> Float[torch.Tensor, "num_points 3"]:
        """Encode and decode a point cloud.

        Args:
            point: Encoder input dictionary.

        Returns:
            Segmentation logits of every input point.
        """
        return self.head(self.encoder(point))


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
    def random(cls, device: str = "cpu") -> EncoderInputs:
        """Build a fixed random point cloud of two batch items.

        Args:
            device: Device of the returned tensors.

        Returns:
            The same point cloud on every call.
        """
        generator = torch.Generator().manual_seed(3)
        grid_coord = torch.unique(torch.randint(0, 32, (400, 3), generator=generator), dim=0)
        count = grid_coord.shape[0]
        return cls(
            feat=torch.randn(count, 5, generator=generator).to(device),
            coord=grid_coord.float().to(device) * 0.1,
            grid_coord=grid_coord.to(device),
            offset=torch.tensor([count // 2, count], device=device),
            grid_size=torch.tensor(0.1, device=device),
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
    """Outputs and parameter gradients of one training step of the test network.

    Attributes:
        output: Segmentation logits of the step.
        grads: Gradient of every parameter that received one, in parameter order.
    """

    output: Float[torch.Tensor, "num_points 3"]
    grads: list[torch.Tensor]


def _run(settings: NetworkSettings, checkpointing: bool) -> TrainingStepResult:
    network = SegmentationNetwork(settings, checkpointing).to(settings.device).train()
    inputs = EncoderInputs.random(settings.device)
    inputs.feat.requires_grad_(True)
    # Dropout and drop path draw from the global generators: start both runs from one state.
    torch.manual_seed(1)
    logits = network(inputs.as_point_dict())
    logits.float().square().mean().backward()
    grads = [p.grad.clone() for p in network.parameters() if p.grad is not None]
    return TrainingStepResult(output=logits.detach(), grads=grads)


class TestActivationCheckpointing(unittest.TestCase):
    """Activation checkpointing keeps the outputs and gradients of the blocks."""

    def assert_same_training_step(self, settings: NetworkSettings, tolerance: float) -> None:
        """Compare one training step with and without checkpointing.

        Args:
            settings: Settings of the case.
            tolerance: Absolute and relative tolerance of the comparison.
        """
        plain = _run(settings, checkpointing=False)
        checkpointed = _run(settings, checkpointing=True)
        torch.testing.assert_close(
            checkpointed.output, plain.output, atol=tolerance, rtol=tolerance
        )
        self.assertGreater(len(plain.grads), 0)
        self.assertEqual(len(checkpointed.grads), len(plain.grads))
        for index, (plain_grad, checkpointed_grad) in enumerate(
            zip(plain.grads, checkpointed.grads)
        ):
            with self.subTest(parameter=index):
                torch.testing.assert_close(
                    checkpointed_grad, plain_grad, atol=tolerance, rtol=tolerance
                )

    def test_checkpointed_blocks_reproduce_outputs_and_gradients(self) -> None:
        """Test that checkpointed encoder and decoder blocks give the step of plain ones.

        Input: the same weights and point cloud, with and without checkpointing, attention-only
            blocks on the CPU, without and with dropout and drop path.
        Expected: identical logits and parameter gradients.
        Check: compare the logits and every gradient of one training step.
        """
        for settings in (NetworkSettings(), NetworkSettings(dropout=0.2, drop_path=0.3)):
            with self.subTest(settings=settings):
                self.assert_same_training_step(settings, tolerance=1e-5)

    @REQUIRES_CUDA_KERNELS
    def test_checkpointed_flash_and_convolution_blocks_reproduce_the_step(self) -> None:
        """Test that checkpointed blocks with flash attention and CPE give the plain step.

        Input: the same weights and point cloud, with and without checkpointing, blocks with
            flash attention and the sparse-convolution positional encoding on CUDA, without
            and with dropout and drop path.
        Expected: the logits and parameter gradients of the plain step.
        Check: compare the logits and every gradient of one training step.
        """
        for dropout, drop_path in ((0.0, 0.0), (0.2, 0.3)):
            settings = NetworkSettings(
                dropout=dropout,
                drop_path=drop_path,
                enable_flash=True,
                enable_conv=True,
                device="cuda",
            )
            with self.subTest(settings=settings):
                self.assert_same_training_step(settings, tolerance=1e-3)

    def test_checkpointing_is_inactive_in_eval_mode(self) -> None:
        """Test that a checkpointing encoder runs without gradients in eval mode.

        Input: an encoder built with checkpointing, in eval mode under ``torch.no_grad``.
        Expected: every block has checkpointing enabled and the forward pass gives finite features.
        Check: the blocks' flag and the finiteness of the output features.
        """
        encoder = SegmentationNetwork(NetworkSettings(), checkpointing=True).encoder.eval()
        blocks = [module for module in encoder.modules() if isinstance(module, Block)]
        self.assertGreater(len(blocks), 0)
        self.assertTrue(all(block.activation_checkpointing for block in blocks))
        with torch.no_grad():
            point = encoder(EncoderInputs.random().as_point_dict())
        self.assertTrue(torch.isfinite(point.feat).all())
