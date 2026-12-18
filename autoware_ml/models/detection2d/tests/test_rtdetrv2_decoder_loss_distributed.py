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

"""Multi-rank tests of the RT-DETRv2 decoder loss normalization.

They spawn gloo process groups on CPU so the collectives of ``reduce_mean_count`` run, and check
that sharding a batch over the ranks gives the DDP-averaged gradients of the whole batch on one
process. ``reduce_mean_count`` itself is tested in ``utils/tests``.
"""

from __future__ import annotations

from collections.abc import Sequence
import unittest

from jaxtyping import Float32, Int32
import torch
from torch.nn.parallel import DistributedDataParallel

from autoware_ml.models.detection2d.heads.rtdetrv2_decoder import RTDETRv2Decoder
from autoware_ml.utils.tests.distributed_fixtures import (
    GLOO_AVAILABLE,
    spawn_gloo_workers,
)

_NUM_CLASSES = 4
_HIDDEN_DIM = 32
_STRIDES = (8, 16, 32)


def _image(
    num_boxes: int, seed: int
) -> tuple[
    list[Float32[torch.Tensor, "1 channels height width"]],
    Int32[torch.Tensor, " num_boxes"],
    Float32[torch.Tensor, "num_boxes 4"],
]:
    """Build the encoder outputs of one 64 x 96 image with its labels and boxes.

    Args:
        num_boxes: Number of boxes in the image.
        seed: Seed of the features, the labels and the boxes.

    Returns:
        One feature map per level of ``_STRIDES``, the labels and the normalized
        ``(cx, cy, w, h)`` boxes.
    """
    generator = torch.Generator().manual_seed(seed)
    feats = [
        torch.randn(1, _HIDDEN_DIM, 64 // stride, 96 // stride, generator=generator)
        for stride in _STRIDES
    ]
    labels = torch.randint(0, _NUM_CLASSES, (num_boxes,), generator=generator, dtype=torch.int32)
    boxes = torch.rand(num_boxes, 4, generator=generator) * torch.tensor(
        [0.5, 0.5, 0.2, 0.2]
    ) + torch.tensor([0.25, 0.25, 0.05, 0.05])
    return feats, labels, boxes


def _decoder_loss(
    forward: torch.nn.Module,
    decoder: RTDETRv2Decoder,
    box_counts: tuple[int, ...],
    ranks: Sequence[int],
) -> Float32[torch.Tensor, ""]:
    """Sum the losses of the decoder on two images per given rank, the second without boxes.

    Every rank gets two images because PyTorch 2.9 on CPU gets the backward of an eval batch
    norm wrong for a batch of one (the gradients of its input, weight and bias) when the
    output gradient comes in the strides of the flattened and permuted tokens.

    Args:
        forward: The module that runs the forward pass: the decoder itself, or the decoder
            wrapped in ``DistributedDataParallel`` so that its hooks average the gradients.
        decoder: The decoder whose ``loss`` scores the outputs.
        box_counts: Number of boxes in the first image of every rank.
        ranks: Ranks whose images make the batch.

    Returns:
        The sum of the losses of the batch.
    """
    images = []
    counts = []
    for rank in ranks:
        images += [_image(box_counts[rank], seed=90 + rank), _image(0, seed=190 + rank)]
        counts += [box_counts[rank], 0]
    feats = [torch.cat([image[0][level] for image in images]) for level in range(len(_STRIDES))]
    width = max(counts) + 1
    labels = torch.full((len(images), width), -1, dtype=torch.int32)
    boxes = torch.zeros(len(images), width, 4)
    for sample, (_, image_labels, image_boxes) in enumerate(images):
        labels[sample, : image_labels.shape[0]] = image_labels
        boxes[sample, : image_boxes.shape[0]] = image_boxes
    losses = decoder.loss(forward(feats), labels, boxes, torch.tensor(counts, dtype=torch.int32))
    return sum(losses.values())


def _build_decoder() -> RTDETRv2Decoder:
    """Build a seeded 2-layer decoder whose loss does not depend on how the batch is split.

    Without denoising queries, whose group count follows the largest box count of the batch,
    and with the input batch norms in eval mode, every image is scored on its own.

    Returns:
        The decoder in training, with the same parameters on every call.
    """
    torch.manual_seed(0)
    decoder = RTDETRv2Decoder(
        num_classes=_NUM_CLASSES,
        hidden_dim=_HIDDEN_DIM,
        num_queries=8,
        feat_channels=(_HIDDEN_DIM,) * len(_STRIDES),
        feat_strides=_STRIDES,
        num_heads=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
    ).train()
    decoder.input_proj.eval()
    return decoder


def _whole_batch_gradients(box_counts: tuple[int, ...]) -> list[Float32[torch.Tensor, "*shape"]]:
    """Compute the gradients of the decoder over the whole batch on one process.

    Args:
        box_counts: Number of boxes in the first image of every rank.

    Returns:
        The gradient of every parameter of the decoder, without a process group.
    """
    decoder = _build_decoder()
    _decoder_loss(decoder, decoder, box_counts, range(len(box_counts))).backward()
    return [parameter.grad for parameter in decoder.parameters()]


def _gradient_worker(
    rank: int,
    world_size: int,
    box_counts: tuple[int, ...],
    whole_gradients: list[Float32[torch.Tensor, "*shape"]],
) -> None:
    """Compare the DDP-averaged gradients of one rank with those of the whole batch.

    Args:
        rank: Rank of this process.
        world_size: Number of ranks.
        box_counts: Number of boxes in the first image of every rank.
        whole_gradients: Gradients of the whole batch on one process.
    """
    decoder = _build_decoder()
    # The wrapper must outlive the backward pass, which its hooks average over the ranks.
    ddp_decoder = DistributedDataParallel(decoder)
    _decoder_loss(ddp_decoder, decoder, box_counts, [rank]).backward()

    # A batch of two sums in another order than a batch of four, so the two sides differ by
    # float32 rounding, whose size depends on the CPU. A wrong normalization is off by a
    # factor of the counts.
    for sharded, whole in zip(decoder.parameters(), whole_gradients):
        torch.testing.assert_close(sharded.grad, whole, rtol=1e-4, atol=1e-6)


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestRTDETRv2DecoderLossDistributed(unittest.TestCase):
    """Multi-rank tests of the RT-DETRv2 decoder loss normalization."""

    def test_ddp_gradients_match_the_whole_batch_on_one_process(self) -> None:
        """Test that the losses are normalized by the box count of the whole step.

        Input: two images per rank, the first with 3 and 1 boxes, 1 and 0, and 0 and 0 on the
        two ranks and the second without boxes, scored by the decoder under DDP on two ranks
        and over the whole batch on one process.
        Expected: the DDP-averaged gradients equal those of the whole batch. Dividing by the
        rank's own count, by the count summed over the ranks, or flooring the averaged
        count, as the official criterion does, would change the gradients of some step.
        Check: every parameter gradient of every rank against the whole-batch gradient, within
        float32 rounding.
        """
        for box_counts in [(3, 1), (1, 0), (0, 0)]:
            with self.subTest(box_counts=box_counts):
                spawn_gloo_workers(
                    _gradient_worker,
                    box_counts,
                    _whole_batch_gradients(box_counts),
                    world_size=len(box_counts),
                )


if __name__ == "__main__":
    unittest.main()
