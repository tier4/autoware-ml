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

"""Tests for the segmentation head with an auxiliary supertype classifier."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.models.segmentation3d.heads.coarse_auxiliary_ptv3 import (
    PTv3CoarseAuxiliarySeg3DDecoderHead,
)

CLASSES = ("car.common", "car.emergency", "pedestrian", "road")


def _head(**overrides: object) -> PTv3CoarseAuxiliarySeg3DDecoderHead:
    arguments = dict(
        num_classes=4,
        ignore_index=-1,
        order=("z",),
        enc_channels=(8, 16),
        dec_depths=(1,),
        dec_channels=(8,),
        dec_num_head=(1,),
        dec_patch_size=(4,),
        mlp_ratio=2.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=False,
        upcast_attention=False,
        upcast_softmax=False,
        mixed_voxel_weight=0.0,
        class_names=CLASSES,
        class_sets={"car_set": ["car.common", "car.emergency"], "any": list(CLASSES)},
        parent_groups={"car": ["car.common", "car.emergency"]},
    )
    arguments.update(overrides)
    return PTv3CoarseAuxiliarySeg3DDecoderHead(**arguments)


class TestCoarseAuxiliaryHead(unittest.TestCase):
    def test_targets_map_to_supertypes_and_spanning_sets_are_ignored(self) -> None:
        """
        Input: a car group of two classes, two singleton classes and two label sets, one
            inside the car group and one spanning every class.
        Expected: classes and the inside set map to their supertype, the spanning set to ignore.
        """
        head = _head()
        self.assertEqual(head.parent_of_class.tolist(), [0, 0, 1, 2])
        self.assertEqual(head.parent_of_target.tolist(), [0, 0, 1, 2, 0, -1])

    def test_the_loss_adds_the_weighted_supertype_term_of_the_training_pass(self) -> None:
        """
        Input: kept supertype logits of a training pass and class logits of six rows.
        Expected: loss = flat loss + weight x supertype cross entropy over the rows with a
            supertype target; without a training pass the term is zero.
        """
        head = _head(coarse_loss_weight=0.5)
        head.train()
        segment = torch.tensor([0, 1, 2, 3, 4, 5])
        weights = torch.ones(6)
        logits = torch.randn(6, 4)
        coarse = torch.randn(6, 3, requires_grad=True)
        head._coarse_logits = coarse
        losses = head.loss(logits, segment, weights)
        target = torch.tensor([0, 0, 1, 2, 0])
        expected = 0.5 * torch.nn.functional.cross_entropy(coarse[:5].detach(), target)
        torch.testing.assert_close(losses["loss_coarse"].detach(), expected)
        torch.testing.assert_close(
            losses["loss"].detach(),
            (losses["loss_ce"] + losses["loss_lovasz"] + losses["loss_coarse"]).detach(),
        )
        losses["loss"].backward()
        self.assertIsNotNone(coarse.grad)

        self.assertEqual(float(head.loss(logits, segment, weights)["loss_coarse"]), 0.0)

    def test_a_class_in_two_groups_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "two supertypes"):
            _head(parent_groups={"a": ["road"], "b": ["road"]})


if __name__ == "__main__":
    unittest.main()
