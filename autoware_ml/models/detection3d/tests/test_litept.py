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

"""Tests for the LitePT encoder: rotary embedding, stage gating, export contract."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import onnx
import pytest
import torch

from autoware_ml.models.segmentation3d.encoders.ptv3 import (
    Block,
    LitePTEncoder,
    Point3DRoPE,
    rope_span,
)
from autoware_ml.models.segmentation3d.heads.ptv3 import PTv3Seg3DDecoderHead
from autoware_ml.models.segmentation3d.ptv3_base import (
    PTv3EncoderExportModule,
    PTv3Seg3DHeadExportModule,
)
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.utils.deploy import export_to_onnx
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    build_litept_encoder,
    build_litept_seg3d_model,
    build_inputs,
    build_ptv3_encoder,
    build_seg3d_model,
)

REQUIRES_SPARSE_CUDA = pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="LitePT sparse-convolution tests require CUDA spconv",
)


def _reference_rope(
    tensor: torch.Tensor, grid_coord: torch.Tensor, chunk: int, base: float
) -> torch.Tensor:
    """Rotate the leading ``3 * chunk`` dims with an explicit split/rotate/concat."""
    outputs = []
    for axis in range(3):
        start = axis * chunk
        inv_freq = 1.0 / (base ** (torch.arange(0, chunk, 2).float() / chunk))
        angle = grid_coord[:, axis : axis + 1].float() * inv_freq.unsqueeze(0)
        angle = torch.cat((angle, angle), dim=-1).unsqueeze(1)
        part = tensor[..., start : start + chunk]
        half = chunk // 2
        rotated_half = torch.cat((-part[..., half:], part[..., :half]), dim=-1)
        outputs.append(part * angle.cos() + rotated_half * angle.sin())
    if 3 * chunk < tensor.shape[-1]:
        outputs.append(tensor[..., 3 * chunk :])
    return torch.cat(outputs, dim=-1)


@pytest.mark.parametrize(
    ("head_dim", "expected"),
    [(6, 6), (12, 12), (16, 12), (18, 18), (24, 24), (32, 30), (64, 60), (96, 96)],
)
def test_rope_span_is_the_largest_multiple_of_six(head_dim: int, expected: int) -> None:
    """Divisibility by three is not enough: an odd chunk width mispairs the halves."""
    assert rope_span(head_dim) == expected


def test_point3d_rope_rejects_head_dim_that_cannot_be_rotated() -> None:
    with pytest.raises(ValueError, match="at least 6"):
        Point3DRoPE(head_dim=4, base=100.0)


@pytest.mark.parametrize("head_dim", [12, 18, 32, 64])
def test_point3d_rope_matches_explicit_split_rotate_concat(head_dim: int) -> None:
    """The fused table form is exactly the textbook split/rotate/concat formulation."""
    torch.manual_seed(0)
    rope = Point3DRoPE(head_dim=head_dim, base=100.0)
    query = torch.randn(9, 2, head_dim)
    key = torch.randn(9, 2, head_dim)
    grid_coord = torch.randint(0, 50, (9, 3))

    rotated_query, rotated_key = rope(query, key, grid_coord)

    expected_query = _reference_rope(query, grid_coord, rope.chunk, rope.base)
    expected_key = _reference_rope(key, grid_coord, rope.chunk, rope.base)
    assert torch.allclose(rotated_query, expected_query, atol=1e-6)
    assert torch.allclose(rotated_key, expected_key, atol=1e-6)


@pytest.mark.parametrize("head_dim", [12, 18, 32, 64])
def test_point3d_rope_preserves_norm_and_passes_the_tail_through(head_dim: int) -> None:
    """A correct rotation keeps norms; the unrotated tail must come back untouched."""
    torch.manual_seed(1)
    rope = Point3DRoPE(head_dim=head_dim, base=100.0)
    query = torch.randn(7, 3, head_dim)
    grid_coord = torch.randint(0, 40, (7, 3))

    rotated, _ = rope(query, query, grid_coord)

    span = rope.rotated
    assert torch.allclose(
        rotated[..., :span].norm(dim=-1), query[..., :span].norm(dim=-1), atol=1e-5
    )
    assert torch.equal(rotated[..., span:], query[..., span:])


def test_point3d_rope_dot_product_depends_only_on_relative_position() -> None:
    """The defining RoPE property, checked on a head dimension that rotates fully."""
    torch.manual_seed(2)
    rope = Point3DRoPE(head_dim=24, base=100.0)
    query = torch.randn(1, 1, 24)
    key = torch.randn(1, 1, 24)

    def score(first: list[int], second: list[int]) -> torch.Tensor:
        rotated_query, _ = rope(query, query, torch.tensor([first]))
        _, rotated_key = rope(key, key, torch.tensor([second]))
        return (rotated_query * rotated_key).sum()

    assert torch.allclose(score([7, 3, 5], [2, 1, 4]), score([12, 5, 6], [7, 3, 5]), atol=1e-4)
    assert not torch.allclose(score([7, 3, 5], [2, 1, 4]), score([7, 3, 5], [4, 1, 4]), atol=1e-4)


def _build_rope_seg3d_head() -> PTv3Seg3DDecoderHead:
    """Return a decoder head for the LitePT fixture encoder with a RoPE block per stage."""
    return PTv3Seg3DDecoderHead(
        num_classes=3,
        ignore_index=-1,
        order=("z",),
        enc_channels=(12, 24, 24),
        dec_depths=(1, 1),
        dec_channels=(12, 24),
        dec_num_head=(1, 2),
        dec_patch_size=(2, 2),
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
        dec_conv=False,
        dec_rope_base=100.0,
    )


class TestRoPELookup(unittest.TestCase):
    """RoPE bound to a grid: cosines and sines come from tables in the exported graphs."""

    # Strides (2, 4) pool this shape to [3, 11, 5] and [1, 3, 2]. The largest axes, 11 and 3,
    # differ from floor pooling (10, 2), from axis 0 (3, 1) and from each other stage's value.
    SPARSE_SHAPE = (5, 21, 9)
    STRIDE = (2, 4)

    def test_lookup_equals_the_computed_tables(self) -> None:
        """
        Input: RoPE with head dims 12, 16, 18 and 32, bound to a grid of 50, and coordinates
        that hit 0 and 49 on every axis.
        Expected: the tables have one row per coordinate, and the looked-up cosines and sines
        are bitwise the computed ones.
        """
        grid_coord = torch.tensor([[0, 49, 7], [49, 0, 23], [13, 31, 49], [31, 13, 0]])
        for head_dim in (12, 16, 18, 32):
            with self.subTest(head_dim=head_dim):
                rope = Point3DRoPE(head_dim=head_dim, base=100.0)
                expected_cos, expected_sin = rope.tables(grid_coord)

                rope.bound_to_grid(50)
                cos, sin = rope.tables(grid_coord)

                self.assertEqual(rope.cos_table.shape, (50 * (rope.chunk // 2 + 1),))
                self.assertTrue(torch.equal(cos, expected_cos))
                self.assertTrue(torch.equal(sin, expected_sin))

    def test_tables_stay_float32_on_a_half_precision_module(self) -> None:
        """
        Input: RoPE cast to float16 and to bfloat16 before it is bound to a grid of 4096.
        Expected: the tables are bitwise those of a float32 module.
        """
        reference = Point3DRoPE(head_dim=32, base=100.0)
        reference.bound_to_grid(4096)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                rope = Point3DRoPE(head_dim=32, base=100.0).to(dtype)
                rope.bound_to_grid(4096)

                self.assertTrue(torch.equal(rope.cos_table, reference.cos_table))
                self.assertTrue(torch.equal(rope.sin_table, reference.sin_table))

    def test_encoder_bounds_each_stage_to_its_pooled_grid(self) -> None:
        """
        Input: an encoder with RoPE in stages 1 and 2, bound to ``SPARSE_SHAPE``.
        Expected: each stage's table has one row per cell of the largest axis of that stage's
        pooled grid, 11 and 3.
        """
        encoder = LitePTEncoder(
            in_channels=4,
            order=("z",),
            stride=self.STRIDE,
            enc_depths=(1, 1, 1),
            enc_channels=(12, 24, 24),
            enc_num_head=(1, 2, 2),
            enc_patch_size=(2, 2, 2),
            enable_flash=False,
            enc_conv=(True, False, False),
            enc_attn=(False, True, True),
        )

        encoder.bound_rope_to_sparse_shape(torch.tensor(self.SPARSE_SHAPE))

        for stage, extent in (("enc1", 11), ("enc2", 3)):
            rope = encoder.enc._modules[stage]._modules["block0"].attn.rope
            self.assertEqual(rope.cos_table.shape[0], extent * (rope.chunk // 2 + 1))

    def test_encoder_export_module_bounds_its_copy_only(self) -> None:
        """
        Input: the encoder export module of a LitePT model on an [8, 8, 4] grid.
        Expected: the export copy's stage 2 RoPE has a table for its pooled grid of 2, and the
        live encoder still has none.
        """
        model = build_litept_seg3d_model()

        export_module = PTv3EncoderExportModule(
            model.encoder, model.voxel_encoder, ("z",), torch.tensor([8, 8, 4]), torch.tensor(3)
        )

        export_rope = export_module.encoder.enc._modules["enc2"]._modules["block0"].attn.rope
        live_rope = model.encoder.enc._modules["enc2"]._modules["block0"].attn.rope
        self.assertEqual(export_rope.cos_table.shape[0], 2 * (export_rope.chunk // 2 + 1))
        self.assertIsNone(live_rope.cos_table)

    def test_seg3d_head_export_module_bounds_each_stage_of_its_copy(self) -> None:
        """
        Input: the export module of a seg head with a RoPE block in ``dec0`` and ``dec1``, on
        ``SPARSE_SHAPE``.
        Expected: each stage of the export copy has a table for the largest axis of its own
        grid, 21 at the input level and 11 pooled once, and the live head still has none.
        """
        seg3d_head = _build_rope_seg3d_head()

        export_module = PTv3Seg3DHeadExportModule(
            seg3d_head, ("z",), torch.tensor(self.SPARSE_SHAPE), self.STRIDE
        )

        for stage, extent in (("dec0", 21), ("dec1", 11)):
            export_rope = export_module.seg3d_head.dec._modules[stage]._modules["block0"].attn.rope
            live_rope = seg3d_head.dec._modules[stage]._modules["block0"].attn.rope
            self.assertEqual(export_rope.cos_table.shape[0], extent * (export_rope.chunk // 2 + 1))
            self.assertIsNone(live_rope.cos_table)

    @REQUIRES_SPARSE_CUDA
    def test_exported_graphs_have_no_sin_or_cos(self) -> None:
        """
        Input: a LitePT model with RoPE in the encoder and in the seg head, exported to ONNX
        without constant folding.
        Expected: neither the encoder graph nor the seg head graph has a Sin or Cos node.
        """
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
        )
        model = build_litept_seg3d_model()
        model.seg3d_head = _build_rope_seg3d_head()
        specs = model.cuda().eval().build_export_specs(build_inputs(device=torch.device("cuda")))

        for name in ("ptv3_encoder", "ptv3_seg3d_head"):
            with self.subTest(graph=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"{name}.onnx"
                export_to_onnx(specs[name], onnx_cfg, path)

                op_types = {node.op_type for node in onnx.load(str(path)).graph.node}
                self.assertFalse(op_types & {"Sin", "Cos"})


def test_block_rejects_a_configuration_with_no_operation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Block(
            channels=12,
            num_heads=1,
            patch_size=2,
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
            enable_attn=False,
        )


def test_litept_encoder_gates_convolution_and_attention_per_stage() -> None:
    """Early stages carry convolution only, late stages attention with RoPE only."""
    encoder = build_litept_encoder()
    stages = list(encoder.enc._modules.values())

    for stage_index, expects_conv in enumerate((True, True, False)):
        block = stages[stage_index]._modules["block0"]
        assert block.enable_conv is expects_conv
        assert block.enable_attn is (not expects_conv)
        assert (block.cpe is not None) is expects_conv
        assert (block.norm0 is not None) is (not expects_conv)
        if expects_conv:
            assert block.attn is None
            assert block.mlp is None
        else:
            assert block.attn.rope is not None
            assert block.attn.rope.base == 100.0


def test_ptv3_default_keeps_attention_everywhere_and_no_rope() -> None:
    """The PTv3 default path must be untouched by the gating and RoPE options."""
    encoder = build_ptv3_encoder()
    assert encoder.enc_attn == [True, True]
    assert encoder.enc_conv == [True, True]
    for stage in encoder.enc._modules.values():
        block = stage._modules["block0"]
        assert block.attn is not None
        assert block.attn.rope is None
        assert block.norm0 is None


def test_expand_stage_flags_rejects_a_wrong_length_sequence() -> None:
    with pytest.raises(ValueError, match="enc_attn must have 2 entries"):
        LitePTEncoder(
            in_channels=4,
            order=("z",),
            stride=(2,),
            enc_depths=(1, 1),
            enc_channels=(12, 24),
            enc_num_head=(1, 2),
            enc_patch_size=(2, 2),
            enc_conv=(True, True),
            enc_attn=(False, False, True),
        )


@REQUIRES_SPARSE_CUDA
def test_litept_is_a_drop_in_encoder_for_the_ptv3_segmentation3d_model() -> None:
    """The unmodified PTv3 task model trains and predicts with a LitePT encoder."""
    model = build_litept_seg3d_model().cuda().eval()
    batch = build_inputs(device=torch.device("cuda"))

    with torch.no_grad():
        logits = model(batch).segmentation3d().logits

    assert logits.shape == (batch.voxels_data.voxels.shape[0], 3)
    assert torch.isfinite(logits).all()


@REQUIRES_SPARSE_CUDA
def test_litept_split_export_declares_and_consumes_the_ptv3_contract() -> None:
    """A gated model keeps PTv3's encoder signature and still runs on it.

    The unread tensors stay declared - the deployed runtime binds them by name -
    so the only difference from PTv3 is which of them the graph consumes.
    """
    model = build_litept_seg3d_model().cuda().eval()
    batch = build_inputs(device=torch.device("cuda"))

    specs = model.build_export_specs(batch)
    encoder_spec = specs["ptv3_encoder"]

    assert "serialized_inverse" in encoder_spec.input_names
    assert "patch_order" in encoder_spec.input_names
    assert "serialized_code" not in encoder_spec.input_names
    assert not any("_cluster" in name for name in encoder_spec.input_names)
    assert "serialized_pooling_0_serialized_inverse" in encoder_spec.input_names
    assert "serialized_pooling_1_serialized_inverse" in encoder_spec.input_names
    assert len(encoder_spec.args) == len(encoder_spec.input_names)

    with torch.no_grad():
        stage_feats = encoder_spec.module(*encoder_spec.args)
    assert len(stage_feats) == 3

    head_spec = specs["ptv3_seg3d_head"]
    # dec_depths is all zeros, so the head reduces to features plus clusters.
    assert head_spec.input_names == [
        "point_feat_0",
        "point_feat_1",
        "point_feat_2",
        "pooling_cluster_0",
        "pooling_cluster_1",
    ]
    with torch.no_grad():
        pred_labels, pred_probs = head_spec.module(*head_spec.args)
    assert pred_labels.shape == (batch.voxels_data.voxels.shape[0],)
    assert pred_probs.shape == (batch.voxels_data.voxels.shape[0], 3)


@REQUIRES_SPARSE_CUDA
def test_exported_encoder_graph_declares_a_subset_of_the_contract(tmp_path) -> None:
    """The exported graph must not accept anything the export did not declare.

    Asserting on ``input_names`` alone cannot catch this: that is what we
    declare, not what survives tracing. LitePT leaves part of PTv3's signature
    unread and the exporter prunes exactly that part, so a gated artifact declares
    a subset of the contract - which is what the deployed node accepts.
    """
    onnx_cfg = OmegaConf.create(
        {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
    )

    for tag, model in (("litept", build_litept_seg3d_model()), ("ptv3", build_seg3d_model())):
        model = model.cuda().eval()
        batch = build_inputs(device=torch.device("cuda"))
        spec = model.build_export_specs(batch)["ptv3_encoder"]
        path = tmp_path / f"{tag}_encoder.onnx"

        export_to_onnx(spec, onnx_cfg, path)

        graph = onnx.load(str(path)).graph
        declared = {value.name for value in graph.input}
        assert declared <= set(spec.input_names), tag
        assert {"voxels", "num_points_per_voxel"} <= declared, tag
        onnx.checker.check_model(onnx.load(str(path)))


@REQUIRES_SPARSE_CUDA
def test_litept_encoder_contract_matches_ptv3_field_for_field() -> None:
    """A gated model declares the same per-stage tensors PTv3 does, so it drops in.

    The deployed runtime declares its encoder IO statically - every pooling field for
    every stage, plus the input level's serialization - and rejects an engine missing any.
    """
    batch = build_inputs(device=torch.device("cuda"))
    litept = build_litept_seg3d_model().cuda().eval().build_export_specs(batch)["ptv3_encoder"]
    ptv3 = build_seg3d_model().cuda().eval().build_export_specs(batch)["ptv3_encoder"]

    def stage_fields(names: list[str]) -> set[str]:
        return {name.split("_", 3)[3] for name in names if name.startswith("serialized_pooling_")}

    # The fixtures differ in stage count, so compare the per-stage field structure.
    assert litept.input_names[:5] == [
        "voxels",
        "num_points_per_voxel",
        "grid_coord",
        "patch_order",
        "serialized_inverse",
    ]
    assert stage_fields(litept.input_names) == stage_fields(ptv3.input_names)
