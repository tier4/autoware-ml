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

"""Unit tests for the precomputed down-sampling rulebooks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from jaxtyping import Float32, Int32
import onnx
from onnx import TensorProto, helper
import torch

from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.ops.spconv.contract import GET_INDICE_PAIRS_IMPLICIT_GEMM_OP
from autoware_ml.ops.spconv.rulebook import (
    COORS_PERMUTATION_METADATA_KEY,
    DO_SORT_METADATA_KEY,
    LAYERS_METADATA_KEY,
    RULEBOOK_SLOTS,
    embed_rulebook_metadata,
    precompute_rulebooks,
    rulebook_dynamic_axes,
    rulebook_indice_data,
    rulebook_input_names,
)

if IS_SPCONV_AVAILABLE:
    import spconv.pytorch as spconv

    from autoware_ml.models.detection3d.encoders.sparse.sparse_encoder import SparseEncoder
    from autoware_ml.ops.spconv.rulebook import downsample_layers

REQUIRES_SPARSE_CUDA = unittest.skipUnless(
    IS_SPCONV_AVAILABLE and torch.cuda.is_available(), "spconv's kernels need a CUDA device"
)


def _encoder() -> SparseEncoder:
    """Build a small encoder with the layout of the deployed one.

    Returns:
        An encoder of three stride-2 layer groups and ``conv_out`` on a 64x64x32 grid, in eval
        mode. Z goes 32 -> 16 -> 8 -> 3 and the ``(1, 1, 3)`` kernel of ``conv_out`` leaves 1.
    """
    return SparseEncoder(
        in_channels=4,
        sparse_shape=(64, 64, 32),
        base_channels=4,
        encoder_channels=((4, 4, 8), (8, 8, 8), (8, 8, 8), (8, 8)),
        encoder_paddings=((1, 1, 1), (1, 1, 1), (1, 1, (1, 1, 0)), (1, 1)),
        output_channels=8,
        dense_output_shapes=(8, 8, 1),
    ).eval()


def _voxels(
    encoder: SparseEncoder, count: int
) -> tuple[Float32[torch.Tensor, "num_voxels 4"], Int32[torch.Tensor, "num_voxels 4"]]:
    """Draw seeded voxels of one sample inside the encoder's grid, on the GPU.

    Args:
        encoder: Encoder whose ``sparse_shape`` bounds the coordinates.
        count: Number of voxels to draw before duplicates are removed.

    Returns:
        The voxel features and their ``[batch, z, y, x]`` coordinates.
    """
    generator = torch.Generator().manual_seed(0)
    size_y, size_x, size_z = encoder.sparse_shape
    coords = torch.stack(
        [
            torch.zeros(count, dtype=torch.int32),
            torch.randint(0, size_z, (count,), generator=generator, dtype=torch.int32),
            torch.randint(0, size_y, (count,), generator=generator, dtype=torch.int32),
            torch.randint(0, size_x, (count,), generator=generator, dtype=torch.int32),
        ],
        dim=1,
    )
    coords = torch.unique(coords, dim=0)
    features = torch.randn(coords.shape[0], 4, generator=generator)
    return features.cuda(), coords.cuda()


@unittest.skipUnless(IS_SPCONV_AVAILABLE, "needs spconv")
class TestDownsampleLayers(unittest.TestCase):
    """The down-sampling layers of an encoder and the graph inputs they name."""

    def setUp(self) -> None:
        """Describe the down-sampling layers of the small encoder."""
        self.encoder = _encoder()
        self.layers = self.encoder.downsample_layers()

    def test_layers_cascade_the_spatial_shape_in_forward_order(self) -> None:
        """Test that each down-sampling layer is described with the shape it receives.

        Input: the small encoder of three stride-2 layers and ``conv_out``.
        Expected: the four layers in forward order, each with the spatial shape the layers
            before it leave, and ``conv_out`` with its ``(1, 1, 3)`` kernel.
        Check: the indice keys, the input shapes, and the kernel and output shape of the
            last layer.
        """
        self.assertEqual(
            [layer.indice_key for layer in self.layers],
            ["spconv1", "spconv2", "spconv3", "spconv_down2"],
        )
        self.assertEqual(
            [layer.spatial_shape for layer in self.layers],
            [(64, 64, 32), (32, 32, 16), (16, 16, 8), (8, 8, 3)],
        )
        self.assertEqual(self.layers[-1].kernel_size, (1, 1, 3))
        self.assertEqual(self.layers[-1].kernel_volume, 3)
        self.assertEqual(self.layers[-1].out_spatial_shape, (8, 8, 1))

    def test_the_description_is_made_once(self) -> None:
        """Test that the encoder describes its layers at construction and returns that.

        Input: two calls of ``downsample_layers()`` and one of ``describe_downsample_layers()``.
        Expected: the same object twice, equal to a fresh description.
        Check: identity of the two results and equality with the fresh one.
        """
        self.assertIs(self.encoder.downsample_layers(), self.layers)
        self.assertEqual(self.encoder.describe_downsample_layers(), self.layers)

    def test_input_names_and_axes_are_per_layer_and_slot(self) -> None:
        """Test that every rulebook tensor gets a graph-input name and a dynamic axis.

        Input: the four layers of the small encoder.
        Expected: four names per layer, ``rulebook/<indice_key>/<slot>`` in slot order; the
            output voxel count on axis 1 of ``pair_fwd`` and on axis 0 of the other three.
        Check: the number of names, the first layer's names and its axes.
        """
        names = rulebook_input_names(self.layers)
        self.assertEqual(len(names), len(RULEBOOK_SLOTS) * len(self.layers))
        self.assertEqual(
            names[:4],
            (
                "rulebook/spconv1/out_indices",
                "rulebook/spconv1/pair_fwd",
                "rulebook/spconv1/pair_mask",
                "rulebook/spconv1/mask_argsort",
            ),
        )
        axes = rulebook_dynamic_axes(self.layers)
        self.assertEqual(set(axes), set(names))
        self.assertEqual(axes["rulebook/spconv1/pair_fwd"], {1: "spconv1_num"})
        self.assertEqual(axes["rulebook/spconv1/out_indices"], {0: "spconv1_num"})

    def test_a_downsampling_layer_without_an_indice_key_is_refused(self) -> None:
        """Test that a down-sampling layer needs an indice key.

        Input: one stride-2 sparse convolution built without an indice key.
        Expected: ``ValueError`` naming the indice key.
        Check: the error message.
        """
        layer = spconv.SparseConv3d(4, 4, 3, stride=2)
        with self.assertRaisesRegex(ValueError, "needs an indice_key"):
            downsample_layers([layer], (8, 8, 8))

    def test_two_downsampling_layers_sharing_an_indice_key_are_refused(self) -> None:
        """Test that two down-sampling layers cannot share an indice key.

        Input: two stride-2 sparse convolutions with the same indice key.
        Expected: ``ValueError`` naming the shared key.
        Check: the error message.
        """
        layers = [
            spconv.SparseConv3d(4, 4, 3, stride=2, indice_key="down"),
            spconv.SparseConv3d(4, 4, 3, stride=2, indice_key="down"),
        ]
        with self.assertRaisesRegex(ValueError, "share indice_key 'down'"):
            downsample_layers(layers, (16, 16, 16))


@unittest.skipUnless(IS_SPCONV_AVAILABLE, "needs spconv")
class TestRulebookMetadata(unittest.TestCase):
    """The ONNX metadata a runtime reads the rulebook geometry from."""

    def test_metadata_carries_the_geometry_and_the_coordinate_order(self) -> None:
        """Test that the transform records the layers, the coordinate order and the sorting.

        Input: an ONNX file with one unrelated metadata property, and the small encoder's
            layers, coordinate permutation and ``do_sort=True``.
        Expected: the unrelated property is kept; ``rulebook_stages`` lists one entry per
            layer with spconv's key names; the permutation is ``[1, 2, 0]`` and the sorting
            flag ``true``, each a JSON document.
        Check: the metadata properties of the reloaded file.
        """
        encoder = _encoder()
        layers = encoder.downsample_layers()
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph)
        onnx.helper.set_model_props(model, {"unrelated": "kept"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse.onnx"
            onnx.save(model, str(path))

            returned = embed_rulebook_metadata(
                path, layers=layers, coors_permutation=encoder.coors_permutation, do_sort=True
            )

            props = {prop.key: prop.value for prop in onnx.load(str(path)).metadata_props}
        self.assertEqual(returned, path)
        self.assertEqual(props["unrelated"], "kept")
        self.assertEqual(LAYERS_METADATA_KEY, "rulebook_stages")
        recorded = json.loads(props[LAYERS_METADATA_KEY])
        self.assertEqual(
            [entry["onnx_base"] for entry in recorded], [layer.onnx_base for layer in layers]
        )
        self.assertEqual(
            recorded[0],
            {
                "onnx_base": "rulebook/spconv1",
                "algo": int(layers[0].algo.value),
                "ksize": [3, 3, 3],
                "stride": [2, 2, 2],
                "padding": [1, 1, 1],
                "dilation": [1, 1, 1],
                "spatial_shape": [64, 64, 32],
            },
        )
        self.assertEqual(json.loads(props[COORS_PERMUTATION_METADATA_KEY]), [1, 2, 0])
        self.assertIs(json.loads(props[DO_SORT_METADATA_KEY]), True)


@REQUIRES_SPARSE_CUDA
class TestPrecomputedRulebooks(unittest.TestCase):
    """Rulebooks computed outside the graph and handed to the export copy of the encoder."""

    def setUp(self) -> None:
        """Build the export copy of the small encoder on the GPU."""
        self.encoder = _encoder().cuda()
        self.exported = self.encoder.prepare_for_export()
        self.layers = self.exported.downsample_layers()

    def test_precomputed_rulebooks_reproduce_the_in_graph_result(self) -> None:
        """Test that the encoder gives the same BEV map with precomputed rulebooks.

        Input: 3000 voxels, run through the export copy with and without the rulebooks
            precomputed from the same coordinates.
        Expected: one tensor per layer and slot, shaped by the layer's output voxel count,
            and a BEV map equal bit for bit to the in-graph one.
        Check: the tensor names and shapes, and equality of the two BEV maps.
        """
        features, coords = _voxels(self.encoder, 3000)
        rulebooks = precompute_rulebooks(
            self.exported.conv_coords(coords),
            1,
            self.layers,
            do_sort=self.exported.export_do_sort,
        )
        seeded = {layer.indice_key: rulebook_indice_data(layer, rulebooks) for layer in self.layers}
        with torch.no_grad():
            reference = self.exported(features, coords, 1)
            with_rulebooks = self.exported(features, coords, 1, precomputed_rulebooks=seeded)

        self.assertEqual(set(rulebooks), set(rulebook_input_names(self.layers)))
        for layer in self.layers:
            count = rulebooks[layer.input_name("out_indices")].shape[0]
            self.assertEqual(
                rulebooks[layer.input_name("pair_fwd")].shape, (layer.kernel_volume, count)
            )
            self.assertEqual(rulebooks[layer.input_name("pair_mask")].shape, (count, 1))
            self.assertEqual(rulebooks[layer.input_name("mask_argsort")].shape, (count,))
        torch.testing.assert_close(with_rulebooks, reference, rtol=0, atol=0)

    def test_a_rulebook_for_another_geometry_is_refused(self) -> None:
        """Test that a layer refuses a rulebook generated for another layer.

        Input: the rulebook of the first down-sampling layer, handed to the second, whose
            input shape is another one.
        Expected: ``ValueError`` naming the spatial shape.
        Check: the error message.
        """
        features, coords = _voxels(self.encoder, 500)
        rulebooks = precompute_rulebooks(
            self.exported.conv_coords(coords),
            1,
            self.layers,
            do_sort=self.exported.export_do_sort,
        )
        swapped = {self.layers[1].indice_key: rulebook_indice_data(self.layers[0], rulebooks)}

        with self.assertRaisesRegex(ValueError, "spatial_shape"), torch.no_grad():
            self.exported(features, coords, 1, precomputed_rulebooks=swapped)

    def test_a_layer_with_a_precomputed_rulebook_exports_no_pair_generation(self) -> None:
        """Test that precomputed rulebooks remove the pair generation of their layers.

        Input: the export copy traced to ONNX twice, with and without the rulebooks of its
            four down-sampling layers as inputs.
        Expected: four ``GetIndicePairsImplicitGemm`` nodes fewer with the rulebooks.
        Check: the node counts of the two graphs.
        """
        features, coords = _voxels(self.encoder, 3000)
        rulebooks = precompute_rulebooks(
            self.exported.conv_coords(coords),
            1,
            self.layers,
            do_sort=self.exported.export_do_sort,
        )
        names = rulebook_input_names(self.layers)
        counts = []
        with tempfile.TemporaryDirectory() as directory:
            for name, wrapper, args in (
                ("in_graph", _InGraphRulebooks(self.exported), (features, coords)),
                (
                    "precomputed",
                    _PrecomputedRulebooks(self.exported),
                    (features, coords, *(rulebooks[name] for name in names)),
                ),
            ):
                path = Path(directory) / f"{name}.onnx"
                torch.onnx.export(wrapper, args, str(path), opset_version=17, dynamo=False)
                counts.append(
                    sum(
                        node.op_type == GET_INDICE_PAIRS_IMPLICIT_GEMM_OP
                        for node in onnx.load(str(path)).graph.node
                    )
                )
        self.assertEqual(counts[0] - counts[1], len(self.layers))


class _InGraphRulebooks(torch.nn.Module):
    """The export copy of an encoder on one sample, generating every rulebook itself."""

    def __init__(self, encoder: SparseEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        features: Float32[torch.Tensor, "num_voxels 4"],
        coords: Int32[torch.Tensor, "num_voxels 4"],
    ) -> Float32[torch.Tensor, "1 channels height width"]:
        """Run the encoder.

        Args:
            features: Voxel features.
            coords: Voxel coordinates in ``[batch, z, y, x]`` order.

        Returns:
            The dense BEV map.
        """
        return self.encoder(features, coords, 1)


class _PrecomputedRulebooks(torch.nn.Module):
    """The export copy of an encoder on one sample, taking the down-sampling rulebooks."""

    def __init__(self, encoder: SparseEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        features: Float32[torch.Tensor, "num_voxels 4"],
        coords: Int32[torch.Tensor, "num_voxels 4"],
        *rulebooks: Int32[torch.Tensor, "*shape"],
    ) -> Float32[torch.Tensor, "1 channels height width"]:
        """Run the encoder on the given rulebooks.

        Args:
            features: Voxel features.
            coords: Voxel coordinates in ``[batch, z, y, x]`` order.
            rulebooks: The rulebook tensors in ``rulebook_input_names`` order.

        Returns:
            The dense BEV map.
        """
        layers = self.encoder.downsample_layers()
        tensors = dict(zip(rulebook_input_names(layers), rulebooks, strict=True))
        seeded = {layer.indice_key: rulebook_indice_data(layer, tensors) for layer in layers}
        return self.encoder(features, coords, 1, precomputed_rulebooks=seeded)
