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

"""Unit tests for PTv3-based detection models."""

from __future__ import annotations

from pathlib import Path
import unittest

import pytest
import torch

from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.models.detection3d.ptv3 import (
    det3d_head_export_dynamic_axes,
    det3d_head_export_input_names,
    rebuild_point_chain,
)
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    build_inputs,
    build_point_chain,
    build_seg3d_model,
    build_trans_model,
)
from autoware_ml.ops.spconv.availability import IS_SPCONV_AVAILABLE
from autoware_ml.utils.checkpoints import apply_matching_weights


def test_ptv3_bev_projection_assume_valid_matches_guarded_path_for_valid_coords() -> None:
    guarded = build_trans_model().bev_neck.bev_projector.eval()
    unguarded = build_trans_model().bev_neck.bev_projector.eval()
    unguarded.load_state_dict(guarded.state_dict())
    unguarded.assume_valid_grid_coord = True

    expected_bev_shape = (8, 8)
    assert guarded.output_shape == expected_bev_shape
    bev_height, bev_width = expected_bev_shape

    point_features = torch.randn(6, guarded.point_proj[0].in_features)
    offset = torch.tensor([point_features.shape[0]], dtype=torch.long)
    grid_coord = torch.tensor(
        [[0, 0, 0], [1, 2, 0], [1, 2, 1], [3, 4, 0], [7, 7, 0], [5, 6, 2]],
        dtype=torch.int32,
    )
    assert torch.all((grid_coord[:, 0] >= 0) & (grid_coord[:, 0] < bev_width))
    assert torch.all((grid_coord[:, 1] >= 0) & (grid_coord[:, 1] < bev_height))

    with torch.no_grad():
        expected = guarded(point_features, grid_coord, offset)
        actual = unguarded(point_features, grid_coord, offset)

    assert torch.allclose(actual, expected)


@pytest.mark.skipif(
    not IS_SPCONV_AVAILABLE or not torch.cuda.is_available(),
    reason="PTv3 sparse-convolution tests require CUDA spconv",
)
def test_ptv3_transhead_detection3d_runs_loss_and_predict() -> None:
    model = build_trans_model().to(torch.device("cuda"))
    batch = build_inputs(device=torch.device("cuda"))

    outputs = model(batch)
    metrics = model.compute_metrics(batch, outputs)
    predictions = model.decode_outputs(batch, outputs).detection3d_predictions
    head_outputs = outputs.detection3d().transfusion_head()

    assert "loss" in metrics
    assert head_outputs.dense_heatmap.shape[:2] == (1, 2)
    assert head_outputs.query_labels.shape == (1, 8)
    assert isinstance(predictions, list)
    assert isinstance(predictions[0], Detection3DSamplePredictions)


def test_ptv3_detection3d_loads_encoder_from_seg3d_checkpoint_via_matching_weights(
    tmp_path: Path,
) -> None:
    segmentation3d_model = build_seg3d_model()
    checkpoint_path = tmp_path / "ptv3_segmentation3d.ckpt"
    torch.save({"state_dict": segmentation3d_model.state_dict()}, checkpoint_path)

    model = build_trans_model(freeze_encoder=True)
    apply_matching_weights(model, (checkpoint_path,))
    model.train()

    reference_state = segmentation3d_model.encoder.state_dict()
    loaded_state = model.encoder.state_dict()
    first_key = next(iter(reference_state))

    assert torch.allclose(loaded_state[first_key], reference_state[first_key])
    assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
    assert model.encoder.training is False


class TestPointChain(unittest.TestCase):
    """The pooling chain rebuilt from the split detection head inputs."""

    def test_rebuilt_chain_links_every_stage_to_the_next_coarser_one(self) -> None:
        """
        Input: three stages of 12, 6 and 3 voxels, with the clusters and voxel coordinates of
            the first two stages.
        Expected: the deepest point pools the middle stage through the second cluster, the
            middle one pools the finest stage through the first; every point keeps its own
            features, voxel coordinates and batch offset.
        Check: the parent links, the pooling inverses, the features, the voxel coordinates and
            the offsets of every point.
        """
        feats, clusters, grid_coords = build_point_chain()

        deepest = rebuild_point_chain(feats, clusters, grid_coords)

        middle = deepest.pooling_parent
        finest = middle.pooling_parent
        self.assertNotIn("pooling_parent", finest)
        torch.testing.assert_close(deepest.feat, feats[2])
        torch.testing.assert_close(deepest.pooling_inverse, clusters[1])
        torch.testing.assert_close(middle.feat, feats[1])
        torch.testing.assert_close(middle.grid_coord, grid_coords[1])
        torch.testing.assert_close(middle.pooling_inverse, clusters[0])
        torch.testing.assert_close(middle.offset, torch.tensor([len(feats[1])]))
        torch.testing.assert_close(finest.feat, feats[0])
        torch.testing.assert_close(finest.grid_coord, grid_coords[0])
        torch.testing.assert_close(finest.offset, torch.tensor([len(feats[0])]))

    def test_rebuilding_rejects_voxel_coordinates_of_another_stage_count(self) -> None:
        """
        Input: a three stage chain given the voxel coordinates of one stage only.
        Expected: the clusters and coordinates cover every stage but the deepest, nothing else.
        Check: a ValueError naming the expected count is raised.
        """
        feats, clusters, grid_coords = build_point_chain()

        with self.assertRaisesRegex(ValueError, "of 2 stages"):
            rebuild_point_chain(feats, clusters, grid_coords[:1])

    def test_rebuilding_rejects_a_single_stage(self) -> None:
        """
        Input: the features of one stage, with no clusters and no voxel coordinates.
        Expected: a chain needs at least the finest and the deepest stage.
        Check: a ValueError is raised, not an IndexError.
        """
        feats, _, _ = build_point_chain()

        with self.assertRaises(ValueError):
            rebuild_point_chain(feats[:1], [], [])

    def test_export_inputs_start_at_the_finest_stage_read(self) -> None:
        """
        Input: four encoder stages read from stage 1 on, and the two coarsest stages the
            detection head reads, from stage 0 on.
        Expected: the features of every read stage, the clusters and voxel coordinates of
            every read stage but the deepest; the two coarsest stages keep the names the
            detection head graph exports.
        Check: the input names of both cases, and the dynamic axes that cover the same names.
        """
        self.assertEqual(
            det3d_head_export_input_names(4, 1),
            [
                "point_feat_1",
                "point_feat_2",
                "point_feat_3",
                "pooling_cluster_1",
                "pooling_cluster_2",
                "point_grid_coord_1",
                "point_grid_coord_2",
            ],
        )
        self.assertEqual(
            det3d_head_export_input_names(2, 0),
            ["point_feat_0", "point_feat_1", "pooling_cluster_0", "point_grid_coord_0"],
        )
        self.assertEqual(
            set(det3d_head_export_dynamic_axes(4, 1)), set(det3d_head_export_input_names(4, 1))
        )
